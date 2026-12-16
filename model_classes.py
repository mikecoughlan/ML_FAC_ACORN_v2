"""
model_classes.py
================

The ACORN v2 network: a noise-conditioned Time-Encoder / Map-Decoder ("NoisyTEMD").

What the network does
---------------------
It reads one 6-hour input window, shape (120 steps, n_inputs) -- the drivers plus the missing mask and time-before-t
channels from data_prep.scale_windows -- and returns one map of field-aligned current density on a 50 x 24 grid
(magnetic latitude 89 ... 40 deg x magnetic local time 0 ... 23 h).

    input window (B, 120, F)
      -> TimeEncoder: causal dilated 1-D convolutions along time, the drivers acting as channels; the result is
         condensed into one summary vector h (an attention-weighted average over the steps, joined with the last step)
      -> h + W_z z               z: 16 random numbers -> shifts the whole map coherently (e.g. moves a boundary)
      -> a coarse 13 x 6 (MLAT x MLT) map grown from h, plus W_eps eps    eps: random noise on that coarse grid ->
         local variation
      -> two decoder stages, each doubling the map size (13 x 6 -> 26 x 12 -> 52 x 24), using 3x3 convolutions that
         wrap around in MLT, coordinate channels (MLAT, sin MLT, cos MLT), and FiLM layers through which h sets the
         scale and shift of every decoder channel
      -> a 1x1 convolution to one channel, trimmed to 50 x 24

The ensemble
------------
Because of the noise inputs (z, eps), every forward pass gives a different, plausible map: an ensemble member.
The model was trained with a probabilistic loss (losses.py) so that the members are a sample of the possible current
patterns rather than copies of one blurred average.

For reproducible predictions each member is given ONE FIXED noise draw (member_noise), the same for every input
time. Member k of a trained model is therefore a fixed function of the inputs: the same time always gives the same
map, whatever else is in the batch, and each member evolves smoothly from one time to the next.

The released ensemble pools three independently trained models (training seeds 4, 8, 26) with 8 members each:
24 members in total. Their mean is the forecast; their spread is its uncertainty.

Grid convention: row 0 of every map is 89 deg MLAT, row 49 is 40 deg; column m is MLT m (hours).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================================================================
# Time encoder: (B, 120, F) window -> (B, d_latent) summary h
# =====================================================================================================================

class CausalBlock(nn.Module):
    """
    Residual block of two dilated 1-D convolutions along time (kernel 3), padded on the past side only, so each step
    sees only itself and earlier steps. Dilations 1, 2, 4, ..., 32 over six blocks let the last step see the whole
    120-step window.
    """

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = 2 * dilation                                        # left padding: same length, no look-ahead
        self.conv1 = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.norm1, self.norm2 = nn.GroupNorm(8, channels), nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.norm1(self.conv1(F.pad(x, (self.pad, 0)))))
        y = self.drop(y)
        y = self.norm2(self.conv2(F.pad(y, (self.pad, 0))))
        return F.gelu(x + y)


class TimeEncoder(nn.Module):
    """
    (B, T, n_features) -> (B, d_latent).

    A 1x1 convolution lifts the inputs to `channels`, the causal blocks mix information along time, and the result is
    condensed two ways -- an attention-weighted average over all steps (the network learns which steps matter) and the
    last step on its own (the most recent state) -- which one linear layer turns into h.
    """

    def __init__(self, n_features: int, channels: int = 96, dilations: Sequence[int] = (1, 2, 4, 8, 16, 32),
                 d_latent: int = 256, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_features, channels, 1)
        self.blocks = nn.Sequential(*[CausalBlock(channels, d, dropout) for d in dilations])
        self.attn = nn.Conv1d(channels, 1, 1)                          # one attention score per step
        self.out = nn.Linear(2 * channels, d_latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.inp(x.transpose(1, 2)))                   # (B, channels, T)
        attention = torch.softmax(self.attn(h), dim=-1)                # (B, 1, T), sums to 1 over the steps
        pooled = (h * attention).sum(-1)
        self.last_attention = attention.detach()                       # kept so you can plot which steps were used
        return F.gelu(self.out(torch.cat([pooled, h[:, :, -1]], 1)))


# =====================================================================================================================
# Map decoder: coarse map -> 50 x 24 map
# =====================================================================================================================

def coord_channels(height: int, width: int, device) -> torch.Tensor:
    """
    (3, height, width) coordinate channels for a map covering 89 ... 40 deg MLAT and MLT 0 ... 24:
    (MLAT - 65) / 15, sin(2 pi MLT / 24) and cos(2 pi MLT / 24). They tell every convolution where on the grid it is.
    """
    mlat = (90 - (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (50 / height) - 65) / 15
    mlt = torch.arange(width, device=device, dtype=torch.float32) * (24 / width)
    latitude = mlat[:, None].expand(height, width)
    sin_mlt = torch.sin(2 * math.pi * mlt / 24)[None].expand(height, width)
    cos_mlt = torch.cos(2 * math.pi * mlt / 24)[None].expand(height, width)
    return torch.stack([latitude, sin_mlt, cos_mlt])


class MapConv(nn.Module):
    """3x3 convolution that wraps around in MLT (column 23 is next to column 0) and is zero-padded in MLAT."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 0, 0), mode='circular')                    # MLT wraps
        x = F.pad(x, (0, 0, 1, 1))                                     # MLAT: zeros beyond the pole and 40 deg
        return self.conv(x)


class DecoderStage(nn.Module):
    """
    Upsample x2, one MapConv to `out_channels`, then `n_blocks` residual blocks of two MapConvs. The coordinate
    channels are concatenated before every convolution, and after each residual block the features are scaled and
    shifted by FiLM from h: x * (1 + gamma(h)) + beta(h).
    """

    def __init__(self, in_channels: int, out_channels: int, d_latent: int, n_blocks: int = 2):
        super().__init__()
        self.inp = MapConv(in_channels + 3, out_channels)
        self.blocks = nn.ModuleList([
            nn.ModuleList([MapConv(out_channels + 3, out_channels), MapConv(out_channels + 3, out_channels),
                           nn.GroupNorm(8, out_channels), nn.GroupNorm(8, out_channels)])
            for _ in range(n_blocks)
        ])
        self.film = nn.Linear(d_latent, 2 * out_channels)
        nn.init.zeros_(self.film.weight), nn.init.zeros_(self.film.bias)   # FiLM starts as the identity (training only)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        batch, _, height, width = x.shape
        coords = coord_channels(height, width, x.device).expand(batch, -1, -1, -1)
        x = F.gelu(self.inp(torch.cat([x, coords], 1)))
        gamma, beta = self.film(h).chunk(2, 1)
        for conv1, conv2, norm1, norm2 in self.blocks:
            y = F.gelu(norm1(conv1(torch.cat([x, coords], 1))))
            y = norm2(conv2(torch.cat([y, coords], 1)))
            x = F.gelu(x + y)
            x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return x


# =====================================================================================================================
# The full network
# =====================================================================================================================

class NoisyTEMD(nn.Module):
    """
    One forward pass = one ensemble member.

    Parameters (all stored in each checkpoint as 'model_config'; you never need to set them by hand)
    ----------
    n_features : input channels (the drivers + missing mask + time before t): 14 for Sci, 10 for Op
    out_channels : 1 (the member's map)
    d_latent : size of the summary vector h
    enc_channels, dilations : width and dilations of the time encoder
    seed_channels, seed_hw : channels and size (13 x 6) of the coarse starting map
    dec_channels : output channels of each decoder stage (one stage per entry, each doubling the map size)
    out_hw : output grid, (50, 24)
    dropout : dropout inside the time encoder (inactive at inference)
    n_latent, n_spatial : sizes of the two noise inputs z and eps
    """

    def __init__(self, n_features: int = 14, out_channels: int = 1, d_latent: int = 256, enc_channels: int = 96,
                 dilations: Sequence[int] = (1, 2, 4, 8, 16, 32), seed_channels: int = 64,
                 dec_channels: Sequence[int] = (64, 32), seed_hw: Tuple[int, int] = (13, 6),
                 out_hw: Tuple[int, int] = (50, 24), dropout: float = 0.1, n_latent: int = 16, n_spatial: int = 4):
        super().__init__()
        self.seed_hw, self.out_hw = tuple(seed_hw), tuple(out_hw)
        self.seed_ch = seed_channels
        self.n_latent, self.n_spatial = n_latent, n_spatial

        self.encoder = TimeEncoder(n_features, enc_channels, dilations, d_latent=d_latent, dropout=dropout)
        self.seed = nn.Linear(d_latent, seed_channels * self.seed_hw[0] * self.seed_hw[1])       # h -> coarse map
        channels = (seed_channels,) + tuple(dec_channels)
        self.stages = nn.ModuleList([DecoderStage(channels[i], channels[i + 1], d_latent) for i in range(len(dec_channels))])
        self.head = nn.Conv2d(channels[-1], out_channels, 1)
        self.zproj = nn.Linear(n_latent, d_latent)                                               # z -> shift of h
        nn.init.zeros_(self.zproj.weight), nn.init.zeros_(self.zproj.bias)   # training starts without the z noise
        self.spatial = nn.Conv2d(n_spatial, seed_channels, kernel_size=1)                        # eps -> coarse map

    def forward(self, x: torch.Tensor, z: torch.Tensor = None, eps: torch.Tensor = None) -> torch.Tensor:
        """
        x (B, T, F) or (B, 1, T, F) -> (B, 50, 24): one member per input.

        z (B, n_latent) and eps (B, n_spatial, 13, 6) are the member noise. If they are not given, fresh random noise is
        drawn (as during training); for reproducible members pass the fixed draws from member_noise().
        """
        h = self.encoder(x[:, 0] if x.dim() == 4 else x)
        batch = h.shape[0]
        if z is None:
            z = torch.randn(batch, self.n_latent, device=h.device)
        if eps is None:
            eps = torch.randn(batch, self.n_spatial, *self.seed_hw, device=h.device)
        h = h + self.zproj(z)
        m = self.seed(h).view(-1, self.seed_ch, *self.seed_hw) + self.spatial(eps)
        for stage in self.stages:
            m = stage(m, h)
        m = self.head(m)[:, :, :self.out_hw[0], :self.out_hw[1]]
        return m[:, 0]


# =====================================================================================================================
# Fixed member noise (reproducible ensembles)
# =====================================================================================================================

def member_noise_seed(training_seed: int, member_seed: int = 0) -> int:
    """
    The random seed of the fixed member noise of one trained model.

    Different for every training seed (so the pooled models never share noise draws) and for every member_seed.
    member_seed = 0 gives the released set of members; another value gives a different, equally fixed set.
    """
    return 1_000_003 * int(member_seed) + int(training_seed)


def member_noise(model: NoisyTEMD, n_members: int, seed: int):
    """
    The fixed noise of n_members members: (z (M, n_latent), eps (M, n_spatial, 13, 6)).

    Drawn on the CPU from torch.Generator(seed), so the same seed gives the same members on every machine and device.
    Member k uses row k for every input time.
    """
    generator = torch.Generator().manual_seed(int(seed))
    z = torch.randn(n_members, model.n_latent, generator=generator)
    eps = torch.randn(n_members, model.n_spatial, *model.seed_hw, generator=generator)
    return z, eps


def run_members(model: NoisyTEMD, x: torch.Tensor, z: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """
    All members of one model for a batch of inputs: x (B, T, F) -> (B, M, 50, 24), with member k using noise row k.

    The inputs are repeated M times in one batch, so all members come from a single forward pass.
    """
    batch, n_members = x.shape[0], z.shape[0]
    z_all = z.to(x.device).repeat(batch, 1)                            # input b, member k  ->  row b * M + k
    eps_all = eps.to(x.device).repeat(batch, 1, 1, 1)
    out = model(x.repeat_interleave(n_members, 0), z_all, eps_all)
    return out.view(batch, n_members, *out.shape[1:])
