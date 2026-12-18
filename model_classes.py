"""
model_classes.py
================

The ACORN v2 network: a noise-conditioned Time-Encoder / Map-Decoder ("NoisyTEMD").

What the network does
---------------------
It reads one input window, shape (120 steps, n_features): the input parameters plus the missing-mask and time-before-t
channels from data_prep.InputPreparer.scale_windows. It returns one map of field-aligned current density on a 50 x 24
grid (magnetic latitude 89 ... 40 deg x magnetic local time 0 ... 23 h).

	input window (B, 120, F)
	  -> TimeEncoder: causal dilated 1-D convolutions along time, with the input parameters as channels. The result is
	     condensed into one summary vector h (an attention-weighted average over the steps, joined with the last step).
	  -> h + W_z z               z: 16 random numbers, which shift the whole map coherently (e.g. move a boundary)
	  -> a coarse 13 x 6 (MLAT x MLT) map grown from h, plus W_eps eps    eps: random noise on that coarse grid, which
	     gives local variation
	  -> two decoder stages, each doubling the map size (13 x 6 -> 26 x 12 -> 52 x 24). They use 3x3 convolutions that
	     wrap around in MLT, coordinate channels (MLAT, sin MLT, cos MLT), and FiLM layers through which h sets the scale
	     and shift of every decoder channel.
	  -> a 1x1 convolution to one channel, trimmed to 50 x 24

The ensemble
------------
Because of the noise inputs (z, eps), every forward pass gives a different, plausible map: an ensemble member. The loss
(training/ensemble_loss.py) scores all members of an input together, so the members spread over the possible current patterns instead of
all copying one blurred average.

For reproducible predictions each member is given one fixed noise draw (member_noise), the same for every input time.
Member k of a trained model is therefore a fixed function of the inputs: the same time always gives the same map,
whatever else is in the batch, and each member changes smoothly from one time to the next.

The ensemble pools three independently trained models (training seeds 4, 8, 26) with 8 members each: 24
members in total. Their mean is the forecast; their spread is its uncertainty.

Grid convention: row 0 of every map is 89 deg MLAT, row 49 is 40 deg; column m is MLT m (hours).

Note on names: the layer names inside the classes (encoder, blocks, attn, stages, seed, zproj, spatial, ...) are the names
under which the trained weights are stored in the checkpoints. Renaming one means the saved weights no longer load.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================================================================
# Time encoder: (B, 120, F) window -> (B, d_latent) summary h
# =====================================================================================================================

class CausalBlock(nn.Module):
	'''
	A residual block of two dilated 1-D convolutions along time (kernel 3), padded on the past side only, so each step sees
	only itself and earlier steps. With dilations 1, 2, 4, ..., 32 over six blocks, the last step sees the whole window.

	Args:
		channels (int): channels in and out
		dilation (int): spacing between the steps the kernel reads
		dropout (float): dropout between the two convolutions (active during training only)
	'''

	def __init__(self, channels: int, dilation: int, dropout: float):
		super().__init__()
		self.pad = 2 * dilation												# left padding: same length, no look-ahead
		self.conv1 = nn.Conv1d(channels, channels, 3, dilation=dilation)
		self.conv2 = nn.Conv1d(channels, channels, 3, dilation=dilation)
		self.norm1, self.norm2 = nn.GroupNorm(8, channels), nn.GroupNorm(8, channels)
		self.drop = nn.Dropout(dropout)

	def forward(self, features: torch.Tensor) -> torch.Tensor:
		'''
		Args:
			features (torch.Tensor): (B, channels, T)

		Returns:
			torch.Tensor: (B, channels, T)
		'''
		residual = F.gelu(self.norm1(self.conv1(F.pad(features, (self.pad, 0)))))
		residual = self.drop(residual)
		residual = self.norm2(self.conv2(F.pad(residual, (self.pad, 0))))
		return F.gelu(features + residual)


class TimeEncoder(nn.Module):
	'''
	Condenses an input window into one summary vector h.

	A 1x1 convolution lifts the inputs to `channels`, and the causal blocks mix information along time. The result is then
	condensed two ways: an attention-weighted average over all steps (the network learns which steps matter) and the last
	step on its own (the most recent state). One linear layer turns the two into h.

	Args:
		n_features (int): input channels (the input parameters + missing mask + time before t)
		channels (int): width of the convolutions (default 96)
		dilations (sequence of int): one causal block per entry (default 1, 2, 4, 8, 16, 32)
		d_latent (int): size of h (default 256)
		dropout (float): dropout inside the causal blocks (default 0.1)
	'''

	def __init__(self, n_features: int, channels: int = 96, dilations: Sequence[int] = (1, 2, 4, 8, 16, 32),
				 d_latent: int = 256, dropout: float = 0.1):
		super().__init__()
		self.inp = nn.Conv1d(n_features, channels, 1)
		self.blocks = nn.Sequential(*[CausalBlock(channels, dilation, dropout) for dilation in dilations])
		self.attn = nn.Conv1d(channels, 1, 1)								# one attention score per step
		self.out = nn.Linear(2 * channels, d_latent)

	def forward(self, window: torch.Tensor) -> torch.Tensor:
		'''
		Args:
			window (torch.Tensor): (B, T, n_features)

		Returns:
			torch.Tensor: (B, d_latent), the summary h. The attention weights over the steps are kept in self.last_attention
				(B, 1, T), for plotting which steps were used.
		'''
		features = self.blocks(self.inp(window.transpose(1, 2)))			# (B, channels, T)
		attention = torch.softmax(self.attn(features), dim=-1)				# (B, 1, T), sums to 1 over the steps
		attention_average = (features * attention).sum(-1)
		self.last_attention = attention.detach()
		return F.gelu(self.out(torch.cat([attention_average, features[:, :, -1]], 1)))


# =====================================================================================================================
# Map decoder: coarse map -> 50 x 24 map
# =====================================================================================================================

def coord_channels(height: int, width: int, device) -> torch.Tensor:
	'''
	Coordinate channels for a map covering 89 ... 40 deg MLAT and MLT 0 ... 24: (MLAT - 65) / 15, sin(2 pi MLT / 24) and
	cos(2 pi MLT / 24). They give every convolution its position on the grid.

	Args:
		height, width (int): the map size
		device: the torch device to make them on

	Returns:
		torch.Tensor: (3, height, width)
	'''
	scaled_mlat = (90 - (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (50 / height) - 65) / 15
	mlt_hours = torch.arange(width, device=device, dtype=torch.float32) * (24 / width)
	latitude_channel = scaled_mlat[:, None].expand(height, width)
	sin_mlt_channel = torch.sin(2 * math.pi * mlt_hours / 24)[None].expand(height, width)
	cos_mlt_channel = torch.cos(2 * math.pi * mlt_hours / 24)[None].expand(height, width)
	return torch.stack([latitude_channel, sin_mlt_channel, cos_mlt_channel])


class MapConv(nn.Module):
	'''
	A 3x3 convolution that wraps around in MLT (column 23 is next to column 0) and is zero-padded in MLAT.

	Args:
		in_channels, out_channels (int): channels in and out
	'''

	def __init__(self, in_channels: int, out_channels: int):
		super().__init__()
		self.conv = nn.Conv2d(in_channels, out_channels, 3)

	def forward(self, maps: torch.Tensor) -> torch.Tensor:
		'''
		Args:
			maps (torch.Tensor): (B, in_channels, height, width)

		Returns:
			torch.Tensor: (B, out_channels, height, width)
		'''
		maps = F.pad(maps, (1, 1, 0, 0), mode='circular')					# MLT wraps around
		maps = F.pad(maps, (0, 0, 1, 1))									# MLAT: zeros beyond the pole and 40 deg
		return self.conv(maps)


class DecoderStage(nn.Module):
	'''
	One decoder stage: upsample x2, one MapConv to `out_channels`, then `n_blocks` residual blocks of two MapConvs. The
	coordinate channels are joined to the features before every convolution. After each residual block the features are
	scaled and shifted by FiLM from h: features * (1 + gamma(h)) + beta(h).

	Args:
		in_channels, out_channels (int): channels in and out
		d_latent (int): size of h
		n_blocks (int): residual blocks after the first convolution (default 2)
	'''

	def __init__(self, in_channels: int, out_channels: int, d_latent: int, n_blocks: int = 2):
		super().__init__()
		self.inp = MapConv(in_channels + 3, out_channels)
		self.blocks = nn.ModuleList([
			nn.ModuleList([MapConv(out_channels + 3, out_channels), MapConv(out_channels + 3, out_channels),
						   nn.GroupNorm(8, out_channels), nn.GroupNorm(8, out_channels)])
			for _ in range(n_blocks)
		])
		self.film = nn.Linear(d_latent, 2 * out_channels)
		nn.init.zeros_(self.film.weight), nn.init.zeros_(self.film.bias)	# FiLM starts as the identity when training begins

	def forward(self, maps: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
		'''
		Args:
			maps (torch.Tensor): (B, in_channels, height, width)
			summary (torch.Tensor): (B, d_latent), h

		Returns:
			torch.Tensor: (B, out_channels, 2 height, 2 width)
		'''
		maps = F.interpolate(maps, scale_factor=2, mode='nearest')
		batch_size, _, height, width = maps.shape
		coordinates = coord_channels(height, width, maps.device).expand(batch_size, -1, -1, -1)
		maps = F.gelu(self.inp(torch.cat([maps, coordinates], 1)))
		gamma, beta = self.film(summary).chunk(2, 1)
		for conv1, conv2, norm1, norm2 in self.blocks:
			residual = F.gelu(norm1(conv1(torch.cat([maps, coordinates], 1))))
			residual = norm2(conv2(torch.cat([residual, coordinates], 1)))
			maps = F.gelu(maps + residual)
			maps = maps * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
		return maps


# =====================================================================================================================
# The full network
# =====================================================================================================================

class NoisyTEMD(nn.Module):
	'''
	The ACORN v2 network. One forward pass gives one ensemble member.

	Every argument is stored in each checkpoint as 'model_config', so a trained model is rebuilt with
	NoisyTEMD(**checkpoint['model_config']).

	Args:
		n_features (int): input channels: the input parameters + missing mask + time before t (default 14: Sci; Op has 10)
		out_channels (int): output channels (default 1, the member's map)
		d_latent (int): size of the summary vector h (default 256)
		enc_channels (int): width of the time encoder (default 96)
		dilations (sequence of int): dilations of the time encoder's causal blocks (default 1, 2, 4, 8, 16, 32)
		seed_channels (int): channels of the coarse starting map (default 64)
		dec_channels (sequence of int): output channels of each decoder stage, one stage per entry, each doubling the map
			size (default 64, 32)
		seed_hw (tuple of int): size of the coarse starting map, MLAT x MLT (default 13, 6)
		out_hw (tuple of int): output grid (default 50, 24)
		dropout (float): dropout inside the time encoder, active during training only (default 0.1)
		n_latent (int): size of the noise vector z (default 16)
		n_spatial (int): channels of the noise map eps (default 4)
	'''

	def __init__(self, n_features: int = 14, out_channels: int = 1, d_latent: int = 256, enc_channels: int = 96,
				 dilations: Sequence[int] = (1, 2, 4, 8, 16, 32), seed_channels: int = 64,
				 dec_channels: Sequence[int] = (64, 32), seed_hw: Tuple[int, int] = (13, 6),
				 out_hw: Tuple[int, int] = (50, 24), dropout: float = 0.1, n_latent: int = 16, n_spatial: int = 4):
		super().__init__()
		self.seed_hw, self.out_hw = tuple(seed_hw), tuple(out_hw)
		self.seed_ch = seed_channels
		self.n_latent, self.n_spatial = n_latent, n_spatial

		self.encoder = TimeEncoder(n_features, enc_channels, dilations, d_latent=d_latent, dropout=dropout)
		self.seed = nn.Linear(d_latent, seed_channels * self.seed_hw[0] * self.seed_hw[1])		# h -> coarse map
		stage_channels = (seed_channels,) + tuple(dec_channels)
		self.stages = nn.ModuleList([DecoderStage(stage_channels[i], stage_channels[i + 1], d_latent) for i in range(len(dec_channels))])
		self.head = nn.Conv2d(stage_channels[-1], out_channels, 1)
		self.zproj = nn.Linear(n_latent, d_latent)											# z -> a shift of h
		nn.init.zeros_(self.zproj.weight), nn.init.zeros_(self.zproj.bias)					# training starts without the z noise
		self.spatial = nn.Conv2d(n_spatial, seed_channels, kernel_size=1)						# eps -> the coarse map

	def forward(self, window: torch.Tensor, z: Optional[torch.Tensor] = None, eps: Optional[torch.Tensor] = None) -> torch.Tensor:
		'''
		One member for each input window.

		Args:
			window (torch.Tensor): (B, T, F), or (B, 1, T, F)
			z (torch.Tensor, optional): (B, n_latent) member noise; fresh random noise if not given (as during training)
			eps (torch.Tensor, optional): (B, n_spatial, 13, 6) member noise; fresh random noise if not given. For
				reproducible members pass the fixed draws from member_noise() (run_members does this).

		Returns:
			torch.Tensor: (B, 50, 24) maps
		'''
		summary = self.encoder(window[:, 0] if window.dim() == 4 else window)
		batch_size = summary.shape[0]
		if z is None:
			z = torch.randn(batch_size, self.n_latent, device=summary.device)
		if eps is None:
			eps = torch.randn(batch_size, self.n_spatial, *self.seed_hw, device=summary.device)
		summary = summary + self.zproj(z)
		maps = self.seed(summary).view(-1, self.seed_ch, *self.seed_hw) + self.spatial(eps)
		for stage in self.stages:
			maps = stage(maps, summary)
		maps = self.head(maps)[:, :, :self.out_hw[0], :self.out_hw[1]]		# 52 x 24 -> 50 x 24
		return maps[:, 0]


# =====================================================================================================================
# Fixed member noise (reproducible ensembles)
# =====================================================================================================================

def member_noise_seed(training_seed: int, member_seed: int = 0) -> int:
	'''
	The random seed of the fixed member noise of one trained model: different for every training seed (so the pooled
	models never share noise draws) and for every member_seed.

	Args:
		training_seed (int): the seed the model was trained with
		member_seed (int): 0 gives the default set of members; another value gives a different, equally fixed set (default 0)

	Returns:
		int: the seed
	'''
	return 1_000_003 * int(member_seed) + int(training_seed)


def member_noise(model: NoisyTEMD, n_members: int, seed: int) -> tuple:
	'''
	The fixed noise of n_members members. Drawn on the CPU from torch.Generator(seed), so the same seed gives the same
	members on every machine and device. Member k uses row k for every input time.

	Args:
		model (NoisyTEMD): the model the noise is for (gives the noise sizes)
		n_members (int): number of members
		seed (int): from member_noise_seed

	Returns:
		tuple of torch.Tensor: (z (n_members, n_latent), eps (n_members, n_spatial, 13, 6))
	'''
	generator = torch.Generator().manual_seed(int(seed))
	z = torch.randn(n_members, model.n_latent, generator=generator)
	eps = torch.randn(n_members, model.n_spatial, *model.seed_hw, generator=generator)
	return z, eps


def run_members(model: NoisyTEMD, windows: torch.Tensor, z: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
	'''
	All members of one model for a batch of input windows, member k using noise row k. The windows are repeated once per
	member in one batch, so all members come from a single forward pass.

	Args:
		model (NoisyTEMD): the model
		windows (torch.Tensor): (B, T, F) network inputs
		z, eps (torch.Tensor): the fixed member noise from member_noise

	Returns:
		torch.Tensor: (B, n_members, 50, 24)
	'''
	batch_size, n_members = windows.shape[0], z.shape[0]
	z_for_every_window = z.to(windows.device).repeat(batch_size, 1)			# window b, member k -> row b * n_members + k
	eps_for_every_window = eps.to(windows.device).repeat(batch_size, 1, 1, 1)
	maps = model(windows.repeat_interleave(n_members, 0), z_for_every_window, eps_for_every_window)
	return maps.view(batch_size, n_members, *maps.shape[1:])


def sample_members(model: NoisyTEMD, windows: torch.Tensor, number_of_members: int) -> torch.Tensor:
	'''
	Members with fresh random noise, as during training: every call draws new noise for every member of every window.

	Args:
		model (NoisyTEMD): the model
		windows (torch.Tensor): (B, T, F) or (B, 1, T, F) network inputs
		number_of_members (int): members per window

	Returns:
		torch.Tensor: (B, number_of_members, 50, 24)
	'''
	windows = windows[:, 0] if windows.dim() == 4 else windows
	maps = model(windows.repeat_interleave(number_of_members, 0))								# z and eps drawn fresh
	return maps.view(windows.shape[0], number_of_members, *maps.shape[1:])
