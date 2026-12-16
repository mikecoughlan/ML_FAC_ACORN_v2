"""
losses.py
=========

The loss the ACORN v2 ensembles were trained with. It is NOT needed to run the models; it is included so the training
objective is documented and can be reused for fine-tuning or retraining.

The loss scores all M members of each input together (members (B, M, 50, 24) against the AMPERE map (B, 50, 24)):

    loss = lambda_CRPS * observation-weighted fair CRPS         every grid cell, all members together
         + lambda_ES   * energy score of each MLT column        whole 50-point latitude profiles, all members together
         + lambda_amp  * AMSE amplitude term                    each member against AMPERE, per 2-hour MLT sector
         + lambda_dec  * AMSE decorrelation term                each member against AMPERE, per 2-hour MLT sector

with the released weights lambda_CRPS = 0.771, lambda_ES = 4.0, lambda_amp = 17.0, lambda_dec = 3.0.

Term by term
------------
Fair CRPS (per cell)
    mean_m |x_m - y|  -  1/2 mean_{m != m'} |x_m - x_m'|
    The first part rewards members close to AMPERE, the second rewards members that differ from each other, so the
    best score comes from members that are a sample of plausible values rather than copies of the blurred average.
    "Fair" means the spread part is the unbiased version for a finite ensemble.

Observation weighting (CRPS only)
    Each cell's CRPS is multiplied by a weight that depends on the observed |AMPERE| value y:
        w = 1                                             for |y| <= tau
        w = obs_ramp_start + obs_ramp_slope (|y| - tau)   for |y| >  tau
    tau is the 95th percentile of |y| over the training maps (0.323 uA/m^2). Rare strong currents therefore count much
    more than the many near-zero cells.

Energy score (per MLT column)
    The multivariate version of the CRPS: the same skill-minus-half-spread form, with |.| replaced by the Euclidean
    norm of the difference between whole 50-point latitude profiles (divided by sqrt(50), so it is on a per-cell scale).
    It asks each member to be a plausible whole profile, not just right cell by cell.

AMSE amplitude and decorrelation (Subich et al. 2025), per member, per MLT sector
    Fourier-transform every MLT column along latitude (wavenumbers k = 0 ... 25). Within each MLT sector (12 two-hour
    sectors) sum the power of the member P_x(k), of AMPERE P_y(k), and their cross-spectrum C(k). Then per sector and k:
        amplitude      (sqrt(P_x) - sqrt(P_y))^2                the right amount of structure at each latitude scale
        decorrelation  2 max(P_x, P_y) (1 - C / sqrt(P_x P_y))  that structure in the right place
    A blurred member lacks power at high k and pays the amplitude term wherever its features are, so members stay sharp.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

LAT_DIM = -2   # maps are (..., MLAT, MLT)


def pairwise_mean(members: torch.Tensor, distance) -> torch.Tensor:
    """Mean of distance(member_m, member_m') over all pairs m != m'; members is (B, M, ...)."""
    n_members = members.shape[1]
    total = 0.0
    for i in range(n_members):
        for j in range(i + 1, n_members):
            total = total + distance(members[:, i], members[:, j])
    return total / (n_members * (n_members - 1) / 2)


class AMSESector(nn.Module):
    """AMSE amplitude and decorrelation terms of one map per input, within MLT sectors. parts() returns both."""

    def __init__(self, n_sectors: int = 12, n_mlt: int = 24, eps: float = 1e-8):
        super().__init__()
        if n_mlt % n_sectors != 0:
            raise ValueError(f'n_sectors must divide the {n_mlt} MLT columns evenly; got {n_sectors}.')
        self.n_sectors, self.n_mlt, self.eps = n_sectors, n_mlt, eps

    def parts(self, pred: torch.Tensor, y: torch.Tensor) -> dict:
        """pred, y (B, 50, 24) -> {'amp': scalar, 'decorr': scalar}, each divided by the number of grid cells."""
        # Fourier transform of every MLT column along latitude: (B, 26 wavenumbers, 24 MLT), complex
        X = torch.fft.rfft(pred, dim=LAT_DIM, norm='ortho')
        Y = torch.fft.rfft(y, dim=LAT_DIM, norm='ortho')

        # sum over the MLT columns of each sector: (B, K, 24) -> (B, K, n_sectors)
        sector_sum = lambda v: v.reshape(*v.shape[:-1], self.n_sectors, -1).sum(-1)
        power_pred = sector_sum(X.real ** 2 + X.imag ** 2)
        power_obs = sector_sum(Y.real ** 2 + Y.imag ** 2)
        cross = sector_sum(X.real * Y.real + X.imag * Y.imag)

        coherence = cross / torch.sqrt(power_pred * power_obs + self.eps)
        amplitude = (torch.sqrt(power_pred + self.eps) - torch.sqrt(power_obs + self.eps)) ** 2
        decorrelation = 2 * torch.maximum(power_pred, power_obs) * (1 - coherence)

        n_cells = y.shape[-1] * y.shape[-2]
        return {'amp': amplitude.sum((-2, -1)).mean() / n_cells, 'decorr': decorrelation.sum((-2, -1)).mean() / n_cells}


class EnsembleLoss(nn.Module):
    """
    The full training loss.

    Parameters
    ----------
    tau : strong-current threshold for the CRPS weighting (0.323 uA/m^2 for the released models)
    lambda_crps, lambda_energy_score, lambda_amse_amplitude, lambda_amse_decorrelation : weights of the four terms
    amse_sectors : number of MLT sectors for the AMSE terms (12 = two-hour sectors)
    obs_ramp_start, obs_ramp_slope : CRPS weight just above tau, and how fast it grows with |y| - tau
    """

    def __init__(self, tau: float = 0.3231561779975891, lambda_crps: float = 0.771, lambda_energy_score: float = 4.0,
                 lambda_amse_amplitude: float = 17.0, lambda_amse_decorrelation: float = 3.0, amse_sectors: int = 12,
                 obs_ramp_start: float = 19.0, obs_ramp_slope: float = 26.7):
        super().__init__()
        self.tau = float(tau)
        self.lambda_crps, self.lambda_energy_score = lambda_crps, lambda_energy_score
        self.lambda_amse_amplitude, self.lambda_amse_decorrelation = lambda_amse_amplitude, lambda_amse_decorrelation
        self.obs_ramp_start, self.obs_ramp_slope = obs_ramp_start, obs_ramp_slope
        self.amse = AMSESector(n_sectors=amse_sectors)

    def forward(self, members: torch.Tensor, y: torch.Tensor, return_parts: bool = False):
        """members (B, M, 50, 24), y (B, 50, 24) -> scalar loss (and its four parts if return_parts)."""

        # fair CRPS per cell, weighted by the observed value
        skill = (members - y[:, None]).abs().mean(1)
        spread = pairwise_mean(members, lambda a, b: (a - b).abs())
        excess = y.abs() - self.tau
        weight = torch.where(excess > 0, self.obs_ramp_start + self.obs_ramp_slope * excess, torch.ones_like(y))
        crps = (weight * (skill - 0.5 * spread)).mean()

        # energy score per MLT column (whole latitude profiles), on a per-cell scale
        profile_norm = lambda d: torch.sqrt((d ** 2).sum(LAT_DIM) + 1e-8) / np.sqrt(y.shape[LAT_DIM])
        es_skill = profile_norm(members - y[:, None]).mean(1)
        es_spread = pairwise_mean(members, lambda a, b: profile_norm(a - b))
        energy_score = (es_skill - 0.5 * es_spread).mean()

        # AMSE amplitude and decorrelation, each member against AMPERE
        per_member = [self.amse.parts(members[:, m], y) for m in range(members.shape[1])]
        amse_amplitude = torch.stack([p['amp'] for p in per_member]).mean()
        amse_decorrelation = torch.stack([p['decorr'] for p in per_member]).mean()

        total = (self.lambda_crps * crps + self.lambda_energy_score * energy_score
                 + self.lambda_amse_amplitude * amse_amplitude + self.lambda_amse_decorrelation * amse_decorrelation)
        if return_parts:
            return total, {'crps': crps.detach(), 'energy_score': energy_score.detach(),
                           'amse_amplitude': amse_amplitude.detach(), 'amse_decorrelation': amse_decorrelation.detach()}
        return total
