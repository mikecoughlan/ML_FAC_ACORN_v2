"""
losses.py
=========

The training loss of the ACORN v2 ensembles. Running the trained models does not need it.

The loss scores all M members of each input together, members (B, M, 50, 24) against the AMPERE map (B, 50, 24):

	loss = lambda_CRPS * observation-weighted fair CRPS         every grid cell, all members together
	     + lambda_ES   * energy score of each MLT column        whole 50-point latitude profiles, all members together
	     + lambda_amp  * AMSE amplitude term                    each member against AMPERE, per 2-hour MLT sector
	     + lambda_dec  * AMSE decorrelation term                each member against AMPERE, per 2-hour MLT sector

The released models used lambda_CRPS = 0.771, lambda_ES = 4.0, lambda_amp = 17.0 and lambda_dec = 3.0 (the defaults below).

Term by term
------------
Fair CRPS (per cell)
	mean_m |x_m - y|  -  1/2 mean_{m != m'} |x_m - x_m'|
	The first part rewards members close to AMPERE, the second rewards members that differ from each other. The best score
	therefore comes from members that are a sample of plausible values, not copies of the blurred average. "Fair" means
	the spread part is the unbiased version for a finite ensemble.

Observation weighting (CRPS only)
	Each cell's CRPS is multiplied by a weight that depends on the observed |AMPERE| value y:
		w = 1                                             for |y| <= tau
		w = obs_ramp_start + obs_ramp_slope (|y| - tau)   for |y| >  tau
	tau is the 95th percentile of |y| over the training maps (0.323 uA/m^2), so the rare strong currents count much more
	than the many near-zero cells.

Energy score (per MLT column)
	The multivariate version of the CRPS: the same skill-minus-half-spread form, with |.| replaced by the Euclidean norm of
	the difference between whole 50-point latitude profiles (divided by sqrt(50), to put it on a per-cell scale). It asks
	each member to be a plausible whole profile, not only right cell by cell.

AMSE amplitude and decorrelation (Subich et al. 2025), per member, per MLT sector
	Fourier-transform every MLT column along latitude (wavenumbers k = 0 ... 25). Within each MLT sector (12 two-hour
	sectors) sum the power of the member P_x(k), of AMPERE P_y(k), and their cross-spectrum C(k). Then per sector and k:
		amplitude      (sqrt(P_x) - sqrt(P_y))^2                the right amount of structure at each latitude scale
		decorrelation  2 max(P_x, P_y) (1 - C / sqrt(P_x P_y))  that structure in the right place
	A blurred member lacks power at high k and pays the amplitude term wherever its features are, so members stay sharp.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn

LATITUDE_AXIS = -2									# maps are (..., MLAT, MLT)


def pairwise_mean(members: torch.Tensor, distance: Callable) -> torch.Tensor:
	'''
	The mean of distance(member_i, member_j) over all pairs of different members.

	Args:
		members (torch.Tensor): (B, M, ...)
		distance (callable): takes two (B, ...) tensors and returns a tensor

	Returns:
		torch.Tensor: the mean over the M (M - 1) / 2 pairs, the shape distance returns
	'''
	n_members = members.shape[1]
	pair_total = 0.0
	for first in range(n_members):
		for second in range(first + 1, n_members):
			pair_total = pair_total + distance(members[:, first], members[:, second])
	return pair_total / (n_members * (n_members - 1) / 2)


class AMSESector(nn.Module):
	'''
	The AMSE amplitude and decorrelation terms of one map per input, within MLT sectors.

	Args:
		n_sectors (int): MLT sectors (default 12, two hours each); must divide n_mlt
		n_mlt (int): MLT columns of the maps (default 24)
		eps (float): small number that keeps square roots and divisions finite (default 1e-8)
	'''

	def __init__(self, n_sectors: int = 12, n_mlt: int = 24, eps: float = 1e-8):
		super().__init__()
		if n_mlt % n_sectors != 0:
			raise ValueError(f'n_sectors must divide the {n_mlt} MLT columns evenly; got {n_sectors}.')
		self.n_sectors, self.n_mlt, self.eps = n_sectors, n_mlt, eps

	def parts(self, predicted_maps: torch.Tensor, observed_maps: torch.Tensor) -> dict:
		'''
		Args:
			predicted_maps (torch.Tensor): (B, 50, 24), one map per input (one member)
			observed_maps (torch.Tensor): (B, 50, 24), AMPERE

		Returns:
			dict: {'amp': scalar, 'decorr': scalar}, each divided by the number of grid cells
		'''
		# Fourier transform of every MLT column along latitude: (B, 26 wavenumbers, 24 MLT), complex
		predicted_spectrum = torch.fft.rfft(predicted_maps, dim=LATITUDE_AXIS, norm='ortho')
		observed_spectrum = torch.fft.rfft(observed_maps, dim=LATITUDE_AXIS, norm='ortho')

		# Sum over the MLT columns of each sector: (B, K, 24) -> (B, K, n_sectors)
		def sector_sum(values):
			return values.reshape(*values.shape[:-1], self.n_sectors, -1).sum(-1)
		predicted_power = sector_sum(predicted_spectrum.real ** 2 + predicted_spectrum.imag ** 2)
		observed_power = sector_sum(observed_spectrum.real ** 2 + observed_spectrum.imag ** 2)
		cross_power = sector_sum(predicted_spectrum.real * observed_spectrum.real + predicted_spectrum.imag * observed_spectrum.imag)

		coherence = cross_power / torch.sqrt(predicted_power * observed_power + self.eps)
		amplitude = (torch.sqrt(predicted_power + self.eps) - torch.sqrt(observed_power + self.eps)) ** 2
		decorrelation = 2 * torch.maximum(predicted_power, observed_power) * (1 - coherence)

		number_of_cells = observed_maps.shape[-1] * observed_maps.shape[-2]
		return {'amp': amplitude.sum((-2, -1)).mean() / number_of_cells, 'decorr': decorrelation.sum((-2, -1)).mean() / number_of_cells}


class EnsembleLoss(nn.Module):
	'''
	The full training loss (see the module docstring).

	Args:
		tau (float): strong-current threshold of the CRPS weighting, uA/m^2 (default 0.3232, the 95th percentile of |AMPERE|
			over the training maps)
		lambda_crps (float): weight of the CRPS term (default 0.771)
		lambda_energy_score (float): weight of the energy score term (default 4.0)
		lambda_amse_amplitude (float): weight of the AMSE amplitude term (default 17.0)
		lambda_amse_decorrelation (float): weight of the AMSE decorrelation term (default 3.0)
		amse_sectors (int): MLT sectors of the AMSE terms (default 12, two hours each)
		obs_ramp_start (float): CRPS weight just above tau (default 19.0)
		obs_ramp_slope (float): growth of the CRPS weight per uA/m^2 above tau (default 26.7)
	'''

	def __init__(self, tau: float = 0.3231561779975891, lambda_crps: float = 0.771, lambda_energy_score: float = 4.0,
				 lambda_amse_amplitude: float = 17.0, lambda_amse_decorrelation: float = 3.0, amse_sectors: int = 12,
				 obs_ramp_start: float = 19.0, obs_ramp_slope: float = 26.7):
		super().__init__()
		self.tau = float(tau)
		self.lambda_crps, self.lambda_energy_score = lambda_crps, lambda_energy_score
		self.lambda_amse_amplitude, self.lambda_amse_decorrelation = lambda_amse_amplitude, lambda_amse_decorrelation
		self.obs_ramp_start, self.obs_ramp_slope = obs_ramp_start, obs_ramp_slope
		self.amse = AMSESector(n_sectors=amse_sectors)

	def forward(self, members: torch.Tensor, observed_maps: torch.Tensor, return_parts: bool = False):
		'''
		Args:
			members (torch.Tensor): (B, M, 50, 24), all members of each input
			observed_maps (torch.Tensor): (B, 50, 24), AMPERE
			return_parts (bool): also return the four terms (default False)

		Returns:
			torch.Tensor: the scalar loss; with return_parts, (loss, {'crps', 'energy_score', 'amse_amplitude',
				'amse_decorrelation'})
		'''
		# Fair CRPS per cell, weighted by the observed value
		skill = (members - observed_maps[:, None]).abs().mean(1)
		spread = pairwise_mean(members, lambda first, second: (first - second).abs())
		above_threshold = observed_maps.abs() - self.tau
		weight = torch.where(above_threshold > 0, self.obs_ramp_start + self.obs_ramp_slope * above_threshold, torch.ones_like(observed_maps))
		crps = (weight * (skill - 0.5 * spread)).mean()

		# Energy score per MLT column (whole latitude profiles), on a per-cell scale
		def profile_norm(difference):
			return torch.sqrt((difference ** 2).sum(LATITUDE_AXIS) + 1e-8) / np.sqrt(observed_maps.shape[LATITUDE_AXIS])
		energy_skill = profile_norm(members - observed_maps[:, None]).mean(1)
		energy_spread = pairwise_mean(members, lambda first, second: profile_norm(first - second))
		energy_score = (energy_skill - 0.5 * energy_spread).mean()

		# AMSE amplitude and decorrelation, each member against AMPERE
		member_parts = [self.amse.parts(members[:, member], observed_maps) for member in range(members.shape[1])]
		amse_amplitude = torch.stack([parts['amp'] for parts in member_parts]).mean()
		amse_decorrelation = torch.stack([parts['decorr'] for parts in member_parts]).mean()

		total = (self.lambda_crps * crps + self.lambda_energy_score * energy_score
				 + self.lambda_amse_amplitude * amse_amplitude + self.lambda_amse_decorrelation * amse_decorrelation)
		if return_parts:
			return total, {'crps': crps.detach(), 'energy_score': energy_score.detach(),
						   'amse_amplitude': amse_amplitude.detach(), 'amse_decorrelation': amse_decorrelation.detach()}
		return total
