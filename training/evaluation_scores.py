"""
evaluation_scores.py
====================

Scores trained models on the test set, one training seed at a time and with the seeds pooled into one ensemble, and saves
the pooled predictions for the evaluation figures (training/evaluation_figures.py).

	python training/evaluation_scores.py --model sci                    # the seeds in config.json, from training/train.py's outputs
	python training/evaluation_scores.py --model op --seeds 4 8
	python training/evaluation_scores.py --seed-folders A/test B/test --output pooled_folder     # any folders of test predictions

Each seed's predictions are read from <run folder>/seed<seed>/test/ (train.py); all seeds must cover the same test maps.
Pooling puts the members of every seed together into one ensemble (3 seeds x 8 members = 24 members).

Metrics (against the AMPERE maps as they are, over every test map; p = the ensemble mean)
-------
	crps                fair ensemble CRPS per cell
	rmse, corr          of p against AMPERE over all cells
	calib_slope         regression slope of AMPERE on p (1 = magnitudes right, < 1 = predicted too large)
	spread_skill        RMSE of p / RMS ensemble spread (member std with the (M+1)/M finite-ensemble factor);
	                    1 = calibrated, > 1 = overconfident
	cover_range         fraction of cells where AMPERE lies between the lowest and highest member; a calibrated M-member
	                    ensemble gives (M-1)/(M+1) (cover_range_nominal)
	cover90             fraction of cells within p +/- 1.645 x spread (nominal 0.90)
	member_peak         median, over latitude profiles (MLT columns) whose AMPERE peak is >= 1 uA/m^2, of predicted peak
	                    |j| / AMPERE peak |j|, pooled over members; mean_peak: the same for p
	intj_rmse, intj_corr, intj_ratio
	                    integrated current per map (cells with |j| <= 0.1 left out, kA): the mean over members of each
	                    member's integrated current, against AMPERE's; intj_ratio is the median of predicted / AMPERE
	intj_ratio_meanmap  the same ratio for the integrated current of p (lower: averaging members cancels structure)

MLT placement (of p), for all current (|j| > 0.1) and strong current (|j| > tau)
	dawn / dusk centroid shift   current-weighted mean MLT within 00-12 / 12-24, predicted - AMPERE (hours)
	dayside fraction             share of the current in 06-18 MLT (with AMPERE's for comparison)
	rotation                     circular cross-correlation lag of the MLT profile against AMPERE's (hours, positive = later)
	latitude shift               current-weighted mean MLAT, predicted - AMPERE (degrees, positive = poleward)
	Medians over maps, for all maps and by activity (AMPERE integrated current: quiet < p50, moderate p50-p90, active > p90).

Outputs (in <run folder>/pooled/)
-------
	metrics.csv                  one row per seed and one for the pooled ensemble
	mlt_shift.csv                MLT placement, per seed and pooled, by current level and activity
	times.npy, ampere.npy        the test maps
	ensemble_mean.npy            (N, 50, 24) float32 pooled ensemble mean
	ensemble_spread.npy          (N, 50, 24) float32 pooled member std (with the finite-ensemble factor)
	integrated_current.npy       (N, M) float32 integrated current of every pooled member (kA); AMPERE's in
	                             integrated_current_ampere.npy
	members.npy                  (N, M, 50, 24) float16 pooled members, only with --save-members (~15 GB for 3 seeds)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / 'training'))
from ensemble_prediction import INTEGRATION_FLOOR, _row_areas, integrated_current  # noqa: E402

DEFAULT_CONFIG = REPOSITORY / 'config.json'
CHUNK = 2000																	# maps scored at once (with all their members)
NUMBER_OF_LATITUDES, NUMBER_OF_MLT = 50, 24
MLT_CENTRES = np.arange(NUMBER_OF_MLT) + 0.5
STRONG_PEAK = 1.0																# uA/m^2: profiles with an AMPERE peak at least this count for the peak ratio
ACTIVITY = ['quiet', 'moderate', 'active']


def integrated_current_ka(maps: np.ndarray) -> np.ndarray:
	'''Integrated |j| in kA of maps (..., 50, 24) in uA/m^2, cells with |j| <= 0.1 left out (ensemble_prediction.integrated_current).'''
	return integrated_current(maps) * 1e3


def fair_crps(members: np.ndarray, observed_maps: np.ndarray) -> np.ndarray:
	'''
	The fair CRPS per cell, from the sorted members (the pairwise spread term without the M^2 pairs).

	Args:
		members (np.ndarray): (N, M, ...)
		observed_maps (np.ndarray): (N, ...)

	Returns:
		np.ndarray: (N, ...)
	'''
	number_of_members = members.shape[1]
	skill = np.abs(members - observed_maps[:, None]).mean(1)
	ordered = np.sort(members, axis=1)
	rank = np.arange(1, number_of_members + 1).reshape((1, number_of_members) + (1,) * (members.ndim - 2))
	pairwise_sum = ((2 * rank - number_of_members - 1) * ordered).sum(1)			# sum over pairs i < j of |x_i - x_j|
	return skill - pairwise_sum / (number_of_members * (number_of_members - 1))


def peak_ratios(maps: np.ndarray, observed_maps: np.ndarray) -> np.ndarray:
	'''
	Predicted peak |j| / AMPERE peak |j| of every MLT column whose AMPERE peak is >= STRONG_PEAK.

	Args:
		maps (np.ndarray): (N, 50, 24) or members (N, M, 50, 24) (pooled over the members)
		observed_maps (np.ndarray): (N, 50, 24)

	Returns:
		np.ndarray: 1-D array of ratios
	'''
	observed_peak = np.abs(observed_maps).max(-2)													# (N, 24)
	strong = observed_peak >= STRONG_PEAK
	predicted_peak = np.abs(maps).max(-2)															# (N, [M,] 24)
	if predicted_peak.ndim == 3:
		return (predicted_peak / np.maximum(observed_peak, 1e-6)[:, None])[np.broadcast_to(strong[:, None], predicted_peak.shape)]
	return (predicted_peak / np.maximum(observed_peak, 1e-6))[strong]


def mlt_placement(maps: np.ndarray, threshold: float) -> dict:
	'''
	Where the current of each map is: dawn and dusk centroids (MLT, h), dayside fraction, the MLT profile (for the rotation)
	and the latitude centroid (deg), weighting cells by |j| x cell area with cells at or below threshold left out.

	Args:
		maps (np.ndarray): (N, 50, 24)
		threshold (float): uA/m^2

	Returns:
		dict: 'dawn', 'dusk', 'dayside', 'latitude' (N,), 'profile' (N, 24), 'ok' (N,) True if there is current both before
			and after noon
	'''
	weighted = np.where(np.abs(maps) <= threshold, 0, np.abs(maps)) * _row_areas()[:, None]
	per_mlt, per_latitude = weighted.sum(-2), weighted.sum(-1)										# (N, 24), (N, 50)
	total = per_mlt.sum(1) + 1e-9
	dawn = (per_mlt[:, :12] * MLT_CENTRES[:12]).sum(1) / (per_mlt[:, :12].sum(1) + 1e-9)
	dusk = (per_mlt[:, 12:] * MLT_CENTRES[12:]).sum(1) / (per_mlt[:, 12:].sum(1) + 1e-9)
	dayside = per_mlt[:, 6:18].sum(1) / total
	latitude = (per_latitude * (89 - np.arange(NUMBER_OF_LATITUDES))).sum(1) / (per_latitude.sum(1) + 1e-9)
	has_both_sides = (per_mlt[:, :12].sum(1) > 0) & (per_mlt[:, 12:].sum(1) > 0)
	return {'dawn': dawn, 'dusk': dusk, 'dayside': dayside, 'latitude': latitude, 'profile': per_mlt, 'ok': has_both_sides}


def rotation(predicted_profile: np.ndarray, observed_profile: np.ndarray) -> np.ndarray:
	'''
	The circular cross-correlation lag (hours, positive = rotated to later MLT) of each predicted MLT profile against
	AMPERE's, refined to a fraction of an hour with a parabola through the peak.

	Args:
		predicted_profile, observed_profile (np.ndarray): (N, 24)

	Returns:
		np.ndarray: (N,) lags in hours, -12 ... 12
	'''
	predicted_spectrum = np.fft.rfft(predicted_profile - predicted_profile.mean(1, keepdims=True), axis=1)
	observed_spectrum = np.fft.rfft(observed_profile - observed_profile.mean(1, keepdims=True), axis=1)
	correlation = np.fft.irfft(predicted_spectrum * np.conj(observed_spectrum), n=NUMBER_OF_MLT, axis=1)
	best = correlation.argmax(1)
	rows = np.arange(len(best))
	left, centre, right = correlation[rows, (best - 1) % NUMBER_OF_MLT], correlation[rows, best], correlation[rows, (best + 1) % NUMBER_OF_MLT]
	curvature = left - 2 * centre + right
	fraction = np.where(np.abs(curvature) > 1e-12, 0.5 * (left - right) / curvature, 0)
	return (best + fraction + 12) % NUMBER_OF_MLT - 12


class Scores:
	'''
	The scores of one forecast (one seed or the pooled ensemble), collected a chunk of maps at a time.

	Args:
		name (str): the forecast's name in the tables, e.g. 'seed 4'
		tau (float): the strong-current threshold, uA/m^2
	'''

	def __init__(self, name: str, tau: float):
		self.name, self.tau = name, tau
		self.sums = dict.fromkeys(['n', 'squared_error', 'crps', 'spread_squared', 'in_range', 'in_90', 'p', 'y', 'pp', 'yy', 'py'], 0.0)
		self.member_peaks, self.mean_peaks = [], []
		self.member_integrated_current, self.mean_map_integrated_current = [], []
		self.placement = {threshold: [] for threshold in (INTEGRATION_FLOOR, tau)}
		self.number_of_members = None

	def add(self, observed_maps: np.ndarray, members: np.ndarray) -> None:
		'''
		Adds a chunk of maps.

		Args:
			observed_maps (np.ndarray): (n, 50, 24) AMPERE
			members (np.ndarray): (n, M, 50, 24)
		'''
		self.number_of_members = members.shape[1]
		mean = members.mean(1)
		spread = np.sqrt(members.var(1, ddof=1) * (self.number_of_members + 1) / self.number_of_members)
		sums = self.sums
		sums['n'] += observed_maps.size
		sums['squared_error'] += ((mean - observed_maps) ** 2).sum()
		sums['crps'] += fair_crps(members, observed_maps).sum()
		sums['spread_squared'] += (spread ** 2).sum()
		sums['in_range'] += ((observed_maps >= members.min(1)) & (observed_maps <= members.max(1))).sum()
		sums['in_90'] += (np.abs(observed_maps - mean) <= 1.645 * spread).sum()
		sums['p'] += mean.sum()
		sums['y'] += observed_maps.sum()
		sums['pp'] += (mean ** 2).sum()
		sums['yy'] += (observed_maps ** 2).sum()
		sums['py'] += (mean * observed_maps).sum()
		self.member_peaks.append(peak_ratios(members, observed_maps))
		self.mean_peaks.append(peak_ratios(mean, observed_maps))
		self.member_integrated_current.append(integrated_current_ka(members).mean(1))
		self.mean_map_integrated_current.append(integrated_current_ka(mean))
		for threshold in self.placement:
			self.placement[threshold].append(mlt_placement(mean, threshold))

	def result(self, ampere_integrated_current: np.ndarray) -> dict:
		'''
		The metrics (see the module docstring).

		Args:
			ampere_integrated_current (np.ndarray): (N,) AMPERE's integrated current, kA

		Returns:
			dict: one row of metrics.csv
		'''
		sums = self.sums
		n = sums['n']
		variance_p, variance_y = sums['pp'] / n - (sums['p'] / n) ** 2, sums['yy'] / n - (sums['y'] / n) ** 2
		covariance = sums['py'] / n - sums['p'] * sums['y'] / n ** 2
		member_total = np.concatenate(self.member_integrated_current)
		mean_map_total = np.concatenate(self.mean_map_integrated_current)
		return {'forecast': self.name, 'members': self.number_of_members,
				'crps': sums['crps'] / n, 'rmse': np.sqrt(sums['squared_error'] / n), 'corr': covariance / np.sqrt(variance_p * variance_y),
				'calib_slope': covariance / variance_p, 'spread_skill': np.sqrt(sums['squared_error'] / n) / np.sqrt(sums['spread_squared'] / n),
				'cover90': sums['in_90'] / n,
				'member_peak': np.median(np.concatenate(self.member_peaks)), 'mean_peak': np.median(np.concatenate(self.mean_peaks)),
				'intj_rmse': np.sqrt(((member_total - ampere_integrated_current) ** 2).mean()),
				'intj_corr': np.corrcoef(member_total, ampere_integrated_current)[0, 1],
				'intj_ratio': np.median(member_total / np.maximum(ampere_integrated_current, 1e-9)),
				'intj_ratio_meanmap': np.median(mean_map_total / np.maximum(ampere_integrated_current, 1e-9)),
				'cover_range': sums['in_range'] / n,
				'cover_range_nominal': (self.number_of_members - 1) / (self.number_of_members + 1)}

	def placement_rows(self, observed_placement: dict, activity: np.ndarray) -> list:
		'''
		The MLT placement of this forecast against AMPERE.

		Args:
			observed_placement (dict): {threshold: mlt_placement of the AMPERE maps}
			activity (np.ndarray): (N,) 0 quiet, 1 moderate, 2 active

		Returns:
			list of dict: rows of mlt_shift.csv
		'''
		rows = []
		for threshold, chunks in self.placement.items():
			predicted = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
			reference = observed_placement[threshold]
			lag = rotation(predicted['profile'], reference['profile'])
			usable = predicted['ok'] & reference['ok']
			for level in range(4):
				keep = usable & ((activity == level) if level < 3 else True)
				rows.append({'forecast': self.name,
							 'current': 'all (|j| > 0.1)' if threshold == INTEGRATION_FLOOR else f'strong (|j| > {threshold:.2f})',
							 'activity': ACTIVITY[level] if level < 3 else 'all', 'maps': int(keep.sum()),
							 'dawn centroid shift (h)': np.median(predicted['dawn'][keep] - reference['dawn'][keep]),
							 'dusk centroid shift (h)': np.median(predicted['dusk'][keep] - reference['dusk'][keep]),
							 'dayside fraction': np.median(predicted['dayside'][keep]),
							 'AMPERE dayside fraction': np.median(reference['dayside'][keep]),
							 'rotation (h)': np.median(lag[keep]),
							 'latitude shift (deg)': np.median(predicted['latitude'][keep] - reference['latitude'][keep])})
		return rows


def pool_seeds(seed_folders, output_folder, seed_names=None, save_members: bool = False, verbose: bool = True) -> tuple:
	'''
	Scores every seed and the seeds pooled into one ensemble, and writes the pooled folder (see the module docstring).

	Args:
		seed_folders (list of Path): each seed's test-prediction folder (times.npy, ampere.npy, members.npy, run_info.json)
		output_folder (Path): where the pooled outputs go
		seed_names (list of str, optional): the names in the tables (default: 'seed <seed>' from each run_info.json)
		save_members (bool): also save every pooled member (large) (default False)
		verbose (bool): print the tables (default True)

	Returns:
		tuple: (metrics DataFrame, MLT placement DataFrame)
	'''
	seed_folders = [Path(folder) for folder in seed_folders]
	output_folder = Path(output_folder)
	output_folder.mkdir(parents=True, exist_ok=True)

	# Each seed's predictions, memory-mapped
	times = np.load(seed_folders[0] / 'times.npy', allow_pickle=True).astype('datetime64[m]')
	ampere = np.load(seed_folders[0] / 'ampere.npy', mmap_mode='r')
	members_by_seed, run_infos = [], []
	for folder in seed_folders:
		if not np.array_equal(np.load(folder / 'times.npy', allow_pickle=True).astype('datetime64[m]'), times):
			raise ValueError(f'{folder} covers different test maps from {seed_folders[0]}; the seeds cannot be pooled.')
		members_by_seed.append(np.load(folder / 'members.npy', mmap_mode='r'))
		run_infos.append(json.loads((folder / 'run_info.json').read_text()))
	seed_names = seed_names or [f"seed {info['seed']}" for info in run_infos]
	tau = run_infos[0]['tau']
	number_of_maps = len(times)
	number_pooled = sum(members.shape[1] for members in members_by_seed)
	if verbose:
		print(f'{len(seed_folders)} seeds, {number_of_maps:,} test maps, {number_pooled} pooled members, tau {tau:.3f}')

	np.save(output_folder / 'times.npy', times)
	np.save(output_folder / 'ampere.npy', np.asarray(ampere))
	pooled_mean = np.lib.format.open_memmap(output_folder / 'ensemble_mean.npy', mode='w+', dtype=np.float32, shape=(number_of_maps, 50, 24))
	pooled_spread = np.lib.format.open_memmap(output_folder / 'ensemble_spread.npy', mode='w+', dtype=np.float32, shape=(number_of_maps, 50, 24))
	pooled_totals = np.lib.format.open_memmap(output_folder / 'integrated_current.npy', mode='w+', dtype=np.float32, shape=(number_of_maps, number_pooled))
	pooled_members_file = (np.lib.format.open_memmap(output_folder / 'members.npy', mode='w+', dtype=np.float16, shape=(number_of_maps, number_pooled, 50, 24))
						   if save_members else None)

	# Every seed and the pooled ensemble, a chunk of maps at a time
	seed_scores = [Scores(name, tau) for name in seed_names]
	pooled_scores = Scores(f'pooled ({len(seed_folders)} seeds)', tau)
	ampere_totals, observed_chunks = [], []
	for start in range(0, number_of_maps, CHUNK):
		stop = min(start + CHUNK, number_of_maps)
		observed_maps = np.asarray(ampere[start:stop], dtype=np.float32)
		ampere_totals.append(integrated_current_ka(observed_maps))
		observed_chunks.append({threshold: mlt_placement(observed_maps, threshold) for threshold in (INTEGRATION_FLOOR, tau)})
		chunk_members = [np.asarray(members[start:stop], dtype=np.float32) for members in members_by_seed]
		for scores, members in zip(seed_scores, chunk_members):
			scores.add(observed_maps, members)
		pooled = np.concatenate(chunk_members, axis=1)												# (n, M, 50, 24)
		pooled_scores.add(observed_maps, pooled)
		pooled_mean[start:stop] = pooled.mean(1)
		pooled_spread[start:stop] = np.sqrt(pooled.var(1, ddof=1) * (number_pooled + 1) / number_pooled)
		pooled_totals[start:stop] = integrated_current_ka(pooled)
		if save_members:
			pooled_members_file[start:stop] = pooled.astype(np.float16)
		if verbose and (start // CHUNK) % 20 == 0:
			print(f'  scored {stop:,} / {number_of_maps:,} maps', flush=True)

	ampere_totals = np.concatenate(ampere_totals)
	np.save(output_folder / 'integrated_current_ampere.npy', ampere_totals.astype(np.float32))
	for memmap in (pooled_mean, pooled_spread, pooled_totals) + ((pooled_members_file,) if save_members else ()):
		memmap.flush()

	all_scores = seed_scores + ([pooled_scores] if len(seed_folders) > 1 else [])
	metrics = pd.DataFrame([scores.result(ampere_totals) for scores in all_scores])
	metrics.to_csv(output_folder / 'metrics.csv', index=False)

	observed_placement = {threshold: {key: np.concatenate([chunk[threshold][key] for chunk in observed_chunks]) for key in observed_chunks[0][threshold]}
						  for threshold in (INTEGRATION_FLOOR, tau)}
	activity = np.digitize(ampere_totals, np.percentile(ampere_totals, [50, 90]))
	placement = pd.DataFrame([row for scores in all_scores for row in scores.placement_rows(observed_placement, activity)])
	placement.to_csv(output_folder / 'mlt_shift.csv', index=False)

	if verbose:
		pd.set_option('display.width', 250)
		print(metrics.round(4).to_string(index=False))
		print()
		print(placement[placement.activity == 'all'].round(3).to_string(index=False))
		print(f'\nSaved to {output_folder}')
	return metrics, placement


def main():
	parser = argparse.ArgumentParser(description='Score trained models per seed and pooled (see the module docstring).')
	parser.add_argument('--model', default=None, help="a model in config.json 'models', e.g. sci or op")
	parser.add_argument('--seeds', type=int, nargs='+', default=None, help="default: config.json training.seeds")
	parser.add_argument('--seed-folders', nargs='+', default=None, help='test-prediction folders to pool instead of --model')
	parser.add_argument('--output', default=None, help='pooled output folder (default: <run folder>/pooled)')
	parser.add_argument('--save-members', action='store_true', help='also save every pooled member (large)')
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	arguments = parser.parse_args()

	if arguments.seed_folders:
		if not arguments.output:
			parser.error('--seed-folders needs --output')
		pool_seeds(arguments.seed_folders, arguments.output, save_members=arguments.save_members)
		return
	if not arguments.model:
		parser.error('give --model or --seed-folders')
	config = json.loads(Path(arguments.config).read_text())
	seeds = arguments.seeds or config['training']['seeds']
	model_folder = Path(arguments.config).parent / config['training']['output_folder'] / arguments.model
	pool_seeds([model_folder / f'seed{seed}' / 'test' for seed in seeds], arguments.output or model_folder / 'pooled', save_members=arguments.save_members)


if __name__ == '__main__':
	main()
