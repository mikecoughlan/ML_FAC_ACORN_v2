"""
evaluation_figures.py
=====================

The ACORN v2 evaluation figures and tables: ACORN Sci and Op (the pooled ensembles of training/evaluation_scores.py) against
AMPERE on the test set, optionally with other models for comparison.

	python training/evaluation_figures.py                                  # Sci and Op, from training_data/runs/<model>/
	python training/evaluation_figures.py --previous outputs/results_kunduri_sci_v2test \\
	                                      --mage ~/data/mage_may_2023 --mage-cache outputs/mage_may_2023.npz \\
	                                      --original-acorn outputs/acorn_sci_results.pkl --formats png pdf

Models
------
	ACORN Sci / Op      <run folder>/<model>/pooled/ (evaluation_scores.py): ensemble mean, spread and each member's integrated
	                    current. The member ranges on the latitude profiles and the calibration use each seed's members
	                    (<run folder>/<model>/seed<seed>/test/members.npy).
	--previous FOLDER   the previous ML-FAC model (Kunduri et al.) as a folder of times.npy (N,) and mean.npy (N, 50, 24)
	--mage FOLDER       a CCMC MAGE/IE run (point-data text files); parsed once into --mage-cache. Its figures are made on
	                    the times it covers (May 2023), with its integrated current on its own grid
	--original-acorn    the original ACORN's results pickle ({time: {'ampere', 'predicted'}}): an extra set of figures
	                    (prefix v1_) on the test maps it shares with the others
Every model is scored on the test maps all of them have (printed at the start).

Noise floor: every current-density map (AMPERE, each model's mean map and members) has |j| < 0.1 uA/m^2 set to 0 before
any figure or score; the ensemble spread is left as stored. The integrated current leaves out cells with |j| <= 0.1.

Storms: config.json training.test_storms, each from STORM_DAYS_BEFORE days before to STORM_DAYS_AFTER days after.

Colours ("Forest"): each model has one hue (MODEL_COLOURS) used for its lines and for every colour scale of its panels
(2-D histograms, per-cell and regional metrics); FAC maps are bwr, spread maps Purples.

Outputs (in --output, default training_data/runs/figures/)
-------
	metrics.csv, metrics_by_month.csv          per-cell RMSE / correlation / normalised RMSE and integrated-current scores
	scores_bootstrap*.csv                      block-bootstrap ranges (6-hour blocks) of correlation and NRMSE
	calibration_table.csv, regional_metrics.csv
	intj_<storm>.png, intj_storms_stacked.png, intj_may_2023.png     integrated current (ensemble mean, 5-95 % of members)
	polar_<storm>.png, polar_may_2023_samples.png                    polar maps: AMPERE, each model's mean and spread
	scatter_{integrated,fac,combined}[_<storm>].png                  predicted against AMPERE (2-D histograms)
	corr_polar.png, nrmse_polar.png                                  per-cell correlation and normalised RMSE
	calibration[_<storm>].png, reliability_subsets.png               PIT, coverage, spread-skill
	keogram_<storm>_<field>.png                                      MLAT against time at MLT 0, 6, 12, 18
	mean_maps.png, conditional_BZ_GSM.png, conditional_BY_GSM.png    mean maps (first storm, all maps; by IMF Bz / By)
	regional_metrics_<subset>.png, region_ts_<storm>.png             HSS of 12 regions, regional mean |FAC| through storms
	profile_<time>_mlt19.png                                         latitude profiles with the member ranges
"""

from __future__ import annotations

import argparse
import copy
import functools
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib

if __name__ == '__main__':
	matplotlib.use('Agg')														# no display needed when run as a script
import matplotlib as mpl
import matplotlib.colors as colors
import matplotlib.dates as mdates
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import find_peaks
from scipy.special import ndtr

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / 'training'))
from data_prep import read_minute_file  # noqa: E402
from evaluation_scores import integrated_current_ka  # noqa: E402

DEFAULT_CONFIG = REPOSITORY / 'config.json'
NUMBER_OF_LATITUDES, NUMBER_OF_MLT = 50, 24
MLAT_VALUES = 90 - np.arange(1, NUMBER_OF_LATITUDES + 1)						# row 0 = 89 deg ... row 49 = 40 deg
CHUNK = 5000																	# maps read at a time
NOISE_FLOOR = 0.1																# uA/m^2; None turns it off

# Models and colours
PREVIOUS = 'Previous ML-FAC'														# display name of the Kunduri et al. model
ORIGINAL_ACORN = 'ACORN (original) Sci'
MODEL_COLOURS = {'ACORN Sci': '#2f7c4f', 'ACORN Op': '#a6611a', PREVIOUS: '#3a6fb0', ORIGINAL_ACORN: '#8c510a', 'MAGE': '#b5446e'}
LINESTYLES = {}																	# model name -> line style; others solid

# Text sizes
FONT_SIZES = {'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
			  'legend.fontsize': 12, 'figure.titlesize': 18}
POLAR_TICK_SIZE = 11
LEGEND_LINE_WIDTH = 4															# sample lines in legends, thicker than the plotted lines

# Scales. Line plots: y up to AMPERE_SCALE_FACTOR x AMPERE's maximum. FAC colour scales: linear over every panel, unless one
# model's largest value is more than OUTLIER_RATIO x the next one's; then linear up to LINEAR_MARGIN x the ACORN models'
# largest value and logarithmic beyond (LOG_LINSCALE: decades of colour bar the linear part takes).
AMPERE_SCALE_FACTOR = 1.25
OUTLIER_RATIO = 3.0
LINEAR_MARGIN = 1.1
LOG_LINSCALE = 2.0
SATURATE = {'2024-05': [PREVIOUS]}												# storm -> models left out of its colour scales
HALO = [patheffects.withStroke(linewidth=2.2, foreground='white')]

# Analysis settings
STORM_DAYS_BEFORE, STORM_DAYS_AFTER = 1, 3
FAC_SCATTER_LIMIT = 5.0															# uA/m^2, both axes of the per-cell 2-D histograms
FAC_HISTOGRAM_BINS = np.linspace(-FAC_SCATTER_LIMIT, FAC_SCATTER_LIMIT, 101)
HSS_WINDOW_MINUTES = 10															# regional means averaged over 10-minute blocks
PERCENTILES = {'p50': 50, 'p75': 75, 'p90': 90, 'p99': 99}						# HSS thresholds: AMPERE percentiles
KEOGRAM_MLTS = [0, 6, 12, 18]
PROFILE_MLT = 19
CONDITION_SPLITS = [-2, 2]														# nT
MAY_START, MAY_END = '2023-05-05 00:00', '2023-05-09 00:00'
SAMPLE_TIMES = ['2023-05-06 04:00', '2023-05-06 12:00', '2023-05-07 08:00', '2023-05-08 01:30']
MARK_POLAR_TIMES = ['2023-05']													# storms whose integrated-current plots mark their polar-map times
PROFILE_TIMES = ['2023-05-06 04:00', '2023-01-05 19:58']							# extra latitude profiles
BOOTSTRAP_RESAMPLES, BOOTSTRAP_BLOCK_HOURS, BOOTSTRAP_SEED = 2000, 6, 0
CALIBRATION_MAX_MAPS = 30000
NOMINAL_INTERVALS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
PIT_BINS = np.linspace(0, 1, 21)
COVERAGE_EDGES = np.linspace(0, 0.5, 201)
MAGE_AVERAGE_MINUTES = (-5, 4)													# MAGE averaged over t-5 ... t+4 min (AMPERE maps are 10-min averages)
EARTH_RADIUS = 6371200

# The 12 regions: R0 (80-90), R1 (70-79), R2 (50-69 deg MLAT) x dayside, dusk, nightside, dawn
REGIONS = [{'mlat_low': low, 'mlat_high': high, 'mlt_start': start, 'mlt_end': end, 'label': f'{ring} {sector}'}
		   for ring, low, high in (('R0', 80.0, 90.0), ('R1', 70.0, 79.0), ('R2', 50.0, 69.0))
		   for sector, start, end in (('Dayside', 9, 14), ('Dusk', 15, 20), ('Nightside', 21, 2), ('Dawn', 3, 8))]


def apply_floor(maps) -> np.ndarray:
	'''maps as float32 with |j| < NOISE_FLOOR set to 0 (unchanged when NOISE_FLOOR is None).'''
	maps = np.asarray(maps, dtype=np.float32)
	return maps if NOISE_FLOOR is None else np.where(np.abs(maps) < NOISE_FLOOR, np.float32(0), maps)


def region_rows_columns(region: dict) -> tuple:
	'''The grid rows (row 0 = pole) and MLT columns of a region.'''
	rows = list(range(int(90 - region['mlat_high']), min(int(90 - region['mlat_low']), NUMBER_OF_LATITUDES - 1) + 1))
	start, end = int(region['mlt_start']) % NUMBER_OF_MLT, int(region['mlt_end']) % NUMBER_OF_MLT
	columns = list(range(start, end + 1)) if start <= end else list(range(start, NUMBER_OF_MLT)) + list(range(0, end + 1))
	return rows, columns


def chunks(number_of_maps: int):
	'''Positions 0 ... number_of_maps - 1, CHUNK at a time.'''
	for start in range(0, number_of_maps, CHUNK):
		yield np.arange(start, min(start + CHUNK, number_of_maps))


def heidke_skill_score(observed: np.ndarray, predicted: np.ndarray, threshold: float) -> float:
	'''The Heidke skill score of exceeding threshold.'''
	observed_yes, predicted_yes = observed >= threshold, predicted >= threshold
	hits, false_alarms = np.sum(observed_yes & predicted_yes), np.sum(~observed_yes & predicted_yes)
	misses, correct_negatives = np.sum(observed_yes & ~predicted_yes), np.sum(~observed_yes & ~predicted_yes)
	total = hits + false_alarms + misses + correct_negatives
	expected = ((hits + misses) * (hits + false_alarms) + (false_alarms + correct_negatives) * (misses + correct_negatives)) / total if total else np.nan
	return (hits + correct_negatives - expected) / (total - expected) if total and total != expected else np.nan


# =====================================================================================================================
# Loading
# =====================================================================================================================

class Model:
	'''
	One model's predictions, read through `rows` (set by Evaluation: the positions of the common test maps in its arrays).

	Args:
		name (str): display name
		times (np.ndarray): (N,) datetime64[m]
		mean (array-like): (N, 50, 24) mean maps (may be memory-mapped)
		spread (array-like, optional): (N, 50, 24) ensemble spread
		member_totals (array-like, optional): (N, M) integrated current of every member, kA
		member_files (list, optional): memory-mapped (N, m, 50, 24) members, one per training seed
		colour (str, optional): line colour
		ampere (array-like, optional): (N, 50, 24) AMPERE maps at the same times
	'''

	def __init__(self, name, times, mean, spread=None, member_totals=None, member_files=None, colour=None, ampere=None):
		self.name, self.times, self.mean, self.spread = name, times, mean, spread
		self.member_totals, self.member_files, self.colour, self.ampere = member_totals, member_files or [], colour, ampere
		self.rows = None

	def take(self, field: str, index) -> np.ndarray:
		'''field 'mean' or 'spread' at positions index of the common maps (float32; the mean with the noise floor).'''
		values = np.asarray(getattr(self, field)[self.rows[index]], dtype=np.float32)
		return apply_floor(values) if field == 'mean' else values

	def members_at(self, position: int) -> np.ndarray:
		'''(M, 50, 24) every member at one common map, with the noise floor (empty without member files).'''
		if not self.member_files:
			return np.zeros((0, NUMBER_OF_LATITUDES, NUMBER_OF_MLT), np.float32)
		return apply_floor(np.concatenate([np.asarray(members[self.rows[position]], dtype=np.float32) for members in self.member_files]))

	def members_block(self, index) -> np.ndarray:
		'''(n, M, 50, 24) every member at positions index, with the noise floor, or None without member files.'''
		if not self.member_files:
			return None
		return apply_floor(np.concatenate([np.asarray(members[self.rows[index]], dtype=np.float32) for members in self.member_files], axis=1))


def load_acorn(name: str, pooled_folder, seed_folders=(), colour=None) -> Model:
	'''
	A pooled ACORN ensemble (evaluation_scores.py output) as a Model.

	Args:
		name (str): display name, e.g. 'ACORN Sci'
		pooled_folder (Path): ensemble_mean.npy, ensemble_spread.npy, integrated_current.npy, times.npy, ampere.npy
		seed_folders (list of Path): each seed's test folder with members.npy (for member ranges and calibration)
		colour (str, optional): default MODEL_COLOURS[name]

	Returns:
		Model
	'''
	pooled_folder = Path(pooled_folder)
	if not (pooled_folder / 'ensemble_mean.npy').exists():
		raise FileNotFoundError(f'{pooled_folder} has no ensemble_mean.npy: run training/evaluation_scores.py first.')
	member_files = [np.load(Path(folder) / 'members.npy', mmap_mode='r') for folder in seed_folders if (Path(folder) / 'members.npy').exists()]
	if not member_files and (pooled_folder / 'members.npy').exists():
		member_files = [np.load(pooled_folder / 'members.npy', mmap_mode='r')]
	model = Model(name, np.load(pooled_folder / 'times.npy', allow_pickle=True).astype('datetime64[m]'),
				  np.load(pooled_folder / 'ensemble_mean.npy', mmap_mode='r'), np.load(pooled_folder / 'ensemble_spread.npy', mmap_mode='r'),
				  np.load(pooled_folder / 'integrated_current.npy', mmap_mode='r'), member_files, colour or MODEL_COLOURS.get(name, '#6a4c93'),
				  np.load(pooled_folder / 'ampere.npy', mmap_mode='r'))
	print(f'{name:22s} {len(model.times):,} maps, {model.member_totals.shape[1]} members, {len(member_files)} member files ({pooled_folder})')
	return model


def load_mean_folder(name: str, folder, colour=None) -> Model:
	'''A model saved as times.npy (N,) and mean.npy (N, 50, 24), e.g. the previous ML-FAC model, as a Model.'''
	folder = Path(folder)
	model = Model(name, np.load(folder / 'times.npy', allow_pickle=True).astype('datetime64[m]'), np.load(folder / 'mean.npy', mmap_mode='r'),
				  colour=colour or MODEL_COLOURS.get(name))
	print(f'{name:22s} {len(model.times):,} maps ({folder})')
	return model


def load_results_pickle(name: str, file_path, colour=None) -> Model:
	'''
	A results pickle {time: {'ampere': map, 'predicted': (2, 50, 24) mean and std or (50, 24)}} (the original ACORN) as a Model.
	'''
	with open(file_path, 'rb') as pickle_file:
		results = pickle.load(pickle_file)
	keys = sorted(results, key=pd.Timestamp)
	mean = np.zeros((len(keys), NUMBER_OF_LATITUDES, NUMBER_OF_MLT), np.float32)
	ampere = np.zeros_like(mean)
	spread = np.zeros_like(mean) if np.asarray(results[keys[0]]['predicted']).ndim == 3 else None
	for position, key in enumerate(keys):
		predicted = np.asarray(getattr(results[key]['predicted'], 'values', results[key]['predicted']), dtype=np.float32)
		if predicted.ndim == 3:
			mean[position], spread[position] = predicted[0], predicted[1]
		else:
			mean[position] = predicted
		observed = np.asarray(getattr(results[key]['ampere'], 'values', results[key]['ampere']), dtype=np.float32)
		ampere[position] = observed.reshape(24, 50).T if observed.ndim == 1 else observed
	model = Model(name, pd.to_datetime(keys).to_numpy().astype('datetime64[m]'), mean, spread, colour=colour or MODEL_COLOURS.get(name), ampere=ampere)
	print(f'{name:22s} {len(keys):,} maps ({file_path})')
	return model


def _bin_onto_grid(fac: np.ndarray, latitudes: np.ndarray, mlts: np.ndarray, radius: float) -> tuple:
	'''
	A map on another grid -> (integrated current kA on that grid, |FAC| >= 0.1; the 50 x 24 map: the mean of the cells nearest
	each MLAT and within +-0.5 h of each MLT).
	'''
	from geospacepy.spherical_geometry import grid_surface_integral
	total = grid_surface_integral(grid_lats=np.tile(latitudes[:, None], (1, len(mlts))), grid_azis=np.tile(mlts, (len(latitudes), 1)),
								  grid_values=np.where(np.abs(fac) >= 0.1, np.abs(fac), 0), sphere_radius=radius, aziunit='hour') / 1e9
	latitude_bin = np.argmin(np.abs(latitudes[:, None] - MLAT_VALUES[None, :]), 1)
	mlt_distance = np.abs(mlts[:, None] - np.arange(NUMBER_OF_MLT)[None, :])
	mlt_bin = np.argmin(np.minimum(mlt_distance, 24 - mlt_distance), 1)
	sums, counts = np.zeros((NUMBER_OF_LATITUDES, NUMBER_OF_MLT)), np.zeros((NUMBER_OF_LATITUDES, NUMBER_OF_MLT))
	np.add.at(sums, (latitude_bin[:, None], mlt_bin[None, :]), fac)
	np.add.at(counts, (latitude_bin[:, None], mlt_bin[None, :]), 1)
	return total, np.where(counts > 0, sums / np.maximum(counts, 1), 0).astype(np.float32)


def _read_mage_file(file_path: str) -> tuple:
	'''
	One MAGE/IE point-data file (CCMC "PD-2.0": LAT, MLT, R, Jpar, PHI on a 1 deg x 4 min grid) -> (time, northern grid
	(latitudes descending, MLT ascending), latitudes, MLTs, radius m). Jpar's sign is flipped to match AMPERE; NaN -> 0.
	'''
	stamp = os.path.basename(file_path).rsplit('_', 2)
	time = pd.Timestamp(f'{stamp[1]} {stamp[2][:6]}').round('min')
	data = pd.read_csv(file_path, comment='#', sep=r'\s+', header=None, usecols=[0, 1, 2, 3], dtype=np.float64).values
	latitude, mlt, current = data[:, 0], data[:, 1], data[:, 3]
	radius = float(np.nanmedian(data[:, 2])) * EARTH_RADIUS
	north = latitude >= 40
	latitudes, mlts = np.unique(latitude[north])[::-1], np.unique(mlt)
	grid = (pd.DataFrame({'lat': latitude[north], 'mlt': mlt[north], 'fac': -current[north]}).drop_duplicates(['lat', 'mlt'])
			.pivot(index='lat', columns='mlt', values='fac'))									# the file repeats its first MLT at the end
	return np.datetime64(time, 'm'), grid.reindex(index=latitudes, columns=mlts).fillna(0.0).values.astype(np.float32), latitudes, mlts, radius


def load_mage(folder, cache=None, workers: int = 3) -> tuple:
	'''
	A CCMC MAGE/IE run (pointdata_<id>_YYYYMMDD_HHMMSS.txt files) as a Model and its integrated current on its own grid.

	Each map is first averaged over the files from t-5 to t+4 min (AMPERE's maps are 10-minute averages). Parsing the text is
	slow, so the result is saved to cache (.npz) the first time and read from there afterwards.

	Args:
		folder (str): the point-data files
		cache (str, optional): .npz file for the parsed maps
		workers (int): parsing processes (default 3, ~0.2 GB each)

	Returns:
		tuple: (Model, {time: integrated current kA})
	'''
	if cache and os.path.exists(cache):
		saved = np.load(cache)
		times, totals, maps = saved['times'].astype('datetime64[m]'), saved['intj'], saved['maps']
	else:
		from concurrent.futures import ProcessPoolExecutor
		file_paths = sorted(glob.glob(os.path.join(os.path.expanduser(folder), 'pointdata_*.txt')))
		with ProcessPoolExecutor(max_workers=workers) as pool:
			results = list(pool.map(_read_mage_file, file_paths, chunksize=16))
		_, _, latitudes, mlts, _ = results[0]
		radius = float(np.median([result[4] for result in results]))
		native = {time: fac for time, fac, *_ in results}
		times = np.array(sorted(native), dtype='datetime64[m]')
		offsets = np.arange(MAGE_AVERAGE_MINUTES[0], MAGE_AVERAGE_MINUTES[1] + 1).astype('timedelta64[m]')
		binned = [_bin_onto_grid(np.mean([native[time + offset] for offset in offsets if time + offset in native], 0), latitudes, mlts, radius)
				  for time in times]
		totals, maps = np.array([total for total, _ in binned]), np.stack([grid for _, grid in binned])
		if cache:
			np.savez(cache, times=times.astype(np.int64), intj=totals, maps=maps, radius=np.array(radius), average_minutes=np.array(MAGE_AVERAGE_MINUTES))
	print(f"{'MAGE':22s} {len(times):,} maps ({cache if cache and os.path.exists(cache) else folder})")
	return Model('MAGE', times, maps, colour=MODEL_COLOURS['MAGE']), dict(zip(times, totals))


def load_omni(config_path=DEFAULT_CONFIG) -> pd.DataFrame:
	'''OMNI IMF By and Bz (1-minute, the training parameter file if it exists, else data/), for the conditional maps.'''
	config = json.loads(Path(config_path).read_text())
	file_path = Path(config_path).parent / config['training']['parameter_files']['omni']
	if not file_path.exists():
		file_path = Path(config_path).parent / config['data_files']['omni']
	return read_minute_file(file_path, ['BY_GSM', 'BZ_GSM'], pd.Timestamp('1990-01-01'), pd.Timestamp('2100-01-01'))


# =====================================================================================================================
# Scoring
# =====================================================================================================================

class Evaluation:
	'''
	Every model on the test maps they all have, scored in one pass over the maps (a chunk at a time). The figure functions
	take it.

	Args:
		models (list of Model): the first one is the reference (its AMPERE maps are used)
		storm_times (list of str): storm times; each storm is the maps from STORM_DAYS_BEFORE days before to STORM_DAYS_AFTER after
		verbose (bool): print the common maps and storms (default True)

	Attributes:
		times, number_of_maps, storms ({'YYYY-MM': positions})
		corr, nrmse (models, 50, 24): per-cell correlation and normalised RMSE over all maps
		ampere_totals (N,), model_totals (models, N), mean_map_totals (models, N): integrated current, kA (model_totals is
			the mean of the members' own totals where there are members)
		region_ampere (N, 12), region_predicted (models, N, 12): regional mean |FAC|
		thresholds: the HSS thresholds of each region; metrics: the metrics table
	'''

	def __init__(self, models, storm_times=(), verbose: bool = True):
		self.models, self.reference = models, models[0]
		times = models[0].times
		for model in models[1:]:
			times = np.intersect1d(times, model.times)
		for model in models:
			order = np.argsort(model.times)
			model.rows = order[np.searchsorted(model.times[order], times)]
		self.times, self.number_of_maps = times, len(times)
		self.storms = {}
		for storm_time in storm_times:
			storm_time = pd.Timestamp(storm_time)
			start = np.datetime64(storm_time - pd.Timedelta(days=STORM_DAYS_BEFORE), 'm')
			end = np.datetime64(storm_time + pd.Timedelta(days=STORM_DAYS_AFTER), 'm')
			index = np.where((times >= start) & (times <= end))[0]
			if len(index) > 10:
				self.storms[storm_time.strftime('%Y-%m')] = index
		if verbose:
			print(f'\n{self.number_of_maps:,} common test maps ({times.min()} to {times.max()}); storms: '
				  + (', '.join(f'{name} ({len(index):,} maps)' for name, index in self.storms.items()) or 'none'))
		self._score()

	def ampere_at(self, index) -> np.ndarray:
		'''AMPERE maps at positions index of the common maps, with the noise floor.'''
		return apply_floor(self.reference.ampere[self.reference.rows[index]])

	def _score(self) -> None:
		'''One pass over all maps: per-cell sums, integrated currents, regional means and histograms; then the metrics.'''
		models, number_of_maps, number_of_models = self.models, self.number_of_maps, len(self.models)
		sums = {key: np.zeros((number_of_models, NUMBER_OF_LATITUDES, NUMBER_OF_MLT)) for key in ('p', 'pp', 'py', 'squared_error')}
		y_sum, yy_sum = np.zeros((NUMBER_OF_LATITUDES, NUMBER_OF_MLT)), np.zeros((NUMBER_OF_LATITUDES, NUMBER_OF_MLT))
		ampere_totals = np.zeros(number_of_maps, np.float32)
		mean_map_totals = np.zeros((number_of_models, number_of_maps), np.float32)
		region_ampere = np.zeros((number_of_maps, len(REGIONS)), np.float32)
		region_predicted = np.zeros((number_of_models, number_of_maps, len(REGIONS)), np.float32)
		fac_histogram = np.zeros((number_of_models, len(FAC_HISTOGRAM_BINS) - 1, len(FAC_HISTOGRAM_BINS) - 1))
		region_index = [region_rows_columns(region) for region in REGIONS]

		for index in chunks(number_of_maps):
			observed = self.ampere_at(index)
			y_sum += observed.sum(0)
			yy_sum += (observed ** 2).sum(0)
			ampere_totals[index] = integrated_current_ka(observed)
			for region_number, (rows, columns) in enumerate(region_index):
				region_ampere[index, region_number] = np.abs(observed[:, rows][:, :, columns]).mean((1, 2))
			for model_number, model in enumerate(models):
				predicted = model.take('mean', index)
				sums['p'][model_number] += predicted.sum(0)
				sums['pp'][model_number] += (predicted ** 2).sum(0)
				sums['py'][model_number] += (predicted * observed).sum(0)
				sums['squared_error'][model_number] += ((predicted - observed) ** 2).sum(0)
				mean_map_totals[model_number, index] = integrated_current_ka(predicted)
				for region_number, (rows, columns) in enumerate(region_index):
					region_predicted[model_number, index, region_number] = np.abs(predicted[:, rows][:, :, columns]).mean((1, 2))
				fac_histogram[model_number] += np.histogram2d(observed.ravel(), predicted.ravel(), bins=(FAC_HISTOGRAM_BINS, FAC_HISTOGRAM_BINS))[0]

		# Per-cell correlation and normalised RMSE over all maps
		variance_y = yy_sum / number_of_maps - (y_sum / number_of_maps) ** 2
		corr, nrmse = np.zeros((number_of_models, NUMBER_OF_LATITUDES, NUMBER_OF_MLT)), np.zeros((number_of_models, NUMBER_OF_LATITUDES, NUMBER_OF_MLT))
		for model_number in range(number_of_models):
			variance_p = sums['pp'][model_number] / number_of_maps - (sums['p'][model_number] / number_of_maps) ** 2
			covariance = sums['py'][model_number] / number_of_maps - sums['p'][model_number] * y_sum / number_of_maps ** 2
			corr[model_number] = covariance / np.sqrt(np.maximum(variance_p * variance_y, 1e-20))
			nrmse[model_number] = np.sqrt(sums['squared_error'][model_number] / number_of_maps) / np.sqrt(np.maximum(variance_y, 1e-20))

		# Integrated current of each model: the mean of its members' own totals where there are members (averaging the
		# members first smooths the map and lowers its total), else that of the mean map
		model_totals = mean_map_totals.copy()
		for model_number, model in enumerate(models):
			if model.member_totals is not None:
				for index in chunks(number_of_maps):
					model_totals[model_number, index] = np.asarray(model.member_totals[model.rows[index]], dtype=np.float32).mean(1)

		rows = []
		number_of_cells = number_of_maps * NUMBER_OF_LATITUDES * NUMBER_OF_MLT
		mean_y = y_sum.sum() / number_of_cells
		total_variance_y = yy_sum.sum() / number_of_cells - mean_y ** 2
		for model_number, model in enumerate(models):
			mean_p = sums['p'][model_number].sum() / number_of_cells
			covariance = sums['py'][model_number].sum() / number_of_cells - mean_p * mean_y
			variance_p = sums['pp'][model_number].sum() / number_of_cells - mean_p ** 2
			rmse = np.sqrt(sums['squared_error'][model_number].sum() / number_of_cells)
			rows.append({'model': model.name, 'maps': number_of_maps, 'rmse': rmse, 'corr': covariance / np.sqrt(variance_p * total_variance_y),
						 'nrmse': rmse / np.sqrt(total_variance_y),
						 'intj_nrmse': np.sqrt(((model_totals[model_number] - ampere_totals) ** 2).mean()) / ampere_totals.std(),
						 'intj_corr': np.corrcoef(model_totals[model_number], ampere_totals)[0, 1],
						 'intj_ratio': np.median(model_totals[model_number] / np.maximum(ampere_totals, 1e-9)),
						 'intj_ratio_meanmap': np.median(mean_map_totals[model_number] / np.maximum(ampere_totals, 1e-9))})

		self.sums, self.y_sum = sums, y_sum
		self.corr, self.nrmse = corr, nrmse
		self.ampere_totals, self.mean_map_totals, self.model_totals = ampere_totals, mean_map_totals, model_totals
		self.region_ampere, self.region_predicted = region_ampere, region_predicted
		self.fac_histogram = fac_histogram
		self.metrics = pd.DataFrame(rows)

		# HSS thresholds: percentiles of AMPERE's 10-minute regional means over all maps
		self.blocks = pd.to_datetime(self.times).floor(f'{HSS_WINDOW_MINUTES}min')
		block_means = pd.DataFrame(region_ampere).groupby(self.blocks).mean()
		self.thresholds = {region['label']: {key: np.percentile(block_means[region_number], percentile) for key, percentile in PERCENTILES.items()}
						   for region_number, region in enumerate(REGIONS)}

	def picks_near(self, wanted_times, index=None, tolerance_minutes: int = 10) -> list:
		'''Positions of the common maps nearest each wanted time (within the tolerance, no repeats), optionally within index.'''
		index = np.arange(self.number_of_maps) if index is None else index
		picks = []
		for wanted in wanted_times:
			wanted = np.datetime64(pd.Timestamp(wanted), 'm')
			nearest = index[np.argmin(np.abs(self.times[index] - wanted))]
			if abs(self.times[nearest] - wanted) <= np.timedelta64(tolerance_minutes, 'm') and nearest not in picks:
				picks.append(nearest)
		return picks

	def storm_picks(self, storm: str, hours=(-12, 0, 6, 24)) -> list:
		'''Maps in a storm at the given hours from AMPERE's integrated-current peak.'''
		index = self.storms[storm]
		peak = index[np.argmax(self.ampere_totals[index])]
		return self.picks_near([pd.Timestamp(self.times[peak]) + pd.Timedelta(hours=hours_from_peak) for hours_from_peak in hours], index)

	def window(self, start, end) -> np.ndarray:
		'''Positions of the common maps between two times.'''
		return np.where((self.times >= np.datetime64(pd.Timestamp(start), 'm')) & (self.times <= np.datetime64(pd.Timestamp(end), 'm')))[0]


def with_physics_model(base_models, reference: Evaluation, physics_model: Model, physics_totals: dict, storm_times):
	'''
	The models plus a physics-based model (MAGE), scored on the times they all have, with the physics model's integrated
	current on its own grid and the reference's HSS thresholds. None without a physics model.
	'''
	if physics_model is None:
		return None
	evaluation = Evaluation([copy.copy(model) for model in base_models] + [copy.copy(physics_model)], storm_times)
	evaluation.thresholds = reference.thresholds
	evaluation.model_totals[-1] = np.array([physics_totals[time] for time in evaluation.times], dtype=np.float32)
	return evaluation


def storm_evaluation(base: Evaluation, with_physics, storm: str) -> Evaluation:
	'''The scoring a storm's figures use: the one with the physics model for the storm it covers, else the base one.'''
	return with_physics if with_physics is not None and storm in with_physics.storms else base


def regional_scores(evaluation: Evaluation, subset_name: str = 'all') -> tuple:
	'''
	HSS of the 10-minute regional means at the AMPERE percentile thresholds, and per-cell normalised RMSE and correlation,
	for all maps ('all') or a storm.

	Returns:
		tuple: ({(model, region, percentile): HSS}, nrmse (models, 50, 24), corr (models, 50, 24), table DataFrame)
	'''
	index = None if subset_name == 'all' else evaluation.storms[subset_name]
	keep = np.ones(evaluation.number_of_maps, bool) if index is None else np.isin(np.arange(evaluation.number_of_maps), index)
	observed = pd.DataFrame(evaluation.region_ampere[keep]).groupby(evaluation.blocks[keep]).mean().values
	values, rows = {}, []
	for model_number, model in enumerate(evaluation.models):
		predicted = pd.DataFrame(evaluation.region_predicted[model_number][keep]).groupby(evaluation.blocks[keep]).mean().values
		for region_number, region in enumerate(REGIONS):
			for key in PERCENTILES:
				threshold = evaluation.thresholds[region['label']][key]
				values[(model.name, region['label'], key)] = heidke_skill_score(observed[:, region_number], predicted[:, region_number], threshold)
				rows.append({'subset': subset_name, 'model': model.name, 'region': region['label'], 'percentile': key, 'threshold': threshold,
							 'hss': values[(model.name, region['label'], key)]})
	if index is None:
		return values, evaluation.nrmse, evaluation.corr, pd.DataFrame(rows)
	observed_maps = evaluation.ampere_at(index)
	subset_corr, subset_nrmse = np.zeros_like(evaluation.corr), np.zeros_like(evaluation.nrmse)
	for model_number, model in enumerate(evaluation.models):
		predicted_maps = model.take('mean', index)
		predicted_anomaly, observed_anomaly = predicted_maps - predicted_maps.mean(0), observed_maps - observed_maps.mean(0)
		subset_corr[model_number] = ((predicted_anomaly * observed_anomaly).mean(0)
									 / np.sqrt(np.maximum((predicted_anomaly ** 2).mean(0) * (observed_anomaly ** 2).mean(0), 1e-20)))
		subset_nrmse[model_number] = np.sqrt(((predicted_maps - observed_maps) ** 2).mean(0)) / np.maximum(observed_maps.std(0), 1e-10)
	return values, subset_nrmse, subset_corr, pd.DataFrame(rows)


def monthly_scores(evaluation: Evaluation) -> pd.DataFrame:
	'''RMSE and correlation of the mean maps, and the integrated-current correlation and median ratio, per test month.'''
	months = pd.to_datetime(evaluation.times).to_period('M')
	rows = []
	for month in months.unique():
		index = np.where(months == month)[0]
		observed = evaluation.ampere_at(index)
		for model_number, model in enumerate(evaluation.models):
			predicted = model.take('mean', index)
			rows.append({'month': str(month), 'model': model.name, 'maps': len(index), 'rmse': np.sqrt(((predicted - observed) ** 2).mean()),
						 'corr': np.corrcoef(predicted.ravel(), observed.ravel())[0, 1],
						 'intj_corr': np.corrcoef(evaluation.model_totals[model_number, index], evaluation.ampere_totals[index])[0, 1],
						 'intj_ratio': np.median(evaluation.model_totals[model_number, index] / np.maximum(evaluation.ampere_totals[index], 1e-9)),
						 'max |pred|': np.abs(predicted).max()})
	return pd.DataFrame(rows)


def _map_sums(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
	'''Per-map sums the scores are built from, (n_maps, 7): n, Sy, Syy, Sp, Spp, Spy, S(p-y)^2.'''
	observed = observed.reshape(len(observed), -1).astype(np.float64)
	predicted = predicted.reshape(len(predicted), -1).astype(np.float64)
	return np.stack([np.full(len(observed), observed.shape[1], np.float64), observed.sum(1), (observed ** 2).sum(1), predicted.sum(1),
					 (predicted ** 2).sum(1), (predicted * observed).sum(1), ((predicted - observed) ** 2).sum(1)], 1)


def _scores_from_sums(sums: np.ndarray) -> tuple:
	'''Summed sums (..., 7) -> (correlation, NRMSE), each (...).'''
	count, sum_y, sum_yy, sum_p, sum_pp, sum_py, squared_error = np.moveaxis(sums, -1, 0)
	variance_y, variance_p = sum_yy / count - (sum_y / count) ** 2, sum_pp / count - (sum_p / count) ** 2
	return (sum_py / count - sum_p / count * sum_y / count) / np.sqrt(variance_y * variance_p), np.sqrt(squared_error / count) / np.sqrt(variance_y)


def block_bootstrap(evaluation: Evaluation, index, generator) -> tuple:
	'''
	Correlation and NRMSE with their block-bootstrap draws (blocks of BOOTSTRAP_BLOCK_HOURS, the same resamples for every
	model), for the current density per cell and the integrated current.

	Returns:
		tuple: ({(quantity, model name): (corr, nrmse, corr draws, nrmse draws)}, number of blocks)
	'''
	times = evaluation.times[index]
	block = np.unique(((times - times[0]) // np.timedelta64(BOOTSTRAP_BLOCK_HOURS, 'h')).astype(int), return_inverse=True)[1]
	number_of_blocks = block.max() + 1
	draws = generator.integers(0, number_of_blocks, size=(BOOTSTRAP_RESAMPLES, number_of_blocks))
	sums = {}
	for model_number, model in enumerate(evaluation.models):
		fac_sums = np.zeros((len(index), 7))
		for start in range(0, len(index), CHUNK):
			part = index[start:start + CHUNK]
			fac_sums[start:start + len(part)] = _map_sums(evaluation.ampere_at(part), model.take('mean', part))
		sums[('current density', model.name)] = fac_sums
		sums[('integrated current', model.name)] = _map_sums(evaluation.ampere_totals[index, None], evaluation.model_totals[model_number, index, None])
	result = {}
	for key, per_map in sums.items():
		per_block = np.zeros((number_of_blocks, 7))
		np.add.at(per_block, block, per_map)
		corr, nrmse = _scores_from_sums(per_map.sum(0))
		corr_draws, nrmse_draws = _scores_from_sums(per_block[draws].sum(1))
		result[key] = (corr, nrmse, corr_draws, nrmse_draws)
	return result, number_of_blocks


def bootstrap_tables(evaluation: Evaluation, with_physics=None) -> tuple:
	'''The block-bootstrap ranges for all maps and every storm, and how often the first model beats each other one.'''
	generator = np.random.default_rng(BOOTSTRAP_SEED)
	range_rows, comparison_rows = [], []
	for subset in ['all'] + list(evaluation.storms):
		scoring = evaluation if subset == 'all' else storm_evaluation(evaluation, with_physics, subset)
		index = np.arange(scoring.number_of_maps) if subset == 'all' else scoring.storms[subset]
		result, number_of_blocks = block_bootstrap(scoring, index, generator)
		label = 'all test maps' if subset == 'all' else f'{subset} storm'
		for (quantity, name), (corr, nrmse, corr_draws, nrmse_draws) in result.items():
			range_rows.append({'subset': label, 'maps': len(index), 'blocks': number_of_blocks, 'quantity': quantity, 'model': name,
							   'nrmse': nrmse, 'nrmse_p05': np.percentile(nrmse_draws, 5), 'nrmse_p95': np.percentile(nrmse_draws, 95),
							   'corr': corr, 'corr_p05': np.percentile(corr_draws, 5), 'corr_p95': np.percentile(corr_draws, 95)})
		reference = scoring.models[0].name
		for quantity in ('current density', 'integrated current'):
			_, _, reference_corr, reference_nrmse = result[(quantity, reference)]
			for model in scoring.models[1:]:
				_, _, corr_draws, nrmse_draws = result[(quantity, model.name)]
				comparison_rows.append({'subset': label, 'quantity': quantity, 'comparison': f'{reference} vs {model.name}',
										f'{reference} better: NRMSE': np.mean(reference_nrmse < nrmse_draws),
										f'{reference} better: corr': np.mean(reference_corr > corr_draws)})
	return pd.DataFrame(range_rows), pd.DataFrame(comparison_rows)


# =====================================================================================================================
# Calibration
# =====================================================================================================================

def large_forecast_thresholds(evaluation: Evaluation) -> dict:
	'''
	{model name: the 90th percentile of its non-zero |ensemble mean| values} (every 50th map). Cells above it are where the
	model predicts a large current: selecting on the forecast, not on AMPERE, keeps the reliability test fair.
	'''
	index = np.arange(0, evaluation.number_of_maps, 50)
	thresholds = {}
	for model in evaluation.models:
		if model.spread is not None:
			sample = np.abs(model.take('mean', index))
			thresholds[model.name] = float(np.percentile(sample[sample > 0], 90))
	return thresholds


def calibration(evaluation: Evaluation, tau: float, forecast_thresholds: dict, index=None, cells_per_map: int = 200, seed: int = 0) -> dict:
	'''
	PIT histograms, interval coverage and spread-skill samples of every model with a spread, on all cells and on strong cells
	(|AMPERE| > tau), from at most CALIBRATION_MAX_MAPS maps. With member files the PIT is the randomised rank of AMPERE
	among the members; otherwise a normal distribution of the mean and spread.

	Returns:
		dict: {model name: {'colour', 'members', 'maps', 'pit', 'coverage', 'coverage_fine', 'spread', 'squared_error', 'strong'}}
	'''
	generator = np.random.default_rng(seed)
	index = np.arange(evaluation.number_of_maps) if index is None else np.asarray(index)
	index = index[::max(1, len(index) // CALIBRATION_MAX_MAPS)]
	results = {}
	for model in evaluation.models:
		if model.spread is None:
			continue
		pit_counts = {'all': np.zeros(len(PIT_BINS) - 1), 'strong': np.zeros(len(PIT_BINS) - 1)}
		coverage = {'all': np.zeros(len(NOMINAL_INTERVALS)), 'strong': np.zeros(len(NOMINAL_INTERVALS))}
		number_of_cells = {'all': 0, 'strong': 0}
		half_width = {'all': np.zeros(len(COVERAGE_EDGES) - 1), 'p90': np.zeros(len(COVERAGE_EDGES) - 1)}
		spread_samples, error_samples, strong_samples = [], [], []
		for start in range(0, len(index), 1000):
			part = index[start:start + 1000]
			observed = evaluation.ampere_at(part)
			mean, spread = model.take('mean', part), model.take('spread', part)
			members = model.members_block(part)
			if members is not None:
				below, ties = (members < observed[:, None]).sum(1), (members == observed[:, None]).sum(1)
				pit = (below + generator.random(observed.shape) * (ties + 1)) / (members.shape[1] + 1)
			else:
				pit = ndtr((observed - mean) / np.maximum(spread, 1e-6))
			strong = np.abs(observed) > tau
			for key, keep in (('all', np.ones_like(strong)), ('strong', strong)):
				values = pit[keep]
				pit_counts[key] += np.histogram(values, PIT_BINS)[0]
				coverage[key] += (np.abs(values[:, None] - 0.5) <= NOMINAL_INTERVALS[None, :] / 2).sum(0)
				number_of_cells[key] += values.size
			for key, keep in (('all', np.ones_like(strong)), ('p90', np.abs(mean) > forecast_thresholds[model.name])):
				half_width[key] += np.histogram(np.abs(pit[keep] - 0.5), COVERAGE_EDGES)[0]
			cells = generator.integers(0, NUMBER_OF_LATITUDES * NUMBER_OF_MLT, size=(len(part), cells_per_map)).ravel()	# spread-skill sample
			maps = np.repeat(np.arange(len(part)), cells_per_map)
			spread_samples.append(spread.reshape(len(part), -1)[maps, cells])
			error_samples.append(((mean - observed) ** 2).reshape(len(part), -1)[maps, cells])
			strong_samples.append(strong.reshape(len(part), -1)[maps, cells])
		results[model.name] = {'colour': model.colour, 'members': bool(model.member_files), 'maps': len(index),
							   'pit': {key: counts / max(counts.sum(), 1) * (len(PIT_BINS) - 1) for key, counts in pit_counts.items()},
							   'coverage': {key: coverage[key] / max(number_of_cells[key], 1) for key in coverage},
							   'coverage_fine': {key: (2 * COVERAGE_EDGES[1:], np.cumsum(counts) / max(counts.sum(), 1)) for key, counts in half_width.items()},
							   'spread': np.concatenate(spread_samples), 'squared_error': np.concatenate(error_samples), 'strong': np.concatenate(strong_samples)}
	return results


def spread_skill(spread: np.ndarray, squared_error: np.ndarray, number_of_bins: int = 12) -> tuple:
	'''(mean spread, RMSE of the mean) in bins of equal numbers of cells by spread.'''
	edges = np.unique(np.quantile(spread, np.linspace(0, 1, number_of_bins + 1)))
	bins = np.clip(np.digitize(spread, edges[1:-1]), 0, len(edges) - 2)
	return (np.array([spread[bins == b].mean() for b in range(len(edges) - 1)]),
			np.array([np.sqrt(squared_error[bins == b].mean()) for b in range(len(edges) - 1)]))


def calibration_table(results: dict) -> pd.DataFrame:
	'''50 % and 90 % interval coverage and spread / RMSE of every model, on all and strong cells.'''
	rows = []
	for name, result in results.items():
		for key in ('all', 'strong'):
			keep = result['strong'] if key == 'strong' else np.ones_like(result['strong'])
			rows.append({'model': name, 'cells': key, '50% interval coverage': result['coverage'][key][NOMINAL_INTERVALS == 0.5][0],
						 '90% interval coverage': result['coverage'][key][NOMINAL_INTERVALS == 0.9][0],
						 'spread / RMSE': np.sqrt(np.mean(result['spread'][keep] ** 2)) / np.sqrt(np.mean(result['squared_error'][keep]))})
	return pd.DataFrame(rows)


# =====================================================================================================================
# Figure helpers
# =====================================================================================================================

THETA_EDGES = np.linspace(0, 2 * np.pi, NUMBER_OF_MLT + 1)
R_EDGES = np.arange(NUMBER_OF_LATITUDES + 1)


def _mix(colour, other, fraction: float) -> tuple:
	'''colour moved this fraction of the way towards other ('white' for a tint, 'black' for a shade).'''
	return tuple((1 - fraction) * a + fraction * b for a, b in zip(colors.to_rgb(colour), colors.to_rgb(other)))


@functools.lru_cache(maxsize=None)
def model_cmap(colour: str, kind: str):
	'''
	A colour map in one model's hue.
		'density'    2-D histograms: from a visible tint to darker than the line colour
		'skill'      higher is better (HSS, correlation): near-white -> the model's colour; 'skill_r' the reverse
		'diverging'  signed (correlation): grey negative, near-white at zero, the model's colour positive
	'''
	ramps = {'density': [_mix(colour, 'white', 0.75), _mix(colour, 'white', 0.4), colour, _mix(colour, 'black', 0.45), _mix(colour, 'black', 0.75)],
			 'skill': [_mix(colour, 'white', 0.94), _mix(colour, 'white', 0.6), _mix(colour, 'white', 0.25), colour],
			 'diverging': ['#6b6b6b', '#c4c4c4', '#f6f5ef', _mix(colour, 'white', 0.5), colour]}
	if kind == 'skill_r':
		return model_cmap(colour, 'skill').reversed()
	return colors.LinearSegmentedColormap.from_list(f'{kind}_{colour}', ramps[kind])


def polar_axes(ax, tick_size: int = POLAR_TICK_SIZE, mlt_tick_step: int = 3) -> None:
	'''
	Polar axes for a (50, 24) grid: midnight at the bottom, dawn on the right, radius = rows from the pole, labelled in MLAT.

	Args:
		ax: polar axes
		tick_size (int): size of the MLT and MLAT labels (default POLAR_TICK_SIZE)
		mlt_tick_step (int): hours between MLT labels (default 3)
	'''
	ax.set_theta_zero_location('S')
	ax.set_theta_direction(1)
	ticks = np.arange(0, NUMBER_OF_LATITUDES + 1, 10)
	ax.set_yticks(ticks)
	ax.set_yticklabels([f'{90 - tick}°' for tick in ticks], fontsize=tick_size, color='dimgrey')
	ax.set_xticks(np.arange(0, 24, mlt_tick_step) * 2 * np.pi / 24)
	ax.set_xticklabels([f'{hour:02d}' for hour in range(0, 24, mlt_tick_step)], fontsize=tick_size)
	ax.grid(color='lightgrey', linestyle='--', linewidth=0.6, zorder=0)


def polar_map(ax, grid: np.ndarray, cmap, norm, title=None, rmax: int = NUMBER_OF_LATITUDES):
	'''A (50, 24) grid (row 0 = pole) on polar axes.'''
	polar_axes(ax)
	mesh = ax.pcolormesh(THETA_EDGES, R_EDGES, grid, cmap=cmap, norm=norm, shading='flat')
	ax.set_ylim(0, rmax)
	if title:
		ax.set_title(title, fontsize=15)
	return mesh


def _far_off(maxima) -> bool:
	'''True if the largest of these maxima is more than OUTLIER_RATIO x the next-highest.'''
	ordered = sorted(maxima, reverse=True)
	return len(ordered) > 1 and ordered[0] > OUTLIER_RATIO * ordered[1]


def fac_norm(groups: dict, saturate=()):
	'''
	The signed FAC colour scale of a figure. groups: {panel source ('AMPERE' or a model name): [maps]}; saturate: sources left
	out of the scale. Linear over every map, unless one source is far off (OUTLIER_RATIO); then linear within LINEAR_MARGIN x
	the ACORN maps' largest |FAC| and logarithmic beyond.
	'''
	maxima = {name: max(np.nanmax(np.abs(grid)) for grid in maps) for name, maps in groups.items() if name not in saturate}
	top = max(maxima.values())
	if not _far_off(maxima.values()):
		return colors.Normalize(-top, top)
	acorn = [value for name, value in maxima.items() if name.startswith('ACORN')] or sorted(maxima.values())[-2:-1]
	linear = LINEAR_MARGIN * max(acorn)
	if top <= linear:
		return colors.Normalize(-linear, linear)
	return colors.SymLogNorm(linthresh=linear, linscale=LOG_LINSCALE, vmin=-top, vmax=top, base=10)


def positive_norms(table, names, saturate=()) -> list:
	'''
	One colour scale per model for a positive, unbounded per-cell metric (normalised RMSE). Linear from the 1st to the 99th
	percentile over the models, unless one model is far off: then only it is linear-then-log.
	'''
	table = np.asarray(table, float)
	p01 = [np.nanpercentile(values, 1) for values in table]
	p99 = [np.nanpercentile(values, 99) for values in table]
	scaled = [position for position, name in enumerate(names) if name not in saturate]
	far = max(scaled, key=lambda position: p99[position]) if _far_off([p99[position] for position in scaled]) else None
	rest = [position for position in scaled if position != far]
	low, high = min(p01[position] for position in rest), max(p99[position] for position in rest)
	norms = [colors.Normalize(low, high) for _ in names]
	if far is not None:
		linear, top = LINEAR_MARGIN * high, np.nanmax(table[far])
		norms[far] = colors.SymLogNorm(linthresh=linear, linscale=LOG_LINSCALE, vmin=low, vmax=top, base=10) if top > linear else colors.Normalize(low, linear)
	return norms


def mark_scale(colorbar):
	'''A linear-then-log colour bar gets ticks in and at the end of the linear part and a line where the log part starts.'''
	norm = colorbar.norm
	if not isinstance(norm, colors.SymLogNorm):
		return colorbar
	threshold, low, high = norm.linthresh, norm.vmin, norm.vmax
	ticks = {low, high, threshold, np.sqrt(threshold * high)} | {value for value in (threshold / 2, 0.0) if value > low}
	if low < 0:
		ticks |= {-value for value in ticks}
	ticks = sorted(value for value in ticks if low <= value <= high)
	colorbar.set_ticks(ticks)
	colorbar.set_ticklabels([f'{value:.2g}' for value in ticks])
	line = colorbar.ax.axhline if colorbar.orientation == 'vertical' else colorbar.ax.axvline
	for value in (-threshold, threshold):
		if low < value < high:
			line(value, color='black', lw=1.2)
	return colorbar


def panel_colorbar(fig, ax, cmap, norm, label: str):
	'''A horizontal colour bar just below one panel (inset, so every panel keeps its size).'''
	return mark_scale(fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax.inset_axes([0.12, -0.14, 0.76, 0.035]),
								   orientation='horizontal', label=label))


def on_grid(times) -> tuple:
	'''(regular time grid at the maps' cadence, position of each map on it), so gaps show as gaps.'''
	times = pd.to_datetime(times)
	step = pd.Series(times).diff().mode()[0] if len(times) > 1 else pd.Timedelta('2min')
	grid = pd.date_range(times[0], times[-1], freq=step)
	return grid, grid.get_indexer(times, method='nearest')


def gridded(values, grid, position) -> np.ndarray:
	'''Values (n, ...) placed on the grid, NaN where there is no map.'''
	values = np.asarray(values, dtype=np.float32)
	result = np.full((len(grid),) + values.shape[1:], np.nan, np.float32)
	result[position] = values
	return result


def smooth(values, window: int) -> np.ndarray:
	'''A rolling mean that keeps the gaps.'''
	series = pd.Series(values)
	return series.rolling(window, min_periods=1).mean().where(series.notna()).to_numpy()


def member_range(ax, x, low, high, colour, label=None):
	'''The 5-95 % member range of an ensemble: a light fill in the model's colour.'''
	return ax.fill_between(x, low, high, color=colour, alpha=0.2, linewidth=0, label=label)


def _legend_below(fig, handles: dict, font_size: int = 14) -> None:
	fig.legend(handles.values(), handles.keys(), handler_map={tuple: HandlerTuple(ndivide=1)}, loc='upper center', bbox_to_anchor=(0.5, 0.0),
			   ncol=3, frameon=False, fontsize=font_size, handlelength=3.5, handleheight=1.6)


# =====================================================================================================================
# Figures (each returns the figure)
# =====================================================================================================================

def integrated_current_axes(ax, evaluation: Evaluation, index, smooth_window: int = 3, marks=()) -> dict:
	'''
	AMPERE's and every model's total integrated current over these maps on one axes (smoothed over smooth_window maps), with
	each ensemble's 5-95 % member range. marks: map positions to mark with a labelled vertical line.

	Returns:
		dict: {legend label: handle}
	'''
	grid, position = on_grid(evaluation.times[index])
	observed = smooth(gridded(evaluation.ampere_totals[index], grid, position), smooth_window) / 1e3
	ax.plot(grid, observed, color='black', lw=1.3)
	handles = {'AMPERE': Line2D([], [], color='black', lw=LEGEND_LINE_WIDTH)}
	for model_number, model in enumerate(evaluation.models):
		ax.plot(grid, smooth(gridded(evaluation.model_totals[model_number, index], grid, position), smooth_window) / 1e3,
				color=model.colour, ls=LINESTYLES.get(model.name, '-'), lw=1.6, alpha=0.9)
		if model.member_totals is not None:
			low, high = np.percentile(np.asarray(model.member_totals[model.rows[index]], dtype=np.float32), [5, 95], axis=1)
			member_range(ax, grid, smooth(gridded(low, grid, position), smooth_window) / 1e3, smooth(gridded(high, grid, position), smooth_window) / 1e3, model.colour)
			handles[f'{model.name} (ensemble mean, 5-95 %)'] = (Patch(facecolor=model.colour, alpha=0.25, lw=0), Line2D([], [], color=model.colour, lw=LEGEND_LINE_WIDTH))
		else:
			handles[model.name] = Line2D([], [], color=model.colour, ls=LINESTYLES.get(model.name, '-'), lw=LEGEND_LINE_WIDTH)
	ax.set_ylim(0, AMPERE_SCALE_FACTOR * np.nanmax(observed))
	ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
	ax.margins(x=0)
	# Time labels at the top, right of their line; a label that would overlap one already placed moves down a step
	renderer, placed = ax.figure.canvas.get_renderer(), []
	for pick in sorted(marks):
		time = pd.Timestamp(evaluation.times[pick])
		ax.axvline(time, color='#555555', ls='--', lw=1.1, zorder=0)
		height = 0.97
		while True:
			label = ax.text(time, height, f' {time:%m-%d %H:%M}', transform=ax.get_xaxis_transform(), ha='left', va='top', fontsize=12, color='#333333',
							bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1), zorder=6)
			box = label.get_window_extent(renderer).padded(4)
			if not any(box.overlaps(other) for other in placed) or height < 0.3:
				break
			label.remove()
			height -= 0.09
		placed.append(box)
	return handles


def integrated_current_figure(evaluation: Evaluation, index, title: str, smooth_window: int = 3, marks=()):
	'''The total integrated current over some maps, with the legend below.'''
	fig, ax = plt.subplots(figsize=(15, 6))
	handles = integrated_current_axes(ax, evaluation, index, smooth_window, marks)
	ax.set_ylabel('Total integrated current (MA)', fontsize=16)
	ax.set_title(title, fontsize=19, fontweight='bold')
	fig.autofmt_xdate()
	fig.tight_layout()
	_legend_below(fig, handles)
	return fig


def integrated_current_stacked_figure(panels, smooth_window: int = 3):
	'''Every storm's integrated current, one row each. panels: [(evaluation, positions, row title, positions to mark)].'''
	fig, axes = plt.subplots(len(panels), 1, figsize=(15, 3.6 * len(panels) + 1.2), squeeze=False)
	handles = {}
	for ax, (evaluation, index, title, marks) in zip(axes[:, 0], panels):
		handles.update(integrated_current_axes(ax, evaluation, index, smooth_window, marks))
		ax.set_title(title, fontsize=17, fontweight='bold', loc='left')
		ax.set_ylabel('MA', fontsize=15)
		ax.tick_params(axis='x', rotation=20)
	fig.supylabel('Total integrated current', fontsize=18)
	fig.tight_layout(h_pad=1.2)
	_legend_below(fig, handles, 15)
	return fig


def polar_maps_figure(evaluation: Evaluation, picks, title: str, saturate=()):
	'''Polar maps at some maps (rows): AMPERE, then each model's mean followed by its spread.'''
	columns = [('AMPERE', 'ampere', None)]
	for model in evaluation.models:
		columns.append((model.name, 'mean', model))
		if model.spread is not None:
			columns.append((f'{model.name}\nspread', 'spread', model))
	panels = [[evaluation.ampere_at(np.array([pick]))[0] if field == 'ampere' else model.take(field, np.array([pick]))[0] for _, field, model in columns]
			  for pick in picks]
	spreads = [grid for row in panels for grid, (_, field, _) in zip(row, columns) if field == 'spread']
	groups = {}
	for row in panels:
		for grid, (_, field, model) in zip(row, columns):
			if field != 'spread':
				groups.setdefault('AMPERE' if model is None else model.name, []).append(grid)
	norm, spread_norm = fac_norm(groups, saturate), colors.Normalize(0, max((np.nanmax(grid) for grid in spreads), default=1))
	number_of_rows, number_of_columns = len(picks), len(columns)
	width, left, right, wspace, hspace = 4 * number_of_columns, 0.06, 0.86, 0.4, 0.3
	panel = width * (right - left) / (number_of_columns + (number_of_columns - 1) * wspace)
	height = number_of_rows * panel * (1 + hspace) + 1.8
	fig, axes = plt.subplots(number_of_rows, number_of_columns, figsize=(width, height), subplot_kw={'projection': 'polar'}, squeeze=False)
	fig.subplots_adjust(left=left, right=right, top=1 - 1.6 / height, bottom=0.3 / height, wspace=wspace, hspace=hspace)
	for row_number, (pick, row) in enumerate(zip(picks, panels)):
		for column_number, ((label, field, _), grid) in enumerate(zip(columns, row)):
			is_spread = field == 'spread'
			polar_map(axes[row_number, column_number], grid, 'Purples' if is_spread else 'bwr', spread_norm if is_spread else norm, label if row_number == 0 else None)
			if column_number == 0:
				axes[row_number, column_number].set_ylabel(pd.Timestamp(evaluation.times[pick]).strftime('%m-%d %H:%M'), fontsize=16, labelpad=25)
	bar_bottom = 0.3 / height + 0.05
	bar_height = (1 - 1.9 / height) - bar_bottom
	bars = [(norm, 'bwr', r'FAC ($\mu$A/m$^2$)')] + ([(spread_norm, 'Purples', r'Spread ($\mu$A/m$^2$)')] if spreads else [])
	for bar_number, (bar_norm, cmap, label) in enumerate(bars):
		bar = mark_scale(fig.colorbar(mpl.cm.ScalarMappable(norm=bar_norm, cmap=cmap), cax=fig.add_axes([0.885 + 0.06 * bar_number, bar_bottom, 0.014, bar_height])))
		bar.set_label(label, fontsize=20)
		bar.ax.tick_params(labelsize=16)
	fig.suptitle(title, fontsize=24, fontweight='bold', y=1 - 0.25 / height)
	return fig


def _subset_scores(observed, predicted) -> tuple:
	'''(NRMSE, correlation).'''
	observed, predicted = np.asarray(observed, float).ravel(), np.asarray(predicted, float).ravel()
	return np.sqrt(((predicted - observed) ** 2).mean()) / observed.std(), np.corrcoef(predicted, observed)[0, 1]


def _score_box(ax, nrmse: float, corr: float, x: float, y: float) -> None:
	ax.text(x, y, f'NRMSE: {nrmse:.3f}\nCorr: {corr:.3f}', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(facecolor='white'))


def _integrated_current_panel(fig, ax, evaluation: Evaluation, model_number: int, index=None, bar_label=None) -> None:
	'''One model's total integrated current against AMPERE: a 2-D histogram in the model's colour.'''
	observed = evaluation.ampere_totals if index is None else evaluation.ampere_totals[index]
	predicted = evaluation.model_totals[model_number] if index is None else evaluation.model_totals[model_number, index]
	upper = (np.percentile(observed, 99.9) * 1.1 if index is None else AMPERE_SCALE_FACTOR * observed.max()) / 1e3
	image = ax.hist2d(observed / 1e3, predicted / 1e3, bins=60 if index is None else 40, range=[[0, upper], [0, upper]], norm=colors.LogNorm(),
					  cmap=model_cmap(evaluation.models[model_number].colour, 'density'), cmin=1)[3]
	fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label=bar_label)
	ax.plot([0, upper], [0, upper], color='#555555', ls='--', lw=1.2)
	ax.set_xlim(0, upper)
	ax.set_ylim(0, upper)
	ax.set_aspect('equal')
	ax.set_xlabel('AMPERE (MA)')
	_score_box(ax, *_subset_scores(observed, predicted), 0.03, 0.96)


def _fac_panel(fig, ax, evaluation: Evaluation, model_number: int, index=None, observed=None, bar_label=None) -> None:
	'''One model's current density per cell against AMPERE: a 2-D histogram in the model's colour.'''
	if index is None:
		histogram = evaluation.fac_histogram[model_number]
		nrmse, corr = evaluation.metrics.iloc[model_number]['nrmse'], evaluation.metrics.iloc[model_number]['corr']
		limit = FAC_HISTOGRAM_BINS[-1]
	else:
		predicted = evaluation.models[model_number].take('mean', index)
		histogram = np.histogram2d(observed.ravel(), predicted.ravel(), bins=(FAC_HISTOGRAM_BINS, FAC_HISTOGRAM_BINS))[0]
		nrmse, corr = _subset_scores(observed, predicted)
		limit = min(FAC_HISTOGRAM_BINS[-1], AMPERE_SCALE_FACTOR * np.abs(observed).max())
	mesh = ax.pcolormesh(FAC_HISTOGRAM_BINS, FAC_HISTOGRAM_BINS, np.where(histogram > 0, histogram, np.nan).T, norm=colors.LogNorm(),
						 cmap=model_cmap(evaluation.models[model_number].colour, 'density'))
	fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02, label=bar_label)
	ax.plot([-limit, limit], [-limit, limit], color='#555555', ls='--', lw=1.2)
	ax.set_xlim(-limit, limit)
	ax.set_ylim(-limit, limit)
	ax.set_aspect('equal')
	ax.set_xlabel(r'AMPERE ($\mu$A/m$^2$)')
	_score_box(ax, nrmse, corr, 0.55, 0.12)


def scatter_integrated_figure(evaluation: Evaluation, index=None, title: str = 'all test maps'):
	'''Predicted against AMPERE total integrated current, one panel per model.'''
	number_of_models = len(evaluation.models)
	fig, axes = plt.subplots(1, number_of_models, figsize=(4.8 * number_of_models, 5.2), squeeze=False, sharey=True, constrained_layout=True)
	fig.get_layout_engine().set(w_pad=0.02, wspace=0.0)
	for model_number, ax in enumerate(axes[0]):
		_integrated_current_panel(fig, ax, evaluation, model_number, index, 'maps per bin' if model_number == number_of_models - 1 else None)
		ax.set_title(evaluation.models[model_number].name, fontsize=17)
	axes[0, 0].set_ylabel('Predicted (MA)')
	fig.suptitle(f'Total integrated current, {title}', fontsize=24, fontweight='bold')
	return fig


def scatter_fac_figure(evaluation: Evaluation, index=None, title: str = 'all test maps'):
	'''Predicted against AMPERE current density per cell, one panel per model.'''
	number_of_models = len(evaluation.models)
	fig, axes = plt.subplots(1, number_of_models, figsize=(5 * number_of_models, 5), squeeze=False, sharey=True, constrained_layout=True)
	observed = None if index is None else evaluation.ampere_at(index)
	for model_number, ax in enumerate(axes[0]):
		_fac_panel(fig, ax, evaluation, model_number, index, observed, 'cells per bin')
		ax.set_title(evaluation.models[model_number].name, fontsize=17)
	axes[0, 0].set_ylabel(r'Predicted ($\mu$A/m$^2$)')
	fig.suptitle(f'Current density per cell, {title}', fontsize=24, fontweight='bold')
	return fig


def scatter_combined_figure(evaluation: Evaluation, index=None, title: str = 'all test maps'):
	'''Both comparisons, one column per model: current density per cell (top) and total integrated current (bottom).'''
	number_of_models = len(evaluation.models)
	fig, axes = plt.subplots(2, number_of_models, figsize=(5 * number_of_models, 8.9), squeeze=False, constrained_layout=True)
	fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.0, hspace=0.02)
	observed = None if index is None else evaluation.ampere_at(index)
	for model_number in range(number_of_models):
		last = model_number == number_of_models - 1
		_fac_panel(fig, axes[0, model_number], evaluation, model_number, index, observed, 'cells per bin' if last else None)
		_integrated_current_panel(fig, axes[1, model_number], evaluation, model_number, index, 'maps per bin' if last else None)
		axes[0, model_number].set_title(evaluation.models[model_number].name, fontsize=19)
	axes[0, 0].set_ylabel('Current density per cell\n' + r'predicted ($\mu$A/m$^2$)', fontsize=16)
	axes[1, 0].set_ylabel('Total integrated current\npredicted (MA)', fontsize=16)
	fig.suptitle(f'Model against AMPERE, {title}', fontsize=24, fontweight='bold')
	return fig


def cell_metric_figure(evaluation: Evaluation, table: np.ndarray, kind: str, label: str, title: str = 'all test maps', log_tail: bool = False):
	'''
	A per-cell metric, one polar panel per model in its own colour. kind: 'skill', 'skill_r' or 'diverging' (model_cmap).
	log_tail: an unbounded metric (normalised RMSE), where only a far-off model gets a linear-then-log scale.
	'''
	number_of_models = len(evaluation.models)
	if log_tail:
		norms = positive_norms(table, [model.name for model in evaluation.models])
	elif kind == 'diverging':
		top = np.nanmax(np.abs(table))
		norms = [colors.Normalize(-top, top)] * number_of_models
	else:
		norms = [colors.Normalize(np.nanmin(table), np.nanmax(table))] * number_of_models
	fig, axes = plt.subplots(1, number_of_models, figsize=(5.5 * number_of_models, 6.4), subplot_kw={'projection': 'polar'}, squeeze=False)
	for model_number, ax in enumerate(axes[0]):
		cmap = model_cmap(evaluation.models[model_number].colour, kind)
		polar_map(ax, table[model_number], cmap, norms[model_number], evaluation.models[model_number].name)
		panel_colorbar(fig, ax, cmap, norms[model_number], label)
	fig.suptitle(f'{label} per cell, {title}', fontsize=19)
	return fig


def calibration_figure(results: dict, tau: float, title: str):
	'''PIT histograms, interval coverage and spread-skill, on all cells (top) and strong cells (bottom).'''
	fig, axes = plt.subplots(2, 3, figsize=(19, 11), squeeze=False)
	centres = (PIT_BINS[:-1] + PIT_BINS[1:]) / 2
	for row_number, key in enumerate(('all', 'strong')):
		cells = 'all cells' if key == 'all' else f'strong cells (|AMPERE| > {tau:.2f})'
		ax = axes[row_number, 0]
		for name, result in results.items():
			ax.step(centres, result['pit'][key], where='mid', color=result['colour'], lw=1.8, label=name + ('' if result['members'] else ' (normal approx.)'))
		ax.axhline(1, color='black', ls='--', lw=1)
		ax.set_xlim(0, 1)
		ax.set_ylim(0)
		ax.set_xlabel('PIT')
		ax.set_ylabel('density')
		ax.set_title(f'PIT histogram - {cells}', fontsize=15)
		ax.legend(fontsize=12)

		ax = axes[row_number, 1]
		for name, result in results.items():
			ax.plot(NOMINAL_INTERVALS * 100, result['coverage'][key] * 100, 'o-', color=result['colour'], lw=1.8, label=name)
		ax.plot([0, 100], [0, 100], 'k--', lw=1)
		ax.set_xlim(0, 100)
		ax.set_ylim(0, 100)
		ax.set_aspect('equal')
		ax.set_xlabel('nominal central interval (%)')
		ax.set_ylabel('AMPERE inside the interval (%)')
		ax.set_title(f'Reliability - {cells}', fontsize=15)

		ax = axes[row_number, 2]
		upper = 0
		for name, result in results.items():
			keep = result['strong'] if key == 'strong' else np.ones_like(result['strong'])
			if keep.sum() < 50:
				continue
			spread, rmse = spread_skill(result['spread'][keep], result['squared_error'][keep])
			ax.plot(spread, rmse, 'o-', color=result['colour'], lw=1.8, label=name)
			upper = max(upper, spread.max(), rmse.max())
		ax.plot([0, upper * 1.05], [0, upper * 1.05], 'k--', lw=1)
		ax.set_xlim(0, upper * 1.05)
		ax.set_ylim(0, upper * 1.05)
		ax.set_aspect('equal')
		ax.set_xlabel(r'predicted spread ($\mu$A/m$^2$)')
		ax.set_ylabel(r'RMSE of the mean ($\mu$A/m$^2$)')
		ax.set_title(f'Spread-skill - {cells}', fontsize=15)
	number_of_maps = next(iter(results.values()))['maps'] if results else 0
	fig.suptitle(f'Calibration - {title} ({number_of_maps:,} maps)', fontsize=20, fontweight='bold')
	fig.tight_layout()
	return fig


def reliability_figure(results_by_subset: dict, forecast_thresholds: dict):
	'''
	The fraction of AMPERE values inside the ensemble's p % prediction interval, against p: all cells and cells where the
	model predicts a large current, for the whole test set and each storm. On the diagonal the intervals are calibrated;
	below it the ensemble is overconfident.
	'''
	number_of_columns = len(results_by_subset)
	thresholds = ', '.join(f"{name.split()[-1]} {value:.2f}" for name, value in forecast_thresholds.items())
	rows = [('all', 'All cells'), ('p90', f'Predicted |FAC| > 90th percentile\n({thresholds} $\\mu$A/m$^2$)')]
	fig, axes = plt.subplots(len(rows), number_of_columns, figsize=(4.8 * number_of_columns, 5 * len(rows)), squeeze=False, constrained_layout=True)
	for column_number, (title, results) in enumerate(results_by_subset.items()):
		for row_number, (key, row_label) in enumerate(rows):
			ax = axes[row_number, column_number]
			ax.plot([0, 100], [0, 100], color='#555555', ls='--', lw=1.2, zorder=0)
			for name, result in results.items():
				nominal, inside = result['coverage_fine'][key]
				ax.plot(nominal * 100, inside * 100, color=result['colour'], lw=2.0, label=name)
			ax.set_xlim(0, 100)
			ax.set_ylim(0, 100)
			ax.set_aspect('equal')
			ax.set_xlabel('Ensemble prediction interval (%)')
			if row_number == 0:
				ax.set_title(title, fontsize=16)
			if column_number == 0:
				ax.set_ylabel(f'{row_label}\nAMPERE inside the interval (%)')
				ax.legend(loc='upper left', fontsize=11, frameon=False)
	fig.suptitle('Reliability of the ensemble prediction intervals', fontsize=20, fontweight='bold')
	return fig


def keogram_figure(evaluation: Evaluation, index, label: str, data: np.ndarray, cmap: str, fac_scale, title: str, mlts=KEOGRAM_MLTS):
	'''MLAT against time at four MLTs for one field (AMPERE, a model's mean, or a spread).'''
	grid, position = on_grid(evaluation.times[index])
	data = gridded(data, grid, position)
	time_edges = np.concatenate([grid.values, [grid.values[-1] + (grid.values[1] - grid.values[0])]])
	latitude_edges = np.concatenate([[90.5], MLAT_VALUES - 0.5])
	norm = fac_scale if cmap == 'bwr' else colors.Normalize(0, np.nanmax(data[..., mlts]))
	fig, axes = plt.subplots(2, 2, figsize=(18, 10), squeeze=False)
	for ax, mlt in zip(axes.ravel(), mlts):
		mesh = ax.pcolormesh(time_edges, latitude_edges, data[:, :, mlt].T, cmap=cmap, norm=norm)
		ax.set_ylim(40, 90)
		ax.set_ylabel('MLAT (deg)')
		ax.set_title(f'MLT = {mlt} h', fontsize=15, fontweight='bold')
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
		ax.tick_params(axis='x', rotation=30, labelsize=11)
	mark_scale(fig.colorbar(mesh, ax=axes.ravel().tolist(), label=r'$\mu$A/m$^2$', fraction=0.03))
	fig.suptitle(f'{label} over time at four MLTs - {title}', fontsize=19, fontweight='bold')
	return fig


def mean_maps_figure(evaluation: Evaluation, subsets, saturate=()):
	'''Mean maps, AMPERE and every model. subsets: [(name, positions or None for all maps)].'''
	number_of_models = len(evaluation.models)
	mean_rows = []
	for subset_name, index in subsets:
		if index is None:
			row = [evaluation.y_sum / evaluation.number_of_maps] + [evaluation.sums['p'][model_number] / evaluation.number_of_maps for model_number in range(number_of_models)]
		else:
			row = [evaluation.ampere_at(index).mean(0)] + [model.take('mean', index).mean(0) for model in evaluation.models]
		mean_rows.append((subset_name, row))
	labels = ['AMPERE'] + [model.name for model in evaluation.models]
	norm = fac_norm({label: [row[column] for _, row in mean_rows] for column, label in enumerate(labels)}, saturate)
	fig, axes = plt.subplots(len(mean_rows), number_of_models + 1, figsize=(4.5 * (number_of_models + 1), 4.5 * len(mean_rows)),
							 subplot_kw={'projection': 'polar'}, squeeze=False, gridspec_kw={'wspace': 0.4})
	for row_number, (subset_name, row) in enumerate(mean_rows):
		for column_number, grid in enumerate(row):
			mesh = polar_map(axes[row_number, column_number], grid, 'bwr', norm, f'{labels[column_number]}\n({subset_name})')
	mark_scale(fig.colorbar(mesh, ax=axes.ravel().tolist(), label=r'Mean FAC ($\mu$A/m$^2$)', fraction=0.02))
	fig.suptitle('Mean FAC', fontsize=19, fontweight='bold')
	return fig


def regional_metrics_figure(evaluation: Evaluation, hss_values: dict, nrmse: np.ndarray, corr: np.ndarray, subset_name: str):
	'''HSS of the 12 regions at each percentile threshold, then per-cell normalised RMSE and correlation; one column per model.'''
	number_of_models, number_of_hss_rows = len(evaluation.models), len(PERCENTILES)
	ratios = [1, 0.2] * (number_of_hss_rows + 2)											# a short spacer row under every row for its colour bars
	height = 4.6 * sum(ratios) + 2.2
	fig = plt.figure(figsize=(5 * number_of_models, height))
	grid = fig.add_gridspec(len(ratios), number_of_models, height_ratios=ratios, hspace=0.2, wspace=0.15, top=1 - 1.9 / height, bottom=0.8 / height,
							left=0.08, right=0.98)
	axes = np.array([[fig.add_subplot(grid[row, column], projection='polar') for column in range(number_of_models)] for row in range(0, len(ratios), 2)])
	finite = [value for value in hss_values.values() if np.isfinite(value)]
	hss_norm = colors.Normalize(min(finite), max(finite)) if finite else colors.Normalize(0, 1)
	nrmse_norms = positive_norms(nrmse, [model.name for model in evaluation.models], SATURATE.get(subset_name, ()))
	corr_max = np.nanmax(np.abs(corr))
	corr_norm = colors.Normalize(-corr_max, corr_max)
	for column_number, model in enumerate(evaluation.models):
		for row_number, key in enumerate(PERCENTILES):
			ax = axes[row_number, column_number]
			polar_axes(ax)
			ax.set_ylim(0, 40)
			ax.set_facecolor('#ececec')												# regions without a value
			for region in REGIONS:
				value = hss_values[(model.name, region['label'], key)]
				if not np.isfinite(value):
					continue
				rows, columns = region_rows_columns(region)
				arc = np.linspace(columns[0], columns[0] + len(columns), 100) * 2 * np.pi / NUMBER_OF_MLT
				ax.fill_between(arc, rows[0], rows[-1] + 1, color=model_cmap(model.colour, 'skill')(hss_norm(value)), edgecolor='white', lw=0.6, zorder=2)
				ax.text(arc[50], (rows[0] + rows[-1] + 1) / 2, f'{value:.2f}', ha='center', va='center', fontsize=11, fontweight='bold', color='black',
						path_effects=HALO, zorder=5)
			if row_number == 0:
				ax.set_title(model.name, fontsize=19)
			if column_number == 0:
				ax.set_ylabel(f"HSS {key.replace('p', '')}th pct", fontsize=18, labelpad=25)
		polar_map(axes[number_of_hss_rows, column_number], nrmse[column_number], model_cmap(model.colour, 'skill_r'), nrmse_norms[column_number], rmax=40)
		polar_map(axes[number_of_hss_rows + 1, column_number], corr[column_number], model_cmap(model.colour, 'diverging'), corr_norm, rmax=40)
		for row_number in range(number_of_hss_rows):
			panel_colorbar(fig, axes[row_number, column_number], model_cmap(model.colour, 'skill'), hss_norm, 'HSS')
		panel_colorbar(fig, axes[number_of_hss_rows, column_number], model_cmap(model.colour, 'skill_r'), nrmse_norms[column_number], 'Norm RMSE')
		panel_colorbar(fig, axes[number_of_hss_rows + 1, column_number], model_cmap(model.colour, 'diverging'), corr_norm, 'Corr')
	axes[number_of_hss_rows, 0].set_ylabel('Norm RMSE', fontsize=18, labelpad=25)
	axes[number_of_hss_rows + 1, 0].set_ylabel('Corr', fontsize=18, labelpad=25)
	fig.suptitle(f"Regional model metrics - {'all test maps' if subset_name == 'all' else subset_name}", fontsize=25, fontweight='bold', y=1 - 0.45 / height)
	return fig


def region_time_series_figure(evaluation: Evaluation, index, title: str):
	'''The mean |FAC| of the 12 regions through a storm (10-minute means), with AMPERE's percentile thresholds in grey.'''
	times = pd.to_datetime(evaluation.times[index])
	fig, axes = plt.subplots(3, 4, figsize=(24, 12), sharex=True, squeeze=False)
	for region_number, (ax, region) in enumerate(zip(axes.ravel(), REGIONS)):
		observed = pd.Series(evaluation.region_ampere[index, region_number], index=times).resample(f'{HSS_WINDOW_MINUTES}min').mean()
		ax.step(observed.index, observed.values, where='post', color='black', lw=1.4, label='AMPERE')
		for model_number, model in enumerate(evaluation.models):
			predicted = pd.Series(evaluation.region_predicted[model_number, index, region_number], index=times).resample(f'{HSS_WINDOW_MINUTES}min').mean()
			ax.step(predicted.index, predicted.values, where='post', color=model.colour, ls=LINESTYLES.get(model.name, '-'), lw=1.6, alpha=0.9, label=model.name)
		for key, style in zip(PERCENTILES, ['--', '--', '-.', ':']):
			ax.axhline(evaluation.thresholds[region['label']][key], color='grey', lw=0.8, ls=style)
		ax.set_ylim(0, AMPERE_SCALE_FACTOR * np.nanmax(observed.values))
		ax.set_title(region['label'], fontsize=15, fontweight='bold')
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
	axes[0, 0].legend(fontsize=12)
	for ax in axes[:, 0]:
		ax.set_ylabel(r'Mean |FAC| ($\mu$A/m$^2$)')
	fig.suptitle(f'Regional mean |FAC| ({HSS_WINDOW_MINUTES}-min block means; grey: AMPERE 50/75/90/99th percentiles) - {title}', fontsize=18)
	fig.tight_layout()
	return fig


def conditional_figure(evaluation: Evaluation, omni: pd.DataFrame, parameter: str):
	'''Mean maps split by an IMF component at -2 / 0 / +2 nT (rows), AMPERE and every model (columns), MLAT 60-90.'''
	number_of_models = len(evaluation.models)
	matched = pd.merge_asof(pd.DataFrame({'time': pd.to_datetime(evaluation.times).astype('datetime64[ns]')}),
							omni[[parameter]].dropna().rename_axis('time').reset_index().astype({'time': 'datetime64[ns]'}),
							on='time', direction='nearest', tolerance=pd.Timedelta('10min'))[parameter].values
	low, high = CONDITION_SPLITS
	splits = [(f'{parameter} <= {low} nT', matched <= low), (f'{low} < {parameter} <= 0', (matched > low) & (matched <= 0)),
			  (f'0 < {parameter} <= {high}', (matched > 0) & (matched <= high)), (f'{parameter} > {high} nT', matched > high)]
	grids = []
	for _, keep in splits:
		index = np.where(keep)[0]
		sums = [np.zeros((NUMBER_OF_LATITUDES, NUMBER_OF_MLT)) for _ in range(number_of_models + 1)]
		for part in np.array_split(index, max(1, len(index) // CHUNK)):
			if len(part):
				sums[0] += evaluation.ampere_at(part).sum(0)
				for model_number, model in enumerate(evaluation.models):
					sums[model_number + 1] += model.take('mean', part).sum(0)
		grids.append([total / max(len(index), 1) for total in sums])
	labels = ['AMPERE'] + [model.name for model in evaluation.models]
	norm = fac_norm({label: [row[column] for row in grids] for column, label in enumerate(labels)})
	fig, axes = plt.subplots(len(splits), number_of_models + 1, figsize=(4.5 * (number_of_models + 1), 4.5 * len(splits)), subplot_kw={'projection': 'polar'},
							 squeeze=False, gridspec_kw={'wspace': 0.4})
	for row_number, ((split_name, keep), row) in enumerate(zip(splits, grids)):
		for column_number, grid in enumerate(row):
			mesh = polar_map(axes[row_number, column_number], grid, 'bwr', norm, labels[column_number] if row_number == 0 else None, rmax=30)
			if column_number == 0:
				axes[row_number, column_number].set_ylabel(f'{split_name}\n({int(keep.sum()):,} maps)', fontsize=15, labelpad=25)
	mark_scale(fig.colorbar(mesh, ax=axes.ravel().tolist(), label=r'Mean FAC ($\mu$A/m$^2$)', fraction=0.02))
	fig.suptitle(f'Mean FAC by IMF {parameter} (MLAT 60-90)', fontsize=19, fontweight='bold')
	return fig


def profile_figure(evaluation: Evaluation, pick: int, mlt: int = PROFILE_MLT, min_separation_deg: int = 2):
	'''Polar maps with the MLT line, then the latitude profiles at that MLT: AMPERE and each model's mean with its member range.'''
	rows = [('AMPERE', evaluation.ampere_at(np.array([pick]))[0], 'black', None)]
	rows += [(model.name, model.take('mean', np.array([pick]))[0], model.colour, model.members_at(pick)) for model in evaluation.models]
	scale = AMPERE_SCALE_FACTOR * np.abs(rows[0][1]).max()
	fig = plt.figure(figsize=(6 * len(rows), 11))
	spec = fig.add_gridspec(2, len(rows), height_ratios=[1.3, 1], hspace=0.2, wspace=0.4)
	for column_number, (label, grid, _, _) in enumerate(rows):
		ax = fig.add_subplot(spec[0, column_number], projection='polar')
		polar_map(ax, grid, 'bwr', colors.Normalize(-scale, scale), label)
		theta = (mlt + 0.5) / NUMBER_OF_MLT * 2 * np.pi
		ax.plot([theta, theta], [0, NUMBER_OF_LATITUDES], color='lime', lw=2.5, zorder=5)
	ax = fig.add_subplot(spec[1, :])
	profile_scale = AMPERE_SCALE_FACTOR * np.abs(rows[0][1][:, mlt]).max()
	handles, names = [], []
	for label, grid, colour, members in rows:
		has_members = members is not None and len(members)
		profile = members[:, :, mlt].mean(0) if has_members else grid[:, mlt]
		line, = ax.plot(MLAT_VALUES, profile, color=colour, ls=LINESTYLES.get(label, '-'), lw=1.8)
		if has_members:
			low, high = np.percentile(members[:, :, mlt], [5, 95], axis=0)
			handles.append((member_range(ax, MLAT_VALUES, low, high, colour), line))
			names.append(f'{label} (ensemble mean, 5-95 %)')
		else:
			handles.append(line)
			names.append(label)
		peaks = find_peaks(np.abs(profile), distance=min_separation_deg)[0]
		for peak in peaks[np.argsort(-np.abs(profile[peaks]))][:3]:
			if abs(profile[peak]) <= profile_scale:
				ax.annotate(f'{MLAT_VALUES[peak]:.0f}' + chr(176), (MLAT_VALUES[peak], profile[peak]), textcoords='offset points',
							xytext=(0, 8 if profile[peak] > 0 else -14), ha='center', fontsize=12, color=colour)
	ax.axhline(0, color='grey', lw=0.6)
	ax.set_xlim(MLAT_VALUES.max(), MLAT_VALUES.min())
	ax.set_ylim(-profile_scale, profile_scale)
	ax.set_xlabel('MLAT (deg)', fontsize=16)
	ax.set_ylabel(r'FAC ($\mu$A/m$^2$)', fontsize=16)
	ax.legend(handles, names, handler_map={tuple: HandlerTuple(ndivide=1)}, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False,
			  fontsize=21, handlelength=2.5, columnspacing=3)
	ax.set_title(f'Latitude profile at MLT {mlt} h (line: ensemble mean, shaded: 5-95 % of members)', fontsize=17)
	fig.suptitle(f'{pd.Timestamp(evaluation.times[pick]):%Y-%m-%d %H:%M} - MLT = {mlt} h', fontsize=23, fontweight='bold')
	return fig


# =====================================================================================================================
# Everything, saved
# =====================================================================================================================

class FigureWriter:
	'''
	Saves figures and tables to one folder.

	Args:
		output_folder (Path): where they go
		formats (list of str): file formats of the figures, e.g. ['png', 'pdf'] (default ['png'])
		dpi (int): resolution (default 300)
		prefix (str): added to every file name (default '')
	'''

	def __init__(self, output_folder, formats=('png',), dpi: int = 300, prefix: str = ''):
		self.output_folder = Path(output_folder)
		self.output_folder.mkdir(parents=True, exist_ok=True)
		self.formats, self.dpi, self.prefix = list(formats), dpi, prefix

	def figure(self, fig, name: str, dpi=None) -> None:
		'''Saves a figure in each format and closes it. In vector formats the dense parts (maps, histograms) are images.'''
		from matplotlib.collections import PathCollection, PolyCollection, QuadMesh
		for file_format in self.formats:
			if file_format != 'png':
				for ax in fig.axes:
					for collection in ax.collections:
						if isinstance(collection, QuadMesh) or (isinstance(collection, (PolyCollection, PathCollection)) and len(collection.get_paths()) > 500):
							collection.set_rasterized(True)
			fig.savefig(self.output_folder / f'{self.prefix}{name}.{file_format}', dpi=dpi or self.dpi, bbox_inches='tight')
		plt.close(fig)

	def table(self, table: pd.DataFrame, name: str) -> None:
		'''Saves a table as CSV and prints it.'''
		table.to_csv(self.output_folder / f'{self.prefix}{name}.csv', index=False)
		print(f'\n{self.prefix}{name}:\n{table.round(4).to_string(index=False)}')


def evaluation_set(writer: FigureWriter, evaluation: Evaluation, with_physics, tau: float, omni=None, title_suffix: str = '') -> None:
	'''
	Every table and figure of one scoring (and of the scoring with the physics model, for the storm it covers).

	Args:
		writer (FigureWriter): where to save
		evaluation (Evaluation): the models on their common test maps
		with_physics (Evaluation or None): the same models plus MAGE, on MAGE's times
		tau (float): the strong-current threshold, uA/m^2
		omni (pd.DataFrame, optional): IMF By and Bz for the conditional maps
		title_suffix (str): added to the figure titles (default '')
	'''
	writer.table(evaluation.metrics, 'metrics')
	writer.table(monthly_scores(evaluation), 'metrics_by_month')
	ranges, comparisons = bootstrap_tables(evaluation, with_physics)
	writer.table(ranges, 'scores_bootstrap')
	writer.table(comparisons, 'scores_bootstrap_comparison')

	# Integrated current through each storm and through May 2023
	stacked = []
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		marks = scoring.storm_picks(storm) if storm in MARK_POLAR_TIMES else []
		writer.figure(integrated_current_figure(scoring, scoring.storms[storm], f'Total integrated current - {storm} storm{title_suffix}', marks=marks), f'intj_{storm}', 150)
		stacked.append((scoring, scoring.storms[storm], f'{storm} storm', marks))
	if stacked:
		writer.figure(integrated_current_stacked_figure(stacked), 'intj_storms_stacked', 150)
	scoring = with_physics if with_physics is not None else evaluation
	may = scoring.window(MAY_START, MAY_END)
	if len(may) > 10:
		writer.figure(integrated_current_figure(scoring, may, f'Total integrated current - May 2023{title_suffix}', smooth_window=5,
												marks=scoring.picks_near(SAMPLE_TIMES)), 'intj_may_2023', 150)

	# Polar maps
	picks = scoring.picks_near(SAMPLE_TIMES)
	if picks:
		writer.figure(polar_maps_figure(scoring, picks, f'FAC polar maps - May 2023 sample times{title_suffix}'), 'polar_may_2023_samples')
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		writer.figure(polar_maps_figure(scoring, scoring.storm_picks(storm), f'FAC polar maps - {storm} storm{title_suffix}', SATURATE.get(storm, ())), f'polar_{storm}')

	# Predicted against AMPERE, and per-cell metrics
	writer.figure(scatter_integrated_figure(evaluation), 'scatter_integrated', 150)
	writer.figure(scatter_fac_figure(evaluation), 'scatter_fac', 150)
	writer.figure(scatter_combined_figure(evaluation), 'scatter_combined', 150)
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		for name, figure_function in (('integrated', scatter_integrated_figure), ('fac', scatter_fac_figure), ('combined', scatter_combined_figure)):
			writer.figure(figure_function(scoring, scoring.storms[storm], f'{storm} storm'), f'scatter_{name}_{storm}', 150)
	writer.figure(cell_metric_figure(evaluation, evaluation.corr, 'diverging', 'Correlation'), 'corr_polar', 150)
	writer.figure(cell_metric_figure(evaluation, evaluation.nrmse, 'skill_r', 'Normalised RMSE', log_tail=True), 'nrmse_polar', 150)

	# Calibration and reliability
	forecast_thresholds = large_forecast_thresholds(evaluation)
	if forecast_thresholds:
		results_by_subset = {'All test maps': calibration(evaluation, tau, forecast_thresholds)}
		writer.figure(calibration_figure(results_by_subset['All test maps'], tau, 'all test maps'), 'calibration', 130)
		writer.table(calibration_table(results_by_subset['All test maps']), 'calibration_table')
		for storm, index in evaluation.storms.items():
			results_by_subset[f'{storm} storm'] = calibration(evaluation, tau, forecast_thresholds, index)
			writer.figure(calibration_figure(results_by_subset[f'{storm} storm'], tau, f'{storm} storm'), f'calibration_{storm}', 130)
		writer.figure(reliability_figure(results_by_subset, forecast_thresholds), 'reliability_subsets', 150)

	# Keograms: AMPERE, every model and the first model's spread, on one FAC scale per storm
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		index = scoring.storms[storm]
		fields = [('AMPERE', scoring.ampere_at(index), 'bwr')] + [(model.name, model.take('mean', index), 'bwr') for model in scoring.models]
		fields += [(f'{model.name} spread', model.take('spread', index), 'Purples') for model in scoring.models[:1] if model.spread is not None]
		fac_scale = fac_norm({name: [data[..., KEOGRAM_MLTS]] for name, data, cmap in fields if cmap == 'bwr'}, SATURATE.get(storm, ()))
		for label, data, cmap in fields:
			writer.figure(keogram_figure(scoring, index, label, data, cmap, fac_scale, f'{storm} storm'), f"keogram_{storm}_{label.replace(' ', '_')}")

	# Mean maps, regional metrics, regional time series, conditional maps
	first_storm = next(iter(evaluation.storms), None)
	subsets = ([(f'{first_storm} storm', evaluation.storms[first_storm])] if first_storm else []) + [('all test maps', None)]
	writer.figure(mean_maps_figure(evaluation, subsets, SATURATE.get(first_storm, ())), 'mean_maps')
	hss_tables = []
	for subset in ['all'] + list(evaluation.storms):
		scoring = evaluation if subset == 'all' else storm_evaluation(evaluation, with_physics, subset)
		values, subset_nrmse, subset_corr, table = regional_scores(scoring, subset)
		hss_tables.append(table)
		writer.figure(regional_metrics_figure(scoring, values, subset_nrmse, subset_corr, subset), f'regional_metrics_{subset}', 110)
	writer.table(pd.concat(hss_tables), 'regional_metrics')
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		writer.figure(region_time_series_figure(scoring, scoring.storms[storm], f'{storm} storm'), f'region_ts_{storm}')
	if omni is not None:
		for parameter in ('BZ_GSM', 'BY_GSM'):
			writer.figure(conditional_figure(evaluation, omni, parameter), f'conditional_{parameter}')

	# Latitude profiles: each storm's integrated-current peak, and PROFILE_TIMES
	picks = []
	for storm in evaluation.storms:
		scoring = storm_evaluation(evaluation, with_physics, storm)
		index = scoring.storms[storm]
		picks.append((scoring, index[np.argmax(scoring.ampere_totals[index])]))
	for profile_time in PROFILE_TIMES:
		scoring = with_physics if with_physics is not None and with_physics.picks_near([profile_time]) else evaluation
		picks += [(scoring, pick) for pick in scoring.picks_near([profile_time])]
	for scoring, pick in picks:
		writer.figure(profile_figure(scoring, pick), f"profile_{pd.Timestamp(scoring.times[pick]):%Y%m%d_%H%M}_mlt{PROFILE_MLT}")


def main():
	parser = argparse.ArgumentParser(description='Evaluation figures and tables of the pooled ensembles (see the module docstring).')
	parser.add_argument('--models', nargs='+', default=['sci', 'op'], help="models in config.json 'models' (default sci op)")
	parser.add_argument('--pooled-folder', action='append', default=[], metavar='MODEL=FOLDER', help="a model's pooled folder (default <run folder>/<model>/pooled)")
	parser.add_argument('--seed-folders', action='append', default=[], metavar='MODEL=FOLDER,FOLDER', help="a model's seed test folders (default from config)")
	parser.add_argument('--previous', default=None, help='folder of the previous ML-FAC model (times.npy, mean.npy)')
	parser.add_argument('--original-acorn', default=None, help="the original ACORN's results pickle")
	parser.add_argument('--mage', default=None, help='folder of CCMC MAGE/IE point-data files')
	parser.add_argument('--mage-cache', default=None, help='.npz of the parsed MAGE maps (written on first use)')
	parser.add_argument('--output', default=None, help='output folder (default <training.output_folder>/figures)')
	parser.add_argument('--formats', nargs='+', default=['png'], help="figure formats, e.g. png pdf (default png)")
	parser.add_argument('--dpi', type=int, default=300)
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	arguments = parser.parse_args()

	plt.rcParams.update(FONT_SIZES)
	config_path = Path(arguments.config)
	config = json.loads(config_path.read_text())
	settings = config['training']
	runs_folder = config_path.parent / settings['output_folder']
	pooled_folders = dict(item.split('=', 1) for item in arguments.pooled_folder)
	seed_folders = {name: folders.split(',') for name, folders in (item.split('=', 1) for item in arguments.seed_folders)}

	models = []
	for model_name in arguments.models:
		models.append(load_acorn(f'ACORN {model_name.capitalize()}', pooled_folders.get(model_name, runs_folder / model_name / 'pooled'),
								 seed_folders.get(model_name, [runs_folder / model_name / f'seed{seed}' / 'test' for seed in settings['seeds']])))
	if arguments.previous:
		models.append(load_mean_folder(PREVIOUS, arguments.previous))
	physics_model, physics_totals = load_mage(arguments.mage, arguments.mage_cache) if arguments.mage or arguments.mage_cache else (None, {})

	tau = json.loads((Path(next(iter(seed_folders.values()))[0]) if seed_folders else runs_folder / arguments.models[0] / f"seed{settings['seeds'][0]}" / 'test')
					 .joinpath('run_info.json').read_text())['tau']
	try:
		omni = load_omni(config_path)
	except (FileNotFoundError, KeyError) as error:
		omni = None
		print(f'No OMNI file for the conditional maps ({error})')

	writer = FigureWriter(arguments.output or runs_folder / 'figures', arguments.formats, arguments.dpi)
	evaluation = Evaluation(models, settings['test_storms'])
	evaluation_set(writer, evaluation, with_physics_model(models, evaluation, physics_model, physics_totals, settings['test_storms']), tau, omni)

	# The original ACORN: the same set on the maps it shares with ACORN Sci (and the previous model)
	if arguments.original_acorn:
		shared_models = [copy.copy(models[0]), load_results_pickle(ORIGINAL_ACORN, arguments.original_acorn)] + [copy.copy(model) for model in models if model.name == PREVIOUS]
		shared = Evaluation(shared_models, settings['test_storms'])
		writer.prefix = 'v1_'
		evaluation_set(writer, shared, with_physics_model(shared_models, shared, physics_model, physics_totals, settings['test_storms']), tau, omni,
					   ' (maps shared with the original ACORN)')
	print(f'\nSaved to {writer.output_folder}')


if __name__ == '__main__':
	main()
