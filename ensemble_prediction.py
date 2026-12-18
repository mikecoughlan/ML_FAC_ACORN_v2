"""
ensemble_prediction.py
======================

Runs the ACORN v2 ensemble (3 trained models x 8 members = 24 members) for any set of times.

Quick start
-----------
	from ensemble_prediction import ACORNEnsemble

	acorn = ACORNEnsemble('sci')                                                  # or 'op' (no ground-based indices)
	result = acorn.predict(times='2023-05-06 05:00')                              # one time
	result = acorn.predict(start='2023-05-06', end='2023-05-07', frequency_minutes=10)    # a range
	result = acorn.predict(date='2023-05-06')                                     # a whole day, every 2 minutes
	result = acorn.predict(timestamps_file='my_times.txt')                        # times listed in a file

	result.mean          # (n_times, 50, 24) ensemble-mean current density, uA/m^2 (the forecast)
	result.std           # (n_times, 50, 24) ensemble spread (its uncertainty)
	result.members       # (n_times, 24, 50, 24) the individual members
	result.times         # the times predicted
	result.save('out.npz')                                                        # load_prediction('out.npz') reads it back

or from the command line: python run_acorn.py --help

For live data (the Op model in real time) see realtime_inputs.py and run_realtime.py. They build the input parameters
themselves and pass them to ACORNEnsemble.predict_from_parameters(), which uses the same windows, scaling and members as
predict().

How a prediction is made
------------------------
For every requested time t:
	1. The input parameters are read from data/ for the 6 hours before t (data_prep.InputPreparer.load_parameters): solar
	   wind and IMF from OMNI, F10.7, and for the Sci model the SuperMAG and SYM-H/ASY-H indices. Gaps of up to 10 minutes
	   are interpolated; longer gaps are left missing.
	2. The 6-hour window ending at t is cut (InputPreparer.build_windows) and standardised with the scaler, with missing
	   values set to the training mean and flagged in a mask channel (InputPreparer.scale_windows).
	3. Each of the three trained models runs its 8 members, each member with its own fixed noise draw
	   (model_classes.member_noise), giving 24 maps. Their mean and spread are returned with them.
	4. The noise floor: |j| < 0.1 uA/m^2 (AMPERE's noise level) is set to 0 in the mean and the members.
	   predict(noise_floor=None) keeps the raw network output.

The same time always gives the same 24 members, whatever else is requested with it.

Output grid: 50 x 24, row 0 = 89 deg MLAT ... row 49 = 40 deg MLAT (AACGM-v2, northern hemisphere), column m = MLT m.
Values: radial current density in uA/m^2, positive upward (out of the ionosphere), on AMPERE's grid (the Iridium
altitude, about 780 km), so directly comparable with AMPERE j_r maps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

try:
	from tqdm.auto import tqdm
except ImportError:														# progress bars are optional
	tqdm = None

from data_prep import InputPreparer
from model_classes import NoisyTEMD, member_noise, member_noise_seed, run_members

PACKAGE_DIR = Path(__file__).resolve().parent
MLAT = np.arange(89, 39, -1)											# row 0 = 89 deg ... row 49 = 40 deg
MLT = np.arange(24)														# column m = MLT m
NOISE_FLOOR = 0.1														# uA/m^2: |j| below it is set to 0 (AMPERE's noise level)
INTEGRATION_FLOOR = 0.1													# uA/m^2: cells with |j| <= this are left out of the integrated current

# Times are processed in groups, with one read of the data files per group. A new group starts after a gap of more than
# GROUP_GAP between requested times, or when a group would span more than GROUP_SPAN (this keeps the memory use small).
GROUP_GAP = pd.Timedelta(hours=12)
GROUP_SPAN = pd.Timedelta(days=31)

# Extra data read before and after each group, so the gap filling sees the values on both sides of every gap, as a read of
# the whole record would. A gap of up to 10 minutes ending at or just before t is therefore filled using the first value
# after it. In real time no later value exists yet, and such a gap stays missing (and flagged) instead.
READ_MARGIN = pd.Timedelta(days=1)


# =====================================================================================================================
# The result of a prediction
# =====================================================================================================================

@dataclass
class ACORNPrediction:
	'''
	The output of ACORNEnsemble.predict() and predict_from_parameters().

	Args:
		times (pd.DatetimeIndex): (n,) the times predicted (requested times that could not be predicted are in skipped)
		mean (np.ndarray): (n, 50, 24) ensemble mean, uA/m^2 (the forecast)
		std (np.ndarray): (n, 50, 24) ensemble spread: the standard deviation of the 24 members with the (M+1)/M
			finite-ensemble factor, uA/m^2 (the forecast uncertainty). Always from the unfloored members.
		members (np.ndarray or None): (n, 24, 50, 24) the members, or None if not kept. Members 0-7 come from the first
			trained model, 8-15 from the second and 16-23 from the third (see member_training_seed).
		missing_fraction (np.ndarray): (n,) fraction of the 120 window steps where at least one input parameter was
			missing. A quality flag: above about 0.5 the prediction leans heavily on the training mean.
		parameter_missing_fraction (np.ndarray): (n, n_parameters) the same for each input parameter
		model (str): 'sci' or 'op'
		input_params (list of str): the input parameters used
		member_training_seed (np.ndarray): (24,) training seed of each member
		skipped (dict): {time: reason} for requested times that were not predicted (default empty)
		noise_floor (float or None): the floor applied to mean and members, uA/m^2, or None for the raw output (default 0.1)
	'''
	times: pd.DatetimeIndex
	mean: np.ndarray
	std: np.ndarray
	members: Optional[np.ndarray]
	missing_fraction: np.ndarray
	parameter_missing_fraction: np.ndarray
	model: str
	input_params: list
	member_training_seed: np.ndarray
	skipped: dict = field(default_factory=dict)
	noise_floor: Optional[float] = NOISE_FLOOR

	def __len__(self):
		return len(self.times)

	def save(self, file_path) -> Path:
		'''
		Saves the prediction to a compressed numpy archive (.npz; the suffix is added if missing).

		Arrays: times (ISO strings), mean, std, members (if kept), missing_fraction, parameter_missing_fraction, mlat, mlt,
		input_params, member_training_seed, model, noise_floor (NaN if none), skipped_times, skipped_reasons. Read it back
		with load_prediction(file_path), or as a plain dict with dict(np.load(file_path)).

		Args:
			file_path (str or Path): where to write

		Returns:
			Path: the file written
		'''
		file_path = Path(file_path)
		if file_path.suffix != '.npz':
			file_path = file_path.with_name(file_path.name + '.npz')
		arrays = {'times': self.times.values.astype('datetime64[s]').astype(str), 'mean': self.mean, 'std': self.std,
				  'missing_fraction': self.missing_fraction, 'parameter_missing_fraction': self.parameter_missing_fraction,
				  'mlat': MLAT, 'mlt': MLT, 'input_params': np.array(self.input_params),
				  'member_training_seed': self.member_training_seed, 'model': np.array(self.model),
				  'noise_floor': np.nan if self.noise_floor is None else self.noise_floor,
				  'skipped_times': np.array([str(time) for time in self.skipped], dtype=str),
				  'skipped_reasons': np.array(list(self.skipped.values()), dtype=str)}
		if self.members is not None:
			arrays['members'] = self.members
		np.savez_compressed(file_path, **arrays)
		return file_path


def load_prediction(file_path) -> ACORNPrediction:
	'''
	Reads a file written by ACORNPrediction.save() back into an ACORNPrediction. Files from before the rename of
	driver_missing_fraction to parameter_missing_fraction are read too.

	Args:
		file_path (str or Path): the .npz file

	Returns:
		ACORNPrediction
	'''
	with np.load(file_path, allow_pickle=False) as stored:
		noise_floor = float(stored['noise_floor'])
		missing_key = 'parameter_missing_fraction' if 'parameter_missing_fraction' in stored.files else 'driver_missing_fraction'
		return ACORNPrediction(
			times=pd.DatetimeIndex(pd.to_datetime(stored['times'])), mean=stored['mean'], std=stored['std'],
			members=stored['members'] if 'members' in stored.files else None,
			missing_fraction=stored['missing_fraction'], parameter_missing_fraction=stored[missing_key],
			model=str(stored['model']), input_params=[str(name) for name in stored['input_params']],
			member_training_seed=stored['member_training_seed'],
			skipped=dict(zip(pd.to_datetime(stored['skipped_times']), [str(reason) for reason in stored['skipped_reasons']])),
			noise_floor=None if np.isnan(noise_floor) else noise_floor)


# =====================================================================================================================
# The ensemble
# =====================================================================================================================

class ACORNEnsemble:
	'''
	The pooled ACORN v2 ensemble of one model.

	Args:
		model (str): 'sci' (needs SuperMAG and SYM-H/ASY-H; the more skilful) or 'op' (solar wind, IMF and F10.7 only)
			(default 'sci')
		device (str, optional): 'cpu', 'cuda' or 'mps' (default CUDA if available, else CPU)
		member_seed (int): 0 gives the default set of 24 members; any other integer gives a different, equally fixed set
			(default 0)
		config_path (str or Path, optional): config.json (default the one next to this file)
		verbose (bool): print a line describing the loaded ensemble (default True)
	'''

	def __init__(self, model: str = 'sci', device: Optional[str] = None, member_seed: int = 0,
				 config_path: Optional[str] = None, verbose: bool = True):

		config_path = Path(config_path) if config_path else PACKAGE_DIR / 'config.json'
		self.config = json.loads(config_path.read_text())
		if model not in self.config['models']:
			raise ValueError(f"model must be one of {list(self.config['models'])}, not {model!r}")
		self.model_name = model
		self.settings = self.config['models'][model]
		self.input_params = list(self.settings['input_params'])
		self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
		self.model_folder = config_path.parent / self.settings['folder']			# weights, scaler and SHAP background
		model_folder = self.model_folder

		# The input preparation: window layout, data files and scaler, all from config.json
		self.input_preparer = InputPreparer.from_config(config_path, model)
		self.scaler = self.input_preparer.scaler
		self.data_files = self.input_preparer.data_files
		self.time_history = self.input_preparer.time_history

		# The three trained models, and each one's fixed member noise
		self.models, self.noise, training_seeds = [], [], []
		members_per_model = self.settings['members_per_seed']
		for training_seed in self.settings['training_seeds']:
			checkpoint_path = model_folder / f'seed{training_seed}.pt'
			if not checkpoint_path.exists():
				raise FileNotFoundError(f'{checkpoint_path} is missing. The model weights go in {model_folder} (see README.md).')
			checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
			if list(checkpoint['input_params']) != self.input_params:
				raise ValueError(f'{checkpoint_path} was trained on {checkpoint["input_params"]}, not {self.input_params}')
			network = NoisyTEMD(**checkpoint['model_config'])
			network.load_state_dict(checkpoint['state_dict'])
			self.models.append(network.to(self.device).eval())
			self.noise.append(member_noise(network, members_per_model, member_noise_seed(checkpoint['training_seed'], member_seed)))
			training_seeds.append(int(checkpoint['training_seed']))
		self.member_training_seed = np.repeat(training_seeds, members_per_model)

		# The first and last time each data file has data (written when the package was built), to skip impossible times
		coverage_file = PACKAGE_DIR / 'data' / 'coverage.json'
		self.coverage = json.loads(coverage_file.read_text()) if coverage_file.exists() else {}

		if verbose:
			print(f'ACORN {model} v2: {len(self.models)} trained models x {members_per_model} members = '
				  f'{len(self.member_training_seed)} members on {self.device}; input parameters {self.input_params}')

	# -----------------------------------------------------------------------------------------------------------------
	# Which times
	# -----------------------------------------------------------------------------------------------------------------

	@staticmethod
	def resolve_times(times=None, start=None, end=None, frequency_minutes: int = 2, date=None, timestamps_file=None) -> pd.DatetimeIndex:
		'''
		The requested times as a sorted DatetimeIndex. Give the times in exactly one way.

		Args:
			times: one time or a list of times (strings, datetimes, pd.Timestamp)
			start, end: every frequency_minutes from start to end, both included
			date: every frequency_minutes through one UT day
			timestamps_file (str or Path): a text/CSV file with one time per line (first column; lines starting with # are
				ignored)
			frequency_minutes (int): minutes between the times for start/end and date (default 2, AMPERE's cadence)

		Returns:
			pd.DatetimeIndex: the times in UT, whole minutes only (the input parameters are 1-minute values)
		'''
		ways_given = [times is not None, start is not None or end is not None, date is not None, timestamps_file is not None]
		if sum(ways_given) != 1:
			raise ValueError('Give exactly one of: times, start + end, date, timestamps_file.')
		if times is not None:
			requested = pd.DatetimeIndex(pd.to_datetime([times] if isinstance(times, (str, pd.Timestamp)) else list(times)))
		elif date is not None:
			day = pd.Timestamp(date).normalize()
			requested = pd.date_range(day, day + pd.Timedelta(days=1) - pd.Timedelta(minutes=1), freq=pd.Timedelta(minutes=frequency_minutes))
		elif timestamps_file is not None:
			requested = read_timestamps_file(timestamps_file)
		else:
			if start is None or end is None:
				raise ValueError('start and end must be given together.')
			requested = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=pd.Timedelta(minutes=frequency_minutes))
		requested = requested.tz_convert('UTC').tz_localize(None) if requested.tz is not None else requested
		if (requested != requested.floor('min')).any():
			raise ValueError('Times must be whole minutes (the input parameters are 1-minute values).')
		return requested.sort_values().unique()

	def _outside_coverage(self, times: pd.DatetimeIndex) -> dict:
		'''
		The times whose 6-hour window is not fully inside the span of data of every input parameter (data/coverage.json).

		Args:
			times (pd.DatetimeIndex): the requested times

		Returns:
			dict: {time: reason}
		'''
		reasons = {}
		for parameter in self.input_params:
			span = self.coverage.get(parameter)
			if not span:
				continue
			first_time, last_time = pd.Timestamp(span[0]), pd.Timestamp(span[1])
			too_early = times - pd.Timedelta(minutes=self.time_history - 1) < first_time
			too_late = times > last_time
			for time in times[too_early | too_late]:
				reasons.setdefault(time, f'{parameter} data cover {first_time} to {last_time} only (the 6 h before each time are needed)')
		return reasons

	# -----------------------------------------------------------------------------------------------------------------
	# Prediction
	# -----------------------------------------------------------------------------------------------------------------

	def predict(self, times=None, start=None, end=None, frequency_minutes: int = 2, date=None, timestamps_file=None,
				keep_members: bool = True, batch_size: int = 64, noise_floor: Optional[float] = NOISE_FLOOR,
				progress: bool = True, source: str = 'auto') -> ACORNPrediction:
		'''
		Predicts the current-density maps at the requested times, from the data files in data/ or downloaded data.

		Args:
			times, start, end, frequency_minutes, date, timestamps_file: the times, given in exactly one way (see resolve_times)
			keep_members (bool): keep all 24 member maps, 24 x 4.8 kB per time; turn off for very long runs (default True)
			batch_size (int): input windows run together, each with all 24 members; lower it if memory runs out (default 64)
			noise_floor (float or None): |j| below this (uA/m^2) is set to 0 in the mean and the members (default 0.1,
				AMPERE's noise level). None keeps the raw network output. The mean is taken over the unfloored members and
				then floored; the spread always uses the unfloored members.
			progress (bool): show a progress bar (needs tqdm) and status messages (default True)
			source (str): 'files' (the data files in data/), 'api' (downloaded: OMNI from SPDF, SuperMAG from its web
				service, F10.7 from DRAO; see data_downloads.py), or 'auto': the files if they are present and cover every
				requested time, else the downloads (default 'auto')

		Returns:
			ACORNPrediction. A time whose 6-hour window falls outside the data is skipped and listed in .skipped. A
				ValueError is raised only if no requested time can be predicted.
		'''
		requested_times = self.resolve_times(times, start, end, frequency_minutes, date, timestamps_file)
		if source == 'auto':
			use_files = self.input_preparer.data_files_available() and not self._outside_coverage(requested_times)
			source = 'files' if use_files else 'api'
			if progress:
				print(f"Input parameters: {'the data files in data/' if use_files else 'downloaded (OMNI, SuperMAG, F10.7)'}")
		skipped = self._outside_coverage(requested_times) if source == 'files' else {}		# data/coverage.json describes the files only
		wanted_times = requested_times[~requested_times.isin(list(skipped))]
		if skipped:
			print(f'{len(skipped)} of {len(requested_times)} time(s) are outside the data and are skipped, e.g. '
				  f'{next(iter(skipped))}: {next(iter(skipped.values()))}')
		if len(wanted_times) == 0:
			raise ValueError('None of the requested times can be predicted with the data in data/.')

		parts = _PredictionParts()
		time_groups = _group_times(wanted_times)
		if progress:
			print(f'Predicting {len(wanted_times)} time(s) from {wanted_times[0]} to {wanted_times[-1]} '
				  f'({len(time_groups)} block(s) of data, {len(self.member_training_seed)} members each)')
		progress_bar = tqdm(total=len(wanted_times), desc='Predicting', unit='map') if progress and tqdm is not None else None
		for group_number, group_times in enumerate(time_groups):

			# Read the input parameters once for the whole group, plus the 6-hour history and a margin for the gap filling
			status = f'block {group_number + 1}/{len(time_groups)}: reading the data from {group_times[0]:%Y-%m-%d}'
			if progress_bar is not None:
				progress_bar.set_postfix_str(status)
			elif progress:
				print('  ' + status)
			read_start = group_times[0] - pd.Timedelta(minutes=self.time_history - 1) - READ_MARGIN
			read_end = group_times[-1] + READ_MARGIN
			if source == 'api':																	# downloads stop at the present
				read_end = min(read_end, pd.Timestamp.now('UTC').tz_localize(None).floor('min'))
			parameter_data = self.input_preparer.load_parameters(read_start, read_end, source=source)

			if progress_bar is not None:
				progress_bar.set_postfix_str(f'block {group_number + 1}/{len(time_groups)}: running the networks')
			self._predict_block(parameter_data, group_times, parts, batch_size, noise_floor, keep_members, progress_bar)

		if progress_bar is not None:
			progress_bar.set_postfix_str('done')
			progress_bar.close()
		return self._finish(parts, wanted_times, skipped, keep_members, noise_floor, progress)

	def predict_from_parameters(self, parameter_data: pd.DataFrame, times=None, keep_members: bool = True, batch_size: int = 64,
								noise_floor: Optional[float] = NOISE_FLOOR, progress: bool = True) -> ACORNPrediction:
		'''
		Predicts from input parameters you supply (e.g. live data, see realtime_inputs.py) instead of the files in data/.

		Args:
			parameter_data (pd.DataFrame): on a continuous 1-minute grid (every minute present, NaN where missing), with the
				model's input_params as columns and gaps of up to 10 minutes already filled (data_prep.fill_short_gaps).
				InputPreparer.load_parameters and realtime_inputs.live_parameters return exactly this.
			times: the times to predict (anything resolve_times accepts as `times`). Default: every minute of parameter_data
				that has 6 hours of data before it. A time without 6 hours of grid before it is skipped (see .skipped).
			keep_members, batch_size, noise_floor, progress: as predict()

		Returns:
			ACORNPrediction
		'''
		missing_columns = [name for name in self.input_params if name not in parameter_data.columns]
		if missing_columns:
			raise ValueError(f'parameter_data is missing the column(s) {missing_columns} needed by the {self.model_name} model.')
		parameter_data = parameter_data[self.input_params]
		expected_grid = pd.date_range(parameter_data.index[0], parameter_data.index[-1], freq='min')
		if len(parameter_data.index) != len(expected_grid) or not (parameter_data.index == expected_grid).all():
			raise ValueError('parameter_data must be on a continuous 1-minute grid (reindex it to every minute, NaN where missing).')

		first_possible_time = parameter_data.index[0] + pd.Timedelta(minutes=self.time_history - 1)
		if times is None:
			requested_times = parameter_data.index[parameter_data.index >= first_possible_time]
		else:
			requested_times = self.resolve_times(times=times)
		outside_data = (requested_times < first_possible_time) | (requested_times > parameter_data.index[-1])
		skipped = {time: f'the data cover {parameter_data.index[0]} to {parameter_data.index[-1]} (the 6 h before each time are needed)'
				   for time in requested_times[outside_data]}
		wanted_times = requested_times[~outside_data]
		if len(wanted_times) == 0:
			raise ValueError(f'None of the requested times has 6 hours of data before it '
							 f'(the data cover {parameter_data.index[0]} to {parameter_data.index[-1]}).')

		parts = _PredictionParts()
		progress_bar = tqdm(total=len(wanted_times), desc='Predicting', unit='map') if progress and tqdm is not None else None
		self._predict_block(parameter_data, wanted_times, parts, batch_size, noise_floor, keep_members, progress_bar)
		if progress_bar is not None:
			progress_bar.close()
		return self._finish(parts, wanted_times, skipped, keep_members, noise_floor, progress)

	def _predict_block(self, parameter_data: pd.DataFrame, times: pd.DatetimeIndex, parts: '_PredictionParts', batch_size: int,
					   noise_floor: Optional[float], keep_members: bool, progress_bar=None) -> None:
		'''
		Runs the networks for `times`, all inside the 1-minute grid of parameter_data, and adds the results to `parts`.

		Args:
			parameter_data (pd.DataFrame): continuous 1-minute grid of the input parameters
			times (pd.DatetimeIndex): the times to predict, each with 6 hours of grid before it
			parts (_PredictionParts): collects the batches
			batch_size, noise_floor, keep_members: as predict()
			progress_bar (tqdm, optional): advanced by the number of windows of each batch
		'''
		window_end_rows = ((times - parameter_data.index[0]) // pd.Timedelta(minutes=1)).to_numpy()
		parameter_values = parameter_data.to_numpy(np.float64)
		for batch_start in range(0, len(times), batch_size):
			unscaled_windows = self.input_preparer.build_windows(parameter_values, window_end_rows[batch_start:batch_start + batch_size])
			network_inputs = self.input_preparer.scale_windows(unscaled_windows)			# (n, 120, n_parameters + 2)
			pooled_members = self._run(network_inputs)									# (n, 24, 50, 24)
			number_of_members = pooled_members.shape[1]

			parts.means.append(_apply_noise_floor(pooled_members.mean(1), noise_floor))
			parts.stds.append(np.sqrt(pooled_members.var(1, ddof=1) * (number_of_members + 1) / number_of_members))
			if keep_members:
				parts.members.append(_apply_noise_floor(pooled_members, noise_floor))
			parts.missing.append(network_inputs[:, :, -2].mean(1))						# the missing-mask channel
			parts.parameter_missing.append(np.isnan(unscaled_windows).mean(1))
			if progress_bar is not None:
				progress_bar.update(len(unscaled_windows))

	def _finish(self, parts: '_PredictionParts', wanted_times: pd.DatetimeIndex, skipped: dict, keep_members: bool,
				noise_floor: Optional[float], progress: bool) -> ACORNPrediction:
		'''Puts the batches together into one ACORNPrediction.'''
		result = ACORNPrediction(
			times=wanted_times, mean=np.concatenate(parts.means), std=np.concatenate(parts.stds),
			members=np.concatenate(parts.members) if keep_members else None,
			missing_fraction=np.concatenate(parts.missing), parameter_missing_fraction=np.concatenate(parts.parameter_missing),
			model=self.model_name, input_params=self.input_params, member_training_seed=self.member_training_seed,
			skipped=skipped, noise_floor=noise_floor)
		mostly_missing = int((result.missing_fraction > 0.5).sum())
		if progress:
			print(f'Predicted {len(result)} time(s) from {wanted_times[0]} to {wanted_times[-1]}'
				  + (f'; {mostly_missing} with more than half of the input window missing (see missing_fraction)' if mostly_missing else ''))
		return result

	def _run(self, network_inputs: np.ndarray) -> np.ndarray:
		'''
		Runs all members of the three models.

		Args:
			network_inputs (np.ndarray): (n, 120, n_parameters + 2) scaled windows

		Returns:
			np.ndarray: (n, 24, 50, 24) float32, the members of all three models in order
		'''
		windows = torch.tensor(network_inputs, dtype=torch.float32, device=self.device)
		with torch.no_grad():
			members_of_each_model = [run_members(model, windows, z, eps) for model, (z, eps) in zip(self.models, self.noise)]
		return torch.cat(members_of_each_model, 1).cpu().numpy().astype(np.float32)


# =====================================================================================================================
# Helpers
# =====================================================================================================================

@dataclass
class _PredictionParts:
	'''The batches of one prediction, put together by ACORNEnsemble._finish.'''
	means: list = field(default_factory=list)
	stds: list = field(default_factory=list)
	members: list = field(default_factory=list)
	missing: list = field(default_factory=list)
	parameter_missing: list = field(default_factory=list)


def integrated_current(maps: np.ndarray, threshold: float = INTEGRATION_FLOOR) -> np.ndarray:
	'''
	Integrated |j| over the northern-hemisphere grid, in MA.

	For the ensemble, take the mean over members of each member's integrated current, not the integrated current of the
	mean map: averaging the members smooths the map and lowers its total.

	Args:
		maps (np.ndarray): (..., 50, 24) current density in uA/m^2 (e.g. result.members for one value per member)
		threshold (float): cells with |j| <= threshold are left out (default 0.1 uA/m^2)

	Returns:
		np.ndarray: (...) integrated |j|, MA. The cell areas (data/cell_areas.json) are those of
			geospacepy.spherical_geometry.grid_surface_integral.
	'''
	magnitude = np.where(np.abs(maps) <= threshold, 0, np.abs(maps))
	return np.einsum('...ij,i->...', magnitude, _row_areas()) * 1e-12				# uA/m^2 x m^2 = uA; x 1e-12 -> MA


def _row_areas() -> np.ndarray:
	'''Area (m^2) of one grid cell in each MLAT row, read once from data/cell_areas.json.'''
	global _ROW_AREAS
	if _ROW_AREAS is None:
		_ROW_AREAS = np.asarray(json.loads((PACKAGE_DIR / 'data' / 'cell_areas.json').read_text())['row_area_m2'])
	return _ROW_AREAS


_ROW_AREAS = None


def read_timestamps_file(file_path) -> pd.DatetimeIndex:
	'''
	Reads times from a text or CSV file: one per line, in the first column, in any format pandas can read (e.g.
	2023-05-06 05:00 or 2023-05-06T05:00:00). Blank lines and lines starting with # are ignored, and a header line that is
	not a time is skipped.

	Args:
		file_path (str or Path): the file

	Returns:
		pd.DatetimeIndex: the times, in file order
	'''
	lines = [line.strip() for line in Path(file_path).read_text().splitlines() if line.strip() and not line.strip().startswith('#')]
	first_column = [line.split(',')[0].strip() for line in lines]
	parsed_times = pd.to_datetime(pd.Series(first_column), errors='coerce', format='mixed')		# lines may use different formats
	if parsed_times.isna().any():
		unreadable = [first_column[i] for i in np.where(parsed_times.isna())[0]]
		if len(unreadable) == 1 and parsed_times.isna().iloc[0]:									# a header line
			parsed_times = parsed_times.iloc[1:]
		else:
			raise ValueError(f'Could not read these lines of {file_path} as times: {unreadable[:5]}')
	return pd.DatetimeIndex(parsed_times)


def _apply_noise_floor(maps: np.ndarray, noise_floor: Optional[float]) -> np.ndarray:
	'''|j| < noise_floor set to 0 (unchanged if noise_floor is None).'''
	if noise_floor is None:
		return maps
	return np.where(np.abs(maps) < noise_floor, 0, maps).astype(np.float32)


def _group_times(times: pd.DatetimeIndex) -> list:
	'''Splits sorted times into groups that are read from the data files together (see GROUP_GAP and GROUP_SPAN).'''
	groups, current_group = [], [times[0]]
	for time in times[1:]:
		if time - current_group[-1] > GROUP_GAP or time - current_group[0] > GROUP_SPAN:
			groups.append(pd.DatetimeIndex(current_group))
			current_group = []
		current_group.append(time)
	groups.append(pd.DatetimeIndex(current_group))
	return groups
