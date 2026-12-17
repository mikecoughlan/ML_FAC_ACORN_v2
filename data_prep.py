"""
data_prep.py
============

Turns the input parameters (solar wind, IMF, F10.7, season and, for the Sci model, geomagnetic indices) into the input
windows the ACORN v2 networks read. The same code prepares the inputs for training and for predictions from the
historical files (run_acorn.py) or from live data (realtime.py).

The steps, for each prediction time t
-------------------------------------
	1. Load the parameters      Read OMNI (solar wind, IMF, SYM-H, ASY-H), SuperMAG (SML, SMU) and F10.7 for a time span and put
	                            them on one continuous 1-minute grid. Each parameter keeps its own values: a minute where one
	                            parameter is missing is not dropped for the others.        (InputPreparer.load_parameters)
	2. Fill short gaps          Gaps of at most interpolation_limit minutes (10) are filled by linear interpolation, parameter
	                            by parameter. Longer gaps stay missing (NaN) in full.        (fill_short_gaps)
	3. Cut the input window     The window of parameter values that ends at t (with the default 6-hour layout):
	                                steps   0-59    5-minute means covering t-359 ... t-60 minutes   (the older 5 hours)
	                                steps  60-119   1-minute values covering t-59 ... t              (the last hour)
	                            A 5-minute mean uses whichever minutes of its block have data; a block with none is missing.
	                                                                                         (InputPreparer.build_windows)
	4. Scale                    Standardise each parameter with the mean and standard deviation of the training inputs
	                            (Scaler), set missing values to 0 (the training mean), and add two channels:
	                                missing mask     1 at every step where any parameter is missing, else 0
	                                time before t    minutes before t / time_history at the centre of each step
	                            The result, (n_times, n_steps, n_parameters + 2), is what the network reads.
	                                                                                         (InputPreparer.scale_windows)

Typical use
-----------
	preparer = InputPreparer.from_config('config.json', 'op')                          # settings, files and scaler of the Op model
	parameter_data = preparer.load_parameters('2023-05-05 22:00', '2023-05-06 06:00')  # steps 1-2
	network_inputs = preparer.inputs_for_times(parameter_data, ['2023-05-06 05:00'])   # steps 3-4

Units and conventions of the input parameters
---------------------------------------------
	Vx                     solar wind velocity, GSE x, km/s (negative = towards Earth, OMNI's convention)
	BX_GSE                 IMF Bx, GSE, nT
	BY_GSM, BZ_GSM         IMF By and Bz, GSM, nT
	proton_density         solar wind proton density, cm^-3
	sin_month, cos_month   sin and cos(2 pi month / 12), from the timestamp (a season clock)
	F107                   daily F10.7 solar radio flux (DRAO, adjusted to 1 AU), sfu, interpolated to every minute
	SML, SMU               SuperMAG auroral electrojet indices (lower and upper envelopes), nT     [Sci model only]
	SYM_H, ASY_H           symmetric and asymmetric ring-current indices, nT (from OMNI)          [Sci model only]

OMNI is time-shifted to the bow shock nose by its producers, so these are the conditions arriving at Earth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# The file each input parameter is read from (key in config.json 'data_files') and the parameters it provides
OMNI_PARAMETERS = ['Vx', 'BX_GSE', 'BY_GSM', 'BZ_GSM', 'proton_density', 'SYM_H', 'ASY_H']
SUPERMAG_PARAMETERS = ['SML', 'SMU']
SEASON_PARAMETERS = ['sin_month', 'cos_month']		# computed from the timestamps
KNOWN_PARAMETERS = OMNI_PARAMETERS + SUPERMAG_PARAMETERS + SEASON_PARAMETERS + ['F107']


# =====================================================================================================================
# Reading the data files
# =====================================================================================================================

def read_minute_file(file_path: Path, column_names: Sequence[str], start_time: pd.Timestamp, end_time: pd.Timestamp,
					 time_column: str = 'time') -> pd.DataFrame:
	'''
	Reads some columns of a 1-minute feather file between two times.

	Only the requested columns are read, and the table is cut to the time span as soon as it is loaded, because the files
	cover more than 15 years.

	Args:
		file_path (Path): the feather file
		column_names (list of str): the parameter columns to read
		start_time, end_time (pd.Timestamp): the span to keep, both ends included
		time_column (str): the column holding the timestamps (default 'time', as in the files in data/)

	Returns:
		pd.DataFrame: the columns, indexed by time (only the minutes present in the file)
	'''
	table = pd.read_feather(file_path, columns=[time_column, *column_names])
	table = table.set_index(pd.DatetimeIndex(table.pop(time_column)))
	return table.loc[start_time:end_time]


def read_f107(file_path: Path) -> pd.Series:
	'''
	Reads the daily F10.7 from the DRAO flux table (fluxtable.txt).

	The table has up to three readings a day. The day's value is the mean of their 1-AU-adjusted flux ('fluxadjflux'),
	placed at 20:00 UT, the time of the main daily reading. Values in between are interpolated later.

	Args:
		file_path (Path): the DRAO fluxtable.txt

	Returns:
		pd.Series: daily F10.7 (sfu) named 'F107', indexed by the day at 20:00 UT
	'''
	flux_table = pd.read_csv(file_path, sep=r'\s+').iloc[1:]						# row 0 is the '------' line under the header
	adjusted_flux = flux_table['fluxadjflux'].astype(float)
	daily_flux = adjusted_flux.groupby(flux_table['fluxdate']).mean()
	daily_flux.index = pd.to_datetime(daily_flux.index, format='%Y%m%d') + pd.Timedelta(hours=20)
	return daily_flux.sort_index().rename('F107')


# =====================================================================================================================
# Gap filling and the time-before-t channel
# =====================================================================================================================

def fill_short_gaps(parameter_data: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
	'''
	Fills short gaps by linear interpolation, column by column.

	Only interior runs of missing values at most `limit` minutes long are filled; longer runs stay missing in full. (pandas'
	interpolate(limit=...) on its own would also fill the first `limit` minutes of every longer gap, making a long gap look
	shorter than it is.) A gap at either end of the table is never filled: there is nothing on its other side.

	Args:
		parameter_data (pd.DataFrame): input parameters on a continuous 1-minute grid, NaN where missing
		limit (int): longest gap (minutes) to fill (default 10)

	Returns:
		pd.DataFrame: a copy with the short gaps filled
	'''
	filled_data = parameter_data.copy()
	for column in filled_data.columns:
		values = filled_data[column]
		is_missing = values.isna()

		# Every run of missing values gets its own group number (the count of present values before it), so the group size
		# of a missing value is the length of the gap it belongs to.
		gap_length = is_missing.groupby((~is_missing).cumsum()).transform('sum')
		in_short_gap = is_missing & (gap_length <= limit)
		filled_data[column] = values.where(~in_short_gap, values.interpolate(limit_area='inside'))

	return filled_data


def time_before_t(time_history: int = 360, recent_history: int = 60, block_minutes: int = 5) -> np.ndarray:
	'''
	The 'time before t' input channel: minutes before t, divided by time_history, at the centre of every window step.

	The window steps are not evenly spaced (blocks, then single minutes), so this channel gives the age of each step. With
	the defaults: 357, 352, ..., 62 for the sixty 5-minute blocks, then 59, 58, ..., 0 for the last hour, all divided by 360.

	Args:
		time_history (int): minutes covered by one window (default 360)
		recent_history (int): minutes at the end of the window kept minute by minute (default 60)
		block_minutes (int): length of the blocks averaged before that (default 5)

	Returns:
		np.ndarray: (n_steps,) float32, n_steps = (time_history - recent_history) / block_minutes + recent_history
	'''
	number_of_blocks = (time_history - recent_history) // block_minutes
	block_centres = time_history - 1 - block_minutes * np.arange(number_of_blocks) - (block_minutes - 1) / 2
	recent_minutes = np.arange(recent_history - 1, -1, -1)
	return (np.concatenate([block_centres, recent_minutes]) / time_history).astype(np.float32)


# =====================================================================================================================
# The scaling statistics
# =====================================================================================================================

@dataclass
class Scaler:
	'''
	The mean and standard deviation of each input parameter over the training set, used to standardise the inputs.
	Stored as plain numbers in models/<model>/scaler.json, so no particular scikit-learn version is needed to read them.

	Args:
		input_params (list of str): the parameters, in model order
		mean (np.ndarray): (n_parameters,) mean of each parameter
		std (np.ndarray): (n_parameters,) standard deviation of each parameter
	'''
	input_params: list
	mean: np.ndarray
	std: np.ndarray

	@classmethod
	def load(cls, file_path) -> 'Scaler':
		'''Reads a scaler.json written by save().'''
		with open(file_path) as scaler_file:
			stored = json.load(scaler_file)
		return cls(stored['input_params'], np.asarray(stored['mean'], np.float32), np.asarray(stored['std'], np.float32))

	def save(self, file_path) -> None:
		'''Writes the statistics to a JSON file.'''
		with open(file_path, 'w') as scaler_file:
			json.dump({'input_params': list(self.input_params), 'mean': [float(value) for value in self.mean],
					   'std': [float(value) for value in self.std]}, scaler_file, indent=1)


# =====================================================================================================================
# From input parameters to network inputs
# =====================================================================================================================

class InputPreparer:
	'''
	Prepares the network inputs of one ACORN model. Usually made with InputPreparer.from_config(config_path, model_name).

	Args:
		input_params (list of str): the model's input parameters, in model order (config.json models.<model>.input_params)
		scaler (Scaler, optional): the scaling statistics; needed by scale_windows and inputs_for_times (default None)
		data_files (dict, optional): paths of the 'omni', 'supermag' and 'f107' files; needed by load_parameters(source='files')
			(default None)
		downloader (downloads.DataDownloader, optional): downloads the input parameters; needed by load_parameters(source='api')
			(default None)
		time_history (int): minutes covered by one input window (default 360, config.json window.time_history_minutes)
		recent_history (int): minutes at the end of the window kept minute by minute (default 60, window.recent_history_minutes)
		block_minutes (int): length of the blocks averaged before the recent history (default 5, window.block_minutes)
		interpolation_limit (int): longest gap (minutes) filled by interpolation (default 10, window.interpolation_limit_minutes)
	'''

	def __init__(self, input_params: Sequence[str], scaler: Optional[Scaler] = None, data_files: Optional[dict] = None,
				 downloader=None, time_history: int = 360, recent_history: int = 60, block_minutes: int = 5, interpolation_limit: int = 10):

		unknown_parameters = [name for name in input_params if name not in KNOWN_PARAMETERS]
		if unknown_parameters:
			raise ValueError(f'Unknown input parameter(s) {unknown_parameters}; known: {KNOWN_PARAMETERS}')
		if scaler is not None and list(scaler.input_params) != list(input_params):
			raise ValueError(f'The scaler is for {scaler.input_params}, not {list(input_params)}.')
		if (time_history - recent_history) % block_minutes != 0:
			raise ValueError('time_history - recent_history must be a whole number of blocks.')

		self.input_params = list(input_params)
		self.scaler = scaler
		self.data_files = {key: Path(path) for key, path in (data_files or {}).items()}
		self.downloader = downloader
		self.time_history = time_history
		self.recent_history = recent_history
		self.block_minutes = block_minutes
		self.interpolation_limit = interpolation_limit
		self.time_before_t_channel = time_before_t(time_history, recent_history, block_minutes)		# the same for every window

	@classmethod
	def from_config(cls, config_path, model_name: str, with_scaler: bool = True) -> 'InputPreparer':
		'''
		Makes the InputPreparer of one model from config.json: its input parameters, the window layout, the data files, the
		downloader ('downloads' section) and (if with_scaler) the scaler in the model's folder. Paths in the config are
		relative to the config file.

		Args:
			config_path (str or Path): config.json
			model_name (str): a key of config.json 'models', e.g. 'sci' or 'op'
			with_scaler (bool): also load models/<model>/scaler.json (default True; False before the scaler exists, e.g.
				when preparing the training set the scaler is fitted on)

		Returns:
			InputPreparer
		'''
		from downloads import DataDownloader													# imported here: downloads.py imports this module

		config_path = Path(config_path)
		config = json.loads(config_path.read_text())
		model_settings, window = config['models'][model_name], config['window']
		scaler_path = config_path.parent / model_settings['folder'] / 'scaler.json'
		return cls(model_settings['input_params'],
				   scaler=Scaler.load(scaler_path) if with_scaler else None,
				   data_files={key: config_path.parent / path for key, path in config['data_files'].items()},
				   downloader=DataDownloader.from_config(config),
				   time_history=window['time_history_minutes'], recent_history=window['recent_history_minutes'],
				   block_minutes=window['block_minutes'], interpolation_limit=window['interpolation_limit_minutes'])

	# -----------------------------------------------------------------------------------------------------------------
	# Steps 1-2: the input parameters on a continuous grid
	# -----------------------------------------------------------------------------------------------------------------

	def data_files_available(self) -> bool:
		'''
		Whether the data files this model reads are all present: OMNI and F10.7, and SuperMAG for a model that uses SML/SMU.

		Returns:
			bool
		'''
		needed_files = ['omni', 'f107'] + (['supermag'] if any(name in SUPERMAG_PARAMETERS for name in self.input_params) else [])
		return all(key in self.data_files and self.data_files[key].exists() for key in needed_files)

	def load_parameters(self, start_time, end_time, source: str = 'auto') -> pd.DataFrame:
		'''
		Reads the input parameters onto a continuous 1-minute grid and fills the short gaps.

		The gap filling uses the values on both sides of a gap, so read some margin before the first window and after the
		last time to get the same inputs as a read of the whole record (ACORNEnsemble.predict reads a day either side).

		Args:
			start_time, end_time: the span to read, both ends included (anything pandas reads as a time)
			source (str): 'files' (the data files in data/), 'api' (downloaded with the downloader: OMNI from SPDF, SuperMAG
				from its web service, F10.7 from DRAO), or 'auto': the files if they are all present, else the downloads
				(default 'auto')

		Returns:
			pd.DataFrame: every minute from start to end, columns = input_params (float32), NaN where still missing
		'''
		if source == 'auto':
			source = 'files' if self.data_files_available() else 'api'
		if source == 'files' and not self.data_files_available():
			raise ValueError("load_parameters(source='files'): the data files are not all in data/; use source='api' to download the data.")
		if source == 'api' and self.downloader is None:
			raise ValueError("load_parameters(source='api') needs a downloader (downloads.DataDownloader).")
		if source not in ('files', 'api'):
			raise ValueError(f"source must be 'auto', 'files' or 'api', not {source!r}")
		start_time, end_time = pd.Timestamp(start_time).floor('min'), pd.Timestamp(end_time).ceil('min')
		minute_grid = pd.date_range(start_time, end_time, freq='min')
		parameter_data = pd.DataFrame(index=minute_grid)

		# OMNI and SuperMAG: only the columns this model uses, from the files or the archives
		omni_columns = [name for name in self.input_params if name in OMNI_PARAMETERS]
		if omni_columns:
			omni_data = (read_minute_file(self.data_files['omni'], omni_columns, start_time, end_time) if source == 'files'
						 else self.downloader.omni(omni_columns, start_time, end_time))
			parameter_data = parameter_data.join(omni_data)
		supermag_columns = [name for name in self.input_params if name in SUPERMAG_PARAMETERS]
		if supermag_columns:
			supermag_data = (read_minute_file(self.data_files['supermag'], supermag_columns, start_time, end_time) if source == 'files'
							 else self.downloader.supermag(supermag_columns, start_time, end_time))
			parameter_data = parameter_data.join(supermag_data)

		# The season clock, from the timestamps
		month = parameter_data.index.month
		parameter_data['sin_month'] = np.sin(month * 2 * np.pi / 12)
		parameter_data['cos_month'] = np.cos(month * 2 * np.pi / 12)

		# F10.7: one value a day, interpolated in time to every minute. Two days either side are read so both ends of the span
		# lie between two daily values.
		if 'F107' in self.input_params:
			all_daily_flux = read_f107(self.data_files['f107']) if source == 'files' else self.downloader.f107_daily()
			daily_flux = all_daily_flux.loc[start_time - pd.Timedelta(days=2):end_time + pd.Timedelta(days=2)]
			if daily_flux.empty:
				parameter_data['F107'] = np.nan
			else:
				flux_every_minute = daily_flux.reindex(daily_flux.index.union(minute_grid)).interpolate('time', limit_direction='both')
				parameter_data['F107'] = flux_every_minute.reindex(minute_grid)

		# Gaps are filled in float64, then the values are stored as float32 (the windows are built in float64 from them)
		parameter_data = parameter_data[self.input_params].astype(np.float64)
		return fill_short_gaps(parameter_data, limit=self.interpolation_limit).astype(np.float32)

	# -----------------------------------------------------------------------------------------------------------------
	# Step 3: the input windows
	# -----------------------------------------------------------------------------------------------------------------

	def build_windows(self, parameter_values: np.ndarray, window_end_rows) -> np.ndarray:
		'''
		Cuts the input windows (unscaled) out of the 1-minute parameter grid.

		Args:
			parameter_values (np.ndarray): (n_minutes, n_parameters) on a continuous 1-minute grid, NaN where missing
			window_end_rows (array of int): (n,) the row of each prediction time t, i.e. of each window's last minute. Every row
				needs time_history - 1 rows before it.

		Returns:
			np.ndarray: (n, n_steps, n_parameters) float32, NaN where missing. With the default layout: sixty 5-minute means
				covering t-359 ... t-60, then sixty 1-minute values covering t-59 ... t
		'''
		window_end_rows = np.asarray(window_end_rows)
		running_value_sum, running_present_count = self._running_sums(parameter_values)

		# The recent history: the 1-minute values t-59 ... t
		recent_rows = window_end_rows[:, None] + np.arange(-self.recent_history + 1, 1)[None, :]
		recent_values = parameter_values[recent_rows]

		# The blocks before it: block k covers t-359+5k ... t-355+5k. The sum over the rows of a block is the running sum at its
		# end minus the running sum at its start.
		number_of_blocks = (self.time_history - self.recent_history) // self.block_minutes
		block_first_rows = window_end_rows[:, None] - self.time_history + 1 + self.block_minutes * np.arange(number_of_blocks)[None, :]
		block_stop_rows = block_first_rows + self.block_minutes
		block_sum = running_value_sum[block_stop_rows] - running_value_sum[block_first_rows]
		block_count = running_present_count[block_stop_rows] - running_present_count[block_first_rows]
		block_means = np.where(block_count > 0, block_sum / np.maximum(block_count, 1), np.nan)	# a block with no data is missing

		return np.concatenate([block_means, recent_values], axis=1).astype(np.float32)

	def _running_sums(self, parameter_values: np.ndarray) -> tuple:
		'''
		Running sums of the parameter values (missing counted as 0) and of how many values are present, each with a leading
		row of zeros, so the sum over rows a ... b-1 is running[b] - running[a]. build_windows uses them to make every block
		mean one subtraction. They are kept for the last array they were worked out for, so cutting the windows of one block
		of data in several batches works them out once.

		Args:
			parameter_values (np.ndarray): (n_minutes, n_parameters), NaN where missing

		Returns:
			tuple of np.ndarray: (running_value_sum, running_present_count), each (n_minutes + 1, n_parameters)
		'''
		cached = getattr(self, '_running_sums_cache', None)
		if cached is not None and cached[0] is parameter_values:
			return cached[1]
		is_present = ~np.isnan(parameter_values)
		leading_zeros = np.zeros((1, parameter_values.shape[1]))
		running_value_sum = np.vstack([leading_zeros, np.cumsum(np.where(is_present, parameter_values, 0), axis=0)])
		running_present_count = np.vstack([leading_zeros, np.cumsum(is_present, axis=0)])
		self._running_sums_cache = (parameter_values, (running_value_sum, running_present_count))
		return running_value_sum, running_present_count

	# -----------------------------------------------------------------------------------------------------------------
	# Step 4: scaling
	# -----------------------------------------------------------------------------------------------------------------

	def scale_windows(self, unscaled_windows: np.ndarray) -> np.ndarray:
		'''
		Turns unscaled windows into network inputs.

		Each parameter is standardised with the scaler, missing values become 0 (the training mean), and the missing mask and
		time-before-t channels are appended, in that order.

		Args:
			unscaled_windows (np.ndarray): (n, n_steps, n_parameters) from build_windows

		Returns:
			np.ndarray: (n, n_steps, n_parameters + 2) float32, the network inputs
		'''
		if self.scaler is None:
			raise ValueError('scale_windows needs the scaler (InputPreparer(..., scaler=Scaler.load(...))).')
		is_missing = np.isnan(unscaled_windows)
		scaled_values = np.where(is_missing, 0, (unscaled_windows - self.scaler.mean) / self.scaler.std)
		missing_mask = is_missing.any(axis=-1, keepdims=True).astype(np.float32)		# 1 where any parameter is missing
		time_channel = np.broadcast_to(self.time_before_t_channel.reshape(1, -1, 1), missing_mask.shape)
		return np.concatenate([scaled_values, missing_mask, time_channel], axis=-1).astype(np.float32)

	# -----------------------------------------------------------------------------------------------------------------
	# Steps 3-4 together
	# -----------------------------------------------------------------------------------------------------------------

	def inputs_for_times(self, parameter_data: pd.DataFrame, prediction_times) -> np.ndarray:
		'''
		The network inputs for some times, from input parameters on a continuous 1-minute grid (load_parameters, or
		realtime.live_parameters for live data).

		Args:
			parameter_data (pd.DataFrame): every minute present, columns = input_params, NaN where missing
			prediction_times: the times t (anything pandas reads as times); each needs time_history minutes of grid ending at it

		Returns:
			np.ndarray: (n, n_steps, n_parameters + 2) float32
		'''
		prediction_times = pd.DatetimeIndex(pd.to_datetime(prediction_times))
		window_end_rows = ((prediction_times - parameter_data.index[0]) // pd.Timedelta(minutes=1)).to_numpy()
		if (window_end_rows < self.time_history - 1).any() or (window_end_rows >= len(parameter_data)).any():
			raise ValueError(f'Every time needs {self.time_history} minutes of input parameters ending at it; the data cover '
							 f'{parameter_data.index[0]} to {parameter_data.index[-1]}.')
		unscaled_windows = self.build_windows(parameter_data[self.input_params].to_numpy(np.float64), window_end_rows)
		return self.scale_windows(unscaled_windows)
