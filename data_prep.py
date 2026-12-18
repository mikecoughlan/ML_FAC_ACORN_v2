"""
data_prep.py
============

Turns the input parameters (solar wind, IMF, F10.7, season and, for the Sci model, geomagnetic indices) into the input
windows the ACORN v2 networks read. The same code prepares the inputs for training and for predictions from the
historical files (run_acorn.py) or from live data (realtime_inputs.py).

The steps, for each prediction time t
-------------------------------------
	1. Load the parameters      Read OMNI (solar wind, IMF, SYM-H, ASY-H), SuperMAG (SML, SMU) and F10.7 for a time span and put
	                            them on one continuous 1-minute grid. Each parameter keeps its own values: a minute where one
	                            parameter is missing is not dropped for the others.        (InputPreparer.load_parameters)
	2. Fill short gaps          Gaps of at most interpolation_limit minutes (default 10) are filled by linear interpolation, parameter
	                            by parameter. Longer gaps stay missing (NaN) in full.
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

Training sets
-------------
	TrainingData (at the end of this file) builds the training, validation and test sets with the same steps, from the
	AMPERE stores and the month split of config.json 'training'.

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
	sin_month, cos_month   sin and cos(2 pi month / 12), from the timestamp
	sin_day_of_year,       sin and cos(2 pi day of year / 365.25), from the timestamp (a smooth season clock, an option for
	cos_day_of_year        new models: list these in input_params instead of the month terms)
	F107                   daily F10.7 solar radio flux (DRAO, adjusted to 1 AU), sfu, interpolated to every minute
	SML, SMU               SuperMAG auroral electrojet indices (lower and upper envelopes), nT     [Sci model only]
	SYM_H, ASY_H           symmetric and asymmetric ring-current indices, nT (from OMNI)          [Sci model only]
	PCN, PCS               polar cap indices, north and south, mV/m (an option for new models; read from the 'polar_cap' data
	                       file, a 1-minute feather file with columns time, PCN, PCS; placeholder, not used in current version)

"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# The file each input parameter is read from (key in config.json 'data_files') and the parameters it provides
OMNI_PARAMETERS = ['Vx', 'BX_GSE', 'BY_GSM', 'BZ_GSM', 'proton_density', 'SYM_H', 'ASY_H']
SUPERMAG_PARAMETERS = ['SML', 'SMU']
POLAR_CAP_PARAMETERS = ['PCN', 'PCS']
SEASON_PARAMETERS = ['sin_month', 'cos_month', 'sin_day_of_year', 'cos_day_of_year']		# computed from the timestamps
KNOWN_PARAMETERS = OMNI_PARAMETERS + SUPERMAG_PARAMETERS + POLAR_CAP_PARAMETERS + SEASON_PARAMETERS + ['F107']


# =====================================================================================================================
# Reading the data files
# =====================================================================================================================

def read_minute_file(file_path: Path, column_names: Sequence[str], start_time: pd.Timestamp, end_time: pd.Timestamp,
					 time_column: str = 'time') -> pd.DataFrame:
	'''
	Reads columns of a 1-minute feather file between two times.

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
# Season, gap filling and the time-before-t channel
# =====================================================================================================================

def season_values(times: pd.DatetimeIndex, parameter_name: str) -> np.ndarray:
	'''
	One season-clock parameter at the given times.

	Args:
		times (pd.DatetimeIndex): the times
		parameter_name (str): 'sin_month', 'cos_month' (2 pi month / 12) or 'sin_day_of_year', 'cos_day_of_year'
			(2 pi (day of year - 1 + fraction of the day) / 365.25)

	Returns:
		np.ndarray: the values
	'''
	if parameter_name in ('sin_month', 'cos_month'):
		angle = np.asarray(times.month) * 2 * np.pi / 12
	elif parameter_name in ('sin_day_of_year', 'cos_day_of_year'):
		day_fraction = (np.asarray(times.hour) * 60 + np.asarray(times.minute)) / 1440
		angle = (np.asarray(times.dayofyear) - 1 + day_fraction) * 2 * np.pi / 365.25
	else:
		raise ValueError(f'{parameter_name!r} is not a season parameter ({SEASON_PARAMETERS})')
	return np.sin(angle) if parameter_name.startswith('sin') else np.cos(angle)


def fill_short_gaps(parameter_data: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
	'''
	Fills short gaps by linear interpolation, column by column.

	Only interior runs of missing values at most `limit` minutes long are filled; longer runs stay missing in full.
	A gap at either end of the table is never filled.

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
		downloader (data_downloads.DataDownloader, optional): downloads the input parameters; needed by load_parameters(source='api')
			(default None)
		time_before_t_channel (bool): append the time-before-t channel to the network inputs (default True,
			config.json models.<model>.time_before_t_channel)
		time_history (int): minutes covered by one input window (default 360, config.json window.time_history_minutes)
		recent_history (int): minutes at the end of the window kept minute by minute (default 60, window.recent_history_minutes)
		block_minutes (int): length of the blocks averaged before the recent history (default 5, window.block_minutes)
		interpolation_limit (int): longest gap (minutes) filled by interpolation (default 10, window.interpolation_limit_minutes)
	'''

	def __init__(self, input_params: Sequence[str], scaler: Optional[Scaler] = None, data_files: Optional[dict] = None,
				 downloader=None, time_history: int = 360, recent_history: int = 60, block_minutes: int = 5, interpolation_limit: int = 10,
				 time_before_t_channel: bool = True):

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
		self.include_time_channel = time_before_t_channel
		self.time_before_t_channel = time_before_t(time_history, recent_history, block_minutes)		# the same for every window
		self.channel_names = self.input_params + ['missing mask'] + (['time before t'] if time_before_t_channel else [])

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
		from data_downloads import \
		    DataDownloader  # imported here: data_downloads.py imports this module

		config_path = Path(config_path)
		config = json.loads(config_path.read_text())
		model_settings, window = config['models'][model_name], config['window']
		scaler_path = config_path.parent / model_settings['folder'] / 'scaler.json'
		return cls(model_settings['input_params'],
				   scaler=Scaler.load(scaler_path) if with_scaler else None,
				   data_files={key: config_path.parent / path for key, path in config['data_files'].items()},
				   downloader=DataDownloader.from_config(config),
				   time_history=window['time_history_minutes'], recent_history=window['recent_history_minutes'],
				   block_minutes=window['block_minutes'], interpolation_limit=window['interpolation_limit_minutes'],
				   time_before_t_channel=model_settings.get('time_before_t_channel', True))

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
		needed_files += ['polar_cap'] if any(name in POLAR_CAP_PARAMETERS for name in self.input_params) else []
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
			raise ValueError("load_parameters(source='api') needs a downloader (data_downloads.DataDownloader).")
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
		polar_cap_columns = [name for name in self.input_params if name in POLAR_CAP_PARAMETERS]
		if polar_cap_columns:
			if source != 'files':
				raise ValueError('PCN/PCS have no download source yet: give a polar_cap data file and use source=\'files\'.')
			parameter_data = parameter_data.join(read_minute_file(self.data_files['polar_cap'], polar_cap_columns, start_time, end_time))

		# The season clock, from the timestamps
		for name in self.input_params:
			if name in SEASON_PARAMETERS:
				parameter_data[name] = season_values(parameter_data.index, name)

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
		(if time_before_t_channel) the time-before-t channel are appended, in that order.

		Args:
			unscaled_windows (np.ndarray): (n, n_steps, n_parameters) from build_windows

		Returns:
			np.ndarray: (n, n_steps, n_parameters + 2) float32, the network inputs (n_parameters + 1 without the time channel)
		'''
		if self.scaler is None:
			raise ValueError('scale_windows needs the scaler (InputPreparer(..., scaler=Scaler.load(...))).')
		is_missing = np.isnan(unscaled_windows)
		scaled_values = np.where(is_missing, 0, (unscaled_windows - self.scaler.mean) / self.scaler.std)
		missing_mask = is_missing.any(axis=-1, keepdims=True).astype(np.float32)		# 1 where any parameter is missing
		channels = [scaled_values, missing_mask]
		if self.include_time_channel:
			channels.append(np.broadcast_to(self.time_before_t_channel.reshape(1, -1, 1), missing_mask.shape))
		return np.concatenate(channels, axis=-1).astype(np.float32)

	# -----------------------------------------------------------------------------------------------------------------
	# Steps 3-4 together
	# -----------------------------------------------------------------------------------------------------------------

	def inputs_for_times(self, parameter_data: pd.DataFrame, prediction_times) -> np.ndarray:
		'''
		The network inputs for some times, from input parameters on a continuous 1-minute grid (load_parameters, or
		realtime_inputs.live_parameters for live data).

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


# =====================================================================================================================
# Training sets
# =====================================================================================================================
#
# The training, validation and test sets of a model; which AMPERE maps are used, which month each belongs to, the input
# windows that go with them, the scaler and the strong-current threshold of the loss.
#
#	python data_prep.py --model sci                   # describe the sets, fit the scaler and tau
#	python data_prep.py --model sci --save-scaler     # ... and write models/<model>/scaler.json
#
#	1. Input parameters   one continuous 1-minute grid from the first month to last_input_time, read from the training
#	                      parameter files (training/prepare_parameters.py) with InputPreparer.load_parameters.
#	2. Samples            every 2-minute AMPERE map in the stores (training/ampere_archive.py) that has no missing values,
#	                      lies in a month of the split, has its whole 6-hour window inside the parameter grid, and is not in
#	                      the first 6 hours of its month (MONTH_START_CUTOFF_MINUTES): that window would reach into the
#	                      previous month, which may be in another set.
#	3. Month split        whole calendar months, so neighbouring maps are never in
#	                      different sets. The months listed in test_months are always test months; the others are split at
#	                      random with config.json training.random_seed: test_fraction of them to test, then
#	                      validation_fraction of the rest to validation, the remainder to train. Change random_seed for
#	                      another split.
#	4. Scaler             the mean and standard deviation of every input parameter over all steps of all training windows,
#	                      missing values left out.
#	5. Threshold tau      the strong_current_percentile (95th) of |AMPERE| over every threshold_map_stride-th (10th) training
#	                      map: where the CRPS weight of the loss starts to rise.
#
# The windows are built when a batch is asked for, from the parameter grid, so the ~1 million training windows are never
# stored; the AMPERE maps are read from the memory-mapped stores.

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / 'config.json'
SPLITS = ('train', 'validation', 'test')
SCALER_WINDOW_CHUNK = 20000															# windows built at once when fitting the scaler
MONTH_START_CUTOFF_MINUTES = 360														# maps in the first 6 hours of a month are not used


def make_month_split(first_month: str, last_month: str, test_months, seed: int = 42, test_fraction: float = 0.1,
					 validation_fraction: float = 0.2) -> dict:
	'''
	The month split: the listed test months in test, the other months shuffled (seeded) into test, validation and train.

	The split uses scikit-learn's train_test_split twice, first test_fraction of the months for test, then validation_fraction
	of the rest for validation.

	Args:
		first_month, last_month (str): the first and last month, e.g. '2019-01' and '2025-12'
		test_months (list of str): months that must be test months, e.g. ['2023-05']
		seed (int): random seed (default 42)
		test_fraction (float): share of the other months (not in test_months) for test (default 0.1)
		validation_fraction (float): share of the remaining months for validation (default 0.2)

	Returns:
		dict: {'train': [...], 'validation': [...], 'test': [...]}, months as 'YYYY-MM', sorted
	'''
	from sklearn.model_selection import train_test_split

	all_months = pd.date_range(pd.Timestamp(first_month), pd.Timestamp(last_month), freq='MS').tolist()
	listed_test_months = [pd.Timestamp(month).to_period('M').to_timestamp() for month in test_months]
	other_months = [month for month in all_months if month not in listed_test_months]
	train_months, random_test_months = train_test_split(other_months, test_size=test_fraction, shuffle=True, random_state=seed)
	train_months, validation_months = train_test_split(train_months, test_size=validation_fraction, shuffle=True, random_state=seed)
	as_text = lambda months: sorted(month.strftime('%Y-%m') for month in months)
	return {'train': as_text(train_months), 'validation': as_text(validation_months), 'test': as_text(random_test_months + listed_test_months)}


class TrainingData:
	'''
	The training, validation and test sets of one model.

	Args:
		model_name (str): 'sci' or 'op' (a key of config.json models)
		config_path (str or Path): config.json
		source (str): where the input parameters come from: 'files' (the training parameter files, else data/) or 'api'
			(downloaded) (default 'files')
		verbose (bool): print what is done (default True)
	'''

	def __init__(self, model_name: str, config_path=DEFAULT_CONFIG_PATH, source: str = 'files', verbose: bool = True):
		self.config_path = Path(config_path)
		self.config = json.loads(self.config_path.read_text())
		self.settings = self.config['training']
		self.model_name = model_name
		self.verbose = verbose

		# The input preparation of this model, reading the training parameter files where they exist
		self.preparer = InputPreparer.from_config(self.config_path, model_name, with_scaler=False)
		for key, relative_path in self.settings.get('parameter_files', {}).items():
			training_file = self.config_path.parent / relative_path
			if training_file.exists():
				self.preparer.data_files[key] = training_file

		# 1. The input-parameter grid, from the first month (less one window) to last_input_time
		self.first_time = pd.Timestamp(self.settings['first_month'])
		last_month_end = pd.Timestamp(self.settings['last_month']) + pd.offsets.MonthBegin(1) - pd.Timedelta(minutes=1)
		self.last_time = min(last_month_end, pd.Timestamp(self.settings['last_input_time']))
		self._say(f'Input parameters of the {model_name} model, {self.first_time} to {self.last_time} ({source})')
		parameter_data = self.preparer.load_parameters(self.first_time, self.last_time, source=source)
		self.grid_start = parameter_data.index[0]
		self.parameter_values = parameter_data.to_numpy(np.float64)
		del parameter_data

		# 2-3. The month split
		self.months = make_month_split(self.settings['first_month'], self.settings['last_month'], self.settings['test_months'],
									   self.settings['random_seed'], self.settings['test_fraction'], self.settings['validation_fraction'])
		from training.ampere_archive import AmpereArchive
		self.archive = AmpereArchive.from_config(self.config_path)
		self.samples = self._find_samples()
		self.scaler: Optional[Scaler] = None

	def _say(self, text: str) -> None:
		if self.verbose:
			print(text, flush=True)

	def _find_samples(self) -> dict:
		'''
		The AMPERE maps of each set and the grid row of each map's time.

		Returns:
			dict: {set name: {'positions': archive positions (n,), 'window_end_rows': grid rows (n,), 'times': DatetimeIndex}},
				each in time order
		'''
		times = self.archive.times
		window_end_rows = ((times - self.grid_start) // pd.Timedelta(minutes=1)).to_numpy()
		minutes_into_month = ((times - times.to_period('M').to_timestamp()) // pd.Timedelta(minutes=1)).to_numpy()
		month_text = times.strftime('%Y-%m')

		usable = (~self.archive.bad																			# no missing values
				  & (minutes_into_month >= MONTH_START_CUTOFF_MINUTES)										# not in the first 6 hours of a month
				  & (window_end_rows >= self.preparer.time_history - 1)										# a whole window in the grid
				  & (window_end_rows < len(self.parameter_values)))												# no later than last_input_time
		samples = {}
		for split_name in SPLITS:
			in_split = usable & np.isin(month_text, self.months[split_name])
			positions = np.flatnonzero(in_split)
			samples[split_name] = {'positions': positions, 'window_end_rows': window_end_rows[positions], 'times': times[positions]}
		dropped_at_month_start = int((~self.archive.bad & (minutes_into_month < MONTH_START_CUTOFF_MINUTES)).sum())
		self._say(f'AMPERE: {len(times):,} maps ({int(self.archive.bad.sum())} bad); {dropped_at_month_start:,} dropped in the first '
				  f'{MONTH_START_CUTOFF_MINUTES} minutes of a month; samples: '
				  + ', '.join(f'{name} {len(samples[name]["positions"]):,}' for name in SPLITS))
		return samples

	def number_of_samples(self, split_name: str) -> int:
		'''The number of samples in a set ('train', 'validation' or 'test').'''
		return len(self.samples[split_name]['positions'])

	# -----------------------------------------------------------------------------------------------------------------
	# 4-5. The scaler and the strong-current threshold
	# -----------------------------------------------------------------------------------------------------------------

	def fit_scaler(self) -> Scaler:
		'''
		The mean and standard deviation of every input parameter over all steps of all training windows, missing values left
		out. Sets it on the input preparation (so batches() can scale) and returns it.

		Returns:
			data_prep.Scaler
		'''
		window_end_rows = self.samples['train']['window_end_rows']
		number_of_parameters = self.parameter_values.shape[1]
		value_sum, value_square_sum, value_count = (np.zeros(number_of_parameters) for _ in range(3))
		for chunk_start in range(0, len(window_end_rows), SCALER_WINDOW_CHUNK):
			windows = self.preparer.build_windows(self.parameter_values, window_end_rows[chunk_start:chunk_start + SCALER_WINDOW_CHUNK]).astype(np.float64)
			rows = windows.reshape(-1, number_of_parameters)												# every step of every window
			is_present = ~np.isnan(rows)
			value_sum += np.where(is_present, rows, 0).sum(0)
			value_square_sum += np.where(is_present, rows ** 2, 0).sum(0)
			value_count += is_present.sum(0)
		mean = value_sum / value_count
		standard_deviation = np.sqrt(np.maximum(value_square_sum / value_count - mean ** 2, 0))				# population std, as StandardScaler
		standard_deviation[standard_deviation == 0] = 1.0													# a constant parameter is left unscaled
		self.scaler = Scaler(self.preparer.input_params, mean.astype(np.float32), standard_deviation.astype(np.float32))
		self.preparer.scaler = self.scaler
		self._say('Scaler: ' + ', '.join(f'{name} {m:.4g} +- {s:.4g}' for name, m, s in zip(self.scaler.input_params, mean, standard_deviation)))
		return self.scaler

	def use_scaler(self, scaler: Scaler) -> None:
		'''Uses a scaler already fitted (e.g. loaded from models/<model>/scaler.json) instead of fitting one.'''
		if list(scaler.input_params) != self.preparer.input_params:
			raise ValueError(f'The scaler is for {scaler.input_params}, not {self.preparer.input_params}.')
		self.scaler = scaler
		self.preparer.scaler = scaler

	def strong_current_threshold(self) -> float:
		'''
		tau: the strong_current_percentile of |AMPERE| over every threshold_map_stride-th training map.

		Returns:
			float: tau, uA/m^2
		'''
		stride = self.settings['threshold_map_stride']
		sample_maps = self.archive.maps(self.samples['train']['positions'][::stride])
		threshold = float(np.percentile(np.abs(sample_maps), self.settings['loss']['strong_current_percentile']))
		self._say(f"Strong-current threshold tau ({self.settings['loss']['strong_current_percentile']}th percentile of |AMPERE| over "
				  f'every {stride}th training map): {threshold:.4f} uA/m^2')
		return threshold

	# -----------------------------------------------------------------------------------------------------------------
	# Batches
	# -----------------------------------------------------------------------------------------------------------------

	def batch(self, split_name: str, sample_indices) -> tuple:
		'''
		The network inputs and AMPERE maps of some samples of a set.

		Args:
			split_name (str): 'train', 'validation' or 'test'
			sample_indices (array of int): positions in the set (0 ... number_of_samples - 1)

		Returns:
			tuple: (network inputs (n, n_steps, n_channels) float32, AMPERE maps (n, 50, 24) float32)
		'''
		if self.scaler is None:
			raise ValueError('Fit or set the scaler first (fit_scaler or use_scaler).')
		samples = self.samples[split_name]
		sample_indices = np.asarray(sample_indices)
		unscaled_windows = self.preparer.build_windows(self.parameter_values, samples['window_end_rows'][sample_indices])
		return self.preparer.scale_windows(unscaled_windows), self.archive.maps(samples['positions'][sample_indices])

	def batches(self, split_name: str, batch_size: int, sample_order=None):
		'''
		Yields the batches of a set, in time order or in a given order.

		Args:
			split_name (str): 'train', 'validation' or 'test'
			batch_size (int): samples per batch
			sample_order (array of int, optional): the sample indices to go through, in order (default: all, in time order)

		Yields:
			tuple: (network inputs, AMPERE maps), as batch()
		'''
		sample_order = np.arange(self.number_of_samples(split_name)) if sample_order is None else np.asarray(sample_order)
		for batch_start in range(0, len(sample_order), batch_size):
			yield self.batch(split_name, sample_order[batch_start:batch_start + batch_size])


def main():
	parser = argparse.ArgumentParser(description='Describe the training sets and fit the scaler (see the Training sets section of this file).')
	parser.add_argument('--model', default='sci', help="a model in config.json 'models' (default sci)")
	parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
	parser.add_argument('--source', choices=['files', 'api'], default='files', help="input parameters from the files or downloaded")
	parser.add_argument('--save-scaler', action='store_true', help="write the fitted scaler to the model's folder (scaler.json)")
	arguments = parser.parse_args()

	config = json.loads(Path(arguments.config).read_text())

	training_data = TrainingData(arguments.model, arguments.config, arguments.source)
	scaler = training_data.fit_scaler()
	training_data.strong_current_threshold()
	if arguments.save_scaler:
		scaler_path = Path(arguments.config).parent / config['models'][arguments.model]['folder'] / 'scaler.json'
		scaler.save(scaler_path)
		print(f'saved {scaler_path}')


if __name__ == '__main__':
	main()
