"""
realtime.py
===========

Near-real-time input parameters for the ACORN Op model, from NOAA SWPC, and the predictions made from them.

	from inference import ACORNEnsemble
	from realtime import LiveData

	acorn = ACORNEnsemble('op')
	live_data = LiveData.from_config(acorn.config)             # sources, store and F10.7 choice from config.json 'realtime'
	live = live_data.predict_latest(acorn, hours=3)            # every 2 minutes over the last 3 hours of live data
	live.result                                                # an ACORNPrediction, as ACORNEnsemble.predict returns
	live.integrated_current                                    # (n_times, 24) integrated |j| of each member, MA
	live.now                                                   # the wall-clock time of the run (None for a chosen past time)

or from the command line: python run_realtime.py --help

Only the Op model can run in real time: the Sci model also needs SuperMAG SML/SMU and SYM-H/ASY-H, which are published
hours to days late.

Where the input parameters come from
------------------------------------
Solar wind and IMF: SWPC's propagated solar wind (propagated_solar_wind_url in config.json; the last 7 days, 1-minute).
	The L1 measurements of the active spacecraft (the same values as SWPC's real-time solar wind feed) with SWPC's own
	`propagated_time_tag`: the time each sample reaches Earth, 40-65 minutes after it is measured at L1. OMNI's times are
	also arrival times, so the data are placed at propagated_time_tag. As in OMNI, each sample goes into the minute it
	arrives in, samples arriving in the same minute (faster wind overtaking slower) are averaged, and a minute with no
	arrival is missing.
		Vx = vx (GSE, negative towards Earth, as OMNI; -speed if vx is missing)
		BX_GSE = bx;  BY_GSM, BZ_GSM = by, bz (the product's by and bz are GSM)
		proton_density = density
	Because the wind measured at L1 now arrives later, the latest prediction is 40-65 minutes ahead of the wall clock.

F10.7: the models use the DRAO adjusted flux (the flux at 1 AU; the daily mean of the readings) at 20:00 UT.
	'swpc': SWPC's 30-day product, DRAO's observed 20:00 UT flux (rounded to 1 sfu), converted to the adjusted flux:
		adjusted = observed x r^2, with r the Earth-Sun distance in AU. Within about 1 sfu of the DRAO daily mean (the
		difference: one reading against the mean of the day's readings).
	'drao': the DRAO flux table itself.
	Whichever is chosen, the other is used if it fails. Placed at 20:00 UT, interpolated between days, and held after the
	latest value (no value from the future is used).

Local store: the SWPC product holds 7 days. Every fetch is merged into a local file (store_file in config.json); a newer
value replaces a stored one, and the last store_days days are kept. A 6-hour window therefore survives a gap in the feed
or a missed run, and if SWPC cannot be reached the stored data are used.

A chosen past time (predict_latest(when=...)): inside the live data, the live data cut at that time; earlier, the data
files in data/ (ACORNEnsemble.predict), if they cover it (see data/coverage.json).

Differences from OMNI
---------------------
	- Timing: SWPC's propagation (from the measured speed) differs from OMNI's (which also uses the spacecraft position and
	  the phase-front orientation) by a few minutes, well inside the 5-minute input blocks.
	- Spacecraft: the live data come from whichever L1 spacecraft is active (SOLAR1 at the time of writing); OMNI was built
	  from ACE, Wind and DSCOVR. Small calibration differences are possible.
	- Gaps: a gap that reaches the latest minute cannot be interpolated (there is no later value yet), so it stays missing
	  and is flagged in the mask channel.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data_prep import fill_short_gaps, read_f107
from inference import ACORNEnsemble, ACORNPrediction, integrated_current

USER_AGENT = 'acorn-v2-realtime'											# generic client name sent with every request
SOLAR_WIND_PARAMETERS = ['Vx', 'BX_GSE', 'BY_GSM', 'BZ_GSM', 'proton_density']
LIVE_PARAMETERS = set(SOLAR_WIND_PARAMETERS) | {'sin_month', 'cos_month', 'F107'}		# every input parameter with a live source


def fetch_url(url: str, timeout: int = 30) -> str:
	'''
	Downloads the text at a URL.

	Args:
		url (str): the address
		timeout (int): seconds to wait for an answer (default 30)

	Returns:
		str: the text. Raises an error on any network or HTTP failure.
	'''
	request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
	with urllib.request.urlopen(request, timeout=timeout) as response:
		return response.read().decode('utf-8')


def earth_sun_distance_au(times) -> np.ndarray:
	'''
	The Earth-Sun distance on the days of `times` (orbit eccentricity 0.01672, perihelion on day 4; good to about 0.0002 AU).

	Args:
		times: anything pandas reads as times

	Returns:
		np.ndarray: the distance, AU
	'''
	day_of_year = pd.DatetimeIndex(times).dayofyear.to_numpy()
	return 1 - 0.01672 * np.cos(np.deg2rad(0.9856 * (day_of_year - 4)))


@dataclass
class LivePrediction:
	'''
	The result of LiveData.predict_latest.

	Args:
		result (ACORNPrediction): the prediction
		integrated_current (np.ndarray): (n_times, 24) integrated |j| of each member, MA (the mean over members is the
			ensemble value)
		parameter_data (pd.DataFrame or None): the input parameters used (None when the data files in data/ were used)
		now (pd.Timestamp or None): the wall-clock time of the run (None for a chosen past time)
		source (str): where the input parameters came from
	'''
	result: ACORNPrediction
	integrated_current: np.ndarray
	parameter_data: Optional[pd.DataFrame]
	now: Optional[pd.Timestamp]
	source: str


class LiveData:
	'''
	Fetches the live input parameters of the Op model and makes predictions from them. Usually made with
	LiveData.from_config(config).

	Args:
		propagated_solar_wind_url (str): SWPC's propagated solar wind product
		f107_swpc_url (str): SWPC's 30-day F10.7 product
		f107_drao_url (str): the DRAO flux table
		f107_source (str): 'swpc' or 'drao', the F10.7 source tried first (default 'swpc')
		store_file (str or Path, optional): the local store of the live solar wind; None for no store (default None)
		store_days (float): days the store keeps (default 7)
		verbose (bool): print what is fetched (default True)
	'''

	def __init__(self, propagated_solar_wind_url: str, f107_swpc_url: str, f107_drao_url: str, f107_source: str = 'swpc',
				 store_file=None, store_days: float = 7, verbose: bool = True):
		if f107_source not in ('swpc', 'drao'):
			raise ValueError(f"f107_source must be 'swpc' or 'drao', not {f107_source!r}")
		self.propagated_solar_wind_url = propagated_solar_wind_url
		self.f107_urls = {'swpc': f107_swpc_url, 'drao': f107_drao_url}
		self.f107_source = f107_source
		self.store_file = Path(store_file).expanduser() if store_file else None
		self.store_days = store_days
		self.verbose = verbose

	@classmethod
	def from_config(cls, config: dict, **overrides) -> 'LiveData':
		'''
		Makes a LiveData from the 'realtime' section of config.json.

		Args:
			config (dict): the loaded config.json (e.g. ACORNEnsemble(...).config)
			**overrides: any argument of LiveData to use instead of the config value (e.g. store_file=None for no store)

		Returns:
			LiveData
		'''
		settings = {key: value for key, value in config['realtime'].items() if not key.startswith('_')}
		settings.update(overrides)
		return cls(**settings)

	def _say(self, text: str) -> None:
		if self.verbose:
			print(text)

	# -----------------------------------------------------------------------------------------------------------------
	# Solar wind
	# -----------------------------------------------------------------------------------------------------------------

	def fetch_solar_wind(self) -> pd.DataFrame:
		'''
		Downloads SWPC's propagated solar wind, in the model's parameter names and signs, on the minutes the samples arrive
		at Earth (propagated_time_tag floored to the minute; samples arriving in the same minute are averaged).

		Returns:
			pd.DataFrame: SOLAR_WIND_PARAMETERS, indexed by arrival minute. Minutes with no arrival are absent here;
				load_solar_wind puts the data on a continuous grid.
		'''
		rows = json.loads(fetch_url(self.propagated_solar_wind_url))
		table = pd.DataFrame(rows[1:], columns=rows[0])								# the first row holds the column names
		numbers = table[['speed', 'density', 'bx', 'by', 'bz', 'vx']].apply(pd.to_numeric, errors='coerce')
		vx = numbers['vx'].where(numbers['vx'].notna(), -numbers['speed'])			# from the speed where vx is missing
		solar_wind = pd.DataFrame({'Vx': -vx.abs(), 'BX_GSE': numbers['bx'], 'BY_GSM': numbers['by'],
								   'BZ_GSM': numbers['bz'], 'proton_density': numbers['density']})

		arrival_time = pd.to_datetime(table['propagated_time_tag'], errors='coerce').dt.tz_localize(None)
		measured_time = pd.to_datetime(table['time_tag'], errors='coerce').dt.tz_localize(None)
		has_arrival = arrival_time.notna().to_numpy()
		solar_wind = solar_wind[has_arrival].groupby(arrival_time[has_arrival].dt.floor('min').to_numpy()).mean()

		delay_minutes = ((arrival_time - measured_time).dt.total_seconds() / 60).dropna()
		self._say(f'SWPC propagated solar wind: arrivals {solar_wind.index[0]} to {solar_wind.index[-1]} UT; L1-to-Earth delay '
				  f'{delay_minutes.min():.0f}-{delay_minutes.max():.0f} min (latest {delay_minutes.iloc[-1]:.0f} min)')
		return solar_wind

	def _read_store(self) -> Optional[pd.DataFrame]:
		'''The stored solar wind, or None if there is no store yet.'''
		if self.store_file is None or not self.store_file.exists():
			return None
		return pd.read_feather(self.store_file).set_index('time')[SOLAR_WIND_PARAMETERS].astype(np.float64)

	def _write_store(self, solar_wind: pd.DataFrame) -> None:
		'''Writes the last store_days days of solar wind to the store, through a temporary file so a crash never leaves half a file.'''
		kept = solar_wind[solar_wind.index >= solar_wind.index[-1] - pd.Timedelta(days=self.store_days)].dropna(how='all')
		self.store_file.parent.mkdir(parents=True, exist_ok=True)
		temporary_file = self.store_file.with_suffix('.tmp')
		kept.rename_axis('time').reset_index().to_feather(temporary_file)
		temporary_file.replace(self.store_file)

	def load_solar_wind(self) -> pd.DataFrame:
		'''
		The live solar wind merged with the local store, on a continuous 1-minute grid at arrival times. A newer value
		replaces a stored one. If SWPC cannot be reached, the store is used on its own.

		Returns:
			pd.DataFrame: SOLAR_WIND_PARAMETERS, every minute present, NaN where nothing arrived
		'''
		stored = self._read_store()
		try:
			live = self.fetch_solar_wind()
		except Exception as error:														# noqa: BLE001 -- any failure: use the store
			if stored is None or stored.empty:
				raise
			print(f'SWPC propagated solar wind unreachable ({error}); using the local store only (last arrival {stored.index[-1]})')
			live = None

		if live is None:
			solar_wind = stored
		elif stored is None:
			solar_wind = live
		else:
			solar_wind = live.combine_first(stored)									# live values win, stored ones fill the rest
		solar_wind = solar_wind.sort_index()

		if self.store_file is not None and live is not None:
			self._write_store(solar_wind)
			self._say(f'Local store {self.store_file}: {solar_wind.index[0]} to {solar_wind.index[-1]} ({len(solar_wind):,} minutes)')
		return solar_wind.reindex(pd.date_range(solar_wind.index.min(), solar_wind.index.max(), freq='min'))

	# -----------------------------------------------------------------------------------------------------------------
	# F10.7
	# -----------------------------------------------------------------------------------------------------------------

	def fetch_f107_swpc(self) -> pd.Series:
		'''
		SWPC's 30-day F10.7 (observed, 20:00 UT) converted to the 1-AU adjusted flux.

		Returns:
			pd.Series: daily F10.7 (sfu) named 'F107', indexed by the day at 20:00 UT
		'''
		rows = json.loads(fetch_url(self.f107_urls['swpc']))
		table = pd.DataFrame(rows[1:], columns=rows[0]) if isinstance(rows[0], list) else pd.DataFrame(rows)
		reading_times = pd.to_datetime(table['time_tag']).dt.tz_localize(None)
		observed_flux = pd.Series(pd.to_numeric(table['flux'], errors='coerce').to_numpy(), index=reading_times).sort_index()
		return (observed_flux * earth_sun_distance_au(observed_flux.index) ** 2).rename('F107')

	def fetch_f107_drao(self) -> pd.Series:
		'''
		The DRAO flux table, the daily mean adjusted flux at 20:00 UT. The table is saved next to the store (or in the
		temporary folder without a store) so data_prep.read_f107 can read it.

		Returns:
			pd.Series: daily F10.7 (sfu) named 'F107', indexed by the day at 20:00 UT
		'''
		import tempfile
		folder = self.store_file.parent if self.store_file is not None else Path(tempfile.gettempdir())
		folder.mkdir(parents=True, exist_ok=True)
		table_file = folder / 'fluxtable.txt'
		table_file.write_text(fetch_url(self.f107_urls['drao'], timeout=60))
		return read_f107(table_file)

	def load_f107(self, minute_grid: pd.DatetimeIndex) -> pd.Series:
		'''
		Daily adjusted F10.7 on every minute of a grid: interpolated between the 20:00 UT values and held after the last
		value at or before the end of the grid (nothing later is used). The f107_source is tried first, then the other.

		Args:
			minute_grid (pd.DatetimeIndex): the minutes to fill

		Returns:
			pd.Series: F10.7 on minute_grid
		'''
		fetchers = {'swpc': (self.fetch_f107_swpc, 'SWPC 30-day flux, observed -> adjusted'), 'drao': (self.fetch_f107_drao, 'DRAO adjusted flux')}
		source_order = [self.f107_source] + [name for name in fetchers if name != self.f107_source]
		for attempt, source_name in enumerate(source_order):
			try:
				daily_flux, source_label = fetchers[source_name][0](), fetchers[source_name][1]
				break
			except Exception as error:													# noqa: BLE001 -- any failure: try the other
				if attempt == len(source_order) - 1:
					raise
				print(f'F10.7 from {source_name} failed ({error}); trying {source_order[attempt + 1]}')

		daily_flux = daily_flux[(daily_flux.index <= minute_grid[-1]) & (daily_flux.index >= minute_grid[0] - pd.Timedelta(days=3))].dropna()
		daily_flux.index = pd.DatetimeIndex(daily_flux.index).as_unit('ns')

		# The daily values at their own times, plus every grid minute. A daily value that falls on a grid minute is kept
		# (assigning after building the index, so it is never replaced by the empty grid entry).
		combined = pd.Series(np.nan, index=pd.DatetimeIndex(minute_grid).as_unit('ns').union(daily_flux.index))
		combined.loc[daily_flux.index] = daily_flux.to_numpy()
		combined = combined.interpolate('time', limit_area='inside').ffill()
		self._say(f'F10.7: {source_label}, latest {daily_flux.iloc[-1]:.1f} sfu at {daily_flux.index[-1]}')
		return combined.reindex(minute_grid)

	# -----------------------------------------------------------------------------------------------------------------
	# All input parameters, and the predictions
	# -----------------------------------------------------------------------------------------------------------------

	def live_parameters(self, input_params, interpolation_limit: int = 10) -> pd.DataFrame:
		'''
		The model's input parameters from live data, on a continuous 1-minute grid at arrival times, short gaps filled:
		ready for ACORNEnsemble.predict_from_parameters.

		Args:
			input_params (list of str): the model's input parameters (raises ValueError for one with no live source, such as
				the Sci model's ground-based indices)
			interpolation_limit (int): longest gap (minutes) filled by interpolation (default 10)

		Returns:
			pd.DataFrame: every minute present, columns = input_params (float32), NaN where still missing
		'''
		without_live_source = [name for name in input_params if name not in LIVE_PARAMETERS]
		if without_live_source:
			raise ValueError(f"No real-time source for {', '.join(without_live_source)}: only the Op model can run in real time.")

		parameter_data = self.load_solar_wind()
		month = parameter_data.index.month
		parameter_data['sin_month'] = np.sin(month * 2 * np.pi / 12)
		parameter_data['cos_month'] = np.cos(month * 2 * np.pi / 12)
		parameter_data['F107'] = self.load_f107(parameter_data.index)
		parameter_data = fill_short_gaps(parameter_data[list(input_params)], limit=interpolation_limit).astype(np.float32)

		missing = parameter_data.isna().mean()
		self._say('Missing after the gap fill: ' + (', '.join(f'{name} {fraction:.1%}' for name, fraction in missing.items() if fraction > 0) or 'none'))
		return parameter_data

	def predict_latest(self, acorn: ACORNEnsemble, hours: float = 3, freq: str = '2min', when=None, batch_size: int = 64,
					   noise_floor: Optional[float] = 0.1) -> LivePrediction:
		'''
		Predictions every `freq` over the last `hours` of live data, or over the `hours` ending at a chosen time. The members
		are always kept, since the integrated current is worked out for each member.

		Args:
			acorn (ACORNEnsemble): the Op ensemble
			hours (float): how far back to predict before the latest (or chosen) time (default 3)
			freq (str): spacing of the predictions, a pandas frequency (default '2min')
			when (optional): a chosen time (UT) instead of the latest (default None, the latest)
			batch_size (int): input windows run together (default 64)
			noise_floor (float or None): as ACORNEnsemble.predict (default 0.1)

		Returns:
			LivePrediction
		'''
		step = pd.Timedelta(freq)
		if when is not None:
			when = pd.Timestamp(when)
			when = (when.tz_convert('UTC').tz_localize(None) if when.tz is not None else when).floor('min')

		parameter_data, source = None, ''
		try:
			parameter_data = self.live_parameters(acorn.input_params, acorn.input_preparer.interpolation_limit)
			source = 'NOAA SWPC propagated solar wind'
		except Exception as error:														# noqa: BLE001
			if when is None:
				raise
			print(f'Live data unavailable ({error}); using the data files in data/')

		# The live data are used if they hold the whole span asked for; otherwise (a chosen time) the data files in data/
		first_possible_time = None if parameter_data is None else parameter_data.index[0] + pd.Timedelta(minutes=acorn.time_history - 1)
		live_data_cover_it = parameter_data is not None and (
			when is None or (first_possible_time <= when - pd.Timedelta(hours=hours) and when <= parameter_data.index[-1]))

		if live_data_cover_it:
			last_time = parameter_data.index[-1] if when is None else when
			first_time = max(first_possible_time, last_time - pd.Timedelta(hours=hours))
			prediction_times = pd.date_range(last_time - ((last_time - first_time) // step) * step, last_time, freq=freq)
			result = acorn.predict_from_parameters(parameter_data, prediction_times, keep_members=True, batch_size=batch_size,
												   noise_floor=noise_floor, progress=self.verbose)
			if when is not None:
				parameter_data = parameter_data.loc[:when]
		else:
			self._say(f'{when} is outside the live data: using the data files in data/')
			result = acorn.predict(start=when - pd.Timedelta(hours=hours), end=when, freq=freq, keep_members=True,
								   batch_size=batch_size, noise_floor=noise_floor, progress=self.verbose)
			parameter_data, source = None, 'data files (data/)'

		now = None if when is not None else pd.Timestamp.now('UTC').tz_localize(None).floor('min')
		return LivePrediction(result, integrated_current(result.members), parameter_data, now, source)


def predict_from_source(acorn: ACORNEnsemble, end_time, hours: float = 3, freq: str = '2min', source: str = 'api',
						batch_size: int = 64, noise_floor: Optional[float] = 0.1, verbose: bool = True) -> LivePrediction:
	'''
	Predictions every `freq` over the `hours` ending at a chosen time, from the data files or downloaded data, returned in the
	same form as LiveData.predict_latest (so the same figures and SHAP code work on both). Works for the Sci and the Op model.

	Args:
		acorn (ACORNEnsemble): the ensemble
		end_time: the last predicted time (UT)
		hours (float): how far back to predict before end_time (default 3)
		freq (str): spacing of the predictions, a pandas frequency (default '2min')
		source (str): 'api' (OMNI, SuperMAG and F10.7 downloaded; see downloads.py) or 'files' (the data files in data/)
			(default 'api')
		batch_size (int): input windows run together (default 64)
		noise_floor (float or None): as ACORNEnsemble.predict (default 0.1)
		verbose (bool): print progress (default True)

	Returns:
		LivePrediction, with now = None
	'''
	end_time = pd.Timestamp(end_time)
	end_time = (end_time.tz_convert('UTC').tz_localize(None) if end_time.tz is not None else end_time).floor('min')
	step = pd.Timedelta(freq)
	first_time = end_time - (pd.Timedelta(hours=hours) // step) * step
	prediction_times = pd.date_range(first_time, end_time, freq=freq)

	# A day of margin either side, so the gap filling sees both sides of every gap (but nothing after the present)
	read_start = first_time - pd.Timedelta(minutes=acorn.time_history - 1) - pd.Timedelta(days=1)
	read_end = min(end_time + pd.Timedelta(days=1), pd.Timestamp.now('UTC').tz_localize(None).floor('min'))
	parameter_data = acorn.input_preparer.load_parameters(read_start, read_end, source=source)
	result = acorn.predict_from_parameters(parameter_data, prediction_times, keep_members=True, batch_size=batch_size,
										   noise_floor=noise_floor, progress=verbose)
	source_label = 'downloaded OMNI, SuperMAG and F10.7' if source == 'api' else 'data files (data/)'
	return LivePrediction(result, integrated_current(result.members), parameter_data.loc[:end_time], None, source_label)


def summary(live: LivePrediction) -> str:
	'''
	A short description of the latest predicted time.

	Args:
		live (LivePrediction): from LiveData.predict_latest

	Returns:
		str: two lines of text
	'''
	times, member_totals = live.result.times, live.integrated_current
	low, high = np.percentile(member_totals[-1], [5, 95])
	if live.now is None:
		first_line = f'Chosen time {times[-1]:%Y-%m-%d %H:%M} UT ({live.source}).'
	else:
		lead_minutes = (times[-1] - live.now).total_seconds() / 60
		first_line = f'Now {live.now:%Y-%m-%d %H:%M} UT. Latest prediction {times[-1]:%Y-%m-%d %H:%M} UT ({lead_minutes:+.0f} min from now).'
	return (f'{first_line}\nIntegrated |j| (northern hemisphere): {member_totals[-1].mean():.2f} MA (5-95 % of members '
			f'{low:.2f}-{high:.2f} MA); strongest |j| in the mean map {np.abs(live.result.mean[-1]).max():.2f} uA/m^2; '
			f'input window missing {live.result.missing_fraction[-1]:.0%}.')
