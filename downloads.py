"""
downloads.py
============

Downloads the input parameters from public archives, so predictions (and training sets) do not need the data files in
data/. The downloaded files are kept in a cache folder (default ~/.cache/acorn_v2/downloads) and reused.

	from downloads import DataDownloader

	downloader = DataDownloader.from_config(config)                                   # config.json 'downloads' section
	omni = downloader.omni(['Vx', 'BZ_GSM', 'SYM_H'], '2023-05-05', '2023-05-07')      # 1-minute OMNI, NaN where missing
	supermag = downloader.supermag(['SML', 'SMU'], '2023-05-05', '2023-05-07')          # 1-minute SuperMAG indices
	daily_f107 = downloader.f107_daily()                                               # daily adjusted F10.7 at 20:00 UT

InputPreparer.load_parameters(..., source='api') and ACORNEnsemble.predict(..., source='api') use this.

The sources
-----------
OMNI         NASA SPDF, the 1-minute high-resolution OMNI product hro2_1min, one CDF file per month:
             https://spdf.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hro2_1min/<year>/omni_hro2_1min_<yyyymm>01_v<nn>.cdf
             Vx, BX_GSE, BY_GSM, BZ_GSM, proton_density, SYM_H, ASY_H. This is the product the models were trained on (the
             data files in data/ are identical to it); hro_1min, the other 1-minute product, differs. OMNI is published
             weeks after the measurements. A month's file is downloaded again when SPDF lists a newer version of it.
             Read with the cdflib package. Fill values (9999.99, 99999.9, ...) become NaN.
SuperMAG     the SuperMAG web service, through the supermag-api package; SML and SMU. Needs a registered SuperMAG user name
             (supermag.jhuapl.edu): the SUPERMAG_USER environment variable, or 'supermag_user' in config.json. Requested in
             pieces of at most 3 days (a larger request returns nothing); a refused request is split in two and tried again.
             999999 (missing) becomes NaN. Follow SuperMAG's rules of the road when using the data.
F10.7        the DRAO flux table, https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt, read with
             data_prep.read_f107. Downloaded again when the cached copy is more than a day old.

Months that may still change (the current month and the one before) are downloaded again for SuperMAG when the cached copy
is more than a day old.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from data_prep import read_f107

USER_AGENT = 'acorn-v2-downloads'										# generic client name sent with every request

# Fill values of the OMNI variables: a value at or above 0.99 x these (in size) is missing
OMNI_FILL_VALUES = {'Vx': 99999.9, 'BX_GSE': 9999.99, 'BY_GSM': 9999.99, 'BZ_GSM': 9999.99, 'proton_density': 999.99,
					'SYM_H': 99999.0, 'ASY_H': 99999.0}
SUPERMAG_MISSING = 100000												# SuperMAG marks missing values with 999999


def download(url: str, timeout: int = 120) -> bytes:
	'''
	Downloads a file.

	Args:
		url (str): the address
		timeout (int): seconds to wait for an answer (default 120)

	Returns:
		bytes: the contents. Raises an error on any network or HTTP failure.
	'''
	request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
	with urllib.request.urlopen(request, timeout=timeout) as response:
		return response.read()


def months_between(start_time: pd.Timestamp, end_time: pd.Timestamp) -> list:
	'''
	The first day of every month from the month of start_time to the month of end_time.

	Args:
		start_time, end_time (pd.Timestamp): the span

	Returns:
		list of pd.Timestamp
	'''
	return list(pd.date_range(start_time.to_period('M').to_timestamp(), end_time.to_period('M').to_timestamp(), freq='MS'))


class DataDownloader:
	'''
	Downloads OMNI, SuperMAG and F10.7, keeping the files in a cache folder. Usually made with DataDownloader.from_config(config).

	Args:
		omni_url (str): the folder of the OMNI hro2_1min files (default SPDF's)
		f107_url (str): the DRAO flux table (default DRAO's)
		supermag_user (str, optional): a registered SuperMAG user name; default the SUPERMAG_USER environment variable.
			Needed only for SML and SMU.
		cache_folder (str or Path): where the downloads are kept (default ~/.cache/acorn_v2/downloads)
		supermag_request_days (float): the longest span asked of SuperMAG at once (default 3)
		verbose (bool): print what is downloaded (default True)
	'''

	def __init__(self, omni_url: str = 'https://spdf.gsfc.nasa.gov/pub/data/omni/omni_cdaweb/hro2_1min',
				 f107_url: str = 'https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt',
				 supermag_user: Optional[str] = None, cache_folder='~/.cache/acorn_v2/downloads', supermag_request_days: float = 3,
				 verbose: bool = True):
		self.omni_url = omni_url.rstrip('/')
		self.f107_url = f107_url
		self.supermag_user = supermag_user or os.environ.get('SUPERMAG_USER')
		self.cache_folder = Path(cache_folder).expanduser()
		self.supermag_request_days = supermag_request_days
		self.verbose = verbose

	@classmethod
	def from_config(cls, config: dict, **overrides) -> 'DataDownloader':
		'''
		Makes a DataDownloader from the 'downloads' section of config.json.

		Args:
			config (dict): the loaded config.json
			**overrides: any argument of DataDownloader to use instead of the config value

		Returns:
			DataDownloader
		'''
		settings = {key: value for key, value in config.get('downloads', {}).items() if not key.startswith('_')}
		settings.update(overrides)
		return cls(**settings)

	def _say(self, text: str) -> None:
		if self.verbose:
			print(text)

	# -----------------------------------------------------------------------------------------------------------------
	# OMNI
	# -----------------------------------------------------------------------------------------------------------------

	def _omni_file(self, month: pd.Timestamp) -> Path:
		'''
		The month's OMNI file in the cache, downloaded if it is not there or SPDF lists a newer version.

		Args:
			month (pd.Timestamp): the first day of the month

		Returns:
			Path: the CDF file
		'''
		omni_cache = self.cache_folder / 'omni_hro2_1min'
		omni_cache.mkdir(parents=True, exist_ok=True)
		file_prefix = f'omni_hro2_1min_{month:%Y%m}'
		cached_files = sorted(omni_cache.glob(f'{file_prefix}*.cdf'))

		# The newest version SPDF lists for the month (if the listing cannot be read, a cached copy is used)
		try:
			folder_listing = download(f'{self.omni_url}/{month.year}/', timeout=60).decode('utf-8', errors='replace')
			listed_files = sorted({token for token in folder_listing.split('"') if token.startswith(file_prefix) and token.endswith('.cdf')})
		except Exception as error:																# noqa: BLE001
			if cached_files:
				self._say(f'Could not list OMNI {month:%Y-%m} at SPDF ({error}); using the cached {cached_files[-1].name}')
				return cached_files[-1]
			raise
		if not listed_files:
			raise FileNotFoundError(f'SPDF has no OMNI hro2 file for {month:%Y-%m} yet (OMNI is published weeks after the measurements).')

		newest_name = listed_files[-1]
		if cached_files and cached_files[-1].name == newest_name:
			return cached_files[-1]
		self._say(f'Downloading OMNI {newest_name}')
		contents = download(f'{self.omni_url}/{month.year}/{newest_name}', timeout=300)
		temporary_file = omni_cache / (newest_name + '.part')									# never leaves half a file under the real name
		temporary_file.write_bytes(contents)
		temporary_file.replace(omni_cache / newest_name)
		return omni_cache / newest_name

	def omni(self, column_names: Sequence[str], start_time, end_time) -> pd.DataFrame:
		'''
		1-minute OMNI values between two times.

		Args:
			column_names (list of str): OMNI parameters (see OMNI_FILL_VALUES)
			start_time, end_time: the span, both ends included (anything pandas reads as a time)

		Returns:
			pd.DataFrame: the columns, indexed by time, NaN where missing
		'''
		import cdflib

		unknown_columns = [name for name in column_names if name not in OMNI_FILL_VALUES]
		if unknown_columns:
			raise ValueError(f'Not OMNI parameters: {unknown_columns}')
		start_time, end_time = pd.Timestamp(start_time), pd.Timestamp(end_time)
		monthly_tables = []
		for month in months_between(start_time, end_time):
			cdf_file = cdflib.CDF(str(self._omni_file(month)))
			times = pd.DatetimeIndex(cdflib.cdfepoch.to_datetime(cdf_file['Epoch'])).tz_localize(None)
			in_span = (times >= start_time) & (times <= end_time)
			values = {}
			for name in column_names:
				column = np.array(cdf_file[name], dtype=float)[in_span]
				column[np.abs(column) >= 0.99 * OMNI_FILL_VALUES[name]] = np.nan					# fill values -> missing
				values[name] = column
			monthly_tables.append(pd.DataFrame(values, index=times[in_span]))
		return pd.concat(monthly_tables).sort_index()

	# -----------------------------------------------------------------------------------------------------------------
	# SuperMAG
	# -----------------------------------------------------------------------------------------------------------------

	def _supermag_request(self, start_time: pd.Timestamp, end_time: pd.Timestamp) -> Optional[pd.DataFrame]:
		'''
		One request to the SuperMAG web service, split in two and tried again if it is refused (down to 6-hour pieces).

		Args:
			start_time, end_time (pd.Timestamp): the span (at most supermag_request_days long)

		Returns:
			pd.DataFrame or None: SML and SMU indexed by time, NaN where missing; None if SuperMAG returned nothing
		'''
		from supermag_api.supermag_api import SuperMAGGetIndices

		span_seconds = int((end_time - start_time).total_seconds())
		start_fields = [start_time.year, start_time.month, start_time.day, start_time.hour, start_time.minute, 0]
		try:
			status, records = SuperMAGGetIndices(self.supermag_user, start_fields, span_seconds, 'indicesall', FORMAT='list')
		except Exception as error:																# noqa: BLE001
			self._say(f'SuperMAG request failed ({error})')
			status, records = 0, []

		if status != 1 or not records:
			if span_seconds <= 6 * 3600:
				self._say(f'SuperMAG returned nothing for {start_time} to {end_time}')
				return None
			time.sleep(2)																		# a pause before asking again
			middle_time = start_time + (end_time - start_time) / 2
			halves = [half for half in (self._supermag_request(start_time, middle_time), self._supermag_request(middle_time, end_time))
					  if half is not None]
			return pd.concat(halves) if halves else None

		indices = pd.DataFrame({name: pd.to_numeric([record.get(name) for record in records], errors='coerce') for name in ('SML', 'SMU')},
							   index=pd.to_datetime([record['tval'] for record in records], unit='s'))
		return indices.mask(indices.abs() >= SUPERMAG_MISSING)

	def _supermag_month(self, month: pd.Timestamp) -> pd.DataFrame:
		'''
		One month of SML and SMU, from the cache or SuperMAG. A cached month is downloaded again if the month had not ended a
		week before the copy was made (recent data may still change) and the copy is more than a day old.

		Args:
			month (pd.Timestamp): the first day of the month

		Returns:
			pd.DataFrame: SML and SMU, indexed by time
		'''
		supermag_cache = self.cache_folder / 'supermag'
		supermag_cache.mkdir(parents=True, exist_ok=True)
		cached_file = supermag_cache / f'supermag_indices_{month:%Y%m}.feather'
		month_end = month + pd.offsets.MonthBegin(1)
		if cached_file.exists():
			copied_at = pd.Timestamp(cached_file.stat().st_mtime, unit='s')
			month_was_final = copied_at > month_end + pd.Timedelta(days=7)
			copy_is_fresh = pd.Timestamp.now() - copied_at < pd.Timedelta(days=1)
			if month_was_final or copy_is_fresh:
				return pd.read_feather(cached_file).set_index('time')

		if not self.supermag_user:
			raise ValueError('SuperMAG needs a registered user name: set the SUPERMAG_USER environment variable or '
							 "'supermag_user' in config.json 'downloads' (register at supermag.jhuapl.edu).")
		self._say(f'Downloading SuperMAG SML/SMU for {month:%Y-%m}')
		request_end = min(month_end, pd.Timestamp.now('UTC').tz_localize(None).floor('min'))
		pieces, piece_start = [], month
		while piece_start < request_end:
			piece_end = min(piece_start + pd.Timedelta(days=self.supermag_request_days), request_end)
			piece = self._supermag_request(piece_start, piece_end)
			if piece is not None:
				pieces.append(piece)
			piece_start = piece_end
		if not pieces:
			raise ValueError(f'SuperMAG returned no SML/SMU for {month:%Y-%m}.')
		month_indices = pd.concat(pieces).sort_index()
		month_indices = month_indices[~month_indices.index.duplicated(keep='first')]
		month_indices.rename_axis('time').reset_index().to_feather(cached_file)
		return month_indices

	def supermag(self, column_names: Sequence[str], start_time, end_time) -> pd.DataFrame:
		'''
		1-minute SuperMAG indices between two times.

		Args:
			column_names (list of str): 'SML' and/or 'SMU'
			start_time, end_time: the span, both ends included

		Returns:
			pd.DataFrame: the columns, indexed by time, NaN where missing
		'''
		start_time, end_time = pd.Timestamp(start_time), pd.Timestamp(end_time)
		monthly_tables = [self._supermag_month(month) for month in months_between(start_time, end_time)]
		return pd.concat(monthly_tables).sort_index().loc[start_time:end_time, list(column_names)]

	# -----------------------------------------------------------------------------------------------------------------
	# F10.7
	# -----------------------------------------------------------------------------------------------------------------

	def f107_daily(self) -> pd.Series:
		'''
		The daily adjusted F10.7 from the DRAO flux table, downloaded again when the cached copy is more than a day old.

		Returns:
			pd.Series: daily F10.7 (sfu) named 'F107', indexed by the day at 20:00 UT
		'''
		self.cache_folder.mkdir(parents=True, exist_ok=True)
		table_file = self.cache_folder / 'fluxtable.txt'
		copy_is_fresh = table_file.exists() and pd.Timestamp.now() - pd.Timestamp(table_file.stat().st_mtime, unit='s') < pd.Timedelta(days=1)
		if not copy_is_fresh:
			self._say('Downloading the DRAO F10.7 flux table')
			table_file.write_bytes(download(self.f107_url, timeout=120))
		return read_f107(table_file)
