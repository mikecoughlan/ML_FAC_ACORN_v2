"""
ampere_archive.py
=================

The AMPERE maps the models are trained against, kept on disk as memory-mapped arrays so that the ~1.7 million maps
(about 8 GB) never have to be loaded into memory at once.

	python training/ampere_archive.py build <netcdf folder> <store folder>     # netCDF files -> a store
	python training/ampere_archive.py summary                                  # the stores listed in config.json

Getting the AMPERE data
-----------------------
AMPERE needs a free account (https://ampere.jhuapl.edu). Download the northern-hemisphere gridded fits (the files named
ampere.<yyyymmdd>.k060_m08.north.grd.nc, one per day) for the training period and build a store from them with the
command above. There is no documented download service for scripts, so the files are downloaded by hand.

Two netCDF formats are read:
	old (2019-2024 as first published)   'jPar' as flat arrays of 1200 points per map with each point's 'cLat_deg' and
	                                     'mlt_hr'; the map time is 'time' (the start of the 10-minute fit, hours)
	new (the 2026 re-processing)         'j_R' on a (24 MLT x 50 colatitude) grid; the map time is 'start_time' (the start
	                                     of the fit). Its 'time' is the centre of the fit window, 5 minutes later, and its
	                                     'j_par' is a different quantity (the field-aligned current, not the radial current)
Both give the radial current density j_r in uA/m^2, positive upward. AMPERE's fill values (|value| > 1e30) become NaN
(maps with any NaN are flagged as bad in the store and never used). Records without a fit (masked, with no time) are left
out.

A store
-------
A folder holding
	maps.npy    (n, 50, 24) float32: row 0 = colatitude 1 deg (89 deg MLAT) ... row 49 = 50 deg colatitude, column m = MLT m
	times.npy   (n,) int64, nanoseconds since 1970 (the map times, sorted)
	bad.npy     (n,) bool: maps with any NaN, which are never used
	meta.json   a description (counts, first and last time, the source files)
The archive (AmpereArchive) puts one or more stores together, e.g. a store of the older years and one of a newer year.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

NUMBER_OF_ROWS, NUMBER_OF_COLUMNS = 50, 24								# colatitude 1 ... 50 deg x MLT 0 ... 23 h
FILL_VALUE_SIZE = 1e30													# AMPERE marks missing values with |value| > 1e30


# =====================================================================================================================
# Reading the netCDF files
# =====================================================================================================================

def read_ampere_file(file_path) -> tuple:
	'''
	Reads one AMPERE netCDF file, in either format.

	Args:
		file_path (str or Path): an ampere.<yyyymmdd>....grd.nc file

	Returns:
		tuple: (times as datetime64[m] (n,), maps as float32 (n, 50, 24) with row 0 = colatitude 1 deg)
	'''
	import netCDF4

	with netCDF4.Dataset(file_path) as dataset:
		year = np.ma.filled(dataset['year'][:].astype(np.float64), np.nan)
		day_of_year = np.ma.filled(dataset['doy'][:].astype(np.float64), np.nan)
		if 'j_R' in dataset.variables:													# the new format
			current_density = np.ma.filled(dataset['j_R'][:].astype(np.float64), np.nan)		# (n, 24 MLT, 50 colatitude)
			start_hours = np.ma.filled(dataset['start_time'][:].astype(np.float64), np.nan)
			colatitude = np.ma.filled(dataset['cLat_deg'][:].astype(np.float64), np.nan)
			mlt = np.round(np.ma.filled(dataset['mlt_hr'][:].astype(np.float64), np.nan), 6) % 24

			# A record without a fit has no coordinates and no currents (masked): it stays a missing (bad) map. Every other record
			# must be on the fixed grid.
			has_fit = np.isfinite(colatitude).all(axis=(1, 2))
			expected_colatitude = np.arange(1, NUMBER_OF_ROWS + 1)[None, None, :]
			expected_mlt = np.arange(NUMBER_OF_COLUMNS)[None, :, None]
			if not ((colatitude[has_fit] == expected_colatitude).all() and (mlt[has_fit] == expected_mlt).all()):
				raise ValueError(f'{file_path}: the grid is not colatitude 1 ... 50 x MLT 0 ... 23')
			current_density[~has_fit] = np.nan
			maps = current_density.transpose(0, 2, 1)									# -> (n, 50 colatitude, 24 MLT)
		else:																			# the old format
			flat_current = np.ma.filled(dataset['jPar'][:].astype(np.float64), np.nan)	# (n, 1200)
			start_hours = np.ma.filled(dataset['time'][:].astype(np.float64), np.nan)
			rows = np.round(np.asarray(dataset['cLat_deg'][:])).astype(int) - 1			# colatitude 1 ... 50 -> row 0 ... 49
			columns = np.round(np.asarray(dataset['mlt_hr'][:])).astype(int) % NUMBER_OF_COLUMNS
			maps = np.full((len(flat_current), NUMBER_OF_ROWS, NUMBER_OF_COLUMNS), np.nan)
			record_index = np.repeat(np.arange(len(flat_current))[:, None], flat_current.shape[1], axis=1)
			maps[record_index, rows, columns] = flat_current							# put each point in its cell

	maps[np.abs(maps) > FILL_VALUE_SIZE] = np.nan

	# A record without a time (masked, or a fill value) cannot be placed: it is left out
	has_time = np.isfinite(year) & np.isfinite(day_of_year) & np.isfinite(start_hours) & (year > 0) & (np.abs(start_hours) < FILL_VALUE_SIZE)
	year, day_of_year, start_hours, maps = year[has_time].astype(int), day_of_year[has_time].astype(int), start_hours[has_time], maps[has_time]
	minutes = np.round(start_hours * 60).astype(int)
	times = (pd.to_datetime(year.astype(str), format='%Y') + pd.to_timedelta(day_of_year - 1, 'D') + pd.to_timedelta(minutes, 'm'))
	return times.to_numpy().astype('datetime64[m]'), maps.astype(np.float32)


def build_store(netcdf_files: Sequence, store_folder, verbose: bool = True) -> Path:
	'''
	Builds a store from AMPERE netCDF files. The files are read twice (once to count the maps, once to copy them), so the
	whole set is never held in memory.

	Args:
		netcdf_files (list of str or Path): the files, in any order
		store_folder (str or Path): the new store (must not hold a store already)
		verbose (bool): print progress (default True)

	Returns:
		Path: the store folder
	'''
	store_folder = Path(store_folder)
	if (store_folder / 'maps.npy').exists():
		raise FileExistsError(f'{store_folder} already holds a store; move it aside to rebuild.')
	store_folder.mkdir(parents=True, exist_ok=True)
	netcdf_files = sorted(Path(file_path) for file_path in netcdf_files)

	# First pass: the time of every map, to size the arrays and fix the order
	all_times, file_of_map = [], []
	for file_number, file_path in enumerate(netcdf_files):
		times, _ = read_ampere_file(file_path)
		all_times.append(times)
		file_of_map.append(np.full(len(times), file_number))
		if verbose and file_number % 50 == 0:
			print(f'  counting {file_number + 1}/{len(netcdf_files)}: {file_path.name}', flush=True)
	all_times = np.concatenate(all_times)
	order = np.argsort(all_times, kind='stable')
	if len(np.unique(all_times)) != len(all_times):
		raise ValueError('The files hold duplicate map times.')

	# Second pass: copy each file's maps to their place in time order
	position_of_map = np.empty(len(all_times), dtype=np.int64)
	position_of_map[order] = np.arange(len(all_times))
	file_of_map = np.concatenate(file_of_map)
	maps_on_disk = np.lib.format.open_memmap(store_folder / 'maps.npy', mode='w+', dtype=np.float32,
											 shape=(len(all_times), NUMBER_OF_ROWS, NUMBER_OF_COLUMNS))
	bad = np.zeros(len(all_times), bool)
	for file_number, file_path in enumerate(netcdf_files):
		_, maps = read_ampere_file(file_path)
		positions = position_of_map[file_of_map == file_number]
		maps_on_disk[positions] = maps
		bad[positions] = np.isnan(maps).any(axis=(1, 2))
		if verbose and file_number % 50 == 0:
			print(f'  copying {file_number + 1}/{len(netcdf_files)}: {file_path.name}', flush=True)
	maps_on_disk.flush()
	del maps_on_disk

	sorted_times = all_times[order]
	np.save(store_folder / 'times.npy', sorted_times.astype('datetime64[ns]').astype(np.int64))
	np.save(store_folder / 'bad.npy', bad)
	meta = {'n': int(len(sorted_times)), 'start': str(pd.Timestamp(sorted_times[0])), 'end': str(pd.Timestamp(sorted_times[-1])),
			'n_bad': int(bad.sum()), 'source_files': len(netcdf_files), 'first_file': netcdf_files[0].name,
			'last_file': netcdf_files[-1].name}
	(store_folder / 'meta.json').write_text(json.dumps(meta, indent=1))
	if verbose:
		print(f'Store {store_folder}: {meta["n"]:,} maps, {meta["start"]} to {meta["end"]}, {meta["n_bad"]} with NaN')
	return store_folder


# =====================================================================================================================
# The archive: one or more stores together
# =====================================================================================================================

class AmpereArchive:
	'''
	The AMPERE maps of one or more stores, looked up by time. Usually made with AmpereArchive.from_config(config_path).

	Args:
		store_folders (list of str or Path): the stores, in any order; their times must not overlap
	'''

	def __init__(self, store_folders: Sequence):
		self.store_folders = [Path(folder).expanduser() for folder in store_folders]
		store_times, store_bad, self.store_maps = [], [], []
		for folder in self.store_folders:
			if not (folder / 'maps.npy').exists():
				raise FileNotFoundError(f'No AMPERE store in {folder} (see training/ampere_archive.py for how to build one).')
			store_times.append(np.load(folder / 'times.npy').astype('datetime64[ns]'))
			store_bad.append(np.load(folder / 'bad.npy'))
			self.store_maps.append(np.load(folder / 'maps.npy', mmap_mode='r'))			# read from disk only when used

		# One sorted index over all stores: for every map, its store and its row in that store
		all_times = np.concatenate(store_times)
		store_number = np.concatenate([np.full(len(times), number) for number, times in enumerate(store_times)])
		store_row = np.concatenate([np.arange(len(times)) for times in store_times])
		order = np.argsort(all_times, kind='stable')
		self.times = pd.DatetimeIndex(all_times[order])
		if self.times.has_duplicates:
			raise ValueError('The AMPERE stores overlap in time.')
		self.store_number, self.store_row = store_number[order], store_row[order]
		self.bad = np.concatenate(store_bad)[order]

	@classmethod
	def from_config(cls, config_path) -> 'AmpereArchive':
		'''
		Makes the archive of the stores listed in config.json training.ampere_stores (paths relative to the config file).

		Args:
			config_path (str or Path): config.json

		Returns:
			AmpereArchive
		'''
		config_path = Path(config_path)
		config = json.loads(config_path.read_text())
		return cls([config_path.parent / folder for folder in config['training']['ampere_stores']])

	def __len__(self):
		return len(self.times)

	def maps(self, positions) -> np.ndarray:
		'''
		The maps at some positions of the archive's time index.

		Args:
			positions (array of int): positions in self.times

		Returns:
			np.ndarray: (n, 50, 24) float32, in the order of `positions`
		'''
		positions = np.asarray(positions)
		maps = np.empty((len(positions), NUMBER_OF_ROWS, NUMBER_OF_COLUMNS), np.float32)
		for number, store_maps in enumerate(self.store_maps):
			in_this_store = self.store_number[positions] == number
			if in_this_store.any():
				rows = self.store_row[positions[in_this_store]]
				row_order = np.argsort(rows)															# read the file in order
				maps[np.flatnonzero(in_this_store)[row_order]] = store_maps[rows[row_order]]
		return maps

	def summary(self) -> str:
		'''A description of the stores: their maps, times and bad maps.'''
		lines = []
		for number, folder in enumerate(self.store_folders):
			in_store = self.store_number == number
			store_times = self.times[in_store]
			lines.append(f'{folder}: {in_store.sum():,} maps, {store_times[0]} to {store_times[-1]}, {self.bad[in_store].sum()} bad')
		lines.append(f'All: {len(self):,} maps, {self.times[0]} to {self.times[-1]}, {self.bad.sum()} bad')
		return '\n'.join(lines)


def main():
	parser = argparse.ArgumentParser(description='Build or describe the AMPERE stores (see the module docstring).')
	commands = parser.add_subparsers(dest='command', required=True)
	build_command = commands.add_parser('build', help='build a store from a folder of AMPERE netCDF files (searched recursively)')
	build_command.add_argument('netcdf_folder')
	build_command.add_argument('store_folder')
	summary_command = commands.add_parser('summary', help='describe the stores listed in config.json')
	summary_command.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'config.json'))
	arguments = parser.parse_args()

	if arguments.command == 'build':
		netcdf_files = sorted(Path(arguments.netcdf_folder).expanduser().rglob('ampere.*.nc'))
		if not netcdf_files:
			sys.exit(f'No ampere.*.nc files in {arguments.netcdf_folder}')
		print(f'{len(netcdf_files)} files')
		build_store(netcdf_files, arguments.store_folder)
	else:
		print(AmpereArchive.from_config(arguments.config).summary())


if __name__ == '__main__':
	main()
