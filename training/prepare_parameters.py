"""
prepare_parameters.py
=====================

Downloads and cleans the input parameters for training, and writes them as the training parameter files (config.json
training.parameter_files, default training_data/parameters/), in the same format as the data files in data/.

	python training/prepare_parameters.py                                    # the training period of config.json
	python training/prepare_parameters.py --start 2019-01 --end 2025-12      # another span (whole months)
	python training/prepare_parameters.py --only omni f107                   # some of the sources
	python training/prepare_parameters.py --polar-cap pc_indices.csv         # PCN/PCS from a file (no download source)
	python training/prepare_parameters.py --compare                          # also compare the files with those in data/

Sources and cleaning (data_downloads.py)
---------------------------------------
	OMNI       NASA SPDF hro2_1min: Vx, BX_GSE, BY_GSM, BZ_GSM,
	           proton_density, SYM_H, ASY_H. Fill values become NaN.
	SuperMAG   SML and SMU through the SuperMAG web service; needs a registered SuperMAG user name (SUPERMAG_USER environment
	           variable or a git-ignored .env file). 999999 (missing) becomes NaN.
	F10.7      the DRAO daily flux table (adjusted flux), copied as it is; data_prep.read_f107 reads it.
	PCN, PCS   polar cap indices (an option for new models). There is no download source in this package: give a file
	           (CSV or feather) with a time column and PCN and PCS columns, e.g. from https://pcindex.org.
No gap filling is done here: gaps of up to 10 minutes are filled per parameter when the windows are built
(data_prep.InputPreparer.load_parameters), and longer gaps stay missing (the missing-mask channel).

Outputs: 1-minute feather files with a 'time' column and one float32 column per parameter (only the minutes the archive
has), and the F10.7 flux table.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from data_prep import read_minute_file  # noqa: E402
from data_downloads import DataDownloader  # noqa: E402

DEFAULT_CONFIG = REPOSITORY / 'config.json'
OMNI_COLUMNS = ['Vx', 'BX_GSE', 'BY_GSM', 'BZ_GSM', 'proton_density', 'SYM_H', 'ASY_H']
SUPERMAG_COLUMNS = ['SML', 'SMU']
POLAR_CAP_COLUMNS = ['PCN', 'PCS']
SOURCES = ['omni', 'supermag', 'f107']


def read_env_file(file_path=REPOSITORY / '.env') -> None:
	'''Sets environment variables from a KEY=value file (e.g. SUPERMAG_USER), without replacing ones already set.'''
	if Path(file_path).exists():
		for line in Path(file_path).read_text().splitlines():
			if '=' in line and not line.lstrip().startswith('#'):
				key, value = line.split('=', 1)
				os.environ.setdefault(key.strip(), value.strip().strip('"\''))


def download_by_month(fetch, column_names, start_time: pd.Timestamp, end_time: pd.Timestamp) -> pd.DataFrame:
	'''
	A downloader method (DataDownloader.omni or .supermag) called one month at a time and joined.

	Args:
		fetch (callable): fetch(column_names, start, end) -> DataFrame indexed by time
		column_names (list of str): the parameters
		start_time, end_time (pd.Timestamp): the span, both ends included

	Returns:
		pd.DataFrame: a 'time' column and the parameters as float32, only the minutes with at least one value
	'''
	parts = []
	for month_start in pd.date_range(start_time.to_period('M').to_timestamp(), end_time, freq='MS'):
		month_end = min(month_start + pd.offsets.MonthBegin(1) - pd.Timedelta(minutes=1), end_time)
		part = fetch(column_names, max(month_start, start_time), month_end)
		parts.append(part.dropna(how='all').astype(np.float32))
		print(f'  {month_start:%Y-%m}: {len(parts[-1]):,} minutes', flush=True)
	table = pd.concat(parts)
	table = table[~table.index.duplicated(keep='last')].sort_index()
	return table.rename_axis('time').reset_index()


def convert_polar_cap_file(input_path, output_path) -> pd.DataFrame:
	'''
	A file of polar cap indices (CSV or feather, a time column and PCN and PCS columns) -> the 1-minute feather format.
	Values at or above 999 in size are taken as missing.
	'''
	input_path = Path(input_path)
	table = pd.read_feather(input_path) if input_path.suffix == '.feather' else pd.read_csv(input_path)
	time_column = next(column for column in table.columns if column.lower() in ('time', 'date_utc', 'datetime', 'epoch', 'date'))
	table = table.rename(columns={time_column: 'time'})
	table['time'] = pd.to_datetime(table['time']).dt.floor('min')
	for column in POLAR_CAP_COLUMNS:
		table[column] = table[column].where(table[column].abs() < 999).astype(np.float32)
	table = table[['time'] + POLAR_CAP_COLUMNS].drop_duplicates('time', keep='last').sort_values('time').reset_index(drop=True)
	table.to_feather(output_path)
	return table


def compare_with_data_files(parameter_files: dict, data_files: dict, start_time, end_time) -> None:
	'''Prints how the new files differ from the package data files over the span they share.'''
	for key, columns in (('omni', OMNI_COLUMNS), ('supermag', SUPERMAG_COLUMNS)):
		if not (Path(parameter_files[key]).exists() and Path(data_files[key]).exists()):
			continue
		new = read_minute_file(parameter_files[key], columns, start_time, end_time)
		old = read_minute_file(data_files[key], columns, start_time, end_time)
		shared = new.index.intersection(old.index)
		for column in columns:
			both = new.loc[shared, column].notna() & old.loc[shared, column].notna()
			difference = (new.loc[shared, column] - old.loc[shared, column])[both].abs()
			print(f'{key} {column}: {int(both.sum()):,} shared minutes, largest difference {difference.max():.3g}, '
				  f'only in the new file {int((new.loc[shared, column].notna() & old.loc[shared, column].isna()).sum()):,}, '
				  f'only in data/ {int((new.loc[shared, column].isna() & old.loc[shared, column].notna()).sum()):,}')


def main():
	parser = argparse.ArgumentParser(description='Download and clean the training input parameters (see the module docstring).')
	parser.add_argument('--start', default=None, help="first month, e.g. 2019-01 (default: config.json training.first_month)")
	parser.add_argument('--end', default=None, help="last month or time (default: training.last_input_time)")
	parser.add_argument('--only', nargs='+', choices=SOURCES, default=SOURCES, help='which sources to download (default all)')
	parser.add_argument('--polar-cap', default=None, help='a CSV or feather file of PCN and PCS to convert')
	parser.add_argument('--output-folder', default=None, help='write here instead of the paths in config.json')
	parser.add_argument('--compare', action='store_true', help='compare the new files with the data files in data/')
	parser.add_argument('--config', default=str(DEFAULT_CONFIG))
	arguments = parser.parse_args()

	read_env_file()
	config_path = Path(arguments.config)
	config = json.loads(config_path.read_text())
	settings = config['training']
	start_time = pd.Timestamp(arguments.start or settings['first_month'])
	end_time = pd.Timestamp(arguments.end or settings['last_input_time'])
	if arguments.end and len(arguments.end) <= 7:											# a month: to its last minute
		end_time = end_time + pd.offsets.MonthBegin(1) - pd.Timedelta(minutes=1)
	parameter_files = {key: (Path(arguments.output_folder) / Path(relative_path).name if arguments.output_folder else config_path.parent / relative_path)
					   for key, relative_path in settings['parameter_files'].items()}
	for file_path in parameter_files.values():
		file_path.parent.mkdir(parents=True, exist_ok=True)
	downloader = DataDownloader.from_config(config)
	print(f'Input parameters {start_time} to {end_time}')

	if 'omni' in arguments.only:
		print('OMNI (hro2_1min)')
		download_by_month(downloader.omni, OMNI_COLUMNS, start_time, end_time).to_feather(parameter_files['omni'])
		print(f"  -> {parameter_files['omni']}")
	if 'supermag' in arguments.only:
		print('SuperMAG')
		download_by_month(downloader.supermag, SUPERMAG_COLUMNS, start_time, end_time).to_feather(parameter_files['supermag'])
		print(f"  -> {parameter_files['supermag']}")
	if 'f107' in arguments.only:
		downloader.f107_daily()																# downloads the table into the cache
		shutil.copy2(downloader.cache_folder / 'fluxtable.txt', parameter_files['f107'])
		print(f"F10.7 -> {parameter_files['f107']}")
	if arguments.polar_cap:
		table = convert_polar_cap_file(arguments.polar_cap, parameter_files['polar_cap'])
		print(f"PCN/PCS: {len(table):,} minutes -> {parameter_files['polar_cap']}")
	if arguments.compare:
		compare_with_data_files(parameter_files, {key: config_path.parent / path for key, path in config['data_files'].items()}, start_time, end_time)


if __name__ == '__main__':
	main()
