"""
data_prep.py
============

Turns the raw driver files in data/ into the input windows the ACORN v2 models read.

This is exactly the input preparation the models were trained with; nothing here is specific to inference. The steps:

    1. load_drivers()   Read OMNI (solar wind, IMF, SYM-H, ASY-H), SuperMAG (SML, SMU) and F10.7 for a time span and
                        put them on one continuous 1-minute grid. Each driver keeps its own values: a minute where one
                        driver is missing is NOT dropped for the others.
    2. fill_short_gaps()  Gaps of at most 10 minutes are filled by linear interpolation, driver by driver. Longer gaps
                        stay missing (NaN) in full.
    3. build_windows()  For each prediction time t, cut the 6-hour window of driver values that ends at t:
                            steps   0-59   5-minute means covering t-359 ... t-60 minutes  (the older 5 hours)
                            steps  60-119  1-minute values covering t-59 ... t           (the last hour)
                        A 5-minute mean uses whichever minutes of its block have data; a block with no data is missing.
    4. scale_windows()  Standardise each driver with the training mean and standard deviation (Scaler), set missing
                        values to 0 (= the training mean), and add two channels:
                            missing mask    1 at every step where any driver is missing, else 0
                            time before t   minutes before t / 360 at the centre of each step
                        The result, (n_times, 120, n_drivers + 2), is what the network reads.

Units and conventions of the drivers
------------------------------------
    Vx              solar wind velocity, GSE x, km/s (negative = towards Earth, OMNI's convention)
    BX_GSE          IMF Bx, GSE, nT
    BY_GSM, BZ_GSM  IMF By and Bz, GSM, nT
    proton_density  solar wind proton density, cm^-3
    sin_month, cos_month   sin and cos(2 pi month / 12), from the timestamp (a season clock)
    F107            daily F10.7 solar radio flux (DRAO, adjusted to 1 AU), sfu, interpolated to every minute
    SML, SMU        SuperMAG auroral electrojet indices (lower and upper envelopes), nT     [Sci model only]
    SYM_H, ASY_H    symmetric and asymmetric ring-current indices, nT (from OMNI)         [Sci model only]

OMNI is time-shifted to the bow shock nose by its producers, so these are the conditions arriving at Earth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------------------------------
# Window layout (must match training; these are also stored in config.json)
# ---------------------------------------------------------------------------------------------------------------------
TIME_HISTORY = 360          # minutes covered by one input window (6 hours)
RECENT_HISTORY = 60         # the last hour is kept minute by minute ...
BLOCK_MINUTES = 5           # ... the 5 hours before it as 5-minute means
INTERPOLATION_LIMIT = 10    # longest gap (minutes) filled by interpolation, per driver

# Where each driver comes from: file key in config.json -> the driver columns it provides
OMNI_COLUMNS = ['Vx', 'BX_GSE', 'BY_GSM', 'BZ_GSM', 'proton_density', 'SYM_H', 'ASY_H']
SUPERMAG_COLUMNS = ['SML', 'SMU']


# =====================================================================================================================
# 1. Loading the drivers
# =====================================================================================================================

def _read_minute_file(path: Path, columns: Sequence[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """
    Read the given columns of a 1-minute feather file (time in a column called 'time') between start and end inclusive.

    Only the requested columns are read, and the file is sliced as soon as it is loaded, so this stays fast and light
    even though the files cover more than 15 years.
    """
    frame = pd.read_feather(path, columns=['time', *columns])
    frame = frame.set_index(pd.DatetimeIndex(frame.pop('time')))
    return frame.loc[start:end]


def read_f107(path: Path) -> pd.Series:
    """
    Daily F10.7 from the DRAO flux table (fluxtable.txt), as used in training.

    The table has up to three measurements per day; their mean of the 1-AU-adjusted flux ('fluxadjflux') is the day's
    value, placed at 20:00 UT (the time of the main daily measurement). Values in between are interpolated later.
    """
    table = pd.read_csv(path, sep=r'\s+').iloc[1:]                    # row 0 is the '------' line under the header
    flux = table['fluxadjflux'].astype(float)
    daily = flux.groupby(table['fluxdate']).mean()
    daily.index = pd.to_datetime(daily.index, format='%Y%m%d') + pd.Timedelta(hours=20)
    return daily.sort_index().rename('F107')


def load_drivers(data_files: dict, input_params: Sequence[str], start, end) -> pd.DataFrame:
    """
    The model's drivers on a continuous 1-minute grid from `start` to `end` (inclusive), NaN where a driver is
    missing, with gaps of up to INTERPOLATION_LIMIT minutes already filled.

    Parameters
    ----------
    data_files : dict with the paths 'omni', 'supermag' and 'f107' (see config.json)
    input_params : the model's driver names, in model order (config.json 'input_params')
    start, end : anything pandas can read as a time

    Returns
    -------
    DataFrame, index = every minute from start to end, columns = input_params (float32)
    """
    start, end = pd.Timestamp(start).floor('min'), pd.Timestamp(end).ceil('min')
    grid = pd.date_range(start, end, freq='min')
    drivers = pd.DataFrame(index=grid)

    # OMNI and SuperMAG: read only the columns this model uses
    omni_needed = [c for c in input_params if c in OMNI_COLUMNS]
    if omni_needed:
        drivers = drivers.join(_read_minute_file(Path(data_files['omni']), omni_needed, start, end))
    supermag_needed = [c for c in input_params if c in SUPERMAG_COLUMNS]
    if supermag_needed:
        drivers = drivers.join(_read_minute_file(Path(data_files['supermag']), supermag_needed, start, end))

    # Season clock from the timestamp itself (never missing)
    month = drivers.index.month
    drivers['sin_month'] = np.sin(month * 2 * np.pi / 12)
    drivers['cos_month'] = np.cos(month * 2 * np.pi / 12)

    # F10.7: daily values interpolated in time to every minute (two days either side, so the ends are covered)
    if 'F107' in input_params:
        daily = read_f107(Path(data_files['f107']))
        daily = daily.loc[start - pd.Timedelta(days=2):end + pd.Timedelta(days=2)]
        if daily.empty:
            drivers['F107'] = np.nan
        else:
            minutes = daily.reindex(daily.index.union(grid)).interpolate('time', limit_direction='both')
            drivers['F107'] = minutes.reindex(grid)

    missing_columns = [c for c in input_params if c not in drivers.columns]
    if missing_columns:
        raise ValueError(f'Unknown driver(s) {missing_columns}; known: {OMNI_COLUMNS + SUPERMAG_COLUMNS + ["sin_month", "cos_month", "F107"]}')

    drivers = drivers[list(input_params)].astype(np.float64)
    # float32, as in training (the windows are then built in float64 from these values)
    return fill_short_gaps(drivers, limit=INTERPOLATION_LIMIT).astype(np.float32)


def fill_short_gaps(frame: pd.DataFrame, limit: int = INTERPOLATION_LIMIT) -> pd.DataFrame:
    """
    Linear interpolation, column by column, of the interior runs of NaN that are at most `limit` minutes long.

    Longer runs stay NaN in full. (pandas' interpolate(limit=...) on its own would also fill the first `limit` minutes
    of every longer gap, making a long gap look shorter than it is.)
    """
    filled = frame.copy()
    for column in filled.columns:
        values = filled[column]
        is_missing = values.isna()
        # length of the NaN run each missing value belongs to (each run gets its own group number)
        run_length = is_missing.groupby((~is_missing).cumsum()).transform('sum')
        short_gap = is_missing & (run_length <= limit)
        filled[column] = values.where(~short_gap, values.interpolate(limit_area='inside'))
    return filled


# =====================================================================================================================
# 2. Cutting the 6-hour windows
# =====================================================================================================================

def time_before_t(time_history: int = TIME_HISTORY, recent_history: int = RECENT_HISTORY,
                  block_minutes: int = BLOCK_MINUTES) -> np.ndarray:
    """
    The 'time before t' channel: minutes before t / time_history at the centre of every window step.

    With the defaults: 357, 352, ..., 62 for the sixty 5-minute blocks, then 59, 58, ..., 0 for the last hour, all
    divided by 360. It tells the network how old each step is, since the steps are not evenly spaced.
    """
    n_blocks = (time_history - recent_history) // block_minutes
    block_centres = time_history - 1 - block_minutes * np.arange(n_blocks) - (block_minutes - 1) / 2
    recent_steps = np.arange(recent_history - 1, -1, -1)
    return (np.concatenate([block_centres, recent_steps]) / time_history).astype(np.float32)


def build_windows(values: np.ndarray, end_rows: np.ndarray, time_history: int = TIME_HISTORY,
                  recent_history: int = RECENT_HISTORY, block_minutes: int = BLOCK_MINUTES) -> np.ndarray:
    """
    Cut the 6-hour input windows (unscaled, NaN where missing) out of the 1-minute driver grid.

    Parameters
    ----------
    values : (n_minutes, n_drivers) driver values on a continuous 1-minute grid (from load_drivers), NaN where missing
    end_rows : (n,) row of each window's last minute, i.e. the row of the prediction time t. Every row needs
               time_history - 1 rows before it.

    Returns
    -------
    (n, 120, n_drivers) float32: sixty 5-minute means covering t-359 ... t-60, then sixty 1-minute values t-59 ... t.
    """
    end_rows = np.asarray(end_rows)

    # Running sums of the values (missing counted as 0) and of how many values are present, each with a leading row of
    # zeros, so the sum over rows a ... b-1 is cumulative[b] - cumulative[a]. This makes every 5-minute mean one subtraction.
    present = ~np.isnan(values)
    cumulative_sum = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(np.where(present, values, 0), axis=0)])
    cumulative_count = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(present, axis=0)])

    # The last hour: the 1-minute values t-59 ... t
    recent_rows = end_rows[:, None] + np.arange(-recent_history + 1, 1)[None, :]
    recent = values[recent_rows]

    # The 5 hours before that: block k covers t-359+5k ... t-355+5k
    n_blocks = (time_history - recent_history) // block_minutes
    block_starts = end_rows[:, None] - time_history + 1 + block_minutes * np.arange(n_blocks)[None, :]
    block_ends = block_starts + block_minutes
    block_sum = cumulative_sum[block_ends] - cumulative_sum[block_starts]
    block_count = cumulative_count[block_ends] - cumulative_count[block_starts]
    blocks = np.where(block_count > 0, block_sum / np.maximum(block_count, 1), np.nan)

    return np.concatenate([blocks, recent], axis=1).astype(np.float32)


# =====================================================================================================================
# 3. Scaling
# =====================================================================================================================

@dataclass
class Scaler:
    """
    The per-driver mean and standard deviation of the training inputs (a StandardScaler, stored as plain numbers in
    models/<model>/scaler.json so no particular scikit-learn version is needed).
    """
    input_params: list
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def load(cls, path) -> 'Scaler':
        with open(path) as f:
            d = json.load(f)
        return cls(d['input_params'], np.asarray(d['mean'], np.float32), np.asarray(d['std'], np.float32))

    def save(self, path) -> None:
        with open(path, 'w') as f:
            json.dump({'input_params': list(self.input_params), 'mean': [float(v) for v in self.mean],
                       'std': [float(v) for v in self.std]}, f, indent=1)


def scale_windows(windows: np.ndarray, scaler: Scaler) -> np.ndarray:
    """
    (n, 120, n_drivers) unscaled windows -> (n, 120, n_drivers + 2) network inputs.

    Each driver is standardised with the training statistics, missing values become 0 (the training mean), and the
    missing mask and time-before-t channels are appended, in that order.
    """
    missing = np.isnan(windows)
    scaled = np.where(missing, 0, (windows - scaler.mean) / scaler.std)
    missing_mask = missing.any(axis=-1, keepdims=True).astype(np.float32)
    time_channel = np.broadcast_to(time_before_t().reshape(1, -1, 1), missing_mask.shape)
    return np.concatenate([scaled, missing_mask, time_channel], axis=-1).astype(np.float32)
