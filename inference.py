"""
inference.py
============

Run the ACORN v2 ensemble (3 trained models x 8 members = 24 members) for any set of times.

Quick start
-----------
    from inference import ACORNEnsemble

    acorn = ACORNEnsemble('sci')                                    # or 'op' (no ground-based indices)
    result = acorn.predict(times='2023-05-06 05:00')                # one time
    result = acorn.predict(start='2023-05-06', end='2023-05-07', freq='10min')   # a range
    result = acorn.predict(date='2023-05-06', freq='2min')          # a whole day
    result = acorn.predict(timestamps_file='my_times.txt')          # times listed in a file

    result.mean          # (n_times, 50, 24) ensemble-mean current density, uA/m^2 -- the forecast
    result.std           # (n_times, 50, 24) ensemble spread -- its uncertainty
    result.members       # (n_times, 24, 50, 24) the individual members
    result.times         # the times actually predicted
    result.save('out.npz')                # load_prediction('out.npz') reads it back

or from the command line: python run_acorn.py --help

How a prediction is made
------------------------
For every requested time t:
  1. The drivers are read from data/ for the 6 hours before t (data_prep.load_drivers): solar wind and IMF from OMNI,
     F10.7, and for the Sci model the SuperMAG and SYM-H/ASY-H indices. Gaps of up to 10 minutes are interpolated;
     longer gaps are left missing.
  2. The 6-hour window ending at t is cut (data_prep.build_windows) and standardised with the training statistics,
     with missing values set to the training mean and flagged in a mask channel (data_prep.scale_windows).
  3. Each of the three trained models runs its 8 members, each member with its own fixed noise draw
     (model_classes.member_noise), giving 24 maps. Their mean and spread are returned with them.
  4. The noise floor: |j| < 0.1 uA/m^2 (AMPERE's noise level) is set to 0 in the mean and the members, as in the
     published evaluation. predict(noise_floor=None) keeps the raw network output.

The same time always gives the same 24 members, whatever else is requested with it.

Output grid: 50 x 24, row 0 = 89 deg MLAT ... row 49 = 40 deg MLAT (AACGM-v2, northern hemisphere), column m = MLT m.
Values: radial current density in uA/m^2, positive upward (out of the ionosphere), on AMPERE's grid (the Iridium
altitude, ~780 km), i.e. directly comparable with AMPERE j_r maps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

try:
    from tqdm.auto import tqdm
except ImportError:                              # progress bars are optional
    tqdm = None

from data_prep import Scaler, build_windows, load_drivers, scale_windows
from model_classes import NoisyTEMD, member_noise, member_noise_seed, run_members

PACKAGE_DIR = Path(__file__).resolve().parent
MLAT = np.arange(89, 39, -1)                    # row 0 = 89 deg ... row 49 = 40 deg
MLT = np.arange(24)                              # column m = MLT m
NOISE_FLOOR = 0.1                                # uA/m^2: default floor, |j| below it is set to 0 (AMPERE's noise level)

# Times are processed in groups: one read of the driver files per group. A new group starts after a gap of more than
# GROUP_GAP between requested times, or when a group would span more than GROUP_SPAN (keeps memory small).
GROUP_GAP = pd.Timedelta(hours=12)
GROUP_SPAN = pd.Timedelta(days=31)
# Extra driver data read before and after each group, so the 10-minute gap filling sees the same neighbours as in
# training (which filled gaps over the whole record). Note the 'after': a gap of up to 10 minutes ending at or just
# before t is interpolated using the first value after it, exactly as during training. That reproduces the training
# inputs exactly; in a true real-time setting no later value exists, and such a gap stays missing (and flagged) instead.
READ_MARGIN = pd.Timedelta(days=1)


# =====================================================================================================================
# The result of a prediction
# =====================================================================================================================

@dataclass
class ACORNPrediction:
    """
    The output of ACORNEnsemble.predict().

    Attributes
    ----------
    times : DatetimeIndex (n,) -- the times predicted (requested times that could not be predicted are listed in skipped)
    mean : (n, 50, 24) ensemble mean, uA/m^2 -- the forecast
    std : (n, 50, 24) ensemble spread (standard deviation of the 24 members, with the (M+1)/M finite-ensemble factor),
          uA/m^2 -- the forecast uncertainty
    members : (n, 24, 50, 24) the members, or None if not kept. Members 0-7 come from the first trained model,
              8-15 from the second, 16-23 from the third (see member_training_seed).
    missing_fraction : (n,) fraction of the 120 window steps where at least one driver was missing (a quality flag;
                       above ~0.5 the prediction leans heavily on the training mean)
    driver_missing_fraction : (n, n_drivers) the same per driver
    skipped : {time: reason} for requested times that were not predicted
    model : 'sci' or 'op'; input_params : the drivers used; member_training_seed : (24,) training seed of each member
    noise_floor : the floor applied to mean and members (uA/m^2), or None if the raw output was kept. The spread (std)
                  is always computed from the unfloored members.
    """
    times: pd.DatetimeIndex
    mean: np.ndarray
    std: np.ndarray
    members: Optional[np.ndarray]
    missing_fraction: np.ndarray
    driver_missing_fraction: np.ndarray
    model: str
    input_params: list
    member_training_seed: np.ndarray
    skipped: dict = field(default_factory=dict)
    noise_floor: Optional[float] = NOISE_FLOOR

    def __len__(self):
        return len(self.times)

    def save(self, path) -> Path:
        """
        Save to a compressed numpy archive (.npz; the suffix is added if missing). Returns the path written.

        Arrays: times (ISO strings), mean, std, members (if kept), missing_fraction, driver_missing_fraction, mlat, mlt,
        input_params, member_training_seed, model, noise_floor (NaN if none), skipped_times, skipped_reasons.
        Read it back with load_prediction(path), or as a plain dict with dict(np.load(path)).
        """
        path = Path(path)
        if path.suffix != '.npz':
            path = path.with_name(path.name + '.npz')
        arrays = {'times': self.times.values.astype('datetime64[s]').astype(str), 'mean': self.mean, 'std': self.std,
                  'missing_fraction': self.missing_fraction, 'driver_missing_fraction': self.driver_missing_fraction,
                  'mlat': MLAT, 'mlt': MLT, 'input_params': np.array(self.input_params),
                  'member_training_seed': self.member_training_seed, 'model': np.array(self.model),
                  'noise_floor': np.nan if self.noise_floor is None else self.noise_floor,
                  'skipped_times': np.array([str(t) for t in self.skipped], dtype=str),
                  'skipped_reasons': np.array(list(self.skipped.values()), dtype=str)}
        if self.members is not None:
            arrays['members'] = self.members
        np.savez_compressed(path, **arrays)
        return path


def load_prediction(path) -> ACORNPrediction:
    """Read a file written by ACORNPrediction.save() back into an ACORNPrediction."""
    with np.load(path, allow_pickle=False) as d:
        floor = float(d['noise_floor'])
        return ACORNPrediction(
            times=pd.DatetimeIndex(pd.to_datetime(d['times'])), mean=d['mean'], std=d['std'],
            members=d['members'] if 'members' in d.files else None,
            missing_fraction=d['missing_fraction'], driver_missing_fraction=d['driver_missing_fraction'],
            model=str(d['model']), input_params=[str(p) for p in d['input_params']],
            member_training_seed=d['member_training_seed'],
            skipped=dict(zip(pd.to_datetime(d['skipped_times']), [str(r) for r in d['skipped_reasons']])),
            noise_floor=None if np.isnan(floor) else floor)


# =====================================================================================================================
# The ensemble
# =====================================================================================================================

class ACORNEnsemble:
    """
    The pooled ACORN v2 ensemble of one model ('sci' or 'op').

    Parameters
    ----------
    model : 'sci' (needs SuperMAG and SYM-H/ASY-H; the more skilful) or 'op' (solar wind, IMF, F10.7 only)
    device : 'cpu', 'cuda' or 'mps'; default: CUDA if available, else CPU
    member_seed : 0 (default) gives the released set of 24 members; any other integer gives a different but equally
                  fixed set
    config_path : path to config.json (default: the one next to this file)
    verbose : print a line describing the loaded ensemble
    """

    def __init__(self, model: str = 'sci', device: Optional[str] = None, member_seed: int = 0,
                 config_path: Optional[str] = None, verbose: bool = True):
        config_path = Path(config_path) if config_path else PACKAGE_DIR / 'config.json'
        self.config = json.loads(config_path.read_text())
        if model not in self.config['models']:
            raise ValueError(f"model must be one of {list(self.config['models'])}, not {model!r}")
        self.model_name = model
        self.settings = self.config['models'][model]
        self.input_params = list(self.settings['input_params'])
        self.data_files = {k: (config_path.parent / v) for k, v in self.config['data_files'].items()}
        self.time_history = self.config['window']['time_history_minutes']
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        folder = config_path.parent / self.settings['folder']

        # ---- the training statistics the inputs are standardised with ----
        self.scaler = Scaler.load(folder / 'scaler.json')
        if list(self.scaler.input_params) != self.input_params:
            raise ValueError(f'{folder / "scaler.json"} is for {self.scaler.input_params}, not {self.input_params}')

        # ---- the three trained models and each one's fixed member noise ----
        self.models, self.noise, seeds = [], [], []
        n_members = self.settings['members_per_seed']
        for seed in self.settings['training_seeds']:
            path = folder / f'seed{seed}.pt'
            if not path.exists():
                raise FileNotFoundError(f'{path} is missing. The model weights go in {folder} (see README.md).')
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if list(checkpoint['input_params']) != self.input_params:
                raise ValueError(f'{path} was trained on {checkpoint["input_params"]}, not {self.input_params}')
            network = NoisyTEMD(**checkpoint['model_config'])
            network.load_state_dict(checkpoint['state_dict'])
            self.models.append(network.to(self.device).eval())
            self.noise.append(member_noise(network, n_members, member_noise_seed(checkpoint['training_seed'], member_seed)))
            seeds.append(int(checkpoint['training_seed']))
        self.member_training_seed = np.repeat(seeds, n_members)

        # ---- where the driver files have data (written when the package was built), to refuse impossible times ----
        coverage_file = PACKAGE_DIR / 'data' / 'coverage.json'
        self.coverage = json.loads(coverage_file.read_text()) if coverage_file.exists() else {}

        if verbose:
            print(f'ACORN {model} v2: {len(self.models)} trained models x {n_members} members = {len(self.member_training_seed)} '
              f'members on {self.device}; drivers {self.input_params}')

    # -----------------------------------------------------------------------------------------------------------------
    # Which times
    # -----------------------------------------------------------------------------------------------------------------

    @staticmethod
    def resolve_times(times=None, start=None, end=None, freq: str = '2min', date=None, timestamps_file=None) -> pd.DatetimeIndex:
        """
        The requested times as a sorted DatetimeIndex, from exactly one of:
            times            one time or a list of times (strings, datetimes, ...)
            start + end      every `freq` from start to end, both included
            date             every `freq` through one UT day
            timestamps_file  a text/CSV file with one time per line (first column; lines starting with # are ignored)
        Times are in UT; seconds are not allowed (the drivers are 1-minute values).
        """
        given = [times is not None, start is not None or end is not None, date is not None, timestamps_file is not None]
        if sum(given) != 1:
            raise ValueError('Give exactly one of: times, start + end, date, timestamps_file.')
        if times is not None:
            index = pd.DatetimeIndex(pd.to_datetime([times] if isinstance(times, (str, pd.Timestamp)) else list(times)))
        elif date is not None:
            day = pd.Timestamp(date).normalize()
            index = pd.date_range(day, day + pd.Timedelta(days=1) - pd.Timedelta(minutes=1), freq=freq)
        elif timestamps_file is not None:
            index = read_timestamps_file(timestamps_file)
        else:
            if start is None or end is None:
                raise ValueError('start and end must be given together.')
            index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq)
        index = index.tz_convert('UTC').tz_localize(None) if index.tz is not None else index
        if (index != index.floor('min')).any():
            raise ValueError('Times must be whole minutes (the drivers are 1-minute values).')
        return index.sort_values().unique()

    def _outside_coverage(self, times: pd.DatetimeIndex) -> dict:
        """{time: reason} for times whose 6-hour window is not fully inside the span of every driver file."""
        reasons = {}
        for driver in self.input_params:
            span = self.coverage.get(driver)
            if not span:
                continue
            first, last = pd.Timestamp(span[0]), pd.Timestamp(span[1])
            too_early = times - pd.Timedelta(minutes=self.time_history - 1) < first
            too_late = times > last
            for t in times[too_early | too_late]:
                reasons.setdefault(t, f'{driver} data cover {first} to {last} only (the 6 h before each time are needed)')
        return reasons

    # -----------------------------------------------------------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------------------------------------------------------

    def predict(self, times=None, start=None, end=None, freq: str = '2min', date=None, timestamps_file=None,
                keep_members: bool = True, batch_size: int = 64,
                noise_floor: Optional[float] = NOISE_FLOOR, progress: bool = True) -> ACORNPrediction:
        """
        Predict the current-density maps at the requested times (see resolve_times for the ways to give them).

        keep_members: keep all 24 member maps (needs 24 x 4.8 kB per time; turn off for very long runs)
        batch_size: input windows run together (each with all 24 members); lower it if you run out of memory
        noise_floor: |j| below this (uA/m^2) is set to 0 in the mean and the members (default 0.1, AMPERE's noise
                     level, as in the published evaluation). None keeps the raw network output. The mean is taken
                     over the unfloored members and then floored; the spread uses the unfloored members.
        progress: show a progress bar (needs tqdm) and status messages
        """
        requested = self.resolve_times(times, start, end, freq, date, timestamps_file)
        skipped = self._outside_coverage(requested)
        wanted = requested[~requested.isin(list(skipped))]
        if skipped:
            print(f'{len(skipped)} of {len(requested)} time(s) are outside the driver data and are skipped, e.g. '
                  f'{next(iter(skipped))}: {next(iter(skipped.values()))}')
        if len(wanted) == 0:
            raise ValueError('None of the requested times can be predicted with the driver data in data/.')

        means, stds, members, missing, driver_missing = [], [], [], [], []
        groups = _group_times(wanted)
        if progress:
            print(f'Predicting {len(wanted)} time(s) from {wanted[0]} to {wanted[-1]} '
                  f'({len(groups)} block(s) of driver data, {len(self.member_training_seed)} members each)')
        bar = tqdm(total=len(wanted), desc='Predicting', unit='map') if progress and tqdm is not None else None
        for g, group in enumerate(groups):
            # read the drivers once for the whole group (plus the 6-hour history and a margin for the gap filling)
            status = f'block {g + 1}/{len(groups)}: reading drivers {group[0]:%Y-%m-%d}'
            if bar is not None:
                bar.set_postfix_str(status)
            elif progress:
                print('  ' + status)
            read_start = group[0] - pd.Timedelta(minutes=self.time_history - 1) - READ_MARGIN
            drivers = load_drivers(self.data_files, self.input_params, read_start, group[-1] + READ_MARGIN)
            if bar is not None:
                bar.set_postfix_str(f'block {g + 1}/{len(groups)}: running networks')
            end_rows = ((group - drivers.index[0]) // pd.Timedelta(minutes=1)).to_numpy()
            values = drivers.to_numpy(np.float64)

            for b in range(0, len(group), batch_size):
                windows = build_windows(values, end_rows[b:b + batch_size])                # (n, 120, n_drivers), NaN = missing
                inputs = scale_windows(windows, self.scaler)                                # (n, 120, n_drivers + 2)
                pooled = self._run(inputs)                                                  # (n, 24, 50, 24)
                n = pooled.shape[1]
                means.append(_floor(pooled.mean(1), noise_floor))
                stds.append(np.sqrt(pooled.var(1, ddof=1) * (n + 1) / n))
                if keep_members:
                    members.append(_floor(pooled, noise_floor))
                missing.append(inputs[:, :, -2].mean(1))
                driver_missing.append(np.isnan(windows).mean(1))
                if bar is not None:
                    bar.update(len(windows))
        if bar is not None:
            bar.set_postfix_str('done')
            bar.close()

        result = ACORNPrediction(
            times=wanted, mean=np.concatenate(means), std=np.concatenate(stds),
            members=np.concatenate(members) if keep_members else None,
            missing_fraction=np.concatenate(missing), driver_missing_fraction=np.concatenate(driver_missing),
            model=self.model_name, input_params=self.input_params, member_training_seed=self.member_training_seed,
            skipped=skipped, noise_floor=noise_floor)
        heavy = int((result.missing_fraction > 0.5).sum())
        if progress:
            print(f'Predicted {len(result)} time(s) from {wanted[0]} to {wanted[-1]}'
                    + (f'; {heavy} with more than half of the input window missing (see missing_fraction)' if heavy else ''))
        return result

    def _run(self, inputs: np.ndarray) -> np.ndarray:
        """(n, 120, F) scaled windows -> (n, 24, 50, 24) members of all three models, pooled."""
        x = torch.tensor(inputs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            pooled = [run_members(model, x, z, eps) for model, (z, eps) in zip(self.models, self.noise)]
        return torch.cat(pooled, 1).cpu().numpy().astype(np.float32)


# =====================================================================================================================
# Helpers
# =====================================================================================================================

def read_timestamps_file(path) -> pd.DatetimeIndex:
    """
    Times from a text or CSV file: one per line, in the first column, in any format pandas can read
    (e.g. 2023-05-06 05:00 or 2023-05-06T05:00:00). Blank lines and lines starting with # are ignored, and a header
    line that is not a time is skipped.
    """
    lines = [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    first_column = [l.split(',')[0].strip() for l in lines]
    parsed = pd.to_datetime(pd.Series(first_column), errors='coerce', format='mixed')     # lines may use different formats
    if parsed.isna().any():
        bad = [first_column[i] for i in np.where(parsed.isna())[0]]
        if len(bad) == 1 and parsed.isna().iloc[0]:          # a header line
            parsed = parsed.iloc[1:]
        else:
            raise ValueError(f'Could not read these lines of {path} as times: {bad[:5]}')
    return pd.DatetimeIndex(parsed)


def _floor(maps: np.ndarray, noise_floor: Optional[float]) -> np.ndarray:
    """|j| < noise_floor set to 0 (unchanged if noise_floor is None)."""
    if noise_floor is None:
        return maps
    return np.where(np.abs(maps) < noise_floor, 0, maps).astype(np.float32)


def _group_times(times: pd.DatetimeIndex):
    """Split sorted times into groups that are read from the driver files together (see GROUP_GAP, GROUP_SPAN)."""
    groups, current = [], [times[0]]
    for t in times[1:]:
        if t - current[-1] > GROUP_GAP or t - current[0] > GROUP_SPAN:
            groups.append(pd.DatetimeIndex(current))
            current = []
        current.append(t)
    groups.append(pd.DatetimeIndex(current))
    return groups
