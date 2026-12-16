# ACORN v2

ACORN v2 predicts northern-hemisphere field-aligned current density maps (50 MLAT × 24 MLT, µA/m²) from solar wind,
IMF and geomagnetic-index drivers, as a 24-member ensemble. A longer description of the models is in
[docs/OVERVIEW.md](docs/OVERVIEW.md).

- [Installation](#installation)
- [Quick start](#quick-start)
- [Command line: run_acorn.py](#command-line-run_acornpy)
- [Python API](#python-api)
  - [inference.ACORNEnsemble](#inferenceacornensemble)
  - [inference.ACORNPrediction](#inferenceacornprediction)
  - [inference.load_prediction](#inferenceload_prediction)
  - [inference.read_timestamps_file](#inferenceread_timestamps_file)
  - [plotting](#plotting)
  - [data_prep](#data_prep)
  - [model_classes](#model_classes)
  - [losses](#losses)
- [Output format](#output-format)
- [Examples](#examples)
- [Important notes](#important-notes)
- [Package layout](#package-layout)

---

## Installation

Python 3.10 or newer.

```bash
cd ACORN_v2
python -m venv acorn-env
source acorn-env/bin/activate            # Windows: acorn-env\Scripts\activate
pip install -r requirements.txt
```

| Package | Needed for |
|---|---|
| `numpy`, `pandas`, `pyarrow` | reading the driver files (`.feather`) and building inputs |
| `torch` | running the networks |
| `tqdm` | progress bars |
| `matplotlib` | plots and videos (`--plot`, `--video`, `plotting.py`, the example) |
| `imageio-ffmpeg` | `.mp4` videos. Without it (and without a system ffmpeg), videos are saved as `.gif`. |

The default `torch` wheel runs on the CPU, which manages a few hundred maps a minute. For an NVIDIA GPU, install the
CUDA build of PyTorch first (https://pytorch.org/get-started/locally/), then `pip install -r requirements.txt`.

Check the installation:

```bash
python run_acorn.py --time "2023-05-06 05:00" --output test.npz
```

---

## Quick start

```python
from inference import ACORNEnsemble

acorn = ACORNEnsemble('sci')                       # load the 24-member Sci ensemble
result = acorn.predict(times='2023-05-06 05:00')

result.mean       # (1, 50, 24) ensemble mean, µA/m²
result.std        # (1, 50, 24) ensemble spread, µA/m²
result.members    # (1, 24, 50, 24) the 24 members
result.save('may6.npz')
```

Run the scripts from inside `ACORN_v2/`, or add the folder to `sys.path` (as `examples/example_usage.py` does).

---

## Command line: `run_acorn.py`

```
python run_acorn.py (--time T [T ...] | --start S --end E | --date D | --timestamps-file F)
                    [--output FILE] [--plot FOLDER] [--video FILE] [options]
```

Times (give exactly one):

| Option | Meaning |
|---|---|
| `--time T [T ...]` | one or more times, e.g. `"2023-05-06 05:00"` |
| `--start S --end E` | every `--freq` from S to E, both included |
| `--date D` | every `--freq` through one UT day, e.g. `2023-05-06` |
| `--timestamps-file F` | a text/CSV file with one time per line (see [read_timestamps_file](#inferenceread_timestamps_file)) |
| `--freq` | spacing for `--start/--end` and `--date`; default `2min` (AMPERE's cadence) |

Model and output:

| Option | Default | Meaning |
|---|---|---|
| `--output`, `-o` | — | data file, compressed numpy `.npz` (suffix added if missing). At least one of `--output`, `--plot`, `--video` is needed. |
| `--model` | `sci` | `sci` or `op` (see [Important notes](#important-notes)) |
| `--save-members` | off | also save the 24 members (24× larger files) |
| `--noise-floor` | `0.1` | set \|j\| below this (µA/m²) to 0 in the mean and members; `0` keeps the raw output |
| `--device` | cuda if available, else cpu | `cpu`, `cuda` or `mps` |
| `--batch-size` | `64` | input windows run at once; lower it if memory runs out |
| `--quiet` | off | no progress bars or status messages |

Plots and video:

| Option | Default | Meaning |
|---|---|---|
| `--plot FOLDER` | — | a PNG of the mean and spread for every time, `acorn_<model>_YYYYMMDD_HHMM.png` |
| `--video FILE` | — | an animation through all times, `.mp4` or `.gif` (needs at least 2 times) |
| `--fps` | `10` | video frames (predicted times) per second |
| `--vmax` | 99.9th pct of \|mean\| | colour limit of the mean maps, µA/m² |
| `--dpi` | `120` | resolution of plots and video |

While it runs, the tool prints numbered steps with the elapsed time and shows a progress bar for predicting,
plotting and the video:

```
[1/5] Loading the ACORN sci ensemble   (0 s elapsed)
[2/5] Predicting   (1 s elapsed)
Predicting: 100%|██████████| 49/49 [00:12<00:00,  4.07map/s, done]
[3/5] Saving the predictions   (13 s elapsed)
[4/5] Plotting 49 map(s)   (14 s elapsed)
[5/5] Making the video (49 frames at 8 per second)   (21 s elapsed)
```

Examples:

```bash
python run_acorn.py --time "2023-05-06 05:00" "2023-05-06 12:00" -o two_times.npz
python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10min -o storm.npz
python run_acorn.py --date 2023-05-06 --model op -o may6_op.npz
python run_acorn.py --timestamps-file examples/example_timestamps.txt --save-members -o listed.npz
python run_acorn.py --date 2023-05-06 --noise-floor 0 -o may6_raw.npz
python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10min -o storm.npz \
    --plot storm_plots --video storm.mp4 --fps 12
```

---

## Python API

### `inference.ACORNEnsemble`

```python
ACORNEnsemble(model='sci', device=None, member_seed=0, config_path=None, verbose=True)
```

Loads the three trained networks of one model and their fixed member noise (3 × 8 = 24 members).

| Parameter | Description |
|---|---|
| `model` | `'sci'` or `'op'` |
| `device` | `'cpu'`, `'cuda'` or `'mps'`; default CUDA if available, else CPU |
| `member_seed` | `0` gives the released 24 members. Any other integer gives a different, equally fixed set. |
| `config_path` | path to `config.json`; default: the one in this folder |

Attributes: `input_params` (driver names, in model order), `member_training_seed` (24,), `coverage` (first and last
time of each driver in `data/`).

#### `ACORNEnsemble.predict`

```python
predict(times=None, start=None, end=None, freq='2min', date=None, timestamps_file=None,
        keep_members=True, batch_size=64, noise_floor=0.1, progress=True) -> ACORNPrediction
```

Predicts the maps at the requested times. Give the times in exactly one way:

| Argument | Description |
|---|---|
| `times` | one time or a list of times (strings, `datetime`, `pd.Timestamp`) |
| `start`, `end` | every `freq` from `start` to `end`, both included |
| `date` | every `freq` through one UT day |
| `timestamps_file` | path to a file with one time per line |
| `freq` | spacing for `start/end` and `date` (pandas frequency, e.g. `'2min'`, `'10min'`, `'1h'`) |

Other arguments:

| Argument | Description |
|---|---|
| `keep_members` | keep the 24 members in the result (≈115 kB per time). Set `False` for long runs if you only need mean and spread. |
| `batch_size` | windows per forward pass |
| `noise_floor` | \|j\| below this is set to 0 in `mean` and `members` (default 0.1 µA/m²). `None` keeps the raw output. |
| `progress` | show a progress bar and status messages (default `True`) |

All times are UT, in whole minutes. Times are sorted and duplicates removed. A time whose 6-hour input window falls
outside the driver data is skipped and listed in `result.skipped`, not raised as an error. A `ValueError` is raised
only if no requested time can be predicted.

#### `ACORNEnsemble.resolve_times` (static)

```python
ACORNEnsemble.resolve_times(times=None, start=None, end=None, freq='2min', date=None, timestamps_file=None)
    -> pd.DatetimeIndex
```

The time selection `predict` uses, on its own. Use it to check which times a request expands to.

### `inference.ACORNPrediction`

The object returned by `predict`.

| Attribute | Shape | Description |
|---|---|---|
| `times` | (n,) | `DatetimeIndex` of the times predicted |
| `mean` | (n, 50, 24) | ensemble mean, µA/m² (noise floor applied) |
| `std` | (n, 50, 24) | ensemble spread: member standard deviation × √(25/24), from the unfloored members |
| `members` | (n, 24, 50, 24) or `None` | the members (noise floor applied). Members 0–7, 8–15 and 16–23 come from training seeds 4, 8 and 26. |
| `missing_fraction` | (n,) | fraction of the 120 window steps where at least one driver was missing |
| `driver_missing_fraction` | (n, n_drivers) | the same per driver, in `input_params` order |
| `skipped` | dict | `{time: reason}` for requested times not predicted |
| `noise_floor` | float or `None` | the floor applied |
| `model`, `input_params`, `member_training_seed` | | which model and drivers produced the result |

| Method | Description |
|---|---|
| `save(path)` | writes a compressed `.npz` and returns the path |
| `len(result)` | number of times predicted |

### `inference.load_prediction`

```python
load_prediction(path) -> ACORNPrediction
```

Reads a file written by `save()` (or by `run_acorn.py`) back into an `ACORNPrediction`.

### `inference.read_timestamps_file`

```python
read_timestamps_file(path) -> pd.DatetimeIndex
```

One time per line, first comma-separated column, in any format pandas reads (`2023-05-06 05:00`,
`2023-05-06T05:00:00`, ...). Formats may be mixed. Blank lines and lines starting with `#` are ignored, and a header
line is skipped. See `examples/example_timestamps.txt`.

### `plotting`

Polar maps (mean and spread side by side) and videos, used by `--plot` and `--video`. Every map in one call shares
the same colour scales.
- **Layout:** noon is at the top, midnight at the bottom and dawn on the right, covering 50–90° MLAT.
- **Colours:** red is upward current, blue downward.

| Function | Description |
|---|---|
| `plot_time(result, i, path, vmax=None, spread_max=None, dpi=120)` | one PNG for the i-th predicted time |
| `plot_all(result, folder, vmax=None, spread_max=None, dpi=120, progress=True)` | one PNG per time in `folder` |
| `make_video(result, path, fps=10, vmax=None, spread_max=None, dpi=100, progress=True)` | an `.mp4` or `.gif` through all times. Falls back to `.gif` if no ffmpeg is found. |
| `polar_panel(ax, grid, cmap, vmin, vmax, title='')` | draw one (50, 24) map on a matplotlib polar axis |
| `colour_limits(result, vmax=None, spread_max=None)` | the shared limits: 99.9th percentile of \|mean\| and of the spread over all times |

```python
from plotting import plot_time, make_video
plot_time(result, 0, 'first.png')
make_video(result, 'storm.mp4', fps=12)
```

### `data_prep`

The input preparation, identical to training. `predict` calls these for you; use them directly only to inspect or
build inputs yourself.

| Function | Description |
|---|---|
| `load_drivers(data_files, input_params, start, end)` | Drivers on a continuous 1-minute grid from `start` to `end` (inclusive), short gaps filled, NaN elsewhere. `data_files` is the `config.json` `data_files` dict (paths). Returns a `DataFrame` with columns `input_params`. |
| `fill_short_gaps(frame, limit=10)` | Linear interpolation of interior gaps of at most `limit` minutes, per column. Longer gaps stay NaN in full. |
| `build_windows(values, end_rows)` | `(n_minutes, n_drivers)` array + the row of each prediction time → `(n, 120, n_drivers)` unscaled windows: sixty 5-minute means (t−359 … t−60 min), then sixty 1-minute values (t−59 … t). |
| `scale_windows(windows, scaler)` | Standardises with the training statistics, sets missing to 0 and appends the missing-mask and time-before-t channels → `(n, 120, n_drivers + 2)`, the network input. |
| `time_before_t()` | the time-before-t channel: minutes before t / 360 at each step's centre (120,) |
| `read_f107(path)` | daily F10.7 from the DRAO `fluxtable.txt` (mean adjusted flux, placed at 20:00 UT) |
| `Scaler.load(path)` / `Scaler.save(path)` | per-driver training mean and std (`models/<model>/scaler.json`) |

Example: the network input for one time, by hand.

```python
import json, pandas as pd
from data_prep import Scaler, load_drivers, build_windows, scale_windows

config = json.load(open('config.json'))
params = config['models']['sci']['input_params']
t = pd.Timestamp('2023-05-06 05:00')
drivers = load_drivers({k: v for k, v in config['data_files'].items()}, params,
                       t - pd.Timedelta(hours=7), t + pd.Timedelta(hours=1))
row = drivers.index.get_loc(t)
windows = build_windows(drivers.to_numpy(), [row])                  # (1, 120, 12), NaN = missing
inputs = scale_windows(windows, Scaler.load('models/sci/scaler.json'))  # (1, 120, 14)
```

Read at least an hour past t and a day before it if you need exactly the inputs `predict` builds. Gap filling uses
neighbours on both sides of a gap (see [Important notes](#important-notes)).

### `model_classes`

| Name | Description |
|---|---|
| `NoisyTEMD(**model_config)` | the network: causal dilated-convolution time encoder → map decoder. `forward(x, z=None, eps=None)` maps `(B, 120, F)` → `(B, 50, 24)`. If `z`/`eps` are omitted, fresh random noise is drawn (training behaviour). |
| `member_noise(model, n_members, seed)` | the fixed noise `(z, eps)` of `n_members` members, drawn from a CPU `torch.Generator(seed)` so it is identical on every machine |
| `member_noise_seed(training_seed, member_seed=0)` | the noise seed of one trained model: `1_000_003 * member_seed + training_seed` |
| `run_members(model, x, z, eps)` | all members for a batch in one pass: `(B, 120, F)` → `(B, M, 50, 24)` |

Loading one trained network by hand:

```python
import torch
from model_classes import NoisyTEMD, member_noise, member_noise_seed, run_members

ckpt = torch.load('models/sci/seed4.pt', map_location='cpu', weights_only=True)
net = NoisyTEMD(**ckpt['model_config']); net.load_state_dict(ckpt['state_dict']); net.eval()
z, eps = member_noise(net, 8, member_noise_seed(ckpt['training_seed']))
with torch.no_grad():
    members = run_members(net, torch.tensor(inputs), z, eps)       # (1, 8, 50, 24), unfloored
```

### `losses`

Only needed for retraining. `EnsembleLoss(tau=0.323, lambda_crps=0.771, lambda_energy_score=4.0,
lambda_amse_amplitude=17.0, lambda_amse_decorrelation=3.0, amse_sectors=12, obs_ramp_start=19.0,
obs_ramp_slope=26.7)`. `forward(members (B, M, 50, 24), y (B, 50, 24))` returns the scalar loss, and its four parts if
`return_parts=True`. The loss is the sum of four terms:
- a fair CRPS per cell, weighted by the observed |j|;
- an energy score over each MLT column's latitude profile;
- AMSE amplitude and decorrelation terms in 12 MLT sectors.

---

## Output format

Grid, the same as AMPERE's:

| Axis | Values |
|---|---|
| `mlat` (rows) | 89, 88, …, 40° AACGM-v2 magnetic latitude, northern hemisphere. Row 0 is the pole. |
| `mlt` (columns) | 0, 1, …, 23 h magnetic local time |

Values are radial current density in µA/m², positive upward (out of the ionosphere), the same quantity as AMPERE
`j_r`. They are on AMPERE's reference sphere: the Iridium orbit, about 780 km altitude.

| Array | Dimensions |
|---|---|
| `mean` | (time, mlat, mlt) |
| `std` | (time, mlat, mlt) |
| `members` (only with `--save-members` / `keep_members`) | (time, member, mlat, mlt) |
| `member_training_seed` | (member,) |
| `missing_fraction` | (time,) |
| `driver_missing_fraction` | (time, driver) |

Each file also holds:
- `times` (ISO strings);
- `mlat`, `mlt`;
- `input_params`, `model`;
- `noise_floor` (NaN if none);
- `skipped_times`, `skipped_reasons`.

Reading an output file:

```python
from inference import load_prediction
result = load_prediction('storm.npz')                # an ACORNPrediction, as returned by predict()

import numpy as np
d = dict(np.load('storm.npz'))                       # or a plain dict of arrays
d['mean'][0, 89 - 70]                                # first time, the 70 deg MLAT ring (row = 89 - MLAT)
```

---

## Examples

`examples/example_usage.py` predicts one time and a 6-hour range, saves a `.npz` file, and plots the ensemble mean, the
spread and two members on polar maps (`example_maps.png`):

```bash
python examples/example_usage.py
```

`examples/example_timestamps.txt` shows the timestamp-file format.

---

## Important notes

**Sci vs Op.**

| Model | Inputs | Use |
|---|---|---|
| `sci` | solar wind and IMF, F10.7, season, and the ground-based SuperMAG SML/SMU and SYM-H/ASY-H indices | science and event studies. The more skilful model. |
| `op` | solar wind, IMF, F10.7 and season only | operational or real-time settings |

**Use the members for sharp quantities.** The ensemble mean is smoother than any member or the real current: its
peaks are about 25% weaker than AMPERE's. For peak values, boundary locations or similar, compute the quantity for each
member and average across members, rather than computing it from the mean map.

**Noise floor.** By default |j| < 0.1 µA/m² is set to 0 in `mean` and `members`, matching AMPERE's noise level and the
published evaluation.
- The mean is taken over the unfloored members, then floored.
- `std` always uses the unfloored members.
- Use `noise_floor=None` (or `--noise-floor 0`) for the raw network output.

**Reproducibility.** The member noise is fixed only at prediction time. During training each step drew fresh random
noise. At prediction time, member k of each trained network always uses the same fixed draw, so:
- the same time always gives the same 24 members, whatever else is requested with it;
- results agree to within floating-point rounding (~10⁻⁵ µA/m²), which depends on the hardware and batch size;
- `member_seed` other than 0 gives a different but equally valid member set.

**Missing data.** Missing driver values are handled exactly as in training.
- **Filling:** gaps of up to 10 minutes are interpolated, driver by driver; longer gaps are set to the training mean
  and flagged in the mask channel.
- **Check `missing_fraction`:** above about 0.5 the prediction relies mostly on that fill-in.
- **Gaps that end at t:** interpolation uses the first value after the gap, as in training. In true real time no later
  value exists, so such a gap would stay missing instead.

**Don't pre-interpolate the driver files.** `data_prep` does the gap filling. Feeding it already-filled OMNI data
gives inputs the models never saw in training.

**Time-before-t channel.** The last input channel is fixed: the age of each window step (minutes before t / 360). It
is part of the trained input and must be supplied, even though it doesn't vary between times.

**Training period and limits.**
- **Training data:** the models were trained on AMPERE 2019–2024, with the test months held out, including the January
  2023, May 2023 and May 2024 storms.
- **Before 2019:** the drivers go back to 2009, but predictions before 2019 are an extrapolation.
- **Extreme storms:** they are underpredicted in amplitude, though the pattern and total current are captured well.
- **Coverage:** northern hemisphere, 40–89° MLAT, only.

**Data coverage.** The shipped drivers run to 2025-06-30 (Sci) and 2025-07-04 (Op). To go further, extend the files in
`data/` and update `data/coverage.json`. Without that update, `predict` treats the old end date as the limit and skips
any newer times. [docs/OVERVIEW.md](docs/OVERVIEW.md#adding-newer-driver-data) gives the formats and sources.

**Data acknowledgements.**

| Data | Acknowledge |
|---|---|
| OMNI | NASA/GSFC SPDF OMNIWeb |
| SuperMAG | the SuperMAG collaborators. Follow SuperMAG's rules of the road; the indices are included only so the model runs. |
| F10.7 | DRAO / NRC Canada |
| AMPERE | JHU/APL. The models were trained on AMPERE observations. |

---

## Package layout

| Path | Contents |
|---|---|
| `run_acorn.py` | command-line tool |
| `inference.py` | `ACORNEnsemble`, `ACORNPrediction`, `load_prediction`, `read_timestamps_file` |
| `plotting.py` | polar maps and videos |
| `data_prep.py` | driver loading, gap filling, windows, scaling |
| `model_classes.py` | `NoisyTEMD` and the fixed member noise |
| `losses.py` | the training loss (reference only) |
| `config.json` | data file paths, window settings, model definitions (do not change the window or input settings) |
| `models/{sci,op}/` | `seed4.pt`, `seed8.pt`, `seed26.pt` (weights) and `scaler.json` |
| `data/` | `omni_1min.feather`, `supermag_indices_1min.feather`, `f107_fluxtable.txt`, `coverage.json` |
| `examples/` | `example_usage.py`, `example_timestamps.txt` |
| `docs/OVERVIEW.md` | descriptive overview of the models and data |
| `import_trained_models.py` | builds `models/` from the training repository (maintainers only) |
