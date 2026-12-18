# ACORN v2

ACORN v2 predicts northern-hemisphere field-aligned current density maps (50 MLAT × 24 MLT, µA/m²) from solar wind,
IMF and geomagnetic-index input parameters, as a 24-member ensemble. A longer description of the models is in
[docs/OVERVIEW.md](docs/OVERVIEW.md).

- [Installation](#installation)
- [Quick start](#quick-start)
- [Command line: run_acorn.py](#command-line-run_acornpy)
- [Real time: the Op model from live data](#real-time-the-op-model-from-live-data)
- [Downloaded data instead of data/](#downloaded-data-instead-of-data)
- [SHAP explanations](#shap-explanations)
- [Training from scratch](#training-from-scratch)
- [Python API](#python-api)
  - [ensemble_prediction.ACORNEnsemble](#ensemble_predictionacornensemble)
  - [ensemble_prediction.ACORNPrediction](#ensemble_predictionacornprediction)
  - [ensemble_prediction.load_prediction](#ensemble_predictionload_prediction)
  - [ensemble_prediction.read_timestamps_file](#ensemble_predictionread_timestamps_file)
  - [ensemble_prediction.integrated_current](#ensemble_predictionintegrated_current)
  - [realtime_inputs](#realtime_inputs)
  - [data_downloads](#data_downloads)
  - [shap_explain](#shap_explain)
  - [plotting](#plotting)
  - [data_prep](#data_prep)
  - [model_classes](#model_classes)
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
| `numpy`, `pandas`, `pyarrow` | reading the data files (`.feather`) and building inputs |
| `torch` | running the networks |
| `tqdm` | progress bars |
| `matplotlib` | plots and videos (`--plot`, `--video`, `plotting.py`, the example) |
| `imageio-ffmpeg` | `.mp4` videos. Without it (and without a system ffmpeg), videos are saved as `.gif`. |
| `cdflib`, `supermag-api` | downloading the input parameters instead of using `data/` (`source='api'`) |
| `shap` | SHAP explanations (`shap_explain.py`, the notebook) |

The default `torch` wheel runs on the CPU, which manages a few hundred maps a minute. For an NVIDIA GPU, install the
CUDA build of PyTorch first (https://pytorch.org/get-started/locally/), then `pip install -r requirements.txt`.

Check the installation:

```bash
python run_acorn.py --time "2023-05-06 05:00" --output test.npz
```

---

## Quick start

```python
from ensemble_prediction import ACORNEnsemble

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
| `--start S --end E` | every `--freq` minutes from S to E, both included |
| `--date D` | every `--freq` minutes through one UT day, e.g. `2023-05-06` |
| `--timestamps-file F` | a text/CSV file with one time per line (see [read_timestamps_file](#ensemble_predictionread_timestamps_file)) |
| `--freq` | minutes between the times for `--start/--end` and `--date`; default `2` (AMPERE's cadence) |

Model and output:

| Option | Default | Meaning |
|---|---|---|
| `--output`, `-o` | — | data file, compressed numpy `.npz` (suffix added if missing). At least one of `--output`, `--plot`, `--video` is needed. |
| `--model` | `sci` | `sci` or `op` (see [Important notes](#important-notes)) |
| `--source` | `auto` | where the input parameters come from: `files` (`data/`), `api` (downloaded; see [Downloaded data](#downloaded-data-instead-of-data)), or `auto`: the files if they are present and cover the times, else the downloads |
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
python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10 -o storm.npz
python run_acorn.py --date 2023-05-06 --model op -o may6_op.npz
python run_acorn.py --timestamps-file examples/example_timestamps.txt --save-members -o listed.npz
python run_acorn.py --date 2023-05-06 --noise-floor 0 -o may6_raw.npz
python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10 -o storm.npz \
    --plot storm_plots --video storm.mp4 --fps 12
```

---

## Real time: the Op model from live data

`run_realtime.py` runs the **Op** model on live data from NOAA's Space Weather Prediction Center (SWPC), with no data
files, accounts or keys. It also runs chosen times and time ranges, for either model, from the live data, the data files
or downloads, and can explain the predictions with SHAP. The Sci model can't run on live data: SuperMAG and SYM-H/ASY-H
are published hours to days late.

```bash
python run_realtime.py                                   # the latest maps and the last 3 hours -> realtime_output/
python run_realtime.py --hours 6 --freq 10            # the last 6 hours, one map every 10 minutes
python run_realtime.py --time "2023-05-06 05:00"         # the 3 hours before a chosen time
python run_realtime.py --model sci --start "2023-05-05 18:00" --end "2023-05-06 06:00" --freq 10   # a range
python run_realtime.py --model both --time "2023-05-06 05:00"                                       # Sci and Op together
python run_realtime.py --shap latest --shap-areas overall "R1 Dusk"                                  # with SHAP
```

A prediction takes about 10–15 s on a laptop CPU. On live data the latest predicted time is **40–65 minutes ahead of the
wall clock**: the solar wind measured at L1 now reaches Earth then.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--time` | latest | the last predicted time (UT) |
| `--hours` | `3` | how far back to predict before `--time` (or the latest data) |
| `--start`, `--end` | — | a range instead of `--time`/`--hours`: every `--freq` minutes from `--start` to `--end` |
| `--freq` | `2` | minutes between the predictions |
| `--model` | `op` | `op`, `sci` (chosen times only), or `both`: Sci and Op over the same chosen time or range, each with its own outputs, plus a comparison figure |
| `--source` | `auto` | `live` (Op, roughly the last week), `files` (`data/`), `api` (downloads), or `auto`: the live data if they cover the period, else the files, else the downloads |
| `--f107-source` | `swpc` | live F10.7: `swpc` (SWPC's 30-day product, converted to the adjusted flux) or `drao` (the DRAO flux table). Either falls back to the other. |
| `--store` | `~/.cache/acorn_v2/sw_propagated_store.feather` | local store of the live solar wind (see below) |
| `--store-days` | `7` | days the store keeps |
| `--no-store` | off | use the live product only |
| `--shap` | `none` | `latest` (the last predicted time), `prediction` (the predicted times, every `--shap-freq` minutes), `range` (`--shap-start` to `--shap-end`, every `--shap-freq` minutes) |
| `--shap-areas` | `overall` | areas: `overall` and/or regions such as `"R1 Dusk"` (see [SHAP explanations](#shap-explanations)) |
| `--shap-freq` | `30` | minutes between the SHAP times for `prediction` and `range` |
| `--shap-start`, `--shap-end` | — | the SHAP range for `--shap range`; it can lie outside the predicted times |
| `--output-dir` | `realtime_output` | folder for the outputs |
| `--no-plot` | off | skip the figures |
| `--noise-floor` | `0.1` | as `run_acorn.py`; `0` keeps the raw output |
| `--device` | CUDA if available, else CPU | `cpu`, `cuda` or `mps` |
| `--quiet` | off | only the summary line |

SHAP takes one to two minutes per time and area on a laptop CPU, so space the SHAP times out for long ranges (e.g. 6 hours
every 30 minutes over three areas is about 40 minutes).

### Outputs

Each run writes to `--output-dir`, named by the model and the last predicted time:

| File | Contents |
|---|---|
| `acorn_<model>_<YYYYMMDD_HHMM>.npz` | the predictions in the `run_acorn.py` format, always with the 24 members, plus `integrated_current` (time, member) in MA, `made_at`, `parameter_source` and `f107_source` |
| `acorn_<model>_<YYYYMMDD_HHMM>.png` | the ensemble mean and spread at the last time, and the integrated current through the period with the members' 5–95 % range (and a "now" line on live data) |
| `..._shap.npz` | with `--shap`: the explanations (`explain.save_explanations`) |
| `..._shap.png`, `..._shap_lags.png` | SHAP of one time: the areas side by side, and the lag profiles |
| `..._shap_series.png` | SHAP over several times: the net effect of the largest input parameters through time |
| `acorn_both_<YYYYMMDD_HHMM>.png` | with `--model both`: each model's mean map at the last time (one colour scale) and both integrated currents through the period |

The colour bars of the real-time maps scale to the map shown (its 99.5th percentile of \|j\|, rounded up), so a quiet
map and a storm map both use the full colour range. The integrated current is the mean over members of each member's
total.

### Running it continuously

Schedule it, for example with cron every 10 minutes:

```
*/10 * * * * cd /path/to/ACORN_v2 && python run_realtime.py --hours 1 --quiet >> realtime_inputs.log 2>&1
```

Each run writes new files, so clear `--output-dir` from time to time.

### Where the live data come from

| Input parameter | Source | How it is used |
|---|---|---|
| Vx, B<sub>x</sub>, B<sub>y</sub>, B<sub>z</sub>, density | [SWPC propagated solar wind](https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind.json) (last 7 days, 1-minute) | the active L1 spacecraft's measurements, placed at SWPC's `propagated_time_tag` (the time they reach Earth). As in OMNI, samples arriving in the same minute are averaged and a minute with no arrival is missing. `by`, `bz` are GSM; `vx` is GSE (negative towards Earth). |
| F10.7 | [SWPC 30-day flux](https://services.swpc.noaa.gov/products/10cm-flux-30-day.json), or the [DRAO flux table](https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt) | SWPC gives DRAO's *observed* noon flux; it is converted to the *adjusted* (1 AU) flux the models use by × r², r the Earth–Sun distance in AU (0.967 in early January to 1.034 in early July). Held after the latest value; no future value is used. |
| sin/cos of the month | the time | |

**Local store.** Every fetch is merged into the store: a newer value replaces a stored one, and the last `--store-days`
days are kept. A 6-hour window therefore survives a gap in the feed or a missed run. If SWPC can't be reached, the
stored data are used and a warning is printed.

**Differences from the training inputs.**
- **Propagation:** SWPC's propagation differs from OMNI's by a few minutes, well inside the model's 5-minute input blocks.
- **Spacecraft:** the live data come from whichever L1 spacecraft is active (SOLAR1 at the time of writing). OMNI was
  built from ACE, Wind and DSCOVR.
- **Gaps:** a gap that reaches the latest minute can't be interpolated, because no later value exists yet. It stays
  missing and is flagged in the mask channel. Check `missing_fraction`.

### From Python

```python
from ensemble_prediction import ACORNEnsemble
from realtime_inputs import LiveData, summary
from plotting import realtime_figure

acorn = ACORNEnsemble('op')
live_data = LiveData.from_config(acorn.config)          # sources, store and F10.7 source from config.json 'realtime'
live = live_data.predict_latest(acorn, hours=3)         # or when='2023-05-06 05:00'
print(summary(live))
live.result                                    # an ACORNPrediction (mean, std, members, times, ...)
live.integrated_current                        # (n_times, 24) MA, one value per member
realtime_figure(live).savefig('latest.png')
```

---

## Downloaded data instead of data/

Instead of the data files in `data/`, the input parameters can be downloaded from the public archives for any time they
cover: `source='api'` in `ACORNEnsemble.predict` and `InputPreparer.load_parameters`, `--source api` in `run_acorn.py`, or
`DATA_SOURCE` in the notebook. This works for both models, including times after the data files end.

The OMNI and SuperMAG data files (205 MB and 86 MB) are too large for GitHub, so a copy of the repository does not have them.
The default, `source='auto'` (`--source auto`), uses the data files when they are present and cover the requested times,
and downloads otherwise, so the commands below work either way.

| Input parameters | Source | Notes |
|---|---|---|
| Vx, B<sub>x</sub>, B<sub>y</sub>, B<sub>z</sub>, density, SYM-H, ASY-H | NASA SPDF, OMNI `hro2_1min`, one CDF file per month | Published weeks after the measurements. Read with `cdflib`. |
| SML, SMU (Sci) | the SuperMAG web service, through `supermag-api` | needs a registered SuperMAG user name (supermag.jhuapl.edu): the `SUPERMAG_USER` environment variable, or `supermag_user` in `config.json` `downloads` |
| F10.7 | the DRAO flux table | downloaded again when the cached copy is more than a day old |

```bash
export SUPERMAG_USER=<your SuperMAG user name>       # Sci model only
python run_acorn.py --date 2026-10-01 --model sci --source api --output oct1.npz
```

The downloads are kept in `~/.cache/acorn_v2/downloads` (`cache_folder` in `config.json`). A month of OMNI is downloaded
again when SPDF lists a newer version of it; a month of SuperMAG is downloaded again while it may still change (until a
week after it ends).

From Python, `realtime_inputs.predict_from_source(acorn, end_time, hours=3, source='api')` predicts the `hours` before a chosen
time and returns the same `LivePrediction` as the real-time code, so the same figures and SHAP code work on both.

---

## SHAP explanations

`shap_explain.py` explains a prediction with SHAP: how much each input parameter, at each step of its 6-hour window, raised or
lowered the predicted mean \|j\| over an area of the map, compared with the training climatology. It needs `shap`.

```python
from ensemble_prediction import ACORNEnsemble
from shap_explain import ShapExplainer
from plotting import shap_figure, lag_profile_figure

acorn = ACORNEnsemble('op')
explainer = ShapExplainer(acorn)
parameter_data = acorn.input_preparer.load_parameters('2023-05-05 22:00', '2023-05-06 06:00')
explanations = explainer.explain_areas(parameter_data, '2023-05-06 05:00', ['overall', 'R1 Dusk', 'R1 Dawn'])
shap_figure(explanations).savefig('shap.png')
```

- **What is explained:** the mean \|j\| over an area of the ensemble mean (\|j\| first, so the oppositely signed
  Region 1 and Region 2 currents do not cancel).
- **Areas:** `'overall'`; 12 regions, three latitude rings (R0 80–90°, R1 70–79°, R2 50–69° MLAT) × four MLT sectors
  (Dayside 09–14, Dusk 15–20, Nightside 21–02, Dawn 03–08 h), e.g. `'R1 Dusk'`; or a custom area,
  `{'label': 'Night oval', 'mlat': (60, 75), 'mlt': (21, 3)}`.
- **Background:** 200 input windows from the training record, spread evenly over the deciles of \|Vx\| × \|Bz\|
  (`models/<model>/shap_background.npz`, 0.6–0.8 MB). The values add up to about *prediction − climatology*.
- **Method:** `shap.GradientExplainer`, seeded, so the same call gives the same values. One area takes one to two minutes on
  a laptop CPU.

`acorn_realtime.ipynb` runs a prediction (live Op, or a chosen time for either model from downloaded data) and
explains it, with the figures below.

---

## Training from scratch

`training/` holds the whole training process for both models: downloading and cleaning the input
parameters, reading the AMPERE files, the month split and training sets, training, evaluation, the test-set SHAP analysis
and the evaluation and SHAP figures. See [training/README.md](training/README.md). It needs a GPU; the packages are in
`requirements.txt`.

---

## Python API

### `ensemble_prediction.ACORNEnsemble`

```python
ACORNEnsemble(model='sci', device=None, member_seed=0, config_path=None, verbose=True)
```

Loads the three trained networks of one model and their fixed member noise (3 × 8 = 24 members).

| Parameter | Description |
|---|---|
| `model` | `'sci'` or `'op'` |
| `device` | `'cpu'`, `'cuda'` or `'mps'`; default CUDA if available, else CPU |
| `member_seed` | `0` gives the default 24 members. Any other integer gives a different, equally fixed set. |
| `config_path` | path to `config.json`; default: the one in this folder |

Attributes: `input_params` (input parameter names, in model order), `member_training_seed` (24,), `coverage` (first and
last time of each input parameter in `data/`), `input_preparer` (the model's `data_prep.InputPreparer`).

#### `ACORNEnsemble.predict`

```python
predict(times=None, start=None, end=None, frequency_minutes=2, date=None, timestamps_file=None,
        keep_members=True, batch_size=64, noise_floor=0.1, progress=True, source='auto') -> ACORNPrediction
```

Predicts the maps at the requested times. Give the times in exactly one way:

| Argument | Description |
|---|---|
| `times` | one time or a list of times (strings, `datetime`, `pd.Timestamp`) |
| `start`, `end` | every `frequency_minutes` from `start` to `end`, both included |
| `date` | every `frequency_minutes` through one UT day |
| `timestamps_file` | path to a file with one time per line |
| `frequency_minutes` | minutes between the times for `start/end` and `date` (default 2, AMPERE's cadence) |

Other arguments:

| Argument | Description |
|---|---|
| `keep_members` | keep the 24 members in the result (≈115 kB per time). Set `False` for long runs if you only need mean and spread. |
| `batch_size` | windows per forward pass |
| `noise_floor` | \|j\| below this is set to 0 in `mean` and `members` (default 0.1 µA/m²). `None` keeps the raw output. |
| `progress` | show a progress bar and status messages (default `True`) |
| `source` | `'files'` (the data files in `data/`), `'api'` (downloaded; see [Downloaded data](#downloaded-data-instead-of-data)), or `'auto'` (default): the files if they are present and cover every requested time, else the downloads |

All times are UT, in whole minutes. Times are sorted and duplicates removed. A time whose 6-hour input window falls
outside the data is skipped and listed in `result.skipped`, not raised as an error. A `ValueError` is raised
only if no requested time can be predicted.

#### `ACORNEnsemble.resolve_times` (static)

```python
ACORNEnsemble.resolve_times(times=None, start=None, end=None, frequency_minutes=2, date=None, timestamps_file=None)
    -> pd.DatetimeIndex
```

The time selection `predict` uses, on its own. Use it to check which times a request expands to.

### `ensemble_prediction.ACORNPrediction`

The object returned by `predict`.

| Attribute | Shape | Description |
|---|---|---|
| `times` | (n,) | `DatetimeIndex` of the times predicted |
| `mean` | (n, 50, 24) | ensemble mean, µA/m² (noise floor applied) |
| `std` | (n, 50, 24) | ensemble spread: member standard deviation × √(25/24), from the unfloored members |
| `members` | (n, 24, 50, 24) or `None` | the members (noise floor applied). Members 0–7, 8–15 and 16–23 come from training seeds 4, 8 and 26. |
| `missing_fraction` | (n,) | fraction of the 120 window steps where at least one input parameter was missing |
| `parameter_missing_fraction` | (n, n_parameters) | the same for each input parameter, in `input_params` order |
| `skipped` | dict | `{time: reason}` for requested times not predicted |
| `noise_floor` | float or `None` | the floor applied |
| `model`, `input_params`, `member_training_seed` | | which model and input parameters produced the result |

| Method | Description |
|---|---|
| `save(path)` | writes a compressed `.npz` and returns the path |
| `len(result)` | number of times predicted |

### `ensemble_prediction.load_prediction`

```python
load_prediction(path) -> ACORNPrediction
```

Reads a file written by `save()` (or by `run_acorn.py`) back into an `ACORNPrediction`.

### `ensemble_prediction.read_timestamps_file`

```python
read_timestamps_file(path) -> pd.DatetimeIndex
```

One time per line, first comma-separated column, in any format pandas reads (`2023-05-06 05:00`,
`2023-05-06T05:00:00`, ...). Formats may be mixed. Blank lines and lines starting with `#` are ignored, and a header
line is skipped. See `examples/example_timestamps.txt`.

### `ensemble_prediction.integrated_current`

```python
integrated_current(maps, threshold=0.1) -> np.ndarray
```

Integrated \|j\| over the grid, in MA. `maps` is `(..., 50, 24)` in µA/m², and cells
with \|j\| ≤ `threshold` are left out. Cell areas are in `data/cell_areas.json`: those of
`geospacepy.spherical_geometry.grid_surface_integral`, which the evaluation used, stored so no extra package is needed.
For the ensemble, use `integrated_current(result.members).mean(-1)`, the mean of the members' totals. Integrating the
mean map gives a smaller total, because averaging the members smooths the map.

### `ACORNEnsemble.predict_from_parameters`

```python
predict_from_parameters(parameter_data, times=None, keep_members=True, batch_size=64, noise_floor=0.1, progress=True)
    -> ACORNPrediction
```

`predict` for input parameters you supply instead of the files in `data/`, e.g. live data. `parameter_data` must be a
`DataFrame` on a
continuous 1-minute grid, with the model's `input_params` as columns, NaN where missing, and gaps of up to 10 minutes
already filled (`data_prep.fill_short_gaps`): what `InputPreparer.load_parameters` returns. `times` defaults to every minute
with 6 hours of data before it. Times outside the data are listed in `skipped`. Windows, scaling and members are
exactly those of `predict`.

### `realtime_inputs`

Functions for any period: `predict_period(acorn, start_time=None, end_time=None, hours=3, frequency_minutes=2, source='auto')`
(the latest live data, the `hours` before a chosen time, or a range; returns a `LivePrediction`), and
`parameters_for_period(acorn, start_time, end_time, source='auto')` (the input parameters for a period, from live data,
the files or downloads). `prediction_times(start_time, end_time, frequency_minutes)` gives the times, counted back from `end_time`.

**`LiveData.from_config(config, **overrides)`** sets up the live sources from the `realtime` section of `config.json`
(any argument can be overridden, e.g. `store_file=None` for no store). The constructor, `LiveData(propagated_solar_wind_url,
f107_swpc_url, f107_drao_url, f107_source='swpc', store_file=None, store_days=7, verbose=True)`, takes them one by one.

| Method | Description |
|---|---|
| `predict_latest(acorn, hours=3, frequency_minutes=2, when=None, batch_size=64, noise_floor=0.1)` | fetch the live input parameters and predict; returns a `LivePrediction` with `result`, `integrated_current`, `parameter_data`, `now` and `source` |
| `live_parameters(input_params, interpolation_limit=10)` | the live input parameters, ready for `predict_from_parameters` |
| `fetch_solar_wind()`, `load_solar_wind()` | the SWPC propagated solar wind, without and with the local store |
| `load_f107(minute_grid)`, `fetch_f107_swpc()`, `fetch_f107_drao()` | F10.7 on a 1-minute grid, and the two sources |

Functions: `predict_from_source(acorn, end_time, hours=3, frequency_minutes=2, source='api')` (a chosen time from downloaded data or
the data files, returned as a `LivePrediction`), `summary(live)` (a short description of the latest time),
`earth_sun_distance_au(times)` (for the observed → adjusted F10.7 conversion), `fetch_url(url)`.

### `data_downloads`

**`DataDownloader.from_config(config, **overrides)`** sets up the downloads from the `downloads` section of `config.json`.
The constructor: `DataDownloader(omni_url, f107_url, supermag_user=None, cache_folder='~/.cache/acorn_v2/downloads',
supermag_request_days=3, verbose=True)`. `ACORNEnsemble(...).input_preparer.downloader` is the one predictions use.

| Method | Description |
|---|---|
| `omni(column_names, start_time, end_time)` | 1-minute OMNI `hro2` values, NaN where missing |
| `supermag(column_names, start_time, end_time)` | 1-minute SML and/or SMU |
| `f107_daily()` | daily adjusted F10.7 at 20:00 UT |

### `shap_explain`

**`ShapExplainer(acorn, background=None, number_of_samples=200, random_seed=0)`**; the default background is the model's
`shap_background.npz`.

| Method | Description |
|---|---|
| `explain(parameter_data, time, area='overall', mlat_range=None, mlt_range=None, label=None)` | one `Explanation` |
| `explain_areas(parameter_data, time, areas)` | a list of `Explanation`, one per area |
| `explain_regions(parameter_data, time)` | the 12 regions |
| `explain_times(parameter_data, times, areas)` | several times (a range): `{area label: [Explanation, ...]}` |
| `explain_inputs(network_inputs, unscaled_window, time, area=...)` | from network inputs you already have |

An **`Explanation`** has `label`, `time`, `input_names`, `shap_values` (steps, inputs), `net`, `total`,
`minutes_before_t`, `unscaled_window`, `prediction`, `climatology`, `rows`, `columns`, and the methods `share()`,
`consistency()`, `peak_minutes_before_t()` and `parameter_columns(leave_out=())`. Values are in µA/m².

`save_explanations(file_path, explanations_by_area)` writes explanations of one or more times to a `.npz` file.

Functions: `area_cells(area, mlat_range, mlt_range, label)` gives the rows, columns and label of an area; `REGIONS`
lists the 12 regions.

`plotting.realtime_figure(live)` draws the real-time figure; `plotting.nice_limit(values)` gives its auto-scaled colour
limits.

### `plotting`

Polar maps (mean and spread side by side) and videos, used by `--plot` and `--video`. Every map in one call shares
the same colour scales.
- **Layout:** noon is at the top, midnight at the bottom and dawn on the right, covering the whole grid, 40–90° MLAT.
- **Colours:** red is upward current, blue downward.

| Function | Description |
|---|---|
| `plot_time(result, time_index, file_path, mean_limit=None, spread_limit=None, dpi=120)` | one PNG for one predicted time |
| `plot_all(result, folder, mean_limit=None, spread_limit=None, dpi=120, progress=True)` | one PNG per time in `folder` |
| `make_video(result, file_path, fps=10, mean_limit=None, spread_limit=None, dpi=100, progress=True)` | an `.mp4` or `.gif` through all times. Falls back to `.gif` if no ffmpeg is found. |
| `polar_panel(ax, grid, cmap, vmin, vmax, title='')` | draw one (50, 24) map on a matplotlib polar axis |
| `colour_limits(result, mean_limit=None, spread_limit=None)` | the shared limits: 99.9th percentile of \|mean\| and of the spread over all times |
| `shap_figure(explanations, mean_map=None)` | SHAP areas side by side: the area on the map, the net effect of each input parameter, and when in the window it mattered |
| `lag_profile_figure(explanations, number_of_parameters=3)` | SHAP through the window with the parameter's own value, for the top parameters |
| `model_comparison_figure(predictions_by_model)` | several models over the same period: their last mean maps and integrated currents |
| `shap_time_series_figure(explanations_by_area, number_of_parameters=5)` | SHAP through a time range: the net effect of the largest parameters, one row per area |
| `region_shap_figure(region_explanations)` | one polar panel per input parameter with its net SHAP in each of the 12 regions |
| `outline_area(ax, rows, columns)` | outline an area on a polar map |

```python
from plotting import plot_time, make_video
plot_time(result, 0, 'first.png')
make_video(result, 'storm.mp4', fps=12)
```

### `data_prep`

The input preparation, shared by training and prediction. `predict` uses it for you; use it directly only to inspect
or build inputs yourself.

**`InputPreparer.from_config(config_path, model_name)`** prepares one model's inputs with the settings in `config.json`:
the input parameters, the window layout, the data files and the model's scaler. The constructor,
`InputPreparer(input_params, scaler=None, data_files=None, time_history=360, recent_history=60, block_minutes=5,
interpolation_limit=10)`, takes them one by one.

| Method | Description |
|---|---|
| `load_parameters(start_time, end_time)` | the input parameters on a continuous 1-minute grid from start to end (inclusive), short gaps filled, NaN elsewhere. A `DataFrame` with columns `input_params`. |
| `build_windows(parameter_values, window_end_rows)` | `(n_minutes, n_parameters)` array and the row of each prediction time → `(n, 120, n_parameters)` unscaled windows: sixty 5-minute means (t−359 … t−60 min), then sixty 1-minute values (t−59 … t). |
| `scale_windows(unscaled_windows)` | standardises with the scaler, sets missing values to 0 and appends the missing-mask and time-before-t channels → `(n, 120, n_parameters + 2)`, the network input |
| `inputs_for_times(parameter_data, prediction_times)` | `build_windows` + `scale_windows` for a list of times |

Functions:

| Function | Description |
|---|---|
| `fill_short_gaps(parameter_data, limit=10)` | linear interpolation of interior gaps of at most `limit` minutes, per column. Longer gaps stay NaN in full. |
| `time_before_t(time_history=360, recent_history=60, block_minutes=5)` | the time-before-t channel: minutes before t / time_history at each step's centre, (120,) |
| `read_f107(file_path)` | daily F10.7 from the DRAO `fluxtable.txt` (mean adjusted flux, placed at 20:00 UT) |
| `read_minute_file(file_path, column_names, start_time, end_time, time_column='time')` | some columns of a 1-minute feather file for a time span |
| `Scaler.load(file_path)` / `Scaler.save(file_path)` | per-parameter training mean and std (`models/<model>/scaler.json`) |

Example: the network input for one time, by hand.

```python
import pandas as pd
from data_prep import InputPreparer

preparer = InputPreparer.from_config('config.json', 'sci')
prediction_time = pd.Timestamp('2023-05-06 05:00')
parameter_data = preparer.load_parameters(prediction_time - pd.Timedelta(days=1, hours=7), prediction_time + pd.Timedelta(days=1))
network_inputs = preparer.inputs_for_times(parameter_data, [prediction_time])        # (1, 120, 14)
```

Read about a day either side of the times you need: the gap filling uses the values on both sides of a gap, and
`predict` reads a day either side (see [Important notes](#important-notes)).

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
| `parameter_missing_fraction` | (time, parameter) |

Each file also holds:
- `times` (ISO strings);
- `mlat`, `mlt`;
- `input_params`, `model`;
- `noise_floor` (NaN if none);
- `skipped_times`, `skipped_reasons`.

Reading an output file:

```python
from ensemble_prediction import load_prediction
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

`acorn_realtime.ipynb` runs the same predictions and SHAP as `run_realtime.py`, with the figures inline:
- **Op in real time** (`MODEL = 'op'`, `WHEN = None`): live NOAA SWPC data (run it again for an update);
- **a chosen time or range, Sci, Op or both** (`WHEN = '2023-05-06 05:00'`, optionally `START` for a range,
  `MODEL = 'both'` for both models side by side): input parameters from the live data, `data/` or downloads;
- **SHAP** (`SHAP_MODE`): the latest time, the predicted times, or a range of its own.

It shows the maps, the integrated current, the input parameters through the window, and the SHAP figures and tables.

`examples/example_timestamps.txt` shows the timestamp-file format.

---

## Important notes

**Sci vs Op.**

| Model | Inputs | Use |
|---|---|---|
| `sci` | solar wind and IMF, F10.7, season, and the ground-based SuperMAG SML/SMU and SYM-H/ASY-H indices | science and event studies. The more skilful model. |
| `op` | solar wind, IMF, F10.7 and season only | operational or real-time settings (`run_realtime.py`) |

**Use the members for sharp quantities.** The ensemble mean is smoother than any member or the real current: its
peaks are about 25% weaker than AMPERE's. For peak values, boundary locations or similar, compute the quantity for each
member and average across members, rather than computing it from the mean map.

**Noise floor.** By default |j| < 0.1 µA/m² is set to 0 in `mean` and `members`, matching AMPERE's noise level.
- The mean is taken over the unfloored members, then floored.
- `std` always uses the unfloored members.
- Use `noise_floor=None` (or `--noise-floor 0`) for the raw network output.

**Reproducibility.** The member noise is fixed only at prediction time. During training each step drew fresh random
noise. At prediction time, member k of each trained network always uses the same fixed draw, so:
- the same time always gives the same 24 members, whatever else is requested with it;
- results agree to within floating-point rounding (~10⁻⁵ µA/m²), which depends on the hardware and batch size;
- `member_seed` other than 0 gives a different but equally valid member set.

**Missing data.** Missing values are handled in the same way for training and prediction.
- **Filling:** gaps of up to 10 minutes are interpolated, parameter by parameter; longer gaps are set to the training mean
  and flagged in the mask channel.
- **Check `missing_fraction`:** above about 0.5 the prediction relies mostly on that fill-in.
- **Gaps that end at t:** interpolation uses the first value after the gap, as a read of the whole record does. In true real time no later
  value exists, so such a gap would stay missing instead.

**Don't pre-interpolate the data files.** `data_prep` does the gap filling. Feeding it already-filled OMNI data
gives inputs the models never saw in training.

**Time-before-t channel.** The last input channel is fixed: the age of each window step (minutes before t / 360). It
is part of the trained input and must be supplied, even though it doesn't vary between times.

**Training period and limits.**
- **Training data:** the models were trained on AMPERE 2019–2024, with the test months held out, including the January
  2023, May 2023 and May 2024 storms.
- **Before 2019:** the data go back to 2009, but predictions before 2019 are an extrapolation.
- **Extreme storms:** they are underpredicted in amplitude, though the pattern and total current are captured well.
- **Coverage:** northern hemisphere, 40–89° MLAT, only.

**Data coverage.** The data files run to 2025-06-30 (Sci) and 2025-07-04 (Op) (`data/coverage.json`). Later times are
downloaded with the default `source='auto'`, up to the latest month OMNI has published. With `source='files'`, times
after the files end are skipped. [docs/OVERVIEW.md](docs/OVERVIEW.md#adding-newer-data) gives the formats and sources.

**Data acknowledgements.**

| Data | Acknowledge |
|---|---|
| OMNI | NASA/GSFC SPDF OMNIWeb |
| SuperMAG | the SuperMAG collaborators. Follow SuperMAG's rules of the road; the indices are included only so the model runs. |
| F10.7 | DRAO / NRC Canada |
| Real-time solar wind and F10.7 | NOAA Space Weather Prediction Center |
| AMPERE | JHU/APL. The models were trained on AMPERE observations. |

---

## Package layout

| Path | Contents |
|---|---|
| `run_acorn.py` | command-line tool |
| `run_realtime.py` | command-line tool for the Op model on live data |
| `realtime_inputs.py` | live input parameters from NOAA SWPC (solar wind, F10.7), the local store and predictions (`LiveData`, `predict_from_source`) |
| `data_downloads.py` | downloading OMNI, SuperMAG and F10.7 from the public archives (`DataDownloader`) |
| `shap_explain.py` | SHAP explanations (`ShapExplainer`) |
| `ensemble_prediction.py` | `ACORNEnsemble` (incl. `predict_from_parameters`), `ACORNPrediction`, `load_prediction`, `read_timestamps_file`, `integrated_current` |
| `plotting.py` | polar maps, videos, the real-time figure and the SHAP figures |
| `data_prep.py` | loading the input parameters, gap filling, windows, scaling (`InputPreparer`); the training sets and month split (`TrainingData`) |
| `model_classes.py` | `NoisyTEMD` and the fixed member noise |
| `config.json` | data file paths, download and live-data settings, window settings, model definitions (do not change the window or input settings) |
| `models/{sci,op}/` | `seed4.pt`, `seed8.pt`, `seed26.pt` (weights), `scaler.json` and `shap_background.npz` |
| `data/` | `omni_1min.feather`, `supermag_indices_1min.feather`, `f107_fluxtable.txt`, `coverage.json`, `cell_areas.json` (integrated current) |
| `acorn_realtime.ipynb` | notebook: live Op, or a chosen time for either model, with SHAP |
| `examples/` | `example_usage.py`, `example_timestamps.txt` |
| `tests/` | `pytest` tests (`python -m pytest tests/`) and their reference data |
| `docs/OVERVIEW.md` | descriptive overview of the models and data |
| `import_trained_models.py` | builds `models/` from the training repository (maintainers only) |
| `training/` | the training process from scratch: data, training, evaluation, SHAP and figures ([training/README.md](training/README.md)) |
