# ACORN v2: overview

(A longer, descriptive introduction to the package. For installation and the function reference see `../README.md`.)

ACORN predicts maps of the high-latitude field-aligned (Birkeland) currents in the northern hemisphere from the solar
wind, the interplanetary magnetic field (IMF) and geomagnetic indices. It is trained on AMPERE observations
(2019–2024), so each prediction is the AMPERE map you would expect at that time.

This folder contains everything needed to run the released **24-member ensemble**:
- the trained weights (three independently trained models × 8 members each);
- the input preparation;
- the input data from 2009 onward.

## Contents

| Path | What it is |
|---|---|
| `downloads.py` | Downloads OMNI, SuperMAG and F10.7 from the public archives, for times or places without the files in `data/` |
| `explain.py` | SHAP explanations of a prediction |
| `acorn_realtime.ipynb` | Notebook: live Op, or a chosen time for either model, with SHAP |
| `run_realtime.py` | The Op model on live NOAA SWPC data (real time; see the README) |
| `realtime.py` | Live input parameters (SWPC propagated solar wind and F10.7), the local store and the predictions (`LiveData`) |
| `run_acorn.py` | **Start here.** Command-line tool: predict for times, ranges, days or a file of timestamps and save to a numpy .npz file |
| `inference.py` | The Python interface (`ACORNEnsemble`), used by `run_acorn.py` |
| `plotting.py` | Polar maps (`--plot`) and videos (`--video`) of the predictions |
| `data_prep.py` | Turns the input parameters into the 6-hour input windows the models read (used for training and prediction) |
| `model_classes.py` | The network (NoisyTEMD) and the fixed member noise that makes the ensemble reproducible |
| `losses.py` | The training loss (for reference / retraining; not needed to run the models) |
| `config.json` | File locations, window settings and the two model definitions |
| `models/sci/`, `models/op/` | Weights of the three trained models (`seed4.pt`, `seed8.pt`, `seed26.pt`) and the input scaler (`scaler.json`) |
| `data/` | Input data: OMNI (`omni_1min.feather`), SuperMAG (`supermag_indices_1min.feather`), F10.7 (`f107_fluxtable.txt`), and `coverage.json` |
| `examples/` | `example_usage.py` (Python interface + plots), `example_timestamps.txt` (file format for a list of times) |
| `import_trained_models.py` | Only for building this package from the training repository |

## Setup

You need Python 3.10 or newer.

```bash
cd ACORN_v2
python -m venv acorn-env
source acorn-env/bin/activate            # Windows: acorn-env\Scripts\activate
pip install -r requirements.txt
```

The default `torch` wheel runs on the CPU, which is fast enough for most uses: a few hundred maps a minute. For an
NVIDIA GPU, install the CUDA build of PyTorch first (https://pytorch.org/get-started/locally/).

## Running the model

### From the command line

```bash
# one time
python run_acorn.py --time "2023-05-06 05:00" --output may6.npz

# several times
python run_acorn.py --time "2023-05-06 05:00" "2023-05-06 12:00" --output two_times.npz

# a range, every 10 minutes (start and end included)
python run_acorn.py --start "2023-05-05 00:00" --end "2023-05-09 00:00" --freq 10min --output storm.npz

# a whole UT day at AMPERE's 2-minute cadence
python run_acorn.py --date 2023-05-06 --output may6_day.npz

# a list of times from a file (one per line), keeping all 24 members
python run_acorn.py --timestamps-file examples/example_timestamps.txt --save-members --output listed.npz
```

Further options:

- `--model op` uses the operational model instead of the default `sci` (see below).
- `--noise-floor` sets |j| below it to zero in the mean and members. The default is 0.1 µA/m², as in our published
  evaluation; `--noise-floor 0` keeps the raw network output.
- `--device cuda` (or `mps`) chooses where the network runs.

Run `python run_acorn.py --help` for the full list.

### From Python

```python
from inference import ACORNEnsemble

acorn = ACORNEnsemble('sci')                                          # or 'op'
result = acorn.predict(times='2023-05-06 05:00')                      # one time
result = acorn.predict(start='2023-05-06', end='2023-05-07', freq='10min')
result = acorn.predict(date='2023-05-06')                             # every 2 minutes through the day
result = acorn.predict(timestamps_file='examples/example_timestamps.txt')

result.times            # the times predicted
result.mean             # (n_times, 50, 24) ensemble mean, µA/m² -- the forecast
result.std              # (n_times, 50, 24) ensemble spread, µA/m² -- its uncertainty
result.members          # (n_times, 24, 50, 24) the individual members
result.missing_fraction # (n_times,) how much of each input window had missing data
result.skipped          # {time: reason} for requested times that could not be predicted
result.save('out.npz')  # read back with inference.load_prediction('out.npz')
```

`examples/example_usage.py` runs through this and plots the mean, spread and two members on polar maps.

## The output

Each map is on AMPERE's grid:

- **Size:** 50 × 24, magnetic latitude by magnetic local time.
- **Rows:** `mlat` = 89, 88, …, 40°, in AACGM-v2 coordinates. Row 0 is the pole.
- **Columns:** `mlt` = 0, 1, …, 23 h.
- **Values:** radial current density in µA/m², positive upward (out of the ionosphere), as AMPERE's j_r. It is given
  at AMPERE's reference altitude: the Iridium orbit, about 780 km.

The output fields are:

- **`mean`, the ensemble mean.** This is the forecast and is the best estimate on average. It is smoother than any
  single member, and than the real current, because the members place sharp features such as the current-sheet edges
  in slightly different places. Peaks in the mean are typically ~25 % weaker than AMPERE's.
- **`members`, the individual members.** Each is a sharp, plausible current pattern. Use them to see the range of
  possible patterns, or to compute any quantity that depends on sharp structure (for example a peak value or a
  boundary location). To summarise such a quantity, compute it for each member and take the mean across members;
  don't compute it from the mean map.
- **`std`, the ensemble spread.** This is the standard deviation of the 24 members, scaled by √(25/24) for the finite
  ensemble. It measures the forecast uncertainty.
- **`missing_fraction`, a quality flag.** It is the fraction of the 6-hour input window in which at least one input
  parameter was missing, and `parameter_missing_fraction` gives the same per parameter. Missing values are
  replaced by the training mean and flagged to the network. Above about 0.5 the prediction relies heavily
  on that fill-in, so treat it with caution.

The same time always gives the same 24 members, whatever else you request alongside it. Results agree to within
floating-point rounding (about 10⁻⁵ µA/m²), which depends on the batch size and the hardware.

## The two models

| | Sci | Op |
|---|---|---|
| Inputs | Solar wind velocity (Vx) and proton density, IMF (Bx, By, Bz), F10.7, season (sin/cos of month), **SuperMAG SML and SMU, SYM-H and ASY-H** | Solar wind velocity and density, IMF, F10.7, season |
| Use | Science, reanalysis, event studies: the more skilful model | Operational / real-time use: needs no ground-based indices |
| Shipped data cover | 2009-01-01 to 2025-06-30 | 2009-01-01 to 2025-07-04 |

Both are 24-member ensembles: three models trained from different random seeds (4, 8, 26) × 8 members each.

## How a prediction is made

For each requested time t:

1. **Input parameters.** The input parameters are read for the 6 hours before t (`data_prep.InputPreparer.load_parameters`), on a 1-minute grid.
   - **Solar wind and IMF** come from OMNI 1-minute data, already time-shifted to the bow shock nose.
   - **F10.7** is the daily value, interpolated to every minute.
   - **SuperMAG SML/SMU** and **SYM-H/ASY-H** are added for the Sci model.
   - **Gaps** of up to 10 minutes are interpolated, parameter by parameter. Longer gaps are left missing; a minute where
     one parameter is missing is not dropped for the others.
2. **Input window.** The 6-hour window is cut (`data_prep.build_windows`) as 120 steps: sixty 5-minute means covering
   t−6 h to t−1 h, then sixty 1-minute values for the last hour. The window is then standardised with the training
   statistics (`data_prep.scale_windows`). Missing values are set to the training mean and flagged in an extra mask
   channel, and a "time before t" channel tells the network how old each step is.
3. **Network.** Each of the three trained networks reads the window with a time encoder (causal dilated
   convolutions) and decodes a 50 × 24 map (`model_classes.NoisyTEMD`). Two small noise inputs make each run a
   different member; each member always uses the same fixed noise, so the results are reproducible. 3 networks × 8
   members give the 24 members, and their mean and spread are returned with them.

The models were trained with a probabilistic loss (`losses.py`) on AMPERE 2-minute maps (10-minute fits) from
2019–2024. The test months were held out from training, including the January 2023, May 2023 and May 2024 storms.

## Limits and caveats

- **Training period.** The models learned from 2019–2024. The input data go back to 2009, so earlier predictions run,
  but they are an extrapolation to other solar-cycle conditions: check them against observations before relying on
  them.
- **Extreme storms are underpredicted.** The ensemble mean underestimates the strongest currents. In the May 2024
  (Gannon) storm, with SYM-H down to −518 nT, it still captures the pattern and the total current well, but local
  peaks are weaker than observed.
- **Northern hemisphere only**, 40–89° MLAT.
- **Shipped data ends in mid-2025** (see `data/coverage.json`). Times outside the data are skipped and listed in
  `result.skipped`.
- **Real-time use** needs a live data feed (for example the NOAA real-time solar wind for the Op model). That is not
  part of this package, but the Op model accepts any source that provides its eight input parameters.

### Adding newer data

The data files are plain 1-minute tables. To predict outside the shipped period, extend them:

- **`data/omni_1min.feather`.** A `time` column plus `Vx`, `BX_GSE`, `BY_GSM`, `BZ_GSM`, `proton_density`, `SYM_H`
  and `ASY_H`, from the OMNI high-resolution 1-minute data at https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/.
  Replace fill values (99999.9 etc.) with NaN, keep Vx negative (anti-sunward) as OMNI gives it, and do **not**
  interpolate the gaps yourself. `data_prep.py` fills gaps of up to 10 minutes and leaves longer
  ones missing; pre-filled gaps would give inputs the models never saw.
- **`data/supermag_indices_1min.feather`.** A `time` column plus `SML` and `SMU`, from https://supermag.jhuapl.edu
  (registration needed).
- **`data/f107_fluxtable.txt`.** The DRAO table, from
  https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt.

Then update the first and last times in `data/coverage.json` to match. Without that update, `inference.py` treats the
old end date as the limit and skips any newer times.

## Data acknowledgements

If you publish results, please acknowledge the data sources:

- **OMNI:** NASA/GSFC's Space Physics Data Facility OMNIWeb service and its OMNI data.
- **SuperMAG:** the SuperMAG collaborators (https://supermag.jhuapl.edu/info/?page=acknowledgement). The SuperMAG
  indices are redistributed here only so the model can run; please follow SuperMAG's rules of the road.
- **F10.7:** the Dominion Radio Astrophysical Observatory (DRAO, NRC Canada).
- **AMPERE:** AMPERE (JHU/APL), whose observations the models were trained on.
