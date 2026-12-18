# Training ACORN v2 from scratch

Everything needed to go from the public data archives to trained Sci and Op models, their evaluation and their SHAP
analysis. The settings in `config.json` `training` are the ACORN v2 defaults; change them there for new models.

Install the packages first:

```bash
pip install -r requirements.txt
```

Training and the test-set SHAP analysis need a GPU. Everything training writes goes into `training_data/` (git-ignored).

## The steps

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `prepare_parameters.py` | downloads OMNI (hro2_1min), SuperMAG SML/SMU and the F10.7 table, and turns missing-value codes into NaN | `training_data/parameters/` |
| 2 | `ampere_archive.py build` | reads the AMPERE netCDF files (old and 2025 formats) into memory-mapped stores | `training_data/ampere/<store>/` |
| 3 | `../data_prep.py` (`TrainingData`) | the month split, the samples of each set, the input windows, the scaler and the threshold τ (used by steps 4 and 7) | — |
| 4 | `train.py` | trains each seed, then predicts the test set with fixed member noise | `training_data/runs/<model>/` |
| 5 | `evaluation_scores.py` | scores each seed and the pooled 24-member ensemble | `training_data/runs/<model>/pooled/` |
| 6 | `evaluation_figures.py` | the ACORN v2 evaluation figures and tables | `training_data/runs/figures/` |
| 7 | `test_set_shap.py` | SHAP over the test set, 13 areas, for the |j| run and the signed run | `training_data/runs/<model>/shap[_signed]/` |
| 8 | `shap_figures.py` | the ACORN v2 SHAP figures and their summary numbers | `training_data/runs/figures/` |

`run_pipeline.sh` runs all of them in order for both models (see its header for the settings). Each step continues where
it stopped if interrupted.

```bash
AMPERE_FOLDERS="/data/ampere/2019-2024:training_data/ampere/store_2019_2024 /data/ampere/2025:training_data/ampere/store_2025" \
    nohup bash training/run_pipeline.sh > training_data/logs/pipeline.log 2>&1 &
```

Or one at a time:

```bash
python training/prepare_parameters.py --compare                # 1 (needs SUPERMAG_USER, e.g. in .env)
python training/ampere_archive.py build /data/ampere/2019-2024 training_data/ampere/store_2019_2024   # 2
python training/ampere_archive.py summary
python data_prep.py --model sci                                # 3 (optional): describe the sets, fit the scaler
python training/train.py --model sci                           # 4: seeds 4, 8, 26
python training/train.py --model op
python training/evaluation_scores.py --model sci                        # 5
python training/evaluation_scores.py --model op
python training/evaluation_figures.py                          # 6
python training/test_set_shap.py --model sci                   # 7 (and --signed, and --model op)
python training/shap_figures.py                                # 8 (and --signed)
python training/train.py --model sci --install                 # copy the new models into models/sci/ (asks before replacing)
python training/test_set_shap.py --model sci --background-file --models-from package   # rebuild the SHAP background
```

## The data

**Input parameters.** OMNI from NASA SPDF (the `hro2_1min` product), SuperMAG SML and SMU from the SuperMAG web service
(needs a registered user name: set `SUPERMAG_USER`, for example in a `.env` file, which is git-ignored), and the DRAO
F10.7 flux table. Gaps are not filled here. When windows are built, gaps of up to 10 minutes are filled per parameter
and longer gaps stay missing (the missing-mask channel).

**AMPERE.** The 2-minute northern-hemisphere maps of radial current density on the 50 × 24 grid. AMPERE files come from
JHU/APL (ampere.jhuapl.edu). `ampere_archive.py` reads both file formats:
- the older format (`jPar`, `cLat_deg`, `mlt_hr`);
- the 2025 format (`j_R`, `start_time`).

Records without a fit become missing maps, which are not used. The stores are listed in `config.json`
`training.ampere_stores`.

## How the sets are made (`data_prep.TrainingData`)

- **Month split.** Whole calendar months, so neighbouring maps, which share most of their inputs, never fall in
  different sets.
  - The months listed in `config.json` `training.test_months` are always test months (the three storm months
    2023-01, 2023-05 and 2024-05). Add a month there to keep it out of training.
  - The other months of 2019–2025 are split at random: 10 % to test, then 20 % of the rest to validation.
  - The split is set by `config.json` `training.random_seed` (42); change the seed for another split.
- **Samples.** Every 2-minute AMPERE map in the stores that lies in a month of the split, has no missing values, has its
  whole 6-hour window inside the parameter record, and is not in the first 6 hours of its month. The window of such a
  map would reach into the previous month, which may be in another set.
  - Windows with missing inputs are kept; the mask channel marks them.
  - With AMPERE from 2019-03 and inputs to 2025-07-13: 1,158,012 training, 259,859 validation and 237,659 test maps.
- **Scaler.** The mean and standard deviation of each input parameter over every step of every training window, with
  missing values left out.
- **τ.** The 95th percentile of |AMPERE| over every 10th training map (0.339 µA/m² for the sets above). Above it the CRPS weight of the loss rises.

## How a model is trained (`train.py`)

- **Network.** NoisyTEMD (`model_classes.py`).
- **Loss.** `ensemble_loss.EnsembleLoss`: λ_CRPS × weighted fair CRPS + λ_ES × energy score + λ_amp × AMSE amplitude +
  λ_dec × AMSE decorrelation, in 12 MLT sectors. The weights are in `config.json` `training.loss`.
- **Members.** Each training window is run with 4 members of fresh noise.
- **Epochs.** One full pass is about a million maps, so each pass is shuffled once and cut into 10 chunks. Each chunk is
  one epoch for validation, the learning-rate schedule, early stopping and checkpoints.
- **Optimiser.** Adam at 1e-4. The rate is halved after 3 epochs without improvement. Training stops after 6, or at 50
  epochs, and the weights of the best validation epoch are kept.
- **Seeds.** 4, 8 and 26 are trained separately and pooled: 3 × 8 = 24 members at prediction time.
- **Test predictions.** Member k of a seed always uses the same noise draw (`member_noise_seed(seed)`), so the test
  members are exactly those the package gives.

The training state is saved every epoch; started again, a run continues from where it stopped.

### The loss (`ensemble_loss.py`)

`EnsembleLoss(tau=0.323, lambda_crps=0.771, lambda_energy_score=4.0,
lambda_amse_amplitude=17.0, lambda_amse_decorrelation=3.0, amse_sectors=12, obs_ramp_start=19.0,
obs_ramp_slope=26.7)`. `forward(members (B, M, 50, 24), y (B, 50, 24))` returns the scalar loss, and its four parts if
`return_parts=True`. The loss is the sum of four terms:
- a fair CRPS per cell, weighted by the observed |j|;
- an energy score over each MLT column's latitude profile;
- AMSE amplitude and decorrelation terms in 12 MLT sectors.

## Options for new models

The input parameters of a model are set in `config.json` `models.<model>`:
- `input_params` may include `sin_day_of_year` and `cos_day_of_year` in place of `sin_month` and `cos_month`;
- it may also include `PCN` and `PCS`, read from the `polar_cap` file. There is no download source; convert a file with
  `prepare_parameters.py --polar-cap FILE`;
- `time_before_t_channel: false` leaves out the time-before-t channel.

A new model gets its own entry (name, folder, inputs) in `models`; every script takes it by name, e.g.
`train.py --model sci_pc`. Its training outputs go to `training_data/runs/<name>/`.
