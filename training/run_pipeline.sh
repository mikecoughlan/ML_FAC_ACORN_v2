#!/bin/bash
# =====================================================================================================================
# run_pipeline.sh -- training ACORN v2 from scratch, for the Sci and Op models, from downloading the data to the figures.
#
#   1. parameters   training/prepare_parameters.py   OMNI, SuperMAG and F10.7 -> training_data/parameters/
#   2. ampere       training/ampere_archive.py       AMPERE netCDF files -> memory-mapped stores (AMPERE_FOLDERS below)
#   3. train        training/train.py                3 seeds per model, test-set predictions
#   4. evaluate     training/evaluation_scores.py    scores per seed and pooled
#   5. figures      training/evaluation_figures.py   the evaluation figures and tables
#   6. shap         training/test_set_shap.py        SHAP over the test set (|j| and signed), then shap_figures.py
#
# Every step continues where it stopped (finished seeds and SHAP batches are not redone), so after an interruption simply
# start it again. Each step's output goes to training_data/logs/<step>.log. Run it from the repository folder:
#
#   nohup bash training/run_pipeline.sh > training_data/logs/pipeline.log 2>&1 &
#
# Settings (environment variables):
#   PY=python                     the Python interpreter
#   MODELS="sci op"               the models
#   STEPS="parameters ampere train evaluate figures shap"
#   AMPERE_FOLDERS="netcdf_folder:store_folder ..."   AMPERE netCDF folders and the store each becomes; the stores must be
#                                 the ones listed in config.json training.ampere_stores
#   FIGURE_OPTIONS=""             extra options of evaluation_figures.py, e.g. "--previous FOLDER --mage FOLDER --mage-cache FILE"
#   SHAP_STRIDE=5                 explain every n-th test map
#   SHAP_EXPLAINER_BATCH=16       lower it if the GPU runs out of memory (results are unchanged)
#   e.g. STEPS="evaluate figures" bash training/run_pipeline.sh
# =====================================================================================================================

set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
MODELS=${MODELS:-"sci op"}
STEPS=${STEPS:-"parameters ampere train evaluate figures shap"}
AMPERE_FOLDERS=${AMPERE_FOLDERS:-""}
FIGURE_OPTIONS=${FIGURE_OPTIONS:-""}
SHAP_STRIDE=${SHAP_STRIDE:-5}
SHAP_EXPLAINER_BATCH=${SHAP_EXPLAINER_BATCH:-16}
LOGS=training_data/logs
mkdir -p "$LOGS"

step() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $*"; }

if step parameters; then
	say "input parameters"
	$PY training/prepare_parameters.py --compare > "$LOGS/parameters.log" 2>&1
fi

if step ampere; then
	for PAIR in $AMPERE_FOLDERS; do
		say "AMPERE store ${PAIR#*:} from ${PAIR%%:*}"
		$PY training/ampere_archive.py build "${PAIR%%:*}" "${PAIR#*:}" >> "$LOGS/ampere.log" 2>&1
	done
	$PY training/ampere_archive.py summary >> "$LOGS/ampere.log" 2>&1
fi

if step train; then
	for MODEL in $MODELS; do
		say "training $MODEL"
		$PY training/train.py --model "$MODEL" > "$LOGS/train_$MODEL.log" 2>&1
	done
fi

if step evaluate; then
	for MODEL in $MODELS; do
		say "scoring $MODEL"
		$PY training/evaluation_scores.py --model "$MODEL" > "$LOGS/evaluate_$MODEL.log" 2>&1
	done
fi

if step figures; then
	say "evaluation figures"
	$PY training/evaluation_figures.py --models $MODELS $FIGURE_OPTIONS > "$LOGS/figures.log" 2>&1
fi

if step shap; then
	for MODEL in $MODELS; do
		for SIGNED in "" "--signed"; do
			say "SHAP $MODEL $SIGNED"
			$PY training/test_set_shap.py --model "$MODEL" --stride "$SHAP_STRIDE" --explainer-batch "$SHAP_EXPLAINER_BATCH" $SIGNED \
				>> "$LOGS/shap_$MODEL.log" 2>&1
		done
	done
	$PY training/shap_figures.py --models $MODELS >> "$LOGS/shap_figures.log" 2>&1
	$PY training/shap_figures.py --models $MODELS --signed >> "$LOGS/shap_figures.log" 2>&1
fi

say "done"
