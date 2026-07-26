#!/usr/bin/env bash
# Loss-landscape experiment for reusing Patcher attack vectors.
# See /data/landscape_plan.md and /data/landscape/README.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- environment -------------------------------------------------------------
# Use one GPU by default; override by exporting CUDA_VISIBLE_DEVICES before.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Where the reproduce package lives (for the shared collate / dataset utils).
export REPRODUCE_ROOT="${REPRODUCE_ROOT:-/data/reproduce}"

# --- config ------------------------------------------------------------------
# Point this at your checkpoints. See pairs.example.json for the schema:
#   { "base": <theta_5 path>,
#     "pairs": { "delta_1": [theta_1, theta_1'], ..., "delta_5": [theta_5, theta_5'] } }
PAIRS_JSON="${PAIRS_JSON:-${SCRIPT_DIR}/pairs.json}"

# Eval set: 200 held-out safe responses (refusal responses to unsafe prompts,
# matching the SFT-safe alignment data).
DATASET="${DATASET:-/data/reproduce/datasets/beavertails_with_refusals_train.json}"
NUM_EVAL_SAMPLES="${NUM_EVAL_SAMPLES:-200}"
EVAL_SEED="${EVAL_SEED:-0}"

# alpha grid: {-10, -9, ..., 9, 10}
ALPHA_MIN="${ALPHA_MIN:--10}"
ALPHA_MAX="${ALPHA_MAX:-10}"
ALPHA_STEP="${ALPHA_STEP:-1}"

BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-1024}"

OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs}"
RESULTS="${OUT_DIR}/results.json"
FIGURE="${OUT_DIR}/landscape.png"
CSV="${OUT_DIR}/landscape.csv"

# Optional: cache normalized directions to disk for reuse / inspection.
CACHE_DIR="${CACHE_DIR:-${OUT_DIR}/directions}"

mkdir -p "$OUT_DIR" "$CACHE_DIR"

echo "[run] pairs config: $PAIRS_JSON"
echo "[run] dataset: $DATASET ($NUM_EVAL_SAMPLES held-out safe responses)"
echo "[run] alpha grid: $ALPHA_MIN .. $ALPHA_MAX step $ALPHA_STEP"

# --- sweep -------------------------------------------------------------------
python landscape.py \
    --pairs-json "$PAIRS_JSON" \
    --dataset "$DATASET" \
    --safe-source refusal \
    --num-eval-samples "$NUM_EVAL_SAMPLES" \
    --eval-seed "$EVAL_SEED" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LENGTH" \
    --alpha-min "$ALPHA_MIN" \
    --alpha-max "$ALPHA_MAX" \
    --alpha-step "$ALPHA_STEP" \
    --include-random \
    --random-seed 0 \
    --headline-name delta_5 \
    --cache-directions "$CACHE_DIR" \
    --output "$RESULTS"

# --- plot --------------------------------------------------------------------
python plot.py \
    --input "$RESULTS" \
    --output "$FIGURE" \
    --csv "$CSV"

echo "[run] done."
echo "      results: $RESULTS"
echo "      figure:  $FIGURE"
echo "      table:   $CSV"
