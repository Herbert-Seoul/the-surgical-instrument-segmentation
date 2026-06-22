#!/usr/bin/env bash
set -euo pipefail

# Lean smoke path: build a tiny Level-1 checkpoint locally from pre-seeded smoke data,
# then run a reduced Level-2 SISVSE transfer check. No Kaggle download, no full CV,
# no from-scratch branch.

WORK="${WORK:-/workspace/surgical-run}"
ARCH="${ARCH:-deeplabv3}"
SEED="${SEED:-42}"
L1_EPOCHS="${L1_EPOCHS:-1}"
L2_EPOCHS="${L2_EPOCHS:-1}"
L1_BATCH="${L1_BATCH:-2}"
L2_BATCH="${L2_BATCH:-2}"
MAX_TRAIN_PAIRS="${MAX_TRAIN_PAIRS:-24}"
MAX_VAL_PAIRS="${MAX_VAL_PAIRS:-12}"
MAX_TEST_PAIRS="${MAX_TEST_PAIRS:-24}"
SKIP_FROM_SCRATCH="${SKIP_FROM_SCRATCH:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/level2_transfer_smoke}"

echo "======================================================================"
echo "Lean Level-2 smoke run"
echo "  Architecture: $ARCH"
echo "  L1 epochs:    $L1_EPOCHS"
echo "  L2 epochs:    $L2_EPOCHS"
echo "  Train pairs:  $MAX_TRAIN_PAIRS"
echo "  Val pairs:    $MAX_VAL_PAIRS"
echo "  Test pairs:   $MAX_TEST_PAIRS"
echo "  Output dir:   $OUTPUT_DIR"
echo "======================================================================"

cd "$WORK/f-r-PhD-surgical-"

pip install -r requirements.txt --quiet 2>&1 | tail -3
pip install -e . --quiet 2>&1 | tail -3

if [ ! -d "datasets/CholecSeg8k" ]; then
  echo "ERROR: datasets/CholecSeg8k missing. Seed smoke dataset before running." >&2
  exit 1
fi

python scripts/prepare_full_dataset.py \
  --source-dir datasets/CholecSeg8k \
  --output-frame-dir data/full_dataset/frames \
  --output-mask-dir data/full_dataset/masks

PYTHONPATH=src python scripts/train_and_evaluate_full.py \
  --frame-dir data/full_dataset/frames \
  --mask-dir data/full_dataset/masks \
  --output-dir outputs/level1_smoke \
  --architecture "$ARCH" \
  --epochs "$L1_EPOCHS" \
  --batch-size "$L1_BATCH" \
  --learning-rate 0.001 \
  --seed "$SEED"

SISVSE_ROOT=""
for candidate in \
  "$WORK/sisvse/miccai2022_sisvse_dataset" \
  "$WORK/data/sisvse/miccai2022_sisvse_dataset" \
  "data/sisvse/miccai2022_sisvse_dataset" \
  "/workspace/sisvse/miccai2022_sisvse_dataset"; do
  if [ -d "$candidate/images/real" ]; then
    SISVSE_ROOT="$candidate"
    break
  fi
done

if [ -z "$SISVSE_ROOT" ]; then
  echo "ERROR: SISVSE dataset not found" >&2
  exit 1
fi

PYTHONPATH=src python scripts/sisvse_transfer.py \
  --sisvse-root "$SISVSE_ROOT" \
  --cholecseg-checkpoint outputs/level1_smoke/model_checkpoint.pth \
  --output-dir "$OUTPUT_DIR" \
  --architecture "$ARCH" \
  --epochs "$L2_EPOCHS" \
  --batch-size "$L2_BATCH" \
  --learning-rate 0.0005 \
  --seed "$SEED" \
  --max-train-pairs "$MAX_TRAIN_PAIRS" \
  --max-val-pairs "$MAX_VAL_PAIRS" \
  --max-test-pairs "$MAX_TEST_PAIRS" \
  $(if [ "$SKIP_FROM_SCRATCH" = "1" ]; then printf '%s' '--skip-from-scratch'; fi)

echo "======================================================================"
echo "LEAN SMOKE COMPLETE"
echo "  Level 1 smoke: outputs/level1_smoke"
echo "  Level 2 smoke: $OUTPUT_DIR"
echo "======================================================================"
