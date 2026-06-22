#!/usr/bin/env bash
set -euo pipefail
# ==========================================================================
# RunPod Level 1 + Level 2 — Full evidence-base run
# ==========================================================================
# Usage (on RunPod):
#   RUN_MODE=full bash surgical-run/f-r-PhD-surgical-/runpod/runpod_level1_level2.sh
#
# Expects:
#   /workspace/surgical-runpod-bundle.tar.gz  (repo + SISVSE dataset)
# ==========================================================================

WORK="${WORK:-/workspace/surgical-run}"
RUN_MODE="${RUN_MODE:-full}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-0.001}"
LR_SISVSE="${LR_SISVSE:-0.0005}"
SEED="${SEED:-42}"
ARCH="${ARCH:-deeplabv3}"

echo "======================================================================"
echo "RunPod Level 1 + Level 2 Run"
echo "  Mode:         $RUN_MODE"
echo "  Architecture: $ARCH"
echo "  Epochs:       $EPOCHS"
echo "  Batch size:   $BATCH_SIZE"
echo "  Seed:         $SEED"
echo "======================================================================"

# --- GPU check ---
echo "=== GPU ==="
nvidia-smi || true
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

# --- Unpack bundle ---
if [ ! -d "$WORK/f-r-PhD-surgical-" ]; then
  echo "Unpacking bundle..."
  mkdir -p "$WORK"
  if [ -f /workspace/surgical-runpod-bundle.tar.gz ]; then
    tar -xzf /workspace/surgical-runpod-bundle.tar.gz -C "$WORK"
  else
    echo "ERROR: surgical-runpod-bundle.tar.gz not found" >&2
    exit 1
  fi
fi

cd "$WORK/f-r-PhD-surgical-"
echo "Working directory: $(pwd)"

# --- Install dependencies ---
pip install -r requirements.txt --quiet 2>&1 | tail -3
pip install -e . --quiet 2>&1 | tail -3

# --- Kaggle CholecSeg8k download ---
if [ ! -d "datasets/CholecSeg8k" ]; then
  echo "Downloading CholecSeg8k from Kaggle..."
  pip install kaggle --quiet
  kaggle datasets download -d newslab/cholecseg8k -p datasets/ --unzip
fi

# --- Prepare full dataset ---
if [ ! -d "data/full_dataset/frames" ] || [ "$(ls data/full_dataset/frames/ 2>/dev/null | wc -l)" -lt 100 ]; then
  echo "Preparing full dataset..."
  python scripts/prepare_full_dataset.py \
    --source-dir datasets/CholecSeg8k \
    --output-frame-dir data/full_dataset/frames \
    --output-mask-dir data/full_dataset/masks
fi

FRAME_COUNT=$(ls data/full_dataset/frames/*.png 2>/dev/null | wc -l)
echo "Full dataset: $FRAME_COUNT frames"

# --- Smoke mode adjustments ---
if [ "$RUN_MODE" = "smoke" ]; then
  EPOCHS=2
  echo "SMOKE MODE: epochs=$EPOCHS"
fi

# ======================================================================
# LEVEL 1: Train + per-image eval + overlays + bootstrap CI
# ======================================================================
echo ""
echo "======================================================================"
echo "LEVEL 1: Train $ARCH, evaluate per-image, generate overlays"
echo "======================================================================"

PYTHONPATH=src python scripts/train_and_evaluate_full.py \
  --frame-dir data/full_dataset/frames \
  --mask-dir data/full_dataset/masks \
  --output-dir outputs/level1 \
  --architecture "$ARCH" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --learning-rate "$LR" \
  --seed "$SEED" \
  2>&1 | tee outputs/level1_training.log

echo ""
echo "Level 1 checkpoint:"
ls -lh outputs/level1/model_checkpoint.pth 2>/dev/null || echo "NO CHECKPOINT"

# ======================================================================
# LEVEL 2: SISVSE transfer experiment
# ======================================================================

# Check if SISVSE data is available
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

if [ -n "$SISVSE_ROOT" ] && [ -f "outputs/level1/model_checkpoint.pth" ]; then
  if [ "$RUN_MODE" = "smoke" ]; then
    echo "Preparing mini SISVSE smoke subset..."
    FULL_SISVSE_ROOT="$SISVSE_ROOT"
    SISVSE_ROOT="$WORK/sisvse_smoke/miccai2022_sisvse_dataset"
    rm -rf "$WORK/sisvse_smoke"
    mkdir -p "$SISVSE_ROOT/images" "$SISVSE_ROOT/semantic_masks"
    ln -s "$FULL_SISVSE_ROOT/images/real" "$SISVSE_ROOT/images/real"
    cp "$FULL_SISVSE_ROOT/category.json" "$SISVSE_ROOT/" 2>/dev/null || true
    cp "$FULL_SISVSE_ROOT/info.txt" "$SISVSE_ROOT/" 2>/dev/null || true
    for split in real_train_1 real_train_2 real_val_1 real_val_2 real_val_3; do
      mkdir -p "$SISVSE_ROOT/semantic_masks/$split"
      find "$FULL_SISVSE_ROOT/semantic_masks/$split" -maxdepth 1 -name "*.png" | sort | head -12 | while read -r f; do
        cp "$f" "$SISVSE_ROOT/semantic_masks/$split/"
      done
    done
    echo "Mini SISVSE mask count: $(find "$SISVSE_ROOT/semantic_masks" -type f | wc -l)"
  fi

  echo ""
  echo "======================================================================"
  echo "LEVEL 2: SISVSE transfer experiment"
  echo "  Dataset: $SISVSE_ROOT"
  echo "======================================================================"

  PYTHONPATH=src python scripts/sisvse_transfer.py \
    --sisvse-root "$SISVSE_ROOT" \
    --cholecseg-checkpoint outputs/level1/model_checkpoint.pth \
    --output-dir outputs/level2_transfer \
    --architecture "$ARCH" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LR_SISVSE" \
    --seed "$SEED" \
    2>&1 | tee outputs/level2_transfer.log
else
  echo ""
  echo "======================================================================"
  echo "LEVEL 2: SKIPPED"
  if [ -z "$SISVSE_ROOT" ]; then
    echo "  Reason: SISVSE dataset not found"
    echo "  Searched: $WORK/sisvse/, data/sisvse/, /workspace/sisvse/"
  fi
  if [ ! -f "outputs/level1/model_checkpoint.pth" ]; then
    echo "  Reason: Level 1 checkpoint missing"
  fi
  echo "======================================================================"
fi

# ======================================================================
# Manifest + bundle outputs
# ======================================================================
echo ""
echo "Building run manifest..."
python3 - << 'PY'
import json, subprocess, sys, torch
from pathlib import Path
from datetime import datetime, timezone

manifest = {
    "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
try:
    manifest["run_git_sha"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, timeout=5
    ).strip()
except Exception:
    manifest["run_git_sha"] = None

# Level 1 status
l1_metrics = Path("outputs/level1/metrics.json")
if l1_metrics.exists():
    m = json.loads(l1_metrics.read_text())
    manifest["level1"] = {
        "status": "complete",
        "macro_iou": m.get("macro_iou"),
        "micro_iou": m.get("micro_iou"),
        "n_test_frames": m.get("n_frames"),
        "has_checkpoint": Path("outputs/level1/model_checkpoint.pth").exists(),
        "has_overlays": Path("outputs/level1/overlays").is_dir(),
    }
else:
    manifest["level1"] = {"status": "failed_or_skipped"}

# Level 2 status
l2_comp = Path("outputs/level2_transfer/comparison_table.json")
if l2_comp.exists():
    c = json.loads(l2_comp.read_text())
    manifest["level2"] = {
        "status": "complete",
        "zero_shot_iou": c.get("zero_shot", {}).get("macro_iou"),
        "fine_tuned_iou": c.get("fine_tuned", {}).get("macro_iou"),
        "from_scratch_iou": c.get("from_scratch", {}).get("macro_iou"),
    }
else:
    manifest["level2"] = {"status": "skipped_or_failed"}

Path("outputs/run_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
PY

# Bundle outputs for SCP back
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
echo ""
echo "Bundling outputs..."
tar -czf "$WORK/level1_level2_outputs_${TIMESTAMP}.tar.gz" \
  outputs/level1/ \
  outputs/level2_transfer/ \
  outputs/run_manifest.json \
  outputs/level1_training.log \
  outputs/level2_transfer.log \
  2>/dev/null || true

echo ""
echo "======================================================================"
echo "RUN COMPLETE"
echo "======================================================================"
echo "Output bundle: $WORK/level1_level2_outputs_${TIMESTAMP}.tar.gz"
echo "Use SCP to fetch results."
