#!/usr/bin/env bash
set -euo pipefail
# Build the Level 1 + Level 2 RunPod bundle.
# The archive root intentionally contains:
#   f-r-PhD-surgical-/
#   sisvse/miccai2022_sisvse_dataset/
# so runpod_level1_level2.sh can extract it directly into $WORK.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIR="$(cd "$REPO_ROOT/.." && pwd)"
OUT="${1:-$BASE_DIR/surgical-runpod-bundle-l1l2.tar.gz}"
SISVSE_SRC="${SISVSE_SRC:-/path/to/sisvse/miccai2022_sisvse_dataset}"

if [ ! -d "$SISVSE_SRC/images/real" ]; then
  echo "ERROR: SISVSE source not found: $SISVSE_SRC" >&2
  exit 1
fi

TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/f-r-PhD-surgical-" "$TMP/sisvse/miccai2022_sisvse_dataset"

echo "Copying repo..."
# Keep .git so run_git_sha is captured on the pod. Exclude only large local data dirs
# at the repository root; do NOT exclude src/surgical_segmentation/datasets/.
rsync -a \
  --exclude='/datasets' \
  --exclude='/data' \
  --exclude='__pycache__' \
  --exclude='*.egg-info' \
  --exclude='.coverage' \
  --exclude='/outputs/generated/pmc3752361_demo_08m00s_30s/*.png' \
  "$REPO_ROOT/" "$TMP/f-r-PhD-surgical-/"

echo "Copying SISVSE real data..."
SISVSE_DST="$TMP/sisvse/miccai2022_sisvse_dataset"
cp "$SISVSE_SRC/category.json" "$SISVSE_DST/" 2>/dev/null || true
cp "$SISVSE_SRC/info.txt" "$SISVSE_DST/" 2>/dev/null || true
mkdir -p "$SISVSE_DST/images/real"
cp "$SISVSE_SRC/images/real/"*.jpg "$SISVSE_DST/images/real/"
for split in real_train_1 real_train_2 real_train_3 real_val_1 real_val_2 real_val_3; do
  mkdir -p "$SISVSE_DST/semantic_masks/$split"
  cp "$SISVSE_SRC/semantic_masks/$split/"*.png "$SISVSE_DST/semantic_masks/$split/"
done

echo "Bundle contents:"
du -sh "$TMP/f-r-PhD-surgical-/" "$TMP/sisvse/"

echo "Creating $OUT..."
tar -C "$TMP" -czf "$OUT" f-r-PhD-surgical- sisvse
ls -lh "$OUT"
echo "SHA256: $(sha256sum "$OUT" | awk '{print $1}')"
echo "Files: $(tar -tzf "$OUT" | wc -l)"
