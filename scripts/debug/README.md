# Debug Scripts

One-off scripts used during development for manual inspection and
troubleshooting. They contain hardcoded paths and are **not** part of the
reproducible pipeline.

- `debug_single_frame.py` — Test predictions on a single frame at various thresholds
- `check_generated_masks.py` — Inspect generated mask pixel values
- `check_both_videos.py` — Check instrument detection across generated masks
- `compare_videos.py` — Compare frames between videos to understand domain shift
