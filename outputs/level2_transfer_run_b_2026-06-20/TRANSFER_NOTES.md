# SISVSE Fine-Tuning Run B (2026-06-20): Results and Limits

> Rewritten on 2026-11-28. The original file was generated from a template that stated
> findings this run does not support: a pretraining benefit over a from-scratch control
> that was never run, faster convergence, and a "quantified domain gap".

## Results

| Setup | Macro IoU (SISVSE test) | Macro Dice | N test frames |
|---|---|---|---|
| Zero-shot (starting checkpoint → SISVSE test) | 0.0642 | 0.1148 | 480 |
| Fine-tuned on SISVSE train (1,000 pairs, 5 epochs) | 0.4913 | 0.6260 | 480 |

## Setup (from `command.txt` and `run_b.nohup.log`)

- Starting checkpoint: `outputs/level1_smoke/model_checkpoint.pth`, a smoke-test model
  trained for 2 epochs on 6 CholecSeg8k frames (macro IoU 0.006 on its 18 test frames;
  see `../level2_transfer_run_a_2026-06-20/metrics.json`).
- DeepLabV3-ResNet50, batch size 2, learning rate 0.0005, seed 42.
- Splits: train = `real_train_1 + real_train_2` (first 1,000 pairs in sorted order),
  val = `real_val_1` (first 240), test = `real_val_2 + real_val_3` (first 480).
- From-scratch control: not run (`--skip-from-scratch`).
- Image overlap between train and test: not checked at run time.

## What these numbers do and do not show

- They show that the pipeline runs end to end on public robotic-gastrectomy frames.
- They do **not** measure a CholecSeg8k → SISVSE domain gap: the starting model was not
  trained on CholecSeg8k beyond a smoke test.
- They do **not** show that CholecSeg8k pretraining helps: there is no from-scratch control.
- They may **not** be held-out: if the SISVSE folds follow the usual k-fold layout,
  `real_train_1` contains the images of `real_val_2` and `real_val_3`, and both splits
  take the first N pairs in sorted order, which makes shared images likely.

## What a transfer result would need

1. A CholecSeg8k checkpoint trained with the validated setup (`outputs/runpod_full/`).
2. Disjoint SISVSE splits. `scripts/sisvse_transfer.py` now refuses overlapping splits.
3. The from-scratch control with the same training budget.
