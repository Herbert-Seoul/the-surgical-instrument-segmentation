# SISVSE Fine-Tuning Run A (2026-06-20): Results and Limits

> Rewritten on 2026-11-28. The original file was generated from a template that stated
> findings this run does not support: a pretraining benefit over a from-scratch control
> that was never run, faster convergence, and a "quantified domain gap".

This folder also holds the level-1 smoke-test packet (`command.txt`, `config_used.yaml`,
`metrics.json`, `model_checkpoint.pth`) that produced the starting checkpoint for both
SISVSE runs: DeepLabV3 trained for 2 epochs on 6 CholecSeg8k frames, macro IoU 0.006
on 18 test frames.

## Results

| Setup | Macro IoU (SISVSE test) | Macro Dice | N test frames |
|---|---|---|---|
| Zero-shot (starting checkpoint → SISVSE test) | 0.0831 | 0.1450 | 120 |
| Fine-tuned on SISVSE train (240 pairs, 3 epochs) | 0.4880 | 0.6345 | 120 |

## Setup (from `run_a.nohup.log`)

- Starting checkpoint: `outputs/level1_smoke/model_checkpoint.pth` (the smoke-test model above).
- Splits: train = `real_train_1 + real_train_2` (first 240 pairs in sorted order),
  val = `real_val_1` (first 60), test = `real_val_2 + real_val_3` (first 120).
- From-scratch control: not run.
- Image overlap between train and test: not checked at run time.

## What these numbers do and do not show

- They show that the pipeline runs end to end on public robotic-gastrectomy frames.
- They do **not** measure a CholecSeg8k → SISVSE domain gap: the starting model was a smoke test.
- They do **not** show that CholecSeg8k pretraining helps: there is no from-scratch control.
- They may **not** be held-out: if the SISVSE folds follow the usual k-fold layout,
  `real_train_1` contains the images of `real_val_2` and `real_val_3`.

See `../level2_transfer_run_b_2026-06-20/TRANSFER_NOTES.md` for what a transfer result would need.
