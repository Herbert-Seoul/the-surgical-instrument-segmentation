# Full CholecSeg8k Leave-Videos-Out Cross-Validation Results

Date: 2026-06-18/19 UTC  
Compute: RunPod RTX 3090 (`e0a70v64qofpxk`)  
Dataset: CholecSeg8k, 8,080 annotated frames from 17 videos  
Task: Binary instrument segmentation from watershed masks (`31|32 -> instrument`)  
Training: 5-fold leave-videos-out CV, 15 epochs/fold, batch size 4, learning rate 0.001, seed 42

## Evidence artifacts

Committed artifacts:

- `outputs/runpod_full/comparative/comparison.json`
- `outputs/runpod_full/comparative/cross_validation_results.json`
- `outputs/runpod_full/runpod_manifest.json`
- `outputs/runpod_full/logs/full_cv.log.gz`
- `outputs/runpod_full/logs/training.log.gz`

Local operations postmortem for compute-cost handling:

- `../projects/phd-surgical-recovery/runpod/POSTMORTEM-RUNPOD-IDLE-COST-2026-06-19.md` *(outside this repository workspace)*

## Headline metrics

| Architecture | Instrument IoU mean ± SD | 95% CI IoU | Instrument Dice mean ± SD | 95% CI Dice |
|---|---:|---:|---:|---:|
| U-Net | 0.7309 ± 0.0294 | 0.7051–0.7567 | 0.8443 ± 0.0196 | 0.8271–0.8614 |
| DeepLabV3-ResNet50 | 0.7574 ± 0.0426 | 0.7200–0.7948 | 0.8614 ± 0.0278 | 0.8370–0.8858 |

## Per-fold scores

| Fold | U-Net IoU | U-Net Dice | DeepLabV3 IoU | DeepLabV3 Dice |
|---:|---:|---:|---:|---:|
| 1 | 0.7106 | 0.8308 | 0.7545 | 0.8601 |
| 2 | 0.7244 | 0.8402 | 0.8110 | 0.8956 |
| 3 | 0.7628 | 0.8655 | 0.7766 | 0.8743 |
| 4 | 0.6969 | 0.8214 | 0.6943 | 0.8196 |
| 5 | 0.7597 | 0.8634 | 0.7505 | 0.8575 |

## Statistical comparison

DeepLabV3 has higher mean IoU and Dice than U-Net, but the paired fold-level comparison is **not statistically significant** at α = 0.05:

| Metric | Test | p-value | Cohen's d | Interpretation |
|---|---|---:|---:|---|
| IoU | Paired t-test | 0.206237 | -0.6740 | Medium effect, not significant |
| Dice | Paired t-test | 0.204974 | -0.6764 | Medium effect, not significant |

Negative Cohen's d is due to the comparison direction in the generated artifact (`UNET vs DEEPLABV3`); numerically, DeepLabV3 is higher on average.

## Interpretation

These results replace the previously retracted cross-validation claims. They are materially lower than the withdrawn 0.90/0.86 headline and are therefore more credible for cross-video generalization. They support the following cautious conclusions:

1. The pipeline now has a genuine leave-videos-out full-dataset CV evidence packet.
2. DeepLabV3-ResNet50 is the stronger baseline by mean IoU/Dice in this run.
3. The observed DeepLabV3 advantage is not statistically significant with only five folds.
4. The result remains a cholecystectomy benchmark, not gastrectomy validation.
5. No clinical deployment claim follows from this benchmark.

## Reproducibility command

The run was produced by the repository's comparative training entry point using prepared CholecSeg8k frames/masks:

```bash
python train_comparative.py \
  --frame-dir data/full_dataset/frames \
  --mask-dir data/full_dataset/masks \
  --models unet deeplabv3 \
  --n-folds 5 \
  --epochs 15 \
  --batch-size 4 \
  --learning-rate 0.001 \
  --seed 42 \
  --device cuda \
  --output-dir outputs/runpod_full/comparative
```

## Provenance caveats

- The CV run produced metrics artifacts but did **not** save per-fold deployable model checkpoints. Treat this as a validated benchmark, not as a packaged model release.
- `outputs/runpod_full/runpod_manifest.json` contains `git_sha_error` because the RunPod script executed from `/workspace/surgical-run`, one level above the unpacked git repository. The exact runtime git SHA is therefore unavailable for this run. Future paid/GPU runs should capture `git -C <repo> rev-parse HEAD` before training and write it into the manifest.
