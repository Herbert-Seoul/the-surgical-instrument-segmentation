# Remediation Plan

**Date:** 2026-06-14

> **Status (2026-11-28): historical document.** The `quarantine/` folder referenced
> below was deleted on 2026-06-22, and the withdrawn comparative artifacts it
> describes were removed from the repository on 2026-11-28. The current audit
> trail is [`RESULTS_PROVENANCE.md`](RESULTS_PROVENANCE.md).

**Context:** A forensic audit found that the repository's headline scientific
result — the "5-fold leave-videos-out cross-validation" and the U-Net vs.
DeepLabV3 statistical comparison : the committed statistics were
internally inconsistent with their own per-fold data, were not produced by the
shipped `statistics.py`, and no genuine cross-validation was ever run (the only
executed comparison was a single, temporally-leaky 80/20 frame split).

This document records (A) the fixes already applied in this branch and
(B) the work that **only you** can complete, because it needs the CholecSeg8k
dataset, a GPU, the Git-LFS weights, and/or your scientific judgment.

The engineering is genuinely strong (clean modular code; 273 passing tests; 85%
coverage; correct, well-tested `metrics.py` and `statistics.py`). The problem is
**the reported numbers, not the machinery**. The fastest route to a defensible
portfolio is to run the analysis the code already supports and report what
actually comes out.

---

## A. Fixes already applied in this branch (no dataset/GPU required)

These were done automatically and are integrity-preserving — **no replacement
numbers were invented**; incorrect claims were retracted, not re-stated.

| # | Change | File(s) |
|---|--------|---------|
| A1 | Embedded a machine-readable `_RETRACTED` block documenting the inconsistency | `quarantine/old_comparative/comparison.json` |
| A2 | Full forensic retraction notice | `quarantine/old_comparative/RETRACTION_NOTICE.md` (new) |
| A3 | Relabeled the single-split runs (`_NOTE`: not CV, leaky, val = 1616 = 20% of 8080) | `quarantine/old_comparative/{unet,deeplabv3}_history.json` |
| A4 | Rewrote the comparison table as "single leaky split, not CV" | `quarantine/old_comparative/comparison_table.md` |
| A5 | Retracted the CV/stat claims in the Executive Summary, Reproducibility, Validation Results, Generalization, and Pending Validation sections | `README.md` |
| A6 | Retracted CV/stat tables; added re-verifiable small-sample table; fixed validation-methodology wording | `docs/MODEL_CARD.md` |
| A7 | Retracted Tier 2; corrected the "per-fold raw metrics" mislabel; fixed the verify recipe | `docs/RESULTS_PROVENANCE.md` |
| A8 | Added "Retracted" section; corrected "300+ tests" → 271/85%; logged the code fix | `CHANGELOG.md` |
| A9 | Corrected the misleading `comparison.json` learning-rate comment | `config/default.yaml` |
| A10 | Hardened `paired_ttest` against <2 observations and zero-variance differences (silent NaN p-value) | `src/surgical_segmentation/evaluation/statistics.py` |

After A10 (plus tests covering the new guards) the suite still passes:
**273 passed, 85% coverage** (`pytest tests/`).

---

## B. Work that requires you (dataset / GPU / decisions)

### B1. Produce a genuine cross-validation result *(completed 2026-06-19)*

This step has been completed. The replacement evidence packet is committed under
`outputs/runpod_full/` and summarized in [`RUNPOD_FULL_CV_RESULTS.md`](RUNPOD_FULL_CV_RESULTS.md):

- U-Net: IoU 0.7309 ± 0.0294, Dice 0.8443 ± 0.0196
- DeepLabV3-ResNet50: IoU 0.7574 ± 0.0426, Dice 0.8614 ± 0.0278
- Paired comparison: not statistically significant (IoU p = 0.206237; Dice p = 0.204974)

The historical procedure is retained below for reproducibility.

**Prerequisites**
- Full CholecSeg8k dataset on disk (see [`DATASET_SETUP.md`](DATASET_SETUP.md)).
- A CUDA GPU. DeepLabV3-ResNet50 at batch size 4 / 256×256 needs ≳6–8 GB; the
  GTX 1050 (2 GB) recorded in `outputs/benchmark_results.json` is **not**
  realistically sufficient for the full run — budget for a larger card or reduce
  batch size and document it.

**Steps**
1. Prepare frames so video-level grouping works. `get_video_groups()` splits on
   `_` and takes `parts[0]` as the video id, so filenames **must** look like
   `video01_frame_000000.png` (this is what `scripts/prepare_full_dataset.py`
   produces — verify it before training).
2. Decide and **record** the design parameters up front (do not change them after
   seeing results):
   - number of folds (`--n-folds`),
   - epochs per fold (`--epochs`),
   - learning rate (`--learning-rate`; the CV code defaults to 1e-3),
   - seed (`--seed`, default 42).
3. Run the real comparison — **without `--skip-cv`**:
   ```bash
   python train_comparative.py \
     --frame-dir <prepared_frames> \
     --mask-dir  <prepared_masks> \
     --models unet deeplabv3 \
     --n-folds 5 \
     --epochs 15 \
     --learning-rate 0.001 \
     --seed 42 \
     --output-dir outputs/runpod_full/comparative
   ```
4. Commit **all** generated artifacts together: the new `comparison.json`
   (computed by `statistics.py`, so reproducible by construction), the
   `cross_validation_results.json`, and logs/manifest. Keep the retracted
   artifacts clearly labeled under `quarantine/old_comparative/`; do not overwrite them
   silently.

**Acceptance criteria (how to know it's honest this time)**
- `cross_validation_results.json` exists and the number of fold entries matches
  `--n-folds`.
- Re-deriving the statistics from the committed fold scores reproduces the file:
  ```python
  import json
  from surgical_segmentation.evaluation.statistics import paired_comparison
  c = json.load(open("outputs/runpod_full/comparative/comparison.json"))
  a = c["models"]["unet"]["fold_ious"]; b = c["models"]["deeplabv3"]["fold_ious"]
  r = paired_comparison(a, b, "UNET", "DEEPLABV3", "IoU")
  # r.t_statistic / r.p_value / r.effect_size MUST match the file
  ```
  (This is exactly the check that failed for the retracted file: it reported
  t = 3.21 / d = 1.44 where the code yields t = 5.65 / d = 2.53.)
- Each `models.<arch>.std_iou` equals `numpy.std(fold_ious, ddof=1)`.
- The per-fold val sets are whole videos — no video appears in both train and
  val of the same fold (print and eyeball `fold_assignments`).

> ⚠️ **Do not** report the single random-split numbers (0.8999 / 0.8587) as a
> result, even caveated as a "preliminary" figure — random frame splits leak
> temporally adjacent frames and systematically overstate IoU. Report only the
> video-level CV outcome, whatever it is.

### B2. Re-verify the trained weights and wire them to a result *(open — minor)*

The validated full-CV benchmark under `outputs/runpod_full/` has no deployable
checkpoint because the CV entry point intentionally does **not** save per-fold
`.pth` checkpoints. That is acceptable, but it must be stated clearly:
`outputs/models/instrument_segmentation_model.pth` and the legacy
`quarantine/old_comparative/*.pth` checkpoints belong to the older random frame-split
workflow and must not be presented as "the validated model."

Outstanding:
- `git lfs pull` / `git lfs fsck` to confirm any LFS weights are intact.
- If a deployable checkpoint is needed, retrain one final model on a documented
  split and commit it with its own evidence packet (`git_sha`, config hash).
- The B1 run's `runpod_manifest.json` recorded `git_sha_error` because the run
  executed outside the git tree. Future runs must capture
  `git -C <repo> rev-parse HEAD` and write the SHA into the manifest before
  training.

### B3. Back the cross-video / domain-shift claims with an evidence packet *(caveated; packet still pending)*

The Video01 vs Video80 coverage table (4.55% vs 13.07%, detection rates) remains
blocked as quantitative evidence because the generated masks/videos are not
present in the repository or local workspace. The script now supports JSON output
and seed recording via `--output-json` and `--seed`, but the actual Video01/Video80
analysis must be rerun once `outputs/generated/video01/` and `outputs/generated/video80/`
(or equivalent mask directories) are available.

Until then, README and Model Card demote these figures to qualitative-only. To
make them citable, regenerate with `scripts/analyze_mask_statistics.py` and
commit the JSON output + seed/command.

### B4. Reconcile the dataset description *(done)*

The stale "~7,130 train / ~950 val / 6-video" figures have been removed. The
validated B1 run uses all 17 videos in a 4/4/3/3/3 fold partition (each fold =
8,080 frames total); per-fold train/val counts are recorded in
`outputs/runpod_full/comparative/cross_validation_results.json`.

### B5. Restore an honest commit history *(integrity signal)*

The repo is two squashed commits (`Initial public release`, `Refactor …`).
`REPOSITORY_HISTORY.md` explains this, but a reviewer cannot see iterative
development. Going forward:
- develop on feature branches with descriptive commits and (ideally) PRs;
- when you re-run B1, commit the data-generation step and the doc updates
  separately so the provenance is visible in `git log`.

### B6. Optional cleanups (quality, not integrity)

- `scripts/debug/` is hardcoded-path scratch code — keep it clearly cordoned
  (it already is) or remove it before submission.
- `CHANGELOG.md` lists training features (AMP, LR scheduling, early stopping)
  under 0.1.0; confirm these are actually implemented in `trainer.py` or move
  them to a "planned" list.
- Consider a small `Makefile`/script target that regenerates `comparison.json`
  and the README table from `cross_validation_results.json`, so the headline can
  never again drift from the underlying data by hand-editing.

---

## C. Suggested order of work

1. **B1** (real cross-validation) — unblocks everything else.
2. **B2 + B4** — attach weights and reconcile dataset numbers to the B1 output.
3. **B3** — domain-shift evidence packet.
4. **B5 + B6** — process and polish.

Once B1–B4 are complete and the acceptance checks in B1 pass, update the
retraction notices to point to the new, reproducible results (or remove them),
and the project moves from ⛔ *Integrity Concern* to a defensible 🟡/🟢.
