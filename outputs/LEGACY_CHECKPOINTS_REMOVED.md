# Legacy checkpoints removed from `main`

On 2026-06-20, legacy `.pth` checkpoint pointers under `outputs/comparative/`, `outputs/models/`, and `outputs/run_cholecseg_video01_test_20260126_223222/` were removed from the active `main` tip because their Git LFS objects were not reliably available during fresh checkout and they belong to retracted/legacy results.

Current evidence:

- `outputs/runpod_full/`: validated 5-fold leave-videos-out CholecSeg8k benchmark (metrics only, no checkpoints by design).

Exploratory, not validated:

- `outputs/level2_transfer_run_a_2026-06-20/` and `outputs/level2_transfer_run_b_2026-06-20/`: SISVSE fine-tuning runs that started from a smoke-test checkpoint (see `docs/RESULTS_PROVENANCE.md`, Tier 4).

For provenance and remediation context, see:

- `docs/REMEDIATION_PLAN.md`
- `docs/RESULTS_PROVENANCE.md`
- `docs/RUNPOD_FULL_CV_RESULTS.md`
