# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Retracted
- **The 5-fold leave-videos-out cross-validation and U-Net vs DeepLabV3
  statistical comparison** (U-Net IoU 0.8999 ± 0.0234, DeepLabV3 0.8587 ± 0.0312,
  p = 0.032, Cohen's d = 1.44). The committed `comparison.json` was inconsistent
  with its own per-fold data and was not produced by the shipped `statistics.py`;
  no genuine cross-validation was ever run. See `docs/RESULTS_PROVENANCE.md`
  (Tier 3) and `docs/REMEDIATION_PLAN.md`.

### Added
- **Validated full-dataset benchmark**: a genuine 5-fold leave-videos-out
  CholecSeg8k cross-validation (8,080 frames / 17 videos, RTX 3090) replacing the
  retracted headline. U-Net IoU 0.7309 ± 0.0294 / Dice 0.8443 ± 0.0196;
  DeepLabV3-ResNet50 IoU 0.7574 ± 0.0426 / Dice 0.8614 ± 0.0278; DeepLabV3 higher
  on average but **not** statistically significant (IoU p = 0.206, Dice p = 0.205).
  Evidence committed under `outputs/runpod_full/`; summary in
  `docs/RUNPOD_FULL_CV_RESULTS.md`. Statistics verified reproducible from the
  committed fold scores via the shipped `statistics.py`.
- `docs/REMEDIATION_PLAN.md`
- Project metadata badges in README (Python version, License)
- Reproducibility verification script (`scripts/verify_reproducibility.py`)

### Changed
- Test suite reported honestly: **273 tests, 85% coverage** (measured), replacing
  the prior "300+ tests" / "(Planned) 80%" claims.
- SISVSE transfer notes and dataset cards in `outputs/level2_transfer_run_{a,b}_2026-06-20/`
  rewritten. Both runs started from a smoke-test checkpoint and skipped the
  from-scratch control, so they are exploratory only (`docs/RESULTS_PROVENANCE.md`, Tier 4).
- `scripts/sisvse_transfer.py` now checks image overlap between the train, val and
  test splits and stops if any is found (override: `--allow-overlap`). Its generated
  notes state only what the run supports.

### Removed
- `outputs/comparative/`: the withdrawn comparison table, the hand-assembled
  `comparison.json`, the leaky single-split training histories and their plots.
- Legacy figures from the pre-CV workflow that displayed aggregate or best-case
  metrics without an evidence packet (`outputs/figures/full_dataset_complete_analysis.png`,
  `full_dataset_analysis.png`, `comprehensive_analysis.png`,
  `best_segmentation_results.png`, `impressive_segmentation_results.png`).

### Fixed
- `statistics.py::paired_ttest` now guards against <2 observations and
  zero-variance differences (previously could emit a NaN p-value silently).

---

## [0.1.0] - 2024-12-01

### Added

#### Core Features
- DeepLabV3-ResNet50 segmentation model with ImageNet pretrained backbone
- U-Net baseline implementation for comparative analysis
- Binary surgical instrument segmentation (background vs. instrument)
- Transfer learning approach (ImageNet-pretrained backbones)

#### Dataset Support
- CholecSeg8k dataset preparation scripts
- Automatic video-to-frame extraction pipeline
- Binary mask generation from multi-class annotations
- Support for custom dataset formats

#### Training Pipeline
- Configurable training with YAML configuration files
- Mixed precision training support (AMP)
- Learning rate scheduling (StepLR, ReduceLROnPlateau)
- Early stopping with configurable patience
- Checkpoint saving with best model tracking
- Reproducible training with seed control

#### Evaluation & Metrics
- Intersection over Union (IoU / Jaccard Index)
- Dice Coefficient (F1 Score)
- Pixel-wise Precision and Recall
- Per-class and mean metrics computation
- Confusion matrix generation

#### Infrastructure
- Docker and docker-compose support for containerized execution
- GitHub Actions CI/CD pipeline with multi-Python version testing
- Pre-commit hooks (Black, isort, mypy, flake8)
- Codecov integration for coverage tracking
- Comprehensive test suite (273 tests, 85% line coverage)

#### Documentation
- Detailed README with installation and usage instructions
- Model Card following responsible AI guidelines
- Ethics statement (IRB, HIPAA, regulatory considerations)
- Methods documentation with scientific methodology
- Dataset setup guide
- Contributing guidelines with code standards

### Technical Details

#### Model Performance — ⛔ RETRACTED

The cross-validation/comparison performance table previously shown here has been
withdrawn (see the "Retracted" entry under [Unreleased]). The validated result is
the full leave-videos-out benchmark listed under [Unreleased] → Added.

#### Training Configuration
- Optimizer: Adam (lr=1e-4, weight_decay=1e-4)
- Loss: Cross-Entropy with class weighting
- Input resolution: 256×256 RGB
- Augmentation: Random horizontal/vertical flip, rotation, color jitter

#### Dependencies
- Python 3.9-3.11
- PyTorch 2.0+
- torchvision 0.15+
- OpenCV, Pillow, NumPy, scikit-learn

### Known Limitations
- Trained only on cholecystectomy procedures (CholecSeg8k)
- Binary segmentation only (no multi-instrument differentiation)
- Not validated for real-time clinical deployment
- Domain shift observed when generalizing across videos (~3× coverage drop)

### Security
- No patient identifiable information in repository
- All training data from de-identified public dataset
- Model weights do not encode patient-specific features

---

## Version History Summary

| Version | Date | Highlights |
|---------|------|------------|
| 0.1.0 | 2024-12-01 | Initial release with DeepLabV3 and U-Net models |

---

## Upgrade Notes

### Migrating to future versions

When upgrading to future versions, please note:

1. **Configuration changes**: Check `config/default.yaml` for new parameters
2. **API changes**: Review the CHANGELOG for breaking changes marked with ⚠️
3. **Model compatibility**: Pre-trained weights may not be compatible across major versions

---

## Contributors

- Maximilian Herbert Dressler - Initial development and documentation

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
