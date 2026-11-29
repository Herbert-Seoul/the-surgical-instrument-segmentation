# Laparoscopic Instrument Segmentation Analytics

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Status**: Technical proof-of-concept on public benchmark dataset
**Application Domain**: General laparoscopic surgery computer vision
**Validation Dataset**: CholecSeg8k (cholecystectomy procedures)
**Future Target**: Gastrectomy quality assessment (pending data availability)

---

## Quick Start Summary

**What This Repository Provides:**
- ✅ Complete deep learning pipeline for surgical instrument segmentation
- ✅ Validated on standard benchmark dataset (CholecSeg8k)
- ✅ Reproducible workflow from data preparation to evaluation
- ✅ Transfer learning baselines (ImageNet-pretrained U-Net and DeepLabV3-ResNet50)
- ✅ Analysis tools for domain shift and generalization

**What This Repository Does NOT Provide:**
- ❌ Gastrectomy-specific training data or models
- ❌ KLASS station-specific metrics implementation
- ❌ Real-time intraoperative deployment system
- ❌ Regulatory-compliant medical device software

**Intended Use**: Research and educational purposes demonstrating technical feasibility of surgical video analysis methods applicable to multiple laparoscopic procedures.

## Executive Summary

This repository implements a complete deep learning pipeline for automated surgical instrument segmentation in laparoscopic surgery, with U-Net and DeepLabV3-ResNet50 baselines, a leave-videos-out cross-validation harness, and statistical-comparison tooling. The project demonstrates the technical feasibility of computer vision-based surgical quality monitoring.

> **✅ Results status (2026-06-19).** The validated full-dataset 5-fold leave-videos-out CholecSeg8k cross-validation benchmark reports **U-Net IoU 0.7309 ± 0.0294 / Dice 0.8443 ± 0.0196** and **DeepLabV3-ResNet50 IoU 0.7574 ± 0.0426 / Dice 0.8614 ± 0.0278**. DeepLabV3 is higher on average, but the paired fold-level comparison is **not statistically significant** (IoU p = 0.206; Dice p = 0.205). Evidence: [`outputs/runpod_full/comparative/comparison.json`](outputs/runpod_full/comparative/comparison.json), [`outputs/runpod_full/comparative/cross_validation_results.json`](outputs/runpod_full/comparative/cross_validation_results.json), and [`docs/RUNPOD_FULL_CV_RESULTS.md`](docs/RUNPOD_FULL_CV_RESULTS.md).

**Key Contributions:**
- Complete, tested pipeline from data preparation through evaluation (273 tests, 85% coverage)
- Transfer learning baselines (U-Net and DeepLabV3-ResNet50) with a shared, canonical metrics module
- A completed full-dataset 5-fold leave-videos-out CholecSeg8k benchmark that avoids temporal leakage
- Foundation for future application to gastrectomy quality assessment

**Important Note**: This work is validated on cholecystectomy procedures using the public CholecSeg8k dataset. The methods and architecture are designed for generalizability to other laparoscopic procedures, including gastrectomy, pending availability of appropriate training data.

## Reproducibility & Provenance

- **Full-dataset cross-video benchmark.** `outputs/runpod_full/` contains the completed 5-fold leave-videos-out CholecSeg8k run over 8,080 frames / 17 videos. Headline metrics: U-Net IoU **0.7309 ± 0.0294**, Dice **0.8443 ± 0.0196**; DeepLabV3 IoU **0.7574 ± 0.0426**, Dice **0.8614 ± 0.0278**. DeepLabV3 is numerically higher, but not statistically significant (paired t-test p ≈ 0.206 for IoU, p ≈ 0.205 for Dice). See [`docs/RUNPOD_FULL_CV_RESULTS.md`](docs/RUNPOD_FULL_CV_RESULTS.md).
- **Small-sample sanity packets.** Earlier conservative evidence packets remain committed under `outputs/run_*/` and `outputs/remediation_run/`. They report held-out instrument IoU **0.59–0.71** on 4-frame validation subsets and are retained only as plumbing sanity checks, not as headline generalization results.

The per-metric audit trail (run ID, git SHA, dataset, config) lives in [`docs/RESULTS_PROVENANCE.md`](docs/RESULTS_PROVENANCE.md). Curated visualizations are **best-case frames for illustration only** and must not be read as aggregate performance; use `scripts/visualize_random_sample.py` with a recorded seed when generating representative qualitative output.

> **Synthetic vs. clinical data.** The default `train-segmentation` entry point can generate a small *synthetic* dataset (procedurally drawn shapes on textured noise) so the pipeline runs end-to-end without clinical footage. Metrics on synthetic data (near-perfect pixel accuracy) only exercise the plumbing and are **not** comparable to the CholecSeg8k results above. All clinical metrics are explicitly labeled as such.

## Research Context

### Motivation: Surgical Quality Assessment
Modern surgical quality assessment relies heavily on manual review of video recordings—a time-intensive process that limits scalability. Automated instrument tracking provides the foundation for objective, quantitative surgical skill metrics.

### Connection to Gastrectomy Research
While this implementation uses cholecystectomy data for technical development, the long-term research goal is to apply these methods to KLASS-standardized gastrectomy procedures.
The technical approaches developed here (instrument segmentation, temporal tracking, quality metrics) are procedure-agnostic and designed for transfer to gastric cancer surgery quality monitoring.

**Current Status**: Technical foundation established on publicly available data
**Next Steps**: Adaptation to gastrectomy procedures pending institutional data access

### Dataset Choice Rationale
CholecSeg8k was selected for this preliminary work because:
- Publicly available (enables reproducibility)
- Large-scale (8,080 annotated frames across 17 surgical videos)
- High-quality pixel-level annotations
- Standard benchmark in surgical computer vision research
- Enables proof-of-concept before acquiring proprietary gastrectomy data

## Scientific Contributions

This work addresses three key technical challenges in surgical video analysis:

1. **Class Imbalance**: Instruments occupy only 3-5% of frame pixels, requiring specialized training strategies
2. **Domain Shift**: Models must generalize across different surgical phases, lighting conditions, and procedures
3. **Real-Time Performance**: Intraoperative use requires inference speeds compatible with video frame rates

### Novel Elements
- Watershed instance segmentation remapping strategy for binary classification
- Comprehensive multi-video generalization analysis quantifying domain shift
- Reproducible pipeline enabling rapid adaptation to new surgical procedures

## Data Provenance and Governance

- **Synthetic Stream**: The repository includes a deterministic synthetic data generator (`train-segmentation` in `src/surgical_segmentation/training/trainer.py`) that enables end-to-end execution without access to protected clinical footage.
- **Clinical Stream**: Reported benchmarks leverage the public CholecSeg8k dataset, which provides paired endoscopic frames and pixel-level masks derived from Cholec80 videos.
- **Compliance**: All included figures and metrics originate from de-identified public data. The pipeline is designed so that institution-specific data never leaves secure environments.

## Critical Dataset Note: CholecSeg8k Class ID Correction

During empirical validation a discrepancy between the CholecSeg8k documentation and actual watershed mask encoding was discovered.

**Published Documentation (Table I):** Class 5 = Grasper, Class 9 = L-hook
**Actual Mask Encoding (Verified):** Class 31 = Grasper, Class 32 = L-hook

The pipeline remaps classes 31 and 32 to a single binary instrument label before training, ensuring valid supervision.

```python
# Correct instrument detection for CholecSeg8k
instrument_mask = (mask_array == 31) | (mask_array == 32)
remapped[instrument_mask] = 1
```

## Analytical Workflow

The repository contains a complete, end-to-end workflow with data preparation, training, evaluation, and clinical validation utilities.

### Data Preparation
- `scripts/prepare_cholecseg8k.py` standardizes the released frames/masks into `data/sample_frames` and `data/masks`.
- `scripts/prepare_full_dataset.py` processes the entire 8,080-frame dataset, enforces naming conventions, and partitions samples for training/validation.

### Model Training
`train-segmentation` (`src/surgical_segmentation/training/trainer.py`):
- Loads prepared frame/mask pairs with augmentations and class balancing
- Fine-tunes an ImageNet-pretrained DeepLabV3-ResNet50 model in PyTorch
- Saves learned weights for single-run experiments and performance plots to `outputs/figures/`. Note: the validated full-CV benchmark under `outputs/runpod_full/` reports metrics only and does not provide a deployable checkpoint.
- Supports both small-scale experimentation and full dataset training across 17 videos

### Model Evaluation and Analysis
- `evaluate-model` (`src/surgical_segmentation/evaluation/analyzer.py`) computes IoU, Dice, precision, and recall, and generates publication-ready confusion matrices (`outputs/figures/comprehensive_analysis.png`).
- `scripts/analyze_generated_masks.py` performs visual QA on new surgical videos, producing paired frame/prediction panels for stakeholder review.
- `scripts/analyze_mask_statistics.py` quantifies detection rates, coverage distributions, and temporal stability for generated masks.

### Research Notebook Utilities
One-off investigation scripts (threshold tuning, domain shift probing) live in `scripts/debug/` with hardcoded paths. They are not part of the reproducible pipeline.

## Model Generalization and Domain Shift

Cross-video validation shows domain sensitivity, as demonstrated by the validated full-dataset CV (fold-level IoU varies from ~0.69 to ~0.77 depending on which videos are held out). The public gastrectomy PMC demo ([`docs/GASTRECTOMY_PMC_DEMO.md`](docs/GASTRECTOMY_PMC_DEMO.md)) further illustrates the domain gap when applying a cholecystectomy-trained model to a different procedure.

This observation motivates the semi-supervised workflow recommended for adapting the model to new procedures:

1. Generate pseudo-labels via `scripts/generate_masks.py` with conservative thresholds.
2. Manually correct only erroneous frames instead of labeling from scratch.
3. Fine-tune using `train-segmentation` for a handful of epochs.
4. Validate with `evaluate-model` or `scripts/analyze_generated_masks.py` before deployment.

## Validated Results

### Cross-Validation Results — ✅ Full leave-videos-out run completed

The replacement full-dataset CholecSeg8k benchmark was run on RunPod (RTX 3090)
with 5 leave-videos-out folds, 15 epochs/fold, batch size 4, learning rate 0.001,
and seed 42. The run covers 8,080 annotated frames from 17 videos.

| Architecture | Instrument IoU mean ± SD | Instrument Dice mean ± SD |
|---|---:|---:|
| U-Net | 0.7309 ± 0.0294 | 0.8443 ± 0.0196 |
| DeepLabV3-ResNet50 | 0.7574 ± 0.0426 | 0.8614 ± 0.0278 |

DeepLabV3-ResNet50 is numerically stronger, but the fold-level paired comparison
is **not statistically significant** (IoU p = 0.206237; Dice p = 0.204974).
Evidence artifacts are committed under [`outputs/runpod_full/`](outputs/runpod_full/),
and the detailed audit note is [`docs/RUNPOD_FULL_CV_RESULTS.md`](docs/RUNPOD_FULL_CV_RESULTS.md).

> **Legacy training logs** from an earlier frame-level split run (leaky, not citable) are
> archived in [`docs/LEGACY_TRAINING_LOGS.md`](docs/LEGACY_TRAINING_LOGS.md).

## Generated Figures & Artifacts

- **Model weights status:** The validated full-CV benchmark (`outputs/runpod_full/`) intentionally reports metrics only and did not save per-fold deployable checkpoints. Legacy `.pth` files were broken Git LFS pointers and have been removed (see `outputs/LEGACY_CHECKPOINTS_REMOVED.md`). To obtain usable weights, retrain using the committed pipeline and config (see Usage section).
- **Qualitative visualizations** (`outputs/figures/`): training curves, segmentation samples, and domain-shift illustrations. Curated figures are selected from high-instrument frames; use `scripts/visualize_random_sample.py` with a recorded seed for representative qualitative output.
- **Public gastrectomy feasibility demo** (`outputs/generated/pmc3752361_demo_08m00s_30s/`): offline application of the CholecSeg8k-trained pipeline to public PMC laparoscopic distal gastrectomy footage. Includes generated masks, overlay QA frames, contact sheet, and JSON statistics. See [`docs/GASTRECTOMY_PMC_DEMO.md`](docs/GASTRECTOMY_PMC_DEMO.md). This is qualitative feasibility evidence only, not gastrectomy-specific validation. **Note:** The generated demo outputs (frames, masks, overlays) are excluded from this public repository for licensing reasons — PMC3752361 is "all rights reserved" and not under an open-access redistribution license. These artifacts can be regenerated locally by running the demo script on the source video.

## Current Limitations and Future Work

### Dataset Domain
**Current Scope**: This implementation is validated exclusively on cholecystectomy (gallbladder removal) procedures from the Cholec80/CholecSeg8k dataset.

**Generalization Limitations**:
- Instrument types specific to cholecystectomy (graspers, L-hook electrocautery)
- Anatomical context limited to gallbladder fossa and surrounding structures
- Surgical phase distribution specific to cholecystectomy workflow

**Cross-Procedure Applicability**: While the technical pipeline is procedure-agnostic, direct application to gastrectomy requires:
1. Domain-specific training data (gastrectomy surgical videos)
2. Annotation of gastrectomy-specific instruments
3. Validation on gastrectomy-specific quality metrics
4. Fine-tuning for different anatomical regions

### Acknowledged Generalization Challenges
- **Within-dataset cross-video performance**: validated on CholecSeg8k with 5-fold leave-videos-out CV (DeepLabV3 IoU 0.7574 ± 0.0426; U-Net IoU 0.7309 ± 0.0294).
- **Cross-video qualitative observation**: older exploratory Video01/Video80 figures suggested a domain-shift pattern, but the underlying generated masks/videos are not committed. Until `scripts/analyze_mask_statistics.py` is rerun and JSON evidence is committed, do **not** cite the 4.55% / 13.07% coverage numbers as quantitative results.
- **Implication**: Procedure-specific fine-tuning required before any intraoperative deployment.

This kind of domain shift is characteristic of surgical computer vision and motivates the proposed semi-supervised adaptation workflow described above.

### Pending Validation
- [x] Cross-validation harness *implemented* (`train_comparative.py`, `cross_validation.py`) and unit-tested
- [x] Statistical-comparison module *implemented* (`statistics.py`) and unit-tested
- [x] Full-dataset CholecSeg8k 5-fold leave-videos-out CV completed on RunPod (`outputs/runpod_full/`)
- [x] U-Net vs DeepLabV3 comparison from a real CV run, with `comparison.json` regenerated by the pipeline
- [x] Public gastrectomy qualitative feasibility demo on PMC3752361 footage (not clinical validation)
- [ ] Temporal consistency metrics across surgical phases
- [ ] Real-time inference optimization for intraoperative use
- [ ] Gastrectomy-specific adaptation/validation on SISVSE and permissioned institutional footage

### Future Directions: Gastrectomy Application
The path to gastrectomy quality assessment requires:

1. **Data Acquisition** (Institutional collaboration)
   - Annotated gastrectomy surgical videos
   - Station-specific labeling aligned with KLASS taxonomy
   - Multi-institution data for generalization

2. **Domain Adaptation** (Technical development)
   - Transfer learning from cholecystectomy baseline
   - Semi-supervised pseudo-labeling workflow
   - Gastrectomy-specific instrument taxonomy

3. **Clinical Validation** (Regulatory pathway)
   - Expert surgeon annotation validation
   - Inter-rater reliability assessment
   - Prospective validation study design

## Usage

The repository follows a 3-part workflow: Prepare → Train → Apply.

### 1. Prepare Data
Organize CholecSeg8k assets into the expected directory structure.

```bash
python scripts/prepare_cholecseg8k.py \
  --frame-dir /path/to/CholecSeg8k/frame_pngs \
  --mask-dir  /path/to/CholecSeg8k/mask_pngs
```

To process the full dataset with standardized naming:

```bash
python scripts/prepare_full_dataset.py \
  --source-dir "datasets/Full Dataset" \
  --output-frame-dir "datasets/Full Dataset/frames" \
  --output-mask-dir "datasets/Full Dataset/masks"
```

### 2. Train & Evaluate

```bash
pip install -e .
train-segmentation
evaluate-model \
  --mode dataset \
  --mask-dir data/masks \
  --pred-dir data/preds \
  --num-classes 2 \
  --class-names "background,instrument"
```

### 3. Apply Model to New Videos

```bash
python scripts/generate_masks.py \
  --video-path /path/to/new_surgery.mp4 \
  --model-path <path-to-retrained-weights.pth> \
  --output-dir data/new_video_output \
  --frame-step 30 \
  --max-frames 500 \
  --device cuda
```

### 4. Analyze Generated Masks

```bash
python scripts/analyze_generated_masks.py \
  --generated-dir data/new_video_output \
  --output outputs/figures/new_video_visual_analysis.png \
  --num-samples 10

python scripts/analyze_mask_statistics.py \
  --generated-dir data/new_video_output
```

### 5. Curated vs Random Visualizations

```bash
# Curated demo (best-case frames)
python scripts/demo_best_cases.py \
  --frame-dir "datasets/Full Dataset/frames" \
  --mask-dir "datasets/Full Dataset/masks" \
  --output outputs/figures/demo_best_cases.png

# Random sample (representative) with recorded seed
python scripts/visualize_random_sample.py \
  --frame-dir "datasets/Full Dataset/frames" \
  --mask-dir "datasets/Full Dataset/masks" \
  --output outputs/figures/random_sample_segmentation_results.png \
  --seed 1337
```

## Software Requirements

- Python 3.9+
- PyTorch with CUDA support recommended (CPU execution supported but slower)
- Core dependencies: torch, torchvision, opencv-python, numpy, matplotlib, seaborn, Pillow, tqdm (see `requirements.txt` for full list)
- NVIDIA GPU with >=8 GB VRAM recommended for training and batch inference

## Repository Structure and Assets

- `src/surgical_segmentation/` – Core package (models, datasets, training, evaluation modules).
- `scripts/` – Data prep, inference, and analysis utilities (`prepare_cholecseg8k.py`, `prepare_full_dataset.py`, `generate_masks.py`, `analyze_generated_masks.py`, etc.). Debug scripts in `scripts/debug/`.
- `outputs/runpod_full/` – Validated full-CV benchmark results (comparison.json, cross_validation_results.json).
- `outputs/level2_transfer_run_*_2026-06-20/` – Exploratory SISVSE fine-tuning runs; not a validated transfer result (see `docs/RESULTS_PROVENANCE.md`, Tier 4).
- `outputs/figures/` – Training curves, evaluation plots, and qualitative visualizations.
- `/data` and `/datasets` – Input assets and prepared datasets referenced by the scripts.

## Tooling Disclosure

AI-assisted tooling was used to support code review, test maintenance, documentation editing, and repository preparation. The research question, interpretation of results, and final project decisions remain the author's responsibility.

## Acknowledgement
Cholec80 subsets courtesy of **Twinanda et al.** (MICCAI 2016) and KLASS video guidelines. Synthetic baselines contain no patient data.

## Citations

Chen LC, Papandreou G, Schroff F, Adam H. "Rethinking Atrous Convolution for Semantic Image Segmentation." arXiv:1706.05587.

Twinanda AP, Shehata S, Mutter D, et al. "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos." IEEE Trans Med Imaging. 2017.

```
@dataset{CholecSeg8k,
author={W.-Y. Hong and C.-L. Kao and Y.-H. Kuo and J.-R. Wang and W.-L. Chang and C.-S. Shih},
title={CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic CholecTectomy},
year={2020},
url={https://www.kaggle.com/datasets/newslab/cholecseg8k}
}
```

**Author:** Maximilian Herbert Dressler
