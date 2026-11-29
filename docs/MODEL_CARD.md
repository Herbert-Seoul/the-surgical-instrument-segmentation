# Model Card: Surgical Instrument Segmentation

## Model Details

| Property | Value |
|----------|-------|
| **Model Name** | InstrumentSegmentationModel legacy checkpoint / benchmark baselines |
| **Architecture** | DeepLabV3 with ResNet-50 backbone; U-Net comparison baseline |
| **Version** | 0.1.0 |
| **Release Date** | 2025 (proof-of-concept) |
| **License** | MIT |
| **Author** | Maximilian Herbert Dressler |
| **Contact** | See GitHub Issues for contact |
| **Institution** | Heidelberg University |

### Model Architecture

The model uses a DeepLabV3 architecture with the following specifications:

- **Backbone**: ResNet-50 (pretrained on ImageNet)
- **Output Stride**: 16
- **ASPP Dilation Rates**: [6, 12, 18]
- **Decoder**: Low-level feature fusion with 4× upsampling
- **Output Classes**: 2 (background, instrument)
- **Input Size**: 256×256×3 (RGB)
- **Output Size**: 256×256 (class predictions)

### Training Configuration

```yaml
optimizer: Adam
learning_rate: 0.0001
weight_decay: 0.0001
batch_size: 4
epochs: 15
loss_function: CrossEntropyLoss
class_weights:
  background: 1.0
  instrument: 3.0  # Compensates for class imbalance
```

---

## Intended Use

### Primary Use Cases

- **Research**: Academic research in surgical computer vision
- **Education**: Teaching deep learning for medical imaging
- **Development**: Baseline model for surgical instrument detection systems
- **Prototyping**: Foundation for procedure-specific segmentation models

### Primary Users

- Medical AI researchers
- Surgical data scientists
- Computer vision engineers working in healthcare
- Graduate students in medical informatics

### Out-of-Scope Uses

> ⚠️ **This model is NOT intended for:**

- **Clinical diagnosis** or treatment decisions
- **Real-time intraoperative guidance** without additional validation
- **Medical device applications** without regulatory approval (FDA/CE)
- **Patient safety-critical systems** without extensive validation
- **Deployment in clinical workflows** without institutional review

---

## Training Data

### Dataset: CholecSeg8k

| Property | Value |
|----------|-------|
| **Source** | CholecSeg8k Dataset (publicly available) |
| **Total Frames** | 8,080 annotated frames |
| **Procedure Type** | Cholecystectomy (gallbladder removal) |
| **Videos** | 17 laparoscopic surgery videos |
| **Annotation Type** | Pixel-level semantic segmentation |
| **Original Classes** | 13 semantic classes |
| **Used Classes** | 2 (binary: background/instrument) |

### Class Mapping

The original CholecSeg8k dataset uses class IDs 31 and 32 for surgical instruments:

| Original Class ID | Original Label | Mapped Class |
|-------------------|----------------|--------------|
| 0-30, 33+ | Various anatomical structures | 0 (Background) |
| 31 | Grasper | 1 (Instrument) |
| 32 | L-hook Electrocautery | 1 (Instrument) |

> **Note**: Published CholecSeg8k documentation indicates class IDs 5 and 9 for instruments. Our empirical analysis discovered the actual mask values are 31 and 32. This discrepancy is documented in our methodology.

### Validation Methodology

The current headline benchmark uses 5-fold leave-videos-out cross-validation on
all 8,080 CholecSeg8k frames from 17 surgical videos. Each fold holds out whole
videos for validation while training on the remaining videos, preventing temporal
neighbors from leaking across train/validation splits.

The run was performed with `train_comparative.py` using 15 epochs per fold,
batch size 4, learning rate 0.001, and seed 42. Evidence is committed under
`outputs/runpod_full/` and summarized in [`RUNPOD_FULL_CV_RESULTS.md`](RUNPOD_FULL_CV_RESULTS.md).

The previously reported 0.90/0.86 "5-fold" headline remains **withdrawn**; the
artifacts behind it were removed from the repository. See
[`RESULTS_PROVENANCE.md`](RESULTS_PROVENANCE.md) (Tier 3).

### Data Preprocessing

1. **Resize**: 256×256 pixels
2. **Normalization**: ImageNet mean/std
3. **Augmentation** (training only):
   - Random horizontal flip
   - Color jitter (brightness, contrast, saturation)
   - Gaussian noise injection

---

## Evaluation Results

### Cross-Validation Performance — full leave-videos-out CholecSeg8k benchmark

| Architecture | Instrument IoU mean ± SD | 95% CI IoU | Instrument Dice mean ± SD | 95% CI Dice |
|---|---:|---:|---:|---:|
| U-Net | 0.7309 ± 0.0294 | 0.7051–0.7567 | 0.8443 ± 0.0196 | 0.8271–0.8614 |
| DeepLabV3-ResNet50 | 0.7574 ± 0.0426 | 0.7200–0.7948 | 0.8614 ± 0.0278 | 0.8370–0.8858 |

DeepLabV3-ResNet50 is numerically higher, but the paired fold-level comparison is
not statistically significant (IoU p = 0.206237; Dice p = 0.204974). Evidence:
`outputs/runpod_full/comparative/comparison.json` and
`outputs/runpod_full/comparative/cross_validation_results.json`.

> The older 0.90/0.86 cross-validation claim remains retracted and should not be
> cited.

### Re-verifiable small-sample sanity runs

These are the only metrics currently backed by a committed evidence packet. They
are tiny (4 validation frames) and are **not** a generalization result.

| Run | Instrument IoU | Instrument Dice | Evidence packet |
|-----|----------------|-----------------|-----------------|
| `run_cholecseg_video01_test_*` | 0.710 | 0.831 | `outputs/run_cholecseg_video01_test_20260126_223222/metrics.json` |
| `remediation_run` | 0.589 | 0.741 | `outputs/remediation_run/metrics.json` |

### Cross-Video Generalization

Older exploratory Video01/Video80 visualizations suggest domain sensitivity, but
the generated masks/videos behind the 4.55% / 13.07% coverage figures are not
committed. Therefore those figures are **qualitative only** and should not be
cited as quantitative evidence.

To make this section citable, regenerate masks for the target videos and run:

```bash
python scripts/analyze_mask_statistics.py   --generated-dir outputs/generated/video01   --output-json outputs/domain_shift/video01_mask_statistics.json   --seed 1337

python scripts/analyze_mask_statistics.py   --generated-dir outputs/generated/video80   --output-json outputs/domain_shift/video80_mask_statistics.json   --seed 1337
```

Commit the JSON outputs, command/seed, and source-model provenance alongside any
coverage table.

> ℹ️ **Provenance caveat:** these Video01/Video80 coverage figures come from an
> exploratory development run and are **not** backed by a committed evidence
> packet. Treat them as qualitative illustration only. To promote them to a
> citable result, regenerate with `scripts/analyze_mask_statistics.py` and commit
> the JSON output plus the seed/command (see `REMEDIATION_PLAN.md`, item B3).

---

## Limitations

### Technical Limitations

1. **Single Procedure Type**: Trained exclusively on cholecystectomy procedures
2. **Binary Classification**: Does not distinguish between instrument types
3. **Resolution Constraint**: Optimized for 256×256, may lose detail at higher resolutions
4. **Temporal Independence**: No temporal modeling across video frames

### Generalization Limitations

1. **Domain Shift**: Significant performance degradation on:
   - Different surgical procedures (gastrectomy, colorectal)
   - Different camera systems or lighting conditions
   - Different surgical teams or institutions

2. **Instrument Coverage**: Limited to:
   - Grasper forceps
   - L-hook electrocautery
   - Does not include: staplers, clip appliers, suction/irrigation

3. **Edge Cases**: Known challenges with:
   - Smoke/vapor occlusion
   - Specular reflections
   - Instrument overlap
   - Extreme motion blur

### Data Limitations

- Single dataset source (Cholec80/CholecSeg8k)
- French hospital system only
- 2014-2016 video capture equipment
- No external validation set

---

## Ethical Considerations

### Privacy and Data Protection

- Uses de-identified public research data only
- No patient identifiable information in model or training
- Dataset complies with original IRB approval from source institution

### Potential Harms

1. **Misuse Risk**: Model outputs could be misinterpreted as clinical recommendations
2. **Overconfidence**: High accuracy on limited domain may create false confidence
3. **Automation Bias**: Risk of over-reliance on model predictions in clinical research

### Mitigation Strategies

- Clear documentation that this is a research tool only
- Explicit warnings against clinical deployment
- Transparency about limitations and failure modes
- Open-source release for academic scrutiny

### Regulatory Status

| Jurisdiction | Status |
|--------------|--------|
| FDA (USA) | Not submitted; not a medical device |
| CE Mark (EU) | Not applicable; research use only |
| HIPAA | Compliant (no PHI in training data) |

---

## Usage

### Loading the Model

```python
from surgical_segmentation.models import InstrumentSegmentationModel
import torch

# Initialize model
model = InstrumentSegmentationModel(num_classes=2)

# Load trained weights
# Legacy checkpoint only; not the validated full-CV benchmark model.
model.load_state_dict(torch.load("outputs/models/instrument_segmentation_model.pth"))
model.eval()
```

### Inference

```python
from PIL import Image
from torchvision import transforms

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load and preprocess image
image = Image.open("surgical_frame.png").convert("RGB")
input_tensor = transform(image).unsqueeze(0)

# Inference
with torch.no_grad():
    output = model(input_tensor)
    prediction = torch.argmax(output, dim=1).squeeze().numpy()

# prediction is now a 256x256 array where:
# 0 = background
# 1 = instrument
```

### Command Line

```bash
# Train model
train-segmentation --frame-dir data/frames --mask-dir data/masks

# Evaluate model
# Legacy checkpoint only; not the validated full-CV benchmark model.
evaluate-model --model-path outputs/models/instrument_segmentation_model.pth
```

---

## Citation

If you use this model in your research, please cite:

```bibtex
@software{dressler2025surgical,
  author = {Dressler, Maximilian Herbert},
  title = {Surgical Instrument Segmentation using Deep Learning},
  year = {2025},
  url = {https://github.com/Herbert-Research/surgical-instrument-segmentation},
  version = {0.1.0}
}
```

### Related Publications

- CholecSeg8k Dataset: Hong et al., "CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80"
- DeepLabV3: Chen et al., "Rethinking Atrous Convolution for Semantic Image Segmentation"

---

## Model Card Authors

- **Maximilian Herbert Dressler** - Primary author and developer

## Model Card Contact

For questions or feedback about this model card:
- GitHub Issues: https://github.com/Herbert-Research/surgical-instrument-segmentation/issues

---

*Last Updated: 2025*
