"""
Laparoscopic Instrument Segmentation using Deep Learning
Author: Maximilian Dressler
Purpose: Automated surgical instrument segmentation for laparoscopic surgery
         quality assessment. Technical foundation for procedure-specific
         applications including gastrectomy, cholecystectomy, and other
         minimally invasive procedures.
"""

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np


def _load_dependency(module_name: str) -> Any:
    """
    Dynamically import a dependency so Pylance doesn't flag missing modules.
    Raises a helpful error if the package is unavailable at runtime.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Missing required dependency '{module_name}'. "
            "Install project requirements via `pip install -r requirements.txt`."
        ) from exc


torch: Any = _load_dependency("torch")
nn: Any = torch.nn
torchvision: Any = _load_dependency("torchvision")
transforms = torchvision.transforms


NUM_CLASSES = 2  # Background + all instruments (binary segmentation)
CLASS_NAMES = ["background", "instrument"]
DEFAULT_DATA_SEED = 42
TOTAL_SYNTHETIC_FRAMES = 20
INSTRUMENT_CLASS_WEIGHT = 3.0
DEFAULT_FRAME_DIR = Path("data/sample_frames")
DEFAULT_MASK_DIR = Path("data/masks")
DEFAULT_PRED_DIR = Path("data/preds")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
FIGURES_DIR = Path("outputs/figures")
MODELS_DIR = Path("outputs/models")
TRAINING_LOSS_PATH = FIGURES_DIR / "training_loss.png"
SEGMENTATION_FIG_PATH = FIGURES_DIR / "segmentation_results.png"
DEFAULT_MODEL_PATH = MODELS_DIR / "instrument_segmentation_model.pth"
WEIGHTS_MANIFEST_PATH = MODELS_DIR / "pretrained_weights.json"


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Surgical instrument segmentation demo")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--frame-dir",
        type=Path,
        default=None,
        help="Directory containing RGB frames (default: data/sample_frames)",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="Directory containing mask PNGs (default: data/masks)",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=None,
        help="Directory where prediction PNGs will be written",
    )
    parser.add_argument(
        "--skip-synthetic",
        action="store_true",
        help="Do not create synthetic data even if frame/mask dirs are empty",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config file)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for training (overrides config file)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate (overrides config file)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Weight decay for optimizer (overrides config file)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader worker processes (overrides config file)",
    )
    pin_memory_group = parser.add_mutually_exclusive_group()
    pin_memory_group.add_argument(
        "--pin-memory",
        dest="pin_memory",
        action="store_true",
        help="Pin memory for DataLoader (overrides config file)",
    )
    pin_memory_group.add_argument(
        "--no-pin-memory",
        dest="pin_memory",
        action="store_false",
        help="Disable pinned memory in DataLoader (overrides config file)",
    )
    parser.set_defaults(pin_memory=None)
    parser.add_argument(
        "--train-split",
        type=float,
        default=None,
        help="Fraction of data used for training (overrides config file)",
    )
    augment_group = parser.add_mutually_exclusive_group()
    augment_group.add_argument(
        "--augment",
        dest="augment",
        action="store_true",
        help="Enable training augmentations (overrides config file)",
    )
    augment_group.add_argument(
        "--no-augment",
        dest="augment",
        action="store_false",
        help="Disable training augmentations (overrides config file)",
    )
    parser.set_defaults(augment=None)
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Square image size for resizing (overrides config file)",
    )
    return parser.parse_args()


# Backward-compatible re-exports from refactored modules
from surgical_segmentation.training.transforms import AdditiveGaussianNoise  # noqa: E402
from surgical_segmentation.training.data_synthesis import (  # noqa: E402
    create_synthetic_surgical_frames,
)
from surgical_segmentation.training.engine import (  # noqa: E402
    _worker_init_fn,
    seed_everything,
    train_model,
)
from surgical_segmentation.training.evaluation_runner import evaluate_model  # noqa: E402

# Project imports
from surgical_segmentation.datasets import SurgicalDataset  # noqa: E402
from surgical_segmentation.evaluation.metrics import (  # noqa: E402
    compute_metrics_from_cm,
    confusion_matrix_multiclass,
)
from surgical_segmentation.models.deeplabv3 import InstrumentSegmentationModel  # noqa: E402
from surgical_segmentation.utils.config import Config, load_config  # noqa: E402


def load_training_config(
    config_path: Optional[Path] = None, cli_overrides: Optional[dict] = None
) -> Config:
    """
    Load training configuration from YAML file with CLI overrides.

    Centralizes configuration management by loading from a YAML file and
    applying any command-line overrides. This enables reproducible experiments
    while still allowing quick parameter adjustments via CLI.

    Args:
        config_path: Path to YAML configuration file. If None, uses the
                     default configuration from config/default.yaml.
        cli_overrides: Dictionary of CLI arguments to override config values.
                       Keys should match config attributes (e.g., "epochs").
                       None values are ignored.

    Returns:
        Config: Validated configuration object with all parameters.

    Example:
        >>> config = load_training_config(
        ...     config_path=Path("config/experiment_01.yaml"),
        ...     cli_overrides={"epochs": 30, "batch_size": 8}
        ... )
        >>> print(config.training.epochs)  # 30 (from CLI override)
    """
    # Build override dict for config loader
    overrides = {}
    if cli_overrides:
        if cli_overrides.get("epochs") is not None:
            overrides["training.epochs"] = cli_overrides["epochs"]
        if cli_overrides.get("batch_size") is not None:
            overrides["training.batch_size"] = cli_overrides["batch_size"]
        if cli_overrides.get("learning_rate") is not None:
            overrides["training.learning_rate"] = cli_overrides["learning_rate"]
        if cli_overrides.get("weight_decay") is not None:
            overrides["training.weight_decay"] = cli_overrides["weight_decay"]
        if cli_overrides.get("num_workers") is not None:
            overrides["training.num_workers"] = cli_overrides["num_workers"]
        if cli_overrides.get("pin_memory") is not None:
            overrides["training.pin_memory"] = cli_overrides["pin_memory"]
        if cli_overrides.get("train_split") is not None:
            overrides["data.train_split"] = cli_overrides["train_split"]
        if cli_overrides.get("augment") is not None:
            overrides["data.augment"] = cli_overrides["augment"]
        if cli_overrides.get("image_size") is not None:
            overrides["data.image_size"] = cli_overrides["image_size"]

    config = load_config(config_path, override=overrides if overrides else None)
    return config


def main():
    """
    Main execution pipeline for surgical instrument segmentation.

    Orchestrates the complete training and evaluation workflow:
    1. Parse command-line arguments for data paths
    2. Generate synthetic data if needed (for demo purposes)
    3. Create train/validation split with proper transforms
    4. Train DeepLabV3 model with class-weighted loss
    5. Evaluate on validation set and generate visualizations
    6. Save trained model weights

    Command Line Arguments:
        --frame-dir: Directory containing RGB frames (default: data/sample_frames)
        --mask-dir: Directory containing mask PNGs (default: data/masks)
        --prediction-dir: Directory for prediction outputs (default: data/preds)
        --skip-synthetic: Don't create synthetic data if dirs are empty

    Output Files:
        - outputs/figures/training_loss.png: Learning curve visualization
        - outputs/figures/segmentation_results.png: Visual comparison
        - outputs/models/instrument_segmentation_model.pth: Trained weights
        - data/preds/*.png: Per-frame prediction masks

    Example:
        # Train on default synthetic data
        $ python -m surgical_segmentation.training.trainer

        # Train on custom dataset
        $ python -m surgical_segmentation.training.trainer \
            --frame-dir datasets/Cholec80/sample_frames \
            --mask-dir datasets/Cholec80/masks

    Pipeline Details:
        - Data split: 80% train, 20% validation
        - Training augmentation: ColorJitter, GaussianNoise
        - Evaluation: IoU, Dice, Precision, Recall per class
        - Training: 15 epochs, Adam optimizer, lr=0.001

    Raises:
        FileNotFoundError: If frame_dir contains no PNG files.
        RuntimeError: If fewer than 2 frames available for split.
    """

    print("Surgical Instrument Segmentation Pipeline")
    print("=" * 70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print("=" * 70)

    args = parse_cli_args()
    cli_overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "train_split": args.train_split,
        "augment": args.augment,
        "image_size": args.image_size,
    }
    config = load_training_config(args.config, cli_overrides=cli_overrides)

    frame_dir = (args.frame_dir or Path(config.paths.frame_dir)).resolve()
    mask_dir = (args.mask_dir or Path(config.paths.mask_dir)).resolve()
    prediction_dir = (args.prediction_dir or Path(config.paths.predictions_dir)).resolve()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    seed_everything(config.training.seed)
    data_created = False
    if not args.skip_synthetic:
        data_created = create_synthetic_surgical_frames(frame_dir, mask_dir)

    image_size = config.data.image_size
    normalize_mean = config.data.normalize.mean
    normalize_std = config.data.normalize.std
    color_jitter = config.augmentation.color_jitter

    if config.data.augment:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.ColorJitter(
                    brightness=color_jitter.brightness,
                    contrast=color_jitter.contrast,
                    saturation=color_jitter.saturation,
                    hue=color_jitter.hue,
                ),
                AdditiveGaussianNoise(std=config.augmentation.gaussian_noise_std),
                transforms.Normalize(mean=normalize_mean, std=normalize_std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=normalize_mean, std=normalize_std),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std),
        ]
    )

    all_frames = sorted(p.name for p in frame_dir.glob("*.png"))
    if not all_frames:
        raise FileNotFoundError(
            f"No frames found in {frame_dir}. Provide --frame-dir pointing to your"
            " dataset (e.g., datasets/Cholec80/sample_frames)."
        )

    total_frames = len(all_frames)
    if total_frames < 2:
        raise RuntimeError(
            "Need at least two frames to create a train/validation split. Add more"
            " data or keep the synthetic set intact."
        )

    if not 0 < config.data.train_split < 1:
        raise ValueError(
            "train_split must be a float between 0 and 1 (exclusive). "
            f"Got {config.data.train_split}."
        )

    rng = np.random.default_rng(DEFAULT_DATA_SEED)
    rng.shuffle(all_frames)

    val_size = max(1, int(round(total_frames * (1 - config.data.train_split))))
    train_size = total_frames - val_size
    if train_size == 0:
        train_size = total_frames - 1
        val_size = 1

    train_frames = all_frames[:train_size]
    val_frames = all_frames[train_size:]

    train_dataset = SurgicalDataset(
        frame_dir=str(frame_dir),
        mask_dir=str(mask_dir),
        transform=train_transform,
        augment=config.data.augment,
        file_list=train_frames,
    )
    val_dataset = SurgicalDataset(
        frame_dir=str(frame_dir),
        mask_dir=str(mask_dir),
        transform=eval_transform,
        augment=False,
        file_list=val_frames,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        worker_init_fn=_worker_init_fn,
    )

    print("\nDataset Summary:")
    print(f"  - Total frames: {total_frames}")
    print(f"  - Training frames: {len(train_dataset)} (augmentations enabled)")
    print(f"  - Validation frames: {len(val_dataset)}")
    if not data_created:
        print("  - Note: Existing frames detected; synthetic generation skipped")

    model = InstrumentSegmentationModel(
        num_classes=config.model.num_classes,
        pretrained=config.model.pretrained,
    )

    weights_manifest = {
        "architecture": config.model.architecture,
        "pretrained": model.pretrained,
        "weights": model.weights_metadata,
    }
    WEIGHTS_MANIFEST_PATH.write_text(
        json.dumps(weights_manifest, indent=2),
        encoding="utf-8",
    )

    print("\nStarting training...")
    model, losses = train_model(
        model,
        train_loader,
        config=config,
    )

    fig = plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, "o-", linewidth=2, markersize=8)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training Loss Over Time", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(TRAINING_LOSS_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nEvaluating model on validation set...")
    evaluate_model(
        model,
        val_dataset,
        num_visual_samples=4,
        prediction_dir=prediction_dir,
    )

    torch.save(model.state_dict(), DEFAULT_MODEL_PATH)
    print(f"✓ Model saved: {DEFAULT_MODEL_PATH}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  - {SEGMENTATION_FIG_PATH} (visual comparison)")
    print(f"  - {TRAINING_LOSS_PATH} (learning curve)")
    print(f"  - {DEFAULT_MODEL_PATH} (trained weights)")
    print("\nClinical Applications:")
    print("  → Automated instrument tracking for objective skill assessment")
    print("  → Frame-by-frame segmentation enables surgical phase recognition")
    print("  → Foundation for real-time guidance systems across procedures")
    print("  → Extensible to gastrectomy, colorectal, and other laparoscopic surgeries")


if __name__ == "__main__":
    main()
