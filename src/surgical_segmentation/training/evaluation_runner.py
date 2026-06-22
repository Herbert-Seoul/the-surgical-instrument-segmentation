"""Model evaluation and visualization for surgical instrument segmentation."""

from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from surgical_segmentation.evaluation.metrics import (
    compute_metrics_from_cm,
    confusion_matrix_multiclass,
)
from surgical_segmentation.training.trainer import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    SEGMENTATION_FIG_PATH,
)


def evaluate_model(
    model: Any,
    dataset: Any,
    num_visual_samples: int = 4,
    prediction_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Evaluate segmentation model and generate visual comparison outputs.

    Performs comprehensive evaluation including:
    1. Computing aggregate metrics across all samples
    2. Generating side-by-side visualizations (frame, ground truth, prediction)
    3. Optionally exporting predicted masks for downstream analysis

    Args:
        model: Trained PyTorch segmentation model in eval mode.
        dataset: SurgicalDataset instance yielding (frame, mask) pairs.
        num_visual_samples: Number of samples to include in visualization.
                           Default: 4. Set to 0 to disable visualization.
        prediction_dir: Optional path to save predicted masks as PNG files.
                       If None, predictions are not saved to disk.

    Returns:
        Dict[str, np.ndarray]: Evaluation metrics dictionary containing:
            - 'precision', 'recall', 'iou', 'dice' (per-class arrays)
            - 'support' (pixels per class)
            - 'accuracy' (overall pixel accuracy)

    Side Effects:
        - Saves visualization to outputs/figures/segmentation_results.png
        - Optionally saves prediction masks to prediction_dir
        - Prints formatted metrics table to stdout

    Visualization Output:
        Creates a figure with num_visual_samples rows and 3 columns:
        - Column 1: Original frame (denormalized from ImageNet stats)
        - Column 2: Ground truth segmentation mask
        - Column 3: Model prediction with IoU/Dice scores

    Example:
        >>> model = InstrumentSegmentationModel(num_classes=2)
        >>> model.load_state_dict(torch.load('model.pth'))
        >>> metrics = evaluate_model(
        ...     model,
        ...     val_dataset,
        ...     num_visual_samples=6,
        ...     prediction_dir=Path('outputs/predictions')
        ... )
        >>> print(f"Mean IoU: {metrics['iou'][1]:.3f}")

    Note:
        Evaluation runs in torch.no_grad() context to disable gradient
        computation for memory efficiency during inference.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    aggregate_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    num_visuals = min(num_visual_samples, len(dataset))
    fig = axes = None
    cmap = plt.get_cmap("viridis", NUM_CLASSES)

    if num_visuals > 0:
        fig, axes = plt.subplots(num_visuals, 3, figsize=(15, 4 * num_visuals))
        if num_visuals == 1:
            axes = np.expand_dims(axes, axis=0)

    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for idx in range(len(dataset)):
            frame, true_mask = dataset[idx]
            frame_batch = frame.unsqueeze(0).to(device)
            output = model(frame_batch)
            pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            true_np = true_mask.numpy().astype(np.uint8)

            aggregate_cm += confusion_matrix_multiclass(true_np, pred_mask, NUM_CLASSES)

            if prediction_dir is not None:
                frame_name = dataset.frames[idx]
                pred_name = frame_name.replace("frame", "mask")
                Image.fromarray(pred_mask).save(prediction_dir / pred_name)

            if idx < num_visuals and axes is not None:
                metrics = compute_metrics_from_cm(
                    confusion_matrix_multiclass(true_np, pred_mask, NUM_CLASSES)
                )
                instrument_iou = (
                    metrics["iou"][1:].mean() if NUM_CLASSES > 1 else float(metrics["iou"][0])
                )
                instrument_dice = (
                    metrics["dice"][1:].mean() if NUM_CLASSES > 1 else float(metrics["dice"][0])
                )

                frame_np = frame.permute(1, 2, 0).cpu().numpy()
                frame_np = (frame_np * IMAGENET_STD) + IMAGENET_MEAN
                frame_np = np.clip(frame_np, 0, 1)

                axes[idx, 0].imshow(frame_np)
                axes[idx, 0].set_title(f"Frame {idx+1}", fontweight="bold")
                axes[idx, 0].axis("off")

                axes[idx, 1].imshow(true_np, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1)
                axes[idx, 1].set_title("Ground Truth Mask", fontweight="bold")
                axes[idx, 1].axis("off")

                axes[idx, 2].imshow(pred_mask, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1)
                axes[idx, 2].set_title(
                    f"Prediction (IoU {instrument_iou:.3f}, Dice {instrument_dice:.3f})",
                    fontweight="bold",
                )
                axes[idx, 2].axis("off")

    metrics = compute_metrics_from_cm(aggregate_cm)
    mean_iou = metrics["iou"][1:].mean() if NUM_CLASSES > 1 else float(metrics["iou"][0])
    mean_dice = metrics["dice"][1:].mean() if NUM_CLASSES > 1 else float(metrics["dice"][0])

    if fig is not None:
        plt.tight_layout()
        plt.savefig(SEGMENTATION_FIG_PATH, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"\n{'='*70}")
    print("EVALUATION METRICS")
    print(f"{'='*70}")
    print(f"Overall accuracy: {metrics['accuracy']:.4f}")
    print(f"Mean IoU (instrument classes): {mean_iou:.4f}")
    print(f"Mean Dice (instrument classes): {mean_dice:.4f}")
    for idx, label in enumerate(CLASS_NAMES):
        print(
            f"  {label:>12} → IoU {metrics['iou'][idx]:.3f} | Dice {metrics['dice'][idx]:.3f} "
            f"| Precision {metrics['precision'][idx]:.3f} | Recall {metrics['recall'][idx]:.3f} "
            f"| n={int(metrics['support'][idx])}"
        )
    print(f"{'='*70}\n")

    if prediction_dir is not None:
        print(f"Saved per-frame predictions to: {prediction_dir}")

    return metrics
