#!/usr/bin/env python3
"""Level 1: Train a single model, save checkpoint, evaluate per-image,
generate overlays (including failure cases), and compute bootstrap CI.

Usage (on RunPod after data preparation):
    PYTHONPATH=src python scripts/train_and_evaluate_full.py \
        --frame-dir data/full_dataset/frames \
        --mask-dir data/full_dataset/masks \
        --output-dir outputs/level1 \
        --architecture deeplabv3 \
        --epochs 15 \
        --seed 42

Produces:
    outputs/level1/
        model_checkpoint.pth        # Deployable weights
        metrics.json                # Per-image + aggregate metrics
        splits.json                 # Video-level train/val/test split
        overlays/                   # Overlay PNGs (success + failure)
        config_used.yaml            # Exact config
        command.txt                 # Exact CLI
        environment.txt             # pip freeze + nvidia-smi
        git_sha.txt                 # Git SHA if available
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def get_video_id(filename: str) -> str:
    """Extract video ID from CholecSeg8k filename like 'video01_frame_000000.png'."""
    parts = filename.split("_")
    return parts[0] if parts else filename


def build_video_split(
    frame_dir: Path, seed: int = 42
) -> dict[str, list[str]]:
    """Build a video-level train/val/test split.

    Test: 3 videos (never seen in training)
    Val: 2 videos (for early stopping)
    Train: remaining videos
    """
    all_frames = sorted(f.name for f in frame_dir.glob("*.png") if "frame" in f.name)
    video_groups: dict[str, list[str]] = {}
    for fname in all_frames:
        vid = get_video_id(fname)
        video_groups.setdefault(vid, []).append(fname)

    videos = sorted(video_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(videos)

    # Test: 3 videos, Val: 2 videos, Train: rest
    test_videos = sorted(videos[:3])
    val_videos = sorted(videos[3:5])
    train_videos = sorted(videos[5:])

    return {
        "strategy": "video-level (no frame leakage)",
        "seed": seed,
        "train_videos": train_videos,
        "val_videos": val_videos,
        "test_videos": test_videos,
        "train_frames": sum(len(video_groups[v]) for v in train_videos),
        "val_frames": sum(len(video_groups[v]) for v in val_videos),
        "test_frames": sum(len(video_groups[v]) for v in test_videos),
        "video_frame_counts": {v: len(video_groups[v]) for v in videos},
    }


def get_indices_for_videos(
    dataset_filenames: list[str], target_videos: list[str]
) -> list[int]:
    """Get dataset indices for frames belonging to specific videos."""
    target_set = set(target_videos)
    return [i for i, fname in enumerate(dataset_filenames) if get_video_id(fname) in target_set]


def get_model(architecture: str, num_classes: int = 2) -> nn.Module:
    from surgical_segmentation.models import InstrumentSegmentationModel, UNet

    if architecture == "unet":
        return UNet(n_channels=3, n_classes=num_classes, bilinear=True)
    elif architecture == "deeplabv3":
        return InstrumentSegmentationModel(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    model.train()
    total_loss = 0.0
    for frames, masks in tqdm(dataloader, desc="Training", leave=False):
        frames = frames.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(frames)
        if isinstance(outputs, dict):
            outputs = outputs["out"]
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate_per_image(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    dataset_filenames: list[str],
    indices: list[int],
) -> dict[str, Any]:
    """Evaluate per-image and compute micro + macro IoU/Dice."""
    model.eval()
    per_image = []
    # Micro accumulators
    TP = FP = FN = TN = 0
    img_idx = 0

    with torch.no_grad():
        for frames, masks in tqdm(dataloader, desc="Evaluating", leave=False):
            frames = frames.to(device, non_blocking=True)
            outputs = model(frames)
            if isinstance(outputs, dict):
                outputs = outputs["out"]
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            masks_np = masks.cpu().numpy()

            for j in range(preds.shape[0]):
                pred_binary = preds[j] == 1
                gt_binary = masks_np[j] == 1

                tp = int(np.logical_and(pred_binary, gt_binary).sum())
                fp = int(np.logical_and(pred_binary, ~gt_binary).sum())
                fn = int(np.logical_and(~pred_binary, gt_binary).sum())
                tn = int(np.logical_and(~pred_binary, ~gt_binary).sum())

                TP += tp
                FP += fp
                FN += fn
                TN += tn

                iou_i = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
                dice_i = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
                prec_i = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
                rec_i = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

                frame_name = dataset_filenames[indices[img_idx]] if img_idx < len(indices) else f"frame_{img_idx}"
                per_image.append({
                    "frame": frame_name,
                    "iou": iou_i,
                    "dice": dice_i,
                    "precision": prec_i,
                    "recall": rec_i,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "instrument_coverage_pct": float(np.sum(gt_binary)) / gt_binary.size * 100,
                })
                img_idx += 1

    # Micro metrics (pixel-pooled)
    micro_iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
    micro_dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    micro_precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    micro_recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    pixel_accuracy = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0.0

    # Macro metrics (mean over per-image)
    valid = [x for x in per_image if x["iou"] == x["iou"]]  # drop NaN
    macro_iou = sum(x["iou"] for x in valid) / len(valid) if valid else 0.0
    macro_dice = sum(x["dice"] for x in valid) / len(valid) if valid else 0.0
    macro_precision = sum(x["precision"] for x in valid) / len(valid) if valid else 0.0
    macro_recall = sum(x["recall"] for x in valid) / len(valid) if valid else 0.0

    return {
        "dataset": "CholecSeg8k",
        "task": "binary instrument segmentation",
        "n_frames": len(per_image),
        "n_valid_frames": len(valid),
        "micro_iou": micro_iou,
        "micro_dice": micro_dice,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "pixel_accuracy": pixel_accuracy,
        "macro_iou": macro_iou,
        "macro_dice": macro_dice,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "headline_metric": "macro_iou",
        "headline_note": "macro = mean over per-image IoUs; micro = pixel-pooled across all frames",
        "micro_confusion": {"TP": TP, "FP": FP, "FN": FN, "TN": TN},
        "per_image": per_image,
    }


def bootstrap_ci(
    per_image: list[dict], metric: str = "iou", n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    """Compute 95% bootstrap CI over per-image metrics."""
    rng = np.random.RandomState(seed)
    values = np.array([x[metric] for x in per_image if x[metric] == x[metric]])  # drop NaN
    if len(values) == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n": 0}

    boot_means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_boot)
    ])
    return {
        "mean": float(values.mean()),
        "ci_lower": float(np.percentile(boot_means, 2.5)),
        "ci_upper": float(np.percentile(boot_means, 97.5)),
        "n": int(len(values)),
        "n_bootstrap": n_boot,
    }


def generate_overlays(
    model: nn.Module,
    dataset: Any,
    indices: list[int],
    per_image: list[dict],
    output_dir: Path,
    device: str,
    n_best: int = 5,
    n_worst: int = 5,
    n_random: int = 5,
) -> None:
    """Generate overlay images for best, worst, and random cases."""
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    # Sort by IoU
    valid_with_idx = [(i, x) for i, x in enumerate(per_image) if x["iou"] == x["iou"]]
    valid_with_idx.sort(key=lambda t: t[1]["iou"])

    # Worst (failure cases), best (success cases), random
    worst_indices = [t[0] for t in valid_with_idx[:n_worst]]
    best_indices = [t[0] for t in valid_with_idx[-n_best:]]
    rng = random.Random(42)
    mid = valid_with_idx[len(valid_with_idx) // 4 : 3 * len(valid_with_idx) // 4]
    random_indices = [t[0] for t in rng.sample(mid, min(n_random, len(mid)))]

    model.eval()
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for category, idx_list in [("failure", worst_indices), ("success", best_indices), ("random", random_indices)]:
        for rank, pi_idx in enumerate(idx_list):
            ds_idx = indices[pi_idx]
            frame_img, mask_gt = dataset[ds_idx]

            # Get frame as PIL for overlay
            frame_path = dataset.frame_paths[ds_idx] if hasattr(dataset, "frame_paths") else None
            if frame_path and Path(frame_path).exists():
                pil_frame = Image.open(frame_path).convert("RGB").resize((256, 256))
            else:
                # Denormalize tensor
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                denorm = frame_img * std + mean
                denorm = denorm.clamp(0, 1)
                pil_frame = transforms.ToPILImage()(denorm)

            # Predict
            with torch.no_grad():
                inp = frame_img.unsqueeze(0).to(device)
                out = model(inp)
                if isinstance(out, dict):
                    out = out["out"]
                pred = torch.argmax(out, dim=1).squeeze().cpu().numpy()

            # Build overlay
            frame_np = np.array(pil_frame)
            if isinstance(mask_gt, torch.Tensor):
                gt_np = mask_gt.cpu().numpy()
            else:
                gt_np = np.array(mask_gt)
            # Resize pred/gt to frame size if needed
            if pred.shape != frame_np.shape[:2]:
                from PIL import Image as PILImage
                pred = np.array(PILImage.fromarray(pred.astype(np.uint8)).resize(
                    (frame_np.shape[1], frame_np.shape[0]), PILImage.NEAREST))
            if gt_np.shape != frame_np.shape[:2]:
                from PIL import Image as PILImage
                gt_np = np.array(PILImage.fromarray(gt_np.astype(np.uint8)).resize(
                    (frame_np.shape[1], frame_np.shape[0]), PILImage.NEAREST))

            overlay = frame_np.copy()
            # Green = TP, Red = FP, Blue = FN
            tp_mask = (pred == 1) & (gt_np == 1)
            fp_mask = (pred == 1) & (gt_np == 0)
            fn_mask = (pred == 0) & (gt_np == 1)

            overlay[tp_mask] = (overlay[tp_mask] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
            overlay[fp_mask] = (overlay[fp_mask] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
            overlay[fn_mask] = (overlay[fn_mask] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)

            info = per_image[pi_idx]
            frame_stem = Path(info["frame"]).stem
            fname = f"{category}_{rank:02d}_iou{info['iou']:.3f}_{frame_stem}"
            Image.fromarray(overlay).save(overlay_dir / f"{fname}.png")

    # Write legend
    (overlay_dir / "LEGEND.md").write_text(
        "# Overlay Color Legend\n\n"
        "- **Green** = True Positive (correctly detected instrument)\n"
        "- **Red** = False Positive (predicted instrument where there is none)\n"
        "- **Blue** = False Negative (missed instrument)\n\n"
        "Files are named: `{category}_{rank}_iou{score}_{frame}.png`\n"
        "- `failure_*` = worst IoU (most errors)\n"
        "- `success_*` = best IoU\n"
        "- `random_*` = representative middle cases\n"
    )
    print(f"✓ Generated {n_best + n_worst + n_random} overlays in {overlay_dir}")


def save_environment(output_dir: Path) -> None:
    """Save environment info."""
    env_lines = []
    try:
        env_lines.append(subprocess.check_output(["nvidia-smi"], text=True, timeout=10))
    except Exception:
        env_lines.append("nvidia-smi: unavailable")
    try:
        env_lines.append(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=30))
    except Exception:
        env_lines.append("pip freeze: unavailable")

    env_lines.insert(0, f"Python: {sys.version}")
    env_lines.insert(1, f"PyTorch: {torch.__version__}")
    env_lines.insert(2, f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        env_lines.insert(3, f"GPU: {torch.cuda.get_device_name(0)}")

    (output_dir / "environment.txt").write_text("\n".join(env_lines))

    # Git SHA
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=5).strip()
    except Exception:
        sha = "unavailable"
    (output_dir / "git_sha.txt").write_text(sha)


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 1: Train, evaluate per-image, generate overlays")
    parser.add_argument("--frame-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/level1"))
    parser.add_argument("--architecture", default="deeplabv3", choices=["unet", "deeplabv3"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-only", type=Path, default=None, help="Skip training, load this checkpoint")
    args = parser.parse_args()

    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save command
    (output_dir / "command.txt").write_text(" ".join(sys.argv))

    # Import dataset
    try:
        from surgical_segmentation import SurgicalDataset
    except ModuleNotFoundError:
        # Fallback for packaging/editable-install edge cases on ephemeral GPU boxes.
        from surgical_segmentation.datasets.surgical_dataset import SurgicalDataset
    from surgical_segmentation.training.trainer import IMAGENET_MEAN, IMAGENET_STD

    # Build transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Build dataset (full)
    full_dataset = SurgicalDataset(
        frame_dir=str(args.frame_dir),
        mask_dir=str(args.mask_dir),
        transform=val_transform,
    )

    # Get filenames
    if hasattr(full_dataset, "frame_paths"):
        filenames = [Path(p).name for p in full_dataset.frame_paths]
    elif hasattr(full_dataset, "frames"):
        filenames = [Path(p).name for p in full_dataset.frames]
    else:
        filenames = [f"frame_{i:06d}.png" for i in range(len(full_dataset))]

    # Build video-level split
    split = build_video_split(args.frame_dir, seed=args.seed)
    print(f"\n{'='*60}")
    print(f"VIDEO-LEVEL SPLIT (seed={args.seed})")
    print(f"{'='*60}")
    print(f"Train: {split['train_videos']} ({split['train_frames']} frames)")
    print(f"Val:   {split['val_videos']} ({split['val_frames']} frames)")
    print(f"Test:  {split['test_videos']} ({split['test_frames']} frames)")

    train_indices = get_indices_for_videos(filenames, split["train_videos"])
    val_indices = get_indices_for_videos(filenames, split["val_videos"])
    test_indices = get_indices_for_videos(filenames, split["test_videos"])

    # Save split
    split["test_annotated_frames"] = len(test_indices)
    (output_dir / "splits.json").write_text(json.dumps(split, indent=2))

    if args.eval_only:
        # Load existing checkpoint
        print(f"\nLoading checkpoint: {args.eval_only}")
        model = get_model(args.architecture)
        model.load_state_dict(torch.load(args.eval_only, map_location=args.device))
        model = model.to(args.device)
    else:
        # Train
        print(f"\n{'='*60}")
        print(f"TRAINING: {args.architecture}, {args.epochs} epochs")
        print(f"{'='*60}")

        # Create training dataset with augmentation
        train_dataset = SurgicalDataset(
            frame_dir=str(args.frame_dir),
            mask_dir=str(args.mask_dir),
            transform=train_transform,
        )
        val_dataset = full_dataset  # uses val_transform

        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(val_dataset, val_indices)

        train_loader = DataLoader(
            train_subset, batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_subset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )

        model = get_model(args.architecture).to(args.device)
        class_weights = torch.tensor([1.0, 3.0], dtype=torch.float32, device=args.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        best_val_iou = 0.0
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.device)
            # Quick val eval
            model.eval()
            val_tp = val_fp = val_fn = 0
            with torch.no_grad():
                for frames, masks in val_loader:
                    frames = frames.to(args.device, non_blocking=True)
                    outputs = model(frames)
                    if isinstance(outputs, dict):
                        outputs = outputs["out"]
                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    masks_np = masks.cpu().numpy()
                    val_tp += int(((preds == 1) & (masks_np == 1)).sum())
                    val_fp += int(((preds == 1) & (masks_np == 0)).sum())
                    val_fn += int(((preds == 0) & (masks_np == 1)).sum())

            val_iou = val_tp / (val_tp + val_fp + val_fn) if (val_tp + val_fp + val_fn) > 0 else 0.0
            print(f"Epoch {epoch}/{args.epochs}: loss={train_loss:.4f}, val_iou={val_iou:.4f}")

            if val_iou > best_val_iou:
                best_val_iou = val_iou
                torch.save(model.state_dict(), output_dir / "model_checkpoint.pth")
                print(f"  ✓ New best val IoU: {val_iou:.4f}")

        # Load best checkpoint
        model.load_state_dict(torch.load(output_dir / "model_checkpoint.pth", map_location=args.device))
        print(f"\n✓ Training complete. Best val IoU: {best_val_iou:.4f}")
        print(f"  Checkpoint: {output_dir / 'model_checkpoint.pth'}")
        print(f"  Size: {(output_dir / 'model_checkpoint.pth').stat().st_size / 1e6:.1f} MB")

    # Evaluate on TEST set per-image
    print(f"\n{'='*60}")
    print(f"EVALUATION: {len(test_indices)} test frames from {split['test_videos']}")
    print(f"{'='*60}")

    test_subset = Subset(full_dataset, test_indices)
    test_loader = DataLoader(
        test_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    metrics = evaluate_per_image(model, test_loader, args.device, filenames, test_indices)

    # Bootstrap CI
    print("\nComputing bootstrap CI...")
    ci_iou = bootstrap_ci(metrics["per_image"], "iou")
    ci_dice = bootstrap_ci(metrics["per_image"], "dice")
    metrics["bootstrap_ci"] = {
        "iou": ci_iou,
        "dice": ci_dice,
    }

    # Save metrics
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"  N (test frames): {metrics['n_frames']}")
    print(f"  Micro IoU:  {metrics['micro_iou']:.4f}")
    print(f"  Macro IoU:  {metrics['macro_iou']:.4f} (95% CI [{ci_iou['ci_lower']:.4f}, {ci_iou['ci_upper']:.4f}])")
    print(f"  Micro Dice: {metrics['micro_dice']:.4f}")
    print(f"  Macro Dice: {metrics['macro_dice']:.4f} (95% CI [{ci_dice['ci_lower']:.4f}, {ci_dice['ci_upper']:.4f}])")
    print(f"  Precision:  {metrics['micro_precision']:.4f} (micro), {metrics['macro_precision']:.4f} (macro)")
    print(f"  Recall:     {metrics['micro_recall']:.4f} (micro), {metrics['macro_recall']:.4f} (macro)")
    print(f"  Pixel accuracy: {metrics['pixel_accuracy']:.4f}")

    # Generate overlays
    print("\nGenerating overlays...")
    generate_overlays(model, full_dataset, test_indices, metrics["per_image"], output_dir, args.device)

    # Save config
    config = {
        "architecture": args.architecture,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_videos": split["train_videos"],
        "val_videos": split["val_videos"],
        "test_videos": split["test_videos"],
        "class_weights": [1.0, 3.0],
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "input_size": [256, 256],
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    import yaml
    (output_dir / "config_used.yaml").write_text(yaml.dump(config, default_flow_style=False))

    # Save environment
    save_environment(output_dir)

    # Dataset manifest (SHA-256 for test frames+masks)
    print("\nBuilding dataset manifest for test frames...")
    manifest = {}
    for pi in metrics["per_image"][:50]:  # First 50 for manifest (full is huge)
        fname = pi["frame"]
        frame_path = args.frame_dir / fname
        mask_fname = fname.replace("_frame_", "_mask_")
        mask_path = args.mask_dir / mask_fname
        if frame_path.exists():
            manifest[fname] = sha256_file(frame_path)
        if mask_path.exists():
            manifest[mask_fname] = sha256_file(mask_path)
    (output_dir / "dataset_manifest_sample.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✓ Level 1 complete. All artifacts in: {output_dir}")


if __name__ == "__main__":
    main()
