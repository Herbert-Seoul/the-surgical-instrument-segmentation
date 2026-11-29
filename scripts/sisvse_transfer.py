#!/usr/bin/env python3
"""Level 2: SISVSE transfer experiment — zero-shot, fine-tuned, from-scratch.

Usage (on RunPod after data preparation):
    PYTHONPATH=src python scripts/sisvse_transfer.py \
        --sisvse-root data/sisvse/miccai2022_sisvse_dataset \
        --cholecseg-checkpoint outputs/level1/model_checkpoint.pth \
        --output-dir outputs/level2_transfer \
        --epochs 15 \
        --seed 42

Produces:
    outputs/level2_transfer/
        zero_shot/metrics.json          # CholecSeg8k model → SISVSE test
        zero_shot/overlays/             # Visual examples
        fine_tuned/metrics.json         # CholecSeg8k pretrained → SISVSE train → SISVSE test
        fine_tuned/model_checkpoint.pth
        fine_tuned/overlays/
        from_scratch/metrics.json       # ImageNet → SISVSE train → SISVSE test
        from_scratch/model_checkpoint.pth
        from_scratch/overlays/
        comparison_table.json           # Side-by-side comparison
        SISVSE_CARD.md                  # Dataset documentation
        TRANSFER_NOTES.md               # Failure-mode analysis
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# SISVSE instrument class IDs (1-23 + 30=TheOther_Instruments)
SISVSE_INSTRUMENT_IDS = set(range(1, 24)) | {30}
# SISVSE organ/tissue IDs (24-29 + 31=TheOther_Tissues) → background
SISVSE_BACKGROUND_IDS = {0, 24, 25, 26, 27, 28, 29, 31}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class SisvseDataset(Dataset):
    """SISVSE real surgical images with semantic masks → binary instrument segmentation."""

    def __init__(
        self,
        image_dir: Path,
        mask_dirs: list[Path],
        transform: transforms.Compose | None = None,
        target_size: tuple[int, int] = (480, 640),
        max_pairs: int | None = None,
    ):
        self.transform = transform
        self.target_size = target_size
        self.pairs: list[tuple[Path, Path]] = []

        # Collect image-mask pairs
        mask_stems: dict[str, Path] = {}
        for md in mask_dirs:
            for m in md.glob("*.png"):
                mask_stems[m.stem] = m

        for img_path in sorted(image_dir.glob("*.jpg")):
            if img_path.stem in mask_stems:
                self.pairs.append((img_path, mask_stems[img_path.stem]))

        if max_pairs is not None:
            self.pairs = self.pairs[:max_pairs]

        print(f"  SisvseDataset: {len(self.pairs)} image-mask pairs from {len(mask_dirs)} mask dirs")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        img = Image.open(img_path).convert("RGB").resize(
            (self.target_size[1], self.target_size[0]), Image.BILINEAR
        )
        mask = np.array(
            Image.open(mask_path).resize(
                (self.target_size[1], self.target_size[0]), Image.NEAREST
            )
        )

        # Remap to binary: instrument=1, background=0
        binary_mask = np.zeros_like(mask, dtype=np.int64)
        for cid in SISVSE_INSTRUMENT_IDS:
            binary_mask[mask == cid] = 1

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
            img = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)(img)

        return img, torch.from_numpy(binary_mask)


def get_model(architecture: str, num_classes: int = 2) -> nn.Module:
    from surgical_segmentation.models import InstrumentSegmentationModel, UNet

    if architecture == "unet":
        return UNet(n_channels=3, n_classes=num_classes, bilinear=True)
    elif architecture == "deeplabv3":
        return InstrumentSegmentationModel(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def evaluate_binary(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    dataset: SisvseDataset,
) -> dict:
    """Evaluate per-image and compute micro+macro IoU/Dice."""
    model.eval()
    per_image = []
    TP = FP = FN = TN = 0

    with torch.no_grad():
        idx = 0
        for frames, masks in tqdm(dataloader, desc="Evaluating", leave=False):
            frames = frames.to(device, non_blocking=True)
            outputs = model(frames)
            if isinstance(outputs, dict):
                outputs = outputs["out"]
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            masks_np = masks.cpu().numpy()

            for j in range(preds.shape[0]):
                p = preds[j] == 1
                g = masks_np[j] == 1
                tp = int((p & g).sum())
                fp = int((p & ~g).sum())
                fn = int((~p & g).sum())
                tn = int((~p & ~g).sum())
                TP += tp; FP += fp; FN += fn; TN += tn

                iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
                dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")

                fname = dataset.pairs[idx][0].name if idx < len(dataset.pairs) else f"frame_{idx}"
                per_image.append({
                    "frame": fname,
                    "iou": iou,
                    "dice": dice,
                    "instrument_coverage_pct": float(g.sum()) / g.size * 100,
                })
                idx += 1

    valid = [x for x in per_image if x["iou"] == x["iou"]]
    micro_iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
    micro_dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    macro_iou = sum(x["iou"] for x in valid) / len(valid) if valid else 0.0
    macro_dice = sum(x["dice"] for x in valid) / len(valid) if valid else 0.0

    # Bootstrap CI
    rng = np.random.RandomState(42)
    iou_vals = np.array([x["iou"] for x in valid])
    if len(iou_vals) > 0:
        boots = [rng.choice(iou_vals, len(iou_vals), replace=True).mean() for _ in range(10000)]
        ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    else:
        ci = (0.0, 0.0)

    return {
        "dataset": "SISVSE (real surgical, binary instrument)",
        "n_frames": len(per_image),
        "micro_iou": micro_iou,
        "micro_dice": micro_dice,
        "macro_iou": macro_iou,
        "macro_dice": macro_dice,
        "bootstrap_ci_iou_95": {"lower": ci[0], "upper": ci[1], "n": len(valid)},
        "micro_confusion": {"TP": TP, "FP": FP, "FN": FN, "TN": TN},
        "per_image": per_image,
    }


def generate_overlays(
    model: nn.Module, dataset: SisvseDataset, per_image: list[dict],
    output_dir: Path, device: str, n_each: int = 4,
) -> None:
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    valid = [(i, x) for i, x in enumerate(per_image) if x["iou"] == x["iou"]]
    valid.sort(key=lambda t: t[1]["iou"])

    worst = [t[0] for t in valid[:n_each]]
    best = [t[0] for t in valid[-n_each:]]
    mid = valid[len(valid)//4:3*len(valid)//4]
    rand = [t[0] for t in random.sample(mid, min(n_each, len(mid)))]

    model.eval()
    for category, idx_list in [("failure", worst), ("success", best), ("random", rand)]:
        for rank, pi_idx in enumerate(idx_list):
            img_path, mask_path = dataset.pairs[pi_idx]
            pil_frame = Image.open(img_path).convert("RGB").resize((640, 480))
            frame_np = np.array(pil_frame)

            gt = np.array(Image.open(mask_path).resize((640, 480), Image.NEAREST))
            gt_binary = np.zeros_like(gt, dtype=np.uint8)
            for cid in SISVSE_INSTRUMENT_IDS:
                gt_binary[gt == cid] = 1

            inp = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(
                transforms.ToTensor()(pil_frame)
            ).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(inp)
                if isinstance(out, dict):
                    out = out["out"]
                pred = torch.argmax(out, dim=1).squeeze().cpu().numpy()

            if pred.shape != frame_np.shape[:2]:
                pred = np.array(Image.fromarray(pred.astype(np.uint8)).resize(
                    (frame_np.shape[1], frame_np.shape[0]), Image.NEAREST))

            overlay = frame_np.copy()
            tp_mask = (pred == 1) & (gt_binary == 1)
            fp_mask = (pred == 1) & (gt_binary == 0)
            fn_mask = (pred == 0) & (gt_binary == 1)
            overlay[tp_mask] = (overlay[tp_mask] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
            overlay[fp_mask] = (overlay[fp_mask] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
            overlay[fn_mask] = (overlay[fn_mask] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)

            info = per_image[pi_idx]
            fname = f"{category}_{rank:02d}_iou{info['iou']:.3f}_{img_path.stem}"
            Image.fromarray(overlay).save(overlay_dir / f"{fname}.png")

    print(f"  ✓ Generated {3 * n_each} overlays in {overlay_dir}")


def train_sisvse(
    model: nn.Module,
    train_dataset: SisvseDataset,
    val_dataset: SisvseDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    output_dir: Path,
) -> nn.Module:
    """Train on SISVSE and return best model."""
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    class_weights = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_iou = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for frames, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            frames = frames.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(frames)
            if isinstance(out, dict):
                out = out["out"]
            loss = criterion(out, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Val
        model.eval()
        vtp = vfp = vfn = 0
        with torch.no_grad():
            for frames, masks in val_loader:
                frames = frames.to(device, non_blocking=True)
                out = model(frames)
                if isinstance(out, dict):
                    out = out["out"]
                preds = torch.argmax(out, dim=1).cpu().numpy()
                masks_np = masks.cpu().numpy()
                vtp += int(((preds == 1) & (masks_np == 1)).sum())
                vfp += int(((preds == 1) & (masks_np == 0)).sum())
                vfn += int(((preds == 0) & (masks_np == 1)).sum())

        val_iou = vtp / (vtp + vfp + vfn) if (vtp + vfp + vfn) > 0 else 0.0
        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch}/{epochs}: loss={avg_loss:.4f}, val_iou={val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), output_dir / "model_checkpoint.pth")
            print(f"    ✓ Best val IoU: {val_iou:.4f}")

    # Load best
    model.load_state_dict(torch.load(output_dir / "model_checkpoint.pth", map_location=device))
    return model


def split_overlap(a: SisvseDataset, b: SisvseDataset) -> int:
    """Number of images (by file stem) that appear in both datasets."""
    return len({img.stem for img, _ in a.pairs} & {img.stem for img, _ in b.pairs})


def write_sisvse_card(output_dir: Path, n_pairs: dict[str, int], overlap: dict[str, int]) -> None:
    (output_dir / "SISVSE_CARD.md").write_text(f"""\
# SISVSE Dataset Card

**Name:** SISVSE (Surgical Scene Segmentation Using Semantic Image Synthesis with a Virtual Surgery Environment)
**Source:** https://github.com/jihun-yoon/sisvse-dataset (MICCAI 2022)
**License:** Research use (see original repository for terms)
**Citation:** Yoon et al., "Surgical Scene Segmentation Using Semantic Image Synthesis
with a Virtual Surgery Environment", MICCAI 2022.

## Dataset Statistics (real images only)
- **Real images:** 4,510 (from robotic gastrectomy procedures)
- **Resolution:** 1280×1024
- **Annotation:** Pixel-level semantic masks (31 categories)
- **Procedures:** Robotic-assisted gastrectomy (da Vinci system)

## Class Mapping for Binary Instrument Segmentation
- **Instrument (class 1):** IDs 1–23 (instrument parts: heads, wrists, bodies) + ID 30 (TheOther_Instruments)
- **Background (class 0):** ID 0 (background) + IDs 24–29 (organs/tissues) + ID 31 (TheOther_Tissues)

## Splits Used
Mask directories from the SISVSE 3-fold layout (real_train_k / real_val_k):
- **Train:** real_train_1 + real_train_2 ({n_pairs['train']} image-mask pairs used)
- **Val:** real_val_1 ({n_pairs['val']} pairs used), for early stopping
- **Test:** real_val_2 + real_val_3 ({n_pairs['test']} pairs used)

Image overlap between splits (by file stem): train/test = {overlap['train_test']},
train/val = {overlap['train_val']}, val/test = {overlap['val_test']}.

In a k-fold layout, real_train_k and real_val_k usually partition the data for fold k,
so real_train_1 can contain the images of real_val_2 and real_val_3. The test results
are held-out only if all overlaps above are 0.

## Relevance to PhD
SISVSE provides annotated robotic gastrectomy footage, the closest public dataset to the
planned robotic gastrectomy work. A controlled CholecSeg8k → SISVSE transfer experiment
needs a fully trained CholecSeg8k checkpoint, a from-scratch control and disjoint splits.
""", encoding="utf-8")


SETUP_LABELS = {
    "zero_shot": "Zero-shot (starting checkpoint → SISVSE test)",
    "fine_tuned": "Fine-tuned on SISVSE train",
    "from_scratch": "From scratch (ImageNet → SISVSE train)",
}


def write_transfer_notes(
    output_dir: Path, results: dict, checkpoint: Path, overlap: dict[str, int]
) -> None:
    """Write notes that state only what this run supports."""
    rows = "\n".join(
        f"| {SETUP_LABELS[name]} | {m['macro_iou']:.4f} | {m['macro_dice']:.4f} | {m['n_frames']} |"
        for name, m in results.items()
    )
    warnings = []
    if "smoke" in str(checkpoint).lower():
        warnings.append(
            f"The starting checkpoint (`{checkpoint}`) looks like a smoke-test model, so the "
            "zero-shot row does not measure a CholecSeg8k → SISVSE domain gap."
        )
    if "from_scratch" not in results:
        warnings.append(
            "The from-scratch control was not run, so these results say nothing about "
            "whether CholecSeg8k pretraining helps."
        )
    if overlap["train_test"] > 0:
        warnings.append(
            f"{overlap['train_test']} test images also appear in the training split, so the "
            "fine-tuned score overstates held-out performance."
        )
    warning_text = "\n".join(f"- ⚠️ {w}" for w in warnings) or "- None detected."
    scratch_status = "run" if "from_scratch" in results else "not run (--skip-from-scratch)"

    (output_dir / "TRANSFER_NOTES.md").write_text(f"""\
# SISVSE Fine-Tuning Run: Results and Limits

## Results

| Setup | Macro IoU (SISVSE test) | Macro Dice | N |
|---|---|---|---|
{rows}

## Setup

- Starting checkpoint: `{checkpoint}`
- From-scratch control: {scratch_status}
- Image overlap: train/test = {overlap['train_test']}, train/val = {overlap['train_val']}, val/test = {overlap['val_test']}

## Warnings

{warning_text}

## How to read these numbers

- The zero-shot row measures the starting checkpoint on SISVSE. It measures a
  cholecystectomy → gastrectomy domain gap only if that checkpoint is a fully trained
  CholecSeg8k model.
- The fine-tuned row shows what the model reaches after training on SISVSE frames. A
  benefit of CholecSeg8k pretraining can only be claimed against the from-scratch row.
- Results count as held-out only if the train/test overlap above is 0.
""", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2: SISVSE transfer experiment")
    parser.add_argument("--sisvse-root", type=Path, required=True)
    parser.add_argument("--cholecseg-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/level2_transfer"))
    parser.add_argument("--architecture", default="deeplabv3", choices=["unet", "deeplabv3"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-pairs", type=int, default=None)
    parser.add_argument("--max-val-pairs", type=int, default=None)
    parser.add_argument("--max-test-pairs", type=int, default=None)
    parser.add_argument("--skip-from-scratch", action="store_true")
    parser.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Run even if train/val/test splits share images (results are then not held-out)",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sisvse = args.sisvse_root
    img_dir = sisvse / "images" / "real"

    # Splits: train_1+train_2 for training, val_1 for validation, val_2+val_3 for test
    train_mask_dirs = [sisvse / "semantic_masks/real_train_1", sisvse / "semantic_masks/real_train_2"]
    val_mask_dirs = [sisvse / "semantic_masks/real_val_1"]
    test_mask_dirs = [sisvse / "semantic_masks/real_val_2", sisvse / "semantic_masks/real_val_3"]

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    print("Building datasets...")
    train_ds = SisvseDataset(
        img_dir,
        train_mask_dirs,
        transform=train_transform,
        max_pairs=args.max_train_pairs,
    )
    val_ds = SisvseDataset(
        img_dir,
        val_mask_dirs,
        transform=val_transform,
        max_pairs=args.max_val_pairs,
    )
    test_ds = SisvseDataset(
        img_dir,
        test_mask_dirs,
        transform=val_transform,
        max_pairs=args.max_test_pairs,
    )

    overlap = {
        "train_test": split_overlap(train_ds, test_ds),
        "train_val": split_overlap(train_ds, val_ds),
        "val_test": split_overlap(val_ds, test_ds),
    }
    print(f"  Image overlap between splits: {overlap}")
    if any(overlap.values()) and not args.allow_overlap:
        sys.exit(
            "Train/val/test splits share images (see counts above), so results would not be "
            "held-out. Choose disjoint mask directories or pass --allow-overlap."
        )

    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    results = {}

    # === RUN 1: Zero-shot ===
    print(f"\n{'='*60}")
    print("RUN 1: Zero-shot (CholecSeg8k → SISVSE test)")
    print(f"{'='*60}")

    zs_dir = output_dir / "zero_shot"
    zs_dir.mkdir(parents=True, exist_ok=True)

    model_zs = get_model(args.architecture).to(args.device)
    model_zs.load_state_dict(torch.load(args.cholecseg_checkpoint, map_location=args.device))
    zs_metrics = evaluate_binary(model_zs, test_loader, args.device, test_ds)
    (zs_dir / "metrics.json").write_text(json.dumps(zs_metrics, indent=2))
    generate_overlays(model_zs, test_ds, zs_metrics["per_image"], zs_dir, args.device)
    results["zero_shot"] = zs_metrics
    print(f"  Zero-shot: macro_iou={zs_metrics['macro_iou']:.4f}, macro_dice={zs_metrics['macro_dice']:.4f}")

    # === RUN 2: Fine-tuned ===
    print(f"\n{'='*60}")
    print("RUN 2: Fine-tuned (CholecSeg8k pretrained → SISVSE)")
    print(f"{'='*60}")

    ft_dir = output_dir / "fine_tuned"
    ft_dir.mkdir(parents=True, exist_ok=True)

    model_ft = get_model(args.architecture).to(args.device)
    model_ft.load_state_dict(torch.load(args.cholecseg_checkpoint, map_location=args.device))
    model_ft = train_sisvse(model_ft, train_ds, val_ds, args.epochs, args.batch_size, args.learning_rate, args.device, ft_dir)
    ft_metrics = evaluate_binary(model_ft, test_loader, args.device, test_ds)
    (ft_dir / "metrics.json").write_text(json.dumps(ft_metrics, indent=2))
    generate_overlays(model_ft, test_ds, ft_metrics["per_image"], ft_dir, args.device)
    results["fine_tuned"] = ft_metrics
    print(f"  Fine-tuned: macro_iou={ft_metrics['macro_iou']:.4f}, macro_dice={ft_metrics['macro_dice']:.4f}")

    # === RUN 3: From-scratch ===
    if not args.skip_from_scratch:
        print(f"\n{'='*60}")
        print("RUN 3: From-scratch (ImageNet → SISVSE)")
        print(f"{'='*60}")

        fs_dir = output_dir / "from_scratch"
        fs_dir.mkdir(parents=True, exist_ok=True)

        seed_everything(args.seed)  # Reset for fair comparison
        model_fs = get_model(args.architecture).to(args.device)
        model_fs = train_sisvse(model_fs, train_ds, val_ds, args.epochs, args.batch_size, args.learning_rate, args.device, fs_dir)
        fs_metrics = evaluate_binary(model_fs, test_loader, args.device, test_ds)
        (fs_dir / "metrics.json").write_text(json.dumps(fs_metrics, indent=2))
        generate_overlays(model_fs, test_ds, fs_metrics["per_image"], fs_dir, args.device)
        results["from_scratch"] = fs_metrics
        print(f"  From-scratch: macro_iou={fs_metrics['macro_iou']:.4f}, macro_dice={fs_metrics['macro_dice']:.4f}")

    # === Comparison table ===
    comparison: dict[str, object] = {
        "setup": ["zero_shot", "fine_tuned"] + ([] if args.skip_from_scratch else ["from_scratch"]),
        "description": [
            "Starting checkpoint applied directly to SISVSE test set",
            "Starting checkpoint fine-tuned on SISVSE train, evaluated on SISVSE test",
        ] + ([] if args.skip_from_scratch else [
            "ImageNet pretrained, trained on SISVSE train from scratch, evaluated on SISVSE test",
        ]),
        "starting_checkpoint": str(args.cholecseg_checkpoint),
        "split_overlap": overlap,
    }
    setup_names = ["zero_shot", "fine_tuned"] + ([] if args.skip_from_scratch else ["from_scratch"])
    for setup_name in setup_names:
        m = results[setup_name]
        comparison[setup_name] = {
            "macro_iou": m["macro_iou"],
            "macro_dice": m["macro_dice"],
            "micro_iou": m["micro_iou"],
            "micro_dice": m["micro_dice"],
            "n_frames": m["n_frames"],
            "bootstrap_ci_iou_95": m.get("bootstrap_ci_iou_95"),
        }
    (output_dir / "comparison_table.json").write_text(json.dumps(comparison, indent=2))

    # === Write docs ===
    write_sisvse_card(
        output_dir, {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}, overlap
    )
    write_transfer_notes(output_dir, results, args.cholecseg_checkpoint, overlap)

    # === Final summary ===
    print(f"\n{'='*60}")
    print("LEVEL 2 COMPLETE — TRANSFER RESULTS")
    print(f"{'='*60}")
    print(f"{'Setup':<25} {'Macro IoU':>12} {'Macro Dice':>12} {'N':>6}")
    print("-" * 60)
    for name in setup_names:
        m = results[name]
        print(f"{name:<25} {m['macro_iou']:>12.4f} {m['macro_dice']:>12.4f} {m['n_frames']:>6}")
    print(f"\n✓ All artifacts in: {output_dir}")
    (output_dir / "command.txt").write_text(" ".join(sys.argv))


if __name__ == "__main__":
    main()
