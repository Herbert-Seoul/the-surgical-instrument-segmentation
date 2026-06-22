"""Synthetic surgical frame generation for demonstration and testing."""

from pathlib import Path

import cv2
import numpy as np

from surgical_segmentation.training.trainer import (
    DEFAULT_DATA_SEED,
    TOTAL_SYNTHETIC_FRAMES,
)


def create_synthetic_surgical_frames(
    frame_dir: Path,
    mask_dir: Path,
    force: bool = False,
    seed: int = DEFAULT_DATA_SEED,
):
    """
    Create synthetic surgical frames for demonstration and testing.

    Generates artificial laparoscopic-like images with simulated surgical
    instruments for pipeline testing when real data is unavailable. The
    synthetic frames mimic key visual characteristics of laparoscopic surgery:
    - Pink/red tissue-like background colors
    - Metallic instrument-like elliptical shapes
    - Optional smoke/vapor occlusion artifacts
    - Realistic noise patterns

    Args:
        frame_dir: Directory path to save generated RGB frame images.
                   Created if it doesn't exist.
        mask_dir: Directory path to save corresponding binary masks.
                  Created if it doesn't exist.
        force: If True, regenerate data even if directories contain existing
               files. Default False preserves existing data.

    Returns:
        bool: True if synthetic data was generated, False if skipped
              (existing data found and force=False).

    Generated Data:
        - 20 frames (480x640 RGB PNG images)
        - 20 corresponding masks (480x640 binary PNG images)
        - Filenames: frame_XXX.png and mask_XXX.png (zero-padded index)

    Instrument Simulation:
        - Two elliptical instrument shapes per frame (positions vary)
        - Instruments rendered with metallic gray colors
        - Masks encode instrument pixels as class 1, background as class 0

    Example:
        >>> frame_dir = Path('data/sample_frames')
        >>> mask_dir = Path('data/masks')
        >>> created = create_synthetic_surgical_frames(frame_dir, mask_dir)
        >>> if created:
        ...     print('Generated new synthetic dataset')

    Note:
        Synthetic data is for development/testing only. Real clinical
        applications require actual annotated surgical video data.
    """
    frame_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    existing_frames = any(frame_dir.glob("*.png"))
    existing_masks = any(mask_dir.glob("*.png"))
    if existing_frames and existing_masks and not force:
        print(
            "\nDetected existing frame/mask assets – skipping synthetic generation to"
            f" avoid overwriting approved data (delete {frame_dir} to regenerate)."
        )
        return False

    print("\nGenerating synthetic surgical frames...")

    rng = np.random.default_rng(seed)

    for i in range(TOTAL_SYNTHETIC_FRAMES):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 0] = rng.integers(80, 120, (480, 640))
        frame[:, :, 1] = rng.integers(60, 100, (480, 640))
        frame[:, :, 2] = rng.integers(120, 180, (480, 640))

        noise = rng.normal(0, 15, (480, 640, 3))
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)

        if rng.random() < 0.35:
            occ_w = int(rng.integers(60, 160))
            occ_h = int(rng.integers(40, 120))
            x = int(rng.integers(0, 640 - occ_w))
            y = int(rng.integers(0, 480 - occ_h))
            smoke_intensity = int(rng.integers(180, 230))
            alpha = rng.random() * 0.4 + 0.2
            overlay = np.full((occ_h, occ_w, 3), smoke_intensity, dtype=np.uint8)
            frame[y : y + occ_h, x : x + occ_w] = np.clip(
                alpha * overlay + (1 - alpha) * frame[y : y + occ_h, x : x + occ_w],
                0,
                255,
            ).astype(np.uint8)

        mask = np.zeros((480, 640), dtype=np.uint8)
        if i < 15:
            cv2.ellipse(frame, (200, 240), (80, 15), 45, 0, 360, (200, 200, 210), -1)
            cv2.ellipse(frame, (200, 240), (80, 15), 45, 0, 360, (180, 180, 190), 3)
            cv2.ellipse(
                mask,
                (200, 240),
                (80, 15),
                45,
                0,
                360,
                1,
                -1,
            )

        if i < 12:
            cv2.ellipse(frame, (440, 300), (60, 12), -30, 0, 360, (190, 195, 205), -1)
            cv2.ellipse(frame, (440, 300), (60, 12), -30, 0, 360, (170, 175, 185), 3)
            cv2.ellipse(
                mask,
                (440, 300),
                (60, 12),
                -30,
                0,
                360,
                1,
                -1,
            )

        if rng.random() < 0.25:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
            frame[:, :, 1] = np.clip(frame[:, :, 1] * rng.uniform(0.6, 0.9), 0, 255)
            frame = cv2.cvtColor(frame, cv2.COLOR_HSV2RGB)

        cv2.imwrite(str(frame_dir / f"frame_{i:03d}.png"), frame)
        cv2.imwrite(str(mask_dir / f"mask_{i:03d}.png"), mask)

    print("✓ Created 20 synthetic surgical frames")
    return True
