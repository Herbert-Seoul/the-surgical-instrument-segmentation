"""
Statistics summary for generated binary instrument masks.

Provides metrics about generated masks:
- how many frames have instruments
- distribution of instrument coverage
- optional JSON evidence packet for citable domain-shift summaries
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _to_builtin(value: Any) -> Any:
    """Convert numpy scalars/arrays into JSON-serializable Python values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def analyze_mask_statistics(
    generated_dir: Path,
    output_json: Path | None = None,
    seed: int | None = None,
) -> dict[str, Any] | None:
    """Analyze statistics of generated masks and optionally write JSON.

    Args:
        generated_dir: Directory containing files matching ``*_mask.png``.
        output_json: Optional path for machine-readable summary output.
        seed: Optional seed/provenance value recorded in JSON output. The analysis
            itself is deterministic because it sorts mask filenames and does not
            sample frames.

    Returns:
        Summary dictionary, or ``None`` if no mask files were found.
    """

    mask_files = sorted([f for f in generated_dir.glob("*_mask.png")])

    if not mask_files:
        print("❌ No mask files found!")
        return None

    print("=" * 70)
    print("MASK STATISTICS SUMMARY")
    print("=" * 70)
    print(f"Directory: {generated_dir}")
    print(f"Total masks: {len(mask_files)}")

    # Analyze each mask
    instrument_coverages = []
    frames_with_instruments = 0
    frame_stats = []

    for mask_path in mask_files:
        mask = np.array(Image.open(mask_path).convert("L"))
        total_pixels = mask.size
        instrument_pixels = int((mask > 127).sum())
        coverage = (instrument_pixels / total_pixels) * 100

        instrument_coverages.append(coverage)
        if instrument_pixels > 0:
            frames_with_instruments += 1

        frame_stats.append(
            {
                "file": mask_path.name,
                "total_pixels": int(total_pixels),
                "instrument_pixels": instrument_pixels,
                "instrument_coverage_pct": round(float(coverage), 6),
                "has_instrument": instrument_pixels > 0,
            }
        )

    # Statistics
    print("\nInstrument Detection:")
    pct = frames_with_instruments / len(mask_files) * 100
    print(f"  Frames with instruments: {frames_with_instruments}/{len(mask_files)} ({pct:.1f}%)")
    print(f"  Frames without instruments: {len(mask_files) - frames_with_instruments}")

    summary = {
        "generated_dir": str(generated_dir),
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "deterministic_order": "sorted *_mask.png filenames",
        "threshold": "mask > 127",
        "total_masks": len(mask_files),
        "frames_with_instruments": frames_with_instruments,
        "frames_without_instruments": len(mask_files) - frames_with_instruments,
        "detection_rate_pct": round(float(pct), 6),
        "instrument_coverage_pct": {},
        "frames": frame_stats,
    }

    if instrument_coverages:
        coverage_stats = {
            "mean": round(float(np.mean(instrument_coverages)), 6),
            "median": round(float(np.median(instrument_coverages)), 6),
            "min": round(float(np.min(instrument_coverages)), 6),
            "max": round(float(np.max(instrument_coverages)), 6),
            "std": round(float(np.std(instrument_coverages)), 6),
        }
        summary["instrument_coverage_pct"] = coverage_stats

        print("\nInstrument Coverage (% of pixels):")
        print(f"  Mean:   {coverage_stats['mean']:.2f}%")
        print(f"  Median: {coverage_stats['median']:.2f}%")
        print(f"  Min:    {coverage_stats['min']:.2f}%")
        print(f"  Max:    {coverage_stats['max']:.2f}%")
        print(f"  Std:    {coverage_stats['std']:.2f}%")

    # Create histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Coverage distribution
    ax1.hist(instrument_coverages, bins=20, color="steelblue", alpha=0.7, edgecolor="black")
    ax1.axvline(
        np.mean(instrument_coverages),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(instrument_coverages):.2f}%",
    )
    ax1.set_xlabel("Instrument Coverage (%)", fontsize=12)
    ax1.set_ylabel("Number of Frames", fontsize=12)
    ax1.set_title("Distribution of Instrument Coverage", fontweight="bold", fontsize=14)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Frame-by-frame plot
    ax2.plot(
        range(len(instrument_coverages)),
        instrument_coverages,
        "o-",
        linewidth=2,
        markersize=6,
        color="steelblue",
    )
    ax2.axhline(
        np.mean(instrument_coverages),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(instrument_coverages):.2f}%",
    )
    ax2.set_xlabel("Frame Number", fontsize=12)
    ax2.set_ylabel("Instrument Coverage (%)", fontsize=12)
    ax2.set_title("Instrument Coverage Over Time", fontweight="bold", fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = generated_dir.parent / f"{generated_dir.name}_statistics.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved statistics plot to: {output_path}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True, default=_to_builtin)
            f.write("\n")
        print(f"✓ Saved statistics JSON to: {output_json}")

    print(f"{'='*70}\n")
    plt.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze mask statistics")
    parser.add_argument(
        "--generated-dir", type=Path, required=True, help="Directory with generated masks"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path for machine-readable JSON summary",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional provenance seed to record in JSON output",
    )
    args = parser.parse_args()

    analyze_mask_statistics(args.generated_dir, output_json=args.output_json, seed=args.seed)


if __name__ == "__main__":
    main()
