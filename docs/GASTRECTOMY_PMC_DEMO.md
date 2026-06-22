# Public Gastrectomy Demo — PMC3752361

Date generated: 2026-06-19

## Purpose

This evidence packet documents a **preliminary qualitative gastrectomy demo** using public PMC surgical footage. It demonstrates that the existing laparoscopic instrument-segmentation pipeline can be applied offline to gastrectomy video and can produce surgeon-readable overlay artifacts.

This is **not** a validated gastrectomy-specific model and must not be described as clinical validation.

## Source video

- Article: *Laparoscopic distal gastrectomy with D2 dissection for advanced gastric cancer*
- PMC article: https://pmc.ncbi.nlm.nih.gov/articles/PMC3752361/
- Direct MP4 source used locally: `https://cdn.ncbi.nlm.nih.gov/pmc/blobs/c4af/3752361/9a08f660f504/cjcr-25-04-474-vid1-pmcvs_normal.mp4`
- Local public-video cache outside this repo: `projects/phd-prof-presentation/data/public-gastrectomy-videos/pmc3752361_laparoscopic_distal_gastrectomy_D2_advanced_gc.mp4`

## Clip selection

A 30-second clip starting around `00:08:00` was extracted from the public PMC video:

```bash
ffmpeg -ss 00:08:00 \
  -i projects/phd-prof-presentation/data/public-gastrectomy-videos/pmc3752361_laparoscopic_distal_gastrectomy_D2_advanced_gc.mp4 \
  -t 00:00:30 \
  -c:v libx264 -preset veryfast -crf 18 -an \
  projects/phd-prof-presentation/data/public-gastrectomy-videos/clips/pmc3752361_demo_08m00s_30s.mp4
```

The segment was selected after preview-frame inspection because it had a clear laparoscopic field and visible instruments.

## License / redistribution status (checked 2026-06-19)

| Field | Finding |
|-------|---------|
| Journal / article | *Chinese Journal of Cancer Research*; Yu J, Hu Y, Chen T, Mou T, Cheng X, Li G. "Laparoscopic distal gastrectomy with D2 dissection for advanced gastric cancer." Chin J Cancer Res. 2013. |
| Copyright line | **"© 2013 Chinese Journal of Cancer Research. All rights reserved."** |
| PMC Open Access subset | **No.** The NCBI OA service (`https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC3752361`) returns: *"identifier 'PMC3752361' is not Open Access"*. |
| Creative Commons license | None identified. |

**Interpretation.** The source video is hosted on PMC for free *reading*, but it
is copyrighted ("all rights reserved") and is **not** under a Creative Commons /
open-access license that grants redistribution. Re-publishing the extracted raw
frames (`*_frame.png`), the overlay frames, and the side-by-side MP4 in this
public repository is therefore **not covered by an established reuse license**.

**Options (decision pending):**
1. Obtain written permission from the rights holder (CJCR / authors).
2. Keep only the *derived* binary masks (`*_mask.png`) + `mask_statistics.json`
   (lower risk) and remove the raw `*_frame.png`, `overlays/`, the MP4 and the
   contact sheet, which reproduce the copyrighted footage directly.
3. Replace the demo with footage published under an explicit CC-BY (or similar)
   license.

Until one of these is resolved, treat the raw-frame/video artifacts as
**unlicensed for redistribution** even though they currently sit in the repo.

## Replacement plan — chosen CC-BY source (decided 2026-06-19)

Decision: **replace** the all-rights-reserved PMC3752361 footage with a
Creative-Commons-licensed gastrectomy video so the demo is cleanly
redistributable.

**Chosen source (CC BY 2.0 — derivatives + redistribution allowed with attribution):**
- Woo Y, Choi GH, Min BS, Hyung WJ. *Novel application of simultaneous
  multi-image display during complex robotic abdominal procedures.* BMC Surgery.
  2014;14:13. Supplementary Video S2 — intraoperative gastroscopy to identify the
  proximal margin during **robotic distal gastrectomy for gastric cancer**.
- Hosted on Wikimedia Commons (imported from PMC Open Access):
  `File:Novel-application-of-simultaneous-multi-image-display-during-complex-robotic-abdominal-procedures-1471-2482-14-13-S2.ogv`
- Stable download: `https://commons.wikimedia.org/wiki/Special:FilePath/Novel-application-of-simultaneous-multi-image-display-during-complex-robotic-abdominal-procedures-1471-2482-14-13-S2.ogv`
- License: **CC BY 2.0** — https://creativecommons.org/licenses/by/2.0/
- Required attribution (place in the new packet README): *"Source video: Woo et
  al., BMC Surgery 2014;14:13, Supplementary Video S2, © the authors, licensed
  CC BY 2.0, via Wikimedia Commons. Frames extracted and instrument-overlay masks
  added (derivative)."*

Backup source if needed: China News Service, "China's first incision-free total
gastrectomy" (Wikimedia Commons, **CC BY 3.0**).

**Procedure to regenerate (run where ffmpeg + the LFS checkpoint are available — e.g. the original RunPod box, NOT a cloud workspace which lacks ffmpeg/git-lfs):**
```bash
# 1. Fetch the checkpoint (Git LFS)
git lfs install && git lfs pull --include outputs/models/instrument_segmentation_model.pth

# 2. Download the CC BY video
curl -L -o /tmp/cc_gastrectomy.ogv \
  "https://commons.wikimedia.org/wiki/Special:FilePath/Novel-application-of-simultaneous-multi-image-display-during-complex-robotic-abdominal-procedures-1471-2482-14-13-S2.ogv"

# 3. (optional) transcode/trim to a clean clip
ffmpeg -i /tmp/cc_gastrectomy.ogv -c:v libx264 -preset veryfast -crf 18 -an \
  /tmp/cc_gastrectomy_clip.mp4

# 4. Run the existing pipeline into a NEW packet directory
python3 scripts/generate_masks.py \
  --video-path /tmp/cc_gastrectomy_clip.mp4 \
  --model-path outputs/models/instrument_segmentation_model.pth \
  --output-dir outputs/generated/ccby_robotic_distal_gastrectomy_demo \
  --frame-step 5 --max-frames 150 --long-side 640 \
  --confidence-threshold 0.5 --device cpu

# 5. Coverage statistics (citable JSON)
python3 scripts/analyze_mask_statistics.py \
  --generated-dir outputs/generated/ccby_robotic_distal_gastrectomy_demo \
  --output-json outputs/generated/ccby_robotic_distal_gastrectomy_demo/mask_statistics.json \
  --seed 1337
```

**When the replacement exists:** delete the PMC3752361 packet
(`outputs/generated/pmc3752361_demo_08m00s_30s/`), update this doc, the packet
README, the main `README.md` bullet, and `docs/RESULTS_PROVENANCE.md` (Tier 2b) to
point at the CC-BY packet, and add the attribution line above to the new packet
README.

## Inference command

The demo was generated with the existing DeepLabV3 binary instrument-segmentation pipeline:

```bash
cd projects/prof-lee-phd-roadmap/repos/surgical-instrument-segmentation

python3 scripts/generate_masks.py \
  --video-path /path/to/public-gastrectomy-videos/clips/pmc3752361_demo_08m00s_30s.mp4 \
  --model-path <model-weights.pth> (retrain from pipeline; legacy weights quarantined) \
  --output-dir outputs/generated/pmc3752361_demo_08m00s_30s \
  --frame-step 5 \
  --max-frames 150 \
  --long-side 640 \
  --confidence-threshold 0.5 \
  --device cpu
```

## Checkpoint provenance

The checkpoint in this repository is tracked via Git LFS:

```text
<model-weights.pth> (retrain from pipeline; legacy weights quarantined)
LFS oid: sha256:e29f6426207cd1553b36f6999240c69e92c0800873a492772e1cb14625ca1a8e
size: 168,364,210 bytes
```

For the 2026-06-19 local run, the LFS object was fetched from GitHub LFS and cached outside the repo at:

```text
projects/phd-prof-presentation/data/checkpoints/instrument_segmentation_model_real_lfs_e29f6426.pth
```

The repository keeps the tracked `.pth` file as an LFS pointer to avoid committing a >100MB normal Git blob.

## Generated outputs

Primary artifact directory:

```text
outputs/generated/pmc3752361_demo_08m00s_30s/
```

Key files:

- `*_frame.png` — 150 extracted frames from the selected 30s clip
- `*_mask.png` — 150 generated 0/255 binary instrument masks
- `overlays/*_overlay.png` — 150 overlay QA frames
- `pmc3752361_demo_08m00s_30s_overlay_side_by_side.mp4` — raw frame + predicted overlay video
- `overlay_contact_sheet.jpg` — sampled visual QA sheet
- `mask_statistics.json` — JSON summary + per-frame mask coverage

Statistics plot:

```text
outputs/generated/pmc3752361_demo_08m00s_30s_statistics.png
```

## Mask statistics

Statistics were calculated with a `mask > 127` threshold. This is correct for the generated 0/255 masks produced by `scripts/generate_masks.py`.

Summary:

| Metric | Value |
|---|---:|
| Frames processed | 150 |
| Frames with instrument pixels | 150 |
| Detection rate | 100.0% |
| Mean instrument coverage | 4.45% |
| Median instrument coverage | 4.12% |
| Min coverage | 0.61% |
| Max coverage | 9.22% |
| Population std. dev. | 1.75% |

## Visual QA

A vision inspection of the overlay contact sheet found the masks mostly aligned with visible laparoscopic instruments. There are minor false positives and imperfect edge fits, but no severe failure mode such as gross displacement, large anatomy-wide masks, or complete missing of visible instruments.

Conclusion: suitable as a **preliminary qualitative demo**.

## Correct public wording

Recommended phrasing:

> Preliminary offline proof-of-concept on public laparoscopic gastrectomy footage. A segmentation pipeline originally developed on CholecSeg8k was applied to a public PMC gastrectomy clip to illustrate how surgical video can be transformed into surgeon-readable visual features. This is a qualitative feasibility demo, not a validated gastrectomy-specific model. Gastrectomy-specific adaptation is planned using SISVSE and permissioned SNUH footage.

Avoid these claims:

- “validated on gastrectomy”
- “clinical-grade”
- “station-aware AI guidance”
- “real-time intraoperative guidance”
- “SNUH validation”

## Next upgrade path

1. Run the same pipeline on Maximilian's permissioned SNUH video when available.
2. Fine-tune/adapt using SISVSE robotic distal gastrectomy data.
3. Replace/augment the public PMC demo with private permissioned validation artifacts if quality and consent allow.
