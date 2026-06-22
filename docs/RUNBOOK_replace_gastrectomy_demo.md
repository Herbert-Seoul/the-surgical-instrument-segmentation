# RUNBOOK — Replace the gastrectomy demo with a CC-BY source

**Personal step-by-step instructions. Follow top to bottom.**
Goal: replace the current copyrighted PMC3752361 demo (© CJCR, *all rights
reserved*, not Open Access) with a Creative-Commons-licensed gastrectomy clip so
the demo is cleanly redistributable. Decision reference:
`docs/GASTRECTOMY_PMC_DEMO.md` → "Replacement plan".

You only need to do this once. Plan ~30–60 min (mostly the model download + CPU
inference on 150 frames).

---

## 0. Which machine?

Run this on a computer that has **ffmpeg** and **git-lfs** and can fetch the
~168 MB model checkpoint — e.g. your own PC or the RunPod box where the
original demo already ran.

> ⚠️ Do **not** run it in a cloud workspace that lacks ffmpeg and git-lfs:
> the checkpoint there will only be an LFS pointer.

A GPU is optional — CPU is fine for 150 frames.

---

## 1. Tools to install

| Tool | Check | Install |
|------|-------|---------|
| git + git-lfs | `git lfs version` | macOS: `brew install git-lfs` · Ubuntu/Debian: `sudo apt install git-lfs` · Windows: `winget install GitHub.GitLFS` |
| ffmpeg | `ffmpeg -version` | macOS: `brew install ffmpeg` · Ubuntu/Debian: `sudo apt install ffmpeg` · Windows: `winget install Gyan.FFmpeg` |
| Python 3.9–3.11 | `python --version` | https://www.python.org/downloads/ |
| The repo + deps | `python -c "import torch, cv2, PIL"` | from the repo root: `pip install -e .` |

`curl` (download) is preinstalled on macOS/Linux and modern Windows.

---

## 2. Get into the repo and fetch the model

```bash
# from the repo root, on the branch you have been using
git checkout main
git pull

# fetch the trained checkpoint (Git LFS)
git lfs install
git lfs pull --include outputs/models/instrument_segmentation_model.pth

# sanity: this must print a large binary file, NOT "version https://git-lfs..."
ls -lh outputs/models/instrument_segmentation_model.pth   # expect ~168 MB
```

If `ls` still shows a tiny file (a pointer), git-lfs did not pull — fix git-lfs
before continuing (see Troubleshooting).

---

## 3. Download the CC-BY source video

Chosen source (CC BY 2.0, derivatives + redistribution allowed with attribution):
Woo Y, Choi GH, Min BS, Hyung WJ. *BMC Surgery* 2014;14:13, Supplementary Video
S2 — robotic **distal gastrectomy for gastric cancer**.

```bash
curl -L -o /tmp/cc_gastrectomy.ogv \
  "https://commons.wikimedia.org/wiki/Special:FilePath/Novel-application-of-simultaneous-multi-image-display-during-complex-robotic-abdominal-procedures-1471-2482-14-13-S2.ogv"

# (optional) transcode to mp4 for smoother decoding
ffmpeg -y -i /tmp/cc_gastrectomy.ogv -c:v libx264 -preset veryfast -crf 18 -an \
  /tmp/cc_gastrectomy_clip.mp4
```

(Backup source if that link ever dies: China News Service, "China's first
incision-free total gastrectomy", Wikimedia Commons, **CC BY 3.0**.)

---

## 4. Generate frames + masks (repo script)

This is the core, reproducible step. Output goes to a **new** packet directory.

```bash
python scripts/generate_masks.py \
  --video-path /tmp/cc_gastrectomy_clip.mp4 \
  --model-path outputs/models/instrument_segmentation_model.pth \
  --output-dir outputs/generated/ccby_robotic_distal_gastrectomy_demo \
  --frame-step 5 \
  --max-frames 150 \
  --long-side 640 \
  --confidence-threshold 0.5 \
  --device cpu        # use: cuda   if you have a GPU
```

Produces `*_frame.png` and `*_mask.png` (0/255) pairs in the new directory.

---

## 5. Coverage statistics (citable JSON)

```bash
python scripts/analyze_mask_statistics.py \
  --generated-dir outputs/generated/ccby_robotic_distal_gastrectomy_demo \
  --output-json   outputs/generated/ccby_robotic_distal_gastrectomy_demo/mask_statistics.json \
  --seed 1337
```

Produces `mask_statistics.json` (summary + per-frame coverage) and a
`*_statistics.png` plot. These are coverage stats only (no ground truth → no
accuracy claims — that is intentional and correct).

---

## 6. (OPTIONAL) QA visuals — overlays, side-by-side video, contact sheet

These are nice-to-have visual QA artifacts (what the old packet had). Skip if you
only want the citable evidence (frames + masks + JSON).

**6a. Overlays (red = predicted instrument):**
```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from PIL import Image
d = Path("outputs/generated/ccby_robotic_distal_gastrectomy_demo")
ov = d / "overlays"; ov.mkdir(exist_ok=True)
for m in sorted(d.glob("*_mask.png")):
    f = d / m.name.replace("_mask.png", "_frame.png")
    if not f.exists():
        continue
    frame = np.array(Image.open(f).convert("RGB"))
    mask = np.array(Image.open(m).convert("L").resize(Image.open(f).size)) > 127
    out = frame.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([255, 0, 0])).astype("uint8")
    Image.fromarray(out).save(ov / m.name.replace("_mask.png", "_overlay.png"))
print("overlays written to", ov)
PY
```

**6b. Side-by-side overlay video (Linux/macOS — ffmpeg glob):**
```bash
D=outputs/generated/ccby_robotic_distal_gastrectomy_demo
ffmpeg -y -framerate 6 -pattern_type glob -i "$D/*_frame.png" \
       -framerate 6 -pattern_type glob -i "$D/overlays/*_overlay.png" \
       -filter_complex hstack -c:v libx264 -pix_fmt yuv420p \
       "$D/ccby_robotic_distal_gastrectomy_demo_overlay_side_by_side.mp4"
```
(Windows ffmpeg has no `-pattern_type glob`; rename to a numbered sequence first
or skip this optional step.)

**6c. Contact sheet (first 30 overlays as a 5×6 tile):**
```bash
D=outputs/generated/ccby_robotic_distal_gastrectomy_demo
ffmpeg -y -pattern_type glob -i "$D/overlays/*_overlay.png" \
       -frames:v 1 -vf "scale=320:-1,tile=5x6" "$D/overlay_contact_sheet.jpg"
```

---

## 7. Verify before committing

```bash
D=outputs/generated/ccby_robotic_distal_gastrectomy_demo
# masks must be 0/255
python -c "import numpy as np,glob; from PIL import Image; \
print('uniques:', np.unique(np.array(Image.open(sorted(glob.glob('$D/*_mask.png'))[0]).convert('L'))))"
# stats reproduce from the committed masks (idempotent)
python scripts/analyze_mask_statistics.py --generated-dir $D --output-json /tmp/recheck.json --seed 1337
python -c "import json; a=json.load(open('$D/mask_statistics.json')); b=json.load(open('/tmp/recheck.json')); \
print('detection/coverage match:', a['detection_rate_pct']==b['detection_rate_pct'] and a['instrument_coverage_pct']==b['instrument_coverage_pct'])"
```
Expect `uniques: [0 255]` and `match: True`.

---

## 8. Write the new packet README (with required attribution)

Create `outputs/generated/ccby_robotic_distal_gastrectomy_demo/README.md` and
paste this — the **attribution block is mandatory under CC BY**:

```markdown
# CC-BY Gastrectomy Demo Output

Preliminary qualitative instrument-segmentation output on a CC-BY licensed
laparoscopic/robotic gastrectomy clip. Feasibility/demo artifact only — NOT a
validated gastrectomy-specific model.

## Source & license (attribution required by CC BY 2.0)
Source video: Woo Y, Choi GH, Min BS, Hyung WJ. "Novel application of
simultaneous multi-image display during complex robotic abdominal procedures."
BMC Surgery 2014;14:13, Supplementary Video S2. © the authors.
Licensed CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/), obtained via
Wikimedia Commons. Changes made: frames extracted, instrument-overlay masks
added (derivative work).

## How generated
See docs/RUNBOOK_replace_gastrectomy_demo.md (this run used --frame-step 5
--max-frames 150 --long-side 640 --confidence-threshold 0.5, seed 1337).

## Coverage summary
See mask_statistics.json (coverage only; no ground truth → no accuracy claims).
```

---

## 9. Remove the old PMC packet and fix every reference

```bash
git rm -r outputs/generated/pmc3752361_demo_08m00s_30s
```

Then edit these to point at the new CC-BY packet instead of `pmc3752361_*`:

- [ ] `README.md` — the "Public gastrectomy feasibility demo" bullet and the
      "Pending Validation" line that names PMC3752361.
- [ ] `docs/RESULTS_PROVENANCE.md` — the **Tier 2b** "Public gastrectomy
      qualitative feasibility demo" entry (Run ID + path).
- [ ] `docs/GASTRECTOMY_PMC_DEMO.md` — either rename it to
      `docs/GASTRECTOMY_CCBY_DEMO.md` and update the source section to the CC-BY
      video, or keep it as a historical note clearly marked "superseded by the
      CC-BY packet".
- [ ] Make sure no remaining file claims the source is "public/free" without the
      CC-BY attribution.

Quick check for leftovers:
```bash
grep -rin "pmc3752361" . --exclude-dir=.git
```
Should only match historical/"superseded" notes you intentionally kept.

---

## 10. Commit & push

```bash
git add -A
git commit -m "Replace gastrectomy demo with CC-BY source (Woo et al., BMC Surgery 2014, CC BY 2.0)"
git push origin main
```

Then tell me "ersetzt & gepusht" and I will re-verify it the same way I verified
the others (masks 0/255, stats reproduce, attribution present, no leftover PMC
references, framing still qualitative-only).

---

## Checklist

- [ ] git-lfs pulled the real ~168 MB checkpoint
- [ ] CC-BY video downloaded
- [ ] frames + masks generated into `ccby_robotic_distal_gastrectomy_demo/`
- [ ] `mask_statistics.json` generated and reproduces (Step 7 = True)
- [ ] (optional) overlays / side-by-side video / contact sheet
- [ ] new packet README with the CC BY 2.0 attribution block
- [ ] old `pmc3752361_demo_08m00s_30s/` removed
- [ ] README / RESULTS_PROVENANCE / GASTRECTOMY doc updated, no stray `pmc3752361`
- [ ] committed & pushed

---

## Troubleshooting

- **Checkpoint still a pointer** (`ls -lh` shows ~130 bytes): run
  `git lfs install` then `git lfs pull`. If it 404s, the LFS object must exist on
  the remote — push it from wherever the real `.pth` lives, or copy the real file
  into place manually.
- **`mask_statistics.json` shows 0% everywhere:** the masks aren't 0/255. The
  analyzer thresholds at `mask > 127`; `generate_masks.py` already writes 0/255,
  so this only happens if you point it at 0/1 masks.
- **ffmpeg "pattern_type glob" error on Windows:** Windows ffmpeg lacks glob;
  either rename overlays to `overlay_%06d.png` and use `-i overlay_%06d.png`, or
  skip the optional video/contact-sheet steps.
- **CUDA out of memory:** use `--device cpu` (fine for 150 frames).
- **`pip install -e .` fails on torch:** install the right PyTorch wheel for your
  platform first from https://pytorch.org/get-started/locally/ , then re-run.
