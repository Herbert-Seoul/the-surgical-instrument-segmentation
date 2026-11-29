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
- **Train:** real_train_1 + real_train_2
- **Val:** real_val_1, for early stopping
- **Test:** real_val_2 + real_val_3

> **Caution (added 2026-11-28).** In a k-fold layout, real_train_k and real_val_k usually
> partition the data for fold k, so real_train_1 can contain the images of real_val_2 and
> real_val_3. Image overlap between these splits was not checked when the runs in this
> repository were made, so their test results cannot be treated as held-out.
> The numbers of pairs actually used per run are listed in the run's `TRANSFER_NOTES.md`.

## Relevance to PhD
SISVSE provides annotated robotic gastrectomy footage, the closest public dataset to the
planned robotic gastrectomy work. A controlled CholecSeg8k → SISVSE transfer experiment
needs a fully trained CholecSeg8k checkpoint, a from-scratch control and disjoint splits.
