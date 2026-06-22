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
Using the provided 3-fold splits (real_train_1/2/3 and real_val_1/2/3):
- **Train:** real_train_1 + real_train_2 (6,730 frames)
- **Val:** real_val_1 (1,135 frames) — for early stopping
- **Test:** real_val_2 + real_val_3 (2,288 frames) — held-out evaluation

Note: real_train_3 is reserved. This split ensures the test set is never seen during
training or model selection.

## Relevance to PhD
SISVSE provides annotated robotic gastrectomy footage — the closest public dataset to the
planned SNUH robotic gastrectomy work. Transfer from CholecSeg8k (laparoscopic cholecystectomy)
to SISVSE (robotic gastrectomy) demonstrates the domain gap and the value of procedure-specific
fine-tuning.
