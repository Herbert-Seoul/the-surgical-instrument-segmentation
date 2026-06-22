# Legacy Training Logs (Illustrative Only)

> **⚠️ WARNING:** These console excerpts are from a single development training run
> using a **random 80/20 frame-level split** (note `1616` validation frames = 20% of 8,080).
> Frame-level splits suffer temporal leakage and overstate generalization.
> These numbers are **not** an authoritative result and are **not** backed by a committed
> evidence packet. **Do not cite them.**
>
> The only validated results are the full-dataset 5-fold leave-videos-out CV in
> [`RUNPOD_FULL_CV_RESULTS.md`](RUNPOD_FULL_CV_RESULTS.md).

## Training Convergence (15 epochs, frame-level split)

```
Epoch 1/15:  Average Loss: 0.0683
Epoch 2/15:  Average Loss: 0.0382
Epoch 3/15:  Average Loss: 0.0303
...
Epoch 15/15: Average Loss: 0.0187
```

## Evaluation on Frame-Level Split (LEAKY — do not cite)

```
Overall accuracy: 0.9948
Mean IoU (instrument classes): 0.8723
Mean Dice (instrument classes): 0.9318
    background → IoU 0.995 | Dice 0.997
    instrument → IoU 0.872 | Dice 0.932
```

These inflated numbers are expected from a frame-level split where near-identical
adjacent frames appear in both train and test sets.
