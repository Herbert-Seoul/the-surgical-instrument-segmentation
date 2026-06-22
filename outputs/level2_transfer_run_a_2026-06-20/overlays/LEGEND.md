# Overlay Color Legend

- **Green** = True Positive (correctly detected instrument)
- **Red** = False Positive (predicted instrument where there is none)
- **Blue** = False Negative (missed instrument)

Files are named: `{category}_{rank}_iou{score}_{frame}.png`
- `failure_*` = worst IoU (most errors)
- `success_*` = best IoU
- `random_*` = representative middle cases
