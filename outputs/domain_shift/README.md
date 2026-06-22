# Domain-shift statistics evidence

Status: **blocked / not yet citable**.

The repository contains qualitative Video01/Video80 visualizations under
`outputs/figures/`, but the generated mask directories used for the historical
coverage table are not committed and are not present in the current workspace.
Therefore the old Video01/Video80 coverage numbers must not be cited as
quantitative results.

To make this section citable, regenerate masks for the relevant videos and run:

```bash
python scripts/analyze_mask_statistics.py \
  --generated-dir outputs/generated/video01 \
  --output-json outputs/domain_shift/video01_mask_statistics.json \
  --seed 1337

python scripts/analyze_mask_statistics.py \
  --generated-dir outputs/generated/video80 \
  --output-json outputs/domain_shift/video80_mask_statistics.json \
  --seed 1337
```

Commit the resulting JSON files, this README with exact commands/seed, and the
source-model provenance. Until then, the domain-shift figures remain qualitative.
