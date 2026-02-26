# Datasets

Current supported dataset in stage 2:
- CTC weak supervision (markers from tracking labels)

Planned extensions:
- VerSe (vertebrae). Requires a new dataset loader and configs.
- Additional dataset (TBD).

## Config layering

Stage 2 uses a two-level config structure:
- `configs/stage2_marker/components/data.yaml` defines the full schema and defaults.
- `configs/stage2_marker/datasets/*.yaml` overrides only dataset-specific fields.

The `train_marker.yaml` include list loads `components/data.yaml` first, then the dataset file.
Later includes override earlier ones.

## Precompute settings

All precompute settings live **only** in the dataset YAML (`datasets/*.yaml`).
The unified CLI reads them directly.

Add new loaders under `src/shape_prior_weakseg/data/` and update
`scripts/stage2_marker/train_marker.py` dataset factory to register them.
