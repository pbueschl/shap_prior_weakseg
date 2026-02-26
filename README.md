# Shape Prior Weak Seg

This subproject contains the clean two-stage pipeline for the ECCV submission.

Stages:
1. `stage1_inr`: train the implicit shape prior (INR) on instance masks.
2. `stage2_marker`: train the marker-conditioned weakly supervised model using the frozen INR.

The legacy folders `nuclei_agent` and `nuclei_agent_cycle` remain unchanged for reference.

## Layout

- `configs/`
  - `stage1_inr/`: INR pretraining configs
  - `stage2_marker/`: marker-conditioned training configs
- `scripts/`
  - `stage1_inr/train_inr.py`
  - `stage1_inr/visualize_inr.py`
  - `stage2_marker/train_marker.py`
  - `precompute.py`
- `src/shape_prior_weakseg/`: shared code (models, datasets, utilities, precompute)
- `docs/`: method notes and dataset extension notes
- `baselines/`: placeholders for strong baselines

## Quick start

Stage 1 (INR pretraining):
```
python scripts/stage1_inr/train_inr.py --config configs/stage1_inr/train_inr.yaml
```

Stage 2 (marker-conditioned training):
```
python scripts/stage2_marker/train_marker.py --config configs/stage2_marker/train_marker.yaml
```

## Precompute

```
python scripts/precompute.py --config configs/stage2_marker/train_marker.yaml --artifact patch_cache
```

Precompute settings live in the dataset YAML under `configs/stage2_marker/datasets/`.
