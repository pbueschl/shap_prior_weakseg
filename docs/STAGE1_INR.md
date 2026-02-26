# Stage 1: INR Shape Prior Pretraining

This stage trains an implicit decoder (INR) using an auto-decoder setup. Each instance has a
learnable latent code; the decoder maps (coords, latent) to occupancy.

## Script
```
python scripts/stage1_inr/train_inr.py --config configs/stage1_inr/train_inr.yaml
```

## Data expectations
- Input: per-instance binary masks stored as 3D volumes (TIF).
- The dataset loader is `shape_prior_weakseg.data.shape_prior_dataset.NucleiShapePriorDataset`.
- For non-TIF formats (e.g., NIfTI), add a new loader and update the config.

## Outputs
- Checkpoints written to `train.out` under a timestamped run directory.
- `best.pt` and `last.pt` contain both `decoder` and `codebook` state.

## Notes
- Coordinates are normalized to [-1, 1] in physical units.
- Optional Lipschitz regularization can be enabled via config.
