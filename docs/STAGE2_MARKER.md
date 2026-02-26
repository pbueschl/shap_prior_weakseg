# Stage 2: Marker-Conditioned Weak Supervision

This stage trains the query model to place learned shape priors using sparse interior markers.
The INR decoder is typically frozen and loaded from stage 1.

## Script
```
python scripts/stage2_marker/train_marker.py --config configs/stage2_marker/train_marker.yaml
```

## Supervision signal
- Marker inclusion/exclusion:
  - Each marker must lie inside its own instance.
  - Markers must lie outside other instances.
- Center attraction: query centers are pulled toward their markers.

## Optional regularizers
- Manifold match to INR codebook
- Scale band penalty
- Entropy / coverage / overlap (optional)
- Parameter-level equivariance under 90-degree rotations and flips

## Planned extensions
- Point drop experiments: drop 25% then 50% of markers; rely on equivariance.
- Optional weak reconstruction (new design, not the legacy cycle).
