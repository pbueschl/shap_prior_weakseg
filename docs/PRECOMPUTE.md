# Precompute Pipeline

We use a single entry point with dataset-specific backends.

## CLI
```
python scripts/precompute.py --config configs/stage2_marker/train_marker.yaml --artifact patch_cache
```

Artifacts:
- `volumes`: cache raw (and optional silver/gold/tracking) volumes
- `patch_index`: compute patch grid + fg fractions
- `patch_cache`: write actual patches and `patches.csv`
- `all`: run volumes -> patch_index -> patch_cache

## Config
Precompute settings live **only** in the dataset YAML:
`configs/stage2_marker/datasets/*.yaml`

Example (CTC):
```
precompute:
  cache_root: null
  volumes:
    enabled: true
    include_tracking: true
  patch_index:
    enabled: true
    patch_size: [16,128,128]
    stride: [16,128,128]
  patch_cache:
    enabled: true
    num_samples: 0
```

## Patch cache auto-resolution
If `data.sample_mode=patch_cache` and `data.patch_cache_index` is null/auto,
`train_marker.py` resolves it to:
```
{cache_root or data_root/_shape_prior_weakseg_cache}/{dataset}/{sequence}/patch_cache/patches.csv
```
