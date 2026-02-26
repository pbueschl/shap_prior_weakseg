from __future__ import annotations

import json
import os
import re
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

_FRAME_REGEX = re.compile(r"(\d+)")


def _ensure_seq(seq: str | int) -> str:
    s = str(seq)
    if s.isdigit() and len(s) < 2:
        s = s.zfill(2)
    return s


def _build_index_map(root: Path, prefix: str) -> Dict[int, Path]:
    mapping: Dict[int, Path] = {}
    for path in sorted(root.glob(f"{prefix}*.tif")):
        m = _FRAME_REGEX.findall(path.stem)
        if not m:
            continue
        idx = int(m[-1])
        mapping[idx] = path
    return mapping


def _build_index_map_with_slices(
    root: Path, prefix: str
) -> Dict[int, List[Tuple[Optional[int], Path]]]:
    mapping: Dict[int, List[Tuple[Optional[int], Path]]] = {}
    for path in sorted(root.glob(f"{prefix}*.tif")):
        parts = _FRAME_REGEX.findall(path.stem)
        if not parts:
            continue
        if len(parts) >= 2:
            time_idx = int(parts[-2])
            slice_idx = int(parts[-1])
        else:
            time_idx = int(parts[-1])
            slice_idx = None
        mapping.setdefault(time_idx, []).append((slice_idx, path))
    return mapping


def _read_tiff(path: Path) -> np.ndarray:
    return tifffile.imread(str(path))


def _ensure_3d(vol: np.ndarray) -> np.ndarray:
    if vol.ndim == 2:
        return vol[None, ...]
    return vol


def _load_gold(items: List[Tuple[Optional[int], Path]], raw_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    gold = np.zeros(raw_shape, dtype=np.int32)
    mask = np.zeros(raw_shape, dtype=np.uint8)
    has_slices = any(idx is not None for idx, _ in items)
    if has_slices:
        for slice_idx, path in items:
            if slice_idx is None or slice_idx < 0 or slice_idx >= raw_shape[0]:
                continue
            sl = _read_tiff(path).astype(np.int32)
            y_max = min(raw_shape[1], sl.shape[0])
            x_max = min(raw_shape[2], sl.shape[1])
            gold[slice_idx, :y_max, :x_max] = sl[:y_max, :x_max]
            mask[slice_idx, :y_max, :x_max] = 1
        return gold, mask.astype(np.float32)
    full = _ensure_3d(_read_tiff(items[0][1]).astype(np.int32))
    z_max = min(raw_shape[0], full.shape[0])
    y_max = min(raw_shape[1], full.shape[1])
    x_max = min(raw_shape[2], full.shape[2])
    gold[:z_max, :y_max, :x_max] = full[:z_max, :y_max, :x_max]
    mask[:z_max, :y_max, :x_max] = 1
    return gold, mask.astype(np.float32)


def _compute_markers(tracking: np.ndarray) -> np.ndarray:
    labels = np.unique(tracking)
    labels = labels[labels > 0]
    markers = np.zeros((len(labels), 4), dtype=np.float32)
    markers[:, 0] = labels.astype(np.float32)
    for i, lab in enumerate(labels):
        coords = np.argwhere(tracking == lab)
        if coords.size == 0:
            continue
        center = coords.mean(axis=0)
        markers[i, 1:] = center
    return markers


def _compute_marker_pool(tracking: np.ndarray, per_label: int) -> np.ndarray:
    labels = np.unique(tracking)
    labels = labels[labels > 0]
    if labels.size == 0 or per_label <= 0:
        return np.zeros((0, 4), dtype=np.float32)
    pts_list = []
    for lab in labels:
        coords = np.argwhere(tracking == lab)
        if coords.size == 0:
            continue
        if coords.shape[0] <= per_label:
            picks = coords
        else:
            idx = np.random.choice(coords.shape[0], size=per_label, replace=False)
            picks = coords[idx]
        lab_col = np.full((picks.shape[0], 1), float(lab), dtype=np.float32)
        pts = np.concatenate([lab_col, picks.astype(np.float32)], axis=1)
        pts_list.append(pts)
    if not pts_list:
        return np.zeros((0, 4), dtype=np.float32)
    return np.concatenate(pts_list, axis=0)


def _dilate(mask: np.ndarray, radius: Tuple[int, int, int]) -> np.ndarray:
    if max(radius) <= 0:
        return mask
    if ndimage is None:
        raise RuntimeError("scipy is required for derived cache generation")
    k = tuple(2 * r + 1 for r in radius)
    struct = np.ones(k, dtype=bool)
    return ndimage.binary_dilation(mask, structure=struct)


def _resolve_cache_root(data_cfg: dict, pre_cfg: dict) -> Path:
    cache_root = pre_cfg.get("cache_root") or data_cfg.get("cache_root")
    if cache_root:
        return Path(str(cache_root))
    data_root = Path(str(data_cfg.get("data_root")))
    dataset = str(data_cfg.get("dataset"))
    seq = _ensure_seq(data_cfg.get("sequence"))
    return data_root / "_shape_prior_weakseg_cache" / dataset / seq


def _patch_index_path(cache_root: Path, patch_size: Tuple[int, int, int], stride: Tuple[int, int, int]) -> Path:
    return cache_root / "patch_index" / (
        f"patches_ps{patch_size[0]}x{patch_size[1]}x{patch_size[2]}"
        f"_st{stride[0]}x{stride[1]}x{stride[2]}.npz"
    )


def _grid_starts(dim: int, patch: int, stride: int, cover_end: bool) -> list[int]:
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, stride))
    if cover_end:
        last = dim - patch
        if starts[-1] != last:
            starts.append(last)
    return starts


def _prefix_sum_3d(mask: np.ndarray) -> np.ndarray:
    ps = mask.cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)
    out = np.zeros((ps.shape[0] + 1, ps.shape[1] + 1, ps.shape[2] + 1), dtype=np.int64)
    out[1:, 1:, 1:] = ps
    return out


def _box_sum(ps: np.ndarray, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> int:
    return (
        ps[z1, y1, x1]
        - ps[z0, y1, x1]
        - ps[z1, y0, x1]
        - ps[z1, y1, x0]
        + ps[z0, y0, x1]
        + ps[z0, y1, x0]
        + ps[z1, y0, x0]
        - ps[z0, y0, x0]
    )


def _load_index(path: Path) -> tuple[np.ndarray, tuple[int, int, int] | None]:
    if path.suffix == ".npz":
        data = np.load(path)
        t = data["t"].astype(np.int32)
        z0 = data["z0"].astype(np.int32)
        y0 = data["y0"].astype(np.int32)
        x0 = data["x0"].astype(np.int32)
        fg = data["fg"].astype(np.float32)
        patch_size = None
        if "patch_size" in data:
            ps = data["patch_size"].astype(int).tolist()
            patch_size = (int(ps[0]), int(ps[1]), int(ps[2]))
    elif path.suffix == ".csv":
        raw = np.loadtxt(str(path), delimiter=",", skiprows=1)
        if raw.ndim == 1:
            raw = raw[None, :]
        t = raw[:, 0].astype(np.int32)
        z0 = raw[:, 1].astype(np.int32)
        y0 = raw[:, 2].astype(np.int32)
        x0 = raw[:, 3].astype(np.int32)
        fg = raw[:, 4].astype(np.float32)
        patch_size = None
    else:
        raise ValueError("index must be .npz or .csv")
    return np.stack([t, z0, y0, x0, fg], axis=1), patch_size


def _select_stratified(
    entries: np.ndarray,
    bins: tuple[float, float],
    ratios: tuple[float, float, float],
    num: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    low_thr, mid_thr = bins
    fg = entries[:, 4]
    low = np.where(fg <= low_thr)[0]
    mid = np.where((fg > low_thr) & (fg <= mid_thr))[0]
    high = np.where(fg > mid_thr)[0]
    buckets = [low, mid, high]
    ratios = np.asarray(ratios, dtype=np.float32)
    ratios = ratios / max(1e-8, ratios.sum())
    counts = (ratios * num).astype(int)
    while counts.sum() < num:
        counts[np.argmax(ratios)] += 1
    picks = []
    for b, c in zip(buckets, counts):
        if b.size == 0 or c <= 0:
            continue
        if b.size <= c:
            picks.append(b)
        else:
            picks.append(rng.choice(b, size=c, replace=False))
    if not picks:
        return entries[rng.choice(np.arange(entries.shape[0]), size=num, replace=False)]
    idx = np.concatenate(picks, axis=0)
    return entries[idx]


def _load_cached(cache_root: Path, kind: str, t: int) -> np.ndarray | None:
    path = cache_root / "volumes" / f"{kind}_{t:03d}.npy"
    if path.exists():
        return np.load(path)
    return None


def _process_volume(args: tuple) -> None:
    (
        t,
        raw_path,
        silver_path,
        track_path,
        gold_items,
        include_silver,
        include_gold,
        include_tracking,
        include_markers,
        marker_pool_size,
        out_vol_dir,
        out_derived_dir,
        ring_radius,
        pos_dilate_radius,
        bg_dilate_radius,
        overwrite,
        derived_enabled,
    ) = args

    out_vol_dir = Path(out_vol_dir)
    out_derived_dir = Path(out_derived_dir) if out_derived_dir else None

    raw_out = out_vol_dir / f"raw_{t:03d}.npy"
    silver_out = out_vol_dir / f"silver_{t:03d}.npy"
    tracking_out = out_vol_dir / f"tracking_{t:03d}.npy"
    gold_out = out_vol_dir / f"gold_{t:03d}.npy"
    gold_mask_out = out_vol_dir / f"gold_mask_{t:03d}.npy"
    markers_out = out_vol_dir / f"markers_{t:03d}.npy"
    marker_pool_out = out_vol_dir / f"marker_pool_{t:03d}.npy"
    ring_out = out_derived_dir / f"silver_ring_{t:03d}.npy" if out_derived_dir else None
    bg_out = out_derived_dir / f"silver_bg_{t:03d}.npy" if out_derived_dir else None

    if not overwrite and raw_out.exists():
        # minimal skip check
        if include_silver and not silver_out.exists():
            return
        if include_tracking and not tracking_out.exists():
            return
        if include_gold and (not gold_out.exists() or not gold_mask_out.exists()):
            return
        if include_markers and include_tracking and not markers_out.exists():
            return
        if marker_pool_size > 0 and include_tracking and not marker_pool_out.exists():
            return
        if derived_enabled and out_derived_dir is not None and (ring_out is None or bg_out is None):
            return
        if derived_enabled and out_derived_dir is not None and (not ring_out.exists() or not bg_out.exists()):
            return

    raw = _ensure_3d(_read_tiff(raw_path)).astype(np.float32)
    if raw.max() > 1.5:
        raw = raw / np.float32(255.0)
    np.save(raw_out, raw.astype(np.float32))

    silver = None
    if include_silver:
        if silver_path is not None:
            silver = _ensure_3d(_read_tiff(silver_path)).astype(np.int32)
        else:
            silver = np.zeros(raw.shape, dtype=np.int32)
        np.save(silver_out, silver)

    tracking = None
    if include_tracking:
        if track_path is not None:
            tracking = _ensure_3d(_read_tiff(track_path)).astype(np.int32)
        else:
            tracking = np.zeros(raw.shape, dtype=np.int32)
        np.save(tracking_out, tracking)

    if include_gold:
        if gold_items:
            gold, gold_mask = _load_gold(gold_items, raw.shape)
        else:
            gold = np.zeros(raw.shape, dtype=np.int32)
            gold_mask = np.zeros(raw.shape, dtype=np.float32)
        np.save(gold_out, gold)
        np.save(gold_mask_out, gold_mask.astype(np.float32))

    if include_markers and include_tracking and tracking is not None:
        markers = _compute_markers(tracking)
        np.save(markers_out, markers.astype(np.float32))
        if marker_pool_size > 0:
            pool = _compute_marker_pool(tracking, marker_pool_size)
            np.save(marker_pool_out, pool.astype(np.float32))

    if not derived_enabled or out_derived_dir is None:
        return
    if silver is None:
        return

    pos = silver > 0
    pos_d = _dilate(pos, pos_dilate_radius)
    outer = _dilate(pos, ring_radius)
    ring = np.logical_and(outer, np.logical_not(pos_d))
    bg = np.logical_not(_dilate(pos, bg_dilate_radius))

    if ring_out is not None:
        np.save(ring_out, ring.astype(np.uint8))
    if bg_out is not None:
        np.save(bg_out, bg.astype(np.uint8))


def precompute_volumes(data_cfg: dict, pre_cfg: dict, cache_root: Path, force: bool = False) -> None:
    vol_cfg = pre_cfg.get("volumes", {})
    if not bool(vol_cfg.get("enabled", True)):
        return

    data_root = Path(str(data_cfg.get("data_root")))
    dataset = str(data_cfg.get("dataset"))
    seq = _ensure_seq(data_cfg.get("sequence"))

    seq_root = data_root / dataset
    raw_dir = seq_root / seq
    gold_dir = seq_root / f"{seq}_GT" / "SEG"
    track_dir = seq_root / f"{seq}_GT" / "TRA"
    silver_dir = seq_root / f"{seq}_ST" / "SEG"
    legacy_silver_dir = seq_root / f"{seq}_SEG"

    if not raw_dir.exists():
        raise FileNotFoundError(f"Missing raw dir: {raw_dir}")

    raw_map = _build_index_map(raw_dir, prefix="t")
    silver_map: Dict[int, Path] = {}
    if silver_dir.exists():
        silver_map = _build_index_map(silver_dir, prefix="man_seg")
    elif legacy_silver_dir.exists():
        silver_map = _build_index_map(legacy_silver_dir, prefix="man_seg")

    gold_map: Dict[int, List[Tuple[Optional[int], Path]]] = {}
    if gold_dir.exists():
        gold_map = _build_index_map_with_slices(gold_dir, prefix="man_seg")

    track_map: Dict[int, Path] = {}
    if track_dir.exists():
        track_map = _build_index_map(track_dir, prefix="man_track")

    time_indices = sorted(raw_map.keys())
    if not time_indices:
        raise FileNotFoundError(f"No raw frames found in {raw_dir}")

    out_vol_dir = cache_root / "volumes"
    out_vol_dir.mkdir(parents=True, exist_ok=True)

    derived_cfg = vol_cfg.get("derived", {})
    derived_enabled = bool(derived_cfg.get("enabled", False))
    ring_radius = tuple(derived_cfg.get("ring_radius", [0, 10, 10]))
    pos_dilate_radius = tuple(derived_cfg.get("pos_dilate_radius", [0, 0, 0]))
    bg_dilate_radius = tuple(derived_cfg.get("bg_dilate_radius", [0, 10, 10]))

    out_derived_dir = None
    if derived_enabled:
        sig = (
            f"ring_{ring_radius[0]}_{ring_radius[1]}_{ring_radius[2]}"
            f"_pos_{pos_dilate_radius[0]}_{pos_dilate_radius[1]}_{pos_dilate_radius[2]}"
            f"_bg_{bg_dilate_radius[0]}_{bg_dilate_radius[1]}_{bg_dilate_radius[2]}"
        )
        out_derived_dir = cache_root / "derived" / sig
        out_derived_dir.mkdir(parents=True, exist_ok=True)

    include_silver = bool(vol_cfg.get("include_silver", False))
    include_gold = bool(vol_cfg.get("include_gold", False))
    include_tracking = bool(vol_cfg.get("include_tracking", True))
    include_markers = bool(vol_cfg.get("include_markers", True))
    marker_pool_size = int(vol_cfg.get("marker_pool_size", 0))
    workers = int(vol_cfg.get("workers", max(1, os.cpu_count() or 1)))

    meta = {
        "dataset": dataset,
        "sequence": seq,
        "created": datetime.now().isoformat(),
        "include_silver": include_silver,
        "include_gold": include_gold,
        "include_tracking": include_tracking,
        "include_markers": include_markers,
        "marker_pool_size": marker_pool_size,
        "derived_enabled": derived_enabled,
        "ring_radius": list(ring_radius),
        "pos_dilate_radius": list(pos_dilate_radius),
        "bg_dilate_radius": list(bg_dilate_radius),
    }
    (cache_root / "meta.json").write_text(json.dumps(meta, indent=2))
    if out_derived_dir is not None:
        (out_derived_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    tasks = []
    for t in time_indices:
        tasks.append(
            (
                t,
                raw_map[t],
                silver_map.get(t),
                track_map.get(t),
                gold_map.get(t, []),
                include_silver,
                include_gold,
                include_tracking,
                include_markers,
                marker_pool_size,
                out_vol_dir,
                out_derived_dir,
                ring_radius,
                pos_dilate_radius,
                bg_dilate_radius,
                bool(force),
                derived_enabled,
            )
        )

    if workers <= 1:
        for t in tasks:
            _process_volume(t)
        return

    ctx = get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_process_volume, tasks), start=1):
            if i % 10 == 0 or i == len(tasks):
                print(f"Processed {i}/{len(tasks)} volumes")


def precompute_patch_index(data_cfg: dict, pre_cfg: dict, cache_root: Path, force: bool = False) -> Path | None:
    idx_cfg = pre_cfg.get("patch_index", {})
    if not bool(idx_cfg.get("enabled", True)):
        return None

    data_root = Path(str(data_cfg.get("data_root")))
    dataset = str(data_cfg.get("dataset"))
    seq = _ensure_seq(data_cfg.get("sequence"))

    seq_root = data_root / dataset
    silver_dir = seq_root / f"{seq}_ST" / "SEG"
    legacy_silver_dir = seq_root / f"{seq}_SEG"
    if silver_dir.exists():
        silver_map = _build_index_map(silver_dir, prefix="man_seg")
    elif legacy_silver_dir.exists():
        silver_map = _build_index_map(legacy_silver_dir, prefix="man_seg")
    else:
        raise FileNotFoundError(f"No silver directory found at {silver_dir} or {legacy_silver_dir}")

    if not silver_map:
        raise FileNotFoundError(f"No silver masks found in {silver_dir} or {legacy_silver_dir}")

    patch_size = idx_cfg.get("patch_size") or data_cfg.get("patch_size")
    if patch_size is None:
        raise ValueError("patch_size is required for patch_index")
    patch_size = tuple(int(v) for v in patch_size)

    stride = idx_cfg.get("stride") or patch_size
    stride = tuple(int(v) for v in stride)

    cover_end = bool(idx_cfg.get("cover_end", True))

    out_path = _patch_index_path(cache_root, patch_size, stride)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        return out_path

    entries_t: list[int] = []
    entries_z: list[int] = []
    entries_y: list[int] = []
    entries_x: list[int] = []
    entries_fg: list[float] = []

    for t_idx in sorted(silver_map.keys()):
        silver = _ensure_3d(tifffile.imread(str(silver_map[t_idx])).astype(np.int32))
        z_dim, y_dim, x_dim = silver.shape
        mask = (silver > 0).astype(np.uint8)
        ps = _prefix_sum_3d(mask)

        z_starts = _grid_starts(z_dim, patch_size[0], stride[0], cover_end)
        y_starts = _grid_starts(y_dim, patch_size[1], stride[1], cover_end)
        x_starts = _grid_starts(x_dim, patch_size[2], stride[2], cover_end)

        for z0 in z_starts:
            z1 = min(z_dim, z0 + patch_size[0])
            for y0 in y_starts:
                y1 = min(y_dim, y0 + patch_size[1])
                for x0 in x_starts:
                    x1 = min(x_dim, x0 + patch_size[2])
                    vox = (z1 - z0) * (y1 - y0) * (x1 - x0)
                    if vox <= 0:
                        continue
                    fg_sum = _box_sum(ps, z0, z1, y0, y1, x0, x1)
                    fg_frac = float(fg_sum) / float(vox)
                    entries_t.append(int(t_idx))
                    entries_z.append(int(z0))
                    entries_y.append(int(y0))
                    entries_x.append(int(x0))
                    entries_fg.append(fg_frac)

    np.savez_compressed(
        out_path,
        t=np.asarray(entries_t, dtype=np.int32),
        z0=np.asarray(entries_z, dtype=np.int32),
        y0=np.asarray(entries_y, dtype=np.int32),
        x0=np.asarray(entries_x, dtype=np.int32),
        fg=np.asarray(entries_fg, dtype=np.float32),
        patch_size=np.asarray(patch_size, dtype=np.int32),
        stride=np.asarray(stride, dtype=np.int32),
    )

    print(f"Saved {len(entries_t)} patch entries to {out_path}")
    return out_path


def precompute_patch_cache(
    data_cfg: dict,
    pre_cfg: dict,
    cache_root: Path,
    index_path: Path,
    force: bool = False,
) -> Path:
    cache_cfg = pre_cfg.get("patch_cache", {})
    if not bool(cache_cfg.get("enabled", True)):
        return cache_root / "patch_cache" / "patches.csv"

    data_root = Path(str(data_cfg.get("data_root")))
    dataset = str(data_cfg.get("dataset"))
    seq = _ensure_seq(data_cfg.get("sequence"))

    entries, patch_size = _load_index(index_path)
    if patch_size is None:
        patch_size_cfg = cache_cfg.get("patch_size") or data_cfg.get("patch_size")
        if patch_size_cfg is None:
            raise ValueError("patch size missing from index and patch_cache config")
        patch_size = tuple(int(v) for v in patch_size_cfg)

    rng = np.random.RandomState(int(cache_cfg.get("seed", 0)))
    num_samples = int(cache_cfg.get("num_samples", 0))
    if num_samples and num_samples > 0:
        bins = tuple(cache_cfg.get("bins", [0.05, 0.15]))
        ratios = tuple(cache_cfg.get("ratios", [0.1, 0.2, 0.7]))
        entries = _select_stratified(entries, bins, ratios, int(num_samples), rng)

    out_dir = cache_root / "patch_cache"
    patches_dir = out_dir / "patches"
    if out_dir.exists() and (out_dir / "patches.csv").exists() and not force:
        return out_dir / "patches.csv"
    patches_dir.mkdir(parents=True, exist_ok=True)

    seq_root = data_root / dataset
    raw_dir = seq_root / seq
    track_dir = seq_root / f"{seq}_GT" / "TRA"
    silver_dir = seq_root / f"{seq}_ST" / "SEG"
    legacy_silver_dir = seq_root / f"{seq}_SEG"
    gold_dir = seq_root / f"{seq}_GT" / "SEG"

    raw_map = _build_index_map(raw_dir, prefix="t")
    track_map = _build_index_map(track_dir, prefix="man_track") if track_dir.exists() else {}
    silver_map = {}
    if silver_dir.exists():
        silver_map = _build_index_map(silver_dir, prefix="man_seg")
    elif legacy_silver_dir.exists():
        silver_map = _build_index_map(legacy_silver_dir, prefix="man_seg")
    gold_map = _build_index_map(gold_dir, prefix="man_seg") if gold_dir.exists() else {}

    include_silver = bool(cache_cfg.get("include_silver", False))
    include_gold = bool(cache_cfg.get("include_gold", False))
    include_tracking = bool(cache_cfg.get("include_tracking", True))

    order = np.argsort(entries[:, 0])
    entries = entries[order]

    patch_rows = []
    cur_t = None
    raw_vol = None
    tracking_vol = None
    silver_vol = None
    gold_vol = None
    gold_mask = None
    for i, (t, z0, y0, x0, fg) in enumerate(entries):
        t = int(t)
        if cur_t != t:
            cur_t = t
            raw_vol = _load_cached(cache_root, "raw", t)
            if raw_vol is None:
                raw_vol = _ensure_3d(tifffile.imread(str(raw_map[t])).astype(np.float32))
                if raw_vol.max() > 1.5:
                    raw_vol = raw_vol / np.float32(255.0)
            tracking_vol = None
            if include_tracking and t in track_map:
                tracking_vol = _load_cached(cache_root, "tracking", t)
                if tracking_vol is None:
                    tracking_vol = _ensure_3d(tifffile.imread(str(track_map[t])).astype(np.int32))
            silver_vol = None
            if include_silver and t in silver_map:
                silver_vol = _load_cached(cache_root, "silver", t)
                if silver_vol is None:
                    silver_vol = _ensure_3d(tifffile.imread(str(silver_map[t])).astype(np.int32))
            gold_vol = None
            gold_mask = None
            if include_gold and t in gold_map:
                gold_vol = _load_cached(cache_root, "gold", t)
                gold_mask = _load_cached(cache_root, "gold_mask", t)
                if gold_vol is None:
                    gold_vol = _ensure_3d(tifffile.imread(str(gold_map[t])).astype(np.int32))
                if gold_mask is None and gold_vol is not None:
                    gold_mask = (gold_vol > 0).astype(np.float32)

        z0 = int(z0)
        y0 = int(y0)
        x0 = int(x0)
        z1 = min(raw_vol.shape[0], z0 + patch_size[0])
        y1 = min(raw_vol.shape[1], y0 + patch_size[1])
        x1 = min(raw_vol.shape[2], x0 + patch_size[2])
        raw_patch = raw_vol[z0:z1, y0:y1, x0:x1]
        out = {"raw": raw_patch.astype(np.float32, copy=False)}
        if tracking_vol is not None:
            out["tracking"] = tracking_vol[z0:z1, y0:y1, x0:x1].astype(np.int32, copy=False)
        if silver_vol is not None:
            out["silver"] = silver_vol[z0:z1, y0:y1, x0:x1].astype(np.int32, copy=False)
        if gold_vol is not None:
            out["gold"] = gold_vol[z0:z1, y0:y1, x0:x1].astype(np.int32, copy=False)
        if gold_mask is not None:
            out["gold_mask"] = gold_mask[z0:z1, y0:y1, x0:x1].astype(np.float32, copy=False)

        patch_name = f"patch_{i:06d}.npz"
        np.savez(patches_dir / patch_name, **out)
        patch_rows.append([i, t, z0, y0, x0, float(fg), f"patches/{patch_name}"])

    index_out = out_dir / "patches.csv"
    header = "idx,t,z0,y0,x0,fg,file"
    np.savetxt(index_out, np.asarray(patch_rows, dtype=object), fmt="%s", delimiter=",", header=header, comments="")

    meta = {
        "dataset": dataset,
        "sequence": seq,
        "index": str(index_path.resolve()),
        "num_samples": int(entries.shape[0]),
        "patch_size": list(patch_size),
        "include_silver": include_silver,
        "include_gold": include_gold,
        "include_tracking": include_tracking,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Wrote {len(patch_rows)} patches to {out_dir}")
    return index_out


def run_precompute_ctc(data_cfg: dict, pre_cfg: dict, artifact: str, force: bool = False) -> None:
    cache_root = _resolve_cache_root(data_cfg, pre_cfg)
    cache_root.mkdir(parents=True, exist_ok=True)

    artifact = str(artifact).lower()
    if artifact not in {"volumes", "patch_index", "patch_cache", "all"}:
        raise ValueError("artifact must be one of: volumes, patch_index, patch_cache, all")

    if artifact in {"volumes", "all"}:
        precompute_volumes(data_cfg, pre_cfg, cache_root, force=force)

    index_path = None
    if artifact in {"patch_index", "all"}:
        index_path = precompute_patch_index(data_cfg, pre_cfg, cache_root, force=force)

    if artifact in {"patch_cache", "all"}:
        cache_cfg = pre_cfg.get("patch_cache", {})
        index_override = cache_cfg.get("index")
        if index_override:
            index_path = Path(str(index_override))
        elif index_path is None:
            index_path = precompute_patch_index(data_cfg, pre_cfg, cache_root, force=force)
        if index_path is None:
            raise RuntimeError("patch_cache requires a patch_index")
        precompute_patch_cache(data_cfg, pre_cfg, cache_root, index_path, force=force)
