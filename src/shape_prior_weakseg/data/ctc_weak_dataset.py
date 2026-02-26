from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
import tifffile
from scipy import ndimage

_FRAME_REGEX = re.compile(r"(\d+)")


@dataclass
class PatchSampler:
    patch_size: Tuple[int, int, int]

    def sample_random(self, volume_shape: Tuple[int, int, int]) -> Tuple[slice, slice, slice]:
        return tuple(
            self._sample_axis(dim, target) for dim, target in zip(volume_shape, self.patch_size)
        )

    def sample_centered(self, volume_shape: Tuple[int, int, int]) -> Tuple[slice, slice, slice]:
        slices = []
        for dim, target in zip(volume_shape, self.patch_size):
            if dim <= target:
                slices.append(slice(0, dim))
            else:
                start = (dim - target) // 2
                slices.append(slice(start, start + target))
        return tuple(slices)  # type: ignore[return-value]

    def sample_around_point(
        self, volume_shape: Tuple[int, int, int], point: Tuple[int, int, int]
    ) -> Tuple[slice, slice, slice]:
        slices = []
        for dim, target, p in zip(volume_shape, self.patch_size, point):
            if dim <= target:
                slices.append(slice(0, dim))
            else:
                start = max(0, min(p - target // 2, dim - target))
                slices.append(slice(start, start + target))
        return tuple(slices)  # type: ignore[return-value]

    @staticmethod
    def _sample_axis(dim: int, target: int) -> slice:
        if dim <= target:
            return slice(0, dim)
        start = np.random.randint(0, dim - target + 1)
        return slice(start, start + target)


class CTCWeakDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        dataset: str,
        sequence: str,
        patch_size: Tuple[int, int, int],
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        split: str = "train",
        val_fraction: float = 0.1,
        use_silver: bool = True,
        use_gold: bool = True,
        use_tracking: bool = True,
        require_silver: bool = True,
        max_markers: int = 128,
        cache_root: Optional[str] = None,
        use_cache: bool = True,
        cache_mmap: bool = True,
        preload_cache: bool = False,
        use_derived_cache: bool = True,
        derived_ring_radius: Optional[Tuple[int, int, int]] = None,
        derived_pos_dilate_radius: Optional[Tuple[int, int, int]] = None,
        derived_bg_dilate_radius: Optional[Tuple[int, int, int]] = None,
        sample_mode: str = "random",
        fixed_origin: Optional[Tuple[int, int, int]] = None,
        fixed_marker_index: Optional[int] = None,
        stratified_index: Optional[str] = None,
        stratified_bins: Optional[Tuple[float, float]] = None,
        stratified_ratios: Optional[Tuple[float, float, float]] = None,
        stratified_epoch_samples: int = 0,
        marker_sampling: str = "patch",
        marker_pool_size: int = 0,
        timing: bool = False,
        patch_cache_index: Optional[str] = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.dataset = dataset
        seq = str(sequence)
        if seq.isdigit() and len(seq) < 2:
            seq = seq.zfill(2)
        self.sequence = seq
        self.patch_size = patch_size
        self.spacing = spacing
        self.split = split
        self.val_fraction = val_fraction
        self.use_silver = use_silver
        self.use_gold = use_gold
        self.use_tracking = use_tracking
        self.require_silver = require_silver
        self.max_markers = max_markers
        self.patch_sampler = PatchSampler(patch_size)
        self.use_cache = use_cache
        self.cache_mmap = bool(cache_mmap)
        self.preload_cache = bool(preload_cache)
        self._preload: Dict[str, Dict[int, np.ndarray]] = {}
        self.use_derived_cache = use_derived_cache
        self.cache_root = Path(cache_root) if cache_root else (
            self.data_root / "_shape_prior_weakseg_cache" / self.dataset / self.sequence
        )
        self.derived_ring_radius = derived_ring_radius
        self.derived_pos_dilate_radius = derived_pos_dilate_radius
        self.derived_bg_dilate_radius = derived_bg_dilate_radius
        self._derived_root: Optional[Path] = None
        if (
            self.use_derived_cache
            and self.derived_ring_radius is not None
            and self.derived_pos_dilate_radius is not None
            and self.derived_bg_dilate_radius is not None
        ):
            rz, ry, rx = self.derived_ring_radius
            pz, py, px = self.derived_pos_dilate_radius
            bz, by, bx = self.derived_bg_dilate_radius
            sig = f"ring_{rz}_{ry}_{rx}_pos_{pz}_{py}_{px}_bg_{bz}_{by}_{bx}"
            self._derived_root = self.cache_root / "derived" / sig

        self._raw_map: Dict[int, Path] = {}
        self._silver_map: Dict[int, Path] = {}
        self._gold_map: Dict[int, List[Tuple[Optional[int], Path]]] = {}
        self._track_map: Dict[int, Path] = {}

        self._time_indices: List[int] = []
        self._split_indices: List[int] = []
        self._cache_stats = {
            "cache_hit": Counter(),
            "cache_miss": Counter(),
            "tiff": Counter(),
            "missing": Counter(),
        }

        self._initialize_paths()
        if self.preload_cache and self.use_cache:
            self._preload_cache()
        self.sample_mode = str(sample_mode).lower()
        if self.sample_mode not in {"random", "marker", "fixed", "stratified", "patch_cache"}:
            raise ValueError("sample_mode must be 'random', 'marker', 'fixed', 'stratified', or 'patch_cache'")
        self.fixed_origin = fixed_origin
        self.fixed_marker_index = fixed_marker_index
        self.stratified_index = stratified_index
        self.stratified_bins = stratified_bins or (0.05, 0.15)
        self.stratified_ratios = stratified_ratios or (0.1, 0.2, 0.7)  # low, mid, high
        self.stratified_epoch_samples = int(stratified_epoch_samples)
        self.patch_cache_index = patch_cache_index
        self._patch_cache_entries: Optional[np.ndarray] = None
        if self.sample_mode == "patch_cache":
            if self.patch_cache_index is None:
                raise ValueError("patch_cache_index must be provided when sample_mode='patch_cache'")
            self._load_patch_cache_index()
        self.marker_sampling = str(marker_sampling).lower()
        if self.marker_sampling not in {"patch", "full"}:
            raise ValueError("marker_sampling must be 'patch' or 'full'")
        self.marker_pool_size = int(marker_pool_size)
        self.timing_enabled = bool(timing)
        self._timing_stats = {
            "count": 0,
            "total": 0.0,
            "load_tracking": 0.0,
            "marker_sampling": 0.0,
        }
        self._stratified_entries: Optional[np.ndarray] = None
        self._stratified_buckets: Optional[dict[str, np.ndarray]] = None
        if self.sample_mode == "stratified":
            if self.stratified_index is None:
                raise ValueError("stratified_index must be provided when sample_mode='stratified'")
            self._load_stratified_index()

    def _load_stratified_index(self) -> None:
        index_path = Path(self.stratified_index)
        if not index_path.exists():
            raise FileNotFoundError(f"Stratified index not found: {index_path}")

        if index_path.suffix == ".npz":
            data = np.load(index_path)
            t = data["t"].astype(np.int32, copy=False)
            z0 = data["z0"].astype(np.int32, copy=False)
            y0 = data["y0"].astype(np.int32, copy=False)
            x0 = data["x0"].astype(np.int32, copy=False)
            fg = data["fg"].astype(np.float32, copy=False)
        elif index_path.suffix == ".csv":
            raw = np.loadtxt(str(index_path), delimiter=",", skiprows=1)
            if raw.ndim == 1:
                raw = raw[None, :]
            t = raw[:, 0].astype(np.int32)
            z0 = raw[:, 1].astype(np.int32)
            y0 = raw[:, 2].astype(np.int32)
            x0 = raw[:, 3].astype(np.int32)
            fg = raw[:, 4].astype(np.float32)
        else:
            raise ValueError("stratified_index must be .npz or .csv")

        entries = np.stack([t, z0, y0, x0, fg], axis=1)
        allowed = set(self._split_indices if self.split in {"train", "val"} else self._time_indices)
        mask = np.array([int(v[0]) in allowed for v in entries], dtype=bool)
        entries = entries[mask]
        if entries.shape[0] == 0:
            raise RuntimeError("Stratified index has no entries for this split.")

        low_thr, mid_thr = self.stratified_bins
        fg_vals = entries[:, 4]
        low_idx = np.where(fg_vals <= low_thr)[0]
        mid_idx = np.where((fg_vals > low_thr) & (fg_vals <= mid_thr))[0]
        high_idx = np.where(fg_vals > mid_thr)[0]
        self._stratified_entries = entries
        self._stratified_buckets = {
            "low": low_idx,
            "mid": mid_idx,
            "high": high_idx,
        }

    def _load_patch_cache_index(self) -> None:
        path = Path(self.patch_cache_index)
        if not path.exists():
            raise FileNotFoundError(f"Patch cache index not found: {path}")
        raw = np.loadtxt(str(path), delimiter=",", skiprows=1, dtype=str)
        if raw.ndim == 1:
            raw = raw[None, :]
        # columns: idx,t,z0,y0,x0,fg,file
        t = raw[:, 1].astype(np.int32)
        z0 = raw[:, 2].astype(np.int32)
        y0 = raw[:, 3].astype(np.int32)
        x0 = raw[:, 4].astype(np.int32)
        fg = raw[:, 5].astype(np.float32)
        files = raw[:, 6]
        entries = np.empty((raw.shape[0], 6), dtype=object)
        entries[:, 0] = t
        entries[:, 1] = z0
        entries[:, 2] = y0
        entries[:, 3] = x0
        entries[:, 4] = fg
        entries[:, 5] = files
        self._patch_cache_entries = entries

    def _initialize_paths(self) -> None:
        seq_root = self.data_root / self.dataset
        raw_dir = seq_root / self.sequence
        gold_dir = seq_root / f"{self.sequence}_GT" / "SEG"
        track_dir = seq_root / f"{self.sequence}_GT" / "TRA"
        silver_dir = seq_root / f"{self.sequence}_ST" / "SEG"
        legacy_silver_dir = seq_root / f"{self.sequence}_SEG"

        if not raw_dir.exists():
            raise FileNotFoundError(f"Missing raw dir: {raw_dir}")

        self._raw_map = self._build_index_map(raw_dir, prefix="t")
        if silver_dir.exists():
            self._silver_map = self._build_index_map(silver_dir, prefix="man_seg")
        elif legacy_silver_dir.exists():
            self._silver_map = self._build_index_map(legacy_silver_dir, prefix="man_seg")
        if gold_dir.exists():
            self._gold_map = self._build_index_map_with_slices(gold_dir, prefix="man_seg")
        if track_dir.exists():
            self._track_map = self._build_index_map(track_dir, prefix="man_track")

        self._time_indices = sorted(self._raw_map.keys())
        if not self._time_indices:
            raise FileNotFoundError(f"No raw frames found in {raw_dir}")
        if self.require_silver:
            if not self._silver_map:
                raise FileNotFoundError(
                    f"No silver masks found in {silver_dir} or {legacy_silver_dir} "
                    f"but require_silver=true."
                )
            self._time_indices = [t for t in self._time_indices if t in self._silver_map]
            if not self._time_indices:
                raise FileNotFoundError(
                    f"No frames with silver masks found in {silver_dir} or {legacy_silver_dir} "
                    f"but require_silver=true."
                )

        if self.split not in {"train", "val"}:
            self._split_indices = self._time_indices
            return

        val_count = 0
        if len(self._time_indices) > 1 and self.val_fraction > 0.0:
            val_count = int(round(len(self._time_indices) * self.val_fraction))
            val_count = max(1, min(val_count, len(self._time_indices) - 1))
        if self.split == "val":
            self._split_indices = self._time_indices[-val_count:] if val_count > 0 else []
        else:
            self._split_indices = self._time_indices[:-val_count] if val_count > 0 else self._time_indices

    @staticmethod
    def _read_tiff(path: Path) -> np.ndarray:
        return tifffile.imread(str(path))

    def _cache_path(self, kind: str, t: int) -> Path:
        return self.cache_root / "volumes" / f"{kind}_{t:03d}.npy"

    def _derived_path(self, kind: str, t: int) -> Optional[Path]:
        if self._derived_root is None:
            return None
        return self._derived_root / f"{kind}_{t:03d}.npy"

    def _build_index_map(self, root: Path, prefix: str) -> Dict[int, Path]:
        mapping: Dict[int, Path] = {}
        for path in sorted(root.glob(f"{prefix}*.tif")):
            m = _FRAME_REGEX.findall(path.stem)
            if not m:
                continue
            idx = int(m[-1])
            mapping[idx] = path
        return mapping

    def _build_index_map_with_slices(
        self, root: Path, prefix: str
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

    def _preload_cache(self) -> None:
        kinds = ["raw", "silver", "tracking", "gold", "gold_mask"]
        for kind in kinds:
            store: Dict[int, np.ndarray] = {}
            for t in self._time_indices:
                path = self._cache_path(kind, t)
                if not path.exists():
                    continue
                store[t] = np.load(path)
            if store:
                self._preload[kind] = store

    def _load_volume(self, mapping: Dict[int, Path], t: int, dtype: np.dtype, kind: str) -> Optional[np.ndarray]:
        if self.use_cache:
            if self.preload_cache and kind in self._preload and t in self._preload[kind]:
                self._cache_stats["cache_hit"][kind] += 1
                return self._preload[kind][t]
            cache_path = self._cache_path(kind, t)
            if cache_path.exists():
                # Use memmap to avoid reading full volume
                self._cache_stats["cache_hit"][kind] += 1
                if self.cache_mmap:
                    return np.load(cache_path, mmap_mode="r")
                return np.load(cache_path)
            self._cache_stats["cache_miss"][kind] += 1
        if t not in mapping:
            self._cache_stats["missing"][kind] += 1
            return None
        self._cache_stats["tiff"][kind] += 1
        vol = self._read_tiff(mapping[t]).astype(dtype)
        if vol.ndim == 2:
            vol = vol[None, ...]
        return vol

    def _load_gold(self, t: int, raw_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_cache:
            gold_path = self._cache_path("gold", t)
            mask_path = self._cache_path("gold_mask", t)
            if gold_path.exists() and mask_path.exists():
                self._cache_stats["cache_hit"]["gold"] += 1
                self._cache_stats["cache_hit"]["gold_mask"] += 1
                if self.cache_mmap:
                    gold = np.load(gold_path, mmap_mode="r")
                    mask = np.load(mask_path, mmap_mode="r")
                else:
                    gold = np.load(gold_path)
                    mask = np.load(mask_path)
                return gold, mask
            self._cache_stats["cache_miss"]["gold"] += 1
            self._cache_stats["cache_miss"]["gold_mask"] += 1
        if t not in self._gold_map:
            self._cache_stats["missing"]["gold"] += 1
            self._cache_stats["missing"]["gold_mask"] += 1
            return np.zeros(raw_shape, dtype=np.int32), np.zeros(raw_shape, dtype=np.float32)
        items = self._gold_map[t]
        has_slices = any(idx is not None for idx, _ in items)
        gold = np.zeros(raw_shape, dtype=np.int32)
        mask = np.zeros(raw_shape, dtype=np.float32)
        if has_slices:
            for slice_idx, path in items:
                if slice_idx is None or slice_idx < 0 or slice_idx >= raw_shape[0]:
                    continue
                self._cache_stats["tiff"]["gold"] += 1
                self._cache_stats["tiff"]["gold_mask"] += 1
                sl = self._read_tiff(path).astype(np.int32)
                y_max = min(raw_shape[1], sl.shape[0])
                x_max = min(raw_shape[2], sl.shape[1])
                gold[slice_idx, :y_max, :x_max] = sl[:y_max, :x_max]
                mask[slice_idx, :y_max, :x_max] = 1.0
            return gold, mask
        full = self._read_tiff(items[0][1]).astype(np.int32)
        self._cache_stats["tiff"]["gold"] += 1
        self._cache_stats["tiff"]["gold_mask"] += 1
        if full.ndim == 2:
            full = full[None, ...]
        z_max = min(raw_shape[0], full.shape[0])
        y_max = min(raw_shape[1], full.shape[1])
        x_max = min(raw_shape[2], full.shape[2])
        gold[:z_max, :y_max, :x_max] = full[:z_max, :y_max, :x_max]
        mask[:z_max, :y_max, :x_max] = 1.0
        return gold, mask

    def cache_stats(self) -> Dict[str, Dict[str, int]]:
        return {k: dict(v) for k, v in self._cache_stats.items()}

    def timing_stats(self, reset: bool = False) -> Dict[str, float]:
        stats = dict(self._timing_stats)
        if reset:
            self._timing_stats = {
                "count": 0,
                "total": 0.0,
                "load_tracking": 0.0,
                "marker_sampling": 0.0,
            }
        return stats

    def _compute_markers(self, tracking: np.ndarray) -> np.ndarray:
        if tracking is None:
            return np.zeros((0, 4), dtype=np.float32)
        labels = np.unique(tracking)
        labels = labels[labels > 0]
        markers = np.zeros((len(labels), 4), dtype=np.float32)
        markers[:, 0] = labels.astype(np.float32)
        for i, lab in enumerate(labels):
            coords = np.argwhere(tracking == lab)
            if coords.size == 0:
                continue
            pick = np.random.randint(0, coords.shape[0])
            markers[i, 1:] = coords[pick]
        return markers

    def _load_markers(self, t: int, tracking: Optional[np.ndarray]) -> np.ndarray:
        # Do not use cached markers to allow random sampling per epoch.
        return self._compute_markers(tracking) if tracking is not None else np.zeros((0, 4), dtype=np.float32)

    def _load_marker_pool(self, t: int) -> Optional[np.ndarray]:
        if not self.use_cache or self.marker_pool_size <= 0:
            return None
        pool_path = self._cache_path("marker_pool", t)
        if pool_path.exists():
            self._cache_stats["cache_hit"]["marker_pool"] += 1
            return np.load(pool_path, mmap_mode="r")
        self._cache_stats["cache_miss"]["marker_pool"] += 1
        return None

    @staticmethod
    def _sample_from_pool(pool: np.ndarray) -> np.ndarray:
        # pool shape: (N, 4) [label, z, y, x]
        if pool.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        labels = np.unique(pool[:, 0]).astype(np.int32)
        out = np.zeros((len(labels), 4), dtype=np.float32)
        for i, lab in enumerate(labels):
            pts = pool[pool[:, 0] == lab]
            pick = np.random.randint(0, pts.shape[0])
            out[i] = pts[pick]
        return out

    @staticmethod
    def _patch_local_markers(tracking_patch: np.ndarray, origin: np.ndarray) -> np.ndarray:
        labels = np.unique(tracking_patch)
        labels = labels[labels > 0]
        if labels.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        markers = np.zeros((labels.shape[0], 4), dtype=np.float32)
        markers[:, 0] = labels.astype(np.float32)
        for i, lab in enumerate(labels):
            pts = np.argwhere(tracking_patch == lab)
            if pts.size == 0:
                continue
            pick = np.random.randint(0, pts.shape[0])
            p = pts[pick]
            # store in patch-local coords
            markers[i, 1:] = p
        return markers

    def _filter_markers(
        self,
        markers: np.ndarray,
        origin: np.ndarray,
        patch_shape: Tuple[int, int, int],
        tracking: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if markers.shape[0] == 0:
            return markers
        coords = markers[:, 1:4] - origin[None, :]
        upper = np.array(patch_shape, dtype=coords.dtype)
        inside = np.all(coords >= 0, axis=1) & np.all(coords < upper[None, :], axis=1)
        if tracking is None:
            coords = coords[inside]
            markers = markers[inside].copy()
            markers[:, 1:4] = coords
            return markers

        # For instances that overlap the patch, resample a point inside the patch.
        valid_markers = []
        for i, lab in enumerate(markers[:, 0].astype(np.int32)):
            if inside[i]:
                valid_markers.append([lab, coords[i, 0], coords[i, 1], coords[i, 2]])
                continue
            # sample a point within the patch for this label, if any
            z0, y0, x0 = origin.astype(int)
            z1 = z0 + patch_shape[0]
            y1 = y0 + patch_shape[1]
            x1 = x0 + patch_shape[2]
            sub = tracking[z0:z1, y0:y1, x0:x1]
            pts = np.argwhere(sub == lab)
            if pts.size == 0:
                continue
            pick = np.random.randint(0, pts.shape[0])
            p = pts[pick]
            valid_markers.append([lab, p[0], p[1], p[2]])

        if not valid_markers:
            return np.zeros((0, 4), dtype=np.float32)
        markers = np.array(valid_markers, dtype=np.float32)
        return markers

    def _pad_markers(self, markers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        padded = np.zeros((self.max_markers, 3), dtype=np.float32)
        mask = np.zeros((self.max_markers,), dtype=np.float32)
        count = min(self.max_markers, markers.shape[0])
        if count > 0:
            padded[:count] = markers[:count, 1:4]
            mask[:count] = 1.0
        return padded, mask

    def __len__(self) -> int:
        if self.sample_mode == "patch_cache":
            return int(self._patch_cache_entries.shape[0]) if self._patch_cache_entries is not None else 0
        if self.sample_mode == "stratified" and self.split == "train":
            if self.stratified_epoch_samples > 0:
                return self.stratified_epoch_samples
            return len(self._split_indices)
        if self.split in {"train", "val"}:
            return len(self._split_indices)
        return len(self._time_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t_start = time.perf_counter() if self.timing_enabled else 0.0
        tracking_time = 0.0
        marker_time = 0.0
        if self.sample_mode == "patch_cache":
            if self._patch_cache_entries is None or self._patch_cache_entries.shape[0] == 0:
                raise RuntimeError("Patch cache index is empty.")
            row = self._patch_cache_entries[idx % self._patch_cache_entries.shape[0]]
            t_idx = int(row[0])
            patch_origin = np.array([int(row[1]), int(row[2]), int(row[3])])
            patch_file = Path(self.patch_cache_index).parent / str(row[5])
            data = np.load(patch_file)
            raw = data["raw"].astype(np.float32, copy=False)
            silver = data["silver"].astype(np.int32, copy=False) if "silver" in data else np.zeros(raw.shape, dtype=np.int32)
            gold = data["gold"].astype(np.int32, copy=False) if "gold" in data else np.zeros(raw.shape, dtype=np.int32)
            gold_mask = data["gold_mask"].astype(np.float32, copy=False) if "gold_mask" in data else np.zeros(raw.shape, dtype=np.float32)
            tracking = data["tracking"].astype(np.int32, copy=False) if "tracking" in data else None
            markers_full = self._load_markers(t_idx, tracking) if tracking is not None else np.zeros((0, 4), dtype=np.float32)
            marker_pool = None
            silver_ring = np.zeros_like(silver, dtype=np.uint8)
            silver_bg = np.zeros_like(silver, dtype=np.uint8)
            ring_valid = False
            bg_valid = False
            raw_cached = True
        elif self.sample_mode == "stratified" and self.split == "train":
            if self._stratified_entries is None or self._stratified_buckets is None:
                raise RuntimeError("Stratified entries not initialized.")
            low_ratio, mid_ratio, high_ratio = self.stratified_ratios
            total = low_ratio + mid_ratio + high_ratio
            if total <= 0:
                raise ValueError("stratified_ratios must sum to a positive value")
            low_ratio, mid_ratio, high_ratio = (
                low_ratio / total,
                mid_ratio / total,
                high_ratio / total,
            )
            buckets = self._stratified_buckets
            available = [
                ("low", buckets["low"]),
                ("mid", buckets["mid"]),
                ("high", buckets["high"]),
            ]
            available = [(name, arr) for name, arr in available if arr.size > 0]
            if not available:
                raise RuntimeError("No stratified buckets available for sampling.")
            r = np.random.rand()
            if r < low_ratio:
                pick_bucket = "low"
            elif r < low_ratio + mid_ratio:
                pick_bucket = "mid"
            else:
                pick_bucket = "high"
            if buckets[pick_bucket].size == 0:
                pick_bucket = available[np.random.randint(0, len(available))][0]
            choice = buckets[pick_bucket]
            row = self._stratified_entries[choice[np.random.randint(0, choice.size)]]
            t_idx = int(row[0])
            patch_origin = np.array([int(row[1]), int(row[2]), int(row[3])])
        else:
            t_idx = self._split_indices[idx] if self.split in {"train", "val"} else self._time_indices[idx]
            patch_origin = None
        if self.sample_mode != "patch_cache":
            raw_cached = self.use_cache and self._cache_path("raw", t_idx).exists()
            raw = self._load_volume(self._raw_map, t_idx, np.float32, "raw")
            if raw is None:
                raise RuntimeError(f"Missing raw frame {t_idx}")

            silver = self._load_volume(self._silver_map, t_idx, np.int32, "silver") if self.use_silver else None

            if self.use_gold:
                gold, gold_mask = self._load_gold(t_idx, raw.shape)
            else:
                gold = None
                gold_mask = None

            tracking = None
            if self.use_tracking:
                t_track = time.perf_counter() if self.timing_enabled else 0.0
                tracking = self._load_volume(self._track_map, t_idx, np.int32, "tracking")
                if self.timing_enabled:
                    dt = time.perf_counter() - t_track
                    tracking_time += dt
                    self._timing_stats["load_tracking"] += dt
            markers_full = self._load_markers(t_idx, tracking)
            marker_pool = None
            if self.marker_pool_size > 0:
                marker_pool = self._load_marker_pool(t_idx)

        if self.sample_mode != "patch_cache":
            silver_ring = None
            silver_bg = None
            if self.use_derived_cache and self._derived_root is not None:
                ring_path = self._derived_path("silver_ring", t_idx)
                bg_path = self._derived_path("silver_bg", t_idx)
                if ring_path is not None and ring_path.exists():
                    self._cache_stats["cache_hit"]["silver_ring"] += 1
                    silver_ring = np.load(ring_path, mmap_mode="r")
                elif ring_path is not None:
                    self._cache_stats["cache_miss"]["silver_ring"] += 1
                if bg_path is not None and bg_path.exists():
                    self._cache_stats["cache_hit"]["silver_bg"] += 1
                    silver_bg = np.load(bg_path, mmap_mode="r")
                elif bg_path is not None:
                    self._cache_stats["cache_miss"]["silver_bg"] += 1

        if self.sample_mode == "patch_cache":
            z_dim, y_dim, x_dim = raw.shape
            slices = (slice(0, z_dim), slice(0, y_dim), slice(0, x_dim))
        elif self.sample_mode == "fixed":
            if self.fixed_origin is None:
                raise ValueError("fixed_origin must be provided when sample_mode='fixed'")
            z0, y0, x0 = self.fixed_origin
            z_dim, y_dim, x_dim = raw.shape
            z1 = min(z_dim, z0 + self.patch_size[0])
            y1 = min(y_dim, y0 + self.patch_size[1])
            x1 = min(x_dim, x0 + self.patch_size[2])
            slices = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        elif self.sample_mode == "marker" and markers_full.shape[0] > 0 and self.split == "train":
            if self.fixed_marker_index is not None and 0 <= self.fixed_marker_index < markers_full.shape[0]:
                pick = int(self.fixed_marker_index)
            else:
                pick = int(np.random.randint(0, markers_full.shape[0]))
            coord = markers_full[pick, 1:4].astype(int)
            slices = self.patch_sampler.sample_around_point(raw.shape, tuple(coord.tolist()))
        elif self.sample_mode == "stratified" and self.split == "train":
            z_dim, y_dim, x_dim = raw.shape
            z0, y0, x0 = patch_origin.tolist()
            z1 = min(z_dim, z0 + self.patch_size[0])
            y1 = min(y_dim, y0 + self.patch_size[1])
            x1 = min(x_dim, x0 + self.patch_size[2])
            slices = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        elif self.split == "train":
            slices = self.patch_sampler.sample_random(raw.shape)
        else:
            slices = self.patch_sampler.sample_centered(raw.shape)

        z_slice, y_slice, x_slice = slices
        patch_origin = np.array([z_slice.start, y_slice.start, x_slice.start])

        raw = raw[z_slice, y_slice, x_slice]
        if silver is None:
            silver = np.zeros(raw.shape, dtype=np.int32)
        else:
            silver = silver[z_slice, y_slice, x_slice]
        if gold is None:
            gold = np.zeros(raw.shape, dtype=np.int32)
        else:
            gold = gold[z_slice, y_slice, x_slice]
        if gold_mask is None:
            gold_mask = np.zeros(raw.shape, dtype=np.float32)
        else:
            gold_mask = gold_mask[z_slice, y_slice, x_slice]
        if not raw_cached:
            raw = raw.astype(np.float32) / np.float32(255.0)
        raw = raw.astype(np.float32, copy=False)
        silver = silver.astype(np.int32, copy=False)
        gold = gold.astype(np.int32, copy=False)
        gold_mask = gold_mask.astype(np.float32, copy=False)
        if silver_ring is not None:
            silver_ring = silver_ring[z_slice, y_slice, x_slice]
        if silver_bg is not None:
            silver_bg = silver_bg[z_slice, y_slice, x_slice]

        ring_valid = silver_ring is not None
        bg_valid = silver_bg is not None
        if silver_ring is None:
            silver_ring = np.zeros_like(silver, dtype=np.uint8)
        if silver_bg is None:
            silver_bg = np.zeros_like(silver, dtype=np.uint8)
        silver_ring = silver_ring.astype(np.uint8, copy=False)
        silver_bg = silver_bg.astype(np.uint8, copy=False)

        # Ensure writeable arrays for torch.from_numpy
        raw = np.array(raw, copy=True)
        silver = np.array(silver, copy=True)
        gold = np.array(gold, copy=True)
        gold_mask = np.array(gold_mask, copy=True)
        silver_ring = np.array(silver_ring, copy=True)
        silver_bg = np.array(silver_bg, copy=True)

        patch_shape = (raw.shape[0], raw.shape[1], raw.shape[2])
        t_mark = time.perf_counter() if self.timing_enabled else 0.0
        if tracking is not None and self.marker_sampling == "patch":
            tracking_patch = tracking[z_slice, y_slice, x_slice]
            markers = self._patch_local_markers(tracking_patch, patch_origin)
        else:
            markers = self._filter_markers(markers_full, patch_origin, patch_shape, tracking)
        if marker_pool is not None:
            # pool coordinates are in full-volume coords; filter to patch and resample per label
            coords = marker_pool[:, 1:4] - patch_origin[None, :]
            upper = np.array(patch_shape, dtype=coords.dtype)
            inside = np.all(coords >= 0, axis=1) & np.all(coords < upper[None, :], axis=1)
            pool_patch = marker_pool[inside].copy()
            pool_patch[:, 1:4] = coords[inside]
            if pool_patch.shape[0] > 0:
                markers = self._sample_from_pool(pool_patch)
        if self.timing_enabled:
            dt = time.perf_counter() - t_mark
            marker_time += dt
            self._timing_stats["marker_sampling"] += dt
        markers_pad, marker_mask = self._pad_markers(markers)

        if self.timing_enabled:
            elapsed = time.perf_counter() - t_start
            self._timing_stats["count"] += 1
            self._timing_stats["total"] += elapsed

        sample = {
            "image": torch.from_numpy(raw.astype(np.float32)).unsqueeze(0),
            "silver": torch.from_numpy(silver.astype(np.int32)),
            "gold": torch.from_numpy(gold.astype(np.int32)),
            "gold_mask": torch.from_numpy(gold_mask.astype(np.float32)),
            "markers": torch.from_numpy(markers_pad),
            "marker_mask": torch.from_numpy(marker_mask),
            "spacing_zyx": torch.tensor(self.spacing, dtype=torch.float32),
            "silver_ring": torch.from_numpy(silver_ring),
            "silver_bg": torch.from_numpy(silver_bg),
            "silver_ring_valid": torch.tensor(1 if ring_valid else 0, dtype=torch.uint8),
            "silver_bg_valid": torch.tensor(1 if bg_valid else 0, dtype=torch.uint8),
        }
        if self.timing_enabled:
            sample["timing_total"] = torch.tensor(elapsed, dtype=torch.float32)
            sample["timing_tracking"] = torch.tensor(tracking_time, dtype=torch.float32)
            sample["timing_marker"] = torch.tensor(marker_time, dtype=torch.float32)
        return sample
