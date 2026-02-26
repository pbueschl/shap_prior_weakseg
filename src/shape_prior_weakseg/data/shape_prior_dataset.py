from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
import tifffile

try:
    from scipy import ndimage
except Exception:  # pragma: no cover - optional dependency
    ndimage = None


@dataclass
class InstanceRecord:
    path: Path
    instance_id: Optional[int]
    bbox: Optional[Tuple[slice, slice, slice]]
    spacing_zyx: Tuple[float, float, float]


def _read_tiff_mask(path: Path) -> tuple[np.ndarray, Tuple[float, float, float]]:
    with tifffile.TiffFile(str(path)) as f:
        arr = f.asarray()
        meta = None
        if getattr(f, "shaped_metadata", None):
            meta = f.shaped_metadata[0]
        if meta is None:
            voxel = {"Z": 1.0, "Y": 1.0, "X": 1.0}
        else:
            voxel = meta.get("voxel_size", {"Z": 1.0, "Y": 1.0, "X": 1.0})
        spacing = (
            float(voxel.get("Z", 1.0)),
            float(voxel.get("Y", 1.0)),
            float(voxel.get("X", 1.0)),
        )
    if arr.ndim == 2:
        arr = arr[None, ...]
    return arr, spacing


class NucleiShapePriorDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        glob: str = "*.tif",
        extract_instances: bool = False,
    ) -> None:
        self.root = Path(root)
        self.paths = sorted(self.root.glob(glob))
        if not self.paths:
            raise FileNotFoundError(f"No TIF files found under {self.root} with glob={glob}")

        self.extract_instances = extract_instances
        self.records: List[InstanceRecord] = []

        for p in self.paths:
            arr, spacing = _read_tiff_mask(p)
            if extract_instances:
                if ndimage is None:
                    raise RuntimeError("scipy is required for extract_instances")
                mask = arr > 0
                labels, n = ndimage.label(mask)
                if n == 0:
                    continue
                for inst_id, sl in enumerate(ndimage.find_objects(labels), start=1):
                    if sl is None:
                        continue
                    self.records.append(InstanceRecord(p, inst_id, sl, spacing))
            else:
                self.records.append(InstanceRecord(p, None, None, spacing))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        arr, spacing = _read_tiff_mask(rec.path)
        if rec.instance_id is None:
            mask = (arr > 0).astype(np.uint8)
        else:
            if ndimage is None:
                raise RuntimeError("scipy is required for extract_instances")
            labels, _ = ndimage.label(arr > 0)
            mask = (labels == rec.instance_id).astype(np.uint8)
        if rec.bbox is not None:
            mask = mask[rec.bbox]
        mask_t = torch.from_numpy(mask.astype(np.uint8))
        return {
            "mask": mask_t,
            "spacing_zyx": torch.tensor(spacing, dtype=torch.float32),
            "name": rec.path.stem,
            "index": idx,
        }
