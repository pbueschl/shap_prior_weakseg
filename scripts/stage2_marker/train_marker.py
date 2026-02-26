#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime
import argparse
import time
import shutil

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import tifffile
import numpy as np

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None

from shape_prior_weakseg.config import load_config
from shape_prior_weakseg.data.ctc_weak_dataset import CTCWeakDataset
from shape_prior_weakseg.models.query_model import QueryModel
from shape_prior_weakseg.models.query_heads import MarkerQueryHead
from shape_prior_weakseg.models.inr import INRDecoder
from shape_prior_weakseg.models.renderer import render_union
from shape_prior_weakseg.utils import coords_grid


class EMA:
    def __init__(self, modules: list[torch.nn.Module], decay: float = 0.999) -> None:
        self.modules = modules
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] | None = None

    def update(self) -> None:
        for module in self.modules:
            for name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                key = f"{id(module)}::{name}"
                if key not in self.shadow:
                    self.shadow[key] = param.detach().clone()
                else:
                    self.shadow[key].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply(self) -> None:
        self._backup = {}
        for module in self.modules:
            for name, param in module.named_parameters():
                key = f"{id(module)}::{name}"
                if key not in self.shadow:
                    continue
                self._backup[key] = param.detach().clone()
                param.data.copy_(self.shadow[key])

    def restore(self) -> None:
        if self._backup is None:
            return
        for module in self.modules:
            for name, param in module.named_parameters():
                key = f"{id(module)}::{name}"
                if key in self._backup:
                    param.data.copy_(self._backup[key])
        self._backup = None


@torch.no_grad()
def _save_debug(
    out_dir: Path,
    epoch: int,
    image: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor | None,
    threshold: float,
) -> None:
    def _write(kind: str, name: str, arr: torch.Tensor) -> None:
        target = out_dir / kind / f"epoch_{epoch:04d}"
        target.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(target / name, arr.numpy())

    img = image.detach().cpu().float().squeeze(0).squeeze(0)
    m = mask.detach().cpu().float()
    _write("inputs", "image.tif", img)
    _write("pred_mask", "pred_mask.tif", m)
    _write("pred_mask", "pred_mask_bin.tif", (m >= threshold).to(torch.uint8))
    if labels is not None:
        _write("pred_labels", "pred_labels.tif", labels.detach().cpu().int())


def _load_inr(cfg_inr: dict, device: torch.device) -> INRDecoder:
    ckpt_path = cfg_inr.get("checkpoint")
    state = None
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("decoder") if isinstance(ckpt, dict) else ckpt
    has_lip = False
    if state is not None:
        has_lip = any(str(k).endswith(".c") for k in state.keys())

    lip_cfg = cfg_inr.get("lipschitz", "auto")
    if isinstance(lip_cfg, str) and lip_cfg.lower() == "auto":
        lipschitz = has_lip
    else:
        lipschitz = bool(lip_cfg)
        if has_lip and not lipschitz:
            print("WARNING: INR checkpoint uses LipschitzLinear. Overriding lipschitz=True for loading.")
            lipschitz = True

    decoder = INRDecoder(
        latent_dim=int(cfg_inr.get("latent_dim", 16)),
        hidden_dim=int(cfg_inr.get("hidden_dim", 128)),
        num_layers=int(cfg_inr.get("num_layers", 4)),
        num_freqs=int(cfg_inr.get("num_freqs", 6)),
        lipschitz=lipschitz,
    ).to(device)

    if state is not None:
        strict = bool(cfg_inr.get("strict", True))
        try:
            decoder.load_state_dict(state, strict=strict)
        except RuntimeError as exc:
            if strict:
                print(f"WARNING: INR strict load failed ({exc}). Retrying with strict=False.")
                decoder.load_state_dict(state, strict=False)
            else:
                raise
    if cfg_inr.get("freeze", True):
        for p in decoder.parameters():
            p.requires_grad = False
    return decoder


def _load_codebook(cfg_inr: dict, device: torch.device) -> torch.Tensor | None:
    ckpt_path = cfg_inr.get("checkpoint")
    if not ckpt_path:
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "codebook" not in ckpt:
        return None
    state = ckpt["codebook"]
    weight = None
    if isinstance(state, dict):
        if "embedding.weight" in state:
            weight = state["embedding.weight"]
        elif "weight" in state:
            weight = state["weight"]
    if weight is None:
        return None
    return weight.to(device)


def _make_dataset(base: dict, overrides: dict | None = None) -> CTCWeakDataset:
    cfg = dict(base)
    if overrides:
        cfg.update(overrides)
    name = str(cfg.get("name", "ctc_weak")).lower()
    if name not in {"ctc", "ctc_weak"}:
        raise ValueError(f"Unsupported dataset name: {name}")
    cache_root = str(cfg.get("cache_root")) if cfg.get("cache_root") else None
    if cfg.get("sample_mode") == "patch_cache" and cfg.get("patch_cache_index") in {None, "", "auto"}:
        data_root = Path(str(cfg.get("data_root")))
        dataset = str(cfg.get("dataset"))
        sequence = str(cfg.get("sequence"))
        if sequence.isdigit() and len(sequence) < 2:
            sequence = sequence.zfill(2)
        cache_base = Path(cache_root) if cache_root else (data_root / "_shape_prior_weakseg_cache" / dataset / sequence)
        cfg["patch_cache_index"] = str(cache_base / "patch_cache" / "patches.csv")
    return CTCWeakDataset(
        data_root=str(cfg.get("data_root")),
        dataset=str(cfg.get("dataset")),
        sequence=str(cfg.get("sequence")),
        patch_size=tuple(cfg.get("patch_size", [5, 448, 512])),
        spacing=tuple(cfg.get("spacing", [1.0, 1.0, 1.0])),
        split=str(cfg.get("split", "train")),
        val_fraction=float(cfg.get("val_fraction", 0.1)),
        use_silver=bool(cfg.get("use_silver", False)),
        use_gold=bool(cfg.get("use_gold", False)),
        use_tracking=bool(cfg.get("use_tracking", False)),
        require_silver=bool(cfg.get("require_silver", False)),
        cache_root=cache_root,
        use_cache=bool(cfg.get("use_cache", True)),
        cache_mmap=bool(cfg.get("cache_mmap", True)),
        preload_cache=bool(cfg.get("preload_cache", False)),
        marker_sampling=str(cfg.get("marker_sampling", "patch")),
        marker_pool_size=int(cfg.get("marker_pool_size", 0)),
        timing=bool(cfg.get("timing", False)),
        patch_cache_index=cfg.get("patch_cache_index"),
        sample_mode=str(cfg.get("sample_mode", "random")),
        fixed_origin=tuple(cfg.get("fixed_origin")) if cfg.get("fixed_origin") else None,
        fixed_marker_index=cfg.get("fixed_marker_index"),
        stratified_index=cfg.get("stratified_index"),
        stratified_bins=tuple(cfg.get("stratified_bins")) if cfg.get("stratified_bins") else None,
        stratified_ratios=tuple(cfg.get("stratified_ratios")) if cfg.get("stratified_ratios") else None,
        stratified_epoch_samples=int(cfg.get("stratified_epoch_samples", 0)),
        max_markers=int(cfg.get("max_markers", 128)),
    )


def _sample_aug(cfg: dict) -> dict | None:
    if not cfg or not bool(cfg.get("enabled", False)):
        return None
    prob = float(cfg.get("prob", 1.0))
    if float(torch.rand(())) > prob:
        return None
    rot90 = bool(cfg.get("rot90", True))
    flip_xy = bool(cfg.get("flip_xy", True))
    flip_z = bool(cfg.get("flip_z", False))
    k = int(torch.randint(0, 4, (1,)).item()) if rot90 else 0
    fx = bool(torch.rand(()) < 0.5) if flip_xy else False
    fy = bool(torch.rand(()) < 0.5) if flip_xy else False
    fz = bool(torch.rand(()) < 0.5) if flip_z else False
    return {"k": k, "fx": fx, "fy": fy, "fz": fz}


def _apply_aug(x: torch.Tensor, params: dict | None) -> torch.Tensor:
    if params is None:
        return x
    out = x
    k = int(params.get("k", 0))
    if k:
        out = torch.rot90(out, k, dims=(-1, -2))
    if params.get("fx", False):
        out = torch.flip(out, dims=(-1,))
    if params.get("fy", False):
        out = torch.flip(out, dims=(-2,))
    if params.get("fz", False):
        out = torch.flip(out, dims=(-3,))
    return out


def _apply_aug_markers_norm(markers_norm: torch.Tensor, params: dict | None) -> torch.Tensor:
    if params is None or markers_norm.numel() == 0:
        return markers_norm
    out = markers_norm.clone()
    k = int(params.get("k", 0))
    if k % 4:
        y = out[..., 1].clone()
        x = out[..., 2].clone()
        if k == 1:
            out[..., 1] = x
            out[..., 2] = -y
        elif k == 2:
            out[..., 1] = -y
            out[..., 2] = -x
        elif k == 3:
            out[..., 1] = -x
            out[..., 2] = y
    if params.get("fx", False):
        out[..., 2] = -out[..., 2]
    if params.get("fy", False):
        out[..., 1] = -out[..., 1]
    if params.get("fz", False):
        out[..., 0] = -out[..., 0]
    return out


def _apply_aug_scales(scales: torch.Tensor, params: dict | None, scale_mode: str) -> torch.Tensor:
    if params is None:
        return scales
    out = scales
    k = int(params.get("k", 0))
    if scale_mode == "xyz" and (k % 2 == 1):
        out = out.clone()
        tmp = out[..., 1].clone()
        out[..., 1] = out[..., 2]
        out[..., 2] = tmp
    return out


def _markers_to_norm(
    markers: torch.Tensor,
    marker_mask: torch.Tensor,
    spacing: torch.Tensor,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    if marker_mask.sum() == 0:
        return torch.zeros((0, 3), device=markers.device)
    m = markers[marker_mask > 0]
    z_dim, y_dim, x_dim = shape
    coords_phys = m * spacing.view(1, 3)
    extent = (torch.tensor([z_dim, y_dim, x_dim], device=markers.device).float() - 1.0)
    extent_phys = torch.clamp(extent * spacing, min=1e-6)
    coords_norm = 2.0 * coords_phys / extent_phys.view(1, 3) - 1.0
    return coords_norm


def _query_probs_at_points(
    decoder: torch.nn.Module,
    coords: torch.Tensor,
    centers: torch.Tensor,
    scales: torch.Tensor,
    latents: torch.Tensor,
    conf: torch.Tensor,
    use_mask: bool = True,
) -> torch.Tensor:
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (P, 3)")
    local = (coords[:, None, :] - centers[None, :, :]) / scales[None, :, :]
    mask = (local.abs() <= 1.0).all(dim=-1)
    local_flat = local.reshape(-1, 3)
    latents_flat = latents.unsqueeze(0).expand(coords.shape[0], -1, -1).reshape(-1, latents.shape[1])
    logits = decoder(local_flat, latents_flat).reshape(coords.shape[0], centers.shape[0])
    probs = torch.sigmoid(logits)
    if use_mask:
        probs = probs * mask.float()
    probs = probs * conf.view(1, -1)
    return probs


def _hungarian_match(cost: torch.Tensor) -> torch.Tensor:
    """Return assignment vector of shape (M,) with query indices or -1.

    cost: (M, K) where M = markers, K = queries
    If M > K, only K markers can be matched (others stay -1).
    """
    if cost.ndim != 2:
        raise ValueError("cost must have shape (M, K)")
    m, k = cost.shape
    if m == 0 or k == 0:
        return torch.full((m,), -1, device=cost.device, dtype=torch.long)
    cost_np = cost.detach().cpu().numpy()

    transposed = False
    if m <= k:
        a = cost_np
    else:
        a = cost_np.T
        transposed = True
    n, m2 = a.shape  # n <= m2

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m2 + 1, dtype=np.float64)
    p = np.zeros(m2 + 1, dtype=np.int64)
    way = np.zeros(m2 + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m2 + 1, np.inf, dtype=np.float64)
        used = np.zeros(m2 + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m2 + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, m2 + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.full(n, -1, dtype=np.int64)
    for j in range(1, m2 + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1

    assigned = np.full(m, -1, dtype=np.int64)
    if not transposed:
        assigned[:n] = row_to_col
    else:
        for q, midx in enumerate(row_to_col):
            if midx >= 0:
                assigned[midx] = q

    return torch.from_numpy(assigned).to(cost.device)


def _render_instance_labels(
    decoder: torch.nn.Module,
    coords: torch.Tensor,
    centers: torch.Tensor,
    scales: torch.Tensor,
    latents: torch.Tensor,
    conf: torch.Tensor,
    shape: tuple[int, int, int],
    chunk: int,
    threshold: float,
) -> torch.Tensor:
    k = centers.shape[0]
    if k == 0:
        return torch.zeros((coords.shape[0],), device=coords.device, dtype=torch.int32).view(*shape)
    labels = torch.zeros((coords.shape[0],), device=coords.device, dtype=torch.int32)
    for start in range(0, coords.shape[0], chunk):
        c = coords[start : start + chunk]
        local = (c[:, None, :] - centers[None, :, :]) / scales[None, :, :]
        mask = (local.abs() <= 1.0).all(dim=-1)
        local_flat = local.reshape(-1, 3)
        latents_flat = latents.unsqueeze(0).expand(c.shape[0], -1, -1).reshape(-1, latents.shape[1])
        logits = decoder(local_flat, latents_flat).reshape(c.shape[0], k)
        probs = torch.sigmoid(logits) * mask.float()
        probs = probs * conf.view(1, k)
        max_prob, max_idx = probs.max(dim=1)
        lab = torch.where(max_prob >= threshold, max_idx + 1, torch.zeros_like(max_idx))
        labels[start : start + chunk] = lab.int()
    return labels.view(*shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    pre_cfg = cfg.get("precompute", {})
    data_timing_enabled = bool(data_cfg.get("timing", False))
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("losses", {})
    debug_cfg = cfg.get("debug", {})
    aug_cfg = cfg.get("augment", {})
    wandb_cfg = cfg.get("wandb", {})

    device = torch.device(train_cfg.get("device", "cuda"))
    seed = int(train_cfg.get("seed", 0))
    if seed > 0:
        torch.manual_seed(seed)

    out_root = Path(train_cfg.get("out", "outputs_marker"))
    run_dir_override = train_cfg.get("run_dir")
    run_name = train_cfg.get("run_name")
    resume_path = train_cfg.get("resume")
    resume_use_run_dir = bool(train_cfg.get("resume_use_run_dir", True))
    if run_dir_override:
        run_dir = Path(run_dir_override)
    elif run_name:
        run_dir = out_root / run_name
    else:
        run_dir = out_root / datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    if resume_path and resume_use_run_dir and not run_dir_override:
        rp = Path(resume_path)
        if rp.parent.name == "checkpoints":
            run_dir = rp.parent.parent
    if run_dir.exists() and bool(train_cfg.get("overwrite", False)):
        for item in run_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_wandb = bool(wandb_cfg.get("enabled", False)) and wandb is not None
    if use_wandb:
        wandb.init(
            project=wandb_cfg.get("project", "shape_prior_weakseg"),
            entity=wandb_cfg.get("entity"),
            name=wandb_cfg.get("name"),
            dir=str(run_dir / "wandb"),
            config=cfg,
        )

    if data_cfg.get("cache_root") in {None, "", "auto"} and pre_cfg.get("cache_root"):
        data_cfg = dict(data_cfg)
        data_cfg["cache_root"] = pre_cfg.get("cache_root")
    ds = _make_dataset(data_cfg)
    train_indices = data_cfg.get("train_indices")
    max_samples = int(data_cfg.get("max_samples", 0))
    if train_indices:
        ds = Subset(ds, list(train_indices))
    elif max_samples > 0:
        ds = Subset(ds, list(range(min(max_samples, len(ds)))))

    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = bool(train_cfg.get("pin_memory", True))
    persistent_workers = bool(train_cfg.get("persistent_workers", False)) if num_workers > 0 else False
    prefetch_factor = train_cfg.get("prefetch_factor", 2)
    if num_workers > 0 and bool(data_cfg.get("preload_cache", False)):
        print("Warning: preload_cache is disabled when num_workers > 0. Use num_workers=0 to preload into RAM.")
        data_cfg["preload_cache"] = False
    loader_kwargs = {
        "batch_size": int(train_cfg.get("batch_size", 1)),
        "num_workers": num_workers,
        "shuffle": True,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    loader = DataLoader(ds, **loader_kwargs)

    model = QueryModel(**model_cfg).to(device)
    decoder = _load_inr(cfg.get("inr", {}), device)

    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=float(train_cfg.get("lr", 1e-4)))

    ema_cfg = cfg.get("ema", {})
    use_ema = bool(ema_cfg.get("enabled", False))
    ema_decay = float(ema_cfg.get("decay", 0.999))
    ema_use_for_eval = bool(ema_cfg.get("use_for_eval", True))
    ema = EMA([model], decay=ema_decay) if use_ema else None

    start_epoch = 1
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device)
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=True)
        if bool(train_cfg.get("resume_opt", True)) and "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if ema is not None and "ema" in ckpt:
            ema.shadow = {k: v.to(device) for k, v in ckpt["ema"].items()}
        start_epoch = int(ckpt.get("epoch", 0)) + 1

    union_mode = str(loss_cfg.get("union_mode", "competition"))
    union_tau = float(loss_cfg.get("union_tau", 0.1))
    union_bg_logit = float(loss_cfg.get("union_bg_logit", 0.0))
    render_chunk = int(loss_cfg.get("render_chunk", 200000))

    aug_weight = float(aug_cfg.get("weight", 0.0))
    aug_detach = bool(aug_cfg.get("detach_mask", True))
    aug_param_enabled = bool(aug_cfg.get("param_enabled", False))
    aug_param_center_w = float(aug_cfg.get("param_center_weight", 1.0))
    aug_param_scale_w = float(aug_cfg.get("param_scale_weight", 0.2))
    aug_param_latent_w = float(aug_cfg.get("param_latent_weight", 0.1))
    aug_param_detach_ref = bool(aug_cfg.get("param_detach_ref", False))

    marker_cfg = loss_cfg.get("marker", {})
    marker_enabled = bool(marker_cfg.get("enabled", False))
    marker_mode = str(marker_cfg.get("mode", "direct")).lower()
    marker_matching = str(marker_cfg.get("matching", "greedy")).lower()
    marker_weight = float(marker_cfg.get("weight", 1.0))
    marker_excl_weight = float(marker_cfg.get("excl_weight", 0.5))
    marker_cover_weight = float(marker_cfg.get("cover_weight", 1.0))
    marker_pos_weight = float(marker_cfg.get("pos_weight", 1.0))
    marker_neg_weight = float(marker_cfg.get("neg_weight", 1.0))
    marker_center_weight = float(marker_cfg.get("center_weight", 0.1))
    marker_cost_occ = float(marker_cfg.get("cost_occ_weight", 1.0))
    marker_cost_dist = float(marker_cfg.get("cost_dist_weight", 0.1))
    marker_tau = float(marker_cfg.get("tau", 0.1))
    marker_sigma = float(marker_cfg.get("sigma", 0.0))

    latent_l2_weight = float(loss_cfg.get("latent_l2_weight", 0.0))
    mm_weight = float(loss_cfg.get("manifold_match_weight", 0.0))
    mm_tau = float(loss_cfg.get("manifold_match_tau", 0.1))
    codebook = _load_codebook(cfg.get("inr", {}), device) if mm_weight > 0.0 else None
    if mm_weight > 0.0 and codebook is None:
        print("WARNING: manifold_match_weight>0 but no codebook found in INR checkpoint.")

    scale_band_weight = float(loss_cfg.get("scale_band_weight", 0.0))
    scale_band_min = loss_cfg.get("scale_band_min", [0.02, 0.02, 0.02])
    scale_band_max = loss_cfg.get("scale_band_max", [0.8, 0.8, 0.8])

    entropy_cfg = loss_cfg.get("entropy", {})
    entropy_enabled = bool(entropy_cfg.get("enabled", False))
    entropy_weight = float(entropy_cfg.get("weight", 0.1))
    entropy_points = int(entropy_cfg.get("points", 2048))

    coverage_cfg = loss_cfg.get("coverage", {})
    coverage_enabled = bool(coverage_cfg.get("enabled", False))
    coverage_weight = float(coverage_cfg.get("weight", 0.1))
    coverage_target = float(coverage_cfg.get("target", 0.1))

    overlap_weight = float(loss_cfg.get("overlap_weight", 0.0))
    overlap_points = int(loss_cfg.get("overlap_points", 2048))

    debug_enabled = bool(debug_cfg.get("enabled", False))
    debug_every = int(debug_cfg.get("every", 50))
    debug_threshold = float(debug_cfg.get("threshold", 0.5))
    debug_extra = debug_cfg.get("extra_epochs", []) or []
    if isinstance(debug_extra, int):
        debug_extra = [debug_extra]
    debug_extra = {int(e) for e in debug_extra}
    debug_samples_cfg = debug_cfg.get("samples") or []
    debug_samples: list[tuple[str, CTCWeakDataset, int, int | None]] = []
    if debug_samples_cfg:
        for spec in debug_samples_cfg:
            spec_ds = dict(spec)
            name = (
                spec_ds.pop("label", None)
                or spec_ds.pop("name", None)
                or spec_ds.get("split")
                or "sample"
            )
            ds_debug = _make_dataset(data_cfg, spec_ds)
            idx = int(spec.get("index", 0))
            time_index = spec.get("time_index")
            time_index = int(time_index) if time_index is not None else None
            debug_samples.append((name, ds_debug, idx, time_index))

    epochs = int(train_cfg.get("epochs", 100))
    log_every = int(train_cfg.get("log_every", 10))
    timing_cfg = train_cfg.get("timing", {}) or {}
    timing_enabled = bool(timing_cfg.get("enabled", False))
    timing_every = int(timing_cfg.get("every", 1))
    timing_sync = bool(timing_cfg.get("sync_cuda", True)) and device.type == "cuda"
    timing_batch_every = int(timing_cfg.get("batch_every", 0))

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        total_aug = 0.0
        total_marker = 0.0
        total_entropy = 0.0
        total_coverage = 0.0
        total_overlap = 0.0
        total_latent_l2 = 0.0
        total_mm = 0.0
        total_scale_band = 0.0
        count = 0
        timing_ds_total = 0.0
        timing_ds_track = 0.0
        timing_ds_marker = 0.0
        timing_ds_count = 0
        num_batches = 0
        timing_data = 0.0
        timing_fwd = 0.0
        timing_bwd = 0.0
        timing_step = 0.0
        data_clock = time.perf_counter()
        batch_idx = 0

        for batch in loader:
            data_dt = 0.0
            if timing_enabled:
                data_dt = time.perf_counter() - data_clock
                timing_data += data_dt
            if data_timing_enabled and "timing_total" in batch:
                timing_ds_total += float(batch["timing_total"].sum().item())
                if "timing_tracking" in batch:
                    timing_ds_track += float(batch["timing_tracking"].sum().item())
                if "timing_marker" in batch:
                    timing_ds_marker += float(batch["timing_marker"].sum().item())
                timing_ds_count += int(batch["timing_total"].numel())
            image = batch["image"].to(device)  # (B,1,Z,Y,X)
            spacing = batch["spacing_zyx"].to(device)  # (B,3)
            markers = batch.get("markers")
            marker_mask = batch.get("marker_mask")
            if marker_enabled:
                if markers is None or marker_mask is None:
                    raise RuntimeError("marker loss enabled but markers are missing from dataset.")
                markers = markers.to(device)
                marker_mask = marker_mask.to(device)
            bsz = image.shape[0]
            loss = torch.zeros((), device=device)
            valid = 0

            if timing_enabled:
                fwd_clock = time.perf_counter()
            for b in range(bsz):
                img = image[b : b + 1]
                m_norm = None
                if markers is not None and marker_mask is not None:
                    m_norm = _markers_to_norm(
                        markers[b], marker_mask[b], spacing[b], img.shape[2:]
                    )
                if m_norm is not None and m_norm.shape[0] == 0 and isinstance(model.query_head, MarkerQueryHead):
                    # No markers in this patch; skip sample for marker-conditioned head.
                    continue
                valid += 1
                use_conf = not isinstance(model.query_head, MarkerQueryHead)
                out = model(img, markers_norm=m_norm.unsqueeze(0) if m_norm is not None else None)
                centers = out["centers"][0]
                scales = out["scales"][0]
                latents = out["latents"][0]
                conf = out["conf"][0]

                need_coords = (
                    entropy_enabled
                    or overlap_weight > 0.0
                    or coverage_enabled
                    or (aug_weight > 0.0 and not aug_param_enabled)
                )
                coords = None
                mask = None
                if need_coords:
                    coords = coords_grid(spacing[b], img.shape[2:])
                if coverage_enabled or (aug_weight > 0.0 and not aug_param_enabled):
                    if coords is None:
                        coords = coords_grid(spacing[b], img.shape[2:])
                    probs = render_union(
                        decoder,
                        coords,
                        centers,
                        scales,
                        latents,
                        conf,
                        chunk=render_chunk,
                        union_mode=union_mode,
                        union_tau=union_tau,
                        union_bg_logit=union_bg_logit,
                        use_conf=use_conf,
                    )
                    mask = probs.view(*img.shape[2:])

                aug_l = torch.zeros((), device=device)
                marker_l = torch.zeros((), device=device)
                entropy_l = torch.zeros((), device=device)
                coverage_l = torch.zeros((), device=device)
                overlap_l = torch.zeros((), device=device)
                latent_l2 = torch.zeros((), device=device)
                mm_l = torch.zeros((), device=device)
                scale_band_l = torch.zeros((), device=device)

                if aug_weight > 0.0:
                    aug_params = _sample_aug(aug_cfg)
                    if aug_params is not None:
                        img_aug = _apply_aug(img, aug_params)
                        m_norm_aug = None
                        if m_norm is not None:
                            m_norm_aug = _apply_aug_markers_norm(m_norm, aug_params)
                        out_aug = model(
                            img_aug,
                            markers_norm=m_norm_aug.unsqueeze(0) if m_norm_aug is not None else None,
                        )
                        centers_a = out_aug["centers"][0]
                        scales_a = out_aug["scales"][0]
                        latents_a = out_aug["latents"][0]
                        conf_a = out_aug["conf"][0]
                        if aug_param_enabled:
                            centers_ref = _apply_aug_markers_norm(centers, aug_params)
                            scales_ref = _apply_aug_scales(
                                scales, aug_params, str(model_cfg.get("marker_scale_mode", "scalar"))
                            )
                            latents_ref = latents
                            if aug_param_detach_ref:
                                centers_ref = centers_ref.detach()
                                scales_ref = scales_ref.detach()
                                latents_ref = latents_ref.detach()
                            valid_aug = (centers_ref.abs() <= 1.0).all(dim=-1)
                            if valid_aug.any():
                                cen_l = ((centers_a[valid_aug] - centers_ref[valid_aug]) ** 2).mean()
                                scl_l = ((scales_a[valid_aug] - scales_ref[valid_aug]) ** 2).mean()
                                lat_l = ((latents_a[valid_aug] - latents_ref[valid_aug]) ** 2).mean()
                                aug_l = (
                                    aug_param_center_w * cen_l
                                    + aug_param_scale_w * scl_l
                                    + aug_param_latent_w * lat_l
                                )
                        else:
                            if coords is None:
                                coords = coords_grid(spacing[b], img.shape[2:])
                            probs_a = render_union(
                                decoder,
                                coords,
                                centers_a,
                                scales_a,
                                latents_a,
                                conf_a,
                                chunk=render_chunk,
                                union_mode=union_mode,
                                union_tau=union_tau,
                                union_bg_logit=union_bg_logit,
                                use_conf=use_conf,
                            )
                            mask_aug = probs_a.view(*img.shape[2:])
                            if mask is None:
                                probs = render_union(
                                    decoder,
                                    coords,
                                    centers,
                                    scales,
                                    latents,
                                    conf,
                                    chunk=render_chunk,
                                    union_mode=union_mode,
                                    union_tau=union_tau,
                                    union_bg_logit=union_bg_logit,
                                    use_conf=use_conf,
                                )
                                mask = probs.view(*img.shape[2:])
                            mask_ref = _apply_aug(mask.unsqueeze(0).unsqueeze(0), aug_params)
                            mask_ref = mask_ref.squeeze(0).squeeze(0)
                            if aug_detach:
                                mask_ref = mask_ref.detach()
                            aug_l = F.binary_cross_entropy(mask_aug, mask_ref)

                if marker_enabled and marker_weight > 0.0:
                    if m_norm is not None and m_norm.shape[0] > 0:
                        probs_m = _query_probs_at_points(
                            decoder, m_norm, centers, scales, latents, conf, use_mask=False
                        )
                        if marker_sigma > 0:
                            dist2 = ((m_norm[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
                            probs_m = probs_m * torch.exp(-dist2 / (marker_sigma**2))

                        if marker_mode == "soft":
                            cover = probs_m.max(dim=1).values
                            w = torch.softmax(probs_m / max(marker_tau, 1e-6), dim=1)
                            assign = w * cover.view(-1, 1)
                            per_query = assign.sum(dim=0)
                            cover_l = ((1.0 - cover) ** 2).mean()
                            excl_l = (F.relu(per_query - 1.0) ** 2).mean()
                            marker_l = marker_cover_weight * cover_l + marker_excl_weight * excl_l
                        elif marker_mode == "direct":
                            m = probs_m.shape[0]
                            k = probs_m.shape[1]
                            diag_len = min(m, k)
                            if diag_len > 0:
                                idx = torch.arange(diag_len, device=probs_m.device)
                                p_pos = probs_m[idx, idx]
                                pos_loss = F.binary_cross_entropy(p_pos, torch.ones_like(p_pos))
                            else:
                                pos_loss = torch.zeros((), device=probs_m.device)

                            if m > 1 and k > 1:
                                mask_neg = torch.ones((m, k), device=probs_m.device, dtype=torch.bool)
                                diag = torch.eye(m, k, device=probs_m.device, dtype=torch.bool)
                                mask_neg[diag] = False
                                neg_vals = probs_m[mask_neg]
                                if neg_vals.numel() > 0:
                                    neg_loss = F.binary_cross_entropy(neg_vals, torch.zeros_like(neg_vals))
                                else:
                                    neg_loss = torch.zeros((), device=probs_m.device)
                            else:
                                neg_loss = torch.zeros((), device=probs_m.device)

                            if centers.shape[0] >= diag_len and diag_len > 0:
                                center_loss = ((centers[:diag_len] - m_norm[:diag_len]) ** 2).sum(dim=-1).mean()
                            else:
                                center_loss = torch.zeros((), device=probs_m.device)

                            marker_l = (
                                marker_pos_weight * pos_loss
                                + marker_neg_weight * neg_loss
                                + marker_center_weight * center_loss
                            )
                        elif marker_mode == "match":
                            dist2 = ((m_norm[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1)
                            cost = marker_cost_occ * (1.0 - probs_m) + marker_cost_dist * dist2
                            m = cost.shape[0]
                            if marker_matching == "hungarian":
                                assigned = _hungarian_match(cost)
                            elif marker_matching == "greedy":
                                k = cost.shape[1]
                                min_cost, _ = cost.min(dim=1)
                                order = torch.argsort(min_cost)
                                assigned = torch.full((m,), -1, device=cost.device, dtype=torch.long)
                                used = torch.zeros((k,), device=cost.device, dtype=torch.bool)
                                for idx in order:
                                    row = cost[idx].clone()
                                    row[used] = float("inf")
                                    q = torch.argmin(row)
                                    if torch.isinf(row[q]):
                                        continue
                                    assigned[idx] = q
                                    used[q] = True
                            else:
                                raise ValueError("marker.matching must be 'greedy' or 'hungarian'")
                            valid_match = assigned >= 0
                            if valid_match.any():
                                pos_idx = assigned[valid_match]
                                p_pos = probs_m[valid_match, pos_idx]
                                pos_loss = F.binary_cross_entropy(p_pos, torch.ones_like(p_pos))
                                neg_target = torch.zeros_like(probs_m)
                                neg_bce = F.binary_cross_entropy(probs_m, neg_target, reduction="none")
                                mask_neg = torch.ones_like(neg_bce, dtype=torch.bool)
                                mask_neg[torch.arange(m, device=cost.device)[valid_match], pos_idx] = False
                                if mask_neg.any():
                                    neg_loss = neg_bce[mask_neg].mean()
                                else:
                                    neg_loss = torch.zeros((), device=cost.device)
                                center_loss = ((centers[pos_idx] - m_norm[valid_match]) ** 2).sum(dim=-1).mean()
                                marker_l = (
                                    marker_pos_weight * pos_loss
                                    + marker_neg_weight * neg_loss
                                    + marker_center_weight * center_loss
                                )
                        else:
                            raise ValueError("marker.mode must be 'soft', 'direct', or 'match'")

                if entropy_enabled and entropy_weight > 0.0 and entropy_points > 0:
                    if coords is None:
                        coords = coords_grid(spacing[b], img.shape[2:])
                    perm = torch.randperm(coords.shape[0], device=coords.device)[:entropy_points]
                    coords_s = coords[perm]
                    probs_s = _query_probs_at_points(decoder, coords_s, centers, scales, latents, conf)
                    weights = torch.softmax(probs_s / max(union_tau, 1e-6), dim=1)
                    ent = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=1).mean()
                    entropy_l = -ent

                if coverage_enabled and coverage_weight > 0.0:
                    if mask is None:
                        if coords is None:
                            coords = coords_grid(spacing[b], img.shape[2:])
                        probs = render_union(
                            decoder,
                            coords,
                            centers,
                            scales,
                            latents,
                            conf,
                            chunk=render_chunk,
                            union_mode=union_mode,
                            union_tau=union_tau,
                            union_bg_logit=union_bg_logit,
                            use_conf=use_conf,
                        )
                        mask = probs.view(*img.shape[2:])
                    coverage = mask.mean()
                    coverage_l = (coverage - coverage_target) ** 2

                if overlap_weight > 0.0 and overlap_points > 0:
                    if coords is None:
                        coords = coords_grid(spacing[b], img.shape[2:])
                    perm = torch.randperm(coords.shape[0], device=coords.device)[:overlap_points]
                    coords_s = coords[perm]
                    probs_s = _query_probs_at_points(decoder, coords_s, centers, scales, latents, conf)
                    sum_p = probs_s.sum(dim=1)
                    sum_p2 = (probs_s * probs_s).sum(dim=1)
                    overlap_l = 0.5 * (sum_p * sum_p - sum_p2).mean()

                if latent_l2_weight > 0.0:
                    latent_l2 = latents.pow(2).mean()

                if mm_weight > 0.0 and codebook is not None:
                    d2 = torch.cdist(latents, codebook, p=2).pow(2)
                    w = torch.softmax(-d2 / max(mm_tau, 1e-6), dim=1)
                    z_soft = w @ codebook
                    mm_l = (latents - z_soft).pow(2).mean()

                if scale_band_weight > 0.0:
                    min_v = torch.tensor(scale_band_min, device=scales.device, dtype=scales.dtype).view(1, 3)
                    max_v = torch.tensor(scale_band_max, device=scales.device, dtype=scales.dtype).view(1, 3)
                    under = F.relu(min_v - scales)
                    over = F.relu(scales - max_v)
                    scale_band_l = (under.pow(2) + over.pow(2)).mean()

                loss = (
                    loss
                    + aug_weight * aug_l
                    + marker_weight * marker_l
                    + entropy_weight * entropy_l
                    + coverage_weight * coverage_l
                    + overlap_weight * overlap_l
                    + latent_l2_weight * latent_l2
                    + mm_weight * mm_l
                    + scale_band_weight * scale_band_l
                )
                total_aug += float(aug_l.detach())
                total_marker += float(marker_l.detach())
                total_entropy += float(entropy_l.detach())
                total_coverage += float(coverage_l.detach())
                total_overlap += float(overlap_l.detach())
                total_latent_l2 += float(latent_l2.detach())
                total_mm += float(mm_l.detach())
                total_scale_band += float(scale_band_l.detach())

            if valid == 0:
                if timing_enabled:
                    data_clock = time.perf_counter()
                continue
            loss = loss / max(1, valid)
            if timing_enabled:
                if timing_sync:
                    torch.cuda.synchronize()
                fwd_dt = time.perf_counter() - fwd_clock
                timing_fwd += fwd_dt

            if timing_enabled:
                bwd_clock = time.perf_counter()
            opt.zero_grad()
            loss.backward()
            if timing_enabled and timing_sync:
                torch.cuda.synchronize()
            if timing_enabled:
                bwd_dt = time.perf_counter() - bwd_clock
                timing_bwd += bwd_dt

            if timing_enabled:
                step_clock = time.perf_counter()
            opt.step()
            if timing_enabled and timing_sync:
                torch.cuda.synchronize()
            if timing_enabled:
                step_dt = time.perf_counter() - step_clock
                timing_step += step_dt

            if ema is not None:
                ema.update()

            total += float(loss.detach())
            count += 1
            num_batches += 1

            if timing_enabled:
                if (timing_batch_every > 0) and (batch_idx + 1) % timing_batch_every == 0:
                    print(
                        f"Timing (epoch {epoch:04d} batch {batch_idx:04d}): "
                        f"data={timing_data:.3f}s fwd={timing_fwd:.3f}s bwd={timing_bwd:.3f}s step={timing_step:.3f}s"
                    )
                    timing_data = timing_fwd = timing_bwd = timing_step = 0.0
            if timing_enabled:
                data_clock = time.perf_counter()
            batch_idx += 1

        avg_loss = total / max(1, count)
        avg_aug = total_aug / max(1, count)
        avg_marker = total_marker / max(1, count)
        avg_entropy = total_entropy / max(1, count)
        avg_cov = total_coverage / max(1, count)
        avg_overlap = total_overlap / max(1, count)
        avg_latent_l2 = total_latent_l2 / max(1, count)
        avg_mm = total_mm / max(1, count)
        avg_scale = total_scale_band / max(1, count)
        dt = time.time() - t0

        if (epoch == 1) or (epoch % log_every == 0):
            print(
                f"Epoch {epoch:04d} | loss={avg_loss:.6f} marker={avg_marker:.6f} "
                f"aug={avg_aug:.6f} ent={avg_entropy:.6f} cov={avg_cov:.6f} "
                f"ov={avg_overlap:.6f} mm={avg_mm:.6f} scale={avg_scale:.6f} "
                f"t={dt:.1f}s"
            )
            if use_wandb:
                wandb.log(
                    {
                        "loss/total": avg_loss,
                        "loss/marker": avg_marker,
                        "loss/aug": avg_aug,
                        "loss/entropy": avg_entropy,
                        "loss/coverage": avg_cov,
                        "loss/overlap": avg_overlap,
                        "loss/latent_l2": avg_latent_l2,
                        "loss/manifold": avg_mm,
                        "loss/scale_band": avg_scale,
                    },
                    step=epoch,
                )

        if timing_enabled and (epoch % timing_every == 0):
            if timing_ds_count > 0:
                timing_ds_total /= max(1, timing_ds_count)
                timing_ds_track /= max(1, timing_ds_count)
                timing_ds_marker /= max(1, timing_ds_count)
            print(
                f"Timing (epoch {epoch:04d}): data={timing_data:.3f}s fwd={timing_fwd:.3f}s "
                f"bwd={timing_bwd:.3f}s step={timing_step:.3f}s "
                f"ds_total={timing_ds_total:.3f}s ds_track={timing_ds_track:.3f}s ds_marker={timing_ds_marker:.3f}s"
            )

        if debug_enabled and (epoch % debug_every == 0 or epoch == 1 or epoch in debug_extra):
            model.eval()
            with torch.no_grad():
                if ema is not None and ema_use_for_eval:
                    ema.apply()
                samples = debug_samples or [("default", ds, 0, None)]
                for name, ds_dbg, idx, time_index in samples:
                    if time_index is not None:
                        if ds_dbg.split in {"train", "val"}:
                            indices = ds_dbg._split_indices  # type: ignore[attr-defined]
                        else:
                            indices = ds_dbg._time_indices  # type: ignore[attr-defined]
                        matches = [i for i, t in enumerate(indices) if int(t) == time_index]
                        if not matches:
                            print(
                                f"WARNING: debug sample '{name}' time_index {time_index} not found. "
                                "Falling back to index."
                            )
                        else:
                            idx = matches[0]
                    if idx < 0 or idx >= len(ds_dbg):
                        print(
                            f"WARNING: debug sample '{name}' index {idx} out of range (len={len(ds_dbg)}). "
                            "Using last index."
                        )
                        idx = max(0, len(ds_dbg) - 1)
                    sample = ds_dbg[idx]
                    img = sample["image"].unsqueeze(0).to(device)
                    spacing = sample["spacing_zyx"].to(device)
                    m_norm = None
                    if "markers" in sample and "marker_mask" in sample:
                        m_norm = _markers_to_norm(
                            sample["markers"].to(device),
                            sample["marker_mask"].to(device),
                            spacing,
                            img.shape[2:],
                        )
                    use_conf = not isinstance(model.query_head, MarkerQueryHead)
                    out = model(img, markers_norm=m_norm.unsqueeze(0) if m_norm is not None else None)
                    centers = out["centers"][0]
                    scales = out["scales"][0]
                    latents = out["latents"][0]
                    conf = out["conf"][0]
                    coords = coords_grid(spacing, img.shape[2:])
                    probs = render_union(
                        decoder,
                        coords,
                        centers,
                        scales,
                        latents,
                        conf,
                        chunk=render_chunk,
                        union_mode=union_mode,
                        union_tau=union_tau,
                        union_bg_logit=union_bg_logit,
                        use_conf=use_conf,
                    )
                    mask = probs.view(*img.shape[2:])
                    labels = _render_instance_labels(
                        decoder,
                        coords,
                        centers,
                        scales,
                        latents,
                        conf,
                        img.shape[2:],
                        render_chunk,
                        debug_threshold,
                    )
                    dbg_dir = run_dir / "debug" / name
                    _save_debug(
                        dbg_dir,
                        epoch,
                        img,
                        mask,
                        labels,
                        debug_threshold,
                    )
                if ema is not None and ema_use_for_eval:
                    ema.restore()

        save_every = int(train_cfg.get("save_every", 50))
        if epoch % save_every == 0 or epoch == epochs:
            ckpt = {
                "model": model.state_dict(),
                "epoch": epoch,
                "config": cfg,
            }
            if bool(train_cfg.get("save_opt", True)):
                ckpt["opt"] = opt.state_dict()
            if ema is not None:
                ckpt["ema"] = ema.shadow
            torch.save(ckpt, ckpt_dir / f"epoch_{epoch:04d}.pt")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
