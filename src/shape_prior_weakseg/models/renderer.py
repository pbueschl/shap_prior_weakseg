from __future__ import annotations

import torch
import torch.nn.functional as F


def _combine_union(
    probs: torch.Tensor,
    mode: str,
    tau: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    mode = mode.lower()
    if mode == "max":
        return probs.max(dim=1).values
    if mode == "softmax":
        if tau <= 0:
            raise ValueError("union_tau must be > 0 for softmax union")
        scores = probs / tau
        if mask is not None:
            scores = scores.masked_fill(~mask, -1.0e4)
        weights = torch.softmax(scores, dim=1)
        return (weights * probs).sum(dim=1)
    if mode != "noisy_or":
        raise ValueError(f"Unknown union_mode: {mode}")
    return 1.0 - torch.exp(torch.sum(torch.log1p(-probs.clamp(max=1 - 1e-6)), dim=1))


def render_union(
    decoder: torch.nn.Module,
    coords: torch.Tensor,
    centers: torch.Tensor,
    scales: torch.Tensor,
    latents: torch.Tensor,
    conf: torch.Tensor | None = None,
    use_conf: bool = True,
    chunk: int = 200000,
    union_mode: str = "softmax",
    union_tau: float = 0.1,
    union_bg_logit: float = 0.0,
) -> torch.Tensor:
    """Render union occupancy at coords.

    coords: (P, 3) in normalized [-1, 1]
    centers: (K, 3) in normalized [-1, 1]
    scales: (K, 3) positive
    latents: (K, D)
    conf: (K,) optional, multiplies per-query occupancy
    returns: (P,) occupancy probability
    """
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (P, 3)")
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (K, 3)")
    if scales.shape != centers.shape:
        raise ValueError("scales must match centers shape")
    if latents.ndim != 2 or latents.shape[0] != centers.shape[0]:
        raise ValueError("latents must have shape (K, D)")

    k = centers.shape[0]
    if k == 0:
        return torch.zeros((coords.shape[0],), device=coords.device, dtype=coords.dtype)
    p_total = coords.shape[0]
    conf_w = None
    if conf is not None and use_conf:
        conf_w = conf.view(1, k)

    out = []
    union_mode = union_mode.lower()
    for start in range(0, p_total, chunk):
        c = coords[start : start + chunk]
        # (P, K, 3)
        local = (c[:, None, :] - centers[None, :, :]) / scales[None, :, :]
        mask = (local.abs() <= 1.0).all(dim=-1)
        local_flat = local.reshape(-1, 3)
        latents_flat = latents.unsqueeze(0).expand(c.shape[0], -1, -1).reshape(-1, latents.shape[1])
        logits = decoder(local_flat, latents_flat).reshape(c.shape[0], k)
        if union_mode == "competition":
            scores = logits
            if conf is not None and use_conf:
                conf_logit = torch.logit(conf.clamp(1.0e-4, 1 - 1.0e-4)).view(1, -1)
                scores = scores + conf_logit
            if mask is not None:
                scores = scores.masked_fill(~mask, -1.0e4)
            tau = max(union_tau, 1.0e-6)
            scores = scores / tau
            logsum = torch.logsumexp(scores, dim=1)
            bg_s = float(union_bg_logit) / tau
            denom = torch.logsumexp(
                torch.stack([logsum, torch.full_like(logsum, bg_s)]), dim=0
            )
            union = torch.exp(logsum - denom)
        else:
            probs = torch.sigmoid(logits)
            probs = probs * mask.float()
            if conf_w is not None:
                probs = probs * conf_w
            union = _combine_union(probs, union_mode, union_tau, mask=mask)
        out.append(union)
    return torch.cat(out, dim=0)


def render_union_hard(
    decoder: torch.nn.Module,
    coords: torch.Tensor,
    centers: torch.Tensor,
    scales: torch.Tensor,
    latents: torch.Tensor,
    conf: torch.Tensor | None = None,
    use_conf: bool = True,
    chunk: int = 200000,
    prob_thresh: float = 0.5,
    conf_thresh: float = 0.5,
    union_mode: str = "softmax",
    union_tau: float = 0.1,
    union_bg_logit: float = 0.0,
) -> torch.Tensor:
    """Hard-thresholded union occupancy at coords."""
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (P, 3)")
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (K, 3)")
    if scales.shape != centers.shape:
        raise ValueError("scales must match centers shape")
    if latents.ndim != 2 or latents.shape[0] != centers.shape[0]:
        raise ValueError("latents must have shape (K, D)")

    k = centers.shape[0]
    if k == 0:
        return torch.zeros((coords.shape[0],), device=coords.device, dtype=coords.dtype)
    p_total = coords.shape[0]
    conf_w = None
    if conf is not None and use_conf:
        conf_w = conf.view(1, k)

    out = []
    union_mode = union_mode.lower()
    for start in range(0, p_total, chunk):
        c = coords[start : start + chunk]
        local = (c[:, None, :] - centers[None, :, :]) / scales[None, :, :]
        mask = (local.abs() <= 1.0).all(dim=-1)
        local_flat = local.reshape(-1, 3)
        latents_flat = latents.unsqueeze(0).expand(c.shape[0], -1, -1).reshape(-1, latents.shape[1])
        logits = decoder(local_flat, latents_flat).reshape(c.shape[0], k)
        if union_mode == "competition":
            scores = logits
            if conf is not None and use_conf:
                conf_logit = torch.logit(conf.clamp(1.0e-4, 1 - 1.0e-4)).view(1, -1)
                scores = scores + conf_logit
            if mask is not None:
                scores = scores.masked_fill(~mask, -1.0e4)
            tau = max(union_tau, 1.0e-6)
            scores = scores / tau
            logsum = torch.logsumexp(scores, dim=1)
            bg_s = float(union_bg_logit) / tau
            denom = torch.logsumexp(
                torch.stack([logsum, torch.full_like(logsum, bg_s)]), dim=0
            )
            union = torch.exp(logsum - denom)
        else:
            probs = (torch.sigmoid(logits) >= prob_thresh).float()
            probs = probs * mask.float()
            if conf_w is not None:
                probs = probs * (conf_w >= conf_thresh).float()
            union = _combine_union(probs, union_mode, union_tau, mask=mask)
        out.append(union)
    return torch.cat(out, dim=0)


def render_union_sparse(
    decoder: torch.nn.Module,
    centers: torch.Tensor,
    scales: torch.Tensor,
    latents: torch.Tensor,
    spacing: torch.Tensor,
    shape: tuple[int, int, int],
    conf: torch.Tensor | None = None,
    use_conf: bool = True,
    chunk: int = 200000,
    union_mode: str = "softmax",
    union_tau: float = 0.1,
    union_bg_logit: float = 0.0,
) -> torch.Tensor:
    """Render union occupancy only inside each query's local box.

    centers: (K, 3) normalized [-1, 1]
    scales: (K, 3) positive
    latents: (K, D)
    spacing: (3,) physical spacing
    shape: (Z, Y, X)
    returns: (P,) occupancy probability (flattened volume)
    """
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must have shape (K, 3)")
    if scales.shape != centers.shape:
        raise ValueError("scales must match centers shape")
    if latents.ndim != 2 or latents.shape[0] != centers.shape[0]:
        raise ValueError("latents must have shape (K, D)")

    z_dim, y_dim, x_dim = shape
    device = centers.device
    if centers.shape[0] == 0:
        return torch.zeros((z_dim * y_dim * x_dim,), device=device, dtype=torch.float32)
    extent = (torch.tensor([z_dim, y_dim, x_dim], device=device).float() - 1.0)
    extent_phys = torch.clamp(extent * spacing.to(device), min=1e-6)

    centers_phys = (centers + 1.0) * 0.5 * extent_phys.view(1, 3)
    centers_vox = centers_phys / spacing.view(1, 3)
    half_vox = (scales * extent_phys.view(1, 3) / 2.0) / spacing.view(1, 3)

    union_mode = union_mode.lower()
    if union_mode not in {"noisy_or", "max", "softmax", "competition"}:
        raise ValueError(f"Unknown union_mode: {union_mode}")
    if union_mode in {"softmax", "competition"}:
        if union_tau <= 0:
            raise ValueError("union_tau must be > 0 for softmax union")
        if union_mode == "competition":
            log_sum_exp = torch.full(
                (z_dim, y_dim, x_dim),
                -float("inf"),
                device=device,
                dtype=torch.float32,
            )
        else:
            sum_exp = torch.zeros((z_dim, y_dim, x_dim), device=device, dtype=torch.float32)
            sum_exp_p = torch.zeros((z_dim, y_dim, x_dim), device=device, dtype=torch.float32)
    else:
        union = torch.zeros((z_dim, y_dim, x_dim), device=device, dtype=torch.float32)
    k = centers.shape[0]
    for i in range(k):
        c_vox = centers_vox[i]
        hv = half_vox[i].clamp_min(0.0)
        z0 = int(torch.floor(c_vox[0] - hv[0]).item())
        y0 = int(torch.floor(c_vox[1] - hv[1]).item())
        x0 = int(torch.floor(c_vox[2] - hv[2]).item())
        z1 = int(torch.ceil(c_vox[0] + hv[0]).item()) + 1
        y1 = int(torch.ceil(c_vox[1] + hv[1]).item()) + 1
        x1 = int(torch.ceil(c_vox[2] + hv[2]).item()) + 1
        z0 = max(0, min(z0, z_dim))
        y0 = max(0, min(y0, y_dim))
        x0 = max(0, min(x0, x_dim))
        z1 = max(0, min(z1, z_dim))
        y1 = max(0, min(y1, y_dim))
        x1 = max(0, min(x1, x_dim))
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            continue
        z = torch.arange(z0, z1, device=device)
        y = torch.arange(y0, y1, device=device)
        x = torch.arange(x0, x1, device=device)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        coords = torch.stack([zz, yy, xx], dim=-1).view(-1, 3).float()
        coords_phys = coords * spacing.view(1, 3)
        coords_norm = 2.0 * coords_phys / extent_phys.view(1, 3) - 1.0
        local = (coords_norm - centers[i].view(1, 3)) / scales[i].view(1, 3)
        mask = (local.abs() <= 1.0).all(dim=-1)
        probs_list = []
        logits_list = []
        for start in range(0, local.shape[0], chunk):
            loc = local[start : start + chunk]
            lat = latents[i].view(1, -1).expand(loc.shape[0], -1)
            logits = decoder(loc, lat).view(-1)
            probs = torch.sigmoid(logits)
            if conf is not None and use_conf:
                probs = probs * conf[i]
            probs = probs * mask[start : start + chunk].float()
            probs_list.append(probs)
            logits_list.append(logits)
        probs = torch.cat(probs_list, dim=0).view(z1 - z0, y1 - y0, x1 - x0)
        mask_patch = mask.view(z1 - z0, y1 - y0, x1 - x0)
        if union_mode == "max":
            patch = union[z0:z1, y0:y1, x0:x1]
            patch = torch.maximum(patch, probs)
            union[z0:z1, y0:y1, x0:x1] = patch
        elif union_mode == "softmax":
            scores = probs / union_tau
            exp_scores = torch.exp(scores) * mask_patch.float()
            patch_exp = sum_exp[z0:z1, y0:y1, x0:x1]
            patch_exp_p = sum_exp_p[z0:z1, y0:y1, x0:x1]
            patch_exp = patch_exp + exp_scores
            patch_exp_p = patch_exp_p + exp_scores * probs
            sum_exp[z0:z1, y0:y1, x0:x1] = patch_exp
            sum_exp_p[z0:z1, y0:y1, x0:x1] = patch_exp_p
        elif union_mode == "competition":
            logits_patch = torch.cat(logits_list, dim=0).view(z1 - z0, y1 - y0, x1 - x0)
            if conf is not None and use_conf:
                conf_logit = torch.logit(conf[i].clamp(1.0e-4, 1 - 1.0e-4))
                logits_patch = logits_patch + conf_logit
            tau = max(union_tau, 1.0e-6)
            scores = logits_patch / tau
            scores = scores.masked_fill(~mask_patch, -float("inf"))
            patch_log = log_sum_exp[z0:z1, y0:y1, x0:x1]
            patch_log = torch.logaddexp(patch_log, scores)
            log_sum_exp[z0:z1, y0:y1, x0:x1] = patch_log
        else:
            patch = union[z0:z1, y0:y1, x0:x1]
            patch = 1.0 - (1.0 - patch) * (1.0 - probs)
            union[z0:z1, y0:y1, x0:x1] = patch
    if union_mode == "softmax":
        denom = sum_exp.clamp_min(1e-6)
        union = sum_exp_p / denom
    elif union_mode == "competition":
        tau = max(union_tau, 1.0e-6)
        bg_s = float(union_bg_logit) / tau
        denom = torch.logaddexp(log_sum_exp, torch.full_like(log_sum_exp, bg_s))
        union = torch.exp(log_sum_exp - denom)
    return union.view(-1)


def coords_from_mask(
    mask: torch.Tensor,
    spacing_zyx: torch.Tensor,
    num: int,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    if mask.ndim != 3:
        raise ValueError("mask must have shape (Z, Y, X)")
    idx = torch.nonzero(mask.view(-1), as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return torch.zeros((0, 3), device=mask.device)
    if rng is None:
        perm = torch.randperm(idx.numel(), device=mask.device)[:num]
    else:
        perm = torch.randperm(idx.numel(), generator=rng, device=mask.device)[:num]
    idx = idx[perm]
    z_dim, y_dim, x_dim = mask.shape
    yz = y_dim * x_dim
    z = idx // yz
    rem = idx % yz
    y = rem // x_dim
    x = rem % x_dim
    coords = torch.stack([z, y, x], dim=1).float()

    spacing = spacing_zyx.to(coords.device)
    coords_phys = coords * spacing.view(1, 3)
    extent = (torch.tensor([z_dim, y_dim, x_dim], device=coords.device).float() - 1.0)
    extent_phys = torch.clamp(extent * spacing, min=1e-6)
    coords_norm = 2.0 * coords_phys / extent_phys.view(1, 3) - 1.0
    return coords_norm
