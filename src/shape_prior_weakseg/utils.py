from __future__ import annotations

import torch


def coords_grid(spacing: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Return normalized coords grid in [-1, 1] with shape (P, 3)."""
    z_dim, y_dim, x_dim = shape
    device = spacing.device
    z = torch.arange(z_dim, device=device)
    y = torch.arange(y_dim, device=device)
    x = torch.arange(x_dim, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    coords = torch.stack([zz, yy, xx], dim=-1).view(-1, 3).float()
    coords_phys = coords * spacing.view(1, 3)
    extent = (torch.tensor([z_dim, y_dim, x_dim], device=device).float() - 1.0)
    extent_phys = torch.clamp(extent * spacing, min=1e-6)
    coords_norm = 2.0 * coords_phys / extent_phys.view(1, 3) - 1.0
    return coords_norm

