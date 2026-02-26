from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .base import BaseQueryHead


class MarkerQueryHead(BaseQueryHead):
    def __init__(
        self,
        feat_dim: int,
        latent_dim: int,
        hidden_dim: int = 256,
        min_scale: float = 0.05,
        local_sample: str = "window",
        local_window: int | Sequence[int] = 3,
        offset_scale: float = 0.5,
        scale_mode: str = "scalar",
        conf_fixed: float = 1.0,
    ) -> None:
        super().__init__(num_queries=0, latent_dim=latent_dim, min_scale=min_scale)
        self.local_sample = str(local_sample).lower()
        if self.local_sample not in {"point", "window"}:
            raise ValueError("local_sample must be 'point' or 'window'")
        self.local_window = local_window
        self.offset_scale = float(offset_scale)
        self.scale_mode = str(scale_mode).lower()
        if self.scale_mode not in {"scalar", "zxy", "xyz"}:
            raise ValueError("scale_mode must be 'scalar', 'zxy', or 'xyz'")
        self.conf_fixed = float(conf_fixed)

        if self.scale_mode == "scalar":
            scale_out = 1
        elif self.scale_mode == "zxy":
            scale_out = 2
        else:
            scale_out = 3

        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3 + scale_out + latent_dim),
        )

    def _window_tuple(self) -> tuple[int, int, int]:
        if isinstance(self.local_window, (list, tuple)):
            if len(self.local_window) != 3:
                raise ValueError("local_window must have 3 values (Z,Y,X) when using a sequence")
            wz, wy, wx = (int(v) for v in self.local_window)
        else:
            wz = wy = wx = int(self.local_window)
        return max(1, wz), max(1, wy), max(1, wx)

    def _sample_local_features(self, feat: torch.Tensor, markers: torch.Tensor) -> torch.Tensor:
        b, _, z_dim, y_dim, x_dim = feat.shape
        if self.local_sample == "window":
            wz, wy, wx = self._window_tuple()
            hz = wz // 2
            hy = wy // 2
            hx = wx // 2
            dz = torch.linspace(-hz, hz, wz, device=markers.device)
            dy = torch.linspace(-hy, hy, wy, device=markers.device)
            dx = torch.linspace(-hx, hx, wx, device=markers.device)
            zz, yy, xx = torch.meshgrid(dz, dy, dx, indexing="ij")
            offsets = torch.stack([zz, yy, xx], dim=-1).view(-1, 3)
            offsets[:, 0] /= max(1, z_dim - 1)
            offsets[:, 1] /= max(1, y_dim - 1)
            offsets[:, 2] /= max(1, x_dim - 1)
            m_exp = markers[:, :, None, :] + offsets.view(1, 1, -1, 3)
            grid = m_exp.clamp(-1, 1)
            grid = grid.view(b, markers.shape[1] * offsets.shape[0], 1, 1, 3)
            sampled = torch.nn.functional.grid_sample(
                feat,
                grid,
                mode="bilinear",
                align_corners=True,
            )
            sampled = sampled.view(b, feat.shape[1], markers.shape[1], offsets.shape[0])
            local_feat = sampled.mean(dim=-1).permute(0, 2, 1)
            return local_feat

        grid = markers.view(b, -1, 1, 1, 3)
        sampled = torch.nn.functional.grid_sample(
            feat,
            grid,
            mode="bilinear",
            align_corners=True,
        )
        local_feat = sampled.view(b, feat.shape[1], -1).permute(0, 2, 1)
        return local_feat

    def forward(self, feat: torch.Tensor, markers_norm: torch.Tensor) -> dict:
        if markers_norm.ndim != 3 or markers_norm.shape[-1] != 3:
            raise ValueError("markers_norm must have shape (B, M, 3)")
        local_feat = self._sample_local_features(feat, markers_norm)
        out = self.mlp(local_feat)

        delta = torch.tanh(out[..., :3])
        centers = torch.tanh(markers_norm + self.offset_scale * delta)

        scale_start = 3
        if self.scale_mode == "scalar":
            s_raw = out[..., scale_start : scale_start + 1]
            s = torch.nn.functional.softplus(s_raw) + self.min_scale
            scales = s.expand(-1, -1, 3)
            lat_start = scale_start + 1
        elif self.scale_mode == "zxy":
            s_raw = out[..., scale_start : scale_start + 2]
            s = torch.nn.functional.softplus(s_raw) + self.min_scale
            sz = s[..., 0:1]
            sxy = s[..., 1:2]
            scales = torch.cat([sz, sxy, sxy], dim=-1)
            lat_start = scale_start + 2
        else:
            s_raw = out[..., scale_start : scale_start + 3]
            scales = torch.nn.functional.softplus(s_raw) + self.min_scale
            lat_start = scale_start + 3

        latents = out[..., lat_start : lat_start + self.latent_dim]
        conf = torch.ones((markers_norm.shape[0], markers_norm.shape[1]), device=feat.device) * self.conf_fixed
        return {
            "centers": centers,
            "scales": scales,
            "latents": latents,
            "conf": conf,
        }
