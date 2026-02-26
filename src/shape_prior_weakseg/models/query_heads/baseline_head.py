from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import BaseQueryHead


class BaselineQueryHead(BaseQueryHead):
    def __init__(
        self,
        feat_dim: int,
        num_queries: int,
        latent_dim: int,
        hidden_dim: int = 256,
        min_scale: float = 0.05,
        center_bias_init: str = "none",
        center_bias_scale: float = 1.0,
        query_embed_init: str = "normal",
        query_embed_scale: float = 0.01,
        conf_init: float = 0.5,
    ) -> None:
        super().__init__(num_queries=num_queries, latent_dim=latent_dim, min_scale=min_scale)
        self.conf_init = float(conf_init)
        self.query_embed = nn.Parameter(
            self._init_query_embed(num_queries, hidden_dim, query_embed_init, query_embed_scale)
        )
        self.center_bias_scale = float(center_bias_scale)
        self.center_bias = nn.Parameter(self._init_center_bias(num_queries, center_bias_init))
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3 + 3 + latent_dim + 1),
        )
        self._init_conf_bias(latent_dim)

    def _init_conf_bias(self, latent_dim: int) -> None:
        # Initialize conf logit bias so that sigmoid(bias) = conf_init.
        last = self.mlp[-1]
        if not isinstance(last, nn.Linear) or last.bias is None:
            return
        p = min(max(self.conf_init, 1e-6), 1.0 - 1e-6)
        bias = float(torch.log(torch.tensor(p) / (1.0 - p)))
        last.bias.data[6 + latent_dim] = bias

    def init_output_bias(
        self,
        latent_init: str | None,
        scale_init: float | list[float] | tuple[float, float, float] | None,
        codebook: torch.Tensor | None = None,
    ) -> None:
        last = self.mlp[-1]
        if not isinstance(last, nn.Linear) or last.bias is None:
            return

        # Scale init (expects normalized units)
        if scale_init is not None:
            if isinstance(scale_init, (int, float)):
                s = torch.tensor([scale_init, scale_init, scale_init], device=last.bias.device, dtype=last.bias.dtype)
            else:
                s = torch.tensor(list(scale_init), device=last.bias.device, dtype=last.bias.dtype)
            s = torch.clamp(s, min=1e-6)
            inv_sp = torch.log(torch.expm1(s))
            last.bias.data[3:6] = inv_sp

        # Latent init
        mode = str(latent_init or "none").lower()
        if mode in {"none", ""}:
            return
        if mode in {"zeros", "zero"}:
            last.bias.data[6 : 6 + self.latent_dim] = 0.0
            return
        if mode.startswith("codebook"):
            if codebook is None:
                return
            if codebook.shape[1] != self.latent_dim:
                return
            if mode in {"codebook_mean", "codebook_avg"}:
                z = codebook.mean(dim=0)
            elif mode in {"codebook_random", "codebook_rand"}:
                idx = torch.randint(0, codebook.shape[0], (1,), device=codebook.device)
                z = codebook[idx[0]]
            else:
                return
            last.bias.data[6 : 6 + self.latent_dim] = z.to(last.bias.device, last.bias.dtype)

    @staticmethod
    def _init_center_bias(num_queries: int, mode: str) -> torch.Tensor:
        mode = str(mode).lower()
        if mode in {"none", "zeros"}:
            return torch.zeros(num_queries, 3)
        if mode == "random":
            return torch.randn(num_queries, 3) * 0.1
        if mode == "grid":
            n = int(np.ceil(num_queries ** (1.0 / 3.0)))
            coords = torch.linspace(-0.8, 0.8, n)
            zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
            grid = torch.stack([zz, yy, xx], dim=-1).view(-1, 3)
            grid = grid[:num_queries]
            grid = torch.clamp(grid, -0.99, 0.99)
            return torch.atanh(grid)
        raise ValueError("center_bias_init must be 'none', 'zeros', 'random', or 'grid'")

    @staticmethod
    def _init_query_embed(
        num_queries: int, hidden_dim: int, mode: str, scale: float
    ) -> torch.Tensor:
        mode = str(mode).lower()
        scale = float(scale)
        if mode == "uniform":
            return (torch.rand(num_queries, hidden_dim) * 2.0 - 1.0) * scale
        return torch.randn(num_queries, hidden_dim) * scale

    def forward(self, feat: torch.Tensor, pooled: torch.Tensor) -> dict:
        if pooled.ndim != 2:
            raise ValueError("pooled must have shape (B, C)")
        bsz = pooled.shape[0]
        q = self.query_embed.unsqueeze(0).expand(bsz, -1, -1)
        g = pooled.unsqueeze(1).expand(-1, self.num_queries, -1)
        x = torch.cat([g, q], dim=-1)
        out = self.mlp(x)
        centers = torch.tanh(out[..., :3] + self.center_bias_scale * self.center_bias.unsqueeze(0))
        scales = torch.nn.functional.softplus(out[..., 3:6]) + self.min_scale
        latents = out[..., 6 : 6 + self.latent_dim]
        conf = torch.sigmoid(out[..., 6 + self.latent_dim])
        return {
            "centers": centers,
            "scales": scales,
            "latents": latents,
            "conf": conf,
        }
