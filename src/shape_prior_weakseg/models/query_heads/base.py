from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class QueryHeadOutput:
    centers: torch.Tensor
    scales: torch.Tensor
    latents: torch.Tensor
    conf: torch.Tensor


class BaseQueryHead(nn.Module):
    def __init__(self, num_queries: int, latent_dim: int, min_scale: float = 0.05) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.latent_dim = int(latent_dim)
        self.min_scale = float(min_scale)

    def forward(self, feat: torch.Tensor, pooled: torch.Tensor) -> dict:
        raise NotImplementedError

    @staticmethod
    def _as_dict(out: QueryHeadOutput | dict) -> dict:
        if isinstance(out, dict):
            return out
        return {
            "centers": out.centers,
            "scales": out.scales,
            "latents": out.latents,
            "conf": out.conf,
        }
