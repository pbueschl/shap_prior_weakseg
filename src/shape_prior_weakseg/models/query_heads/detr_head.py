from __future__ import annotations

import math

import torch
from torch import nn

from .base import BaseQueryHead


def _positional_encoding_1d(pos: torch.Tensor, num_freq: int) -> torch.Tensor:
    if num_freq <= 0:
        return pos.new_zeros((pos.shape[0], 0))
    div_term = torch.exp(
        torch.arange(0, num_freq, device=pos.device, dtype=pos.dtype)
        * (-math.log(10000.0) / max(1, num_freq))
    )
    angles = pos.unsqueeze(1) * div_term.unsqueeze(0)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def _positional_encoding_3d(
    z_dim: int,
    y_dim: int,
    x_dim: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    num_freq = max(1, hidden_dim // 6)
    z = torch.linspace(0.0, 1.0, z_dim, device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, y_dim, device=device, dtype=dtype)
    x = torch.linspace(0.0, 1.0, x_dim, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    zz = zz.reshape(-1)
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)
    emb_z = _positional_encoding_1d(zz, num_freq)
    emb_y = _positional_encoding_1d(yy, num_freq)
    emb_x = _positional_encoding_1d(xx, num_freq)
    pos = torch.cat([emb_z, emb_y, emb_x], dim=1)
    if pos.shape[1] < hidden_dim:
        pad = pos.new_zeros((pos.shape[0], hidden_dim - pos.shape[1]))
        pos = torch.cat([pos, pad], dim=1)
    elif pos.shape[1] > hidden_dim:
        pos = pos[:, :hidden_dim]
    return pos


class DetrQueryHead(BaseQueryHead):
    def __init__(
        self,
        feat_dim: int,
        num_queries: int,
        latent_dim: int,
        hidden_dim: int = 256,
        min_scale: float = 0.05,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.0,
        conf_init: float = 0.5,
    ) -> None:
        super().__init__(num_queries=num_queries, latent_dim=latent_dim, min_scale=min_scale)
        self.hidden_dim = int(hidden_dim)
        self.conf_init = float(conf_init)
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.1)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3 + 3 + latent_dim + 1),
        )
        self._init_conf_bias(latent_dim)

    def _init_conf_bias(self, latent_dim: int) -> None:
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
        if scale_init is not None:
            if isinstance(scale_init, (int, float)):
                s = torch.tensor([scale_init, scale_init, scale_init], device=last.bias.device, dtype=last.bias.dtype)
            else:
                s = torch.tensor(list(scale_init), device=last.bias.device, dtype=last.bias.dtype)
            s = torch.clamp(s, min=1e-6)
            inv_sp = torch.log(torch.expm1(s))
            last.bias.data[3:6] = inv_sp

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

    def forward(self, feat: torch.Tensor, pooled: torch.Tensor) -> dict:
        b, c, z_dim, y_dim, x_dim = feat.shape
        feat_flat = feat.flatten(2).transpose(1, 2)  # B, N, C
        pos = _positional_encoding_3d(z_dim, y_dim, x_dim, self.hidden_dim, feat.device, feat.dtype)
        pos = pos.unsqueeze(0).expand(b, -1, -1)
        memory = self.input_proj(feat_flat) + pos
        memory = self.encoder(memory)

        queries = self.query_embed.unsqueeze(0).expand(b, -1, -1)
        tgt = torch.zeros_like(queries)
        out = self.decoder(tgt + queries, memory)
        out = self.mlp(out)

        centers = torch.tanh(out[..., :3])
        scales = torch.nn.functional.softplus(out[..., 3:6]) + self.min_scale
        latents = out[..., 6 : 6 + self.latent_dim]
        conf = torch.sigmoid(out[..., 6 + self.latent_dim])
        return {
            "centers": centers,
            "scales": scales,
            "latents": latents,
            "conf": conf,
        }
