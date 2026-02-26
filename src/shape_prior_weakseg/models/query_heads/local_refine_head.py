from __future__ import annotations

import torch

from .baseline_head import BaselineQueryHead


class LocalRefineQueryHead(BaselineQueryHead):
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
        local_sample: str = "point",
        local_window: int = 1,
        offset_scale: float = 0.5,
    ) -> None:
        super().__init__(
            feat_dim=feat_dim,
            num_queries=num_queries,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            min_scale=min_scale,
            center_bias_init=center_bias_init,
            center_bias_scale=center_bias_scale,
            query_embed_init=query_embed_init,
            query_embed_scale=query_embed_scale,
            conf_init=conf_init,
        )
        self.local_sample = str(local_sample).lower()
        if self.local_sample not in {"point", "window"}:
            raise ValueError("local_sample must be 'point' or 'window'")
        self.local_window = max(1, int(local_window))
        self.offset_scale = float(offset_scale)

    def _sample_local_features(self, feat: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        b, _, z, y, xdim = feat.shape
        if self.local_sample == "window":
            k = centers.shape[1]
            ws = self.local_window
            half = ws // 2
            dz = torch.linspace(-half, half, ws, device=centers.device)
            dy = torch.linspace(-half, half, ws, device=centers.device)
            dx = torch.linspace(-half, half, ws, device=centers.device)
            zz, yy, xx = torch.meshgrid(dz, dy, dx, indexing="ij")
            offsets = torch.stack([zz, yy, xx], dim=-1).view(-1, 3)
            offsets[:, 0] /= max(1, z - 1)
            offsets[:, 1] /= max(1, y - 1)
            offsets[:, 2] /= max(1, xdim - 1)
            centers_exp = centers[:, :, None, :] + offsets.view(1, 1, -1, 3)
            grid = centers_exp.clamp(-1, 1)
            grid = grid.view(b, k * offsets.shape[0], 1, 1, 3)
            sampled = torch.nn.functional.grid_sample(
                feat,
                grid,
                mode="bilinear",
                align_corners=True,
            )
            sampled = sampled.view(b, feat.shape[1], k, offsets.shape[0])
            local_feat = sampled.mean(dim=-1).permute(0, 2, 1)
            return local_feat

        grid = centers.view(b, -1, 1, 1, 3)
        sampled = torch.nn.functional.grid_sample(
            feat,
            grid,
            mode="bilinear",
            align_corners=True,
        )
        local_feat = sampled.view(b, feat.shape[1], -1).permute(0, 2, 1)
        return local_feat

    def forward(self, feat: torch.Tensor, pooled: torch.Tensor) -> dict:
        out = super().forward(feat, pooled)
        centers = out["centers"]
        local_feat = self._sample_local_features(feat, centers)
        q = self.query_embed.unsqueeze(0).expand(pooled.shape[0], -1, -1)
        xq = torch.cat([local_feat, q], dim=-1)
        out2 = self.mlp(xq)
        centers_offset = torch.tanh(out2[..., :3] + self.center_bias_scale * self.center_bias.unsqueeze(0))
        centers = torch.tanh(centers + self.offset_scale * centers_offset)
        out["centers"] = centers
        out["scales"] = torch.nn.functional.softplus(out2[..., 3:6]) + self.min_scale
        out["latents"] = out2[..., 6 : 6 + self.latent_dim]
        out["conf"] = torch.sigmoid(out2[..., 6 + self.latent_dim])
        return out
