from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .backbone import ResNet3DBackbone
from .query_heads import BaselineQueryHead, DetrQueryHead, LocalRefineQueryHead, MarkerQueryHead


def _make_norm(ch: int, norm: str, groups: int) -> nn.Module:
    n = norm.lower()
    if n == "batch":
        return nn.BatchNorm3d(ch)
    if n == "group":
        g = max(1, min(groups, ch))
        return nn.GroupNorm(g, ch)
    return nn.InstanceNorm3d(ch, affine=True)


class QueryModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        num_stages: int = 4,
        blocks_per_stage: int = 2,
        norm: str = "instance",
        norm_groups: int = 8,
        stride_z: int = 1,
        num_queries: int = 32,
        latent_dim: int = 16,
        query_hidden_dim: int = 256,
        min_scale: float = 0.05,
        scale_mode: str = "per_query",
        center_bias_init: str = "none",
        center_bias_scale: float = 1.0,
        query_embed_init: str = "normal",
        query_embed_scale: float = 0.01,
        local_sample: str = "none",
        local_window: int = 1,
        offset_scale: float = 0.5,
        query_head: str | None = None,
        marker_local_sample: str | None = None,
        marker_local_window: int | tuple[int, int, int] | list[int] | None = None,
        marker_offset_scale: float | None = None,
        marker_scale_mode: str | None = None,
        detr_num_heads: int = 8,
        detr_num_layers: int = 4,
        detr_ff_dim: int = 512,
        detr_dropout: float = 0.0,
        conf_init: float = 0.5,
        fg_head: bool = False,
        fg_head_channels: int = 32,
    ) -> None:
        super().__init__()
        self.scale_mode = str(scale_mode).lower()
        if self.scale_mode not in {"per_query", "per_query_scalar", "global", "global_scalar"}:
            raise ValueError(
                "scale_mode must be 'per_query', 'per_query_scalar', 'global', or 'global_scalar'"
            )
        self.min_scale = float(min_scale)

        self.backbone = ResNet3DBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            norm=norm,
            norm_groups=norm_groups,
            stride_z=stride_z,
        )
        self.pool = nn.AdaptiveAvgPool3d(1)

        head_choice = query_head
        if head_choice is None:
            head_choice = "local_refine" if str(local_sample).lower() != "none" else "baseline"
        head_choice = str(head_choice).lower()

        if head_choice in {"baseline", "base"}:
            self.query_head = BaselineQueryHead(
                feat_dim=self.backbone.out_channels,
                num_queries=num_queries,
                latent_dim=latent_dim,
                hidden_dim=query_hidden_dim,
                min_scale=min_scale,
                center_bias_init=center_bias_init,
                center_bias_scale=center_bias_scale,
                query_embed_init=query_embed_init,
                query_embed_scale=query_embed_scale,
                conf_init=conf_init,
            )
        elif head_choice in {"local_refine", "local"}:
            sample_mode = str(local_sample).lower()
            if sample_mode == "none":
                sample_mode = "point"
            self.query_head = LocalRefineQueryHead(
                feat_dim=self.backbone.out_channels,
                num_queries=num_queries,
                latent_dim=latent_dim,
                hidden_dim=query_hidden_dim,
                min_scale=min_scale,
                center_bias_init=center_bias_init,
                center_bias_scale=center_bias_scale,
                query_embed_init=query_embed_init,
                query_embed_scale=query_embed_scale,
                conf_init=conf_init,
                local_sample=sample_mode,
                local_window=local_window,
                offset_scale=offset_scale,
            )
        elif head_choice in {"detr", "transformer"}:
            self.query_head = DetrQueryHead(
                feat_dim=self.backbone.out_channels,
                num_queries=num_queries,
                latent_dim=latent_dim,
                hidden_dim=query_hidden_dim,
                min_scale=min_scale,
                num_heads=detr_num_heads,
                num_layers=detr_num_layers,
                ff_dim=detr_ff_dim,
                dropout=detr_dropout,
                conf_init=conf_init,
            )
        elif head_choice in {"marker", "marker_head"}:
            m_sample = marker_local_sample if marker_local_sample is not None else local_sample
            m_window = marker_local_window if marker_local_window is not None else local_window
            m_offset = marker_offset_scale if marker_offset_scale is not None else offset_scale
            m_scale_mode = marker_scale_mode if marker_scale_mode is not None else None
            if m_scale_mode is None:
                if self.scale_mode in {"per_query_scalar", "global_scalar"}:
                    m_scale_mode = "scalar"
                elif self.scale_mode == "per_query":
                    m_scale_mode = "xyz"
                else:
                    m_scale_mode = "scalar"
            self.query_head = MarkerQueryHead(
                feat_dim=self.backbone.out_channels,
                latent_dim=latent_dim,
                hidden_dim=query_hidden_dim,
                min_scale=min_scale,
                local_sample=m_sample,
                local_window=m_window,
                offset_scale=m_offset,
                scale_mode=m_scale_mode,
                conf_fixed=1.0,
            )
        else:
            raise ValueError("query_head must be 'baseline', 'local_refine', 'detr', or 'marker'")

        if self.scale_mode in {"global", "global_scalar"}:
            out_dim = 1 if self.scale_mode == "global_scalar" else 3
            self.global_scale_head = nn.Sequential(
                nn.Linear(self.backbone.out_channels, query_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(query_hidden_dim, out_dim),
            )

        self.fg_head = None
        if fg_head:
            self.fg_head = nn.Sequential(
                nn.Conv3d(self.backbone.out_channels, fg_head_channels, kernel_size=3, padding=1),
                _make_norm(fg_head_channels, norm, norm_groups),
                nn.ReLU(inplace=True),
                nn.Conv3d(fg_head_channels, 1, kernel_size=1),
            )

    def forward(self, x: torch.Tensor, markers_norm: torch.Tensor | None = None) -> dict:
        feat = self.backbone(x)
        pooled = self.pool(feat).flatten(1)
        if isinstance(self.query_head, MarkerQueryHead):
            if markers_norm is None:
                raise ValueError("markers_norm must be provided when using marker query head")
            out = self.query_head(feat, markers_norm)
            return out
        out = self.query_head(feat, pooled)
        if self.fg_head is not None:
            fg_logits = self.fg_head(feat)
            fg_logits = F.interpolate(
                fg_logits,
                size=x.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
            out["fg_logits"] = fg_logits
        if self.scale_mode in {"global", "global_scalar"}:
            gs = torch.nn.functional.softplus(self.global_scale_head(pooled)) + self.min_scale
            if self.scale_mode == "global_scalar":
                gs = gs.expand(-1, 3)
            out["scales"] = gs.unsqueeze(1).expand(-1, out["centers"].shape[1], -1)
        elif self.scale_mode == "per_query_scalar":
            s = out["scales"]
            if s.shape[-1] != 1:
                s = s.mean(dim=-1, keepdim=True)
            out["scales"] = s.expand(-1, -1, 3)
        return out

    def initialize_output_bias(
        self,
        latent_init: str | None,
        scale_init: float | list[float] | tuple[float, float, float] | None,
        codebook: torch.Tensor | None = None,
    ) -> None:
        if hasattr(self.query_head, "init_output_bias"):
            self.query_head.init_output_bias(latent_init, scale_init, codebook)
