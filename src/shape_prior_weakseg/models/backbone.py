from __future__ import annotations

import torch
from torch import nn


def _make_norm(ch: int, norm: str, groups: int) -> nn.Module:
    n = norm.lower()
    if n == "batch":
        return nn.BatchNorm3d(ch)
    if n == "group":
        g = max(1, min(groups, ch))
        return nn.GroupNorm(g, ch)
    return nn.InstanceNorm3d(ch, affine=True)


class ResBlock3D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int, int] = (1, 1, 1),
        norm: str = "instance",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _make_norm(out_ch, norm, norm_groups)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_norm(out_ch, norm, norm_groups)
        self.act = nn.ReLU(inplace=True)

        self.skip: nn.Module
        if stride != (1, 1, 1) or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm(out_ch, norm, norm_groups),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.act(out + identity)
        return out


class ResNet3DBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        num_stages: int = 4,
        blocks_per_stage: int = 2,
        norm: str = "instance",
        norm_groups: int = 8,
        stride_z: int = 1,
    ) -> None:
        super().__init__()
        self.stages = nn.ModuleList()
        ch = in_channels
        for stage in range(num_stages):
            out_ch = base_channels * (2 ** stage)
            if stage == 0:
                stride = (1, 1, 1)
            else:
                stride = (stride_z, 2, 2)
            blocks = []
            blocks.append(ResBlock3D(ch, out_ch, stride=stride, norm=norm, norm_groups=norm_groups))
            for _ in range(blocks_per_stage - 1):
                blocks.append(ResBlock3D(out_ch, out_ch, stride=(1, 1, 1), norm=norm, norm_groups=norm_groups))
            self.stages.append(nn.Sequential(*blocks))
            ch = out_ch
        self.out_channels = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for stage in self.stages:
            out = stage(out)
        return out
