from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    inter = (pred * target).sum()
    denom = pred.sum() + target.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


def iou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return 1.0 - (inter + eps) / (union + eps)


def bce_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(pred, target)


LOSS_MAP = {
    "dice": dice_loss,
    "iou": iou_loss,
    "bce": bce_loss,
}


def get_cycle_loss(name: str):
    key = str(name).lower()
    if key not in LOSS_MAP:
        raise ValueError("cycle_metric must be one of: dice, iou, bce")
    return LOSS_MAP[key]

