#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
import math
import random

import numpy as np
import tifffile
import torch


def _make_grid(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    z_dim, y_dim, x_dim = shape
    z = torch.linspace(-1.0, 1.0, steps=z_dim, device=device)
    y = torch.linspace(-1.0, 1.0, steps=y_dim, device=device)
    x = torch.linspace(-1.0, 1.0, steps=x_dim, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    coords = torch.stack([zz, yy, xx], dim=-1).view(-1, 3)
    return coords


def _decode_volume(
    decoder: torch.nn.Module,
    latent: torch.Tensor,
    shape: tuple[int, int, int],
    chunk: int = 65536,
) -> np.ndarray:
    coords = _make_grid(shape, latent.device)
    preds = []
    for start in range(0, coords.shape[0], chunk):
        c = coords[start : start + chunk]
        logits = decoder(c, latent)
        preds.append(torch.sigmoid(logits).detach().cpu())
    probs = torch.cat(preds, dim=0).view(*shape)
    return probs.numpy().astype(np.float32)


def _slice_montage(volume: np.ndarray) -> np.ndarray:
    z = volume.shape[0] // 2
    y = volume.shape[1] // 2
    x = volume.shape[2] // 2
    xy = volume[z]
    xz = volume[:, y, :]
    yz = volume[:, :, x]
    # normalize to 0-255 for visualization
    def norm(img: np.ndarray) -> np.ndarray:
        if img.size == 0:
            return img
        mn, mx = float(img.min()), float(img.max())
        if mx <= mn:
            return np.zeros_like(img, dtype=np.uint8)
        return ((img - mn) / (mx - mn) * 255.0).astype(np.uint8)

    xy = norm(xy)
    xz = norm(xz)
    yz = norm(yz)
    top = np.concatenate([xy, xz], axis=1)
    bot = np.concatenate([yz, np.zeros_like(yz)], axis=1)
    return np.concatenate([top, bot], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="inr_vis")
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--shape", nargs=3, type=int, default=None)
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="shape_prior_weakseg")
    ap.add_argument("--wandb-run-name", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    decoder_state = ckpt.get("decoder")
    codebook_state = ckpt.get("codebook")
    if decoder_state is None or codebook_state is None:
        raise RuntimeError("Checkpoint missing decoder/codebook")

    from shape_prior_weakseg.models.inr import INRDecoder, LatentCodebook

    ckpt_args = ckpt.get("args", {})
    if isinstance(ckpt_args, dict) and "model" in ckpt_args:
        model_cfg = ckpt_args["model"]
    else:
        model_cfg = ckpt_args if isinstance(ckpt_args, dict) else {}
    # Restore decoder and codebook
    decoder = INRDecoder(
        latent_dim=int(model_cfg.get("latent_dim", 16)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 4)),
        num_freqs=int(model_cfg.get("num_freqs", 6)),
        lipschitz=bool(model_cfg.get("lipschitz", {}).get("enabled", False)),
    )
    decoder.load_state_dict(decoder_state)
    decoder = decoder.to(device).eval()

    num_instances = codebook_state["embedding.weight"].shape[0]
    codebook = LatentCodebook(num_instances=num_instances, latent_dim=int(model_cfg.get("latent_dim", 16)))
    codebook.load_state_dict(codebook_state)
    codebook = codebook.to(device).eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    wb = None
    if args.wandb:
        try:
            import wandb

            wb = wandb.init(project=args.wandb_project, name=args.wandb_run_name)
        except Exception as exc:
            print(f"W&B disabled: {exc}")
            wb = None

    shape = (args.grid, args.grid, args.grid)
    if args.shape is not None and len(args.shape) == 3:
        shape = (int(args.shape[0]), int(args.shape[1]), int(args.shape[2]))

    indices = list(range(num_instances))
    random.shuffle(indices)
    indices = indices[: args.num]

    for idx in indices:
        z = codebook(torch.tensor(idx, device=device)).squeeze(0)
        probs = _decode_volume(decoder, z, shape, chunk=args.chunk)
        mask = (probs >= float(args.threshold)).astype(np.uint8)
        tifffile.imwrite(str(out_dir / f"prob_{idx:04d}.tif"), probs)
        tifffile.imwrite(str(out_dir / f"mask_{idx:04d}.tif"), mask)

        if wb is not None:
            montage = _slice_montage(probs)
            wb.log({"recon": wb.Image(montage), "index": idx})

    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
