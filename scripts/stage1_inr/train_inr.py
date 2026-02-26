#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from shape_prior_weakseg.data.shape_prior_dataset import NucleiShapePriorDataset
from shape_prior_weakseg.models.inr import INRDecoder, LatentCodebook
from shape_prior_weakseg.config import load_config as _load_config


def sample_points(
    mask: torch.Tensor,
    spacing_zyx: torch.Tensor,
    num_points: int,
    pos_frac: float = 0.5,
    boundary_frac: float = 0.0,
    boundary_radius: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mask.ndim != 3:
        raise ValueError("mask must have shape (Z, Y, X)")
    z_dim, y_dim, x_dim = mask.shape
    flat = mask.view(-1).bool()
    pos_idx = torch.nonzero(flat, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(~flat, as_tuple=False).squeeze(1)

    boundary_idx = torch.empty((0,), device=mask.device, dtype=pos_idx.dtype)
    if boundary_frac > 0.0:
        r = max(1, int(boundary_radius))
        mask_f = mask.float().unsqueeze(0).unsqueeze(0)
        maxp = torch.nn.functional.max_pool3d(mask_f, kernel_size=2 * r + 1, stride=1, padding=r)
        minp = -torch.nn.functional.max_pool3d(-mask_f, kernel_size=2 * r + 1, stride=1, padding=r)
        boundary = (maxp - minp).squeeze(0).squeeze(0) > 0
        boundary_idx = torch.nonzero(boundary.view(-1), as_tuple=False).squeeze(1)

    n_boundary = int(num_points * boundary_frac)
    n_remaining = num_points - n_boundary
    n_pos = int(n_remaining * pos_frac)
    n_neg = n_remaining - n_pos

    if pos_idx.numel() == 0:
        n_pos = 0
        n_neg = n_remaining
    if neg_idx.numel() == 0:
        n_neg = 0
        n_pos = n_remaining
    if boundary_idx.numel() == 0:
        n_neg = n_neg + n_boundary
        n_boundary = 0

    if n_pos > 0:
        perm = torch.randperm(pos_idx.numel(), device=pos_idx.device)[:n_pos]
        pos_sel = pos_idx[perm]
    else:
        pos_sel = pos_idx

    if n_neg > 0:
        perm = torch.randperm(neg_idx.numel(), device=neg_idx.device)[:n_neg]
        neg_sel = neg_idx[perm]
    else:
        neg_sel = neg_idx

    if n_boundary > 0:
        perm = torch.randperm(boundary_idx.numel(), device=boundary_idx.device)[:n_boundary]
        boundary_sel = boundary_idx[perm]
    else:
        boundary_sel = boundary_idx

    idx = torch.cat([pos_sel, neg_sel, boundary_sel], dim=0)
    if idx.numel() == 0:
        raise RuntimeError("Empty mask; cannot sample points")

    # Convert flat indices to z, y, x
    yz = y_dim * x_dim
    z = idx // yz
    rem = idx % yz
    y = rem // x_dim
    x = rem % x_dim
    coords = torch.stack([z, y, x], dim=1).float()

    # Physical coordinates
    spacing = spacing_zyx.to(coords.device)
    coords_phys = coords * spacing.view(1, 3)
    extent = (torch.tensor([z_dim, y_dim, x_dim], device=coords.device).float() - 1.0)
    extent_phys = torch.clamp(extent * spacing, min=1e-6)
    coords_norm = 2.0 * coords_phys / extent_phys.view(1, 3) - 1.0

    occ = flat[idx].float()
    return coords_norm, occ



def _ensure_sections(cfg: dict) -> dict:
    cfg.setdefault("data", {})
    cfg.setdefault("model", {})
    cfg.setdefault("optim", {})
    cfg.setdefault("train", {})
    cfg.setdefault("logging", {})
    return cfg


def _merge_cli(cfg: dict, args: argparse.Namespace) -> dict:
    out = _ensure_sections(dict(cfg))
    for key, val in vars(args).items():
        if key == "config" or val is None:
            continue
        if key.startswith("wandb_"):
            out.setdefault("logging", {})
            out["logging"][key.replace("wandb_", "")] = val
        elif key in {"data_root", "glob", "extract_instances"}:
            out["data"][key] = val
        elif key in {"latent_dim", "hidden_dim", "num_layers", "num_freqs"}:
            out["model"][key] = val
        elif key in {"lr"}:
            out["optim"][key] = val
        elif key in {
            "epochs",
            "batch_size",
            "num_points",
            "pos_frac",
            "sample_boundary_frac",
            "sample_boundary_radius",
            "num_workers",
            "device",
            "out",
        }:
            out["train"][key] = val
        else:
            out[key] = val
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML/JSON config file")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--glob", default=None)
    ap.add_argument("--extract-instances", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-points", type=int, default=None)
    ap.add_argument("--pos-frac", type=float, default=None)
    ap.add_argument("--sample-boundary-frac", type=float, default=None)
    ap.add_argument("--sample-boundary-radius", type=int, default=None)
    ap.add_argument("--latent-dim", type=int, default=None)
    ap.add_argument("--hidden-dim", type=int, default=None)
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--num-freqs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-run-name", default=None)
    ap.add_argument("--wandb-log-every", type=int, default=None)
    args = ap.parse_args()

    base_cfg = {
        "data": {
            "data_root": None,
            "glob": "*.tif",
            "extract_instances": False,
        },
        "model": {
            "latent_dim": 16,
            "hidden_dim": 128,
            "num_layers": 4,
            "num_freqs": 6,
            "lipschitz": {
                "enabled": False,
                "loss_weight": 0.0,
                "loss_mode": "product",
            },
        },
        "optim": {
            "lr": 1e-3,
        },
        "train": {
            "epochs": 200,
            "batch_size": 1,
            "num_points": 4096,
            "pos_frac": 0.5,
            "sample_boundary_frac": 0.0,
            "sample_boundary_radius": 1,
            "num_workers": 0,
            "device": "cuda",
            "out": "outputs_inr",
        },
        "logging": {
            "enabled": False,
            "project": "shape_prior_weakseg",
            "run_name": None,
            "log_every": 20,
        },
    }
    file_cfg = _load_config(args.config)
    cfg = base_cfg
    cfg.update(file_cfg)
    cfg = _merge_cli(cfg, args)

    if cfg["data"]["data_root"] is None:
        raise ValueError("--data-root is required (or set in config)")

    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    ds = NucleiShapePriorDataset(
        cfg["data"]["data_root"],
        glob=cfg["data"]["glob"],
        extract_instances=bool(cfg["data"]["extract_instances"]),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=True,
    )

    codebook = LatentCodebook(len(ds), int(cfg["model"]["latent_dim"])).to(device)
    decoder = INRDecoder(
        latent_dim=int(cfg["model"]["latent_dim"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        num_freqs=int(cfg["model"]["num_freqs"]),
        lipschitz=bool(cfg["model"].get("lipschitz", {}).get("enabled", False)),
    ).to(device)

    opt = torch.optim.Adam(
        list(codebook.parameters()) + list(decoder.parameters()),
        lr=float(cfg["optim"]["lr"]),
    )
    bce = torch.nn.BCEWithLogitsLoss()

    out_base = Path(str(cfg["train"]["out"]))
    out_base.mkdir(parents=True, exist_ok=True)
    run_dir = out_base / datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    periodic_dir = ckpt_dir / "periodic"
    periodic_dir.mkdir(parents=True, exist_ok=True)

    wb = None
    wb_cfg = cfg.get("logging", {})
    if bool(wb_cfg.get("enabled", False)):
        try:
            import wandb

            wandb_dir = run_dir / "wandb"
            wandb_dir.mkdir(parents=True, exist_ok=True)
            wb = wandb.init(
                project=str(wb_cfg.get("project", "shape_prior_weakseg")),
                name=wb_cfg.get("run_name"),
                dir=str(wandb_dir),
                config=cfg,
            )
        except Exception as exc:
            print(f"W&B disabled: {exc}")
            wb = None
    log_every = int(wb_cfg.get("log_every", 20))

    step = 0
    best_loss = float("inf")
    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        epoch_loss = 0.0
        for batch in loader:
            masks = batch["mask"].to(device)
            spacings = batch["spacing_zyx"].to(device)
            indices = batch["index"].to(device)

            coords_list = []
            occ_list = []
            latent_list = []
            num_points = int(cfg["train"]["num_points"])
            pos_frac = float(cfg["train"]["pos_frac"])

            for b in range(masks.shape[0]):
                coords_b, occ_b = sample_points(
                    masks[b],
                    spacings[b],
                    num_points,
                    pos_frac,
                    boundary_frac=float(cfg["train"]["sample_boundary_frac"]),
                    boundary_radius=int(cfg["train"]["sample_boundary_radius"]),
                )
                coords_list.append(coords_b)
                occ_list.append(occ_b)
                z_b = codebook(indices[b].view(1)).squeeze(0)
                latent_list.append(z_b.expand(coords_b.shape[0], -1))

            coords_all = torch.cat(coords_list, dim=0).to(device)
            occ_all = torch.cat(occ_list, dim=0).to(device)
            latent_all = torch.cat(latent_list, dim=0).to(device)

            logits = decoder(coords_all, latent_all)

            loss = bce(logits, occ_all)
            lip_cfg = cfg["model"].get("lipschitz", {})
            lip_weight = float(lip_cfg.get("loss_weight", 0.0))
            if lip_weight > 0.0:
                lip_mode = str(lip_cfg.get("loss_mode", "product"))
                loss = loss + lip_weight * decoder.get_lipschitz_loss(mode=lip_mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            batch_loss = float(loss.detach().cpu())
            epoch_loss += batch_loss
            step += 1
            if wb is not None and (step % log_every == 0):
                wb.log({"loss": batch_loss, "step": step, "epoch": epoch})

        epoch_loss /= max(1, len(loader))
        print(f"Epoch {epoch:04d} | loss={epoch_loss:.6f}")
        if wb is not None:
            wb.log({"epoch_loss": epoch_loss, "epoch": epoch})

        # Save last checkpoint each epoch
        last_ckpt = {
            "decoder": decoder.state_dict(),
            "codebook": codebook.state_dict(),
            "args": cfg,
            "epoch": epoch,
        }
        torch.save(last_ckpt, ckpt_dir / "last.pt")

        # Save best checkpoint
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(last_ckpt, ckpt_dir / "best.pt")

        if epoch % 20 == 0:
            ckpt = {
                "decoder": decoder.state_dict(),
                "codebook": codebook.state_dict(),
                "args": cfg,
                "epoch": epoch,
            }
            torch.save(ckpt, periodic_dir / f"inr_epoch_{epoch:04d}.pt")

    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
