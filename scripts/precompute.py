#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shape_prior_weakseg.config import load_config
from shape_prior_weakseg.precompute import run_precompute_ctc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--artifact", default="patch_cache", choices=["volumes", "patch_index", "patch_cache", "all"])
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    pre_cfg = cfg.get("precompute", {})
    if not pre_cfg:
        raise ValueError("precompute settings must be defined in the dataset config")

    name = str(data_cfg.get("name", "ctc_weak")).lower()
    if name in {"ctc", "ctc_weak"}:
        run_precompute_ctc(data_cfg, pre_cfg, artifact=args.artifact, force=bool(args.force))
        return

    raise ValueError(f"Unsupported dataset name for precompute: {name}")


if __name__ == "__main__":
    main()
