from __future__ import annotations

import json
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def _deep_update(base: dict, update: dict) -> dict:
    out = dict(base)
    for key, val in update.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], val)
        else:
            out[key] = val
    return out


def _read_config(path: Path) -> dict:
    if path.suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to load YAML configs.")
        return yaml.safe_load(path.read_text()) or {}
    if path.suffix == ".json":
        return json.loads(path.read_text())
    raise ValueError("Config must be .yaml/.yml or .json")


def load_config(path: str | Path | None) -> dict:
    if path is None:
        return {}
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    cfg = _read_config(cfg_path)
    includes = cfg.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for inc in includes:
        inc_path = (cfg_path.parent / inc).resolve()
        inc_cfg = load_config(inc_path)
        merged = _deep_update(merged, inc_cfg)
    if merged:
        cfg = _deep_update(merged, cfg)
    return cfg
