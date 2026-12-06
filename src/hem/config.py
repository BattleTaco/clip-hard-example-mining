"""Config loading. One YAML file drives every stage."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def artifacts_dir(cfg: dict) -> Path:
    p = Path(cfg["paths"]["artifacts"])
    p.mkdir(parents=True, exist_ok=True)
    return p
