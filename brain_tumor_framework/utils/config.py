"""Config loading and override support."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

from utils.io import load_yaml


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    cfg = load_yaml(path)
    parent = cfg.pop("inherits", None)
    if parent:
        parent_candidate = Path(parent)
        if parent_candidate.is_absolute():
            parent_path = parent_candidate
        else:
            relative_to_current = (path.parent / parent_candidate).resolve()
            relative_to_repo = (path.parents[1] / parent_candidate).resolve()
            if relative_to_current.exists():
                parent_path = relative_to_current
            elif relative_to_repo.exists():
                parent_path = relative_to_repo
            else:
                parent_path = relative_to_current
        base = load_config(parent_path)
        cfg = deep_update(base, cfg)
    return cfg


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(config)
    for dotted_key, value in overrides.items():
        if value is None:
            continue
        keys = dotted_key.split(".")
        cursor = out
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = value
    return out
