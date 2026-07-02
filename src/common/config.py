"""
config.py — YAML config loading and merging.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from src.common.paths import project_root, resolve_path


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_expert_config(config_path: str) -> Dict[str, Any]:
    """
    Load an expert config YAML.
    Merges base_model.yaml defaults into the expert config
    for any keys not explicitly set.
    """
    expert_cfg = load_yaml(config_path)

    # Try to merge base_model defaults
    base_cfg_path = project_root() / "configs" / "base_model.yaml"
    if base_cfg_path.exists():
        base_cfg = load_yaml(base_cfg_path)
        # Only fill in missing top-level training keys from base defaults
        training_defaults = base_cfg.get("training_defaults", {})
        if "training" in expert_cfg:
            for k, v in training_defaults.items():
                if k not in expert_cfg["training"]:
                    expert_cfg["training"][k] = v

    return expert_cfg


def get(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """
    Safe nested key getter.
    Example: get(cfg, "training", "learning_rate", default=2e-5)
    """
    for key in keys:
        if not isinstance(cfg, dict):
            return default
        cfg = cfg.get(key, None)
        if cfg is None:
            return default
    return cfg


def dump_yaml(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dict to a YAML file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
