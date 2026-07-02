"""
paths.py — Path resolution helpers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def project_root() -> Path:
    """Return the root directory of the project (two levels above src/)."""
    return Path(__file__).resolve().parent.parent.parent


def resolve_path(path_str: str, base: Optional[Path] = None) -> Path:
    """
    Resolve a path string relative to base (default: project root).
    If path_str is absolute, return it as-is.
    """
    p = Path(path_str)
    if p.is_absolute():
        return p
    base = base or project_root()
    return base / p


def ensure_dir(path: Path) -> Path:
    """Create directory and all parents if they don't exist. Return path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_stem(name: str) -> str:
    """Convert a name to a filesystem-safe stem (no spaces, no special chars)."""
    import re
    name = name.strip().lower()
    name = re.sub(r"[^\w\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name
