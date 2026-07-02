"""
artifact_manifest.py — Create and load artifact manifests for exported packages.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.common.json_utils import load_json, save_json
from src.common.logging_utils import get_logger

logger = get_logger(__name__)


def compute_file_hash(path: Path, algo: str = "sha256") -> str:
    """Compute hash of a file."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dir_hash(directory: Path, extensions: Optional[List[str]] = None) -> str:
    """Compute a combined hash of all files in a directory."""
    h = hashlib.sha256()
    files = sorted(directory.rglob("*"))
    for fp in files:
        if fp.is_file():
            if extensions is None or fp.suffix in extensions:
                rel = str(fp.relative_to(directory))
                h.update(rel.encode("utf-8"))
                with open(fp, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
    return h.hexdigest()


def create_manifest(
    expert_name: str,
    task_type: str,
    model_dir: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create an artifact manifest dict for an exported expert package."""
    manifest = {
        "expert_name": expert_name,
        "task_type": task_type,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "model_dir": str(model_dir),
        "files": {},
    }

    # Record each file and its hash
    if model_dir.exists():
        for fp in sorted(model_dir.rglob("*")):
            if fp.is_file():
                rel = str(fp.relative_to(model_dir))
                try:
                    manifest["files"][rel] = compute_file_hash(fp)
                except Exception as e:
                    logger.warning(f"Could not hash {rel}: {e}")

    if extra:
        manifest.update(extra)

    return manifest


def save_manifest(manifest: Dict[str, Any], output_path: Path) -> None:
    save_json(manifest, output_path)
    logger.info(f"Manifest saved: {output_path}")


def load_manifest(path: Path) -> Optional[Dict[str, Any]]:
    return load_json(path)


def verify_manifest(manifest: Dict[str, Any], model_dir: Path) -> List[str]:
    """
    Verify that files in the manifest match what's on disk.
    Returns list of error strings (empty = all OK).
    """
    errors = []
    for rel_path, expected_hash in manifest.get("files", {}).items():
        fp = model_dir / rel_path
        if not fp.exists():
            errors.append(f"Missing file: {rel_path}")
            continue
        actual_hash = compute_file_hash(fp)
        if actual_hash != expected_hash:
            errors.append(f"Hash mismatch: {rel_path}")
    return errors
