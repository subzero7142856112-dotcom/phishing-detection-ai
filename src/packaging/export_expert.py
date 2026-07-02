"""
src/packaging/export_expert.py

Package a trained expert model directory into a portable ZIP archive.

The ZIP will contain:
  model.safetensors (or pytorch_model.bin)
  tokenizer files
  config.json
  training_config.yaml
  label_mapping.json
  thresholds.json         (multilabel only, optional)
  risk_weights.json       (intent expert, optional)
  metrics.json
  dataset_report.json     (optional)
  artifact_manifest.json
  package_hash.txt

Usage:
    python -m src.packaging.export_expert \
        --expert binary \
        --model_dir artifacts/expert_models/binary_phishing_risk \
        --output artifacts/exported_packages/binary_phishing_risk.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from src.common.logging_utils import configure_root_logger as setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Required and optional files per expert type
# ---------------------------------------------------------------------------

_REQUIRED_FILES = {
    "binary": [
        "config.json",
        "label_mapping.json",
        "metrics.json",
    ],
    "cyber_context": [
        "config.json",
        "label_mapping.json",
        "metrics.json",
    ],
    "intent_context": [
        "config.json",
        "label_mapping.json",
        "metrics.json",
    ],
}

_OPTIONAL_FILES = [
    "thresholds.json",
    "risk_weights.json",
    "training_config.yaml",
    "dataset_report.json",
    "artifact_manifest.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "added_tokens.json",
]

_MODEL_FILE_CANDIDATES = [
    "model.safetensors",
    "pytorch_model.bin",
    "pytorch_model.safetensors",
]

_TOKENIZER_FILE_PATTERNS = [
    "tokenizer*.json",
    "tokenizer*.txt",
    "vocab*.txt",
    "vocab*.json",
    "special_tokens_map.json",
    "merges.txt",
    "spiece.model",
    "added_tokens.json",
    "tokenizer_config.json",
]


# ---------------------------------------------------------------------------
# Main export function
# ---------------------------------------------------------------------------

def export_expert(
    expert: str,
    model_dir: str,
    output: str,
    overwrite: bool = False,
) -> str:
    """
    Package *model_dir* into a ZIP at *output*.

    Parameters
    ----------
    expert:
        One of 'binary', 'cyber_context', 'intent_context'.
    model_dir:
        Directory produced by training or manually assembled.
    output:
        Destination ZIP path.
    overwrite:
        If False and *output* already exists, raise an error.

    Returns
    -------
    Path to the created ZIP as a string.
    """
    setup_logging()

    expert = expert.lower().strip()
    if expert not in _REQUIRED_FILES:
        raise ValueError(f"Unknown expert type '{expert}'. Choose from: {list(_REQUIRED_FILES)}")

    src = Path(model_dir)
    if not src.exists():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")

    out_path = Path(output)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {output}. Use --overwrite to replace."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Validate required files ---
    required = _REQUIRED_FILES[expert]
    missing  = [f for f in required if not (src / f).exists()]
    if missing:
        logger.warning(
            "Required files missing from model_dir (they will be absent in the package): %s",
            missing,
        )

    # --- Collect files to include ---
    files_to_add: List[Path] = []

    # Model weights (at least one must exist)
    model_found = False
    for candidate in _MODEL_FILE_CANDIDATES:
        p = src / candidate
        if p.exists():
            files_to_add.append(p)
            model_found = True
    if not model_found:
        logger.warning("No model weight file found in %s. Package may not be loadable.", model_dir)

    # All JSON/YAML/TXT config files
    for pat in ["*.json", "*.yaml", "*.yml", "*.txt"]:
        for p in sorted(src.glob(pat)):
            if p not in files_to_add:
                files_to_add.append(p)

    # Tokenizer file patterns
    for pat in _TOKENIZER_FILE_PATTERNS:
        for p in sorted(src.glob(pat)):
            if p not in files_to_add:
                files_to_add.append(p)

    # Deduplicate while preserving order
    seen = set()
    unique_files: List[Path] = []
    for f in files_to_add:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)

    # --- Build manifest ---
    manifest = _build_manifest(expert, src, unique_files)
    manifest_json = json.dumps(manifest, indent=2)

    # --- Compute package hash ---
    sha256 = _compute_package_hash(unique_files)

    # --- Write ZIP ---
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in unique_files:
            arcname = f.name
            zf.write(f, arcname=arcname)
            logger.debug("Added: %s", arcname)

        # Write manifest (may not exist on disk yet)
        zf.writestr("artifact_manifest.json", manifest_json)
        zf.writestr("package_hash.txt", sha256 + "\n")

    logger.info("Exported %s expert to %s (%d files, hash=%s…)",
                expert, output, len(unique_files) + 2, sha256[:12])
    return str(out_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_manifest(expert: str, src: Path, files: List[Path]) -> dict:
    return {
        "expert_type":      expert,
        "model_dir":        str(src),
        "exported_at":      datetime.now(timezone.utc).isoformat(),
        "files":            [f.name for f in files] + ["artifact_manifest.json", "package_hash.txt"],
        "required_present": {
            f: (src / f).exists() for f in _REQUIRED_FILES[expert]
        },
    }


def _compute_package_hash(files: List[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):  # sort for determinism
        try:
            h.update(f.name.encode())
            h.update(f.read_bytes())
        except Exception:
            pass
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Export a trained expert model to a ZIP package.")
    p.add_argument("--expert",     required=True,
                   choices=["binary", "cyber_context", "intent_context"],
                   help="Expert type.")
    p.add_argument("--model_dir",  required=True, help="Trained model directory.")
    p.add_argument("--output",     required=True, help="Output ZIP path.")
    p.add_argument("--overwrite",  action="store_true", help="Overwrite existing ZIP.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    export_expert(
        expert=args.expert,
        model_dir=args.model_dir,
        output=args.output,
        overwrite=args.overwrite,
    )
