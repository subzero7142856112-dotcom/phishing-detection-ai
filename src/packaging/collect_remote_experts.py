"""
src/packaging/collect_remote_experts.py

Collect exported expert ZIP packages from multiple training machines into
a single local directory ready for inference and fusion.

Each ZIP is:
  1. Verified (via verify_expert_package)
  2. Extracted into  <output>/<expert_type>/

Usage:
    python -m src.packaging.collect_remote_experts \
        --packages binary_phishing_risk.zip cyber_context.zip intent_context.zip \
        --output artifacts/expert_models_collected \
        [--skip_verify]
        [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.common.logging_utils import configure_root_logger as setup_logging
from src.packaging.verify_expert_package import verify_package

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expert type detection heuristic
# ---------------------------------------------------------------------------

_TYPE_HINTS: Dict[str, str] = {
    "binary": "binary",
    "binary_phishing": "binary",
    "binary_phishing_risk": "binary",
    "cyber": "cyber_context",
    "cyber_context": "cyber_context",
    "cybersecurity": "cyber_context",
    "intent": "intent_context",
    "intent_context": "intent_context",
    "intent_context_expert": "intent_context",
}

_OUTPUT_DIRS: Dict[str, str] = {
    "binary":         "binary_phishing_risk",
    "cyber_context":  "cyber_context",
    "intent_context": "intent_context",
}


def _detect_expert_type(zip_path: Path) -> Optional[str]:
    """Try to detect expert type from the ZIP's manifest, then from the filename."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            if "artifact_manifest.json" in zf.namelist():
                manifest = json.loads(zf.read("artifact_manifest.json").decode("utf-8"))
                t = manifest.get("expert_type", "").lower().strip()
                if t in _OUTPUT_DIRS:
                    return t
    except Exception:
        pass

    # Fallback: filename heuristic
    stem = zip_path.stem.lower().replace("-", "_")
    for hint, etype in _TYPE_HINTS.items():
        if hint in stem:
            return etype

    return None


# ---------------------------------------------------------------------------
# Main collector
# ---------------------------------------------------------------------------

def collect_remote_experts(
    packages: List[str],
    output_dir: str,
    skip_verify: bool = False,
    overwrite: bool = False,
    device: str = "cpu",
) -> Dict[str, str]:
    """
    Verify and extract expert packages into *output_dir*.

    Parameters
    ----------
    packages:
        List of ZIP file paths (one per expert).
    output_dir:
        Root output directory.  Experts land in sub-folders named after their type.
    skip_verify:
        Skip the verification step (not recommended for untrusted packages).
    overwrite:
        If True, overwrite existing expert directories.

    Returns
    -------
    Dict mapping expert_type → extraction_path for successfully collected experts.
    """
    setup_logging()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    collected: Dict[str, str] = {}

    for pkg_str in packages:
        pkg = Path(pkg_str)
        if not pkg.exists():
            logger.error("Package not found: %s — skipping.", pkg_str)
            continue

        # --- Detect type ---
        etype = _detect_expert_type(pkg)
        if etype is None:
            logger.warning(
                "Cannot determine expert type for '%s'. "
                "Use --expert to force, or ensure artifact_manifest.json is present.",
                pkg_str,
            )
            continue

        subdirname = _OUTPUT_DIRS[etype]
        dest       = out / subdirname

        # --- Check overwrite ---
        if dest.exists():
            if not overwrite:
                logger.warning(
                    "Destination already exists: %s. Use --overwrite to replace. Skipping.",
                    dest,
                )
                collected[etype] = str(dest)
                continue
            shutil.rmtree(dest)
            logger.info("Removed existing directory: %s", dest)

        # --- Verify ---
        if not skip_verify:
            logger.info("Verifying package: %s …", pkg_str)
            ok, msgs = verify_package(
                package=str(pkg),
                expert=etype,
                device=device,
                run_inference=False,   # fast verify: skip heavy model load
            )
            for msg in msgs:
                logger.debug("  %s", msg)
            fails = [m for m in msgs if m.startswith("FAIL")]
            if fails:
                logger.error(
                    "Package verification FAILED for %s:\n  %s",
                    pkg_str,
                    "\n  ".join(fails),
                )
                logger.error("Skipping this package.")
                continue
            logger.info("Package verification PASSED for %s.", pkg_str)
        else:
            logger.warning("Skipping verification for %s (--skip_verify).", pkg_str)

        # --- Extract ---
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pkg, "r") as zf:
            zf.extractall(dest)
        logger.info("Extracted %s → %s", pkg_str, dest)

        collected[etype] = str(dest)

    # --- Summary ---
    logger.info("Collection complete. Collected experts: %s", list(collected.keys()))
    missing = [t for t in _OUTPUT_DIRS if t not in collected]
    if missing:
        logger.warning("Missing experts (will be absent during inference): %s", missing)

    # --- Write collection manifest ---
    manifest = {
        "output_dir":   str(out),
        "collected":    collected,
        "missing":      missing,
    }
    (out / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return collected


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Collect and extract remote expert packages.")
    p.add_argument("--packages",  nargs="+", required=True,
                   help="Space-separated list of ZIP paths.")
    p.add_argument("--output",    required=True,
                   help="Root output directory for extracted experts.")
    p.add_argument("--skip_verify", action="store_true",
                   help="Skip verification step.")
    p.add_argument("--overwrite",   action="store_true",
                   help="Overwrite existing expert directories.")
    p.add_argument("--device",    default="cpu",
                   help="Device for inference check during verification.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = collect_remote_experts(
        packages=args.packages,
        output_dir=args.output,
        skip_verify=args.skip_verify,
        overwrite=args.overwrite,
        device=args.device,
    )
    print(json.dumps(result, indent=2))
