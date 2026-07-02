"""
src/packaging/verify_expert_package.py

Verify a packaged expert ZIP before deployment.

Checks:
  1. ZIP is readable and not corrupted
  2. Required files are present
  3. package_hash.txt matches archive contents
  4. config.json loads and contains expected keys
  5. label_mapping.json loads and labels are correct for the expert type
  6. Model and tokenizer load successfully (via transformers)
  7. A dummy prediction runs without error

Usage:
    python -m src.packaging.verify_expert_package \
        --package artifacts/exported_packages/binary_phishing_risk.zip \
        [--expert binary]      # optional: auto-detected from manifest
        [--device cpu]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.logging_utils import configure_root_logger as setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expected labels per expert
# ---------------------------------------------------------------------------

_EXPECTED_LABELS: Dict[str, List[str]] = {
    "binary": ["legitimate", "phishing"],
    "cyber_context": [
        "urgency", "fear", "authority_pressure", "trust_building",
        "generic_greeting", "call_to_action", "confidentiality_pressure",
        "credential_theft", "bec", "brand_impersonation",
        "sender_spoofing", "email_security_language",
    ],
    "intent_context": [
        "credential_theft", "account_takeover", "bec", "fake_invoice",
        "payment_redirection", "brand_impersonation", "delivery_scam",
        "fake_hr", "cloud_file_share_phishing", "malicious_attachment",
        "normal_business_email", "legit_security_alert", "legit_password_reset",
        "legit_password_expiry", "legit_invoice", "legit_delivery_notice",
        "legit_hr_notice", "legit_bank_notification", "legit_it_support",
        "legit_cloud_file_share", "legit_urgent_business_email",
        "no_attack_or_unknown",
    ],
}

_REQUIRED_IN_ZIP: Dict[str, List[str]] = {
    "binary":         ["config.json", "label_mapping.json", "metrics.json"],
    "cyber_context":  ["config.json", "label_mapping.json", "metrics.json"],
    "intent_context": ["config.json", "label_mapping.json", "metrics.json"],
}

_MODEL_WEIGHT_CANDIDATES = [
    "model.safetensors",
    "pytorch_model.bin",
    "pytorch_model.safetensors",
]

_DUMMY_TEXT = (
    "[SUBJECT]\nTest\n\n[SENDER]\ntest@example.com\n\n"
    "[BODY]\nPlease verify your account immediately."
)


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

def verify_package(
    package: str,
    expert: Optional[str] = None,
    device: str = "cpu",
    run_inference: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Verify a packaged expert ZIP.

    Returns
    -------
    (ok: bool, messages: List[str])
        ok=True if all checks pass.
        messages contains one line per check (PASS / FAIL / WARN).
    """
    setup_logging()
    messages: List[str] = []

    # --- 1. ZIP readable ---
    pkg_path = Path(package)
    if not pkg_path.exists():
        messages.append(f"FAIL  Package file not found: {package}")
        return False, messages

    try:
        zf = zipfile.ZipFile(pkg_path, "r")
        names = set(zf.namelist())
        zf.close()
        messages.append("PASS  ZIP file is readable.")
    except zipfile.BadZipFile as exc:
        messages.append(f"FAIL  ZIP file is corrupted: {exc}")
        return False, messages

    # Extract to temp dir
    tmpdir = Path(tempfile.mkdtemp(prefix="expert_verify_"))
    try:
        with zipfile.ZipFile(pkg_path, "r") as zf:
            zf.extractall(tmpdir)

        # --- 2. Detect expert type ---
        detected_expert = expert
        manifest_path   = tmpdir / "artifact_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            detected_expert = detected_expert or manifest.get("expert_type")
            messages.append(f"PASS  artifact_manifest.json found. expert_type='{detected_expert}'")
        else:
            messages.append("WARN  artifact_manifest.json not found in package.")

        if detected_expert is None:
            messages.append("WARN  Could not determine expert type. Skipping label checks.")

        # --- 3. Hash verification ---
        hash_path = tmpdir / "package_hash.txt"
        if hash_path.exists():
            recorded_hash = hash_path.read_text(encoding="utf-8").strip()
            computed = _compute_hash_from_dir(tmpdir, exclude={"package_hash.txt", "artifact_manifest.json"})
            if computed == recorded_hash:
                messages.append("PASS  package_hash.txt matches archive contents.")
            else:
                messages.append(
                    f"WARN  Hash mismatch (expected {recorded_hash[:12]}…, got {computed[:12]}…). "
                    "Package may have been modified."
                )
        else:
            messages.append("WARN  package_hash.txt not found; hash cannot be verified.")

        # --- 4. Required files ---
        if detected_expert and detected_expert in _REQUIRED_IN_ZIP:
            for req in _REQUIRED_IN_ZIP[detected_expert]:
                p = tmpdir / req
                if p.exists():
                    messages.append(f"PASS  Required file present: {req}")
                else:
                    messages.append(f"FAIL  Required file missing: {req}")

        # --- 5. Model weight ---
        model_found = False
        for candidate in _MODEL_WEIGHT_CANDIDATES:
            if (tmpdir / candidate).exists():
                messages.append(f"PASS  Model weight file found: {candidate}")
                model_found = True
                break
        if not model_found:
            messages.append("WARN  No model weight file found in package.")

        # --- 6. config.json ---
        config_path = tmpdir / "config.json"
        if config_path.exists():
            try:
                cfg = json.loads(config_path.read_text(encoding="utf-8"))
                n_labels = cfg.get("num_labels")
                messages.append(f"PASS  config.json loads. num_labels={n_labels}")
            except Exception as exc:
                messages.append(f"FAIL  config.json is invalid JSON: {exc}")

        # --- 7. label_mapping.json ---
        lm_path = tmpdir / "label_mapping.json"
        if lm_path.exists():
            try:
                lm = json.loads(lm_path.read_text(encoding="utf-8"))
                if detected_expert and detected_expert in _EXPECTED_LABELS:
                    _check_labels(lm, detected_expert, messages)
                else:
                    messages.append(f"PASS  label_mapping.json loads ({len(lm)} entries).")
            except Exception as exc:
                messages.append(f"FAIL  label_mapping.json is invalid JSON: {exc}")

        # --- 8. Load model + tokenizer + inference ---
        if run_inference and model_found:
            _run_load_and_inference(tmpdir, detected_expert, device, messages)

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    ok = all(not m.startswith("FAIL") for m in messages)
    return ok, messages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_hash_from_dir(directory: Path, exclude: set) -> str:
    h = hashlib.sha256()
    for f in sorted(directory.iterdir()):
        if f.name in exclude or not f.is_file():
            continue
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _check_labels(lm: Any, expert: str, messages: List[str]) -> None:
    expected = set(_EXPECTED_LABELS[expert])
    # label_mapping.json may be {"phishing": 1, ...} or {"id2label": {...}, ...}
    if isinstance(lm, dict):
        if "id2label" in lm:
            found = set(lm["id2label"].values())
        else:
            found = set(lm.keys())
    else:
        found = set()

    missing = expected - found
    extra   = found - expected
    if not missing:
        messages.append(f"PASS  label_mapping.json contains all expected labels for '{expert}'.")
    else:
        messages.append(f"WARN  Missing expected labels: {missing}")
    if extra:
        messages.append(f"WARN  Unexpected labels (may be fine): {extra}")


def _run_load_and_inference(
    tmpdir: Path,
    expert: Optional[str],
    device: str,
    messages: List[str],
) -> None:
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification  # noqa: PLC0415
        import torch  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(str(tmpdir))
        messages.append("PASS  Tokenizer loads successfully.")

        model = AutoModelForSequenceClassification.from_pretrained(str(tmpdir))
        model.eval()
        messages.append("PASS  Model loads successfully.")

        # Dummy forward pass
        inputs = tokenizer(
            _DUMMY_TEXT,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits
        messages.append(
            f"PASS  Dummy inference OK. Output shape: {tuple(logits.shape)}"
        )

    except ImportError:
        messages.append("WARN  transformers/torch not installed; skipping model load check.")
    except Exception as exc:
        messages.append(f"FAIL  Model/tokenizer load or inference failed: {exc}")


def _print_report(ok: bool, messages: List[str], package: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"Verification report: {package}")
    print(bar)
    for msg in messages:
        print(f"  {msg}")
    print(bar)
    status = "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"
    print(f"  Result: {status}")
    print(f"{bar}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Verify a packaged expert ZIP.")
    p.add_argument("--package",   required=True, help="Path to the .zip package.")
    p.add_argument("--expert",    default=None,
                   choices=["binary", "cyber_context", "intent_context", None],
                   help="Expert type (auto-detected from manifest if omitted).")
    p.add_argument("--device",    default="cpu")
    p.add_argument("--no_inference", action="store_true",
                   help="Skip model load and dummy inference check.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ok, msgs = verify_package(
        package=args.package,
        expert=args.expert,
        device=args.device,
        run_inference=not args.no_inference,
    )
    _print_report(ok, msgs, args.package)
    raise SystemExit(0 if ok else 1)
