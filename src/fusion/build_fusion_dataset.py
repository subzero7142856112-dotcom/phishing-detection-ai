"""
src/fusion/build_fusion_dataset.py

Run all 3 expert models on a labelled validation CSV and produce a
fusion-training dataset where each row contains:
  - all expert output features (flattened)
  - the final_label (ground truth, if present)
  - optional external scores (url_score, sender_score, etc.)

Usage:
    python -m src.fusion.build_fusion_dataset \
        --input data/validation/final_validation.csv \
        --experts_dir artifacts/expert_models_collected \
        --output data/fusion/fusion_train.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.device import get_device
from src.common.logging_utils import configure_root_logger as setup_logging
from src.data.text_builder import build_single_text as build_email_text
from src.inference.ensemble_runner import EnsembleRunner

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature extraction from ensemble output
# ---------------------------------------------------------------------------

CYBER_LABELS = [
    "urgency", "fear", "authority_pressure", "trust_building",
    "generic_greeting", "call_to_action", "confidentiality_pressure",
    "credential_theft", "bec", "brand_impersonation",
    "sender_spoofing", "email_security_language",
]

INTENT_LABELS = [
    "credential_theft", "account_takeover", "bec", "fake_invoice",
    "payment_redirection", "brand_impersonation", "delivery_scam",
    "fake_hr", "cloud_file_share_phishing", "malicious_attachment",
    "normal_business_email", "legit_security_alert", "legit_password_reset",
    "legit_password_expiry", "legit_invoice", "legit_delivery_notice",
    "legit_hr_notice", "legit_bank_notification", "legit_it_support",
    "legit_cloud_file_share", "legit_urgent_business_email",
    "no_attack_or_unknown",
]


def ensemble_output_to_features(eo: Dict[str, Any]) -> Dict[str, float]:
    """Flatten one EnsembleRunner.predict() output into a numeric feature dict."""
    binary  = eo.get("binary", {})
    cyber   = eo.get("cyber_context", {})
    intent  = eo.get("intent_context", {})
    optional = eo.get("optional", {})

    feats: Dict[str, float] = {}

    # --- Binary ---
    feats["binary_phishing_score"]   = float(binary.get("phishing_score", 0.0))
    feats["binary_legitimate_score"] = float(binary.get("legitimate_score", 0.0))
    feats["binary_confidence"]       = float(binary.get("binary_confidence", 0.0))

    # --- Cyber context ---
    cyber_probs = cyber.get("probabilities", {})
    for label in CYBER_LABELS:
        feats[f"cyber_{label}"] = float(cyber_probs.get(label, 0.0))
    feats["cyber_active_label_count"] = float(cyber.get("active_label_count", 0))
    feats["cyber_context_score"]      = float(cyber.get("cyber_context_score", 0.0))

    # --- Intent context ---
    intent_label = intent.get("intent_context_label", "no_attack_or_unknown")
    label_index  = INTENT_LABELS.index(intent_label) if intent_label in INTENT_LABELS else len(INTENT_LABELS) - 1
    feats["intent_label_encoded"] = float(label_index)
    feats["intent_confidence"]    = float(intent.get("intent_confidence", 0.0))
    feats["attack_risk_weight"]   = float(intent.get("attack_risk_weight", 0.0))
    feats["legit_context_weight"] = float(intent.get("legit_context_weight", 0.0))

    # --- Optional ---
    feats["optional_url_score"]     = float(optional.get("url_score", 0.0))
    feats["optional_sender_score"]  = float(optional.get("sender_score", 0.0))
    feats["optional_rule_score"]    = float(optional.get("rule_score", 0.0))
    feats["optional_blacklist_hit"] = float(optional.get("blacklist_hit", 0.0))

    return feats


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_fusion_dataset(
    input_file: str,
    experts_dir: str,
    output_file: str,
    *,
    binary_dir: Optional[str] = None,
    cyber_context_dir: Optional[str] = None,
    intent_context_dir: Optional[str] = None,
    label_col: Optional[str] = None,
    text_col: Optional[str] = None,
    body_col: Optional[str] = None,
    subject_col: Optional[str] = None,
    sender_col: Optional[str] = None,
    batch_size: int = 16,
    device: Optional[str] = None,
) -> pd.DataFrame:
    setup_logging()
    if device is None:
        device = get_device()

    # --- Load input ---
    df = _load_df(input_file)
    logger.info("Loaded %d rows from %s", len(df), input_file)

    # --- Resolve expert dirs ---
    base = Path(experts_dir)
    b_dir  = binary_dir  or str(base / "binary_phishing_risk")
    cc_dir = cyber_context_dir or str(base / "cyber_context")
    ic_dir = intent_context_dir or str(base / "intent_context")

    runner = EnsembleRunner.from_dirs(
        binary_dir=b_dir if Path(b_dir).exists() else None,
        cyber_context_dir=cc_dir if Path(cc_dir).exists() else None,
        intent_context_dir=ic_dir if Path(ic_dir).exists() else None,
        device=device,
    )
    logger.info("Loaded experts: %s", runner.loaded_experts())

    # --- Build texts ---
    texts = _build_texts(df, text_col=text_col, subject_col=subject_col,
                         sender_col=sender_col, body_col=body_col)

    # --- Batch inference ---
    logger.info("Running ensemble inference (batch_size=%d)…", batch_size)
    ensemble_outputs = runner.predict_batch(texts, batch_size=batch_size)

    # --- Build feature rows ---
    feature_rows: List[Dict[str, Any]] = []
    for eo in ensemble_outputs:
        feats = ensemble_output_to_features(eo)
        # Also store string intent label for readability
        feats["intent_label"] = eo.get("intent_context", {}).get("intent_context_label", "")
        feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)

    # --- Attach ground-truth label if available ---
    label_series = _find_label_col(df, label_col)
    if label_series is not None:
        feat_df.insert(0, "final_label", label_series.reset_index(drop=True))
        logger.info("Ground-truth label column attached.")
    else:
        logger.warning("No ground-truth label column found; 'final_label' will be absent.")

    # --- Save ---
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Fusion dataset saved to %s (%d rows, %d cols)", output_file, len(feat_df), len(feat_df.columns))

    return feat_df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_df(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    s = p.suffix.lower()
    if s == ".csv":
        return pd.read_csv(p, encoding="utf-8", low_memory=False)
    elif s == ".jsonl":
        return pd.read_json(p, lines=True)
    elif s == ".json":
        return pd.read_json(p)
    elif s in (".xlsx", ".xls"):
        return pd.read_excel(p)
    raise ValueError(f"Unsupported file type: {s}")


_LABEL_CANDIDATES = [
    "label", "labels", "final_label", "target", "class", "category",
    "verdict", "classification", "is_phishing", "phishing", "ground_truth",
]
_BODY_CANDIDATES    = ["body", "email_body", "text", "email_text", "message", "content", "raw_text", "clean_text"]
_SUBJECT_CANDIDATES = ["subject", "email_subject", "title"]
_SENDER_CANDIDATES  = ["sender", "from", "from_email", "sender_email"]


def _find_label_col(df: pd.DataFrame, override: Optional[str]):
    if override and override in df.columns:
        return df[override]
    cols_lower = {c.lower().strip().replace(" ", "_"): c for c in df.columns}
    for cand in _LABEL_CANDIDATES:
        if cand in cols_lower:
            return df[cols_lower[cand]]
    return None


def _build_texts(df, text_col=None, subject_col=None, sender_col=None, body_col=None):
    cols_lower = {c.lower().strip().replace(" ", "_"): c for c in df.columns}

    def _find(candidates, override):
        if override and override in df.columns:
            return override
        for c in candidates:
            if c in cols_lower:
                return cols_lower[c]
        return None

    body_c    = _find(_BODY_CANDIDATES, body_col)
    subject_c = _find(_SUBJECT_CANDIDATES, subject_col)
    sender_c  = _find(_SENDER_CANDIDATES, sender_col)

    if text_col and text_col in df.columns:
        return df[text_col].fillna("").astype(str).tolist()

    texts = []
    for _, row in df.iterrows():
        texts.append(
            build_email_text(
                subject=str(row[subject_c]) if subject_c and pd.notna(row.get(subject_c)) else "",
                sender=str(row[sender_c]) if sender_c and pd.notna(row.get(sender_c)) else "",
                sender_domain="",
                receiver="",
                text=str(row[body_c]) if body_c and pd.notna(row.get(body_c)) else "",
                urls="",
                attachment="",
            )
        )
    return texts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Build fusion training dataset from expert outputs.")
    p.add_argument("--input",       required=True, help="Labelled validation CSV/JSONL.")
    p.add_argument("--experts_dir", required=True, help="Directory with sub-folders per expert.")
    p.add_argument("--output",      required=True, help="Output CSV path.")
    p.add_argument("--label_col",   default=None,  help="Override label column name.")
    p.add_argument("--text_col",    default=None,  help="Pre-built text column (skips text_builder).")
    p.add_argument("--body_col",    default=None,  help="Body column name override.")
    p.add_argument("--subject_col", default=None,  help="Subject column name override.")
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--device",      default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_fusion_dataset(
        input_file=args.input,
        experts_dir=args.experts_dir,
        output_file=args.output,
        label_col=args.label_col,
        text_col=args.text_col,
        body_col=args.body_col,
        subject_col=args.subject_col,
        batch_size=args.batch_size,
        device=args.device,
    )
