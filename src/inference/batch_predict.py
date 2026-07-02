"""
src/inference/batch_predict.py

Batch inference over a CSV, JSONL, or folder of TXT files.
Produces a CSV/JSONL with one prediction row per input email.

Usage (library):
    from src.inference.batch_predict import run_batch_predict
    run_batch_predict(
        input_file="data/test_emails.csv",
        experts_dir="artifacts/expert_models_collected",
        output_file="data/predictions.csv",
    )
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.device import get_device
from src.common.logging_utils import configure_root_logger as setup_logging
from src.data.text_builder import build_single_text as build_email_text
from src.inference.ensemble_runner import EnsembleRunner
from src.inference.explain import generate_evidence
from src.inference.single_email_predict import _format_expert_outputs, _rule_based_fusion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_batch_predict(
    input_file: str,
    *,
    experts_dir: Optional[str] = None,
    binary_dir: Optional[str] = None,
    cyber_context_dir: Optional[str] = None,
    intent_context_dir: Optional[str] = None,
    fusion_dir: Optional[str] = None,
    use_fusion: bool = False,
    output_file: Optional[str] = None,
    batch_size: int = 16,
    device: Optional[str] = None,
    text_col: Optional[str] = None,
    subject_col: Optional[str] = None,
    sender_col: Optional[str] = None,
    body_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run batch inference.

    Parameters
    ----------
    input_file:
        Path to CSV, JSONL, or directory of .txt files.
    experts_dir:
        Root directory containing sub-folders for each expert.
    binary_dir, cyber_context_dir, intent_context_dir:
        Alternative: specify each expert directory explicitly.
    fusion_dir:
        Path to trained fusion artifacts.  Required only if use_fusion=True.
    use_fusion:
        Whether to use the trained meta-classifier for fusion.
    output_file:
        Where to write predictions (CSV).  Defaults to input_file stem + _predictions.csv.
    batch_size:
        How many texts to send to each expert in one batch.
    device:
        'cuda', 'cpu', or None (auto-detect).
    text_col, subject_col, sender_col, body_col:
        Override column name detection for the input file.

    Returns
    -------
    pd.DataFrame with original columns plus prediction columns appended.
    """
    setup_logging()
    if device is None:
        device = get_device()

    # --- Load input ---
    df = _load_input(input_file)
    logger.info("Loaded %d rows from %s", len(df), input_file)

    # --- Build input texts ---
    texts = _build_texts(df, text_col=text_col, subject_col=subject_col,
                         sender_col=sender_col, body_col=body_col)

    # --- Load ensemble ---
    b_dir  = binary_dir
    cc_dir = cyber_context_dir
    ic_dir = intent_context_dir

    if experts_dir is not None:
        base = Path(experts_dir)
        if b_dir is None and (base / "binary_phishing_risk").exists():
            b_dir = str(base / "binary_phishing_risk")
        if cc_dir is None and (base / "cyber_context").exists():
            cc_dir = str(base / "cyber_context")
        if ic_dir is None and (base / "intent_context").exists():
            ic_dir = str(base / "intent_context")

    runner = EnsembleRunner.from_dirs(
        binary_dir=b_dir,
        cyber_context_dir=cc_dir,
        intent_context_dir=ic_dir,
        device=device,
    )

    # --- Load fusion predictor (optional) ---
    fusion_predictor = None
    if use_fusion and fusion_dir and Path(fusion_dir).exists():
        try:
            from src.fusion.fusion_predictor import FusionPredictor  # noqa: PLC0415
            fusion_predictor = FusionPredictor.load(fusion_dir)
            logger.info("Fusion predictor loaded from %s", fusion_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load FusionPredictor: %s. Falling back to rule-based.", exc)

    # --- Batch inference ---
    ensemble_outputs = runner.predict_batch(texts, batch_size=batch_size)

    # --- Build result rows ---
    records: List[Dict[str, Any]] = []
    for eo in ensemble_outputs:
        if fusion_predictor is not None:
            fusion_result = fusion_predictor.predict(eo)
        else:
            fusion_result = _rule_based_fusion(eo)

        verdict    = fusion_result["final_verdict"]
        risk_score = fusion_result["final_risk_score"]
        confidence = fusion_result["confidence"]

        evidence = generate_evidence(eo, verdict, risk_score)

        fmt = _format_expert_outputs(eo)
        row: Dict[str, Any] = {
            "final_verdict":              verdict,
            "final_risk_score":           round(risk_score, 4),
            "confidence":                 round(confidence, 4),
            "binary_phishing_score":      fmt["binary"]["phishing_score"],
            "binary_legitimate_score":    fmt["binary"]["legitimate_score"],
            "binary_label":               fmt["binary"]["binary_label"],
            "binary_confidence":          fmt["binary"]["confidence"],
            "cyber_context_score":        fmt["cyber_context"]["cyber_context_score"],
            "cyber_active_labels":        "|".join(fmt["cyber_context"]["active_labels"]),
            "cyber_active_label_count":   fmt["cyber_context"]["active_label_count"],
            "intent_label":               fmt["intent_context"]["intent_context_label"],
            "intent_confidence":          fmt["intent_context"]["intent_confidence"],
            "attack_risk_weight":         fmt["intent_context"]["attack_risk_weight"],
            "legit_context_weight":       fmt["intent_context"]["legit_context_weight"],
            "evidence_summary":           " | ".join(evidence[:3]),
        }

        # Flatten cyber probabilities as individual columns
        for label, prob in fmt["cyber_context"]["probabilities"].items():
            row[f"cyber_{label}"] = prob

        records.append(row)

    pred_df = pd.DataFrame(records)

    # --- Combine with original ---
    out_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)

    # --- Save ---
    if output_file is None:
        stem = Path(input_file).stem
        output_file = str(Path(input_file).parent / f"{stem}_predictions.csv")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Predictions saved to %s (%d rows)", output_file, len(out_df))

    return out_df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    if p.is_dir():
        rows = []
        for txt in sorted(p.glob("*.txt")):
            rows.append({"filename": txt.name, "body": txt.read_text(encoding="utf-8", errors="replace")})
        return pd.DataFrame(rows)

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p, encoding="utf-8", low_memory=False)
    elif suffix in (".json",):
        return pd.read_json(p)
    elif suffix == ".jsonl":
        return pd.read_json(p, lines=True)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    else:
        # treat as a single TXT file
        text = p.read_text(encoding="utf-8", errors="replace")
        return pd.DataFrame([{"body": text}])


_BODY_CANDIDATES    = ["body", "email_body", "text", "email_text", "message", "content", "raw_text", "clean_text"]
_SUBJECT_CANDIDATES = ["subject", "email_subject", "title"]
_SENDER_CANDIDATES  = ["sender", "from", "from_email", "sender_email"]


def _build_texts(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    subject_col: Optional[str] = None,
    sender_col: Optional[str] = None,
    body_col: Optional[str] = None,
) -> List[str]:
    cols = {c.lower().strip(): c for c in df.columns}

    def _find(candidates, override):
        if override and override in df.columns:
            return override
        for c in candidates:
            if c in cols:
                return cols[c]
        return None

    # If a single pre-built text column is provided / detected, use it directly
    if text_col and text_col in df.columns:
        return df[text_col].fillna("").astype(str).tolist()

    body_c    = _find(_BODY_CANDIDATES, body_col)
    subject_c = _find(_SUBJECT_CANDIDATES, subject_col)
    sender_c  = _find(_SENDER_CANDIDATES, sender_col)

    texts = []
    for _, row in df.iterrows():
        texts.append(
            build_email_text(
                subject=str(row[subject_c]) if subject_c and pd.notna(row.get(subject_c)) else "",
                sender=str(row[sender_c]) if sender_c and pd.notna(row.get(sender_c)) else "",
                sender_domain="",
                receiver="",
                body=str(row[body_c]) if body_c and pd.notna(row.get(body_c)) else "",
                urls="",
                attachment="",
            )
        )
    return texts
