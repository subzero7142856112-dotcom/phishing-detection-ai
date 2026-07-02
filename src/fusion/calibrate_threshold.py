"""
src/fusion/calibrate_threshold.py

Calibrate the phishing / suspicious verdict thresholds by scanning
the probability space and optimising for a target metric (F1 or recall).

Reads a fusion dataset CSV (with 'final_label') and the trained
fusion artifacts.  Saves updated thresholds back to fusion_config.json.

Usage:
    python -m src.fusion.calibrate_threshold \
        --input data/fusion/fusion_val.csv \
        --fusion_dir artifacts/fusion \
        [--target_metric f1_phishing|recall_phishing|f1_macro] \
        [--min_recall_phishing 0.85]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging_utils import configure_root_logger as setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration logic
# ---------------------------------------------------------------------------

def calibrate_thresholds(
    input_file: str,
    fusion_dir: str,
    target_metric: str = "f1_phishing",
    min_recall_phishing: float = 0.80,
    n_steps: int = 50,
) -> Dict[str, float]:
    """
    Grid-search threshold_phishing and threshold_suspicious to maximise
    *target_metric* while honouring *min_recall_phishing*.

    Returns the best thresholds dict: {"phishing": float, "suspicious": float}.
    """
    setup_logging()

    fusion_cfg_path = Path(fusion_dir) / "fusion_config.json"
    if not fusion_cfg_path.exists():
        raise FileNotFoundError(f"fusion_config.json not found in {fusion_dir}")

    cfg = json.loads(fusion_cfg_path.read_text(encoding="utf-8"))
    feature_cols = cfg["feature_cols"]
    label_encoder_rev: Dict[str, int] = cfg["label_encoder_reverse"]

    import joblib  # noqa: PLC0415
    model = joblib.load(Path(fusion_dir) / "model.pkl")

    df = _load_df(input_file)
    logger.info("Calibration dataset: %d rows", len(df))

    if "final_label" not in df.columns:
        raise ValueError("Column 'final_label' is required in the calibration dataset.")

    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0
    X = df[feature_cols].fillna(0.0).values.astype(np.float32)

    y_true_str = df["final_label"].str.lower().str.strip().values

    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Model does not support predict_proba. Calibration not possible.")

    proba = model.predict_proba(X)  # shape (n, n_classes)
    classes = list(model.classes_) if hasattr(model, "classes_") else list(range(proba.shape[1]))

    # Map class index for 'phishing'
    phishing_idx  = _find_class_idx(cfg["label_encoder"], "phishing")
    legit_idx     = _find_class_idx(cfg["label_encoder"], "legitimate")
    suspicious_idx = _find_class_idx(cfg["label_encoder"], "suspicious")

    # Build risk score: P(phishing) or composite
    if phishing_idx is not None:
        risk_scores = proba[:, int(phishing_idx)]
    else:
        # Fall back to raw max-class approach
        risk_scores = proba.max(axis=1)

    best_thresh_phishing   = 0.70
    best_thresh_suspicious = 0.40
    best_score = -1.0

    scan = np.linspace(0.01, 0.99, n_steps)

    for t_phi in scan:
        for t_sus in scan:
            if t_sus >= t_phi:
                continue
            preds = _apply_thresholds(risk_scores, t_phi, t_sus)
            score = _compute_metric(y_true_str, preds, target_metric)
            rec   = _compute_phishing_recall(y_true_str, preds)
            if rec >= min_recall_phishing and score > best_score:
                best_score             = score
                best_thresh_phishing   = float(t_phi)
                best_thresh_suspicious = float(t_sus)

    logger.info(
        "Best thresholds — phishing: %.3f  suspicious: %.3f  (%s=%.4f)",
        best_thresh_phishing, best_thresh_suspicious, target_metric, best_score,
    )

    # Persist
    cfg["thresholds"]["phishing"]   = best_thresh_phishing
    cfg["thresholds"]["suspicious"] = best_thresh_suspicious
    fusion_cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    logger.info("Updated fusion_config.json with new thresholds.")

    return {
        "phishing":   best_thresh_phishing,
        "suspicious": best_thresh_suspicious,
        "best_score": best_score,
        "target_metric": target_metric,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_thresholds(risk_scores: np.ndarray, t_phi: float, t_sus: float) -> np.ndarray:
    out = np.where(risk_scores >= t_phi, "phishing",
          np.where(risk_scores >= t_sus, "suspicious", "legitimate"))
    return out


def _compute_metric(y_true, y_pred, metric: str) -> float:
    from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: PLC0415
    labels = ["legitimate", "suspicious", "phishing"]
    try:
        if metric == "f1_phishing":
            return f1_score(y_true, y_pred, labels=["phishing"], average="macro",
                            zero_division=0)
        elif metric == "f1_macro":
            return f1_score(y_true, y_pred, labels=labels, average="macro",
                            zero_division=0)
        elif metric == "recall_phishing":
            return recall_score(y_true, y_pred, labels=["phishing"], average="macro",
                                zero_division=0)
        else:
            return f1_score(y_true, y_pred, labels=labels, average="macro",
                            zero_division=0)
    except Exception:
        return 0.0


def _compute_phishing_recall(y_true, y_pred) -> float:
    from sklearn.metrics import recall_score  # noqa: PLC0415
    try:
        return recall_score(y_true, y_pred, labels=["phishing"], average="macro",
                            zero_division=0)
    except Exception:
        return 0.0


def _find_class_idx(label_encoder: Dict[str, str], target: str) -> Optional[int]:
    for idx_str, cls_name in label_encoder.items():
        if cls_name.lower() == target.lower():
            return int(idx_str)
    return None


def _load_df(path: str) -> pd.DataFrame:
    p = Path(path)
    s = p.suffix.lower()
    if s == ".csv":
        return pd.read_csv(p, encoding="utf-8", low_memory=False)
    elif s == ".jsonl":
        return pd.read_json(p, lines=True)
    elif s == ".json":
        return pd.read_json(p)
    raise ValueError(f"Unsupported type: {s}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Calibrate fusion verdict thresholds.")
    p.add_argument("--input",       required=True, help="Labelled fusion CSV for calibration.")
    p.add_argument("--fusion_dir",  required=True, help="Fusion artifacts directory.")
    p.add_argument("--target_metric", default="f1_phishing",
                   choices=["f1_phishing", "f1_macro", "recall_phishing"])
    p.add_argument("--min_recall_phishing", type=float, default=0.80)
    p.add_argument("--n_steps",     type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = calibrate_thresholds(
        input_file=args.input,
        fusion_dir=args.fusion_dir,
        target_metric=args.target_metric,
        min_recall_phishing=args.min_recall_phishing,
        n_steps=args.n_steps,
    )
    print(json.dumps(result, indent=2))
