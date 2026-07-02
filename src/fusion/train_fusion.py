"""
src/fusion/train_fusion.py

Train a meta-classifier (Mode B) on the fusion dataset produced by
build_fusion_dataset.py.

Supported models:
  - LogisticRegression  (always available, sklearn)
  - XGBoost             (used if xgboost is installed)
  - RandomForest        (sklearn fallback)

The trained classifier is saved alongside:
  - fusion_config.json   – feature list, label encoder, thresholds
  - metrics.json         – classification report + ROC-AUC
  - label_encoder.json   – int → verdict mapping
  - model.pkl            – joblib-serialised scikit/xgb model

Usage:
    python -m src.fusion.train_fusion \
        --input data/fusion/fusion_train.csv \
        --output artifacts/fusion \
        [--model lr|xgb|rf] \
        [--cv 5]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from src.common.logging_utils import configure_root_logger as setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature columns (must match build_fusion_dataset.py)
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "binary_phishing_score", "binary_legitimate_score", "binary_confidence",
    "cyber_urgency", "cyber_fear", "cyber_authority_pressure",
    "cyber_trust_building", "cyber_generic_greeting", "cyber_call_to_action",
    "cyber_confidentiality_pressure", "cyber_credential_theft", "cyber_bec",
    "cyber_brand_impersonation", "cyber_sender_spoofing",
    "cyber_email_security_language", "cyber_active_label_count",
    "cyber_context_score",
    "intent_label_encoded", "intent_confidence",
    "attack_risk_weight", "legit_context_weight",
    "optional_url_score", "optional_sender_score",
    "optional_rule_score", "optional_blacklist_hit",
]

LABEL_COL = "final_label"

# Binary normalisation map (covers common label variants)
_BINARY_NORM = {
    "phishing": "phishing", "phish": "phishing", "malicious": "phishing",
    "scam": "phishing", "spam": "phishing",
    "legitimate": "legitimate", "legit": "legitimate",
    "benign": "legitimate", "ham": "legitimate", "safe": "legitimate",
    "suspicious": "suspicious",
}


def _normalise_label(s: str) -> str:
    s = str(s).lower().strip()
    return _BINARY_NORM.get(s, s)


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train_fusion(
    input_file: str,
    output_dir: str,
    model_type: str = "auto",
    n_splits: int = 5,
    random_state: int = 42,
    threshold_phishing: float = 0.70,
    threshold_suspicious: float = 0.40,
) -> Dict[str, Any]:
    setup_logging()

    df = _load_fusion_df(input_file)
    logger.info("Fusion dataset: %d rows, %d columns", *df.shape)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Column '{LABEL_COL}' not found in fusion dataset. "
            "Run build_fusion_dataset with a labelled input file first."
        )

    # --- Normalise labels ---
    df[LABEL_COL] = df[LABEL_COL].apply(_normalise_label)
    label_counts  = df[LABEL_COL].value_counts().to_dict()
    logger.info("Label distribution: %s", label_counts)

    # --- Feature matrix ---
    available_feats = [c for c in FEATURE_COLS if c in df.columns]
    missing_feats   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_feats:
        logger.warning("Missing feature columns (will be filled with 0): %s", missing_feats)
        for c in missing_feats:
            df[c] = 0.0

    X = df[FEATURE_COLS].fillna(0.0).values.astype(np.float32)
    y_raw = df[LABEL_COL].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    classes = le.classes_.tolist()
    logger.info("Classes: %s", classes)

    # --- Select model ---
    model = _build_model(model_type, random_state)
    logger.info("Training with model: %s", type(model).__name__)

    # --- Cross-validation ---
    if n_splits > 1 and len(np.unique(y)) > 1:
        skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, X, y, cv=skf, scoring="f1_macro")
        logger.info("CV macro-F1: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())
    else:
        cv_scores = np.array([])

    # --- Final fit ---
    model.fit(X, y)

    # --- Predictions & metrics ---
    y_pred = model.predict(X)
    report = classification_report(y, y_pred, target_names=classes, output_dict=True)

    roc_auc: Optional[float] = None
    if hasattr(model, "predict_proba") and len(classes) == 2:
        proba = model.predict_proba(X)[:, 1]
        try:
            roc_auc = float(roc_auc_score(y, proba))
        except Exception:
            pass

    metrics: Dict[str, Any] = {
        "classification_report": report,
        "cv_macro_f1_mean":  float(cv_scores.mean()) if len(cv_scores) else None,
        "cv_macro_f1_std":   float(cv_scores.std())  if len(cv_scores) else None,
        "roc_auc":           roc_auc,
        "train_samples":     int(len(y)),
        "label_distribution": label_counts,
    }

    # --- Save artifacts ---
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out / "model.pkl")
    logger.info("Model saved: %s", out / "model.pkl")

    label_enc_map = {str(i): c for i, c in enumerate(classes)}
    label_enc_rev = {c: i for i, c in enumerate(classes)}

    config = {
        "feature_cols": FEATURE_COLS,
        "classes": classes,
        "label_encoder": label_enc_map,
        "label_encoder_reverse": label_enc_rev,
        "model_type": type(model).__name__,
        "thresholds": {
            "phishing": threshold_phishing,
            "suspicious": threshold_suspicious,
        },
    }
    (out / "fusion_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    logger.info("Fusion training complete.  Artifacts saved to %s", output_dir)
    return metrics


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _build_model(model_type: str, random_state: int):
    mt = model_type.lower()
    if mt == "xgb":
        try:
            from xgboost import XGBClassifier  # noqa: PLC0415
            return XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
            )
        except ImportError:
            logger.warning("xgboost not installed; falling back to RandomForest.")
            return _rf(random_state)
    elif mt == "rf":
        return _rf(random_state)
    elif mt == "lr":
        return _lr(random_state)
    else:
        # auto: try XGB → LR
        try:
            from xgboost import XGBClassifier  # noqa: PLC0415,F401
            return _build_model("xgb", random_state)
        except ImportError:
            return _lr(random_state)


def _lr(rs):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=rs, C=1.0,
                                      solver="lbfgs", multi_class="auto")),
    ])


def _rf(rs):
    return RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=2,
        random_state=rs, n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def _load_fusion_df(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fusion dataset not found: {path}")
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
    p = argparse.ArgumentParser(description="Train fusion meta-classifier.")
    p.add_argument("--input",    required=True,   help="Fusion dataset CSV.")
    p.add_argument("--output",   required=True,   help="Output artifacts directory.")
    p.add_argument("--model",    default="auto",  choices=["auto", "lr", "xgb", "rf"],
                   help="Meta-classifier type.")
    p.add_argument("--cv",       type=int, default=5, help="Cross-validation folds.")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--threshold_phishing",  type=float, default=0.70)
    p.add_argument("--threshold_suspicious", type=float, default=0.40)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_fusion(
        input_file=args.input,
        output_dir=args.output,
        model_type=args.model,
        n_splits=args.cv,
        random_state=args.seed,
        threshold_phishing=args.threshold_phishing,
        threshold_suspicious=args.threshold_suspicious,
    )
