"""
src/fusion/fusion_predictor.py

FusionPredictor — combines expert outputs into a final verdict.

Supports two modes:
    Mode A: Rule-based weighted fusion (no trained model required)
    Mode B: Trained meta-classifier (LogisticRegression / XGBoost / RF)

The mode is determined automatically:
  - If artifacts/fusion/model.pkl exists → Mode B
  - Otherwise → Mode A

Usage (library):
    from src.fusion.fusion_predictor import FusionPredictor
    fp = FusionPredictor.load("artifacts/fusion")
    result = fp.predict(ensemble_output)
    # result: {"final_verdict", "final_risk_score", "confidence"}
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default rule-based weights (Mode A)
# ---------------------------------------------------------------------------

_DEFAULT_WEIGHTS = {
    "phishing_score":    0.45,
    "cyber_context_score": 0.20,
    "attack_risk_weight": 0.20,
    "legit_context_weight": -0.15,
    "url_score":         0.10,
    "sender_score":      0.05,
    "blacklist_score":   0.05,
}

_DEFAULT_THRESHOLDS = {
    "phishing":   0.70,
    "suspicious": 0.40,
}

# Feature columns used by the meta-classifier (must match train_fusion.py)
_FEATURE_COLS = [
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


# ---------------------------------------------------------------------------
# FusionPredictor
# ---------------------------------------------------------------------------

class FusionPredictor:
    """
    Unified interface for fusion prediction (Modes A and B).

    Attributes
    ----------
    mode : str
        'rule_based' or 'meta_classifier'
    thresholds : dict
        {'phishing': float, 'suspicious': float}
    """

    def __init__(
        self,
        mode: str = "rule_based",
        model=None,
        feature_cols: Optional[List[str]] = None,
        thresholds: Optional[Dict[str, float]] = None,
        label_encoder: Optional[Dict[str, str]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.mode          = mode
        self.model         = model
        self.feature_cols  = feature_cols or _FEATURE_COLS
        self.thresholds    = thresholds or dict(_DEFAULT_THRESHOLDS)
        self.label_encoder = label_encoder or {}
        self.weights       = weights or dict(_DEFAULT_WEIGHTS)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, fusion_dir: str) -> "FusionPredictor":
        """
        Load a FusionPredictor from *fusion_dir*.

        If model.pkl and fusion_config.json exist → Mode B (meta-classifier).
        Otherwise → Mode A (rule-based) using thresholds from config if present.
        """
        base = Path(fusion_dir)
        model_path  = base / "model.pkl"
        config_path = base / "fusion_config.json"

        thresholds    = dict(_DEFAULT_THRESHOLDS)
        label_encoder = {}
        feature_cols  = list(_FEATURE_COLS)
        weights       = dict(_DEFAULT_WEIGHTS)

        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            thresholds    = cfg.get("thresholds", thresholds)
            label_encoder = cfg.get("label_encoder", label_encoder)
            feature_cols  = cfg.get("feature_cols", feature_cols)
            if "weights" in cfg:
                weights = cfg["weights"]

        if model_path.exists():
            try:
                import joblib  # noqa: PLC0415
                model = joblib.load(model_path)
                logger.info("FusionPredictor: loaded meta-classifier from %s", model_path)
                return cls(
                    mode="meta_classifier",
                    model=model,
                    feature_cols=feature_cols,
                    thresholds=thresholds,
                    label_encoder=label_encoder,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load model.pkl: %s. Falling back to rule-based.", exc)

        logger.info("FusionPredictor: using rule-based fusion (Mode A).")
        return cls(
            mode="rule_based",
            thresholds=thresholds,
            weights=weights,
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, ensemble_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict final verdict from an EnsembleRunner output dict.

        Returns
        -------
        dict with keys:
            final_verdict   : str  ('legitimate' | 'suspicious' | 'phishing')
            final_risk_score: float [0, 1]
            confidence      : float [0, 1]
        """
        if self.mode == "meta_classifier" and self.model is not None:
            return self._predict_meta(ensemble_output)
        return self._predict_rule(ensemble_output)

    def predict_batch(
        self,
        ensemble_outputs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Predict on a list of ensemble outputs."""
        return [self.predict(eo) for eo in ensemble_outputs]

    # ------------------------------------------------------------------
    # Mode A — Rule-based
    # ------------------------------------------------------------------

    def _predict_rule(self, eo: Dict[str, Any]) -> Dict[str, Any]:
        binary  = eo.get("binary", {})
        cyber   = eo.get("cyber_context", {})
        intent  = eo.get("intent_context", {})
        optional = eo.get("optional", {})

        w = self.weights
        phishing_score    = float(binary.get("phishing_score", 0.0))
        cyber_score       = float(cyber.get("cyber_context_score", 0.0))
        attack_wt         = float(intent.get("attack_risk_weight", 0.0))
        legit_wt          = float(intent.get("legit_context_weight", 0.0))
        url_sc            = float(optional.get("url_score", 0.0))
        sender_sc         = float(optional.get("sender_score", 0.0))
        blacklist         = float(optional.get("blacklist_hit", 0.0))

        raw = (
            w.get("phishing_score", 0.45)      * phishing_score
            + w.get("cyber_context_score", 0.20) * cyber_score
            + w.get("attack_risk_weight", 0.20)  * attack_wt
            + w.get("legit_context_weight", -0.15) * legit_wt
            + w.get("url_score", 0.10)           * url_sc
            + w.get("sender_score", 0.05)        * sender_sc
            + w.get("blacklist_score", 0.05)     * blacklist
        )
        final_score = float(np.clip(raw, 0.0, 1.0))
        verdict, confidence = self._score_to_verdict(final_score)
        return {
            "final_verdict":    verdict,
            "final_risk_score": round(final_score, 4),
            "confidence":       round(confidence, 4),
        }

    # ------------------------------------------------------------------
    # Mode B — Meta-classifier
    # ------------------------------------------------------------------

    def _predict_meta(self, eo: Dict[str, Any]) -> Dict[str, Any]:
        from src.fusion.build_fusion_dataset import ensemble_output_to_features  # noqa: PLC0415
        feats = ensemble_output_to_features(eo)
        X = np.array([[feats.get(c, 0.0) for c in self.feature_cols]], dtype=np.float32)

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]  # shape (n_classes,)
            classes = list(self.model.classes_) if hasattr(self.model, "classes_") else list(range(len(proba)))

            # Map class index to name via label_encoder
            idx_to_name = {int(k): v for k, v in self.label_encoder.items()}
            named_proba = {idx_to_name.get(i, str(i)): float(proba[i]) for i in range(len(proba))}

            phishing_prob = named_proba.get("phishing", 0.0)
            legit_prob    = named_proba.get("legitimate", 0.0)

            # Use phishing probability as the risk score
            final_score = float(np.clip(phishing_prob, 0.0, 1.0))
            verdict, confidence = self._score_to_verdict(final_score)
        else:
            y_pred = int(self.model.predict(X)[0])
            idx_to_name = {int(k): v for k, v in self.label_encoder.items()}
            verdict = idx_to_name.get(y_pred, "suspicious")
            final_score = {
                "phishing":   0.85,
                "suspicious": 0.55,
                "legitimate": 0.15,
            }.get(verdict, 0.55)
            confidence = 0.70

        return {
            "final_verdict":    verdict,
            "final_risk_score": round(final_score, 4),
            "confidence":       round(confidence, 4),
        }

    # ------------------------------------------------------------------
    # Threshold application
    # ------------------------------------------------------------------

    def _score_to_verdict(self, score: float):
        t_phi = self.thresholds.get("phishing",   0.70)
        t_sus = self.thresholds.get("suspicious",  0.40)

        if score >= t_phi:
            verdict    = "phishing"
            confidence = min(1.0, (score - t_phi) / max(1.0 - t_phi, 1e-6))
        elif score >= t_sus:
            verdict    = "suspicious"
            mid        = (t_phi + t_sus) / 2.0
            distance   = abs(score - mid) / max((t_phi - t_sus) / 2.0, 1e-6)
            confidence = float(np.clip(distance, 0.0, 1.0))
        else:
            verdict    = "legitimate"
            confidence = min(1.0, (t_sus - score) / max(t_sus, 1e-6))

        return verdict, float(confidence)

    def __repr__(self) -> str:
        return f"FusionPredictor(mode={self.mode!r}, thresholds={self.thresholds})"
