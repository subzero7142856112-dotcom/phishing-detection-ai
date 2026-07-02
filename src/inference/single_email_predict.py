"""
src/inference/single_email_predict.py

Predict on a single email text using all available experts and
(optionally) the trained fusion layer.

Can be imported as a library or driven by scripts/predict_email.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from src.common.device import get_device
from src.common.logging_utils import configure_root_logger as setup_logging
from src.data.text_builder import build_single_text as build_email_text
from src.inference.ensemble_runner import EnsembleRunner
from src.inference.explain import generate_evidence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy-import fusion predictor to avoid hard dependency
# ---------------------------------------------------------------------------

def _load_fusion_predictor(fusion_dir: str):
    try:
        from src.fusion.fusion_predictor import FusionPredictor  # noqa: PLC0415
        return FusionPredictor.load(fusion_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load FusionPredictor from '%s': %s", fusion_dir, exc)
        return None


# ---------------------------------------------------------------------------
# Core prediction function
# ---------------------------------------------------------------------------

def predict_single(
    *,
    text: Optional[str] = None,
    subject: Optional[str] = None,
    sender: Optional[str] = None,
    sender_domain: Optional[str] = None,
    receiver: Optional[str] = None,
    urls: Optional[str] = None,
    attachment: Optional[str] = None,
    body: Optional[str] = None,
    # expert model directories
    binary_dir: Optional[str] = None,
    cyber_context_dir: Optional[str] = None,
    intent_context_dir: Optional[str] = None,
    experts_dir: Optional[str] = None,
    # optional fusion
    fusion_dir: Optional[str] = None,
    use_fusion: bool = False,
    # optional external scores (يمكن تمريرها يدوياً أو تُحسب تلقائياً)
    url_score: float = 0.0,
    sender_score: float = 0.0,
    rule_score: float = 0.0,
    blacklist_hit: float = 0.0,
    # header fields للـ auto-analysis
    reply_to: Optional[str] = None,
    return_path: Optional[str] = None,
    spf_result: Optional[str] = None,
    dkim_result: Optional[str] = None,
    dmarc_result: Optional[str] = None,
    run_analyzers: bool = True,
    # device
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the full inference pipeline on a single email.

    If *text* is provided it is used directly (assumed already formatted).
    Otherwise the individual fields are combined via build_email_text().

    Expert directories can be specified individually or via *experts_dir*
    (a directory whose sub-folders are named 'binary_phishing_risk',
    'cyber_context', 'intent_context').

    Returns the standard inference output dict.
    """
    setup_logging()

    if device is None:
        device = get_device()

    # --- Build input text ---
    if text is None:
        text = build_email_text(
            subject=subject or "",
            sender=sender or "",
            sender_domain=sender_domain or "",
            receiver=receiver or "",
            text=body or "",
            urls=urls or "",
            attachment=attachment or "",
        )

    # --- Resolve expert directories ---
    b_dir  = binary_dir
    cc_dir = cyber_context_dir
    ic_dir = intent_context_dir

    if experts_dir is not None:
        base = Path(experts_dir)
        if b_dir is None:
            b_dir = str(base / "binary_phishing_risk")
        if cc_dir is None:
            cc_dir = str(base / "cyber_context")
        if ic_dir is None:
            ic_dir = str(base / "intent_context")

    # --- Load ensemble ---
    runner = EnsembleRunner.from_dirs(
        binary_dir=b_dir if (b_dir and Path(b_dir).exists()) else None,
        cyber_context_dir=cc_dir if (cc_dir and Path(cc_dir).exists()) else None,
        intent_context_dir=ic_dir if (ic_dir and Path(ic_dir).exists()) else None,
        device=device,
    )

    # --- Run analyzers automatically if enabled ---
    if run_analyzers:
        try:
            from src.analyzers.analyzer_pipeline import run_analyzers as _run_analyzers
            auto_scores = _run_analyzers(
                body=body or "",
                subject=subject or "",
                from_addr=sender or "",
                reply_to=reply_to or "",
                return_path=return_path or "",
                spf_result=spf_result or "",
                dkim_result=dkim_result or "",
                dmarc_result=dmarc_result or "",
                urls=urls or "",
            )
            # override only if user did not pass manual scores
            if url_score == 0.0:
                url_score = auto_scores.get("url_score", 0.0)
            if sender_score == 0.0:
                sender_score = auto_scores.get("sender_score", 0.0)
            if blacklist_hit == 0.0:
                blacklist_hit = auto_scores.get("blacklist_hit", 0.0)
        except Exception as _exc:
            pass  # analyzers اختيارية — لا توقف التنبؤ

    optional_fields = {
        "url_score": url_score,
        "sender_score": sender_score,
        "rule_score": rule_score,
        "blacklist_hit": blacklist_hit,
    }

    ensemble_output = runner.predict(text, optional_fields=optional_fields)

    # --- Fusion or rule-based scoring ---
    fusion_predictor = None
    if use_fusion and fusion_dir and Path(fusion_dir).exists():
        fusion_predictor = _load_fusion_predictor(fusion_dir)

    if fusion_predictor is not None:
        fusion_result = fusion_predictor.predict(ensemble_output)
    else:
        fusion_result = _rule_based_fusion(ensemble_output)

    final_verdict     = fusion_result["final_verdict"]
    final_risk_score  = fusion_result["final_risk_score"]
    confidence        = fusion_result["confidence"]

    evidence = generate_evidence(
        ensemble_output,
        final_verdict=final_verdict,
        final_risk_score=final_risk_score,
    )

    output = {
        "final_verdict":    final_verdict,
        "final_risk_score": round(final_risk_score, 4),
        "confidence":       round(confidence, 4),
        "expert_outputs":   _format_expert_outputs(ensemble_output),
        "evidence":         evidence,
    }

    return output


# ---------------------------------------------------------------------------
# Rule-based fusion fallback (mirrors fusion_predictor logic but standalone)
# ---------------------------------------------------------------------------

def _rule_based_fusion(ensemble_output: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal rule-based fusion used when no trained fusion model is loaded."""
    binary  = ensemble_output.get("binary", {})
    cyber   = ensemble_output.get("cyber_context", {})
    intent  = ensemble_output.get("intent_context", {})
    optional = ensemble_output.get("optional", {})

    phishing_score    = float(binary.get("phishing_score", 0.0))
    cyber_score       = float(cyber.get("cyber_context_score", 0.0))
    attack_wt         = float(intent.get("attack_risk_weight", 0.0))
    legit_wt          = float(intent.get("legit_context_weight", 0.0))
    url_sc            = float(optional.get("url_score", 0.0))
    sender_sc         = float(optional.get("sender_score", 0.0))
    blacklist         = float(optional.get("blacklist_hit", 0.0))

    final_score = (
        0.45 * phishing_score
        + 0.20 * cyber_score
        + 0.20 * attack_wt
        - 0.15 * legit_wt
        + 0.10 * url_sc
        + 0.05 * sender_sc
        + 0.05 * blacklist
    )
    final_score = max(0.0, min(1.0, final_score))

    if final_score >= 0.70:
        verdict = "phishing"
    elif final_score >= 0.40:
        verdict = "suspicious"
    else:
        verdict = "legitimate"

    # Confidence: distance from nearest threshold boundary
    if final_score >= 0.70:
        confidence = (final_score - 0.70) / 0.30
    elif final_score >= 0.40:
        distance = min(final_score - 0.40, 0.70 - final_score) / 0.15
        confidence = max(0.0, 1.0 - distance)
    else:
        confidence = (0.40 - final_score) / 0.40

    confidence = max(0.0, min(1.0, confidence))

    return {
        "final_verdict":   verdict,
        "final_risk_score": final_score,
        "confidence":      confidence,
    }


# ---------------------------------------------------------------------------
# Output formatter
# ---------------------------------------------------------------------------

def _format_expert_outputs(ensemble_output: Dict[str, Any]) -> Dict[str, Any]:
    binary  = ensemble_output.get("binary", {})
    cyber   = ensemble_output.get("cyber_context", {})
    intent  = ensemble_output.get("intent_context", {})

    cyber_probs  = cyber.get("probabilities", {})
    active_labels = cyber.get("active_labels", [])

    return {
        "binary": {
            "phishing_score":   round(float(binary.get("phishing_score", 0.0)), 4),
            "legitimate_score": round(float(binary.get("legitimate_score", 0.0)), 4),
            "binary_label":     binary.get("binary_label", ""),
            "confidence":       round(float(binary.get("binary_confidence", 0.0)), 4),
        },
        "cyber_context": {
            "active_labels":  active_labels,
            "probabilities":  {k: round(float(v), 4) for k, v in cyber_probs.items()},
            "cyber_context_score": round(float(cyber.get("cyber_context_score", 0.0)), 4),
            "active_label_count":  int(cyber.get("active_label_count", 0)),
        },
        "intent_context": {
            "intent_context_label": intent.get("intent_context_label", ""),
            "intent_confidence":    round(float(intent.get("intent_confidence", 0.0)), 4),
            "attack_risk_weight":   round(float(intent.get("attack_risk_weight", 0.0)), 4),
            "legit_context_weight": round(float(intent.get("legit_context_weight", 0.0)), 4),
        },
    }


# ---------------------------------------------------------------------------
# CLI helper (called by scripts/predict_email.py)
# ---------------------------------------------------------------------------

def predict_from_file(
    email_file: str,
    experts_dir: Optional[str] = None,
    binary_dir: Optional[str] = None,
    cyber_context_dir: Optional[str] = None,
    intent_context_dir: Optional[str] = None,
    fusion_dir: Optional[str] = None,
    use_fusion: bool = False,
    device: Optional[str] = None,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load email text from *email_file* and run full inference.

    The email file may be:
    - Plain text (.txt)
    - JSON with keys like 'subject', 'body', 'sender', etc.
    """
    p = Path(email_file)
    if not p.exists():
        raise FileNotFoundError(f"Email file not found: {email_file}")

    raw = p.read_text(encoding="utf-8", errors="replace")

    # Try to parse as JSON
    body_text: Optional[str] = None
    subject = sender = sender_domain = receiver = urls = attachment = None

    if p.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
            subject       = data.get("subject")
            sender        = data.get("sender") or data.get("from")
            sender_domain = data.get("sender_domain")
            receiver      = data.get("receiver") or data.get("to")
            urls          = data.get("urls") or data.get("url")
            attachment    = data.get("attachment") or data.get("attachments")
            body_text     = data.get("body") or data.get("text") or data.get("email_body")
        except json.JSONDecodeError:
            body_text = raw
    else:
        body_text = raw

    result = predict_single(
        body=body_text,
        subject=subject,
        sender=sender,
        sender_domain=sender_domain,
        receiver=receiver,
        urls=str(urls) if urls else None,
        attachment=str(attachment) if attachment else None,
        experts_dir=experts_dir,
        binary_dir=binary_dir,
        cyber_context_dir=cyber_context_dir,
        intent_context_dir=intent_context_dir,
        fusion_dir=fusion_dir,
        use_fusion=use_fusion,
        device=device,
    )

    if output_file:
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Prediction saved to %s", output_file)

    return result
