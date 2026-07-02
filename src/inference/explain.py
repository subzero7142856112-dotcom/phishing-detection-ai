"""
src/inference/explain.py

Deterministic, rule-based explanation generator.
Produces a list of human-readable evidence strings from expert outputs.

No external LLM is used.  All logic is threshold-driven.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Default thresholds for explanation triggers
# ---------------------------------------------------------------------------

_CYBER_THRESHOLD = 0.60   # minimum probability to mention a cyber label
_BINARY_HIGH     = 0.75   # binary phishing score → "high phishing score"
_BINARY_MED      = 0.45   # binary phishing score → "moderate phishing score"
_INTENT_CONF     = 0.50   # minimum intent confidence to mention
_LEGIT_HIGH      = 0.65   # legit_context_weight → reduces risk
_ATTACK_HIGH     = 0.70   # attack_risk_weight → increases risk


# ---------------------------------------------------------------------------
# Label-specific evidence phrases
# ---------------------------------------------------------------------------

_CYBER_PHRASES: Dict[str, str] = {
    "urgency":                "The message applies urgency pressure to provoke hasty action.",
    "fear":                   "The message uses fear or threat tactics.",
    "authority_pressure":     "The message leverages authority to compel compliance.",
    "trust_building":         "The message employs trust-building or legitimacy signals.",
    "generic_greeting":       "The message uses a generic greeting, a common phishing indicator.",
    "call_to_action":         "The message contains a strong call to action (e.g. click, verify, update).",
    "confidentiality_pressure": "The message pressures the recipient to keep information confidential.",
    "credential_theft":       "The message contains credential-theft indicators (login/password requests).",
    "bec":                    "The message shows business email compromise (BEC) characteristics.",
    "brand_impersonation":    "The message impersonates a known brand or service.",
    "sender_spoofing":        "Sender spoofing or display-name mismatch indicators were detected.",
    "email_security_language": "The message uses security-themed language (account alerts, password resets).",
}

_INTENT_PHRASES: Dict[str, str] = {
    "credential_theft":          "The message intent is classified as credential theft.",
    "account_takeover":          "The message intent is classified as account takeover.",
    "bec":                       "The message resembles a business email compromise attempt.",
    "fake_invoice":              "The message resembles a fake-invoice scam.",
    "payment_redirection":       "The message attempts to redirect a payment.",
    "brand_impersonation":       "The message intent is brand impersonation.",
    "delivery_scam":             "The message resembles a delivery-notification scam.",
    "fake_hr":                   "The message resembles a fake HR communication.",
    "cloud_file_share_phishing": "The message is consistent with cloud file-share phishing.",
    "malicious_attachment":      "The message is consistent with a malicious-attachment campaign.",
    "normal_business_email":     "The message context resembles a normal business communication.",
    "legit_security_alert":      "The message context resembles a legitimate security alert.",
    "legit_password_reset":      "The message context resembles a legitimate password-reset notice.",
    "legit_password_expiry":     "The message context resembles a legitimate password-expiry notice.",
    "legit_invoice":             "The message context resembles a legitimate invoice.",
    "legit_delivery_notice":     "The message context resembles a legitimate delivery notice.",
    "legit_hr_notice":           "The message context resembles a legitimate HR notice.",
    "legit_bank_notification":   "The message context resembles a legitimate bank notification.",
    "legit_it_support":          "The message context resembles a legitimate IT-support communication.",
    "legit_cloud_file_share":    "The message context resembles a legitimate cloud file-share notification.",
    "legit_urgent_business_email": "The message context resembles a legitimate urgent business communication.",
    "no_attack_or_unknown":      "No specific attack intent or legitimate context was clearly identified.",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_evidence(
    ensemble_output: Dict[str, Any],
    final_verdict: str,
    final_risk_score: float,
    cyber_threshold: float = _CYBER_THRESHOLD,
    intent_conf_threshold: float = _INTENT_CONF,
) -> List[str]:
    """
    Produce a list of evidence strings from raw ensemble output.

    Parameters
    ----------
    ensemble_output:
        Dict returned by EnsembleRunner.predict(), containing keys:
        'binary', 'cyber_context', 'intent_context', 'optional'.
    final_verdict:
        One of 'legitimate', 'suspicious', 'phishing'.
    final_risk_score:
        Numeric score in [0, 1].
    cyber_threshold:
        Minimum cyber-label probability to produce an evidence sentence.
    intent_conf_threshold:
        Minimum intent confidence to produce an evidence sentence.

    Returns
    -------
    List[str] of human-readable evidence sentences.
    """
    evidence: List[str] = []

    binary_out = ensemble_output.get("binary", {})
    cyber_out  = ensemble_output.get("cyber_context", {})
    intent_out = ensemble_output.get("intent_context", {})
    optional   = ensemble_output.get("optional", {})

    # --- Binary expert ---
    phishing_score = float(binary_out.get("phishing_score", 0.0))
    if phishing_score >= _BINARY_HIGH:
        evidence.append(
            f"The Binary Phishing Risk Expert assigned a high phishing score "
            f"({phishing_score:.2f}), indicating strong phishing risk."
        )
    elif phishing_score >= _BINARY_MED:
        evidence.append(
            f"The Binary Phishing Risk Expert assigned a moderate phishing score "
            f"({phishing_score:.2f})."
        )
    else:
        legit_score = float(binary_out.get("legitimate_score", 1.0 - phishing_score))
        evidence.append(
            f"The Binary Phishing Risk Expert assigned a low phishing score "
            f"({phishing_score:.2f}), leaning toward legitimate (score: {legit_score:.2f})."
        )

    # --- Cybersecurity Context Expert ---
    cyber_probs: Dict[str, float] = cyber_out.get("probabilities", {})
    triggered_labels = [
        label for label, prob in cyber_probs.items()
        if float(prob) >= cyber_threshold
    ]
    # Sort by probability descending for readability
    triggered_labels.sort(key=lambda l: cyber_probs.get(l, 0.0), reverse=True)

    if triggered_labels:
        for label in triggered_labels:
            phrase = _CYBER_PHRASES.get(label)
            if phrase:
                evidence.append(phrase)
        evidence.append(
            f"Cybersecurity context signals detected: {', '.join(triggered_labels)}."
        )
    else:
        evidence.append("No significant cybersecurity context signals were detected.")

    # --- Intent & Legitimate Context Expert ---
    intent_label = intent_out.get("intent_context_label", "")
    intent_conf  = float(intent_out.get("intent_confidence", 0.0))
    attack_wt    = float(intent_out.get("attack_risk_weight", 0.0))
    legit_wt     = float(intent_out.get("legit_context_weight", 0.0))

    if intent_label and intent_conf >= intent_conf_threshold:
        phrase = _INTENT_PHRASES.get(intent_label)
        if phrase:
            evidence.append(phrase)
        evidence.append(
            f"Intent expert confidence: {intent_conf:.2f}."
        )

    if attack_wt >= _ATTACK_HIGH:
        evidence.append(
            f"The attack risk weight is high ({attack_wt:.2f}), "
            "increasing the overall risk score."
        )

    if legit_wt >= _LEGIT_HIGH:
        evidence.append(
            f"The message also shows legitimate-context signals "
            f"(legit_context_weight: {legit_wt:.2f}), which reduces the final risk score."
        )

    # --- Optional features ---
    url_score     = float(optional.get("url_score", 0.0))
    sender_score  = float(optional.get("sender_score", 0.0))
    rule_score    = float(optional.get("rule_score", 0.0))
    blacklist_hit = float(optional.get("blacklist_hit", 0.0))

    if url_score > 0.0:
        evidence.append(
            f"URL intelligence score: {url_score:.2f}."
        )
    if sender_score > 0.0:
        evidence.append(
            f"Sender reputation score: {sender_score:.2f}."
        )
    if rule_score > 0.0:
        evidence.append(
            f"Rule-based engine score: {rule_score:.2f}."
        )
    if blacklist_hit > 0.0:
        evidence.append(
            "A blacklist or reputation hit was recorded for this message."
        )

    # --- Summary verdict line ---
    verdict_phrase = {
        "phishing":   "The overall assessment is PHISHING.",
        "suspicious": "The overall assessment is SUSPICIOUS — manual review recommended.",
        "legitimate": "The overall assessment is LEGITIMATE.",
    }.get(final_verdict, f"The overall assessment is {final_verdict.upper()}.")

    evidence.append(
        f"{verdict_phrase} (final_risk_score={final_risk_score:.3f})"
    )

    return evidence


def summarize_evidence(evidence: List[str], max_lines: int = 6) -> str:
    """
    Return a compact multi-line summary of evidence, capped at *max_lines*.
    """
    lines = evidence[:max_lines]
    if len(evidence) > max_lines:
        lines.append(f"… and {len(evidence) - max_lines} more signal(s).")
    return "\n".join(f"• {line}" for line in lines)
