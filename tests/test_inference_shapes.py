"""
tests/test_inference_shapes.py

Tests that the inference pipeline produces correctly-shaped outputs
without requiring a real model (uses mocked ExpertRunner).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import MagicMock, patch
import pytest
from src.inference.ensemble_runner import EnsembleRunner, _fill_optional
from src.inference.explain import generate_evidence
from src.inference.single_email_predict import _rule_based_fusion, _format_expert_outputs


# ---------------------------------------------------------------------------
# Mock expert outputs
# ---------------------------------------------------------------------------

_BINARY_OUT = {
    "phishing_score": 0.88,
    "legitimate_score": 0.12,
    "binary_label": "phishing",
    "binary_confidence": 0.88,
}

_CYBER_OUT = {
    "probabilities": {
        "urgency": 0.82,
        "fear": 0.71,
        "credential_theft": 0.90,
        "call_to_action": 0.66,
        "authority_pressure": 0.45,
        "trust_building": 0.20,
        "generic_greeting": 0.55,
        "confidentiality_pressure": 0.30,
        "bec": 0.10,
        "brand_impersonation": 0.50,
        "sender_spoofing": 0.35,
        "email_security_language": 0.75,
    },
    "active_labels": ["urgency", "fear", "credential_theft", "email_security_language"],
    "cyber_context_score": 0.72,
    "active_label_count": 4,
}

_INTENT_OUT = {
    "intent_context_label": "credential_theft",
    "intent_confidence": 0.85,
    "attack_risk_weight": 0.92,
    "legit_context_weight": 0.08,
}

_ENSEMBLE_OUT = {
    "binary": _BINARY_OUT,
    "cyber_context": _CYBER_OUT,
    "intent_context": _INTENT_OUT,
    "optional": _fill_optional({}),
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFillOptional:
    def test_defaults_filled(self):
        out = _fill_optional({})
        assert out == {"url_score": 0.0, "sender_score": 0.0, "rule_score": 0.0, "blacklist_hit": 0.0}

    def test_override_respected(self):
        out = _fill_optional({"url_score": 0.7})
        assert out["url_score"] == 0.7
        assert out["sender_score"] == 0.0

    def test_unknown_keys_ignored(self):
        out = _fill_optional({"unknown_field": 99.9})
        assert "unknown_field" not in out


class TestRuleBasedFusion:
    def test_phishing_verdict(self):
        result = _rule_based_fusion(_ENSEMBLE_OUT)
        assert result["final_verdict"] == "phishing"
        assert 0.0 <= result["final_risk_score"] <= 1.0
        assert 0.0 <= result["confidence"] <= 1.0

    def test_legitimate_verdict(self):
        low_risk = {
            "binary": {"phishing_score": 0.05, "legitimate_score": 0.95, "binary_label": "legitimate", "binary_confidence": 0.95},
            "cyber_context": {"cyber_context_score": 0.05, "probabilities": {}, "active_labels": [], "active_label_count": 0},
            "intent_context": {"attack_risk_weight": 0.02, "legit_context_weight": 0.92, "intent_context_label": "normal_business_email", "intent_confidence": 0.88},
            "optional": _fill_optional({}),
        }
        result = _rule_based_fusion(low_risk)
        assert result["final_verdict"] == "legitimate"

    def test_score_clipped(self):
        # Even with high inputs, score should not exceed 1.0
        extreme = dict(_ENSEMBLE_OUT)
        result = _rule_based_fusion(extreme)
        assert result["final_risk_score"] <= 1.0
        assert result["final_risk_score"] >= 0.0


class TestFormatExpertOutputs:
    def test_structure(self):
        fmt = _format_expert_outputs(_ENSEMBLE_OUT)
        assert "binary" in fmt
        assert "cyber_context" in fmt
        assert "intent_context" in fmt

    def test_binary_keys(self):
        fmt = _format_expert_outputs(_ENSEMBLE_OUT)
        b = fmt["binary"]
        assert "phishing_score" in b
        assert "legitimate_score" in b
        assert "binary_label" in b
        assert "confidence" in b

    def test_cyber_keys(self):
        fmt = _format_expert_outputs(_ENSEMBLE_OUT)
        c = fmt["cyber_context"]
        assert "active_labels" in c
        assert "probabilities" in c
        assert "cyber_context_score" in c

    def test_intent_keys(self):
        fmt = _format_expert_outputs(_ENSEMBLE_OUT)
        i = fmt["intent_context"]
        assert "intent_context_label" in i
        assert "intent_confidence" in i
        assert "attack_risk_weight" in i
        assert "legit_context_weight" in i


class TestGenerateEvidence:
    def test_returns_list(self):
        ev = generate_evidence(_ENSEMBLE_OUT, final_verdict="phishing", final_risk_score=0.87)
        assert isinstance(ev, list)
        assert len(ev) > 0
        assert all(isinstance(e, str) for e in ev)

    def test_verdict_line_present(self):
        ev = generate_evidence(_ENSEMBLE_OUT, final_verdict="phishing", final_risk_score=0.87)
        combined = " ".join(ev)
        assert "PHISHING" in combined.upper()

    def test_legitimate_evidence(self):
        low = {
            "binary": {"phishing_score": 0.05, "legitimate_score": 0.95},
            "cyber_context": {"probabilities": {}, "active_labels": [], "active_label_count": 0, "cyber_context_score": 0.0},
            "intent_context": {"intent_context_label": "normal_business_email", "intent_confidence": 0.88, "attack_risk_weight": 0.02, "legit_context_weight": 0.91},
            "optional": _fill_optional({}),
        }
        ev = generate_evidence(low, final_verdict="legitimate", final_risk_score=0.08)
        combined = " ".join(ev)
        assert "LEGITIMATE" in combined.upper() or "legitimate" in combined


class TestEnsembleRunnerMocked:
    def test_predict_returns_correct_keys(self):
        mock_runner = MagicMock()
        mock_runner.predict_text.return_value = _BINARY_OUT

        runner = EnsembleRunner(
            binary_runner=mock_runner,
            cyber_context_runner=None,
            intent_context_runner=None,
        )
        result = runner.predict("test text")
        assert "binary" in result
        assert "cyber_context" in result
        assert "intent_context" in result
        assert "optional" in result

    def test_predict_batch_length(self):
        mock_runner = MagicMock()
        mock_runner.predict_batch.return_value = [_BINARY_OUT, _BINARY_OUT, _BINARY_OUT]

        runner = EnsembleRunner(
            binary_runner=mock_runner,
            cyber_context_runner=None,
            intent_context_runner=None,
        )
        results = runner.predict_batch(["a", "b", "c"])
        assert len(results) == 3

    def test_is_complete_false_with_missing(self):
        runner = EnsembleRunner(binary_runner=MagicMock(), cyber_context_runner=None, intent_context_runner=None)
        assert not runner.is_complete()

    def test_loaded_experts(self):
        runner = EnsembleRunner(binary_runner=MagicMock(), cyber_context_runner=None, intent_context_runner=MagicMock())
        loaded = runner.loaded_experts()
        assert "binary" in loaded
        assert "intent_context" in loaded
        assert "cyber_context" not in loaded
