"""tests/test_label_mapping.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from src.data.label_mapping import (
    normalize_binary_label,
    normalize_intent_label,
    normalize_labels,
)


class TestBinaryLabelNorm:

    @pytest.mark.parametrize("raw,expected", [
        ("phishing",        "phishing"),
        ("Phishing",        "phishing"),
        ("PHISHING",        "phishing"),
        ("phish",           "phishing"),
        ("malicious",       "phishing"),
        ("scam",            "phishing"),
        ("spam phishing",   "phishing"),
        ("Phishing Email",  "phishing"),
        ("legitimate",      "legitimate"),
        ("Legitimate",      "legitimate"),
        ("legit",           "legitimate"),
        ("benign",          "legitimate"),
        ("ham",             "legitimate"),
        ("safe",            "legitimate"),
        ("Safe Email",      "legitimate"),
        ("Not Phishing",    "legitimate"),
    ])
    def test_known_labels(self, raw, expected):
        assert normalize_binary_label(raw) == expected

    def test_unknown_returns_none(self):
        result = normalize_binary_label("unknown_xyz")
        assert result is None


class TestIntentLabelNorm:

    @pytest.mark.parametrize("raw,expected", [
        ("Credential Theft",             "credential_theft"),
        ("Business Email Compromise",    "bec"),
        ("Fake Invoice",                 "fake_invoice"),
        ("Legit Security Alert",         "legit_security_alert"),
        ("no_attack_or_unknown",         "no_attack_or_unknown"),
        ("Normal Business Email",        "normal_business_email"),
        ("DELIVERY SCAM",                "delivery_scam"),
    ])
    def test_known_labels(self, raw, expected):
        assert normalize_intent_label(raw) == expected


class TestNormalizeLabels:

    def test_binary_normalisation(self):
        df = pd.DataFrame({
            "label": ["phishing", "Phishing", "legit", "benign", "unknown_xyz"],
            "text": ["a"] * 5,
        })
        config = {"label_col": "label", "expert_type": "binary"}
        out_df, rejected = normalize_labels(df, config=config, expert_type="binary")
        assert set(out_df["label"].unique()).issubset({"phishing", "legitimate"})
        assert len(rejected) == 1  # unknown_xyz

    def test_no_crash_on_empty(self):
        df = pd.DataFrame({"label": [], "text": []})
        out_df, rejected = normalize_labels(df, config={}, expert_type="binary")
        assert len(out_df) == 0
        assert len(rejected) == 0
