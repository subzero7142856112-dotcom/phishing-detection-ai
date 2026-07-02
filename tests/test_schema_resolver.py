"""tests/test_schema_resolver.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from src.data.schema_resolver import SchemaResolver


def _df(**cols):
    n = max(len(v) for v in cols.values())
    return pd.DataFrame({k: v + [""] * (n - len(v)) for k, v in cols.items()})


class TestSchemaResolver:

    def test_exact_body_column(self):
        df = _df(body=["hello world"] * 5)
        sr = SchemaResolver(df)
        assert sr.resolve("body") == "body"

    def test_alias_body_column(self):
        df = _df(email_text=["hello world"] * 5)
        sr = SchemaResolver(df)
        assert sr.resolve("body") == "email_text"

    def test_normalised_column_name(self):
        df = pd.DataFrame({"Email Text": ["x"] * 5})
        sr = SchemaResolver(df)
        assert sr.resolve("body") == "Email Text"

    def test_label_column(self):
        df = _df(Email_Type=["phishing", "legitimate"] * 3)
        sr = SchemaResolver(df)
        assert sr.resolve("label") == "Email_Type"

    def test_missing_optional_returns_none(self):
        df = _df(body=["x"] * 3)
        sr = SchemaResolver(df)
        assert sr.resolve("subject") is None

    def test_override_wins(self):
        df = _df(body=["x"] * 3, description=["y"] * 3)
        sr = SchemaResolver(df, column_overrides={"body": "description"})
        assert sr.resolve("body") == "description"

    def test_multi_candidate_picks_best_fill_ratio(self):
        # 'content' has more non-empty values than 'message'
        df = pd.DataFrame({
            "content": ["text"] * 8 + ["", ""],
            "message": ["x"] * 3 + [""] * 7,
        })
        sr = SchemaResolver(df)
        assert sr.resolve("body") == "content"

    def test_normalisation_case_insensitive(self):
        df = pd.DataFrame({"SUBJECT": ["Re: test"] * 5})
        sr = SchemaResolver(df)
        assert sr.resolve("subject") == "SUBJECT"
