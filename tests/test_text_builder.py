"""tests/test_text_builder.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.data.text_builder import build_email_text


class TestTextBuilder:

    def test_all_fields_present(self):
        t = build_email_text(
            subject="Meeting today",
            sender="boss@company.com",
            sender_domain="company.com",
            receiver="you@example.com",
            body="Please join the call.",
            urls="https://meet.example.com",
            attachment="agenda.pdf",
        )
        assert "[SUBJECT]" in t
        assert "Meeting today" in t
        assert "[SENDER]" in t
        assert "[BODY]" in t
        assert "[URLS]" in t
        assert "[ATTACHMENTS]" in t

    def test_missing_fields_keep_headers(self):
        t = build_email_text(body="Only body here.")
        assert "[SUBJECT]" in t
        assert "[SENDER]" in t
        assert "[BODY]" in t
        assert "Only body here." in t

    def test_empty_body(self):
        t = build_email_text()
        assert "[BODY]" in t

    def test_no_extra_whitespace_around_headers(self):
        t = build_email_text(subject="Test", body="Hello")
        # Headers should not have trailing spaces
        for line in t.splitlines():
            assert line == line.rstrip(), f"Trailing whitespace in line: {line!r}"

    def test_returns_string(self):
        assert isinstance(build_email_text(body="x"), str)
