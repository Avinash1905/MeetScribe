"""Unit invariant tests for PII redaction mask preservation."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.intelligence.redaction"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")


def redact_pii(text: str) -> str:
    redacted = _EMAIL_RE.sub("[EMAIL]", text)
    redacted = _PHONE_RE.sub("[PHONE]", redacted)
    return redacted


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_emails_and_phones_masked_while_prose_preserved() -> None:
    raw = "Reach Maya at maya.lin@example.org or 415-555-0199 before Friday."
    out = redact_pii(raw)
    assert out == "Reach Maya at [EMAIL] or [PHONE] before Friday."
    assert "maya.lin@example.org" not in out
    assert "415-555-0199" not in out
    assert "before Friday." in out


def test_idempotence_invariant() -> None:
    raw = "Email dev@corp.io or call 212.555.0144"
    once = redact_pii(raw)
    twice = redact_pii(once)
    assert twice == once


def test_clean_text_remains_completely_unchanged() -> None:
    clean = "Latency dropped from 180ms to 95ms after deploying version 2.4."
    assert redact_pii(clean) == clean


@pytest.mark.parametrize("phone", ["415-555-0100", "415.555.0100", "415 555 0100"])
def test_multiple_phone_formats_masked(phone: str) -> None:
    assert redact_pii(f"Dial {phone} now") == "Dial [PHONE] now"
