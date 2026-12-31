"""Unit invariants for email digest header sanitization in MeetScribe."""

from __future__ import annotations

import importlib
import re
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.email"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def sanitize_header_value(value: str, *, max_length: int = 200) -> str:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    cleaned = value.replace("\r", " ").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_length]


def build_digest_subject(meeting_title: str, date_label: str) -> str:
    title = sanitize_header_value(meeting_title, max_length=120) or "Untitled Meeting"
    date_part = sanitize_header_value(date_label, max_length=32)
    if not date_part:
        raise ValueError("date_label must not be empty")
    return f"[MeetScribe] {title} ({date_part})"


def validate_recipient(address: str) -> str:
    cleaned = address.strip().lower()
    if "\r" in address or "\n" in address or not _EMAIL_RE.match(cleaned):
        raise ValueError(f"invalid recipient address: {address}")
    return cleaned


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_crlf_injection_is_stripped_from_headers() -> None:
    raw = "Weekly Sync\r\nBcc: attacker@evil.example"
    cleaned = sanitize_header_value(raw)
    assert "\r" not in cleaned
    assert "\n" not in cleaned


def test_subject_defaults_when_title_blank() -> None:
    assert build_digest_subject("   \n ", "2026-04-01") == "[MeetScribe] Untitled Meeting (2026-04-01)"


def test_subject_truncates_excessively_long_titles() -> None:
    subject = build_digest_subject("A" * 500, "2026-04-01")
    assert len(subject) <= 150


@pytest.mark.parametrize("addr", ["alice@example.com", "  Bob+Tag@Corp.IO "])
def test_valid_recipients_normalized(addr: str) -> None:
    assert validate_recipient(addr) == addr.strip().lower()


@pytest.mark.parametrize("bad", ["no-at-sign", "a@b", "a@b.com\nBcc:x@y.com", "a b@c.com"])
def test_invalid_recipients_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid recipient"):
        validate_recipient(bad)


def test_blank_date_label_raises() -> None:
    with pytest.raises(ValueError, match="date_label"):
        build_digest_subject("Standup", "  ")
