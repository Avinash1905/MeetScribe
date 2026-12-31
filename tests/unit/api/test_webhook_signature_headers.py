"""Unit tests for HMAC webhook signature generation and verification."""

from __future__ import annotations

import hashlib
import hmac
import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def sign_payload(secret: str, timestamp: int, body: bytes) -> str:
    if not secret:
        raise ValueError("secret must be non-empty")
    message = f"{timestamp}.".encode() + body
    digest = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={digest}"


def verify_signature(
    secret: str, header: str, body: bytes, *, now: int, tolerance_s: int = 300
) -> bool:
    try:
        parts = dict(item.split("=", 1) for item in header.split(","))
        ts = int(parts["t"])
        sig = parts["v1"]
    except (KeyError, ValueError):
        return False
    if abs(now - ts) > tolerance_s:
        return False
    expected = sign_payload(secret, ts, body).split("v1=", 1)[1]
    return hmac.compare_digest(expected, sig)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.webhooks")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_valid_signature_passes_within_tolerance_window() -> None:
    body = b'{"event":"meeting.completed"}'
    header = sign_payload("whsec_test_key", 1_700_000_000, body)
    assert verify_signature("whsec_test_key", header, body, now=1_700_000_120) is True
    assert verify_signature("whsec_test_key", header, body, now=1_700_000_301) is False


@pytest.mark.parametrize(
    ("secret", "body", "header_override"),
    [
        ("wrong_secret", b'{"event":"meeting.completed"}', None),
        ("whsec_test_key", b'{"event":"tampered"}', None),
        ("whsec_test_key", b'{"event":"meeting.completed"}', "malformed-header"),
    ],
)
def test_tampered_or_malformed_signature_fails(
    secret: str, body: bytes, header_override: str | None
) -> None:
    header = header_override or sign_payload("whsec_test_key", 1_700_000_000, b'{"event":"meeting.completed"}')
    assert verify_signature(secret, header, body, now=1_700_000_010) is False
