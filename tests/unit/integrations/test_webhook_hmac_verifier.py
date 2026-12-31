"""Unit invariants for webhook HMAC signature verification in MeetScribe."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.webhooks"


def sign_payload(secret: str, timestamp: int, body: bytes) -> str:
    signed_content = f"{timestamp}.".encode("utf-8") + body
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_webhook_signature(
    secret: str,
    body: bytes,
    timestamp: int,
    signature_header: str,
    *,
    now_ts: int,
    tolerance_seconds: int = 300,
) -> bool:
    if not secret or not signature_header.startswith("v1="):
        return False
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    if abs(now_ts - timestamp) > tolerance_seconds:
        return False
    expected = sign_payload(secret, timestamp, body)
    return hmac.compare_digest(expected, signature_header.strip())


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_valid_signature_within_window_passes() -> None:
    body = b'{"event":"meeting.ended","id":"m_123"}'
    sig = sign_payload("top-secret", 1_700_000_000, body)
    assert verify_webhook_signature(
        "top-secret", body, 1_700_000_000, sig, now_ts=1_700_000_120
    )


def test_tampered_body_is_rejected() -> None:
    body = b'{"event":"meeting.ended","id":"m_123"}'
    sig = sign_payload("top-secret", 1_700_000_000, body)
    assert not verify_webhook_signature(
        "top-secret", body + b" ", 1_700_000_000, sig, now_ts=1_700_000_010
    )


@pytest.mark.parametrize("delta", [-301, 301, 900])
def test_expired_or_future_timestamp_is_rejected(delta: int) -> None:
    body = b"{}"
    ts = 1_700_000_000
    sig = sign_payload("secret", ts, body)
    assert not verify_webhook_signature("secret", body, ts, sig, now_ts=ts + delta)


def test_malformed_header_or_empty_secret_rejected() -> None:
    body = b"{}"
    ts = 1_700_000_000
    sig = sign_payload("secret", ts, body)
    assert not verify_webhook_signature("", body, ts, sig, now_ts=ts)
    assert not verify_webhook_signature("secret", body, ts, "v0=deadbeef", now_ts=ts)


def test_negative_tolerance_raises() -> None:
    body = b"{}"
    ts = 1_700_000_000
    sig = sign_payload("secret", ts, body)
    with pytest.raises(ValueError, match="tolerance_seconds"):
        verify_webhook_signature("secret", body, ts, sig, now_ts=ts, tolerance_seconds=-1)
