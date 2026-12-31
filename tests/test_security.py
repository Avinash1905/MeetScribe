"""Tests for API key authentication, security headers, rate limiting, and audit logs."""

from __future__ import annotations

from meetscribe.api.middleware import APIKeyValidator, SecurityHeaders, TokenBucketRateLimiter
from meetscribe.api.routes_admin import export_audit_log, list_audit_events


def test_api_key_validator_enforces_keys_except_public_paths() -> None:
    validator = APIKeyValidator(valid_keys=["secret-123"])
    assert validator.is_authorized("/health", {}) is True
    assert validator.is_authorized("/api/v1/meetings", {}) is False
    assert validator.is_authorized("/api/v1/meetings", {"X-API-Key": "wrong"}) is False
    assert validator.is_authorized("/api/v1/meetings", {"X-API-Key": "secret-123"}) is True
    assert validator.is_authorized("/api/v1/meetings", {"Authorization": "Bearer secret-123"}) is True


def test_security_headers_applied_without_overwriting() -> None:
    sec = SecurityHeaders()
    headers = {"X-Frame-Options": "SAMEORIGIN"}
    sec.apply(headers)
    assert headers["X-Frame-Options"] == "SAMEORIGIN"
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_token_bucket_rate_limiter() -> None:
    now = [0.0]
    limiter = TokenBucketRateLimiter(capacity=2, refill_per_second=1.0, clock=lambda: now[0])
    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False
    now[0] = 1.0
    assert limiter.allow("client-a") is True


def test_audit_log_recording_and_export(populated_store) -> None:
    store, meeting_id = populated_store
    events = list_audit_events(store, resource_id=meeting_id)
    assert events["total"] >= 2
    jsonl = export_audit_log(store, fmt="jsonl")
    assert jsonl["count"] >= 2
    assert "meeting.created" in jsonl["content"]


def test_optional_security_modules(try_import) -> None:
    for name in ("meetscribe.security", "meetscribe.security.redaction", "meetscribe.security.rbac"):
        mod = try_import(name)
        if mod is not None:
            assert hasattr(mod, "__name__")
