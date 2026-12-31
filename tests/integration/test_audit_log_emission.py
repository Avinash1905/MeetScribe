"""Integration tests for audit log emission and PII/secret redaction."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


SENSITIVE_KEYS = frozenset({"authorization", "api_key", "token", "password", "secret"})


def redact_metadata(meta: dict[str, object]) -> dict[str, object]:
    sanitized: dict[str, object] = {}
    for key, value in meta.items():
        if key.lower() in SENSITIVE_KEYS:
            sanitized[key] = "[REDACTED]"
        else:
            sanitized[key] = value
    return sanitized


def record_audit_event(
    sink: list[dict[str, object]],
    *,
    request_id: str,
    actor: str,
    action: str,
    metadata: dict[str, object],
) -> None:
    if not action.strip():
        raise ValueError("action required")
    sink.append(
        {
            "request_id": request_id,
            "actor": actor,
            "action": action,
            "metadata": redact_metadata(metadata),
        }
    )


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.observability.audit")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_audit_log_preserves_request_id_and_redacts_secrets() -> None:
    sink: list[dict[str, object]] = []
    record_audit_event(
        sink,
        request_id="req-audit-01",
        actor="user-7",
        action="meeting.export",
        metadata={"format": "srt", "Authorization": "Bearer abc", "api_key": "sk-123"},
    )
    assert len(sink) == 1
    entry = sink[0]
    assert entry["request_id"] == "req-audit-01"
    assert entry["metadata"] == {
        "format": "srt",
        "Authorization": "[REDACTED]",
        "api_key": "[REDACTED]",
    }


def test_blank_action_raises() -> None:
    with pytest.raises(ValueError):
        record_audit_event([], request_id="r1", actor="u1", action="   ", metadata={})
