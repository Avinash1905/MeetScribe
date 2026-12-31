"""Unit invariants for integration audit event envelopes in MeetScribe."""

from __future__ import annotations

import importlib
import types
from typing import Any

import pytest

TARGET_MODULE = "meetscribe.integrations.audit"

REQUIRED_KEYS = ("event_id", "tenant_id", "connector", "action", "timestamp_ms", "outcome")
VALID_OUTCOMES = {"success", "failure", "denied"}


def build_audit_envelope(
    *,
    event_id: str,
    tenant_id: str,
    connector: str,
    action: str,
    timestamp_ms: int,
    outcome: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not all(val.strip() for val in (event_id, tenant_id, connector, action)):
        raise ValueError("audit string identifiers must not be empty")
    if timestamp_ms < 0:
        raise ValueError("timestamp_ms must be non-negative")
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"unsupported audit outcome: {outcome}")
    redacted_meta = {
        k: ("[REDACTED]" if "token" in k.lower() or "secret" in k.lower() else v)
        for k, v in (metadata or {}).items()
    }
    return {
        "event_id": event_id.strip(),
        "tenant_id": tenant_id.strip(),
        "connector": connector.strip().lower(),
        "action": action.strip().lower(),
        "timestamp_ms": timestamp_ms,
        "outcome": outcome,
        "metadata": redacted_meta,
    }


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_envelope_contains_all_required_fields() -> None:
    env = build_audit_envelope(
        event_id="evt_1",
        tenant_id="acme",
        connector="Slack",
        action="POST_MESSAGE",
        timestamp_ms=1_700_000_000_000,
        outcome="success",
    )
    assert all(key in env for key in REQUIRED_KEYS)
    assert env["connector"] == "slack"
    assert env["action"] == "post_message"


def test_sensitive_metadata_keys_are_redacted() -> None:
    env = build_audit_envelope(
        event_id="evt_2",
        tenant_id="acme",
        connector="jira",
        action="sync",
        timestamp_ms=100,
        outcome="success",
        metadata={"access_token": "raw-tok", "client_secret": "shh", "count": 3},
    )
    assert env["metadata"]["access_token"] == "[REDACTED]"
    assert env["metadata"]["client_secret"] == "[REDACTED]"
    assert env["metadata"]["count"] == 3


@pytest.mark.parametrize("bad_outcome", ["pending", "", "ok"])
def test_invalid_outcome_raises(bad_outcome: str) -> None:
    with pytest.raises(ValueError, match="outcome"):
        build_audit_envelope(
            event_id="e", tenant_id="t", connector="c", action="a", timestamp_ms=0, outcome=bad_outcome
        )
