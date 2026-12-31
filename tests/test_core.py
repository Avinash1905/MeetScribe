"""Core store and domain contract tests."""

from __future__ import annotations

from meetscribe.api.app import MeetScribeStore


def test_store_records_audit_and_stats(store: MeetScribeStore) -> None:
    event = store.record_audit("meeting.created", actor="alice", resource_id="mtg_1")
    assert event["id"].startswith("evt_")
    assert event["actor"] == "alice"
    stats = store.stats()
    assert stats["audit_events_count"] == 1
    assert stats["uptime_seconds"] >= 0.0


def test_store_default_retention_policy(store: MeetScribeStore) -> None:
    policy = store.retention_policy
    assert policy["audio_days"] > 0
    assert policy["transcript_days"] >= policy["audio_days"]
    assert policy["pii_redaction_enabled"] is True


def test_optional_core_package(try_import) -> None:
    mod = try_import("meetscribe.core")
    if mod is not None:
        assert hasattr(mod, "__name__")
