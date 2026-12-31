"""Tests for MeetScribe API schemas, middleware, app factory, SDK client, and CLI."""

from __future__ import annotations

import pytest

from meetscribe.api import HAS_FASTAPI, create_app
from meetscribe.api.client import MeetScribeClient
from meetscribe.api.middleware import RequestContext, build_cors_config
from meetscribe.api.routes_admin import get_metrics, update_retention_policy
from meetscribe.api.schemas import (
    MeetingCreateRequest,
    SpeakerSegment,
    model_to_dict,
    validate_export_format,
)
from meetscribe.cli import build_parser


def test_schema_serialization_and_validation() -> None:
    req = MeetingCreateRequest(title="Design Review", participants=["Alice"], tags=["arch"])
    data = model_to_dict(req)
    assert data["title"] == "Design Review"
    assert data["language"] == "en"

    seg = SpeakerSegment(id="seg_1", speaker="Alice", start_ms=0, end_ms=1000, text="Hello")
    assert model_to_dict(seg)["confidence"] == 0.95

    assert validate_export_format("VTT") == "vtt"
    with pytest.raises(ValueError):
        validate_export_format("docx")


def test_request_context_and_cors_config() -> None:
    ctx = RequestContext(method="GET", path="/health")
    headers = ctx.to_headers()
    assert headers["X-Request-ID"] == ctx.request_id
    assert float(headers["X-Response-Time-Ms"]) >= 0.0

    cors = build_cors_config(["https://app.meetscribe.local"])
    assert cors["allow_origins"] == ["https://app.meetscribe.local"]
    assert "X-API-Key" in cors["allow_headers"]


def test_sdk_client_end_to_end_local_mode(sample_transcript: str) -> None:
    client = MeetScribeClient()
    assert client.health()["status"] == "ok"

    meeting = client.create_meeting("Sprint Planning", tags=["sprint"])
    mid = meeting["id"]

    upload = client.upload_audio(mid, "sprint.wav", size_bytes=1024, transcript_text=sample_transcript)
    assert upload["segments_created"] == 4

    transcript = client.get_transcript(mid)
    assert len(transcript["segments"]) == 4

    exported = client.export_transcript(mid, fmt="vtt")
    assert exported["content"].startswith("WEBVTT")

    summary = client.get_summary(mid, regenerate=True)
    assert summary["meeting_id"] == mid

    action = client.create_action_item(mid, "Publish notes", owner="Alice", priority="high")
    done = client.update_action_item(action["id"], status="done")
    assert done["status"] == "done"

    hits = client.search("BM25")
    assert hits["total"] >= 1

    assert client.list_audit_events()["total"] >= 4
    deleted = client.delete_meeting(mid)
    assert deleted["deleted"] is True


def test_retention_policy_and_metrics(store) -> None:
    updated = update_retention_policy(store, {"audio_days": 30, "pii_redaction_enabled": True})
    assert updated["audio_days"] == 30
    with pytest.raises(ValueError):
        update_retention_policy(store, {"audio_days": 0})
    metrics = get_metrics(store)
    assert metrics["service"] == "meetscribe"


def test_app_factory_and_cli_parser(store) -> None:
    app = create_app(store=store, api_keys=["k1"])
    assert app is not None
    if not HAS_FASTAPI:
        unauth = app.dispatch("GET", "/api/v1/meetings")
        assert unauth["status_code"] == 401
        ok = app.dispatch("GET", "/health")
        assert ok["status_code"] == 200

    parser = build_parser()
    parsed = parser.parse_args(["search", "architecture", "--limit", "5"])
    assert parsed.command == "search"
    assert parsed.limit == 5
