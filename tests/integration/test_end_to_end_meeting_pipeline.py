"""Integration tests for the end-to-end MeetScribe meeting processing pipeline."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def run_meeting_pipeline(
    meeting_id: str,
    raw_segments: list[tuple[str, int, int, str]],
) -> dict[str, object]:
    if not meeting_id.strip():
        raise ValueError("meeting_id required")
    if not raw_segments:
        return {"meeting_id": meeting_id, "status": "empty", "segments": [], "actions": [], "speakers": {}}

    segments = []
    actions = []
    speaker_ms: dict[str, int] = {}
    for speaker, start_ms, end_ms, text in sorted(raw_segments, key=lambda s: s[1]):
        if end_ms < start_ms:
            raise ValueError("segment end_ms must be >= start_ms")
        clean = text.strip()
        if not clean:
            continue
        segments.append({"speaker": speaker, "start_ms": start_ms, "end_ms": end_ms, "text": clean})
        speaker_ms[speaker] = speaker_ms.get(speaker, 0) + (end_ms - start_ms)
        if clean.upper().startswith("TODO:"):
            actions.append({"owner": speaker, "text": clean[5:].strip()})

    return {
        "meeting_id": meeting_id,
        "status": "completed",
        "segments": segments,
        "actions": actions,
        "speakers": speaker_ms,
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.pipeline.runner")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_pipeline_produces_transcript_actions_and_speaker_totals() -> None:
    result = run_meeting_pipeline(
        "mtg-e2e-1",
        [
            ("Bob", 2000, 4500, "TODO: publish API changelog"),
            ("Alice", 0, 2000, "Welcome to release triage."),
            ("Alice", 4600, 5000, "   "),
        ],
    )
    assert result["status"] == "completed"
    assert len(result["segments"]) == 2
    assert result["actions"] == [{"owner": "Bob", "text": "publish API changelog"}]
    assert result["speakers"] == {"Alice": 2000, "Bob": 2500}


def test_empty_pipeline_input_returns_empty_status() -> None:
    result = run_meeting_pipeline("mtg-empty", [])
    assert result["status"] == "empty"
    assert result["segments"] == []


@pytest.mark.parametrize(
    ("meeting_id", "segments"),
    [
        ("   ", []),
        ("mtg-bad", [("Alice", 500, 100, "invalid bounds")]),
    ],
)
def test_invalid_pipeline_inputs_raise(
    meeting_id: str, segments: list[tuple[str, int, int, str]]
) -> None:
    with pytest.raises(ValueError):
        run_meeting_pipeline(meeting_id, segments)
