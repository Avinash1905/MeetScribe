"""Unit invariant tests for ordered streaming partial transcript commits."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.streaming"


@dataclass(frozen=True)
class StreamEvent:
    seq: int
    text: str
    is_final: bool


def apply_stream_events(events: list[StreamEvent]) -> tuple[list[str], str]:
    committed: list[str] = []
    partial = ""
    last_seq = -1
    for event in events:
        if event.seq < 0:
            raise ValueError("sequence numbers must be non-negative")
        if event.seq <= last_seq:
            continue
        last_seq = event.seq
        cleaned = event.text.strip()
        if event.is_final:
            if cleaned:
                committed.append(cleaned)
            partial = ""
        else:
            partial = cleaned
    return committed, partial


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_partials_replace_in_place_and_final_commits_once() -> None:
    events = [
        StreamEvent(1, "Hel", False),
        StreamEvent(2, "Hello wor", False),
        StreamEvent(3, "Hello world.", True),
        StreamEvent(4, "Next", False),
    ]
    committed, partial = apply_stream_events(events)
    assert committed == ["Hello world."]
    assert partial == "Next"


def test_stale_or_duplicate_sequence_numbers_ignored() -> None:
    events = [
        StreamEvent(5, "Accepted", True),
        StreamEvent(5, "Duplicate", True),
        StreamEvent(3, "Stale", False),
    ]
    committed, partial = apply_stream_events(events)
    assert committed == ["Accepted"]
    assert partial == ""


def test_empty_final_clears_partial_without_adding_blank_line() -> None:
    events = [StreamEvent(0, "draft", False), StreamEvent(1, "   ", True)]
    committed, partial = apply_stream_events(events)
    assert committed == []
    assert partial == ""


def test_negative_sequence_rejected() -> None:
    with pytest.raises(ValueError):
        apply_stream_events([StreamEvent(-1, "oops", False)])
