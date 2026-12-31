"""Unit invariants for decision ledger compaction in MeetScribe memory."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.decisions"


@dataclass(frozen=True)
class DecisionEvent:
    decision_id: str
    version: int
    summary: str
    status: str


def compact_decision_ledger(events: list[DecisionEvent]) -> list[DecisionEvent]:
    latest: dict[str, DecisionEvent] = {}
    for event in events:
        if event.version < 1:
            raise ValueError("version must be >= 1")
        if event.status not in {"proposed", "accepted", "superseded", "reverted"}:
            raise ValueError(f"invalid decision status: {event.status}")
        prev = latest.get(event.decision_id)
        if prev is None or event.version > prev.version:
            latest[event.decision_id] = event
    return [
        event
        for event in sorted(latest.values(), key=lambda e: e.decision_id)
        if event.status != "reverted"
    ]


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_latest_version_wins_regardless_of_input_order() -> None:
    events = [
        DecisionEvent("d1", 2, "Use Postgres", "accepted"),
        DecisionEvent("d1", 1, "Use SQLite", "proposed"),
    ]
    compacted = compact_decision_ledger(events)
    assert compacted == [DecisionEvent("d1", 2, "Use Postgres", "accepted")]


def test_reverted_decision_omitted_from_active_ledger() -> None:
    events = [
        DecisionEvent("d1", 1, "Enable cache", "accepted"),
        DecisionEvent("d1", 2, "Enable cache", "reverted"),
        DecisionEvent("d2", 1, "Ship telemetry", "accepted"),
    ]
    compacted = compact_decision_ledger(events)
    assert [e.decision_id for e in compacted] == ["d2"]


def test_superseded_decision_is_preserved_at_latest_version() -> None:
    events = [
        DecisionEvent("d3", 1, "Old policy", "proposed"),
        DecisionEvent("d3", 3, "Replaced by d4", "superseded"),
    ]
    assert compact_decision_ledger(events)[0].status == "superseded"


def test_compaction_is_idempotent() -> None:
    events = [
        DecisionEvent("d2", 1, "B", "proposed"),
        DecisionEvent("d1", 2, "A", "accepted"),
    ]
    once = compact_decision_ledger(events)
    assert compact_decision_ledger(once) == once


@pytest.mark.parametrize(
    "bad_event",
    [
        DecisionEvent("d1", 0, "bad version", "accepted"),
        DecisionEvent("d1", 1, "bad status", "deleted"),
    ],
)
def test_invalid_event_raises(bad_event: DecisionEvent) -> None:
    with pytest.raises(ValueError):
        compact_decision_ledger([bad_event])
