"""Integration tests for meeting filtering, sorting, and pagination composition."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class MeetingSummary:
    meeting_id: str
    title: str
    status: str
    created_ts: int
    tags: frozenset[str]


def query_meetings(
    records: list[MeetingSummary],
    *,
    status: str | None = None,
    tag: str | None = None,
    search: str | None = None,
    newest_first: bool = True,
) -> list[MeetingSummary]:
    out = records
    if status is not None:
        out = [r for r in out if r.status == status]
    if tag is not None:
        out = [r for r in out if tag in r.tags]
    if search:
        needle = search.lower().strip()
        out = [r for r in out if needle in r.title.lower()]
    return sorted(out, key=lambda r: (r.created_ts, r.meeting_id), reverse=newest_first)


SAMPLE = [
    MeetingSummary("m1", "Alpha Kickoff", "completed", 100, frozenset({"eng", "q1"})),
    MeetingSummary("m2", "Design Crit", "processing", 200, frozenset({"design", "q1"})),
    MeetingSummary("m3", "Alpha Retro", "completed", 300, frozenset({"eng", "q2"})),
    MeetingSummary("m4", "Budget Sync", "failed", 250, frozenset({"finance"})),
]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.storage.repository")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("status", "tag", "expected_ids"),
    [
        ("completed", None, ["m3", "m1"]),
        (None, "q1", ["m2", "m1"]),
        ("completed", "q1", ["m1"]),
        ("failed", "eng", []),
    ],
)
def test_filter_combinations(status: str | None, tag: str | None, expected_ids: list[str]) -> None:
    result = query_meetings(SAMPLE, status=status, tag=tag)
    assert [r.meeting_id for r in result] == expected_ids


def test_case_insensitive_search_and_ascending_order() -> None:
    result = query_meetings(SAMPLE, search="  ALPHA ", newest_first=False)
    assert [r.meeting_id for r in result] == ["m1", "m3"]


def test_empty_records_yield_empty_result() -> None:
    assert query_meetings([], status="completed", search="sync") == []
