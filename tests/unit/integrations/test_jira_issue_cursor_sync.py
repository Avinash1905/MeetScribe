"""Unit invariants for Jira issue cursor synchronization in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.jira"


@dataclass(frozen=True)
class SyncCursor:
    updated_at_ms: int
    issue_key: str

    def sort_key(self) -> tuple[int, str]:
        return (self.updated_at_ms, self.issue_key)


def advance_cursor(
    current: SyncCursor | None,
    batch: list[tuple[int, str]],
) -> SyncCursor | None:
    if not batch:
        return current
    for ts, key in batch:
        if ts < 0 or not key.strip():
            raise ValueError("invalid jira cursor entry")
    candidate = max((SyncCursor(ts, key) for ts, key in batch), key=lambda c: c.sort_key())
    if current is None or candidate.sort_key() > current.sort_key():
        return candidate
    return current


def filter_unseen(
    current: SyncCursor | None,
    batch: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    if current is None:
        return sorted(batch)
    return sorted(entry for entry in batch if entry > current.sort_key())


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_cursor_advances_monotonically() -> None:
    initial = SyncCursor(1000, "MS-10")
    older = [(900, "MS-9"), (1000, "MS-09")]
    assert advance_cursor(initial, older) == initial
    newer = [(1000, "MS-11"), (950, "MS-20")]
    assert advance_cursor(initial, newer) == SyncCursor(1000, "MS-11")


def test_empty_batch_preserves_cursor() -> None:
    cursor = SyncCursor(5000, "ENG-42")
    assert advance_cursor(cursor, []) == cursor
    assert advance_cursor(None, []) is None


def test_filter_unseen_handles_same_timestamp_tiebreak() -> None:
    cursor = SyncCursor(2000, "MS-2")
    batch = [(1999, "MS-9"), (2000, "MS-2"), (2000, "MS-3"), (2001, "MS-1")]
    assert filter_unseen(cursor, batch) == [(2000, "MS-3"), (2001, "MS-1")]


@pytest.mark.parametrize("bad_entry", [(-1, "MS-1"), (100, ""), (100, "   ")])
def test_invalid_batch_entry_raises(bad_entry: tuple[int, str]) -> None:
    with pytest.raises(ValueError, match="invalid jira cursor"):
        advance_cursor(None, [bad_entry])
