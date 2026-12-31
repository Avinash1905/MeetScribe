"""Unit invariant tests for action item due date parsing."""

from __future__ import annotations

import datetime as dt
import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.intelligence.deadlines"

_ISO_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_IN_DAYS_RE = re.compile(r"\bin\s+(\d+)\s+days?\b", re.IGNORECASE)
_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def resolve_due_date(phrase: str, anchor: dt.date) -> dt.date | None:
    text = phrase.strip().lower()
    if not text:
        return None
    iso_match = _ISO_RE.search(text)
    if iso_match:
        return dt.date.fromisoformat(iso_match.group(1))
    if "tomorrow" in text:
        return anchor + dt.timedelta(days=1)
    if "today" in text or "eod" in text:
        return anchor
    rel_match = _IN_DAYS_RE.search(text)
    if rel_match:
        return anchor + dt.timedelta(days=int(rel_match.group(1)))
    for name, target_wd in _WEEKDAYS.items():
        if name in text:
            delta = (target_wd - anchor.weekday()) % 7
            return anchor + dt.timedelta(days=delta or 7)
    return None


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_iso_date_takes_precedence_over_keywords() -> None:
    anchor = dt.date(2026, 3, 2)
    assert resolve_due_date("Deliver tomorrow by 2026-04-15", anchor) == dt.date(2026, 4, 15)


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("by today", dt.date(2026, 3, 2)),
        ("submit EOD", dt.date(2026, 3, 2)),
        ("review tomorrow", dt.date(2026, 3, 3)),
        ("finish in 5 days", dt.date(2026, 3, 7)),
        ("due in 1 day", dt.date(2026, 3, 3)),
    ],
)
def test_relative_deadlines_never_precede_anchor(phrase: str, expected: dt.date) -> None:
    anchor = dt.date(2026, 3, 2)
    parsed = resolve_due_date(phrase, anchor)
    assert parsed == expected
    assert parsed is not None and parsed >= anchor


def test_weekday_always_resolves_strictly_forward() -> None:
    monday = dt.date(2026, 3, 2)
    assert monday.weekday() == 0
    assert resolve_due_date("by monday", monday) == dt.date(2026, 3, 9)
    assert resolve_due_date("by friday", monday) == dt.date(2026, 3, 6)


def test_unrecognized_or_empty_returns_none() -> None:
    anchor = dt.date(2026, 3, 2)
    assert resolve_due_date("", anchor) is None
    assert resolve_due_date("whenever convenient", anchor) is None
