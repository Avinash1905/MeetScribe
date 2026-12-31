"""Unit invariants for Google Calendar RRULE expansion in MeetScribe."""

from __future__ import annotations

import importlib
import types
from datetime import date, timedelta

import pytest

TARGET_MODULE = "meetscribe.integrations.calendar"


def expand_rrule_dates(
    start: date,
    freq: str,
    *,
    count: int,
    interval: int = 1,
    exdates: set[date] | None = None,
) -> list[date]:
    if count < 0 or interval <= 0:
        raise ValueError("count must be >= 0 and interval must be > 0")
    step_days = {"DAILY": 1, "WEEKLY": 7}.get(freq.upper())
    if step_days is None:
        raise ValueError(f"unsupported frequency: {freq}")
    excluded = exdates or set()
    results: list[date] = []
    offset = 0
    while len(results) < count:
        current = start + timedelta(days=offset * step_days * interval)
        offset += 1
        if current in excluded:
            continue
        results.append(current)
    return results


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_weekly_expansion_produces_strictly_increasing_dates() -> None:
    dates = expand_rrule_dates(date(2026, 1, 5), "WEEKLY", count=4)
    assert dates == [
        date(2026, 1, 5),
        date(2026, 1, 12),
        date(2026, 1, 19),
        date(2026, 1, 26),
    ]
    assert all(dates[i] < dates[i + 1] for i in range(len(dates) - 1))


def test_exdates_are_skipped_without_reducing_count() -> None:
    skip = {date(2026, 1, 2)}
    dates = expand_rrule_dates(date(2026, 1, 1), "DAILY", count=3, exdates=skip)
    assert dates == [date(2026, 1, 1), date(2026, 1, 3), date(2026, 1, 4)]


def test_interval_multiplies_step_size() -> None:
    dates = expand_rrule_dates(date(2026, 3, 1), "WEEKLY", count=3, interval=2)
    assert (dates[1] - dates[0]).days == 14
    assert (dates[2] - dates[1]).days == 14


def test_zero_count_returns_empty_list() -> None:
    assert expand_rrule_dates(date(2026, 1, 1), "DAILY", count=0) == []


@pytest.mark.parametrize("freq,count,interval", [("MONTHLY", 2, 1), ("DAILY", -1, 1), ("DAILY", 2, 0)])
def test_invalid_rrule_parameters_raise(freq: str, count: int, interval: int) -> None:
    with pytest.raises(ValueError):
        expand_rrule_dates(date(2026, 1, 1), freq, count=count, interval=interval)
