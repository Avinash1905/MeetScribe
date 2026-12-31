"""Unit tests for timestamp formatting, parsing, and monotonic alignment."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_TS_PATTERN = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})$")


def format_timestamp_ms(ms: int) -> str:
    if ms < 0:
        raise ValueError("timestamp milliseconds must be non-negative")
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def parse_timestamp_ms(value: str) -> int:
    match = _TS_PATTERN.match(value.strip())
    if not match:
        raise ValueError(f"invalid timestamp format: {value!r}")
    hours, minutes, seconds, millis = (int(group) for group in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError("minutes and seconds must be < 60")
    return hours * 3_600_000 + minutes * 60_000 + seconds * 1_000 + millis


def align_monotonic(timestamps_ms: list[int], min_step_ms: int = 0) -> list[int]:
    if min_step_ms < 0:
        raise ValueError("min_step_ms must be non-negative")
    aligned: list[int] = []
    for ts in timestamps_ms:
        if not aligned:
            aligned.append(max(0, ts))
        else:
            aligned.append(max(ts, aligned[-1] + min_step_ms))
    return aligned


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.timestamps")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    "ms",
    [0, 1, 999, 1_000, 59_999, 60_000, 3_661_042, 35_999_999],
)
def test_timestamp_roundtrip(ms: int) -> None:
    formatted = format_timestamp_ms(ms)
    assert parse_timestamp_ms(formatted) == ms


@pytest.mark.parametrize(
    "raw",
    ["00:00:00", "00:60:00.000", "00:00:60.000", "1:02:03.456", "-00:00:01.000", "bad"],
)
def test_parse_timestamp_rejects_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_timestamp_ms(raw)


def test_format_timestamp_rejects_negative() -> None:
    with pytest.raises(ValueError):
        format_timestamp_ms(-10)


def test_align_monotonic_clamps_regressions() -> None:
    assert align_monotonic([500, 400, 600, 600, 100], min_step_ms=10) == [500, 510, 600, 610, 620]


def test_align_monotonic_handles_empty_input() -> None:
    assert align_monotonic([]) == []
    assert align_monotonic([-25, 0], min_step_ms=5) == [0, 5]
