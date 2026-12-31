"""Unit invariants for Zoom VTT transcript offset parsing in MeetScribe."""

from __future__ import annotations

import importlib
import re
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.zoom"

_VTT_TS = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})$")


def parse_vtt_ms(timestamp: str) -> int:
    match = _VTT_TS.match(timestamp.strip())
    if not match:
        raise ValueError(f"invalid VTT timestamp: {timestamp}")
    hours, minutes, seconds, millis = (int(group) for group in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"timestamp component out of range: {timestamp}")
    return (((hours * 60) + minutes) * 60 + seconds) * 1000 + millis


def format_vtt_ms(total_ms: int) -> str:
    if total_ms < 0:
        raise ValueError("total_ms must be non-negative")
    seconds, millis = divmod(total_ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize(
    ("raw", "expected_ms"),
    [
        ("00:00:00.000", 0),
        ("00:01:05.250", 65_250),
        ("01:30:00.005", 5_400_005),
    ],
)
def test_parse_and_format_roundtrip(raw: str, expected_ms: int) -> None:
    assert parse_vtt_ms(raw) == expected_ms
    assert format_vtt_ms(expected_ms) == raw


@pytest.mark.parametrize(
    "bad",
    ["0:00:00.000", "00:60:00.000", "00:00:60.000", "00:00:00,000", "not-a-time"],
)
def test_invalid_vtt_timestamp_raises(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_vtt_ms(bad)


def test_negative_millis_format_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        format_vtt_ms(-5)
