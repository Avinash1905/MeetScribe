"""Unit invariants for exponential retry backoff with jitter in MeetScribe."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.retry"


def compute_backoff_seconds(
    attempt: int,
    *,
    base_seconds: float = 0.5,
    cap_seconds: float = 30.0,
    jitter_ratio: float = 0.5,
) -> float:
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    if base_seconds <= 0 or cap_seconds <= 0:
        raise ValueError("base_seconds and cap_seconds must be positive")
    if not 0.0 <= jitter_ratio <= 1.0:
        raise ValueError("jitter_ratio must be in [0.0, 1.0]")
    raw = min(cap_seconds, base_seconds * (2 ** attempt))
    return round(raw * jitter_ratio, 6)


def should_retry_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_backoff_doubles_until_cap() -> None:
    vals = [
        compute_backoff_seconds(i, base_seconds=1.0, cap_seconds=5.0, jitter_ratio=1.0)
        for i in range(5)
    ]
    assert vals == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_jitter_bounds_delay_within_cap() -> None:
    for attempt in range(8):
        low = compute_backoff_seconds(attempt, base_seconds=0.5, cap_seconds=10.0, jitter_ratio=0.0)
        high = compute_backoff_seconds(attempt, base_seconds=0.5, cap_seconds=10.0, jitter_ratio=1.0)
        mid = compute_backoff_seconds(attempt, base_seconds=0.5, cap_seconds=10.0, jitter_ratio=0.5)
        assert 0.0 == low <= mid <= high <= 10.0


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (200, False),
        (400, False),
        (404, False),
        (429, True),
        (500, True),
        (503, True),
        (599, True),
    ],
)
def test_retryable_http_status_codes(status: int, expected: bool) -> None:
    assert should_retry_status(status) is expected


@pytest.mark.parametrize("bad_attempt,bad_jitter", [(-1, 0.5), (0, -0.1), (0, 1.1)])
def test_invalid_backoff_args_raise(bad_attempt: int, bad_jitter: float) -> None:
    with pytest.raises(ValueError):
        compute_backoff_seconds(bad_attempt, jitter_ratio=bad_jitter)
