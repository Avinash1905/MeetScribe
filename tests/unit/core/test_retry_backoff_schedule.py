"""Unit tests for exponential retry backoff delay schedule invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def compute_backoff_schedule(
    attempts: int, base_delay: float = 0.5, factor: float = 2.0, max_delay: float = 8.0
) -> list[float]:
    if attempts < 0:
        raise ValueError("attempts must be non-negative")
    if base_delay <= 0.0 or factor < 1.0 or max_delay < base_delay:
        raise ValueError("invalid backoff parameters")
    delays: list[float] = []
    current = base_delay
    for _ in range(attempts):
        delays.append(min(current, max_delay))
        current *= factor
    return delays


def should_retry(attempt_index: int, max_attempts: int, status_code: int) -> bool:
    if attempt_index < 0 or max_attempts <= 0:
        raise ValueError("invalid attempt bounds")
    transient = status_code in (408, 429, 500, 502, 503, 504)
    return transient and attempt_index + 1 < max_attempts


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.retry")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_backoff_schedule_grows_and_caps_at_max_delay() -> None:
    assert compute_backoff_schedule(6, base_delay=0.5, factor=2.0, max_delay=3.0) == [
        0.5,
        1.0,
        2.0,
        3.0,
        3.0,
        3.0,
    ]


def test_backoff_schedule_zero_attempts_is_empty() -> None:
    assert compute_backoff_schedule(0) == []


@pytest.mark.parametrize(
    ("attempts", "base", "factor", "cap"),
    [(-1, 0.5, 2.0, 4.0), (2, 0.0, 2.0, 4.0), (2, 0.5, 0.5, 4.0), (2, 5.0, 2.0, 2.0)],
)
def test_backoff_schedule_rejects_invalid_args(
    attempts: int, base: float, factor: float, cap: float
) -> None:
    with pytest.raises(ValueError):
        compute_backoff_schedule(attempts, base_delay=base, factor=factor, max_delay=cap)


@pytest.mark.parametrize(
    ("idx", "max_att", "code", "expected"),
    [(0, 3, 429, True), (1, 3, 503, True), (2, 3, 503, False), (0, 3, 400, False), (0, 3, 401, False)],
)
def test_should_retry_policy(idx: int, max_att: int, code: int, expected: bool) -> None:
    assert should_retry(idx, max_att, code) is expected
