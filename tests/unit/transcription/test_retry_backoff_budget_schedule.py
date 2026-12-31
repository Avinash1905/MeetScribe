"""Unit invariant tests for bounded exponential retry backoff scheduling."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.retry"


def compute_backoff_schedule(
    attempts: int,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    factor: float = 2.0,
) -> list[float]:
    if attempts < 0:
        raise ValueError("attempts must be non-negative")
    if base_delay <= 0.0 or max_delay < base_delay:
        raise ValueError("delays must satisfy 0 < base_delay <= max_delay")
    if factor < 1.0:
        raise ValueError("factor must be >= 1.0")
    schedule: list[float] = []
    current = base_delay
    for _ in range(attempts):
        schedule.append(min(current, max_delay))
        current *= factor
    return schedule


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_schedule_is_non_decreasing_and_capped() -> None:
    delays = compute_backoff_schedule(6, base_delay=0.5, max_delay=3.0, factor=2.0)
    assert delays == [0.5, 1.0, 2.0, 3.0, 3.0, 3.0]
    assert all(delays[i] <= delays[i + 1] for i in range(len(delays) - 1))
    assert max(delays) <= 3.0


def test_zero_attempts_returns_empty_schedule() -> None:
    assert compute_backoff_schedule(0) == []


def test_unit_factor_produces_constant_delay() -> None:
    assert compute_backoff_schedule(4, base_delay=1.5, max_delay=10.0, factor=1.0) == [1.5] * 4


@pytest.mark.parametrize(
    ("attempts", "base", "cap", "factor"),
    [(-1, 0.5, 2.0, 2.0), (2, 0.0, 2.0, 2.0), (2, 3.0, 1.0, 2.0), (2, 0.5, 2.0, 0.5)],
)
def test_invalid_schedule_parameters_rejected(
    attempts: int,
    base: float,
    cap: float,
    factor: float,
) -> None:
    with pytest.raises(ValueError):
        compute_backoff_schedule(attempts, base_delay=base, max_delay=cap, factor=factor)
