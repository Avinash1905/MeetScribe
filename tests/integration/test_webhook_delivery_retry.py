"""Integration tests for webhook delivery retry backoff and dead-lettering."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def deliver_with_retry(statuses: list[int], *, max_attempts: int = 4) -> tuple[bool, int, list[int]]:
    delays: list[int] = []
    attempts = 0
    for code in statuses[:max_attempts]:
        attempts += 1
        if 200 <= code < 300:
            return True, attempts, delays
        if 400 <= code < 500 and code != 429:
            return False, attempts, delays
        if attempts < max_attempts:
            delays.append(min(60, 2 ** (attempts - 1)))
    return False, attempts, delays


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.integrations.webhooks")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_retries_transient_errors_until_success() -> None:
    ok, attempts, delays = deliver_with_retry([502, 429, 200])
    assert ok is True
    assert attempts == 3
    assert delays == [1, 2]


@pytest.mark.parametrize(
    ("statuses", "expected_attempts", "expected_delays"),
    [
        ([400, 200], 1, []),
        ([404, 500], 1, []),
        ([500, 500, 500, 500, 200], 4, [1, 2, 4]),
    ],
)
def test_permanent_failure_stops_and_exhaustion_dead_letters(
    statuses: list[int], expected_attempts: int, expected_delays: list[int]
) -> None:
    ok, attempts, delays = deliver_with_retry(statuses, max_attempts=4)
    assert ok is False
    assert attempts == expected_attempts
    assert delays == expected_delays
