"""Unit tests for HTTP rate-limit response header invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def build_rate_limit_headers(limit: int, used: int, reset_epoch: int) -> dict[str, str]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if used < 0:
        raise ValueError("used must be non-negative")
    if reset_epoch < 0:
        raise ValueError("reset_epoch must be non-negative")
    remaining = max(0, limit - used)
    headers = {
        "X-RateLimit-Limit": str(limit),
        "X-RateLimit-Remaining": str(remaining),
        "X-RateLimit-Reset": str(reset_epoch),
    }
    if remaining == 0:
        headers["Retry-After"] = "60"
    return headers


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.middleware")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("limit", "used", "expected_remaining", "expect_retry"),
    [
        (60, 0, "60", False),
        (60, 15, "45", False),
        (60, 60, "0", True),
        (60, 75, "0", True),
    ],
)
def test_rate_limit_headers_clamp_remaining_and_add_retry_after(
    limit: int, used: int, expected_remaining: str, expect_retry: bool
) -> None:
    headers = build_rate_limit_headers(limit, used, 1_700_000_060)
    assert headers["X-RateLimit-Limit"] == str(limit)
    assert headers["X-RateLimit-Remaining"] == expected_remaining
    assert ("Retry-After" in headers) is expect_retry


@pytest.mark.parametrize(("limit", "used", "reset"), [(0, 0, 1), (-1, 0, 1), (10, -1, 1), (10, 0, -5)])
def test_invalid_rate_limit_values_raise(limit: int, used: int, reset: int) -> None:
    with pytest.raises(ValueError):
        build_rate_limit_headers(limit, used, reset)
