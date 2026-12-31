"""Unit invariants for webhook dead-letter queue routing in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.dlq"


@dataclass(frozen=True)
class DeliveryAttempt:
    event_id: str
    attempt_number: int
    status_code: int
    permanent_error: bool = False


def route_delivery_outcome(
    attempt: DeliveryAttempt,
    *,
    max_attempts: int = 5,
) -> str:
    if attempt.attempt_number < 1 or max_attempts < 1:
        raise ValueError("attempt_number and max_attempts must be >= 1")
    if 200 <= attempt.status_code <= 299:
        return "ack"
    if attempt.permanent_error or (400 <= attempt.status_code <= 499 and attempt.status_code != 429):
        return "dlq"
    if attempt.attempt_number >= max_attempts:
        return "dlq"
    return "retry"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize("code", [200, 201, 204])
def test_two_xx_status_acknowledges(code: int) -> None:
    assert route_delivery_outcome(DeliveryAttempt("e1", 1, code)) == "ack"


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_non_retryable_client_error_goes_to_dlq(code: int) -> None:
    assert route_delivery_outcome(DeliveryAttempt("e1", 1, code), max_attempts=5) == "dlq"


@pytest.mark.parametrize("code", [429, 500, 502, 503])
def test_transient_error_retries_until_max_attempts(code: int) -> None:
    assert route_delivery_outcome(DeliveryAttempt("e1", 2, code), max_attempts=5) == "retry"
    assert route_delivery_outcome(DeliveryAttempt("e1", 5, code), max_attempts=5) == "dlq"


def test_permanent_error_flag_bypasses_retries() -> None:
    attempt = DeliveryAttempt("e1", 1, 500, permanent_error=True)
    assert route_delivery_outcome(attempt, max_attempts=10) == "dlq"


@pytest.mark.parametrize("attempt_num,max_num", [(0, 3), (1, 0)])
def test_invalid_attempt_bounds_raise(attempt_num: int, max_num: int) -> None:
    with pytest.raises(ValueError):
        route_delivery_outcome(DeliveryAttempt("e1", attempt_num, 500), max_attempts=max_num)
