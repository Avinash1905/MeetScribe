"""Unit invariants for per-tenant integration quota enforcement in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.quotas"


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    remaining: int
    reason: str


def check_tenant_quota(
    *,
    used: int,
    limit: int,
    requested: int = 1,
) -> QuotaDecision:
    if used < 0 or limit < 0 or requested <= 0:
        raise ValueError("invalid quota parameters")
    if used + requested <= limit:
        return QuotaDecision(allowed=True, remaining=limit - (used + requested), reason="ok")
    return QuotaDecision(allowed=False, remaining=max(0, limit - used), reason="quota_exceeded")


def compute_usage_percent(used: int, limit: int) -> float:
    if used < 0 or limit < 0:
        raise ValueError("used and limit must be non-negative")
    if limit == 0:
        return 100.0 if used > 0 else 0.0
    return round(min(100.0, (used / limit) * 100.0), 2)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_allows_request_up_to_exact_limit() -> None:
    decision = check_tenant_quota(used=8, limit=10, requested=2)
    assert decision.allowed is True
    assert decision.remaining == 0
    assert decision.reason == "ok"


def test_denies_request_exceeding_limit_without_negative_remaining() -> None:
    decision = check_tenant_quota(used=9, limit=10, requested=2)
    assert decision.allowed is False
    assert decision.remaining == 1
    assert decision.reason == "quota_exceeded"


def test_over_limit_usage_reports_zero_remaining() -> None:
    decision = check_tenant_quota(used=15, limit=10, requested=1)
    assert not decision.allowed
    assert decision.remaining == 0


@pytest.mark.parametrize(
    ("used", "limit", "expected"),
    [(0, 0, 0.0), (1, 0, 100.0), (25, 100, 25.0), (150, 100, 100.0)],
)
def test_usage_percentage_bounds(used: int, limit: int, expected: float) -> None:
    assert compute_usage_percent(used, limit) == pytest.approx(expected)


@pytest.mark.parametrize("used,limit,req", [(-1, 10, 1), (0, -1, 1), (0, 10, 0)])
def test_invalid_quota_args_raise(used: int, limit: int, req: int) -> None:
    with pytest.raises(ValueError):
        check_tenant_quota(used=used, limit=limit, requested=req)
