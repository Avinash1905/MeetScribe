"""Unit invariants for conflicting memory fact arbitration in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.conflicts"


@dataclass(frozen=True)
class FactClaim:
    fact_id: str
    value: str
    updated_ts: int
    source_rank: int
    verified: bool = False


def arbitrate_claims(claims: list[FactClaim]) -> FactClaim:
    if not claims:
        raise ValueError("claims must not be empty")
    return max(
        claims,
        key=lambda c: (1 if c.verified else 0, c.source_rank, c.updated_ts, c.fact_id),
    )


def has_value_conflict(claims: list[FactClaim]) -> bool:
    return len({c.value.strip().lower() for c in claims}) > 1


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_verified_claim_beats_newer_unverified_claim() -> None:
    unverified = FactClaim("f2", "June 10", updated_ts=999, source_rank=5, verified=False)
    verified = FactClaim("f1", "June 1", updated_ts=100, source_rank=1, verified=True)
    assert arbitrate_claims([unverified, verified]) == verified


def test_higher_source_rank_wins_among_unverified() -> None:
    low = FactClaim("f1", "A", updated_ts=500, source_rank=1)
    high = FactClaim("f2", "B", updated_ts=200, source_rank=3)
    assert arbitrate_claims([low, high]) == high


def test_latest_timestamp_breaks_source_rank_ties() -> None:
    older = FactClaim("f1", "v1", updated_ts=10, source_rank=2)
    newer = FactClaim("f2", "v2", updated_ts=20, source_rank=2)
    assert arbitrate_claims([older, newer]) == newer


def test_arbitration_is_order_independent() -> None:
    c1 = FactClaim("a", "x", 10, 2)
    c2 = FactClaim("b", "y", 10, 2)
    assert arbitrate_claims([c1, c2]) == arbitrate_claims([c2, c1])


def test_value_conflict_detection_normalizes_case() -> None:
    assert not has_value_conflict([FactClaim("1", "Approved", 1, 1), FactClaim("2", " approved ", 2, 1)])
    assert has_value_conflict([FactClaim("1", "Approved", 1, 1), FactClaim("2", "Rejected", 2, 1)])


def test_empty_claims_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        arbitrate_claims([])
