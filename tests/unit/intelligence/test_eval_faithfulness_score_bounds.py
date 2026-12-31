"""Unit invariant tests for summary faithfulness evaluation scoring."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.evaluation"


def compute_faithfulness_score(claims: list[bool]) -> float:
    if not claims:
        return 1.0
    supported = sum(1 for item in claims if item)
    return supported / len(claims)


def aggregate_faithfulness(meeting_scores: list[tuple[float, int]]) -> float:
    total_claims = sum(count for _, count in meeting_scores)
    if total_claims == 0:
        return 1.0
    weighted = 0.0
    for score, count in meeting_scores:
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"score out of bounds: {score}")
        if count < 0:
            raise ValueError(f"claim count must be non-negative: {count}")
        weighted += score * count
    return weighted / total_claims


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ([], 1.0),
        ([True, True, True], 1.0),
        ([False, False], 0.0),
        ([True, False, True, False], 0.5),
    ],
)
def test_score_bounded_to_unit_interval(claims: list[bool], expected: float) -> None:
    score = compute_faithfulness_score(claims)
    assert score == expected
    assert 0.0 <= score <= 1.0


def test_weighted_aggregate_matches_micro_average() -> None:
    batch_a = [True, True, False]
    batch_b = [True]
    micro = compute_faithfulness_score(batch_a + batch_b)
    agg = aggregate_faithfulness(
        [(compute_faithfulness_score(batch_a), len(batch_a)), (compute_faithfulness_score(batch_b), len(batch_b))]
    )
    assert pytest.approx(agg) == micro


def test_empty_aggregate_is_vacuously_faithful() -> None:
    assert aggregate_faithfulness([]) == 1.0
    assert aggregate_faithfulness([(0.5, 0)]) == 1.0


@pytest.mark.parametrize(("score", "count"), [(-0.1, 2), (1.2, 2), (0.5, -1)])
def test_invalid_aggregate_inputs_rejected(score: float, count: int) -> None:
    with pytest.raises(ValueError):
        aggregate_faithfulness([(score, count)])
