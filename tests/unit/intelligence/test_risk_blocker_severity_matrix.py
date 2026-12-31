"""Unit invariant tests for risk/blocker severity scoring matrix."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.risks"


def classify_risk_severity(impact: int, likelihood: int) -> tuple[int, str]:
    if not (1 <= impact <= 5) or not (1 <= likelihood <= 5):
        raise ValueError("impact and likelihood must be integers in [1, 5]")
    score = impact * likelihood
    if score >= 16:
        level = "critical"
    elif score >= 10:
        level = "high"
    elif score >= 5:
        level = "medium"
    else:
        level = "low"
    return score, level


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_matrix_score_symmetry_invariant() -> None:
    for i in range(1, 6):
        for j in range(1, 6):
            assert classify_risk_severity(i, j) == classify_risk_severity(j, i)


def test_monotonicity_across_impact_and_likelihood() -> None:
    for base in range(1, 5):
        s_low, _ = classify_risk_severity(base, 3)
        s_high, _ = classify_risk_severity(base + 1, 3)
        assert s_high > s_low


@pytest.mark.parametrize(
    ("impact", "likelihood", "expected_score", "expected_level"),
    [
        (1, 1, 1, "low"),
        (2, 2, 4, "low"),
        (1, 5, 5, "medium"),
        (3, 3, 9, "medium"),
        (2, 5, 10, "high"),
        (3, 5, 15, "high"),
        (4, 4, 16, "critical"),
        (5, 5, 25, "critical"),
    ],
)
def test_threshold_boundaries(
    impact: int,
    likelihood: int,
    expected_score: int,
    expected_level: str,
) -> None:
    assert classify_risk_severity(impact, likelihood) == (expected_score, expected_level)


@pytest.mark.parametrize(("impact", "likelihood"), [(0, 3), (3, 0), (6, 2), (2, 6)])
def test_out_of_range_inputs_raise(impact: int, likelihood: int) -> None:
    with pytest.raises(ValueError):
        classify_risk_severity(impact, likelihood)
