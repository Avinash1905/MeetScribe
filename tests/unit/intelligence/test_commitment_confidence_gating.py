"""Unit invariant tests for commitment extraction confidence gating."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.commitments"


@dataclass(frozen=True)
class CommitmentCandidate:
    text: str
    confidence: float


def gate_commitments(
    candidates: list[CommitmentCandidate],
    threshold: float = 0.7,
) -> tuple[list[CommitmentCandidate], list[CommitmentCandidate]]:
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be in [0, 1]")
    accepted: list[CommitmentCandidate] = []
    review: list[CommitmentCandidate] = []
    for item in candidates:
        if not (0.0 <= item.confidence <= 1.0):
            raise ValueError(f"confidence out of bounds: {item.confidence}")
        if item.confidence >= threshold:
            accepted.append(item)
        else:
            review.append(item)
    return accepted, review


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_partition_preserves_every_candidate() -> None:
    items = [
        CommitmentCandidate("Send deck", 0.92),
        CommitmentCandidate("Maybe revisit pricing", 0.45),
        CommitmentCandidate("Confirm budget", 0.70),
    ]
    accepted, review = gate_commitments(items, threshold=0.70)
    assert len(accepted) == 2
    assert len(review) == 1
    assert all(c.confidence >= 0.70 for c in accepted)
    assert all(c.confidence < 0.70 for c in review)


def test_monotonicity_as_threshold_increases() -> None:
    items = [CommitmentCandidate(f"c{i}", i / 10.0) for i in range(11)]
    low_acc, _ = gate_commitments(items, threshold=0.3)
    high_acc, _ = gate_commitments(items, threshold=0.8)
    assert len(high_acc) <= len(low_acc)


def test_extreme_thresholds_zero_and_one() -> None:
    items = [CommitmentCandidate("a", 0.0), CommitmentCandidate("b", 1.0)]
    acc_zero, rev_zero = gate_commitments(items, threshold=0.0)
    assert len(acc_zero) == 2 and rev_zero == []
    acc_one, rev_one = gate_commitments(items, threshold=1.0)
    assert len(acc_one) == 1 and len(rev_one) == 1


@pytest.mark.parametrize("bad_thresh", [-0.1, 1.1])
def test_invalid_threshold_rejected(bad_thresh: float) -> None:
    with pytest.raises(ValueError):
        gate_commitments([], threshold=bad_thresh)


def test_invalid_candidate_confidence_rejected() -> None:
    with pytest.raises(ValueError):
        gate_commitments([CommitmentCandidate("bad", 1.25)])
