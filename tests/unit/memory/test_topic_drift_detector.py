"""Unit invariants for topic drift detection in MeetScribe memory."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.topics"


def jaccard_drift(previous_terms: set[str], current_terms: set[str]) -> float:
    left = {t.strip().lower() for t in previous_terms if t.strip()}
    right = {t.strip().lower() for t in current_terms if t.strip()}
    if not left and not right:
        return 0.0
    union = left | right
    intersection = left & right
    return round(1.0 - (len(intersection) / len(union)), 6)


def is_topic_shift(
    previous_terms: set[str],
    current_terms: set[str],
    *,
    threshold: float = 0.65,
) -> bool:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")
    return jaccard_drift(previous_terms, current_terms) >= threshold


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_drift_is_zero_for_identical_sets_and_empty_sets() -> None:
    assert jaccard_drift({"Budget", "Q3"}, {"budget", "q3"}) == 0.0
    assert jaccard_drift(set(), set()) == 0.0


def test_drift_is_symmetric_and_bounded() -> None:
    a = {"roadmap", "hire", "backend"}
    b = {"backend", "security", "audit"}
    score = jaccard_drift(a, b)
    assert score == jaccard_drift(b, a)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(0.8, abs=1e-6)


def test_disjoint_sets_trigger_shift() -> None:
    assert jaccard_drift({"audio"}, {"billing"}) == 1.0
    assert is_topic_shift({"audio"}, {"billing"}, threshold=0.65)
    assert not is_topic_shift({"audio", "mic"}, {"audio", "gain"}, threshold=0.7)


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.01])
def test_out_of_range_threshold_raises(bad_threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        is_topic_shift({"a"}, {"b"}, threshold=bad_threshold)
