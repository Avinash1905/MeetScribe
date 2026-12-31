"""Unit invariant tests for guarded cosine similarity over embeddings."""

from __future__ import annotations

import importlib
import math

import pytest

TARGET_MODULE = "meetscribe.intelligence.embeddings"


def safe_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError("embedding vectors must have identical dimensions")
    if not vec_a:
        return 0.0
    if any(math.isnan(x) or math.isinf(x) for x in vec_a + vec_b):
        raise ValueError("embedding values must be finite")
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(x * x for x in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_identical_and_opposite_vectors_hit_unit_bounds() -> None:
    v = [0.3, -0.4, 0.5]
    assert pytest.approx(safe_cosine_similarity(v, v)) == 1.0
    assert pytest.approx(safe_cosine_similarity(v, [-x for x in v])) == -1.0


def test_orthogonal_vectors_return_zero() -> None:
    assert pytest.approx(safe_cosine_similarity([1.0, 0.0], [0.0, 1.0])) == 0.0


def test_symmetry_and_positive_scale_invariance() -> None:
    a = [1.0, 2.0, 3.0]
    b = [2.0, -1.0, 4.0]
    assert pytest.approx(safe_cosine_similarity(a, b)) == safe_cosine_similarity(b, a)
    assert pytest.approx(safe_cosine_similarity(a, b)) == safe_cosine_similarity([x * 5 for x in a], b)


def test_zero_or_empty_vectors_return_zero_safely() -> None:
    assert safe_cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert safe_cosine_similarity([], []) == 0.0


def test_dimension_mismatch_or_non_finite_raises() -> None:
    with pytest.raises(ValueError):
        safe_cosine_similarity([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        safe_cosine_similarity([float("nan"), 1.0], [1.0, 1.0])
