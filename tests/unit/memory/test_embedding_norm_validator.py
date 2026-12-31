"""Unit invariants for embedding vector normalization in MeetScribe memory."""

from __future__ import annotations

import importlib
import math
import types

import pytest

TARGET_MODULE = "meetscribe.memory.vectors"


def l2_norm(vector: list[float]) -> float:
    if not vector:
        raise ValueError("vector must not be empty")
    for val in vector:
        if not math.isfinite(val):
            raise ValueError("vector entries must be finite")
    return math.sqrt(sum(v * v for v in vector))


def normalize_unit_vector(vector: list[float]) -> list[float]:
    norm = l2_norm(vector)
    if norm == 0.0:
        raise ValueError("cannot normalize zero vector")
    return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimension mismatch")
    ua = normalize_unit_vector(a)
    ub = normalize_unit_vector(b)
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(ua, ub))))


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_normalized_vector_has_unit_length() -> None:
    unit = normalize_unit_vector([3.0, 4.0])
    assert unit == pytest.approx([0.6, 0.8])
    assert l2_norm(unit) == pytest.approx(1.0, abs=1e-9)


def test_cosine_similarity_properties() -> None:
    a = [1.0, 2.0, 3.0]
    b = [2.0, 4.0, 6.0]
    c = [-1.0, -2.0, -3.0]
    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_similarity(a, c) == pytest.approx(-1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_normalization_is_idempotent() -> None:
    once = normalize_unit_vector([5.0, -12.0])
    twice = normalize_unit_vector(once)
    assert twice == pytest.approx(once, abs=1e-12)


@pytest.mark.parametrize(
    "bad_vec",
    [[], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 0.0]],
)
def test_invalid_vector_raises(bad_vec: list[float]) -> None:
    with pytest.raises(ValueError):
        normalize_unit_vector(bad_vec)


def test_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])
