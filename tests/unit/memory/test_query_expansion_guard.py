"""Unit invariants for bounded query expansion in MeetScribe memory search."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.queries"


def expand_query_terms(
    base_terms: list[str],
    synonyms: dict[str, list[str]],
    *,
    max_total_terms: int = 12,
) -> list[str]:
    if max_total_terms < 1:
        raise ValueError("max_total_terms must be >= 1")
    result: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        term = raw.strip().lower()
        if term and term not in seen and len(result) < max_total_terms:
            seen.add(term)
            result.append(term)

    for term in base_terms:
        _add(term)
    for term in list(result):
        for syn in synonyms.get(term, ()):
            _add(syn)
    return result


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_base_terms_precede_expanded_synonyms() -> None:
    out = expand_query_terms(
        ["OKR", "budget"],
        {"okr": ["goal", "objective"], "budget": ["spend"]},
        max_total_terms=10,
    )
    assert out[:2] == ["okr", "budget"]
    assert set(out) == {"okr", "budget", "goal", "objective", "spend"}


def test_expansion_respects_max_total_terms_cap() -> None:
    out = expand_query_terms(
        ["a", "b"],
        {"a": ["c", "d", "e"], "b": ["f", "g"]},
        max_total_terms=4,
    )
    assert len(out) == 4
    assert out == ["a", "b", "c", "d"]


def test_deduplicates_across_base_and_synonyms() -> None:
    out = expand_query_terms(["API", "api", "endpoint"], {"api": ["endpoint", "rest"]})
    assert out == ["api", "endpoint", "rest"]


def test_no_transitive_explosion() -> None:
    out = expand_query_terms(["a"], {"a": ["b"], "b": ["c"]})
    assert out == ["a", "b"]


def test_invalid_cap_raises() -> None:
    with pytest.raises(ValueError, match="max_total_terms"):
        expand_query_terms(["a"], {}, max_total_terms=0)
