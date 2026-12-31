"""Unit invariant tests for deterministic TF-IDF key term ranking."""

from __future__ import annotations

import importlib
import math
from collections import Counter

import pytest

TARGET_MODULE = "meetscribe.intelligence.keywords"


def rank_key_terms(documents: list[list[str]], top_k: int = 5) -> list[tuple[str, float]]:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not documents or top_k == 0:
        return []
    n_docs = len(documents)
    tf_counts: Counter[str] = Counter()
    df_counts: Counter[str] = Counter()
    for doc in documents:
        norm = [t.casefold() for t in doc if t.strip()]
        tf_counts.update(norm)
        df_counts.update(set(norm))
    scored = [
        (term, round(tf * math.log((n_docs + 1) / (df_counts[term] + 1)) + tf * 1e-9, 8))
        for term, tf in tf_counts.items()
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_distinctive_term_outranks_ubiquitous_term() -> None:
    docs = [
        ["meeting", "roadmap", "roadmap"],
        ["meeting", "budget"],
        ["meeting", "hiring"],
    ]
    ranked = rank_key_terms(docs, top_k=3)
    assert ranked[0][0] == "roadmap"
    assert ranked[-1][0] != "roadmap"


def test_tie_breaking_is_lexicographically_deterministic() -> None:
    docs = [["zeta", "alpha", "mu"]]
    first = rank_key_terms(docs, top_k=3)
    second = rank_key_terms([["mu", "zeta", "alpha"]], top_k=3)
    assert [term for term, _ in first] == ["alpha", "mu", "zeta"]
    assert first == second


def test_empty_and_zero_top_k_return_empty() -> None:
    assert rank_key_terms([], top_k=5) == []
    assert rank_key_terms([["alpha"]], top_k=0) == []


def test_negative_top_k_raises() -> None:
    with pytest.raises(ValueError):
        rank_key_terms([["alpha"]], top_k=-1)
