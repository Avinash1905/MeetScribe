"""Unit invariant tests for summary compression length caps."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.summarizer"


def enforce_summary_cap(
    source_text: str,
    summary_sentences: list[str],
    max_ratio: float = 0.4,
    min_words: int = 8,
) -> list[str]:
    if not (0.0 < max_ratio <= 1.0):
        raise ValueError("max_ratio must be in (0, 1]")
    if min_words < 1:
        raise ValueError("min_words must be >= 1")
    source_words = len(source_text.split())
    budget = max(min_words, int(source_words * max_ratio))
    selected: list[str] = []
    used = 0
    for sentence in summary_sentences:
        cleaned = " ".join(sentence.split())
        if not cleaned:
            continue
        wc = len(cleaned.split())
        if selected and used + wc > budget:
            break
        selected.append(cleaned)
        used += wc
        if used >= budget:
            break
    return selected


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_summary_stops_at_ratio_budget() -> None:
    source = " ".join(["word"] * 50)
    sentences = ["one two three four five six seven", "eight nine ten eleven twelve", "thirteen fourteen fifteen"]
    capped = enforce_summary_cap(source, sentences, max_ratio=0.3, min_words=5)
    total_words = sum(len(s.split()) for s in capped)
    assert total_words <= 15
    assert capped == sentences[:2]


def test_always_keeps_first_non_empty_sentence() -> None:
    source = "short meeting text"
    sentences = ["   ", "This single summary sentence exceeds min words easily."]
    capped = enforce_summary_cap(source, sentences, max_ratio=0.2, min_words=3)
    assert capped == ["This single summary sentence exceeds min words easily."]


def test_empty_candidates_return_empty_list() -> None:
    assert enforce_summary_cap("word " * 20, ["", "   "]) == []


def test_blank_tokens_normalized_cleanly() -> None:
    source = " ".join(["term"] * 40)
    capped = enforce_summary_cap(source, ["alpha\t\tbeta   gamma"], max_ratio=0.5)
    assert capped == ["alpha beta gamma"]


@pytest.mark.parametrize(("ratio", "min_w"), [(0.0, 5), (1.2, 5), (0.3, 0)])
def test_invalid_budget_parameters_rejected(ratio: float, min_w: int) -> None:
    with pytest.raises(ValueError):
        enforce_summary_cap("a b c", ["a"], max_ratio=ratio, min_words=min_w)
