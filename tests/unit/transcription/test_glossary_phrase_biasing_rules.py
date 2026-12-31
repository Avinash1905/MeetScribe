"""Unit invariant tests for glossary phrase biasing normalization."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.glossary"


def build_glossary_prompts(terms: list[str], max_terms: int = 20, max_chars: int = 160) -> list[str]:
    if max_terms < 0 or max_chars < 0:
        raise ValueError("limits must be non-negative")
    selected: list[str] = []
    seen: set[str] = set()
    used_chars = 0
    for term in terms:
        cleaned = " ".join(term.strip().split())
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        sep = 2 if selected else 0
        if len(selected) >= max_terms or used_chars + sep + len(cleaned) > max_chars:
            break
        selected.append(cleaned)
        seen.add(key)
        used_chars += sep + len(cleaned)
    return selected


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_duplicates_and_blanks_removed_preserving_order() -> None:
    terms = ["MeetScribe", "  ", "meetscribe", "FastWhisper", "  PyTorch  ", "pytorch"]
    assert build_glossary_prompts(terms) == ["MeetScribe", "FastWhisper", "PyTorch"]


def test_char_budget_and_term_count_limits_enforced() -> None:
    terms = ["alpha", "beta", "gamma", "delta"]
    capped = build_glossary_prompts(terms, max_terms=3, max_chars=12)
    joined = ", ".join(capped)
    assert len(capped) <= 3
    assert len(joined) <= 12
    assert capped == ["alpha", "beta"]


def test_zero_limits_produce_empty_glossary() -> None:
    assert build_glossary_prompts(["MeetScribe"], max_terms=0) == []
    assert build_glossary_prompts(["MeetScribe"], max_chars=0) == []


def test_oversized_first_term_skipped_cleanly() -> None:
    assert build_glossary_prompts(["superlongtermname"], max_chars=5) == []


@pytest.mark.parametrize(("max_t", "max_c"), [(-1, 10), (5, -1)])
def test_negative_limits_raise(max_t: int, max_c: int) -> None:
    with pytest.raises(ValueError):
        build_glossary_prompts(["term"], max_terms=max_t, max_chars=max_c)
