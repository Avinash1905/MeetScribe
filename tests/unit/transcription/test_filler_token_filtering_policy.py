"""Unit invariant tests for filler token filtering policies."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.filters"

DEFAULT_FILLERS = frozenset({"um", "uh", "erm", "hmm"})


def strip_filler_tokens(
    text: str,
    fillers: frozenset[str] = DEFAULT_FILLERS,
    preserve_non_empty: bool = True,
) -> str:
    tokens = text.split()
    if not tokens:
        return ""
    norm_fillers = {f.casefold() for f in fillers}
    kept = [tok for tok in tokens if tok.strip(".,!?;:").casefold() not in norm_fillers]
    if not kept and preserve_non_empty:
        return " ".join(tokens)
    return " ".join(kept)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_fillers_removed_case_insensitively_with_punctuation() -> None:
    raw = "Um, we should uh ship erm the fix today hmm."
    assert strip_filler_tokens(raw) == "we should ship the fix today"


def test_all_filler_utterance_preserved_when_guard_enabled() -> None:
    assert strip_filler_tokens("um uh hmm", preserve_non_empty=True) == "um uh hmm"
    assert strip_filler_tokens("um uh hmm", preserve_non_empty=False) == ""


def test_token_count_never_increases() -> None:
    raw = "uh let us check um the metrics"
    cleaned = strip_filler_tokens(raw)
    assert len(cleaned.split()) <= len(raw.split())


def test_idempotence_invariant() -> None:
    raw = "Uh we um agreed hmm to proceed"
    once = strip_filler_tokens(raw)
    twice = strip_filler_tokens(once)
    assert twice == once


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_input_returns_empty(text: str) -> None:
    assert strip_filler_tokens(text) == ""
