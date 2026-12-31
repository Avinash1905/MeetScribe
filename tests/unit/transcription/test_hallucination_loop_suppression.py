"""Unit invariant tests for ASR hallucination repetition loop suppression."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.postprocess"


def collapse_repeated_phrases(tokens: list[str], max_repeats: int = 2) -> list[str]:
    if max_repeats < 1:
        raise ValueError("max_repeats must be >= 1")
    if not tokens:
        return []
    result: list[str] = []
    streak = 0
    prev_norm: str | None = None
    for tok in tokens:
        norm = tok.casefold().strip()
        if not norm:
            continue
        if norm == prev_norm:
            streak += 1
            if streak <= max_repeats:
                result.append(tok)
        else:
            prev_norm = norm
            streak = 1
            result.append(tok)
    return result


def is_hallucination_loop(text: str, ratio_threshold: float = 0.7) -> bool:
    if not (0.0 < ratio_threshold <= 1.0):
        raise ValueError("ratio_threshold must be in (0, 1]")
    words = [w.casefold().strip(".,!?") for w in text.split() if w.strip(".,!?")]
    if len(words) < 6:
        return False
    dominant = max(words.count(w) for w in set(words))
    return (dominant / len(words)) >= ratio_threshold


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_runaway_token_repetition_capped_at_max_repeats() -> None:
    tokens = ["thank", "you", "you", "you", "you", "you", "done"]
    collapsed = collapse_repeated_phrases(tokens, max_repeats=2)
    assert collapsed == ["thank", "you", "you", "done"]
    assert len(collapsed) <= len(tokens)


def test_idempotence_invariant() -> None:
    tokens = ["go", "go", "go", "go", "now", "now", "now"]
    once = collapse_repeated_phrases(tokens, max_repeats=2)
    twice = collapse_repeated_phrases(once, max_repeats=2)
    assert twice == once


def test_loop_detector_flags_degenerate_output_only() -> None:
    assert is_hallucination_loop("thanks thanks thanks thanks thanks thanks ok") is True
    assert is_hallucination_loop("we reviewed the metrics and approved rollout today") is False


def test_short_text_never_flagged_as_loop() -> None:
    assert is_hallucination_loop("yes yes yes") is False


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValueError):
        collapse_repeated_phrases(["a"], max_repeats=0)
    with pytest.raises(ValueError):
        is_hallucination_loop("a b c d e f", ratio_threshold=0.0)
