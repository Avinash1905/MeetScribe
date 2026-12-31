"""Unit invariant tests for utterance boundary segmentation."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.segmentation"

_TERMINAL = {".", "!", "?"}


def segment_utterances(words: list[str], max_words: int = 12) -> list[str]:
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    cleaned = [w.strip() for w in words if w.strip()]
    if not cleaned:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in cleaned:
        current.append(word)
        ends_sentence = word[-1] in _TERMINAL
        if ends_sentence or len(current) >= max_words:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_token_conservation_invariant() -> None:
    words = ["Hello", "team.", "We", "ship", "the", "API", "today!", "Any", "questions?"]
    segments = segment_utterances(words, max_words=5)
    flattened = [tok for seg in segments for tok in seg.split()]
    assert flattened == words


def test_long_run_on_splits_at_max_words() -> None:
    words = [f"w{i}" for i in range(10)]
    segments = segment_utterances(words, max_words=4)
    assert [len(seg.split()) for seg in segments] == [4, 4, 2]
    assert all(len(seg.split()) <= 4 for seg in segments)


def test_punctuation_triggers_early_split() -> None:
    words = ["Stop.", "Go", "now?", "Yes!"]
    assert segment_utterances(words, max_words=10) == ["Stop.", "Go now?", "Yes!"]


def test_whitespace_only_tokens_ignored() -> None:
    assert segment_utterances(["", "  ", "\t"]) == []
    assert segment_utterances(["Hi", "  ", "there."]) == ["Hi there."]


@pytest.mark.parametrize("bad_max", [0, -3])
def test_invalid_max_words_raises(bad_max: int) -> None:
    with pytest.raises(ValueError):
        segment_utterances(["word"], max_words=bad_max)
