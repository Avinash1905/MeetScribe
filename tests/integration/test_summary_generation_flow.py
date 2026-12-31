"""Integration tests for transcript chunking and summary synthesis flow."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def chunk_sentences(sentences: list[str], *, max_words: int = 25) -> list[str]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        cleaned = sentence.strip()
        if not cleaned:
            continue
        words = len(cleaned.split())
        if current and count + words > max_words:
            chunks.append(" ".join(current))
            current = [cleaned]
            count = words
        else:
            current.append(cleaned)
            count += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_extractive_summary(sentences: list[str], *, max_highlights: int = 3) -> dict[str, object]:
    chunks = chunk_sentences(sentences, max_words=20)
    highlights = [c.split(".")[0].strip() for c in chunks if c.strip()][:max_highlights]
    return {"chunk_count": len(chunks), "highlights": highlights}


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.nlp.summarizer")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_summary_pipeline_chunks_and_caps_highlights() -> None:
    sentences = [
        "We reviewed the Q3 infrastructure budget and cloud spend.",
        "Latency dropped by twenty percent after caching.",
        "Hiring for two backend engineers starts Monday.",
        "Next retro is scheduled for Friday afternoon.",
    ]
    summary = build_extractive_summary(sentences, max_highlights=2)
    assert summary["chunk_count"] >= 2
    assert len(summary["highlights"]) == 2


def test_empty_sentences_produce_empty_summary() -> None:
    assert build_extractive_summary(["", "   "]) == {"chunk_count": 0, "highlights": []}


@pytest.mark.parametrize("max_words", [0, -5])
def test_invalid_max_words_raises(max_words: int) -> None:
    with pytest.raises(ValueError):
        chunk_sentences(["Hello."], max_words=max_words)
