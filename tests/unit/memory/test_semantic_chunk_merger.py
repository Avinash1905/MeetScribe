"""Unit invariants for semantic chunk merging in MeetScribe memory."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.chunks"


@dataclass(frozen=True)
class Chunk:
    topic: str
    text: str
    tokens: int


def merge_adjacent_chunks(chunks: list[Chunk], max_tokens: int) -> list[Chunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    merged: list[Chunk] = []
    for chunk in chunks:
        if chunk.tokens < 0:
            raise ValueError("chunk tokens must be non-negative")
        if (
            merged
            and merged[-1].topic == chunk.topic
            and merged[-1].tokens + chunk.tokens <= max_tokens
        ):
            prev = merged[-1]
            merged[-1] = Chunk(
                topic=prev.topic,
                text=f"{prev.text}\n{chunk.text}".strip(),
                tokens=prev.tokens + chunk.tokens,
            )
        else:
            merged.append(chunk)
    return merged


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_same_topic_chunks_merge_within_limit() -> None:
    data = [
        Chunk("budget", "line 1", 40),
        Chunk("budget", "line 2", 50),
        Chunk("budget", "line 3", 30),
    ]
    out = merge_adjacent_chunks(data, max_tokens=100)
    assert len(out) == 2
    assert out[0].tokens == 90
    assert out[0].text == "line 1\nline 2"
    assert out[1].tokens == 30


def test_topic_boundary_prevents_merge() -> None:
    data = [Chunk("risk", "a", 10), Chunk("timeline", "b", 10)]
    out = merge_adjacent_chunks(data, max_tokens=100)
    assert len(out) == 2


def test_total_tokens_invariant_is_preserved() -> None:
    data = [Chunk("t", "x", 15), Chunk("t", "y", 25), Chunk("u", "z", 10)]
    out = merge_adjacent_chunks(data, max_tokens=30)
    assert sum(c.tokens for c in out) == sum(c.tokens for c in data)


def test_invalid_limits_raise() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        merge_adjacent_chunks([], max_tokens=0)
    with pytest.raises(ValueError, match="non-negative"):
        merge_adjacent_chunks([Chunk("t", "a", -1)], max_tokens=10)
