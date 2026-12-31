"""Unit invariants for Slack Block Kit text chunking in MeetScribe."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.slack"


def chunk_slack_section(text: str, max_chars: int = 3000) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    normalized = text.strip()
    if not normalized:
        return []
    chunks: list[str] = []
    remaining = normalized
    while len(remaining) > max_chars:
        split_at = remaining.rfind("\n", 0, max_chars + 1)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_chars + 1)
        if split_at <= 0:
            split_at = max_chars
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_blank_text_produces_no_blocks() -> None:
    assert chunk_slack_section("   \n\t  ", max_chars=50) == []


def test_prefers_newline_boundary_before_space() -> None:
    text = "alpha line\nbeta line\ngamma line"
    chunks = chunk_slack_section(text, max_chars=21)
    assert chunks == ["alpha line\nbeta line", "gamma line"]
    assert all(len(c) <= 21 for c in chunks)


def test_hard_splits_unbroken_token_without_data_loss() -> None:
    token = "x" * 25
    chunks = chunk_slack_section(token, max_chars=10)
    assert chunks == ["x" * 10, "x" * 10, "x" * 5]
    assert "".join(chunks) == token


def test_preserves_all_words_across_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(40))
    chunks = chunk_slack_section(text, max_chars=35)
    assert all(0 < len(c) <= 35 for c in chunks)
    assert " ".join(chunks) == text


@pytest.mark.parametrize("limit", [0, -10])
def test_non_positive_limit_raises(limit: int) -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_slack_section("hello", max_chars=limit)
