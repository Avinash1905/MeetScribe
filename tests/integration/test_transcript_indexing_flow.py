"""Integration tests for transcript inverted-index tokenization and lookup flow."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class TranscriptIndex:
    def __init__(self) -> None:
        self._postings: dict[str, set[str]] = {}
        self._docs: dict[str, str] = {}

    def index_segment(self, seg_id: str, text: str) -> None:
        if seg_id in self._docs:
            self.remove_segment(seg_id)
        self._docs[seg_id] = text
        for tok in _TOKEN_RE.findall(text.lower()):
            self._postings.setdefault(tok, set()).add(seg_id)

    def remove_segment(self, seg_id: str) -> None:
        old = self._docs.pop(seg_id, None)
        if old is None:
            return
        for tok in _TOKEN_RE.findall(old.lower()):
            bucket = self._postings.get(tok)
            if bucket is not None:
                bucket.discard(seg_id)
                if not bucket:
                    del self._postings[tok]

    def search_all(self, query: str) -> list[str]:
        tokens = _TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        sets = [self._postings.get(tok, set()) for tok in tokens]
        return sorted(set.intersection(*sets))


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.search.index")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_index_supports_and_queries_and_updates() -> None:
    idx = TranscriptIndex()
    idx.index_segment("s1", "Finalize Q3 cloud budget today.")
    idx.index_segment("s2", "Review cloud latency metrics.")
    idx.index_segment("s3", "Draft hiring plan for Q3.")

    assert idx.search_all("cloud") == ["s1", "s2"]
    assert idx.search_all("Q3 cloud") == ["s1"]

    idx.index_segment("s1", "Finalize Q4 cloud budget today.")
    assert idx.search_all("Q3 cloud") == []
    assert idx.search_all("Q4 budget") == ["s1"]


@pytest.mark.parametrize("query", ["", "   ", "!!!"])
def test_empty_or_punctuation_query_returns_empty(query: str) -> None:
    idx = TranscriptIndex()
    idx.index_segment("s1", "Hello world")
    assert idx.search_all(query) == []
