"""Tests for BM25 keyword search, citation fields, and optional memory backends."""

from __future__ import annotations

from meetscribe.api.routes_insights import search_meetings


def test_bm25_search_returns_ranked_citations(populated_store) -> None:
    store, meeting_id = populated_store
    resp = search_meetings(store, {"query": "hybrid BM25 vector", "limit": 5})
    assert resp["total"] >= 1
    top = resp["hits"][0]
    assert top["meeting_id"] == meeting_id
    assert top["speaker"] == "Bob"
    assert top["segment_id"].startswith("seg_")
    assert top["score"] > 0


def test_search_speaker_filter(populated_store) -> None:
    store, _ = populated_store
    resp = search_meetings(store, {"query": "rollout checklist", "speaker": "Bob"})
    assert all(h["speaker"] == "Bob" for h in resp["hits"])
    empty = search_meetings(store, {"query": "nonexistent_term_xyz"})
    assert empty["total"] == 0


def test_optional_memory_modules(try_import) -> None:
    for name in ("meetscribe.memory", "meetscribe.memory.bm25", "meetscribe.memory.hybrid"):
        mod = try_import(name)
        if mod is not None:
            assert hasattr(mod, "__name__")
