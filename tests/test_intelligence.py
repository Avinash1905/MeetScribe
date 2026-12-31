"""Tests for topic extraction, summaries, speaker stats, and action items."""

from __future__ import annotations

import pytest

from meetscribe.api.routes_insights import (
    compute_speaker_stats,
    create_action_item,
    extract_topics,
    generate_summary,
    list_action_items,
    update_action_item,
)


def test_summary_and_decisions_extraction(populated_store) -> None:
    store, meeting_id = populated_store
    summary = generate_summary(store, meeting_id)
    assert summary["meeting_id"] == meeting_id
    assert "4 transcript segments" in summary["overview"]
    assert any("approved" in d.lower() or "agree" in d.lower() for d in summary["decisions"])
    assert len(summary["topics"]) > 0


def test_extract_topics_limit(populated_store) -> None:
    store, meeting_id = populated_store
    topics = extract_topics(store.transcripts[meeting_id], max_topics=3)
    assert len(topics) <= 3
    for topic in topics:
        assert topic["score"] >= 0.0
        assert len(topic["segment_ids"]) >= 1


def test_speaker_stats_sum_to_100_pct(populated_store) -> None:
    store, meeting_id = populated_store
    stats = compute_speaker_stats(store, meeting_id)
    assert stats["total_talk_time_ms"] > 0
    total_pct = sum(s["talk_time_pct"] for s in stats["speakers"])
    assert 99.5 <= total_pct <= 100.5


def test_action_item_lifecycle(populated_store) -> None:
    store, meeting_id = populated_store
    created = create_action_item(store, {"meeting_id": meeting_id, "title": "Ship runbook", "owner": "Carol", "priority": "high"})
    assert created["status"] == "open"
    updated = update_action_item(store, created["id"], {"status": "done"})
    assert updated["status"] == "done"
    done_items = list_action_items(store, meeting_id=meeting_id, status="done")
    assert done_items["total"] == 1
    with pytest.raises(ValueError):
        create_action_item(store, {"meeting_id": meeting_id, "title": "Bad priority", "priority": "urgent"})
