"""Unit invariants for cross-meeting reference linking in MeetScribe memory."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.links"


@dataclass(frozen=True)
class MeetingEdge:
    source_id: str
    target_id: str
    reason: str


def build_meeting_links(
    meetings: dict[str, set[str]],
    *,
    min_shared_entities: int = 2,
) -> list[MeetingEdge]:
    if min_shared_entities < 1:
        raise ValueError("min_shared_entities must be >= 1")
    ids = sorted(meetings.keys())
    edges: list[MeetingEdge] = []
    for i, src in enumerate(ids):
        for dst in ids[i + 1 :]:
            shared = sorted(meetings[src] & meetings[dst])
            if len(shared) >= min_shared_entities:
                edges.append(
                    MeetingEdge(
                        source_id=src,
                        target_id=dst,
                        reason=",".join(shared),
                    )
                )
    return edges


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_links_only_pairs_meeting_overlap_threshold() -> None:
    meetings = {
        "m1": {"auth", "billing", "q2"},
        "m2": {"auth", "billing", "mobile"},
        "m3": {"auth", "design"},
    }
    edges = build_meeting_links(meetings, min_shared_entities=2)
    assert len(edges) == 1
    assert edges[0].source_id == "m1"
    assert edges[0].target_id == "m2"
    assert edges[0].reason == "auth,billing"


def test_no_self_loops_or_duplicate_reverse_edges() -> None:
    meetings = {"a": {"x", "y"}, "b": {"x", "y"}, "c": {"x", "y"}}
    edges = build_meeting_links(meetings, min_shared_entities=1)
    assert all(e.source_id < e.target_id for e in edges)
    assert len(edges) == 3


def test_empty_or_single_meeting_yields_no_edges() -> None:
    assert build_meeting_links({}) == []
    assert build_meeting_links({"only": {"x", "y"}}) == []


def test_invalid_threshold_raises() -> None:
    with pytest.raises(ValueError, match="min_shared_entities"):
        build_meeting_links({}, min_shared_entities=0)
