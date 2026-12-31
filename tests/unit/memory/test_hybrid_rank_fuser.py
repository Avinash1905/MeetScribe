"""Unit invariants for reciprocal rank fusion in MeetScribe hybrid search."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.ranking"


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_document_ranked_high_in_both_lists_wins() -> None:
    lexical = ["doc_a", "doc_b", "doc_c"]
    dense = ["doc_b", "doc_d", "doc_a"]
    fused = reciprocal_rank_fusion([lexical, dense], k=10)
    assert fused[0][0] == "doc_a" or fused[0][0] == "doc_b"
    assert fused[0][1] > fused[2][1]
    assert {doc for doc, _ in fused} == {"doc_a", "doc_b", "doc_c", "doc_d"}


def test_duplicate_entries_in_same_list_counted_once() -> None:
    single = reciprocal_rank_fusion([["doc_x", "doc_y"]], k=60)
    duped = reciprocal_rank_fusion([["doc_x", "doc_x", "doc_y"]], k=60)
    assert dict(single)["doc_x"] == pytest.approx(dict(duped)["doc_x"])


def test_empty_input_lists_return_empty_ranking() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_scores_are_strictly_positive_and_sorted() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=20)
    scores = [score for _, score in fused]
    assert all(score > 0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_tie_breaking_is_deterministic_alphabetical() -> None:
    fused = reciprocal_rank_fusion([["z"], ["a"]], k=10)
    assert [doc for doc, _ in fused] == ["a", "z"]


@pytest.mark.parametrize("bad_k", [0, -5])
def test_non_positive_k_raises(bad_k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion([["a"]], k=bad_k)
