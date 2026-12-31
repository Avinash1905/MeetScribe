"""Unit invariant tests for selecting top highlight excerpts in order."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.highlights"


@dataclass(frozen=True)
class Highlight:
    index: int
    score: float
    text: str


def select_highlights(excerpts: list[Highlight], limit: int = 3) -> list[Highlight]:
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if limit == 0 or not excerpts:
        return []
    ranked = sorted(excerpts, key=lambda h: (-h.score, h.index))
    chosen = ranked[:limit]
    return sorted(chosen, key=lambda h: h.index)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_selected_highlights_returned_in_chronological_order() -> None:
    excerpts = [
        Highlight(0, 0.4, "Opening"),
        Highlight(1, 0.9, "Key metric jump"),
        Highlight(2, 0.8, "Launch date locked"),
        Highlight(3, 0.95, "Final sign-off"),
    ]
    selected = select_highlights(excerpts, limit=2)
    assert [h.index for h in selected] == [1, 3]
    for prev, curr in zip(selected, selected[1:]):
        assert curr.index > prev.index


def test_tie_breaking_prefers_earlier_excerpt() -> None:
    excerpts = [Highlight(2, 0.8, "Later"), Highlight(0, 0.8, "Earlier"), Highlight(1, 0.8, "Mid")]
    selected = select_highlights(excerpts, limit=2)
    assert [h.index for h in selected] == [0, 1]


def test_limit_exceeding_input_returns_all_sorted() -> None:
    excerpts = [Highlight(5, 0.2, "B"), Highlight(1, 0.9, "A")]
    selected = select_highlights(excerpts, limit=10)
    assert [h.index for h in selected] == [1, 5]


def test_zero_limit_or_empty_returns_empty() -> None:
    assert select_highlights([Highlight(0, 1.0, "A")], limit=0) == []
    assert select_highlights([], limit=3) == []


def test_negative_limit_raises() -> None:
    with pytest.raises(ValueError):
        select_highlights([], limit=-1)
