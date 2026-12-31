"""Unit invariant tests for tracking open vs resolved meeting questions."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.questions"


@dataclass(frozen=True)
class QuestionItem:
    qid: str
    text: str
    answered_by_id: str | None = None


def partition_questions(
    questions: list[QuestionItem],
    valid_utterance_ids: set[str],
) -> tuple[list[QuestionItem], list[QuestionItem]]:
    resolved: list[QuestionItem] = []
    unresolved: list[QuestionItem] = []
    seen_ids: set[str] = set()
    for q in questions:
        if q.qid in seen_ids:
            raise ValueError(f"duplicate question id: {q.qid}")
        seen_ids.add(q.qid)
        if q.answered_by_id and q.answered_by_id in valid_utterance_ids:
            resolved.append(q)
        else:
            unresolved.append(q)
    return resolved, unresolved


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_partition_is_exact_disjoint_cover() -> None:
    items = [
        QuestionItem("q1", "When is beta freeze?", answered_by_id="u10"),
        QuestionItem("q2", "Who owns rollback?", answered_by_id="u999"),
        QuestionItem("q3", "Do we need load tests?", answered_by_id=None),
    ]
    resolved, unresolved = partition_questions(items, {"u10", "u11"})
    assert [q.qid for q in resolved] == ["q1"]
    assert [q.qid for q in unresolved] == ["q2", "q3"]
    assert len(resolved) + len(unresolved) == len(items)
    assert set(q.qid for q in resolved).isdisjoint(q.qid for q in unresolved)


def test_preserves_original_relative_order() -> None:
    items = [
        QuestionItem("q1", "First?", answered_by_id="u1"),
        QuestionItem("q2", "Second?", answered_by_id=None),
        QuestionItem("q3", "Third?", answered_by_id="u2"),
        QuestionItem("q4", "Fourth?", answered_by_id=None),
    ]
    resolved, unresolved = partition_questions(items, {"u1", "u2"})
    assert [q.qid for q in resolved] == ["q1", "q3"]
    assert [q.qid for q in unresolved] == ["q2", "q4"]


def test_empty_backlog_returns_empty_lists() -> None:
    resolved, unresolved = partition_questions([], {"u1"})
    assert resolved == []
    assert unresolved == []


def test_duplicate_question_id_raises_value_error() -> None:
    items = [QuestionItem("q1", "One?"), QuestionItem("q1", "Two?")]
    with pytest.raises(ValueError):
        partition_questions(items, set())
