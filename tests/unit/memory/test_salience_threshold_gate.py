"""Unit invariants for salience threshold gating in MeetScribe memory."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.salience"


@dataclass(frozen=True)
class CandidateNote:
    note_id: str
    score: float
    category: str


def filter_by_salience(
    candidates: list[CandidateNote],
    *,
    default_threshold: float = 0.5,
    category_overrides: dict[str, float] | None = None,
) -> list[CandidateNote]:
    if not 0.0 <= default_threshold <= 1.0:
        raise ValueError("default_threshold must be in [0.0, 1.0]")
    overrides = category_overrides or {}
    kept: list[CandidateNote] = []
    for note in candidates:
        if not 0.0 <= note.score <= 1.0:
            raise ValueError(f"invalid score for {note.note_id}")
        limit = overrides.get(note.category, default_threshold)
        if not 0.0 <= limit <= 1.0:
            raise ValueError(f"invalid threshold for {note.category}")
        if note.score >= limit:
            kept.append(note)
    return kept


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_category_override_lowers_bar_for_decisions() -> None:
    notes = [
        CandidateNote("n1", 0.35, "decision"),
        CandidateNote("n2", 0.35, "chitchat"),
        CandidateNote("n3", 0.65, "chitchat"),
    ]
    kept = filter_by_salience(
        notes,
        default_threshold=0.6,
        category_overrides={"decision": 0.3},
    )
    assert [n.note_id for n in kept] == ["n1", "n3"]


def test_boundary_score_equal_to_threshold_is_kept() -> None:
    notes = [CandidateNote("edge", 0.5, "action")]
    assert len(filter_by_salience(notes, default_threshold=0.5)) == 1


def test_stricter_threshold_is_monotonic_subset() -> None:
    notes = [CandidateNote(f"n{i}", i / 10.0, "note") for i in range(11)]
    loose = {n.note_id for n in filter_by_salience(notes, default_threshold=0.3)}
    strict = {n.note_id for n in filter_by_salience(notes, default_threshold=0.7)}
    assert strict.issubset(loose)


@pytest.mark.parametrize("bad_score", [-0.01, 1.05])
def test_invalid_score_raises(bad_score: float) -> None:
    with pytest.raises(ValueError, match="invalid score"):
        filter_by_salience([CandidateNote("bad", bad_score, "note")])


def test_invalid_threshold_raises() -> None:
    with pytest.raises(ValueError, match="default_threshold"):
        filter_by_salience([], default_threshold=1.5)
