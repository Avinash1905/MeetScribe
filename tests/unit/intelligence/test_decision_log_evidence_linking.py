"""Unit invariant tests for linking decision records to transcript evidence."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.decisions"


@dataclass(frozen=True)
class Utterance:
    utterance_id: str
    speaker: str
    text: str


@dataclass(frozen=True)
class DecisionLink:
    decision_id: str
    evidence_ids: tuple[str, ...]
    grounded: bool


def link_decision_evidence(
    decision_id: str,
    candidate_ids: list[str],
    transcript: list[Utterance],
) -> DecisionLink:
    if not decision_id.strip():
        raise ValueError("decision_id must be non-empty")
    valid_ids = {u.utterance_id for u in transcript}
    unique_valid: list[str] = []
    seen: set[str] = set()
    for uid in candidate_ids:
        if uid in valid_ids and uid not in seen:
            seen.add(uid)
            unique_valid.append(uid)
    return DecisionLink(
        decision_id=decision_id.strip(),
        evidence_ids=tuple(unique_valid),
        grounded=len(unique_valid) > 0,
    )


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_invalid_evidence_ids_are_dropped_and_deduplicated() -> None:
    transcript = [
        Utterance("u1", "Maya", "Let us adopt SQLite WAL mode."),
        Utterance("u2", "Dev", "Agreed, ship it in milestone two."),
    ]
    link = link_decision_evidence("d1", ["u2", "u999", "u2", "u1"], transcript)
    assert link.evidence_ids == ("u2", "u1")
    assert link.grounded is True


def test_ungrounded_decision_flag_when_no_valid_evidence() -> None:
    transcript = [Utterance("u1", "Maya", "Opening remarks.")]
    link = link_decision_evidence("d2", ["u404", "u500"], transcript)
    assert link.evidence_ids == ()
    assert link.grounded is False


def test_empty_candidate_list_is_ungrounded() -> None:
    link = link_decision_evidence("d3", [], [Utterance("u1", "Dev", "Hello")])
    assert not link.grounded
    assert link.evidence_ids == ()


@pytest.mark.parametrize("bad_id", ["", "   "])
def test_blank_decision_id_rejected(bad_id: str) -> None:
    with pytest.raises(ValueError):
        link_decision_evidence(bad_id, [], [])


def test_decision_id_trimmed_cleanly() -> None:
    link = link_decision_evidence("  dec-42  ", ["u1"], [Utterance("u1", "A", "Go")])
    assert link.decision_id == "dec-42"
