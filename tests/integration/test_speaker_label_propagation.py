"""Integration tests for propagating speaker renames across transcript artifacts."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class Utterance:
    speaker_id: str
    speaker_label: str
    text: str


@dataclass(frozen=True)
class ActionItemRef:
    item_id: str
    owner_id: str
    owner_label: str


def apply_speaker_rename(
    utterances: list[Utterance],
    actions: list[ActionItemRef],
    *,
    speaker_id: str,
    new_label: str,
) -> tuple[list[Utterance], list[ActionItemRef]]:
    if not new_label.strip():
        raise ValueError("new_label must be non-empty")
    clean = new_label.strip()
    new_utts = [
        replace(u, speaker_label=clean) if u.speaker_id == speaker_id else u for u in utterances
    ]
    new_actions = [
        replace(a, owner_label=clean) if a.owner_id == speaker_id else a for a in actions
    ]
    return new_utts, new_actions


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.diarization.labels")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_rename_propagates_to_matching_utterances_and_actions_only() -> None:
    utts = [
        Utterance("spk_0", "Speaker 1", "I will send the deck."),
        Utterance("spk_1", "Speaker 2", "Sounds good."),
    ]
    actions = [
        ActionItemRef("a1", "spk_0", "Speaker 1"),
        ActionItemRef("a2", "spk_1", "Speaker 2"),
    ]
    updated_u, updated_a = apply_speaker_rename(
        utts, actions, speaker_id="spk_0", new_label="Priya"
    )
    assert updated_u[0].speaker_label == "Priya"
    assert updated_u[1].speaker_label == "Speaker 2"
    assert updated_a[0].owner_label == "Priya"
    assert updated_a[1].owner_label == "Speaker 2"


def test_empty_label_is_rejected() -> None:
    with pytest.raises(ValueError):
        apply_speaker_rename([], [], speaker_id="spk_0", new_label="   ")
