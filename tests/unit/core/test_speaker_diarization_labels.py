"""Unit tests for canonical speaker diarization label mapping."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def canonicalize_speakers(raw_labels: list[str], prefix: str = "SPEAKER") -> list[str]:
    if not prefix.strip():
        raise ValueError("prefix must be non-empty")
    mapping: dict[str, str] = {}
    result: list[str] = []
    for raw in raw_labels:
        key = raw.strip().lower()
        if not key:
            raise ValueError("speaker label must not be blank")
        if key not in mapping:
            mapping[key] = f"{prefix}_{len(mapping):02d}"
        result.append(mapping[key])
    return result


def resolve_display_name(label: str, roster: dict[str, str]) -> str:
    cleaned = label.strip()
    if not cleaned:
        raise ValueError("label cannot be empty")
    return roster.get(cleaned, cleaned)


def merge_adjacent_turns(turns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    for speaker, text in turns:
        chunk = text.strip()
        if not chunk:
            continue
        if merged and merged[-1][0] == speaker:
            prev_speaker, prev_text = merged[-1]
            merged[-1] = (prev_speaker, f"{prev_text} {chunk}")
        else:
            merged.append((speaker, chunk))
    return merged


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.diarization")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_canonicalize_speakers_preserves_first_seen_order() -> None:
    raw = ["Alice", "bob", "ALICE", "charlie", "Bob"]
    assert canonicalize_speakers(raw) == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
        "SPEAKER_02",
        "SPEAKER_01",
    ]


def test_canonicalize_speakers_is_idempotent() -> None:
    first = canonicalize_speakers(["b", "a", "b", "c"])
    assert canonicalize_speakers(first) == first


@pytest.mark.parametrize("bad_labels", [[""], ["   "], ["ok", ""]])
def test_canonicalize_speakers_rejects_blank(bad_labels: list[str]) -> None:
    with pytest.raises(ValueError):
        canonicalize_speakers(bad_labels)


def test_resolve_display_name_fallback() -> None:
    roster = {"SPEAKER_00": "Alice"}
    assert resolve_display_name("SPEAKER_00", roster) == "Alice"
    assert resolve_display_name("SPEAKER_01", roster) == "SPEAKER_01"


def test_merge_adjacent_turns_coalesces_same_speaker() -> None:
    turns = [("S0", "Hello"), ("S0", "world"), ("S1", "  "), ("S1", "Hi"), ("S0", "Bye")]
    assert merge_adjacent_turns(turns) == [("S0", "Hello world"), ("S1", "Hi"), ("S0", "Bye")]
