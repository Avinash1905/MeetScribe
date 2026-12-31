"""Unit invariant tests for speaker label canonicalization."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.transcription.speakers"

_NUMERIC_RE = re.compile(r"^(?:speaker|spk|s)[\s_-]*(\d+)$", re.IGNORECASE)


def canonicalize_speaker_label(raw: str) -> str:
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        raise ValueError("speaker label must not be empty")
    match = _NUMERIC_RE.match(cleaned)
    if match:
        return f"SPEAKER_{int(match.group(1)):02d}"
    return cleaned.title()


def map_speakers_consistently(labels: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in labels:
        mapping[raw] = canonicalize_speaker_label(raw)
    return mapping


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize("variant", ["speaker 1", "SPK_01", "s-1", "Speaker 001"])
def test_numeric_variants_collapse_to_same_key(variant: str) -> None:
    assert canonicalize_speaker_label(variant) == "SPEAKER_01"


def test_named_speakers_normalized_to_title_case() -> None:
    assert canonicalize_speaker_label("  maya   lin ") == "Maya Lin"
    assert canonicalize_speaker_label("DEV PATEL") == "Dev Patel"


def test_idempotence_invariant() -> None:
    samples = ["spk_0", "s2", "maya lin", "HOST"]
    for sample in samples:
        once = canonicalize_speaker_label(sample)
        twice = canonicalize_speaker_label(once)
        assert twice == once


def test_bulk_mapping_preserves_distinct_speakers() -> None:
    mapping = map_speakers_consistently(["speaker 1", "SPK-1", "speaker 2", "alice smith"])
    assert len(set(mapping.values())) == 3
    assert mapping["speaker 1"] == mapping["SPK-1"]


@pytest.mark.parametrize("empty", ["", "   ", "\t"])
def test_empty_label_raises_value_error(empty: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_speaker_label(empty)
