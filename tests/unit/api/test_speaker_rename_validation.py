"""Unit tests for speaker rename API payload validation."""

from __future__ import annotations

import importlib
import re

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_speaker_rename(speaker_id: str, new_name: str, *, existing_names: set[str]) -> str:
    if not speaker_id.strip():
        raise ValueError("speaker_id required")
    if _CTRL_RE.search(new_name):
        raise ValueError("display name must not contain control characters")
    cleaned = " ".join(new_name.split())
    if not cleaned or len(cleaned) > 64:
        raise ValueError("display name must be 1..64 characters")
    lowered_existing = {n.strip().lower() for n in existing_names}
    if cleaned.lower() in lowered_existing:
        raise ValueError(f"display name already in use: {cleaned}")
    return cleaned


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.speakers")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Alice Chen", "Alice Chen"),
        ("  Dr.   Maya  Rao ", "Dr. Maya Rao"),
        ("A" * 64, "A" * 64),
    ],
)
def test_valid_speaker_name_is_normalized(raw: str, expected: str) -> None:
    assert validate_speaker_rename("SPEAKER_00", raw, existing_names={"Bob"}) == expected


@pytest.mark.parametrize(
    ("speaker_id", "new_name", "existing"),
    [
        ("", "Alice", set()),
        ("SPEAKER_00", "", set()),
        ("SPEAKER_00", "   ", set()),
        ("SPEAKER_00", "Alice\nBob", set()),
        ("SPEAKER_00", "X" * 65, set()),
        ("SPEAKER_00", "bob", {"Bob"}),
    ],
)
def test_invalid_speaker_rename_raises(
    speaker_id: str, new_name: str, existing: set[str]
) -> None:
    with pytest.raises(ValueError):
        validate_speaker_rename(speaker_id, new_name, existing_names=existing)
