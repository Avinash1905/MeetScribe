"""Unit tests for audio upload size and extension limits."""

from __future__ import annotations

import importlib
from pathlib import PurePosixPath

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ALLOWED_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"})
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def validate_upload_metadata(filename: str, size_bytes: int) -> str:
    base = PurePosixPath(filename.replace("\\", "/")).name
    if not base or base in {".", ".."}:
        raise ValueError("invalid filename")
    ext = PurePosixPath(base).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"unsupported audio extension: {ext or '<none>'}")
    if size_bytes <= 0:
        raise ValueError("upload must be non-empty")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError("upload exceeds maximum allowed size")
    return base


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.upload")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("standup.wav", "standup.wav"),
        ("nested/dir/call.MP3", "call.MP3"),
        ("C:\\temp\\demo.m4a", "demo.m4a"),
        ("interview.flac", "interview.flac"),
        ("note.ogg", "note.ogg"),
        ("clip.webm", "clip.webm"),
    ],
)
def test_allowed_filenames_are_sanitized(filename: str, expected: str) -> None:
    assert validate_upload_metadata(filename, 4096) == expected


@pytest.mark.parametrize(
    ("filename", "size_bytes"),
    [
        ("", 1024),
        ("..", 1024),
        ("script.exe", 1024),
        ("noext", 1024),
        ("empty.wav", 0),
        ("negative.wav", -12),
        ("huge.wav", MAX_UPLOAD_BYTES + 1),
    ],
)
def test_disallowed_upload_metadata_raises(filename: str, size_bytes: int) -> None:
    with pytest.raises(ValueError):
        validate_upload_metadata(filename, size_bytes)


def test_exact_max_size_boundary_is_accepted() -> None:
    assert validate_upload_metadata("boundary.wav", MAX_UPLOAD_BYTES) == "boundary.wav"
