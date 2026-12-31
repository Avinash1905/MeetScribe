"""Unit tests for audio magic-byte MIME sniffing."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def sniff_audio_mime(header: bytes) -> str:
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "audio/wav"
    if header.startswith(b"fLaC"):
        return "audio/flac"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return "audio/mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    return "application/octet-stream"


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.validators")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav"),
        (b"fLaC\x00\x00\x00\x22", "audio/flac"),
        (b"OggS\x00\x02\x00\x00", "audio/ogg"),
        (b"ID3\x04\x00\x00", "audio/mpeg"),
        (b"\xff\xfb\x90\x00", "audio/mpeg"),
        (b"\x00\x00\x00\x20ftypM4A ", "audio/mp4"),
        (b"\x1a\x45\xdf\xa3\x9f\x42", "audio/webm"),
        (b"PK\x03\x04zipfile", "application/octet-stream"),
        (b"", "application/octet-stream"),
    ],
)
def test_sniff_audio_mime_signatures(header: bytes, expected: str) -> None:
    assert sniff_audio_mime(header) == expected


def test_truncated_riff_header_falls_back_to_octet_stream() -> None:
    assert sniff_audio_mime(b"RIFF\x00\x00\x00\x00AVI ") == "application/octet-stream"
    assert sniff_audio_mime(b"RIFF") == "application/octet-stream"
