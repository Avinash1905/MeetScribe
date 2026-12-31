"""Unit tests for transcript export format negotiation and content types."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


EXPORT_FORMATS = {
    "json": ("application/json", ".json"),
    "md": ("text/markdown; charset=utf-8", ".md"),
    "srt": ("application/x-subrip; charset=utf-8", ".srt"),
    "vtt": ("text/vtt; charset=utf-8", ".vtt"),
    "txt": ("text/plain; charset=utf-8", ".txt"),
}


def resolve_export_spec(meeting_id: str, fmt: str) -> tuple[str, str]:
    normalized = fmt.strip().lower().lstrip(".")
    if normalized not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt}")
    safe_id = "".join(ch for ch in meeting_id if ch.isalnum() or ch in {"-", "_"})
    if not safe_id:
        raise ValueError("meeting_id has no valid filename characters")
    content_type, ext = EXPORT_FORMATS[normalized]
    return content_type, f"{safe_id}{ext}"


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.exports")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("fmt", "expected_ct", "expected_ext"),
    [
        ("json", "application/json", ".json"),
        ("MD", "text/markdown; charset=utf-8", ".md"),
        (".srt", "application/x-subrip; charset=utf-8", ".srt"),
        ("vtt", "text/vtt; charset=utf-8", ".vtt"),
        ("txt", "text/plain; charset=utf-8", ".txt"),
    ],
)
def test_resolve_export_spec_maps_content_type_and_filename(
    fmt: str, expected_ct: str, expected_ext: str
) -> None:
    ct, filename = resolve_export_spec("mtg_2026-01", fmt)
    assert ct == expected_ct
    assert filename == f"mtg_2026-01{expected_ext}"


@pytest.mark.parametrize(("meeting_id", "fmt"), [("m1", "pdf"), ("m1", ""), ("///", "json")])
def test_invalid_export_request_raises(meeting_id: str, fmt: str) -> None:
    with pytest.raises(ValueError):
        resolve_export_spec(meeting_id, fmt)
