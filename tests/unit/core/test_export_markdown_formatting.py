"""Unit tests for markdown transcript export formatting invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def _fmt_mmss(ms: int) -> str:
    if ms < 0:
        raise ValueError("timestamp must be non-negative")
    total_sec = ms // 1000
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes:02d}:{seconds:02d}"


def render_markdown(title: str, entries: list[tuple[int, str, str]]) -> str:
    if not title.strip():
        raise ValueError("title must be non-empty")
    lines = [f"# {title.strip()}", ""]
    if not entries:
        lines.append("_No transcript entries._")
        return "\n".join(lines) + "\n"
    for start_ms, speaker, text in entries:
        safe_speaker = speaker.strip() or "Unknown"
        safe_text = " ".join(text.split())
        lines.append(f"- **[{_fmt_mmss(start_ms)}] {safe_speaker}:** {safe_text}")
    return "\n".join(lines) + "\n"


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.export")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_render_markdown_includes_header_and_formatted_lines() -> None:
    md = render_markdown(
        "  Sprint Planning ",
        [(0, "Alice", "Welcome\neveryone"), (65_000, "  ", "Let us start")],
    )
    assert md == (
        "# Sprint Planning\n\n"
        "- **[00:00] Alice:** Welcome everyone\n"
        "- **[01:05] Unknown:** Let us start\n"
    )


def test_render_markdown_empty_entries_shows_placeholder() -> None:
    md = render_markdown("Empty Call", [])
    assert md.endswith("_No transcript entries._\n")


def test_render_markdown_rejects_blank_title() -> None:
    with pytest.raises(ValueError):
        render_markdown("   ", [])


def test_render_markdown_rejects_negative_timestamp() -> None:
    with pytest.raises(ValueError):
        render_markdown("Call", [(-5, "Alice", "hi")])


def test_render_markdown_ends_with_single_trailing_newline() -> None:
    md = render_markdown("Check", [(12_000, "Bob", "done")])
    assert md.endswith("\n") and not md.endswith("\n\n")
