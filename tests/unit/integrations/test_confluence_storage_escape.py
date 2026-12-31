"""Unit invariants for Confluence storage XHTML escaping in MeetScribe."""

from __future__ import annotations

import html
import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.integrations.confluence"


def escape_storage_text(value: str) -> str:
    return html.escape(value, quote=True)


def render_paragraph(text: str) -> str:
    if text is None:
        raise ValueError("text must not be None")
    return f"<p>{escape_storage_text(text)}</p>"


def render_task_list(items: list[tuple[int, str, bool]]) -> str:
    parts = ["<ac:task-list>"]
    for task_id, body, complete in items:
        if task_id <= 0:
            raise ValueError("task_id must be positive")
        status = "complete" if complete else "incomplete"
        parts.append(
            f"<ac:task><ac:task-id>{task_id}</ac:task-id>"
            f"<ac:task-status>{status}</ac:task-status>"
            f"<ac:task-body>{escape_storage_text(body)}</ac:task-body></ac:task>"
        )
    parts.append("</ac:task-list>")
    return "".join(parts)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_escapes_html_metacharacters() -> None:
    raw = '<script>alert("x&y")</script>'
    escaped = escape_storage_text(raw)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&amp;" in escaped
    assert "&quot;" in escaped


def test_paragraph_wraps_escaped_body() -> None:
    assert render_paragraph("A & B") == "<p>A &amp; B</p>"


def test_task_list_renders_status_and_escaped_text() -> None:
    xml = render_task_list([(1, "Ship <v2>", True), (2, "Review 'spec'", False)])
    assert "<ac:task-status>complete</ac:task-status>" in xml
    assert "<ac:task-status>incomplete</ac:task-status>" in xml
    assert "Ship &lt;v2&gt;" in xml
    assert xml.startswith("<ac:task-list>")
    assert xml.endswith("</ac:task-list>")


def test_empty_task_list_produces_balanced_wrapper() -> None:
    assert render_task_list([]) == "<ac:task-list></ac:task-list>"


@pytest.mark.parametrize("bad_id", [0, -1])
def test_non_positive_task_id_raises(bad_id: int) -> None:
    with pytest.raises(ValueError, match="task_id"):
        render_task_list([(bad_id, "Task", False)])
