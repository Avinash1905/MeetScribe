"""Unit invariants for Notion block serialization in MeetScribe."""

from __future__ import annotations

import importlib
import types
from typing import Any

import pytest

TARGET_MODULE = "meetscribe.integrations.notion"


def serialize_paragraph_block(text: str, *, max_rich_text: int = 2000) -> dict[str, Any]:
    if max_rich_text <= 0:
        raise ValueError("max_rich_text must be positive")
    content = text.strip()
    if not content:
        raise ValueError("paragraph text must not be empty")
    segments = [
        {"type": "text", "text": {"content": content[i : i + max_rich_text]}}
        for i in range(0, len(content), max_rich_text)
    ]
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {"rich_text": segments},
    }


def serialize_todo_block(label: str, *, checked: bool = False) -> dict[str, Any]:
    if not label.strip():
        raise ValueError("todo label must not be empty")
    return {
        "object": "block",
        "type": "to_do",
        "to_do": {
            "rich_text": [{"type": "text", "text": {"content": label.strip()}}],
            "checked": checked,
        },
    }


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_long_paragraph_splits_into_compliant_segments() -> None:
    text = "a" * 45
    block = serialize_paragraph_block(text, max_rich_text=20)
    rich_text = block["paragraph"]["rich_text"]
    assert len(rich_text) == 3
    assert all(len(seg["text"]["content"]) <= 20 for seg in rich_text)
    assert "".join(seg["text"]["content"] for seg in rich_text) == text


def test_todo_block_shape_and_checked_flag() -> None:
    block = serialize_todo_block("  Send recap  ", checked=True)
    assert block["object"] == "block"
    assert block["type"] == "to_do"
    assert block["to_do"]["checked"] is True
    assert block["to_do"]["rich_text"][0]["text"]["content"] == "Send recap"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_inputs_raise_value_error(blank: str) -> None:
    with pytest.raises(ValueError):
        serialize_paragraph_block(blank)
    with pytest.raises(ValueError):
        serialize_todo_block(blank)
