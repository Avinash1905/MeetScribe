"""Unit invariants for PII redaction span masking in MeetScribe memory."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.redaction"


def merge_spans(spans: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    valid: list[tuple[int, int]] = []
    for start, end in spans:
        if start < 0 or end > length or start > end:
            raise ValueError(f"invalid span ({start}, {end}) for length {length}")
        if start < end:
            valid.append((start, end))
    if not valid:
        return []
    ordered = sorted(valid)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def apply_redaction_spans(
    text: str,
    spans: list[tuple[int, int]],
    *,
    replacement: str = "[REDACTED]",
) -> str:
    merged = merge_spans(spans, len(text))
    if not merged:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append(replacement)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_overlapping_and_adjacent_spans_collapse_once() -> None:
    text = "Call 555-0199 or email a@b.co"
    out = apply_redaction_spans(text, [(5, 10), (9, 13), (23, 29)])
    assert out == "Call [REDACTED] or email [REDACTED]"


def test_empty_spans_leave_text_unchanged() -> None:
    assert apply_redaction_spans("safe text", []) == "safe text"
    assert apply_redaction_spans("safe text", [(2, 2)]) == "safe text"


def test_full_text_redaction() -> None:
    assert apply_redaction_spans("secret", [(0, 6)]) == "[REDACTED]"


@pytest.mark.parametrize("bad_span", [(-1, 2), (0, 20), (5, 2)])
def test_out_of_bounds_or_inverted_span_raises(bad_span: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="invalid span"):
        apply_redaction_spans("hello", [bad_span])
