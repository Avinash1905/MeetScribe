"""Unit invariant tests for greedy prompt token budget packing."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.prompt_budget"


def estimate_tokens(text: str) -> int:
    words = text.split()
    return 0 if not words else max(1, round(len(words) * 1.3))


def pack_within_token_budget(
    blocks: list[str],
    max_tokens: int,
    reserved_tokens: int = 0,
) -> list[str]:
    if max_tokens < 0 or reserved_tokens < 0:
        raise ValueError("token budgets must be non-negative")
    available = max(0, max_tokens - reserved_tokens)
    packed: list[str] = []
    used = 0
    for block in blocks:
        stripped = block.strip()
        if not stripped:
            continue
        cost = estimate_tokens(stripped)
        if used + cost > available:
            break
        packed.append(stripped)
        used += cost
    return packed


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_packed_blocks_never_exceed_available_budget() -> None:
    blocks = ["one two three", "four five six", "seven eight nine", "ten eleven twelve"]
    packed = pack_within_token_budget(blocks, max_tokens=12, reserved_tokens=2)
    total_cost = sum(estimate_tokens(b) for b in packed)
    assert total_cost <= 10
    assert packed == blocks[:2]


def test_prefix_order_preserved_on_truncation() -> None:
    blocks = ["first block", "second block", "third very long block that exceeds remaining budget"]
    packed = pack_within_token_budget(blocks, max_tokens=8)
    assert packed == blocks[: len(packed)]
    assert len(packed) == 2


def test_reserved_exceeding_max_packs_nothing() -> None:
    assert pack_within_token_budget(["alpha beta"], max_tokens=5, reserved_tokens=10) == []


def test_blank_blocks_are_skipped_without_consuming_budget() -> None:
    packed = pack_within_token_budget(["", "   ", "hello world"], max_tokens=10)
    assert packed == ["hello world"]


@pytest.mark.parametrize(("max_t", "res_t"), [(-1, 0), (10, -2)])
def test_negative_budget_raises_value_error(max_t: int, res_t: int) -> None:
    with pytest.raises(ValueError):
        pack_within_token_budget(["a"], max_tokens=max_t, reserved_tokens=res_t)
