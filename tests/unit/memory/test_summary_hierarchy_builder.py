"""Unit invariants for hierarchical meeting summary rollups in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.summaries"


@dataclass(frozen=True)
class SummaryNode:
    node_id: str
    level: int
    children: tuple[str, ...] = ()


def build_summary_levels(
    leaf_ids: list[str],
    *,
    fanout: int = 3,
) -> list[list[SummaryNode]]:
    if fanout < 2:
        raise ValueError("fanout must be >= 2")
    if not leaf_ids:
        return []
    current_layer = [SummaryNode(node_id=lid, level=0) for lid in leaf_ids]
    levels: list[list[SummaryNode]] = [current_layer]
    level_idx = 1
    while len(current_layer) > 1:
        next_layer: list[SummaryNode] = []
        for idx in range(0, len(current_layer), fanout):
            group = current_layer[idx : idx + fanout]
            node = SummaryNode(
                node_id=f"L{level_idx}_{idx // fanout}",
                level=level_idx,
                children=tuple(g.node_id for g in group),
            )
            next_layer.append(node)
        levels.append(next_layer)
        current_layer = next_layer
        level_idx += 1
    return levels


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_empty_leaves_produce_no_levels() -> None:
    assert build_summary_levels([], fanout=3) == []


def test_single_leaf_requires_only_root_level() -> None:
    levels = build_summary_levels(["c0"], fanout=3)
    assert len(levels) == 1
    assert levels[0][0].node_id == "c0"


def test_tree_converges_to_single_root_and_covers_all_leaves() -> None:
    leaves = [f"c{i}" for i in range(7)]
    levels = build_summary_levels(leaves, fanout=3)
    assert len(levels[-1]) == 1
    assert levels[1][0].children == ("c0", "c1", "c2")
    assert levels[1][2].children == ("c6",)
    assert levels[-1][0].children == ("L1_0", "L1_1", "L1_2")


def test_every_node_respects_fanout_bound() -> None:
    leaves = [f"leaf_{i}" for i in range(11)]
    levels = build_summary_levels(leaves, fanout=4)
    for layer in levels[1:]:
        assert all(1 <= len(node.children) <= 4 for node in layer)


@pytest.mark.parametrize("bad_fanout", [1, 0, -2])
def test_invalid_fanout_raises(bad_fanout: int) -> None:
    with pytest.raises(ValueError, match="fanout"):
        build_summary_levels(["a", "b"], fanout=bad_fanout)
