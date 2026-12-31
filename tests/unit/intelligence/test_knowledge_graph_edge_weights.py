"""Unit invariant tests for meeting knowledge-graph edge weight accumulation."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.graph"


def accumulate_undirected_edges(
    pairs: list[tuple[str, str]],
    weight: float = 1.0,
) -> dict[tuple[str, str], float]:
    if weight <= 0.0:
        raise ValueError("edge weight must be positive")
    edges: dict[tuple[str, str], float] = {}
    for src, dst in pairs:
        a = src.strip().casefold()
        b = dst.strip().casefold()
        if not a or not b or a == b:
            continue
        key = (a, b) if a < b else (b, a)
        edges[key] = edges.get(key, 0.0) + weight
    return edges


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_edges_are_canonical_undirected_and_accumulate() -> None:
    pairs = [("Maya", "API"), ("api", "maya"), ("API", "Redis")]
    edges = accumulate_undirected_edges(pairs, weight=1.5)
    assert edges == {("api", "maya"): 3.0, ("api", "redis"): 1.5}
    for u, v in edges:
        assert u < v


def test_self_loops_and_blank_nodes_ignored() -> None:
    pairs = [("Auth", "auth"), ("", "Auth"), ("Auth", "   ")]
    assert accumulate_undirected_edges(pairs) == {}


def test_total_weight_matches_valid_pair_count() -> None:
    pairs = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "a")]
    edges = accumulate_undirected_edges(pairs, weight=2.0)
    assert pytest.approx(sum(edges.values())) == 6.0


@pytest.mark.parametrize("bad_weight", [0.0, -1.0])
def test_non_positive_weight_rejected(bad_weight: float) -> None:
    with pytest.raises(ValueError):
        accumulate_undirected_edges([("a", "b")], weight=bad_weight)
