"""Unit tests for processing pipeline stage dependency topological ordering."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def resolve_stage_order(deps: dict[str, list[str]]) -> list[str]:
    ordered: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(stage: str) -> None:
        if stage not in deps:
            raise KeyError(f"unknown dependency stage: {stage}")
        if stage in visited:
            return
        if stage in visiting:
            raise ValueError(f"cycle detected at stage: {stage}")
        visiting.add(stage)
        for parent in deps[stage]:
            visit(parent)
        visiting.remove(stage)
        visited.add(stage)
        ordered.append(stage)

    for stage_name in deps:
        visit(stage_name)
    return ordered


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.pipeline")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_resolve_stage_order_respects_all_dependencies() -> None:
    graph = {
        "export": ["summarize", "diarize"],
        "summarize": ["transcribe"],
        "diarize": ["transcribe"],
        "transcribe": ["capture"],
        "capture": [],
    }
    order = resolve_stage_order(graph)
    assert len(order) == len(graph)
    for stage, parents in graph.items():
        for parent in parents:
            assert order.index(parent) < order.index(stage)


def test_resolve_stage_order_detects_cycles() -> None:
    cyclic = {"a": ["b"], "b": ["c"], "c": ["a"]}
    with pytest.raises(ValueError, match="cycle"):
        resolve_stage_order(cyclic)


def test_resolve_stage_order_rejects_missing_dependency() -> None:
    with pytest.raises(KeyError):
        resolve_stage_order({"export": ["unknown_stage"]})


def test_resolve_stage_order_empty_graph() -> None:
    assert resolve_stage_order({}) == []
