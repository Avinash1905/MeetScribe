"""DAG-based post-meeting workflow orchestration engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable, Mapping

from meetscribe.integrations.base import IntegrationContext

NodeAction = Callable[[IntegrationContext, Mapping[str, Any]], Any]
NodeCondition = Callable[[IntegrationContext, Mapping[str, Any]], bool]


class WorkflowValidationError(ValueError):
    """Raised when a workflow DAG contains missing dependencies or cycles."""


class NodeStatus(str, Enum):
    """Execution status for a single DAG workflow node."""

    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class WorkflowNode:
    """A single step in a post-meeting workflow DAG."""

    node_id: str
    action: NodeAction
    depends_on: tuple[str, ...] = ()
    condition: NodeCondition | None = None
    continue_on_error: bool = False
    description: str = ""


@dataclass(frozen=True, slots=True)
class NodeResult:
    """Execution outcome recorded for a workflow node."""

    node_id: str
    status: NodeStatus
    duration_ms: float
    output: Any = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class WorkflowRunReport:
    """Complete execution trace for a single workflow run."""

    meeting_id: str
    node_results: dict[str, NodeResult]
    execution_layers: tuple[tuple[str, ...], ...]
    total_duration_ms: float

    @property
    def succeeded(self) -> bool:
        """True if no node finished in `FAILED` status."""
        return all(r.status != NodeStatus.FAILED for r in self.node_results.values())

    def outputs(self) -> dict[str, Any]:
        """Mapping of succeeded node IDs to their returned outputs."""
        return {
            nid: res.output
            for nid, res in self.node_results.items()
            if res.status == NodeStatus.SUCCEEDED
        }


class WorkflowDAG:
    """Validates and executes a directed acyclic graph of meeting actions."""

    def __init__(self) -> None:
        self._nodes: dict[str, WorkflowNode] = {}

    def add_node(self, node: WorkflowNode) -> None:
        """Register a workflow node; rejects duplicate node IDs."""
        if not node.node_id:
            raise WorkflowValidationError("node_id cannot be empty")
        if node.node_id in self._nodes:
            raise WorkflowValidationError(f"Duplicate node_id: {node.node_id!r}")
        self._nodes[node.node_id] = node

    def validate(self) -> list[list[str]]:
        """Validate DAG integrity and return topologically ordered execution layers."""
        for node in self._nodes.values():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise WorkflowValidationError(
                        f"Node {node.node_id!r} depends on unknown node {dep!r}"
                    )
                if dep == node.node_id:
                    raise WorkflowValidationError(
                        f"Node {node.node_id!r} cannot depend on itself"
                    )

        in_degree: dict[str, int] = {nid: 0 for nid in self._nodes}
        dependents: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for node in self._nodes.values():
            unique_deps = set(node.depends_on)
            in_degree[node.node_id] = len(unique_deps)
            for dep in unique_deps:
                dependents[dep].append(node.node_id)

        ready: deque[str] = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        layers: list[list[str]] = []
        visited = 0

        while ready:
            current_layer = sorted(ready)
            ready.clear()
            layers.append(current_layer)
            visited += len(current_layer)
            next_batch: set[str] = set()
            for nid in current_layer:
                for child in dependents[nid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_batch.add(child)
            ready.extend(sorted(next_batch))

        if visited != len(self._nodes):
            cycle_nodes = sorted(nid for nid, deg in in_degree.items() if deg > 0)
            raise WorkflowValidationError(
                f"Workflow DAG contains a cycle involving: {cycle_nodes}"
            )
        return layers

    def execution_order(self) -> list[str]:
        """Return a flat valid topological ordering of node IDs."""
        return [nid for layer in self.validate() for nid in layer]

    def run(self, context: IntegrationContext) -> WorkflowRunReport:
        """Execute all workflow nodes in topological order."""
        layers = self.validate()
        t0 = time.perf_counter()
        results: dict[str, NodeResult] = {}
        shared_outputs: dict[str, Any] = {}

        for layer in layers:
            for nid in layer:
                node = self._nodes[nid]
                upstream_failed = any(
                    results[dep].status in (NodeStatus.FAILED, NodeStatus.SKIPPED)
                    and not self._nodes[dep].continue_on_error
                    for dep in node.depends_on
                )
                if upstream_failed:
                    results[nid] = NodeResult(
                        node_id=nid,
                        status=NodeStatus.SKIPPED,
                        duration_ms=0.0,
                        error="Skipped due to upstream failure or skip",
                    )
                    continue

                if node.condition is not None:
                    try:
                        should_run = bool(node.condition(context, shared_outputs))
                    except Exception as exc:
                        results[nid] = NodeResult(
                            node_id=nid,
                            status=NodeStatus.FAILED,
                            duration_ms=0.0,
                            error=f"Condition evaluation failed: {exc}",
                        )
                        continue
                    if not should_run:
                        results[nid] = NodeResult(
                            node_id=nid,
                            status=NodeStatus.SKIPPED,
                            duration_ms=0.0,
                            error="Condition returned False",
                        )
                        continue

                start = time.perf_counter()
                try:
                    output = node.action(context, shared_outputs)
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    results[nid] = NodeResult(
                        node_id=nid,
                        status=NodeStatus.SUCCEEDED,
                        duration_ms=round(elapsed_ms, 3),
                        output=output,
                    )
                    shared_outputs[nid] = output
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    results[nid] = NodeResult(
                        node_id=nid,
                        status=NodeStatus.FAILED,
                        duration_ms=round(elapsed_ms, 3),
                        error=str(exc),
                    )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return WorkflowRunReport(
            meeting_id=context.meeting_id,
            node_results=results,
            execution_layers=tuple(tuple(layer) for layer in layers),
            total_duration_ms=round(total_ms, 3),
        )
