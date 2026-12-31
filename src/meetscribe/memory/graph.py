"""In-memory speaker, topic, and meeting entity graph."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(slots=True)
class GraphNode:
    """Represents an entity inside the meeting knowledge graph."""

    node_id: str
    kind: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphEdge:
    """Weighted relation connecting two entity nodes."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    meeting_ids: set[str] = field(default_factory=set)


class EntityGraph:
    """Cross-meeting graph linking speakers, topics, projects, and meetings."""

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[tuple[str, str, str], GraphEdge] = {}
        self._adj: dict[str, set[tuple[str, str, str]]] = defaultdict(set)

    @property
    def node_count(self) -> int:
        """Total number of nodes in the graph."""
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        """Total number of distinct edges in the graph."""
        return len(self._edges)

    def upsert_node(
        self,
        node_id: str,
        kind: str,
        label: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> GraphNode:
        """Create or update a node in the graph."""
        existing = self._nodes.get(node_id)
        if existing is not None:
            if label is not None:
                existing.label = label
            if metadata:
                existing.metadata.update(metadata)
            return existing
        node = GraphNode(
            node_id=node_id,
            kind=kind,
            label=label or node_id,
            metadata=dict(metadata or {}),
        )
        self._nodes[node_id] = node
        return node

    def add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        weight: float = 1.0,
        meeting_id: str | None = None,
    ) -> GraphEdge:
        """Insert or increment weight of a relation edge."""
        if source not in self._nodes:
            raise KeyError(f"Unknown source node: {source}")
        if target not in self._nodes:
            raise KeyError(f"Unknown target node: {target}")
        key = (source, target, relation)
        edge = self._edges.get(key)
        if edge is None:
            edge = GraphEdge(source=source, target=target, relation=relation, weight=weight)
            self._edges[key] = edge
            self._adj[source].add(key)
            self._adj[target].add(key)
        else:
            edge.weight += weight
        if meeting_id is not None:
            edge.meeting_ids.add(meeting_id)
        return edge

    def ingest_meeting(
        self,
        meeting_id: str,
        title: str,
        speakers: Sequence[str],
        topics: Sequence[str],
        projects: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Populate meeting, speaker, topic, and project relations from one meeting."""
        m_id = f"meeting:{meeting_id}"
        self.upsert_node(m_id, "meeting", label=title, metadata=metadata)

        clean_speakers = list(dict.fromkeys(s.strip() for s in speakers if s.strip()))
        clean_topics = list(dict.fromkeys(t.strip().lower() for t in topics if t.strip()))
        clean_projects = list(dict.fromkeys(p.strip().lower() for p in projects if p.strip()))

        for speaker in clean_speakers:
            s_id = f"speaker:{speaker.lower()}"
            self.upsert_node(s_id, "speaker", label=speaker)
            self.add_edge(s_id, m_id, "attended", meeting_id=meeting_id)

        for topic in clean_topics:
            t_id = f"topic:{topic}"
            self.upsert_node(t_id, "topic", label=topic)
            self.add_edge(m_id, t_id, "discusses", meeting_id=meeting_id)
            for speaker in clean_speakers:
                self.add_edge(
                    f"speaker:{speaker.lower()}",
                    t_id,
                    "discussed_topic",
                    meeting_id=meeting_id,
                )

        for project in clean_projects:
            p_id = f"project:{project}"
            self.upsert_node(p_id, "project", label=project)
            self.add_edge(m_id, p_id, "relates_to", meeting_id=meeting_id)

        for idx, left in enumerate(clean_topics):
            for right in clean_topics[idx + 1 :]:
                pair = sorted((f"topic:{left}", f"topic:{right}"))
                self.add_edge(pair[0], pair[1], "co_occurs", meeting_id=meeting_id)

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return a node by ID, if present."""
        return self._nodes.get(node_id)

    def neighbors(
        self, node_id: str, relation: str | None = None
    ) -> list[tuple[GraphNode, GraphEdge]]:
        """List adjacent nodes and connecting edges for `node_id`."""
        if node_id not in self._nodes:
            return []
        result: list[tuple[GraphNode, GraphEdge]] = []
        for key in self._adj.get(node_id, ()):
            edge = self._edges[key]
            if relation is not None and edge.relation != relation:
                continue
            other_id = edge.target if edge.source == node_id else edge.source
            result.append((self._nodes[other_id], edge))
        result.sort(key=lambda item: (-item[1].weight, item[0].node_id))
        return result

    def top_topics_for_speaker(self, speaker: str, limit: int = 10) -> list[tuple[str, float]]:
        """Return highest-weighted topics discussed by a speaker."""
        s_id = f"speaker:{speaker.strip().lower()}"
        pairs = [
            (node.label, edge.weight)
            for node, edge in self.neighbors(s_id, relation="discussed_topic")
            if node.kind == "topic"
        ]
        return pairs[:limit]

    def related_topics(self, topic: str, limit: int = 10) -> list[tuple[str, float]]:
        """Return topics most frequently co-occurring with `topic`."""
        t_id = f"topic:{topic.strip().lower()}"
        pairs = [
            (node.label, edge.weight)
            for node, edge in self.neighbors(t_id, relation="co_occurs")
        ]
        return pairs[:limit]

    def shortest_path(self, start_id: str, goal_id: str) -> list[str] | None:
        """Compute the shortest undirected path between two nodes via BFS."""
        if start_id not in self._nodes or goal_id not in self._nodes:
            return None
        if start_id == goal_id:
            return [start_id]
        visited = {start_id}
        queue: deque[list[str]] = deque([[start_id]])
        while queue:
            path = queue.popleft()
            current = path[-1]
            for neighbor, _ in self.neighbors(current):
                if neighbor.node_id == goal_id:
                    return [*path, goal_id]
                if neighbor.node_id not in visited:
                    visited.add(neighbor.node_id)
                    queue.append([*path, neighbor.node_id])
        return None

    def degree_centrality(self, kind: str | None = None) -> dict[str, float]:
        """Compute normalized degree centrality across nodes (optionally by kind)."""
        if len(self._nodes) <= 1:
            return {nid: 0.0 for nid in self._nodes if kind is None or self._nodes[nid].kind == kind}
        denom = float(len(self._nodes) - 1)
        return {
            nid: round(len(self._adj.get(nid, ())) / denom, 6)
            for nid, node in self._nodes.items()
            if kind is None or node.kind == kind
        }

    def export_subgraph(self, center_id: str, max_depth: int = 1) -> dict[str, Any]:
        """Export a JSON-serializable ego subgraph around `center_id`."""
        if center_id not in self._nodes or max_depth < 0:
            return {"nodes": [], "edges": []}
        visited_nodes: set[str] = {center_id}
        frontier: deque[tuple[str, int]] = deque([(center_id, 0)])
        while frontier:
            current, depth = frontier.popleft()
            if depth >= max_depth:
                continue
            for neighbor, _ in self.neighbors(current):
                if neighbor.node_id not in visited_nodes:
                    visited_nodes.add(neighbor.node_id)
                    frontier.append((neighbor.node_id, depth + 1))

        nodes_out = [
            {
                "id": n.node_id,
                "kind": n.kind,
                "label": n.label,
                "metadata": dict(n.metadata),
            }
            for nid, n in self._nodes.items()
            if nid in visited_nodes
        ]
        edges_out = [
            {
                "source": e.source,
                "target": e.target,
                "relation": e.relation,
                "weight": e.weight,
                "meetings": sorted(e.meeting_ids),
            }
            for e in self._edges.values()
            if e.source in visited_nodes and e.target in visited_nodes
        ]
        return {"nodes": nodes_out, "edges": edges_out}
