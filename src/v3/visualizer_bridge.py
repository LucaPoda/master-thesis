"""Live Vis.js bridge adapting v3.StateGraph to src/visualizer_server.py without modifying v2."""

from __future__ import annotations

import json
from typing import Any, Optional

from v3.graph import StateGraph
from v3.types import IN_FRONT_OF, LEFT_OF

IDRA_RED = "#C8102E"
VIS_BLACK = "#333333"
PALOPOLI_BLUE = "#2E66B2"

_OBJ_PALETTE = [
    "#C8102E",
    "#2E66B2",
    "#2E9B56",
    "#D97706",
    "#7C3AED",
    "#0891B2",
]


def _format_relation_for_index_html(kind: str, a: str, b: str) -> str:
    if kind == LEFT_OF:
        return f"{a}_left_{b}"
    if kind == IN_FRONT_OF:
        return f"{a}_front_{b}"
    return f"{a}_{kind}_{b}"


class V3GraphTrackerAdapter:
    """Presents a v3.StateGraph with the GraphTracker interface expected by GraphVisualizerBridge."""

    def __init__(self, graph: StateGraph, agent: Optional[Any] = None) -> None:
        self.graph = graph
        self.agent = agent

    def add_callback(self, callback) -> None:
        self.graph.add_callback(callback)

    def get_graph_data(self) -> dict[str, Any]:
        cur_node = getattr(self.agent, "current_node", None) if self.agent is not None else None
        nodes = []
        for nid in self.graph.node_ids():
            view = self.graph.view_of(nid)
            letter = self.graph.node_letter(nid)
            nodes.append(
                {
                    "id": nid,
                    "label": letter,
                    "letter": letter,
                    "objects": sorted(view.visible),
                    "relations": sorted(
                        _format_relation_for_index_html(r.kind, r.a, r.b) for r in view.relations
                    ),
                    "is_current": (nid == cur_node),
                    "visit_count": 1,
                    "blocked_actions": [],
                }
            )
        edges = []
        for u, v, info in sorted(self.graph.iter_edges(), key=lambda x: (x[0], x[1])):
            is_rel = info.category == "relation"
            walls_txt = ",".join(
                f"{w.kind}({w.a},{w.b})" if w.b else f"{w.kind}({w.a})" for w in sorted(info.walls)
            )
            edges.append(
                {
                    "id": f"{u}-{v}-{info.category}",
                    "from": u,
                    "to": v,
                    "action": walls_txt,
                    "category": info.category,
                    "color": IDRA_RED if is_rel else VIS_BLACK,
                    "width": 3 if is_rel else 2,
                }
            )
        return {"nodes": nodes, "edges": edges}


class V3VisualizerBridge:
    """Thin wrapper around v2 GraphVisualizerBridge applying Palopoli's visual palette."""

    def __init__(
        self,
        graph: StateGraph,
        agent: Optional[Any] = None,
        object_ids: Optional[list[str]] = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        start_server: bool = False,
    ) -> None:
        from visualizer_server import GraphVisualizerBridge

        self.graph = graph
        self.agent = agent
        self.tracker_adapter = V3GraphTrackerAdapter(graph, agent=agent)
        obj_ids = sorted(object_ids) if object_ids else []
        colors = {oid: _OBJ_PALETTE[i % len(_OBJ_PALETTE)] for i, oid in enumerate(obj_ids)}
        self._server = GraphVisualizerBridge(
            tracker=self.tracker_adapter,  # type: ignore[arg-type]
            config_colors=colors,
            host=host,
            port=port,
            bayes_filter=None,
        )
        if start_server:
            self._server.start()

    def update_telemetry(self, current_action: str = "EXPLORE", visible_objects: Optional[list[str]] = None) -> None:
        objs = (
            list(visible_objects)
            if visible_objects is not None
            else (sorted(self.agent.current_view.visible) if self.agent is not None else [])
        )
        self._server.update_telemetry(
            current_action=current_action,
            belief_entropy=0.0,
            permanence_objects=objs,
            kappa=1.0,
            blocked_slots=0,
        )

    def serialize_graph(self) -> str:
        """Return Vis.js JSON payload preserving Palopoli red/black edge styling."""
        base = json.loads(self._server._serialize_graph())
        for node in base.get("nodes", []):
            nid = node["id"]
            letter = self.graph.node_letter(nid)
            node["label"] = letter
            node["letter"] = letter
            node["is_current"] = (
                self.agent is not None and nid == getattr(self.agent, "current_node", None)
            )
        for edge in base.get("edges", []):
            is_rel = edge.get("category") == "relation"
            edge["color"] = IDRA_RED if is_rel else VIS_BLACK
            edge["arrows"] = "to;from"
            edge["width"] = 3 if is_rel else 2
        return json.dumps(base)
