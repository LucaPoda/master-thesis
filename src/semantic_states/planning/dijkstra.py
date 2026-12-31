"""Metric-free Dijkstra planner over StateGraph with optional 5-class QSR masking."""

from __future__ import annotations

import heapq
import math
from typing import Any, Mapping, Optional

from semantic_states.core.graph import StateGraph
from semantic_states.core.types import GoalPredicate, NavPlan, NodeID, Relation, StateClass, View, Wall
from semantic_states.core.walls import infer_edge_walls


class DijkstraPlanner:
    """Backward/forward Dijkstra planner supporting 5-class masks (CONF U CERT \\ BLK)."""

    def __init__(
        self,
        graph: StateGraph,
        rot_cost: float = 1.0,
        trans_cost: float = 3.0,
        confidence_weight: float = 0.0,
        allowed_classes: Optional[set[StateClass]] = None,
        rho_cert: float = 0.5,
    ) -> None:
        self.graph = graph
        self.rot_cost = float(rot_cost)
        self.trans_cost = float(trans_cost)
        self.confidence_weight = float(confidence_weight)
        self.allowed_classes = set(allowed_classes) if allowed_classes is not None else None
        self.rho_cert = float(rho_cert)
        self.penalties: dict[tuple[NodeID, NodeID], float] = {}

    def clear_penalties(self) -> None:
        self.penalties.clear()

    def add_penalty(self, u: NodeID, v: NodeID, amount: float = 2.0, max_penalty: Optional[float] = None) -> None:
        val = self.penalties.get((u, v), 0.0) + float(amount)
        self.penalties[(u, v)] = min(float(max_penalty), val) if max_penalty is not None else val

    def _node_allowed(self, nid: NodeID) -> bool:
        if self.allowed_classes is None:
            return True
        return self.graph.node_class(nid) in self.allowed_classes

    def _weight(self, u: NodeID, v: NodeID) -> Optional[float]:
        info = self.graph.edge(u, v)
        if info is None or info.blocked:
            return None
        if not self._node_allowed(v):
            return None
        w = (
            self.graph.traversability_cost(
                u,
                v,
                rot_cost=self.rot_cost,
                trans_cost=self.trans_cost,
                confidence_weight=self.confidence_weight,
            )
            + self.penalties.get((u, v), 0.0)
        )
        if self.graph.node_class(v) == StateClass.CERT:
            w += self.rho_cert
        return w

    def cost_to_go(self, goal: GoalPredicate) -> dict[NodeID, float]:
        dist: dict[NodeID, float] = {}
        heap: list[tuple[float, NodeID]] = []
        for nid in self.graph.node_ids():
            if self._node_allowed(nid) and goal(nid, self.graph.view_of(nid)):
                dist[nid] = 0.0
                heapq.heappush(heap, (0.0, nid))

        while heap:
            d, v = heapq.heappop(heap)
            if d > dist.get(v, math.inf):
                continue
            for u in self.graph.neighbors(v):
                if not self._node_allowed(u):
                    continue
                w = self._weight(u, v)
                if w is None:
                    continue
                c = d + w
                if c < dist.get(u, math.inf):
                    dist[u] = c
                    heapq.heappush(heap, (c, u))
        return dist

    def plan(self, start: NodeID, goal: GoalPredicate) -> Optional[list[NodeID]]:
        if goal(start, self.graph.view_of(start)):
            return [start]
        dist: dict[NodeID, float] = {start: 0.0}
        prev: dict[NodeID, NodeID] = {}
        heap: list[tuple[float, NodeID]] = [(0.0, start)]
        target: Optional[NodeID] = None
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, math.inf):
                continue
            if goal(u, self.graph.view_of(u)):
                target = u
                break
            for v in self.graph.neighbors(u):
                w = self._weight(u, v)
                if w is None:
                    continue
                c = d + w
                if c < dist.get(v, math.inf):
                    dist[v] = c
                    prev[v] = u
                    heapq.heappush(heap, (c, v))
        if target is None:
            return None
        path = [target]
        cur = target
        while cur != start:
            cur = prev[cur]
            path.append(cur)
        path.reverse()
        return path

    def plan_nav(self, start: NodeID, goal: GoalPredicate) -> Optional[NavPlan]:
        nodes = self.plan(start, goal)
        if nodes is None:
            return None
        walls: list[Optional[Wall]] = []
        total_cost = 0.0
        cert_hops = 0
        for u, v in zip(nodes[:-1], nodes[1:]):
            info = self.graph.edge(u, v)
            if info is not None and info.walls:
                walls.append(sorted(info.walls)[0])
            else:
                walls.append(None)
            w = self._weight(u, v)
            total_cost += w if w is not None else 0.0
            if self.graph.node_class(v) == StateClass.CERT:
                cert_hops += 1
        return NavPlan(
            nodes=tuple(nodes),
            walls=tuple(walls),
            estimated_cost=total_cost,
            uses_cert_edges=cert_hops,
        )


def view_from_dict(view_dict: Mapping[str, Any]) -> View:
    """Reconstruct an immutable View from a serialized dictionary."""
    vis = frozenset(str(x) for x in view_dict.get("visible", ()))
    rels = frozenset(Relation(str(r[0]), str(r[1]), str(r[2])) for r in view_dict.get("relations", ()))
    return View(vis, rels)


def build_state_graph_from_catalog(catalog: Mapping[str, Any]) -> tuple[StateGraph, dict[int, NodeID]]:
    """Build a Dijkstra-ready StateGraph from a scene catalog, returning (graph, cat_id -> node_id)."""
    g = StateGraph()
    id_map: dict[int, NodeID] = {}
    views: dict[int, View] = {}
    for nd in catalog.get("nodes", ()):
        cid = int(nd["id"])
        v = view_from_dict(nd["view"])
        nid = g.add_node(v)
        id_map[cid] = nid
        views[cid] = v
    for e in catalog.get("edges", ()):
        cu, cv = int(e["u"]), int(e["v"])
        if cu not in id_map or cv not in id_map:
            continue
        walls = infer_edge_walls(views[cu], views[cv])
        cat = str(e.get("category", "none"))
        kind = "rot" if cat == "visibility" else "trans"
        if walls:
            for w in walls:
                g.link(id_map[cu], id_map[cv], w, kind=kind, category=cat)
        else:
            g.link(id_map[cu], id_map[cv], None, kind=kind, category=cat)
    return g, id_map


def plan_multi_hop(
    graph: StateGraph,
    start: NodeID,
    goal: GoalPredicate,
    *,
    rot_cost: float = 1.0,
    trans_cost: float = 3.0,
    confidence_weight: float = 0.0,
    allowed_classes: Optional[set[StateClass]] = None,
    rho_cert: float = 0.5,
) -> Optional[NavPlan]:
    """Convenience wrapper planning a symbolic multi-hop NavPlan over StateGraph."""
    planner = DijkstraPlanner(
        graph,
        rot_cost=rot_cost,
        trans_cost=trans_cost,
        confidence_weight=confidence_weight,
        allowed_classes=allowed_classes,
        rho_cert=rho_cert,
    )
    return planner.plan_nav(start, goal)


def plan_catalog_path(
    catalog: Mapping[str, Any],
    src_node: int,
    dst_node: int,
    *,
    rot_cost: float = 1.0,
    trans_cost: float = 3.0,
) -> Optional[list[int]]:
    """Plan a shortest path of catalog node IDs between src_node and dst_node."""
    if src_node == dst_node:
        return [src_node]
    g, id_map = build_state_graph_from_catalog(catalog)
    if src_node not in id_map or dst_node not in id_map:
        return None
    rev_map = {v: k for k, v in id_map.items()}
    planner = DijkstraPlanner(g, rot_cost=rot_cost, trans_cost=trans_cost)
    path = planner.plan(id_map[src_node], lambda nid, _v: nid == id_map[dst_node])
    if path is None:
        return None
    return [rev_map[nid] for nid in path]


__all__ = [
    "DijkstraPlanner",
    "build_state_graph_from_catalog",
    "plan_catalog_path",
    "plan_multi_hop",
    "view_from_dict",
]
