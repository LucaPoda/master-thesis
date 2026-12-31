"""O(1) StateGraph decoupled from View, 5-class QSR metadata, resolvers, and JSONL telemetry.

Metric-free module: zero imports of OracleGeometryProvider, shape_committee, or adapters.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from semantic_states.core.types import (
    EdgeVisualSignature,
    NodeID,
    Pose2D,
    StateClass,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
)


def _index_to_letters(index: int) -> str:
    """Convert 0-based index to Excel-style lowercase letters (a, b, ..., z, aa, ...)."""
    n = index + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))


def _edge_category_from_walls(walls: set[Wall]) -> str:
    has_vis = any(w.is_visibility for w in walls)
    has_rel = any(w.is_relation for w in walls)
    if has_vis and has_rel:
        return "mixed"
    if has_rel:
        return "relation"
    if has_vis:
        return "visibility"
    return "none"


@dataclass
class EdgeInfo:
    """Metadata attached to an undirected topological edge {u, v}."""

    kinds: set[str] = field(default_factory=set)
    walls: set[Wall] = field(default_factory=set)
    category: str = "none"
    moves: set[tuple[NodeID, NodeID, str, int]] = field(default_factory=set)
    traversals: int = 0
    failures: dict[tuple[NodeID, NodeID], int] = field(default_factory=dict)
    obs_confidence: float = 1.0
    signatures: dict[tuple[NodeID, NodeID], EdgeVisualSignature] = field(default_factory=dict)
    blocked: bool = False

    def signature(self, u: NodeID, v: NodeID) -> Optional[EdgeVisualSignature]:
        """Return directed egocentric visual signature for u -> v, if recorded."""
        return self.signatures.get((u, v))

    @property
    def confidence(self) -> float:
        """Monotonic edge evidence score in (0, 1] growing with traversal count."""
        return round(1.0 - math.exp(-0.7 * max(1, int(self.traversals))), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kinds": sorted(self.kinds),
            "walls": sorted([w.kind, w.a, w.b] for w in self.walls),
            "category": self.category,
            "traversals": self.traversals,
            "confidence": self.confidence,
            "blocked": bool(self.blocked),
        }


class StateGraph:
    """O(1) adjacency-indexed semantic state graph decoupling NodeID from View."""

    def __init__(self) -> None:
        self._next_id: NodeID = 0
        self._node_views: dict[NodeID, View] = {}
        self._view_to_nodes: dict[View, list[NodeID]] = {}
        self._adj: dict[NodeID, dict[NodeID, EdgeInfo]] = {}
        self._callbacks: list[Callable[[], None]] = []
        self._letter_cache: dict[NodeID, str] = {}
        self._next_letter_idx: int = 0

        # v4 5-class QSR metadata & Level-2 blocked walls
        self._node_classes: dict[NodeID, StateClass] = {}
        self._node_p_exist: dict[NodeID, float] = {}
        self._node_w_l2: dict[NodeID, float] = {}
        self._blocked_edges: set[tuple[NodeID, Wall]] = set()

    @property
    def num_nodes(self) -> int:
        return len(self._node_views)

    @property
    def num_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    @property
    def blocked_edges(self) -> set[tuple[NodeID, Wall]]:
        return set(self._blocked_edges)

    def add_callback(self, cb: Callable[[], None]) -> None:
        self._callbacks.append(cb)

    def _notify(self) -> None:
        for cb in self._callbacks:
            cb()

    def add_node(
        self,
        view: View,
        *,
        state_class: StateClass = StateClass.CONF,
        p_exist: float = 1.0,
        w_l2: float = 1.0,
    ) -> NodeID:
        """Create and register a fresh NodeID for view (supports perceptual aliasing)."""
        nid = self._next_id
        self._next_id += 1
        self._node_views[nid] = view
        self._view_to_nodes.setdefault(view, []).append(nid)
        self._adj[nid] = {}
        if len(view.visible) == 0:
            self._letter_cache[nid] = "∅"
        else:
            self._letter_cache[nid] = _index_to_letters(self._next_letter_idx)
            self._next_letter_idx += 1
        self._node_classes[nid] = state_class
        self._node_p_exist[nid] = float(p_exist)
        self._node_w_l2[nid] = float(w_l2)
        self._notify()
        return nid

    def node_class(self, node_id: NodeID) -> StateClass:
        return self._node_classes.get(node_id, StateClass.CONF)

    def node_p_exist(self, node_id: NodeID) -> float:
        return self._node_p_exist.get(node_id, 1.0)

    def node_w_l2(self, node_id: NodeID) -> float:
        return self._node_w_l2.get(node_id, 1.0)

    def set_node_class(
        self,
        node_id: NodeID,
        state_class: StateClass,
        p_exist: float = 1.0,
        w_l2: float = 1.0,
    ) -> None:
        if node_id not in self._node_views:
            raise KeyError(f"Unknown NodeID: {node_id}")
        self._node_classes[node_id] = state_class
        self._node_p_exist[node_id] = float(p_exist)
        self._node_w_l2[node_id] = float(w_l2)
        self._notify()

    def mark_edge_blocked(self, u: NodeID, wall: Wall) -> None:
        w = wall.canonical()
        self._blocked_edges.add((u, w))
        for _v, info in self._adj.get(u, {}).items():
            if w in info.walls:
                info.blocked = True
        self._notify()

    def unmark_edge_blocked(self, u: NodeID, wall: Wall) -> None:
        w = wall.canonical()
        self._blocked_edges.discard((u, w))
        for _v, info in self._adj.get(u, {}).items():
            if w in info.walls:
                info.blocked = False
        self._notify()

    def is_edge_blocked(self, u: NodeID, wall: Wall) -> bool:
        return (u, wall.canonical()) in self._blocked_edges

    def remove_node(self, node_id: NodeID) -> bool:
        """Remove a node and all incident edges from the graph (used for spur pruning)."""
        if node_id not in self._node_views:
            return False
        view = self._node_views.pop(node_id)
        bucket = self._view_to_nodes.get(view)
        if bucket is not None:
            try:
                bucket.remove(node_id)
            except ValueError:
                pass
            if not bucket:
                self._view_to_nodes.pop(view, None)
        self._letter_cache.pop(node_id, None)
        self._node_classes.pop(node_id, None)
        self._node_p_exist.pop(node_id, None)
        self._node_w_l2.pop(node_id, None)
        self._blocked_edges = {(u, w) for (u, w) in self._blocked_edges if u != node_id}
        nbrs = self._adj.pop(node_id, {})
        for v in list(nbrs.keys()):
            v_adj = self._adj.get(v)
            if v_adj is not None:
                v_adj.pop(node_id, None)
        self._notify()
        return True

    def view_of(self, node_id: NodeID) -> View:
        """O(1) lookup of View for a NodeID."""
        return self._node_views[node_id]

    def nodes_for_view(self, view: View) -> list[NodeID]:
        """O(1) lookup of all NodeIDs sharing the same qualitative View."""
        return list(self._view_to_nodes.get(view, ()))

    def node_ids(self) -> list[NodeID]:
        return sorted(self._node_views.keys())

    def neighbors(self, node_id: NodeID) -> dict[NodeID, EdgeInfo]:
        """O(1) adjacency mapping for node_id."""
        return self._adj[node_id]

    def edge(self, u: NodeID, v: NodeID) -> Optional[EdgeInfo]:
        """O(1) edge lookup between u and v."""
        return self._adj.get(u, {}).get(v)

    def has_edge(self, u: NodeID, v: NodeID) -> bool:
        return v in self._adj.get(u, {})

    def iter_edges(self) -> Iterator[tuple[NodeID, NodeID, EdgeInfo]]:
        """Yield each undirected edge (u, v, info) exactly once with u < v."""
        for u, nbrs in self._adj.items():
            for v, info in nbrs.items():
                if u < v:
                    yield (u, v, info)

    def link(
        self,
        u: NodeID,
        v: NodeID,
        wall: Optional[Wall],
        kind: str,
        sign: int = 0,
        category: Optional[str] = None,
        confidence: Optional[float] = None,
    ) -> bool:
        """Add or update undirected edge {u, v}. Returns True if newly created."""
        if u == v:
            return False
        existing = self._adj[u].get(v)
        is_new = existing is None
        if existing is None:
            info = EdgeInfo()
            self._adj[u][v] = info
            self._adj[v][u] = info
            if confidence is not None:
                info.obs_confidence = max(0.05, min(1.0, float(confidence)))
        else:
            info = existing
            if confidence is not None:
                info.obs_confidence = max(info.obs_confidence, max(0.05, min(1.0, float(confidence))))
        info.kinds.add(kind)
        if wall is not None:
            w = wall.canonical()
            info.walls.add(w)
            if (u, w) in self._blocked_edges or (v, w) in self._blocked_edges:
                info.blocked = True
        info.category = category if category is not None else _edge_category_from_walls(info.walls)
        info.moves.add((u, v, kind, sign))
        info.moves.add((v, u, kind, -sign))
        info.traversals += 1
        self._notify()
        return is_new

    def record_failure(self, u: NodeID, v: NodeID) -> None:
        info = self.edge(u, v)
        if info is not None:
            info.failures[(u, v)] = info.failures.get((u, v), 0) + 1

    def record_visual_signature(
        self,
        u: NodeID,
        v: NodeID,
        vis_obs: Optional[VisualObservation],
        cmd: Optional[VelocityCmd],
        kind: str,
        sign: int = 0,
        alpha_ema: float = 0.35,
    ) -> None:
        """Record/EMA-update directed egocentric visual signature for edge (u -> v)."""
        info = self.edge(u, v)
        if info is None or u == v:
            return
        u_vis = self._node_views[u].visible
        anchors_new: dict[str, tuple[float, float]] = {}
        if vis_obs is not None:
            for d in vis_obs.detections:
                if d.obj_id in u_vis:
                    anchors_new[d.obj_id] = (float(d.bearing), float(d.depth))
        if cmd is not None:
            norm = math.sqrt(cmd.vx * cmd.vx + cmd.vy * cmd.vy + cmd.omega * cmd.omega)
            if norm > 1e-6:
                motion_new = (cmd.vx / norm, cmd.vy / norm, cmd.omega / norm)
            else:
                motion_new = (0.0, 0.0, float(sign) if kind == "rot" else 0.0)
        else:
            if kind == "rot":
                motion_new = (0.0, 0.0, float(sign if sign != 0 else 1))
            else:
                motion_new = (float(sign if sign != 0 else 1), 0.0, 0.0)

        prev = info.signatures.get((u, v))
        if prev is None:
            info.signatures[(u, v)] = EdgeVisualSignature(
                anchors=anchors_new,
                exit_motion=motion_new,
                kind=kind,
                sign=int(sign),
                count=1,
            )
            return

        w = max(0.05, min(1.0, float(alpha_ema)))
        merged_anchors: dict[str, tuple[float, float]] = dict(prev.anchors)
        for oid, (bn, rn) in anchors_new.items():
            if oid in merged_anchors:
                bp, rp = merged_anchors[oid]
                db = math.atan2(math.sin(bn - bp), math.cos(bn - bp))
                b_m = math.atan2(math.sin(bp + w * db), math.cos(bp + w * db))
                r_m = (1.0 - w) * rp + w * rn
                merged_anchors[oid] = (b_m, r_m)
            else:
                merged_anchors[oid] = (bn, rn)

        mx = (1.0 - w) * prev.exit_motion[0] + w * motion_new[0]
        my = (1.0 - w) * prev.exit_motion[1] + w * motion_new[1]
        mw = (1.0 - w) * prev.exit_motion[2] + w * motion_new[2]
        mnorm = math.sqrt(mx * mx + my * my + mw * mw)
        merged_motion = (mx / mnorm, my / mnorm, mw / mnorm) if mnorm > 1e-6 else motion_new

        info.signatures[(u, v)] = EdgeVisualSignature(
            anchors=merged_anchors,
            exit_motion=merged_motion,
            kind=kind,
            sign=int(sign if sign != 0 else prev.sign),
            count=prev.count + 1,
        )

    def prune_spurious_edges(self, min_traversals: int = 2) -> int:
        """Remove low-evidence edges without disconnecting a node's last remaining edge."""
        thr = max(1, int(min_traversals))
        if thr <= 1:
            return 0
        to_drop: list[tuple[NodeID, NodeID]] = []
        for u, v, info in sorted(self.iter_edges(), key=lambda x: (x[2].traversals, x[0], x[1])):
            if info.traversals < thr:
                to_drop.append((u, v))
        removed = 0
        for u, v in to_drop:
            if len(self._adj.get(u, {})) <= 1 or len(self._adj.get(v, {})) <= 1:
                continue
            self._adj[u].pop(v, None)
            self._adj[v].pop(u, None)
            removed += 1
        if removed:
            self._notify()
        return removed

    def traversability_cost(
        self,
        u: NodeID,
        v: NodeID,
        rot_cost: float = 1.0,
        trans_cost: float = 3.0,
        failure_weight: float = 2.0,
        confidence_weight: float = 0.0,
    ) -> float:
        """Edge traversal cost used by DijkstraPlanner."""
        info = self._adj[u][v]
        base = rot_cost if "rot" in info.kinds else trans_cost
        fail_n = info.failures.get((u, v), 0)
        extra_conf = 0.0
        if confidence_weight > 0.0:
            conf_eff = float(info.confidence) * float(info.obs_confidence)
            extra_conf = float(confidence_weight) * (1.0 - conf_eff) + (0.75 if info.traversals <= 1 else 0.0)
        return base + failure_weight * fail_n + extra_conf

    def node_letter(self, node_id: NodeID) -> str:
        """Return Palopoli-style symbol ('∅' or 'a', 'b', ...)."""
        return self._letter_cache[node_id]

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph to a deterministic JSON-safe dictionary."""
        return {
            "nodes": [
                {
                    "id": nid,
                    "letter": self.node_letter(nid),
                    "view": self._node_views[nid].to_dict(),
                    "state_class": self.node_class(nid).value,
                    "p_exist": round(self.node_p_exist(nid), 4),
                    "w_l2": round(self.node_w_l2(nid), 4),
                }
                for nid in self.node_ids()
            ],
            "edges": [
                {
                    "u": u,
                    "v": v,
                    "u_letter": self.node_letter(u),
                    "v_letter": self.node_letter(v),
                    **info.to_dict(),
                }
                for u, v, info in sorted(self.iter_edges(), key=lambda x: (x[0], x[1]))
            ],
        }


class ExactViewResolver:
    """Default E3 StateResolver: one unique NodeID per qualitative View."""

    def resolve(
        self,
        view: View,
        graph: StateGraph,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "start",
        obs_seq: Optional[int] = None,
    ) -> NodeID:
        _ = (current_node, pose_hint, motion_kind, obs_seq)
        existing = graph.nodes_for_view(view)
        if existing:
            return existing[0]
        return graph.add_node(view)


class AliasingAwareResolver:
    """StateResolver supporting disconnected aliased regions sharing the same View."""

    def __init__(
        self,
        merge_distance: float = 3.5,
        strict_adjacency: bool = False,
    ) -> None:
        self.merge_distance = float(merge_distance)
        self.strict_adjacency = bool(strict_adjacency)
        self._node_poses: dict[NodeID, list[tuple[float, float]]] = {}

    def _min_dist(self, node_id: NodeID, pose: Pose2D) -> float:
        pts = self._node_poses.get(node_id)
        if not pts:
            return math.inf
        return min(math.hypot(pose.x - px, pose.y - py) for px, py in pts)

    def _record_pose(self, node_id: NodeID, pose: Optional[Pose2D]) -> None:
        if pose is None:
            return
        pts = self._node_poses.setdefault(node_id, [])
        if not pts or min(math.hypot(pose.x - px, pose.y - py) for px, py in pts) > 0.25:
            pts.append((pose.x, pose.y))

    def resolve(
        self,
        view: View,
        graph: StateGraph,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "start",
        obs_seq: Optional[int] = None,
    ) -> NodeID:
        _ = (motion_kind, obs_seq)
        candidates = graph.nodes_for_view(view)
        if candidates:
            if self.strict_adjacency and current_node is not None:
                if current_node in candidates:
                    self._record_pose(current_node, pose_hint)
                    return current_node
                adj_cands = [nid for nid in candidates if graph.has_edge(current_node, nid)]
                if adj_cands:
                    chosen = adj_cands[0]
                    if pose_hint is not None:
                        chosen = min(adj_cands, key=lambda nid: self._min_dist(nid, pose_hint))
                    self._record_pose(chosen, pose_hint)
                    return chosen
            elif pose_hint is not None:
                best = min(candidates, key=lambda nid: self._min_dist(nid, pose_hint))
                if self._min_dist(best, pose_hint) <= self.merge_distance:
                    self._record_pose(best, pose_hint)
                    return best
            else:
                return candidates[0]

        nid = graph.add_node(view)
        self._record_pose(nid, pose_hint)
        return nid


class TelemetryJSONLWriter:
    """Streaming line-by-line JSONL writer for run telemetry."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "TelemetryJSONLWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "AliasingAwareResolver",
    "EdgeInfo",
    "ExactViewResolver",
    "StateGraph",
    "TelemetryJSONLWriter",
]
