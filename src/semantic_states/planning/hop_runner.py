"""Metric-free multi-hop execution runner with penalty replanning and lookahead context.

Reuses ``semantic_states.control.run_single_hop`` and ``DijkstraPlanner``.
Zero metric pose lookups, zero rangefinder scans, zero adapter/web imports (AST Rule 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from semantic_states.control import run_single_hop
from semantic_states.core.graph import StateGraph
from semantic_states.core.types import NodeID, View, Wall
from semantic_states.core.walls import infer_edge_walls
from semantic_states.planning.dijkstra import DijkstraPlanner


@dataclass(frozen=True)
class MultiHopResult:
    """Summary outcome of executing a multi-hop symbolic route."""

    ok: bool
    reached_target: bool
    planned_nodes: tuple[NodeID, ...]
    visited_nodes: tuple[NodeID, ...]
    hops_executed: int
    steps: int
    collisions: int
    min_clearance: Optional[float]
    stalled: bool
    first_walls: tuple[Wall, ...]
    last_walls: tuple[Wall, ...]
    frames: list[dict[str, Any]]


def run_multi_hop(
    graph: StateGraph,
    planner: DijkstraPlanner,
    start_node: NodeID,
    goal_node: NodeID,
    backend: Any,
    sensor: Any,
    controller: Any,
    *,
    geometry: Optional[Any] = None,
    dt: float = 0.05,
    max_steps: int = 260,
    max_hop_steps: int = 280,
    max_hops: Optional[int] = None,
    center_at_goal: bool = True,
    record_frames: bool = True,
    max_frames: int = 220,
    wrong_land_penalty: float = 4.0,
    stall_penalty: float = 12.0,
    max_consec_stalls: int = 2,
) -> MultiHopResult:
    """Execute a multi-hop Dijkstra route with adaptive edge penalties on unexpected landings."""
    init_path = planner.plan(start_node, lambda nid, _v: nid == goal_node)
    if init_path is None:
        return MultiHopResult(
            ok=False,
            reached_target=False,
            planned_nodes=(),
            visited_nodes=(start_node,),
            hops_executed=0,
            steps=0,
            collisions=0,
            min_clearance=None,
            stalled=True,
            first_walls=(),
            last_walls=(),
            frames=[],
        )

    hop_count_est = max(1, len(init_path) - 1)
    max_hops_eff = max(6, 3 * hop_count_est) if max_hops is None else int(max_hops)
    remaining_steps = max(int(max_steps), 260 * hop_count_est)

    cur_node = start_node
    visited_nodes: list[NodeID] = [cur_node]
    all_frames: list[dict[str, Any]] = []
    total_steps = 0
    total_collisions = 0
    min_clr = math.inf
    hops_executed = 0
    consec_stalls = 0
    first_walls: tuple[Wall, ...] = ()
    last_walls: tuple[Wall, ...] = ()

    for _hop_i in range(max_hops_eff):
        if cur_node == goal_node or remaining_steps <= 0:
            break
        path = planner.plan(cur_node, lambda nid, _v: nid == goal_node)
        if path is None or len(path) < 2:
            break

        u_node, v_node = path[0], path[1]
        u_view, v_view = graph.view_of(u_node), graph.view_of(v_node)
        edge_walls = infer_edge_walls(u_view, v_view)
        if not first_walls:
            first_walls = edge_walls
        last_walls = edge_walls
        is_final = v_node == goal_node

        if hasattr(controller, "set_lookahead_context"):
            next_v = graph.view_of(path[2]) if len(path) >= 3 else None
            next_w = infer_edge_walls(v_view, next_v) if next_v is not None else ()
            controller.set_lookahead_context(next_v, next_w, in_transit=(not is_final))
            if hasattr(controller, "set_edge_context"):
                controller.set_edge_context(u_node, v_node, graph.edge(u_node, v_node), sensor)

        hop_res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=controller,
            src_view=u_view,
            dst_view=v_view,
            edge_walls=edge_walls,
            geometry=geometry,
            dt=dt,
            max_steps=min(int(max_hop_steps), remaining_steps),
            record_frames=record_frames,
            center_at_goal=(is_final and bool(center_at_goal)),
        )
        hops_executed += 1
        hop_steps = int(hop_res["steps"])
        total_steps += hop_steps
        remaining_steps -= hop_steps
        total_collisions += int(hop_res["collisions"])
        if hop_res["min_clearance"] is not None and float(hop_res["min_clearance"]) < min_clr:
            min_clr = float(hop_res["min_clearance"])

        h_frames = hop_res["frames"]
        if all_frames and h_frames:
            all_frames.extend(h_frames[1:])
        else:
            all_frames.extend(h_frames)

        fv: View = hop_res["final_view"]
        landed_candidates = graph.nodes_for_view(fv)
        if v_node in landed_candidates:
            landed_node: Optional[NodeID] = v_node
        elif landed_candidates:
            landed_node = landed_candidates[0]
        else:
            landed_node = None

        if landed_node == v_node:
            cur_node = v_node
            visited_nodes.append(cur_node)
            consec_stalls = 0
        elif landed_node is not None and landed_node != u_node:
            planner.add_penalty(u_node, v_node, wrong_land_penalty)
            cur_node = landed_node
            visited_nodes.append(cur_node)
            consec_stalls = 0
        else:
            planner.add_penalty(u_node, v_node, stall_penalty)
            consec_stalls += 1
            if consec_stalls >= int(max_consec_stalls):
                break

    reached = cur_node == goal_node
    frames = all_frames
    if len(frames) > max_frames:
        stride = max(1, len(frames) // 190)
        sampled = frames[::stride]
        frames = sampled + ([frames[-1]] if frames[-1] is not sampled[-1] else [])

    return MultiHopResult(
        ok=bool(reached and total_collisions == 0),
        reached_target=bool(reached),
        planned_nodes=tuple(init_path),
        visited_nodes=tuple(visited_nodes),
        hops_executed=hops_executed,
        steps=total_steps,
        collisions=total_collisions,
        min_clearance=round(float(min_clr), 4) if math.isfinite(min_clr) else None,
        stalled=bool(not reached),
        first_walls=first_walls,
        last_walls=last_walls,
        frames=frames,
    )


__all__ = ["MultiHopResult", "run_multi_hop"]
