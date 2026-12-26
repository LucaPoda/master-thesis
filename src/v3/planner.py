"""Metric-free Dijkstra planner on O(1) StateGraph and closed-loop SymbolicNavigator."""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable, Optional

from v3.graph import StateGraph
from v3.ports import CellController
from v3.types import GoalPredicate, NavResult, NodeID, make_goal


class DijkstraPlanner:
    """Backward Dijkstra planner over StateGraph NodeIDs with directed failure penalties."""

    def __init__(
        self,
        graph: StateGraph,
        rot_cost: float = 1.0,
        trans_cost: float = 3.0,
    ) -> None:
        self.graph = graph
        self.rot_cost = float(rot_cost)
        self.trans_cost = float(trans_cost)
        self.penalties: dict[tuple[NodeID, NodeID], float] = {}

    def clear_penalties(self) -> None:
        self.penalties.clear()

    def add_penalty(self, u: NodeID, v: NodeID, amount: float = 2.0) -> None:
        self.penalties[(u, v)] = self.penalties.get((u, v), 0.0) + float(amount)

    def _weight(self, u: NodeID, v: NodeID) -> float:
        return (
            self.graph.traversability_cost(u, v, rot_cost=self.rot_cost, trans_cost=self.trans_cost)
            + self.penalties.get((u, v), 0.0)
        )

    def cost_to_go(self, goal: GoalPredicate) -> dict[NodeID, float]:
        """Compute minimum cost from every reachable NodeID to any node matching goal."""
        dist: dict[NodeID, float] = {}
        heap: list[tuple[float, NodeID]] = []
        for nid in self.graph.node_ids():
            if goal(nid, self.graph.view_of(nid)):
                dist[nid] = 0.0
                heapq.heappush(heap, (0.0, nid))

        while heap:
            d, v = heapq.heappop(heap)
            if d > dist.get(v, math.inf):
                continue
            for u in self.graph.neighbors(v):
                c = d + self._weight(u, v)
                if c < dist.get(u, math.inf):
                    dist[u] = c
                    heapq.heappush(heap, (c, u))
        return dist

    def plan(self, start: NodeID, goal: GoalPredicate) -> Optional[list[NodeID]]:
        """Return cheapest path [start, ..., goal_node], or None if unreachable."""
        dist = self.cost_to_go(goal)
        if start not in dist:
            return None
        path = [start]
        visited_guard = {start}
        while dist[path[-1]] > 0.0:
            cur = path[-1]
            cands = [v for v in self.graph.neighbors(cur) if v in dist and v not in visited_guard]
            if not cands:
                break
            nxt = min(cands, key=lambda v: dist[v] + self._weight(cur, v))
            path.append(nxt)
            visited_guard.add(nxt)
        return path


class SymbolicNavigator:
    """Closed-loop symbolic navigator executing Dijkstra plans via a pluggable CellController."""

    def __init__(
        self,
        agent: Any,
        controller: CellController,
        geometry: Any,
        dt: float = 0.05,
        max_edge_steps: int = 300,
        max_attempts: int = 60,
        rot_cost: float = 1.0,
        trans_cost: float = 3.0,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.agent = agent
        self.controller = controller
        self.geometry = geometry
        self.dt = float(dt)
        self.max_edge_steps = int(max_edge_steps)
        self.max_attempts = int(max_attempts)
        self.planner = DijkstraPlanner(agent.graph, rot_cost=rot_cost, trans_cost=trans_cost)
        self.on_reasoning = on_reasoning

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    def go(self, goal_spec: Any) -> NavResult:
        """Navigate closed-loop until a node satisfies goal_spec."""
        goal = make_goal(goal_spec)
        self.planner.clear_penalties()
        agent = self.agent
        start_idx = len(agent.trace) - 1
        visited: list[NodeID] = [agent.current_node]
        planned: list[NodeID] = []
        segments: list[dict[str, Any]] = []
        attempts = 0
        replans = 0
        collisions = 0
        min_clr = math.inf

        for _ in range(self.max_attempts):
            cur = agent.current_node
            if goal(cur, agent.graph.view_of(cur)):
                res = NavResult(
                    success=True,
                    planned=planned if planned else [cur],
                    visited=visited,
                    attempts=attempts,
                    replans=replans,
                    steps=(len(agent.trace) - 1) - start_idx,
                    start_index=start_idx,
                    end_index=len(agent.trace) - 1,
                    collisions=collisions,
                    min_obstacle_clearance=min_clr,
                    segments=segments,
                )
                self._emit_reasoning(
                    "nav_done",
                    f"Goal raggiunto! {res.steps} step, {res.collisions} collisioni, replan={res.replans}",
                    success=True,
                    steps=res.steps,
                    collisions=res.collisions,
                    visited=list(visited),
                )
                return res
            path = self.planner.plan(cur, goal)
            if path is None or len(path) < 2:
                break
            cost_map = self.planner.cost_to_go(goal)
            cost_to_go_ser = {int(k): round(float(val), 2) for k, val in cost_map.items()}
            edge_weights_ser = {
                f"{min(eu, ev)}-{max(eu, ev)}": round(float(self.planner._weight(eu, ev)), 2)
                for eu, ev, _ei in agent.graph.iter_edges()
            }
            penalties_ser = {f"{pu}->{pv}": round(float(pv_val), 2) for (pu, pv), pv_val in self.planner.penalties.items()}

            is_replan = False
            if not planned:
                planned = list(path)
                letters = [agent.graph.node_letter(n) for n in planned]
                self._emit_reasoning(
                    "nav_plan",
                    f"Piano Dijkstra: {' → '.join(letters)} (costo={cost_to_go_ser.get(cur, 0.0):.1f})",
                    planned=list(planned),
                    planned_letters=letters,
                    cost_to_go=cost_to_go_ser,
                    edge_weights=edge_weights_ser,
                    penalties=penalties_ser,
                )
            else:
                expected_idx = -1
                if cur in planned:
                    expected_idx = planned.index(cur)
                if expected_idx < 0 or path != planned[expected_idx:]:
                    replans += 1
                    is_replan = True

            u, v = path[0], path[1]
            u_let, v_let = agent.graph.node_letter(u), agent.graph.node_letter(v)
            zu = agent.graph.view_of(u)
            zv = agent.graph.view_of(v)
            edge_info = agent.graph.edge(u, v)
            edge_walls = tuple(sorted(edge_info.walls)) if edge_info is not None else ()
            walls_list = [[w.kind, w.a, w.b] for w in edge_walls]
            self._emit_reasoning(
                "nav_edge",
                f"{'[Replan] ' if is_replan else ''}Attraversamento arco {u_let} → {v_let}",
                u=u,
                v=v,
                u_letter=u_let,
                v_letter=v_let,
                walls=walls_list,
                replan=is_replan,
                planned=list(path),
                cost_to_go=cost_to_go_ser,
                edge_weights=edge_weights_ser,
                penalties=penalties_ser,
                controller_phase="align",
            )

            seg_i0 = len(agent.trace) - 1
            seg_phases: list[str] = []
            seg_pots: list[float] = []
            seg_clrs: list[float] = []
            prev_ctrl_phase = ""

            self.controller.reset_edge(zu, zv, edge_walls, agent.env.get_pose(), self.geometry)
            for _step in range(self.max_edge_steps):
                pose = agent.env.get_pose()
                cmd = self.controller.compute_velocity(pose, zu, zv, edge_walls, self.geometry, self.dt)
                pot = float(self.controller.last_potential)
                clr = float(self.controller.last_min_clearance)
                cphase = str(self.controller.last_phase)
                if cphase != prev_ctrl_phase:
                    prev_ctrl_phase = cphase
                    stage_lbl = "Centra nella cella" if cphase == "align" else "Apri la porta F_uv"
                    self._emit_reasoning(
                        "nav_phase",
                        f"{u_let}→{v_let}: {stage_lbl} ({cphase})",
                        u=u,
                        v=v,
                        u_letter=u_let,
                        v_letter=v_let,
                        controller_phase=cphase,
                        potential=round(pot, 4),
                        min_clearance=round(clr, 4),
                    )
                seg_phases.append(cphase)
                seg_pots.append(pot)
                seg_clrs.append(clr)
                if clr < min_clr:
                    min_clr = clr
                hit, col = agent.step_control(cmd, self.dt, potential=pot, min_clearance=clr)
                if col:
                    collisions += 1
                if hit or agent.current_node != u:
                    break
                if self.controller.is_stalled:
                    break

            attempts += 1
            landed = agent.current_node
            if landed != u:
                visited.append(landed)
            if landed != v:
                self.planner.add_penalty(u, v, 4.0)
                if landed == u:
                    # Extra penalty if completely stuck on this edge from current pose
                    self.planner.add_penalty(u, v, 4.0)

            segments.append(
                {
                    "u": u,
                    "v": v,
                    "landed": landed,
                    "i0": seg_i0,
                    "i1": len(agent.trace) - 1,
                    "phases": seg_phases,
                    "potentials": seg_pots,
                    "clearances": seg_clrs,
                }
            )

        success = goal(agent.current_node, agent.graph.view_of(agent.current_node))
        self._emit_reasoning(
            "nav_done",
            f"Navigazione terminata ({'successo' if success else 'fallita'}): {(len(agent.trace) - 1) - start_idx} step, {collisions} collisioni",
            success=bool(success),
            steps=(len(agent.trace) - 1) - start_idx,
            collisions=collisions,
            visited=list(visited),
        )
        return NavResult(
            success=success,
            planned=planned if planned else [visited[0]],
            visited=visited,
            attempts=attempts,
            replans=replans,
            steps=(len(agent.trace) - 1) - start_idx,
            start_index=start_idx,
            end_index=len(agent.trace) - 1,
            collisions=collisions,
            min_obstacle_clearance=min_clr,
            segments=segments,
        )
