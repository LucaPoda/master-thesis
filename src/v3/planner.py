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
        confidence_weight: float = 0.0,
    ) -> None:
        self.graph = graph
        self.rot_cost = float(rot_cost)
        self.trans_cost = float(trans_cost)
        self.confidence_weight = float(confidence_weight)
        self.penalties: dict[tuple[NodeID, NodeID], float] = {}

    def clear_penalties(self) -> None:
        self.penalties.clear()

    def add_penalty(self, u: NodeID, v: NodeID, amount: float = 2.0, max_penalty: Optional[float] = None) -> None:
        val = self.penalties.get((u, v), 0.0) + float(amount)
        self.penalties[(u, v)] = min(float(max_penalty), val) if max_penalty is not None else val

    def _weight(self, u: NodeID, v: NodeID) -> float:
        return (
            self.graph.traversability_cost(
                u,
                v,
                rot_cost=self.rot_cost,
                trans_cost=self.trans_cost,
                confidence_weight=self.confidence_weight,
            )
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
        """Return cheapest path [start, ..., goal_node] via early-exit forward Dijkstra."""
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
                c = d + self._weight(u, v)
                if c < dist.get(v, math.inf):
                    dist[v] = c
                    prev[v] = u
                    heapq.heappush(heap, (c, v))
        if target is None:
            return None
        path: list[NodeID] = [target]
        cur_n = target
        while cur_n != start:
            cur_n = prev[cur_n]
            path.append(cur_n)
        path.reverse()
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
        abort_on_oscillation: bool = False,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.agent = agent
        self.controller = controller
        self.geometry = geometry
        self.dt = float(dt)
        self.max_edge_steps = int(max_edge_steps)
        self.max_attempts = int(max_attempts)
        self.abort_on_oscillation = bool(abort_on_oscillation)
        is_noisy = bool(getattr(getattr(agent, "sensor", None), "is_noisy", False))
        self.planner = DijkstraPlanner(
            agent.graph,
            rot_cost=rot_cost,
            trans_cost=trans_cost,
            confidence_weight=(3.0 if is_noisy else 0.0),
        )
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
        edge_fail_counts: dict[tuple[NodeID, NodeID], int] = {}
        loop_counts: dict[tuple[NodeID, NodeID], int] = {}
        attempts = 0
        replans = 0
        collisions = 0
        min_clr = math.inf
        best_rem_hops = math.inf
        no_progress_attempts = 0
        consec_stalls = 0

        if hasattr(self.controller, "reset_navigation"):
            self.controller.reset_navigation()
        prev_v: Optional[NodeID] = None
        prev_rot_sign: int = 0

        if hasattr(agent, "set_navigation_mode"):
            agent.set_navigation_mode(True)
        cached_path: Optional[list[NodeID]] = None
        cached_gn = -1
        cached_ge = -1
        penalties_dirty = True
        try:
            max_att = max(self.max_attempts, 90) if (self.geometry is None and agent.graph.num_nodes >= 60 and self.max_attempts >= 50) else self.max_attempts
            for _ in range(max_att):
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
                if (
                    cached_path is not None
                    and len(cached_path) >= 2
                    and cached_path[0] == cur
                    and not penalties_dirty
                    and self.planner.confidence_weight == 0.0
                    and agent.graph.num_nodes == cached_gn
                    and agent.graph.num_edges == cached_ge
                ):
                    path: Optional[list[NodeID]] = cached_path
                else:
                    path = self.planner.plan(cur, goal)
                    cached_path = path
                    cached_gn = agent.graph.num_nodes
                    cached_ge = agent.graph.num_edges
                    penalties_dirty = False
                if path is None or len(path) < 2:
                    break
                if self.on_reasoning is not None:
                    cost_map = self.planner.cost_to_go(goal)
                    cost_to_go_ser = {int(k): round(float(val), 2) for k, val in cost_map.items()}
                    edge_weights_ser = {
                        f"{min(eu, ev)}-{max(eu, ev)}": round(float(self.planner._weight(eu, ev)), 2)
                        for eu, ev, _ei in agent.graph.iter_edges()
                    }
                    penalties_ser = {f"{pu}->{pv}": round(float(pv_val), 2) for (pu, pv), pv_val in self.planner.penalties.items()}
                else:
                    cost_to_go_ser = {}
                    edge_weights_ser = {}
                    penalties_ser = {}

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

                # Detect pure-rotation sign for topological same-sign rotation fusion across consecutive edges
                cur_rot_sign = 0
                if edge_info is not None:
                    ekinds = getattr(edge_info, "kinds", set())
                    esig = edge_info.signature(u, v) if hasattr(edge_info, "signature") else None
                    if esig is not None and esig.kind == "rot" and esig.sign != 0:
                        cur_rot_sign = 1 if esig.sign > 0 else -1
                    elif "rot" in ekinds and "trans" not in ekinds and "holonomic" not in ekinds:
                        for src_m, dst_m, kind_m, sgn_m in sorted(getattr(edge_info, "moves", ())):
                            if src_m == u and dst_m == v and kind_m == "rot" and sgn_m != 0:
                                cur_rot_sign = 1 if sgn_m > 0 else -1
                                break
                fused_rot = (prev_v == u and prev_rot_sign != 0 and cur_rot_sign == prev_rot_sign)
                prev_v = v
                prev_rot_sign = cur_rot_sign

                if hasattr(self.controller, "set_lookahead_context"):
                    in_transit = len(path) >= 3
                    if in_transit:
                        next_ei = agent.graph.edge(path[1], path[2])
                        next_walls = tuple(sorted(next_ei.walls)) if next_ei is not None else ()
                        next_view = agent.graph.view_of(path[2])
                    else:
                        next_walls = ()
                        next_view = None
                    try:
                        self.controller.set_lookahead_context(next_view, next_walls, fused_rot=fused_rot, in_transit=in_transit)
                    except TypeError:
                        self.controller.set_lookahead_context(next_view, next_walls, fused_rot=fused_rot)

                if hasattr(self.controller, "set_edge_context"):
                    rc = edge_fail_counts.get((u, v), 0)
                    try:
                        self.controller.set_edge_context(u, v, edge_info, agent.sensor, retry_count=rc)
                    except TypeError:
                        self.controller.set_edge_context(u, v, edge_info, agent.sensor)
                last_cmd: Optional[Any] = None
                edge_collided = False
                self.controller.reset_edge(zu, zv, edge_walls, agent.get_pose(), self.geometry)
                for _step in range(self.max_edge_steps):
                    pose = agent.get_pose()
                    cmd = self.controller.compute_velocity(pose, zu, zv, edge_walls, self.geometry, self.dt)
                    last_cmd = cmd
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
                        edge_collided = True
                    if hit or agent.current_node != u:
                        break
                    if self.controller.is_stalled:
                        break

                is_noisy_nav = self.planner.confidence_weight > 0.0
                if (
                    is_noisy_nav
                    and agent.current_node == v
                    and not goal(v, zv)
                    and any(w.is_relation for w in edge_walls)
                    and last_cmd is not None
                    and not edge_collided
                ):
                    from v3.types import VelocityCmd as _VC
                    raw_settle = _VC(0.35 * last_cmd.vx, 0.35 * last_cmd.vy, 0.35 * last_cmd.omega)
                    for _st in range(3):
                        s_cmd = (
                            self.controller._apply_lidar_cbf(raw_settle, self.dt)
                            if hasattr(self.controller, "_apply_lidar_cbf")
                            else raw_settle
                        )
                        _sh, s_col = agent.step_control(
                            s_cmd,
                            self.dt,
                            potential=float(self.controller.last_potential),
                            min_clearance=float(self.controller.last_min_clearance),
                        )
                        if s_col:
                            collisions += 1
                            break
                        if agent.current_node != v:
                            break

                attempts += 1
                landed = agent.current_node
                # Short-cycle / ping-pong break (enabled under noisy perception or geometry-free egocentric mode
                # so exact v3.0 oracle routing stays untouched)
                use_loop_break = is_noisy_nav or (self.geometry is None)
                if use_loop_break and landed != u and landed in visited[-4:]:
                    lc = loop_counts.get((u, landed), 0) + 1
                    loop_counts[(u, landed)] = lc
                    if is_noisy_nav and len(visited) >= 2 and landed == visited[-2]:
                        esc = min(18.0, 6.0 * lc)
                    else:
                        esc = min(12.0, 4.0 * lc)
                    self.planner.add_penalty(u, landed, esc, max_penalty=60.0)
                    self.planner.add_penalty(landed, u, esc, max_penalty=60.0)
                    penalties_dirty = True
                if landed != u:
                    visited.append(landed)
                if landed != v:
                    edge_fail_counts[(u, v)] = edge_fail_counts.get((u, v), 0) + 1
                    mp = 60.0 if use_loop_break else None
                    self.planner.add_penalty(u, v, 4.0, max_penalty=mp)
                    if landed == u:
                        # Extra penalty if completely stuck on this edge from current pose
                        self.planner.add_penalty(u, v, 4.0, max_penalty=mp)
                    penalties_dirty = True
                    cached_path = None
                elif cached_path is not None and len(cached_path) >= 2 and cached_path[1] == v:
                    cached_path = cached_path[1:]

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

                if self.controller.is_stalled:
                    consec_stalls += 1
                else:
                    consec_stalls = 0
                if self.abort_on_oscillation:
                    if len(visited) >= 6 and len(set(visited[-6:])) <= 2:
                        break
                    if consec_stalls >= 2:
                        break
                    rem_now = (len(path) - 2) if landed == v else (len(path) - 1)
                    if rem_now < best_rem_hops:
                        best_rem_hops = rem_now
                        no_progress_attempts = 0
                    else:
                        no_progress_attempts += 1
                    if no_progress_attempts >= 6:
                        break
        finally:
            if hasattr(agent, "set_navigation_mode"):
                agent.set_navigation_mode(False)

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
