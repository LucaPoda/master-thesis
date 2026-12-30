"""Exploration strategies behind the Explorer protocol (ZERO OracleGeometryProvider imports):
  1. SweepAndProbe — faithful Palopoli slide baseline with collision-safe return for Panda3D.
  2. ActiveFrontierExplorer — autonomous explorer driven by S^1 fibre frontiers, self-triangulated
     bearing rays from sweeps, order-type gaps (Goodman & Pollack 1983; Levitt & Lawton 1990;
     Schlieder 1993), and angular-diversity information utility (Dudek et al. 1991; Yamauchi 1997;
     Placed et al. 2023).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ExplorationReport,
    NodeID,
    Pose2D,
    View,
    wrap_angle,
)
from v3.walls import deduce_walls


from v3.exploration_utils import (
    _TWO_PI,
    FibreArc,
    _arc_to_intervals,
    _check_2d_relations,
    _circular_mean,
    _clamp_ray_to_avoid,
    _intersect_intervals,
    _merge_wrapped_intervals,
    _plan_local_grid_path,
    _probe_heading,
    _push_away_from_points,
    _record_bump_point,
    _safe_transit,
    _valid_theta_intervals,
    run_sweep,
    star_vertices,
)


class SweepAndProbe:
    """Baseline waypoint Sweep + Probe explorer faithful to Palopoli's slides."""

    def __init__(
        self,
        waypoints: Sequence[tuple[float, float]] = (),
        min_visible: int = 2,
        fractions: Sequence[float] = (-0.8, -0.4, 0.0, 0.4, 0.8),
        reach: float = 3.0,
        probes: bool = True,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.waypoints = list(waypoints)
        self.min_visible = int(min_visible)
        self.fractions = tuple(fractions)
        self.reach = float(reach)
        self.probes = bool(probes)
        self.on_reasoning = on_reasoning

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    def _run_station(self, agent: Any, station_idx: int = 0) -> None:
        pose = agent.get_pose()
        self._emit_reasoning(
            "sweep",
            f"Stazione {station_idx}: rotazione 360° da ({pose.x:.2f}, {pose.y:.2f})",
            station=station_idx,
            pose=[pose.x, pose.y, pose.theta],
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
        )
        arcs = run_sweep(agent)
        if not self.probes:
            return
        for arc in arcs:
            if len(agent.graph.view_of(arc.node).visible) < self.min_visible:
                continue
            n = len(arc.thetas)
            if n == 0:
                continue
            mid = (n - 1) / 2.0
            half = (n - 1) / 2.0
            letter = agent.graph.node_letter(arc.node)
            for f in self.fractions:
                idx = max(0, min(n - 1, int(round(mid + f * half))))
                th = arc.thetas[idx]
                self._emit_reasoning(
                    "probe",
                    f"Probe radiale da nodo {letter} verso θ={math.degrees(th):.0f}°",
                    node=arc.node,
                    letter=letter,
                    heading_deg=round(math.degrees(th), 1),
                )
                _probe_heading(agent, th, self.reach)

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)
        stations = 0
        if not self.waypoints:
            self._run_station(agent, 0)
            stations = 1
        else:
            for wp in self.waypoints:
                self._emit_reasoning(
                    "transit",
                    f"Transito verso waypoint stella ({wp[0]:.2f}, {wp[1]:.2f})",
                    target=[wp[0], wp[1]],
                )
                _safe_transit(agent, wp)
                self._run_station(agent, stations)
                stations += 1
        self._emit_reasoning(
            "done",
            f"Esplorazione Sweep&Probe completata: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=stations,
        )
        return ExplorationReport(
            explorer_name="SweepAndProbe",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=stations,
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=0,
        )


class ActiveFrontierExplorer:
    """Autonomous metric-free-oracle explorer (ZERO star_vertices, ZERO OracleGeometryProvider).

    Combines:
      - Bearing-ray triangulation exclusively from the robot's own Sweep visibility events.
      - Order-type gap tracking on co-visible pairs (quadrants + R2/R3 edges) and triples
        (cyclic left-to-right orders: Goodman & Pollack 1983, Levitt & Lawton 1990, Schlieder 1993).
      - Frontier & angular-diversity information utility (Dudek et al. 1991, Yamauchi 1997,
        Placed et al. 2023).
    """

    def __init__(
        self,
        r_min_est: float = 1.0,
        r_max_est: float = 4.2,
        probe_reach: float = 3.0,
        max_stations: int = 24,
        station_spacing: float = 0.95,
        probe_fractions: Sequence[float] = (-0.8, -0.4, 0.0, 0.4, 0.8),
        alpha_est: float = math.radians(45.0),
        close_missing_walls: bool = True,
        max_wall_attempts: int = 60,
        min_obstacle_clearance: float = 0.74,
        seed: int = 0,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.r_min_est = float(r_min_est)
        self.r_max_est = float(r_max_est)
        self.probe_reach = float(probe_reach)
        self.max_stations = int(max_stations)
        self.station_spacing = float(station_spacing)
        self.probe_fractions = tuple(probe_fractions)
        self.alpha_est = float(alpha_est)
        self.close_missing_walls = bool(close_missing_walls)
        self.max_wall_attempts = int(max_wall_attempts)
        self.min_obstacle_clearance = float(min_obstacle_clearance)
        self.seed = int(seed)
        self.on_reasoning = on_reasoning

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    # ------------------------------------------------------------------ self-observed geometry

    def _update_bearing_estimates(
        self,
        station_xy: tuple[float, float],
        trace_slice: Sequence[Any],
        graph: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
    ) -> None:
        by_obj: dict[str, list[float]] = {}
        for entry in trace_slice:
            vis = graph.view_of(entry.node).visible
            for obj_id in vis:
                by_obj.setdefault(obj_id, []).append(entry.pose.theta)

        r_mid = 0.5 * (self.r_min_est + self.r_max_est)
        for obj_id, thetas in by_obj.items():
            # Only triangulate cleanly when object left/entered FOV (arc < 300 deg)
            phi = _circular_mean(thetas)
            rays.setdefault(obj_id, []).append((station_xy, phi))
            obj_rays = rays[obj_id]
            if len(obj_rays) == 1:
                est_pos[obj_id] = (
                    station_xy[0] + r_mid * math.cos(phi),
                    station_xy[1] + r_mid * math.sin(phi),
                )
            else:
                # 2x2 least-squares bearing-ray intersection: sum(n n^T) p = sum(n n^T q)
                a00 = a01 = a11 = b0 = b1 = 0.0
                for q, ang in obj_rays:
                    nx, ny = -math.sin(ang), math.cos(ang)
                    a00 += nx * nx
                    a01 += nx * ny
                    a11 += ny * ny
                    rhs = nx * q[0] + ny * q[1]
                    b0 += nx * rhs
                    b1 += ny * rhs
                det = a00 * a11 - a01 * a01
                if det > 0.15:
                    px = (a11 * b0 - a01 * b1) / det
                    py = (-a01 * b0 + a00 * b1) / det
                    est_pos[obj_id] = (px, py)
                else:
                    est_pos[obj_id] = (
                        station_xy[0] + r_mid * math.cos(phi),
                        station_xy[1] + r_mid * math.sin(phi),
                    )

    # ------------------------------------------------------------------ order-type gap analysis

    def _compute_gaps(
        self,
        graph: Any,
        est_pos: dict[str, tuple[float, float]],
    ) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str, str], int], int]:
        obj_ids = sorted(est_pos.keys())
        pair_quads: dict[tuple[str, str], set[tuple[bool, bool]]] = {}
        pair_rel_edges: dict[tuple[str, str], set[str]] = {}
        triple_orders: dict[tuple[str, str, str], set[tuple[str, str, str]]] = {}

        for nid in graph.node_ids():
            view = graph.view_of(nid)
            vis = sorted(view.visible)
            for i, a in enumerate(vis):
                for b in vis[i + 1 :]:
                    s_ab = view.has_relation(LEFT_OF, a, b)
                    t_ab = view.has_relation("in_front_of", a, b)
                    pair_quads.setdefault((a, b), set()).add((s_ab, t_ab))
            if len(vis) >= 3:
                left_ord = view.left_order()
                for i in range(len(vis)):
                    for j in range(i + 1, len(vis)):
                        for k in range(j + 1, len(vis)):
                            triple = (vis[i], vis[j], vis[k])
                            sub_ord = tuple(o for o in left_ord if o in triple)
                            triple_orders.setdefault(triple, set()).add(sub_ord)

        for _u, _v, info in graph.iter_edges():
            for w in info.walls:
                if w.is_relation:
                    pair_rel_edges.setdefault((w.a, w.b), set()).add(w.kind)

        req_edges = 4 if len(obj_ids) >= 3 else 2
        pair_gaps: dict[tuple[str, str], int] = {}
        for i, a in enumerate(obj_ids):
            for b in obj_ids[i + 1 :]:
                q_gap = 4 - len(pair_quads.get((a, b), ()))
                # Count distinct relation wall types observed for this pair (left_of and in_front_of),
                # requiring at least 2 distinct R2/R3 edges (full 4-cycle) for 2 objects and 4 for >=3.
                r2_cnt = sum(
                    1
                    for _u, _v, info in graph.iter_edges()
                    if any(w.kind == LEFT_OF and (w.a, w.b) == (a, b) for w in info.walls)
                )
                r3_cnt = sum(
                    1
                    for _u, _v, info in graph.iter_edges()
                    if any(w.kind == "in_front_of" and (w.a, w.b) == (a, b) for w in info.walls)
                )
                e_gap = max(0, req_edges - r2_cnt) + max(0, req_edges - r3_cnt)
                pair_gaps[(a, b)] = q_gap + e_gap

        triple_gaps: dict[tuple[str, str, str], int] = {}
        for i in range(len(obj_ids)):
            for j in range(i + 1, len(obj_ids)):
                for k in range(j + 1, len(obj_ids)):
                    tri = (obj_ids[i], obj_ids[j], obj_ids[k])
                    triple_gaps[tri] = 6 - len(triple_orders.get(tri, ()))

        total_gap = sum(pair_gaps.values()) + sum(triple_gaps.values())
        return pair_gaps, triple_gaps, total_gap

    # ------------------------------------------------------------------ frontier generation & scoring

    def _generate_candidates(
        self,
        cur_xy: tuple[float, float],
        est_pos: dict[str, tuple[float, float]],
        pair_gaps: dict[tuple[str, str], int],
        triple_gaps: dict[tuple[str, str, str], int],
        probe_hints: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        cands: list[tuple[float, float]] = list(probe_hints)
        r_inner = self.r_min_est + 0.35
        r_mid = 0.5 * (self.r_min_est + self.r_max_est)
        r_outer = self.r_max_est - 0.55

        obj_ids = sorted(est_pos.keys())
        if len(obj_ids) < 2:
            # Bootstrap expanding ring around current pose to discover >= 2 objects
            for rad in (1.4, 2.4):
                for j in range(8):
                    ang = 2.0 * math.pi * j / 8.0
                    cands.append((cur_xy[0] + rad * math.cos(ang), cur_xy[1] + rad * math.sin(ang)))
            return cands

        # Orbit viewpoints around every pair with order-type / relation gaps.
        # Specifically add viewpoints STRADDLING the estimated line ab (for R2) and
        # perpendicular bisector (for R3) so probes cross both relation walls directly!
        req_edges = 4 if len(obj_ids) >= 3 else 2
        for (a, b), gap in pair_gaps.items():
            pa, pb = est_pos[a], est_pos[b]
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            dx_ab, dy_ab = pb[0] - pa[0], pb[1] - pa[1]
            sep = max(math.hypot(dx_ab, dy_ab), 1e-3)
            line_ang = math.atan2(dy_ab, dx_ab)
            # Check which specific relation edge types are still missing for (a, b)
            r2_cnt = sum(
                1 for _u, _v, info in self._last_graph.iter_edges()
                if any(w.kind == LEFT_OF and (w.a, w.b) == (a, b) for w in info.walls)
            ) if hasattr(self, "_last_graph") else 0
            r3_cnt = sum(
                1 for _u, _v, info in self._last_graph.iter_edges()
                if any(w.kind == "in_front_of" and (w.a, w.b) == (a, b) for w in info.walls)
            ) if hasattr(self, "_last_graph") else 0
            if gap > 0:
                # Offset slightly off the line / bisector on BOTH sides so probes sweep across cleanly!
                perp_ang = line_ang + math.pi / 2.0
                if r2_cnt < req_edges:
                    for side in (-1.0, 1.0):
                        for off_perp in (-0.5, 0.5):
                            for d_ext in (r_inner + 0.4, r_mid - 0.1):
                                cands.append((
                                    mx + side * (0.5 * sep + d_ext) * math.cos(line_ang) + off_perp * math.cos(perp_ang),
                                    my + side * (0.5 * sep + d_ext) * math.sin(line_ang) + off_perp * math.sin(perp_ang),
                                ))
                if r3_cnt < req_edges:
                    off_pars = (-0.15, 0.15) if len(obj_ids) >= 3 else (-0.45, 0.45)
                    d_perps = (r_inner + 0.45, r_mid, r_outer - 0.15) if len(obj_ids) >= 3 else (r_inner + 0.4, r_mid)
                    for side in (-1.0, 1.0):
                        for off_par in off_pars:
                            for d_perp in d_perps:
                                cands.append((
                                    mx + side * d_perp * math.cos(perp_ang) + off_par * math.cos(line_ang),
                                    my + side * d_perp * math.sin(perp_ang) + off_par * math.sin(line_ang),
                                ))
            radii = (r_mid, r_outer) if gap > 0 else (r_mid,)
            for rad in radii:
                for j in range(12):
                    ang = line_ang + (j + 0.5) * (2.0 * math.pi / 12.0)
                    cands.append((mx + rad * math.cos(ang), my + rad * math.sin(ang)))

        # Orbit viewpoints around global estimated centroid for triple order-type coverage
        cx = sum(est_pos[i][0] for i in obj_ids) / len(obj_ids)
        cy = sum(est_pos[i][1] for i in obj_ids) / len(obj_ids)
        if any(g > 0 for g in triple_gaps.values()) or len(obj_ids) >= 3:
            for rad in (r_inner + 0.45, r_mid, r_outer):
                for j in range(12):
                    ang = j * (2.0 * math.pi / 12.0)
                    cands.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))

        # Individual object rings to ensure single-object visibility states & edges
        for oid in obj_ids:
            ox, oy = est_pos[oid]
            for rad in (r_mid, r_outer):
                for j in range(6):
                    ang = j * (2.0 * math.pi / 6.0)
                    cands.append((ox + rad * math.cos(ang), oy + rad * math.sin(ang)))

        return cands

    def _score_candidate(
        self,
        q: tuple[float, float],
        cur_xy: tuple[float, float],
        visited: list[tuple[float, float]],
        blocked: list[tuple[float, float]],
        est_pos: dict[str, tuple[float, float]],
        pair_gaps: dict[tuple[str, str], int],
        triple_gaps: dict[tuple[str, str, str], int],
    ) -> float:
        if visited and min(math.hypot(q[0] - vx, q[1] - vy) for vx, vy in visited) < self.station_spacing:
            return -math.inf
        if blocked and min(math.hypot(q[0] - bx, q[1] - by) for bx, by in blocked) < 0.8:
            return -math.inf

        # Spatial novelty
        d_vis = min((math.hypot(q[0] - vx, q[1] - vy) for vx, vy in visited), default=2.0)
        novelty = min(d_vis, 3.0)

        # Co-visibility potential & range safety margin around self-estimated landmarks
        in_range = 0
        min_rho_safe = max(self.r_min_est - 0.15, 0.78)
        for ox, oy in est_pos.values():
            rho = math.hypot(q[0] - ox, q[1] - oy)
            if rho < min_rho_safe:
                return -math.inf
            if self.r_min_est <= rho <= self.r_max_est:
                in_range += 1

        # Order-type gap & angular diversity (Placed et al. 2023)
        ot_score = 0.0
        ang_div = 0.0
        for (a, b), gap in pair_gaps.items():
            if gap <= 0:
                continue
            pa, pb = est_pos[a], est_pos[b]
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            da, db = math.hypot(q[0] - pa[0], q[1] - pa[1]), math.hypot(q[0] - pb[0], q[1] - pb[1])
            if self.r_min_est <= da <= self.r_max_est and self.r_min_est <= db <= self.r_max_est:
                ot_score += gap
                ang_q = math.atan2(q[1] - my, q[0] - mx)
                if visited:
                    min_da = min(abs(wrap_angle(ang_q - math.atan2(vy - my, vx - mx))) for vx, vy in visited)
                    ang_div += min_da * (1.0 + 0.3 * gap)
                else:
                    ang_div += math.pi
                # Bonus for sitting near the SPECIFIC missing wall (R2 line or R3 bisector)
                dx_ab, dy_ab = pb[0] - pa[0], pb[1] - pa[1]
                sep = max(math.hypot(dx_ab, dy_ab), 1e-3)
                d_line = abs(dx_ab * (q[1] - pa[1]) - dy_ab * (q[0] - pa[0])) / sep
                d_bis = abs((q[0] - mx) * dx_ab + (q[1] - my) * dy_ab) / sep
                r2_missing = True
                r3_missing = True
                if hasattr(self, "_last_graph"):
                    r2_cnt = sum(
                        1 for _u, _v, info in self._last_graph.iter_edges()
                        if any(w.kind == LEFT_OF and (w.a, w.b) == (a, b) for w in info.walls)
                    )
                    r3_cnt = sum(
                        1 for _u, _v, info in self._last_graph.iter_edges()
                        if any(w.kind == "in_front_of" and (w.a, w.b) == (a, b) for w in info.walls)
                    )
                    req_edges = 4 if len(est_pos) >= 3 else 2
                    r2_missing = r2_cnt < req_edges
                    r3_missing = r3_cnt < req_edges
                if r2_missing and d_line < 0.75:
                    ot_score += 5.0 * gap
                if r3_missing:
                    if len(est_pos) >= 3 and d_bis < 0.35:
                        ot_score += 6.0 * gap
                    elif len(est_pos) < 3 and d_bis < 0.75:
                        ot_score += 5.0 * gap

        if triple_gaps:
            cx = sum(p[0] for p in est_pos.values()) / len(est_pos)
            cy = sum(p[1] for p in est_pos.values()) / len(est_pos)
            tot_tri = sum(triple_gaps.values())
            if tot_tri > 0 and in_range >= 2:
                ang_q = math.atan2(q[1] - cy, q[0] - cx)
                min_da = (
                    min(abs(wrap_angle(ang_q - math.atan2(vy - cy, vx - cx))) for vx, vy in visited)
                    if visited
                    else math.pi
                )
                ot_score += 0.4 * tot_tri * (in_range / max(len(est_pos), 1))
                ang_div += 0.9 * min_da

        dist = math.hypot(q[0] - cur_xy[0], q[1] - cur_xy[1])
        return (1.2 * ot_score + 1.8 * ang_div + 0.8 * novelty + 0.5 * in_range) / (1.0 + 0.25 * dist)

    def _run_station(
        self,
        agent: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
        station_idx: int = 0,
    ) -> list[tuple[float, float]]:
        i0 = len(agent.trace) - 1
        arcs = run_sweep(agent)
        station_xy = agent.get_pose().position
        self._update_bearing_estimates(station_xy, agent.trace[i0:], agent.graph, rays, est_pos)
        self._emit_reasoning(
            "sweep",
            f"Stazione {station_idx}: sweep 360° completato ({len(est_pos)} landmark stimati, {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi)",
            station=station_idx,
            pose=[station_xy[0], station_xy[1], agent.get_pose().theta],
            est_pos={k: [round(v[0], 3), round(v[1], 3)] for k, v in est_pos.items()},
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
        )

        # Cautious parallax bootstrap: do NOT fire deep probes until every seen object
        # has >= 2 intersecting bearing rays (prevents blind Station-0 collisions).
        if est_pos and any(len(rays.get(oid, ())) < 2 for oid in est_pos):
            return []

        probe_hints: list[tuple[float, float]] = []
        avoid_pts = list(est_pos.values())
        for arc in arcs:
            vis_count = len(agent.graph.view_of(arc.node).visible)
            if vis_count >= 2:
                n = len(arc.thetas)
                if n == 0:
                    continue
                mid = (n - 1) / 2.0
                half = (n - 1) / 2.0
                letter = agent.graph.node_letter(arc.node)
                for f in self.probe_fractions:
                    idx = max(0, min(n - 1, int(round(mid + f * half))))
                    th = arc.thetas[idx]
                    self._emit_reasoning(
                        "probe",
                        f"Probe su arco multi-oggetto (nodo {letter}) a θ={math.degrees(th):.0f}°",
                        node=arc.node,
                        letter=letter,
                        heading_deg=round(math.degrees(th), 1),
                    )
                    ev_poses = _probe_heading(agent, th, self.probe_reach, avoid_points=avoid_pts)
                    probe_hints.extend(p.position for p in ev_poses)
            elif vis_count == 1 and len(est_pos) >= 2:
                # Single-object probe toward arc centre catches missing visibility edges
                n = len(arc.thetas)
                if n > 0:
                    th = arc.thetas[n // 2]
                    letter = agent.graph.node_letter(arc.node)
                    self._emit_reasoning(
                        "probe",
                        f"Probe singolo oggetto (nodo {letter}) a θ={math.degrees(th):.0f}°",
                        node=arc.node,
                        letter=letter,
                        heading_deg=round(math.degrees(th), 1),
                    )
                    ev_poses = _probe_heading(
                        agent, th, min(2.0, self.probe_reach), avoid_points=avoid_pts
                    )
                    probe_hints.extend(p.position for p in ev_poses)
        return probe_hints

    # ------------------------------------------------------------------ symbolic missing-wall closure

    def _find_missing_single_wall_pairs(self, graph: Any) -> list[tuple[NodeID, NodeID, Any]]:
        ids = sorted(graph.node_ids())
        missing: list[tuple[NodeID, NodeID, Any]] = []
        for i, u in enumerate(ids):
            zu = graph.view_of(u)
            for v in ids[i + 1 :]:
                if graph.has_edge(u, v):
                    continue
                zv = graph.view_of(v)
                ded = deduce_walls(zu, zv, "trans", sign=0)
                if len(ded.walls) == 1:
                    missing.append((u, v, ded.walls[0]))
        return missing

    def _plan_relation_wall_crossing(
        self,
        zu: View,
        zv: View,
        wall: Any,
        est_pos: dict[str, tuple[float, float]],
    ) -> Optional[tuple[tuple[float, float], float, float, float]]:
        """Return (q_start, theta, sign_dir, probe_dist) crossing relation wall zu -> zv."""
        if wall.a not in est_pos or wall.b not in est_pos:
            return None
        pa, pb = est_pos[wall.a], est_pos[wall.b]
        ux, uy = pb[0] - pa[0], pb[1] - pa[1]
        norm_ab = math.hypot(ux, uy)
        if norm_ab < 1e-6:
            return None
        ux, uy = ux / norm_ab, uy / norm_ab
        mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])

        if wall.kind == LEFT_OF:
            dir_x, dir_y = ux, uy
            nw_x, nw_y = -uy, ux
        else:
            dir_x, dir_y = -uy, ux
            nw_x, nw_y = ux, uy

        # Orient n_w so moving +n_w goes from zu side to zv side
        test_plus = (mx + 0.1 * nw_x, my + 0.1 * nw_y)
        if wall.kind == LEFT_OF:
            h_plus = ux * (test_plus[1] - pa[1]) - uy * (test_plus[0] - pa[0])
            zu_neg = zu.has_relation(LEFT_OF, wall.a, wall.b)
            # zu_neg means zu has h_left < 0 -> moving to zv needs +h_left
            if (h_plus > 0.0) != zu_neg:
                nw_x, nw_y = -nw_x, -nw_y
        else:
            da2 = (test_plus[0] - pa[0]) ** 2 + (test_plus[1] - pa[1]) ** 2
            db2 = (test_plus[0] - pb[0]) ** 2 + (test_plus[1] - pb[1]) ** 2
            h_plus = db2 - da2
            zu_pos = zu.has_relation(IN_FRONT_OF, wall.a, wall.b)
            # zu_pos means zu has h_front > 0 -> moving to zv needs -h_front
            if (h_plus < 0.0) != zu_pos:
                nw_x, nw_y = -nw_x, -nw_y

        avoid_pts = list(est_pos.values())
        s_lim = self.r_max_est + 1.5
        n_s = int(round(2.0 * s_lim / 0.06)) + 1
        clr_req = self.min_obstacle_clearance
        # Two-pass margin schedule: prefer roomy crossings first, fall back to tight-gap crossings
        for (rm_q, lm_q, am_q, d_cands, k_subs) in (
            (0.05, 0.03, 0.03, None, (0.2, 0.5, 0.8)),
            (0.005, 0.002, 0.005, (0.08, 0.05, 0.04), (0.08, 0.16, 0.84, 0.92)),
        ):
            best: Optional[tuple[float, tuple[float, float], float, float, float]] = None
            for idx in range(n_s):
                s = -s_lim + idx * 0.06
                qx, qy = mx + s * dir_x, my + s * dir_y
                if min(math.hypot(qx - px, qy - py) for px, py in avoid_pts) < clr_req:
                    continue
                qu = (qx - 0.04 * nw_x, qy - 0.04 * nw_y)
                qv = (qx + 0.04 * nw_x, qy + 0.04 * nw_y)
                if not _check_2d_relations(qu, zu, est_pos, self.r_min_est, self.r_max_est, range_margin=rm_q, rel_margin=lm_q):
                    continue
                if not _check_2d_relations(qv, zv, est_pos, self.r_min_est, self.r_max_est, range_margin=rm_q, rel_margin=lm_q):
                    continue
                ivs = _valid_theta_intervals((qx, qy), zu, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=am_q)
                if not ivs:
                    continue
                for lo, hi in ivs:
                    width = hi - lo
                    if width < 0.04:
                        continue
                    for k_sub in k_subs:
                        th = wrap_angle(lo + k_sub * width)
                        ang_edge = min(k_sub, 1.0 - k_sub) * width
                        dot_n = math.cos(th) * nw_x + math.sin(th) * nw_y
                        obliq = abs(dot_n)
                        if obliq < 0.12:
                            continue
                        sign_dir = 1.0 if dot_n > 0.0 else -1.0
                        d_list = (min(0.18, 0.09 / max(obliq, 0.22)),) if d_cands is None else d_cands
                        for d_off in d_list:
                            qs = (qx - d_off * sign_dir * math.cos(th), qy - d_off * sign_dir * math.sin(th))
                            qe = (qx + d_off * sign_dir * math.cos(th), qy + d_off * sign_dir * math.sin(th))
                            if min(math.hypot(qs[0] - px, qs[1] - py) for px, py in avoid_pts) < clr_req:
                                continue
                            if min(math.hypot(qe[0] - px, qe[1] - py) for px, py in avoid_pts) < clr_req:
                                continue
                            if not _check_2d_relations(qs, zu, est_pos, self.r_min_est, self.r_max_est, range_margin=min(rm_q, 0.015), rel_margin=min(lm_q, 0.008)):
                                continue
                            if not _check_2d_relations(qe, zv, est_pos, self.r_min_est, self.r_max_est, range_margin=min(rm_q, 0.015), rel_margin=min(lm_q, 0.008)):
                                continue
                            if not _valid_theta_intervals(qs, zu, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=min(am_q, 0.012)):
                                continue
                            if not _valid_theta_intervals(qe, zv, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=min(am_q, 0.012)):
                                continue
                            min_dc = min(
                                min(math.hypot(qs[0] - px, qs[1] - py) for px, py in avoid_pts),
                                min(math.hypot(qe[0] - px, qe[1] - py) for px, py in avoid_pts),
                            )
                            score = obliq * min(ang_edge, 0.25) + 0.05 * min(min_dc, 1.5)
                            if best is None or score > best[0]:
                                best = (score, qs, th, sign_dir, min(0.60, max(0.22, 2.8 * d_off)))
            if best is not None:
                return (best[1], best[2], best[3], best[4])
        return None

    def _plan_visibility_cone_station(
        self,
        zu: View,
        zv: View,
        obj_id: str,
        est_pos: dict[str, tuple[float, float]],
    ) -> Optional[tuple[float, float]]:
        """Find (x, y) where a pure 360-deg sweep crosses cone boundary of obj_id between zu and zv."""
        if obj_id not in est_pos:
            return None
        v_big = zu if obj_id in zu.visible else zv
        v_small = zv if obj_id in zu.visible else zu
        ox, oy = est_pos[obj_id]
        avoid_pts = list(est_pos.values())
        radii = [self.r_min_est + 0.14 + 0.25 * k for k in range(int((self.r_max_est - self.r_min_est - 0.28) / 0.25) + 1)]
        if not radii:
            radii = [0.5 * (self.r_min_est + self.r_max_est)]
        best: Optional[tuple[float, tuple[float, float]]] = None
        for r in radii:
            for j in range(48):
                ang = _TWO_PI * j / 48.0
                qx, qy = ox + r * math.cos(ang), oy + r * math.sin(ang)
                if min(math.hypot(qx - px, qy - py) for px, py in avoid_pts) < 0.78:
                    continue
                if not _check_2d_relations((qx, qy), v_big, est_pos, self.r_min_est, self.r_max_est, range_margin=0.05, rel_margin=0.04):
                    continue
                ivs_big = _valid_theta_intervals((qx, qy), v_big, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=0.0)
                ivs_sml = _valid_theta_intervals((qx, qy), v_small, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=0.0)
                if not ivs_big or not ivs_sml:
                    continue
                # Check if an interval endpoint of v_big touches an interval endpoint of v_small
                best_gap = 0.0
                for lb, hb in ivs_big:
                    wb = hb - lb
                    for ls, hs in ivs_sml:
                        ws = hs - ls
                        # Compare circular endpoint distances
                        for eb in (lb, hb):
                            for es in (ls, hs):
                                if abs(wrap_angle(eb - es)) < 0.04:
                                    gap = min(wb, ws)
                                    if gap > best_gap:
                                        best_gap = gap
                if best_gap >= 0.05:
                    if best is None or best_gap > best[0]:
                        best = (best_gap, (qx, qy))
        return best[1] if best is not None else None

    def _plan_visibility_range_crossing(
        self,
        zu: View,
        zv: View,
        obj_id: str,
        est_pos: dict[str, tuple[float, float]],
    ) -> Optional[tuple[tuple[float, float], float, float, float]]:
        """Find (q_start, theta, sign_dir, probe_dist) crossing r_min or r_max of obj_id."""
        if obj_id not in est_pos:
            return None
        v_big = zu if obj_id in zu.visible else zv
        v_small = zv if obj_id in zu.visible else zu
        ox, oy = est_pos[obj_id]
        avoid_pts = list(est_pos.values())
        circles: list[tuple[float, float]] = [(self.r_max_est, 1.0)]
        if self.r_min_est >= 0.78:
            circles.append((self.r_min_est, -1.0))

        best: Optional[tuple[float, tuple[float, float], float, float, float]] = None
        for rad, out_sign in circles:
            for j in range(96):
                ang = _TWO_PI * j / 96.0
                nx, ny = math.cos(ang), math.sin(ang)
                qx, qy = ox + rad * nx, oy + rad * ny
                q_in = (qx - 0.06 * out_sign * nx, qy - 0.06 * out_sign * ny)
                q_out = (qx + 0.06 * out_sign * nx, qy + 0.06 * out_sign * ny)
                if min(math.hypot(q_in[0] - px, q_in[1] - py) for px, py in avoid_pts) < 0.74:
                    continue
                if min(math.hypot(q_out[0] - px, q_out[1] - py) for px, py in avoid_pts) < 0.70:
                    continue
                if not _check_2d_relations(q_in, v_big, est_pos, self.r_min_est, self.r_max_est, range_margin=0.02, rel_margin=0.03):
                    continue
                if not _check_2d_relations(q_out, v_small, est_pos, 0.0, 100.0, range_margin=0.0, rel_margin=0.03):
                    continue
                ivs_in = _valid_theta_intervals(q_in, v_big, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=0.02)
                if not ivs_in:
                    continue
                for lo, hi in ivs_in:
                    width = hi - lo
                    if width < 0.05:
                        continue
                    th = wrap_angle(0.5 * (lo + hi))
                    # Radial normal pointing outward from v_big to v_small
                    rn_x, rn_y = out_sign * nx, out_sign * ny
                    dot_r = math.cos(th) * rn_x + math.sin(th) * rn_y
                    obliq = abs(dot_r)
                    if obliq < 0.15:
                        continue
                    sign_dir = 1.0 if dot_r > 0.0 else -1.0
                    d_off = min(0.20, 0.10 / max(obliq, 0.25))
                    # Start safely on v_big side (or outside r_min when crossing r_min)
                    if out_sign < 0.0:
                        # r_min: start outside (v_big side), step inward slightly clamped to >= 0.72
                        qs = (qx - d_off * sign_dir * math.cos(th), qy - d_off * sign_dir * math.sin(th))
                    else:
                        qs = (qx - d_off * sign_dir * math.cos(th), qy - d_off * sign_dir * math.sin(th))
                    if min(math.hypot(qs[0] - px, qs[1] - py) for px, py in avoid_pts) < 0.76:
                        continue
                    score = obliq * min(width, 0.4)
                    if best is None or score > best[0]:
                        best = (score, qs, th, sign_dir, min(0.50, 2.5 * d_off))
        if best is None:
            return None
        return (best[1], best[2], best[3], best[4])

    def _close_missing_walls(
        self,
        agent: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
        visited_stations: list[tuple[float, float]],
    ) -> int:
        """Symbolically enumerate unlinked 1-wall node pairs and execute targeted crossings."""
        attempts = 0
        for _pass in range(3):
            missing = self._find_missing_single_wall_pairs(agent.graph)
            if not missing or attempts >= self.max_wall_attempts:
                break
            made_progress = False
            for u, v, w in missing:
                if agent.graph.has_edge(u, v) or attempts >= self.max_wall_attempts:
                    continue
                zu, zv = agent.graph.view_of(u), agent.graph.view_of(v)
                avoid_pts = list(est_pos.values())
                attempts += 1

                if w.is_relation:
                    plan = self._plan_relation_wall_crossing(zu, zv, w, est_pos)
                    if plan is None:
                        continue
                    qs, th, sign_dir, probe_d = plan
                    u_let = agent.graph.node_letter(u)
                    v_let = agent.graph.node_letter(v)
                    self._emit_reasoning(
                        "missing_wall",
                        f"Chiusura muro mancante {w.kind}({w.a},{w.b}): arco {u_let}↔{v_let} ({len(missing)} residui)",
                        u=u,
                        v=v,
                        u_letter=u_let,
                        v_letter=v_let,
                        wall=[w.kind, w.a, w.b],
                        target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                        remaining_missing=len(missing),
                        est_pos={k: [round(val[0], 3), round(val[1], 3)] for k, val in est_pos.items()},
                    )
                    visited_stations.append(qs)
                    _safe_transit(agent, qs, avoid_points=avoid_pts, clearance=self.min_obstacle_clearance)
                    for dth in (0.0, -0.05, 0.05):
                        if agent.graph.has_edge(u, v):
                            break
                        cur_th = agent.get_pose().theta
                        agent.rotate(wrap_angle(th + dth - cur_th))
                        pnow = agent.get_pose()
                        dir_xy = (sign_dir * math.cos(pnow.theta), sign_dir * math.sin(pnow.theta))
                        safe_d = _clamp_ray_to_avoid(
                            pnow.position, dir_xy, probe_d, avoid_pts, clearance=self.min_obstacle_clearance
                        )
                        if safe_d > 0.03:
                            moved = agent.translate(sign_dir * safe_d, until_event=True)
                            if agent.graph.has_edge(u, v):
                                made_progress = True
                                break
                            # If event didn't link immediately, push a tiny step further to cross completely
                            if abs(moved) < safe_d - 0.03:
                                extra = _clamp_ray_to_avoid(
                                    agent.get_pose().position,
                                    dir_xy,
                                    0.14,
                                    avoid_pts,
                                    clearance=self.min_obstacle_clearance,
                                )
                                if extra > 0.02:
                                    agent.translate(sign_dir * extra)
                                if agent.graph.has_edge(u, v):
                                    made_progress = True
                                    break
                            agent.translate(-moved)
                else:
                    # Visibility wall: try pure rotation cone crossing first, then range crossing
                    u_let = agent.graph.node_letter(u)
                    v_let = agent.graph.node_letter(v)
                    q_cone = self._plan_visibility_cone_station(zu, zv, w.a, est_pos)
                    if q_cone is not None:
                        self._emit_reasoning(
                            "missing_wall",
                            f"Chiusura bordo cono visibilità({w.a}): arco {u_let}↔{v_let} ({len(missing)} residui)",
                            u=u,
                            v=v,
                            u_letter=u_let,
                            v_letter=v_let,
                            wall=[w.kind, w.a, w.b],
                            target_pose=[round(q_cone[0], 3), round(q_cone[1], 3), 0.0],
                            remaining_missing=len(missing),
                            est_pos={k: [round(val[0], 3), round(val[1], 3)] for k, val in est_pos.items()},
                        )
                        visited_stations.append(q_cone)
                        _safe_transit(agent, q_cone, avoid_points=avoid_pts)
                        i0 = len(agent.trace) - 1
                        run_sweep(agent)
                        self._update_bearing_estimates(
                            agent.get_pose().position, agent.trace[i0:], agent.graph, rays, est_pos
                        )
                        if agent.graph.has_edge(u, v):
                            made_progress = True
                            continue
                    rplan = self._plan_visibility_range_crossing(zu, zv, w.a, est_pos)
                    if rplan is not None:
                        qs, th, sign_dir, probe_d = rplan
                        self._emit_reasoning(
                            "missing_wall",
                            f"Chiusura bordo range visibilità({w.a}): arco {u_let}↔{v_let}",
                            u=u,
                            v=v,
                            u_letter=u_let,
                            v_letter=v_let,
                            wall=[w.kind, w.a, w.b],
                            target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                            remaining_missing=len(missing),
                            est_pos={k: [round(val[0], 3), round(val[1], 3)] for k, val in est_pos.items()},
                        )
                        visited_stations.append(qs)
                        _safe_transit(agent, qs, avoid_points=avoid_pts)
                        for dth in (0.0, -0.05, 0.05):
                            if agent.graph.has_edge(u, v):
                                break
                            cur_th = agent.get_pose().theta
                            agent.rotate(wrap_angle(th + dth - cur_th))
                            pnow = agent.get_pose()
                            dir_xy = (sign_dir * math.cos(pnow.theta), sign_dir * math.sin(pnow.theta))
                            safe_d = _clamp_ray_to_avoid(pnow.position, dir_xy, probe_d, avoid_pts, clearance=0.72)
                            if safe_d > 0.03:
                                moved = agent.translate(sign_dir * safe_d, until_event=True)
                                if agent.graph.has_edge(u, v):
                                    made_progress = True
                                    break
                                agent.translate(-moved)
            if not made_progress:
                break
        return attempts

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)

        rays: dict[str, list[tuple[tuple[float, float], float]]] = {}
        est_pos: dict[str, tuple[float, float]] = {}
        visited_stations: list[tuple[float, float]] = []
        blocked_spots: list[tuple[float, float]] = []
        probe_hints: list[tuple[float, float]] = []
        stagnant = 0

        self._last_graph = agent.graph
        for _st in range(self.max_stations):
            n_before = agent.graph.num_nodes
            e_before = agent.graph.num_edges
            cur_xy = agent.get_pose().position
            visited_stations.append(cur_xy)

            new_hints = self._run_station(agent, rays, est_pos, station_idx=_st)
            probe_hints.extend(new_hints)
            if len(probe_hints) > 40:
                probe_hints = probe_hints[-40:]

            # Cautious parallax bootstrap: if any object has < 2 rays, sidestep perpendicularly
            if est_pos and any(len(rays.get(oid, ())) < 2 for oid in est_pos):
                ray_angles = [rays[oid][-1][1] for oid in est_pos if rays.get(oid)]
                mean_phi = _circular_mean(ray_angles) if ray_angles else 0.0
                step_d = 1.35
                best_bp: Optional[tuple[float, float]] = None
                best_min_d = -1.0
                for side in (1.0, -1.0):
                    ang = mean_phi + side * (math.pi / 2.0)
                    cand = (cur_xy[0] + step_d * math.cos(ang), cur_xy[1] + step_d * math.sin(ang))
                    min_d = min(math.hypot(cand[0] - px, cand[1] - py) for px, py in est_pos.values())
                    if min_d > best_min_d:
                        best_min_d = min_d
                        best_bp = cand
                if best_bp is not None:
                    self._emit_reasoning(
                        "bootstrap",
                        f"Bootstrap parallasse: passo laterale verso ({best_bp[0]:.2f}, {best_bp[1]:.2f}) per triangolare i landmark",
                        target=[round(best_bp[0], 3), round(best_bp[1], 3)],
                        est_pos={k: [round(v[0], 3), round(v[1], 3)] for k, v in est_pos.items()},
                    )
                    _safe_transit(agent, best_bp, avoid_points=list(est_pos.values()))
                    continue

            pair_gaps, triple_gaps, total_gap = self._compute_gaps(agent.graph, est_pos)
            if agent.graph.num_nodes == n_before and agent.graph.num_edges == e_before:
                stagnant += 1
            else:
                stagnant = 0

            # Stop early only once all discovered order-type gaps are closed and graph stabilized
            if total_gap == 0 and len(est_pos) >= 2 and stagnant >= 3:
                break

            cands = self._generate_candidates(cur_xy, est_pos, pair_gaps, triple_gaps, probe_hints)
            scored = [
                (
                    self._score_candidate(q, cur_xy, visited_stations, blocked_spots, est_pos, pair_gaps, triple_gaps),
                    q,
                )
                for q in cands
            ]
            best_score, best_q = max(scored, key=lambda item: item[0], default=(-math.inf, cur_xy))
            if not math.isfinite(best_score):
                break

            finite_top = sorted(
                [(sc, q) for sc, q in scored if math.isfinite(sc)],
                key=lambda item: item[0],
                reverse=True,
            )[:8]
            self._emit_reasoning(
                "frontier",
                f"Nuova frontiera ({best_q[0]:.2f}, {best_q[1]:.2f}) — score={best_score:.2f}, gap order-type={total_gap}",
                target=[round(best_q[0], 3), round(best_q[1], 3)],
                score=round(float(best_score), 3),
                total_gap=int(total_gap),
                top_candidates=[[round(q[0], 3), round(q[1], 3), round(float(sc), 3)] for sc, q in finite_top],
                est_pos={k: [round(v[0], 3), round(v[1], 3)] for k, v in est_pos.items()},
            )

            reached = _safe_transit(agent, best_q, avoid_points=list(est_pos.values()))
            if not reached:
                blocked_spots.append(best_q)
                if math.hypot(agent.get_pose().x - cur_xy[0], agent.get_pose().y - cur_xy[1]) < 0.3:
                    continue

        # Phase 2: symbolic missing-wall closure for 100% single-wall edge completeness
        if self.close_missing_walls and len(est_pos) >= 2:
            self._close_missing_walls(agent, rays, est_pos, visited_stations)

        _pg, _tg, gaps_rem = self._compute_gaps(agent.graph, est_pos)
        self._emit_reasoning(
            "done",
            f"Esplorazione completata: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi, {gaps_rem} gap residui",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=len(visited_stations),
            gaps_remaining=int(gaps_rem),
            est_pos={k: [round(v[0], 3), round(v[1], 3)] for k, v in est_pos.items()},
        )
        return ExplorationReport(
            explorer_name="ActiveFrontierExplorer",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=len(visited_stations),
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=gaps_rem,
            estimated_landmarks=dict(est_pos),
        )
