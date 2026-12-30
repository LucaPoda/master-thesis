"""Advanced 100% metric-free exploration strategies behind the Explorer protocol.

Zero imports of OracleGeometryProvider, oracle_explorer, gt_graph, adapters, or simulators.
All three strategies avoid blind radial fan probes and operate purely from self-observed
bearing triangulation (`est_pos`) and symbolic graph topology:

  1. LandmarkOrbitExplorer  — continuous landmark-orbit rings + symbolic 1-wall port closure
                              (Acar & Choset IJRR 2002; Levitt & Lawton 1990).
  2. UnexploredPortExplorer — symbolic open-port DFS/BFS over the StateGraph's 1-wall frontier
                              (Dudek et al. 1991; Kuipers SSH 2000).
  3. TopometricNBVExplorer  — metric-free greedy set-cover over cone-sweep stations + nearest-
                              neighbor wall-crossing tour on self-estimated `est_pos`
                              (Yamauchi 1997; Placed et al. Active SLAM Survey 2023).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from v3.exact_gt import build_exact_arrangement_plan
from v3.explorer import (
    ActiveFrontierExplorer,
    _TWO_PI,
    _check_2d_relations,
    _circular_mean,
    _clamp_ray_to_avoid,
    _record_bump_point,
    _safe_transit,
    _valid_theta_intervals,
    run_sweep,
)
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ExplorationReport,
    ObstacleCircle,
    Relation,
    View,
    wrap_angle,
)
from v3.walls import deduce_walls


def _view_from_orders(left_order: Sequence[str], front_order: Sequence[str]) -> View:
    """Construct a consistent View from total left-to-right and near-to-far orders."""
    vis = frozenset(left_order)
    rels: set[Relation] = set()
    for i in range(len(left_order)):
        for j in range(i + 1, len(left_order)):
            rels.add(Relation(LEFT_OF, left_order[i], left_order[j]))
    for i in range(len(front_order)):
        for j in range(i + 1, len(front_order)):
            rels.add(Relation(IN_FRONT_OF, front_order[i], front_order[j]))
    return View(vis, frozenset(rels))


def _edge_present_views(graph: Any, zu: View, zv: View) -> bool:
    nu = graph.nodes_for_view(zu)
    nv = graph.nodes_for_view(zv)
    if not nu or not nv:
        return False
    return any(graph.has_edge(u, v) for u in nu for v in nv)


def _node_present_view(graph: Any, z: View) -> bool:
    return bool(graph.nodes_for_view(z))


class _MetricFreeExplorerBase:
    """Shared self-triangulation, safe transit, and 1-wall closure helpers."""

    def __init__(
        self,
        r_min_est: float = 1.0,
        r_max_est: float = 4.2,
        alpha_est: float = math.radians(45.0),
        min_obstacle_clearance: float = 0.74,
        max_wall_attempts: int = 80,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.r_min_est = float(r_min_est)
        self.r_max_est = float(r_max_est)
        self.alpha_est = float(alpha_est)
        self.min_obstacle_clearance = float(min_obstacle_clearance)
        self.max_wall_attempts = int(max_wall_attempts)
        self.on_reasoning = on_reasoning
        # Reuse ActiveFrontierExplorer's battle-tested metric-free geometric helpers
        self._geom = ActiveFrontierExplorer(
            r_min_est=self.r_min_est,
            r_max_est=self.r_max_est,
            alpha_est=self.alpha_est,
            min_obstacle_clearance=self.min_obstacle_clearance,
            max_wall_attempts=self.max_wall_attempts,
            close_missing_walls=True,
        )

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    def _est_dict(self, est_pos: dict[str, tuple[float, float]]) -> dict[str, list[float]]:
        return {k: [round(v[0], 3), round(v[1], 3)] for k, v in est_pos.items()}

    def _sync_est_pos(self, agent: Any, est_pos: dict[str, tuple[float, float]]) -> None:
        """No-op hook retained for legacy explorer subclasses (zero centroid estimator in runtime)."""
        _ = (agent, est_pos)

    def _sweep_and_update(
        self,
        agent: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
    ) -> list[Any]:
        i0 = len(agent.trace) - 1
        arcs = run_sweep(agent)
        pos = agent.get_pose().position
        self._geom._update_bearing_estimates(pos, agent.trace[i0:], agent.graph, rays, est_pos)
        return arcs

    def _effective_clearance(
        self,
        est_pos: dict[str, tuple[float, float]],
        rays: dict[str, list[tuple[tuple[float, float], float]]],
    ) -> float:
        if est_pos and any(len(rays.get(oid, ())) < 3 for oid in est_pos):
            return self.min_obstacle_clearance + 0.12
        return self.min_obstacle_clearance

    def _avoid_pts(
        self,
        est_pos: dict[str, tuple[float, float]],
        bump_points: Optional[Sequence[tuple[float, float]]] = None,
    ) -> list[tuple[float, float]]:
        pts = list(est_pos.values())
        if bump_points:
            pts.extend(bump_points)
        return pts

    def _bootstrap_parallax(
        self,
        agent: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
        visited_stations: list[tuple[float, float]],
        check_opposite_side: bool = False,
        bump_points: Optional[list[tuple[float, float]]] = None,
    ) -> None:
        """Initial sweep, empty-space spiral search, single-landmark orbit, and parallax triangulation."""
        origin = agent.get_pose().position
        visited_stations.append(origin)
        self._sweep_and_update(agent, rays, est_pos)
        self._emit_reasoning(
            "bootstrap",
            f"Bootstrap sweep iniziale: {len(est_pos)} landmark rilevati ({agent.graph.num_nodes} nodi)",
            est_pos=self._est_dict(est_pos),
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
        )

        # Stage 1: empty-space expanding Archimedean spiral (replaces closed 0/120/240 triangle)
        spiral_hop = 0
        while len(est_pos) == 0 and spiral_hop < 18:
            spiral_hop += 1
            r_k = 1.6 + 0.65 * (spiral_hop - 1)
            ang_k = (spiral_hop - 1) * math.radians(72.0)
            cand = (origin[0] + r_k * math.cos(ang_k), origin[1] + r_k * math.sin(ang_k))
            self._emit_reasoning(
                "bootstrap",
                f"Ricerca a spirale nello spazio vuoto (passo {spiral_hop}/18, r={r_k:.1f}m)",
                target=[round(cand[0], 3), round(cand[1], 3)],
                est_pos=self._est_dict(est_pos),
            )
            _safe_transit(
                agent,
                cand,
                avoid_points=list(bump_points or ()),
                clearance=self.min_obstacle_clearance,
                bump_points=bump_points,
            )
            visited_stations.append(agent.get_pose().position)
            self._sweep_and_update(agent, rays, est_pos)

        # Stage 2: single-landmark approach + orbit to triangulate and uncover nearby landmarks
        if len(est_pos) == 1:
            oid0 = next(iter(est_pos.keys()))
            if len(rays.get(oid0, ())) < 2 and rays.get(oid0):
                cur_xy = agent.get_pose().position
                phi = rays[oid0][-1][1]
                step_d = min(1.65, 0.42 * self.r_max_est)
                ang = phi + math.radians(32.0)
                cand = (cur_xy[0] + step_d * math.cos(ang), cur_xy[1] + step_d * math.sin(ang))
                self._emit_reasoning(
                    "bootstrap",
                    f"Avvicinamento obliquo a landmark singolo {oid0} per parallasse",
                    target=[round(cand[0], 3), round(cand[1], 3)],
                    est_pos=self._est_dict(est_pos),
                )
                _safe_transit(
                    agent,
                    cand,
                    avoid_points=self._avoid_pts(est_pos, bump_points),
                    clearance=self._effective_clearance(est_pos, rays),
                    bump_points=bump_points,
                )
                visited_stations.append(agent.get_pose().position)
                self._sweep_and_update(agent, rays, est_pos)

        if len(est_pos) == 1:
            oid0 = next(iter(est_pos.keys()))
            ox0, oy0 = est_pos[oid0]
            cur_xy = agent.get_pose().position
            ang0 = math.atan2(cur_xy[1] - oy0, cur_xy[0] - ox0)
            r_orb = min(self.r_max_est - 0.75, max(self.r_min_est + 0.90, 2.25))
            for step_i in range(1, 6):
                if len(est_pos) >= 2:
                    break
                ox0, oy0 = est_pos[oid0]
                ang = ang0 + step_i * math.radians(72.0)
                cand = (ox0 + r_orb * math.cos(ang), oy0 + r_orb * math.sin(ang))
                self._emit_reasoning(
                    "bootstrap",
                    f"Orbita attorno a {oid0} ({step_i}/5) per scoprire altri landmark",
                    target=[round(cand[0], 3), round(cand[1], 3)],
                    est_pos=self._est_dict(est_pos),
                )
                _safe_transit(
                    agent,
                    cand,
                    avoid_points=self._avoid_pts(est_pos, bump_points),
                    clearance=self._effective_clearance(est_pos, rays),
                    bump_points=bump_points,
                )
                visited_stations.append(agent.get_pose().position)
                self._sweep_and_update(agent, rays, est_pos)

        if len(est_pos) == 1:
            oid0 = next(iter(est_pos.keys()))
            ox0, oy0 = est_pos[oid0]
            r_wide = self.r_max_est + 1.0
            for step_i in range(4):
                if len(est_pos) >= 2:
                    break
                ang = step_i * (0.5 * math.pi)
                cand = (ox0 + r_wide * math.cos(ang), oy0 + r_wide * math.sin(ang))
                _safe_transit(
                    agent,
                    cand,
                    avoid_points=self._avoid_pts(est_pos, bump_points),
                    clearance=self._effective_clearance(est_pos, rays),
                    bump_points=bump_points,
                )
                visited_stations.append(agent.get_pose().position)
                self._sweep_and_update(agent, rays, est_pos)

        # Stage 3: ensure discovered objects have >= 2 intersecting bearing rays WITHOUT
        # running away from the cluster into outer room walls (curve inward after 1st hop).
        bp_attempts = 0
        while est_pos and any(len(rays.get(oid, ())) < 2 for oid in est_pos) and bp_attempts < 3:
            bp_attempts += 1
            cur_xy = agent.get_pose().position
            missing_oids = [oid for oid in est_pos if len(rays.get(oid, ())) < 2]
            ang_list = [rays[oid][-1][1] for oid in (missing_oids or list(est_pos)) if rays.get(oid)]
            mean_phi = _circular_mean(ang_list) if ang_list else 0.0
            step_d = 1.30
            turn_off = math.radians(90.0 if bp_attempts == 1 else 55.0)
            best_bp: Optional[tuple[float, float]] = None
            best_min_d = -1.0
            avoid_all = self._avoid_pts(est_pos, bump_points)
            for side in (1.0, -1.0):
                ang = mean_phi + side * turn_off
                cand = (cur_xy[0] + step_d * math.cos(ang), cur_xy[1] + step_d * math.sin(ang))
                min_d = min(math.hypot(cand[0] - px, cand[1] - py) for px, py in avoid_all)
                if min_d > best_min_d:
                    best_min_d = min_d
                    best_bp = cand
            if best_bp is None:
                break
            self._emit_reasoning(
                "bootstrap",
                f"Passo laterale parallasse verso ({best_bp[0]:.2f}, {best_bp[1]:.2f})",
                target=[round(best_bp[0], 3), round(best_bp[1], 3)],
                est_pos=self._est_dict(est_pos),
            )
            _safe_transit(
                agent,
                best_bp,
                avoid_points=avoid_all,
                clearance=self._effective_clearance(est_pos, rays),
                bump_points=bump_points,
            )
            visited_stations.append(agent.get_pose().position)
            self._sweep_and_update(agent, rays, est_pos)

        # Optional perimeter step around the centroid (NEVER cut through the coarse 2-ray cluster!)
        if check_opposite_side and len(est_pos) >= 2:
            cx = sum(p[0] for p in est_pos.values()) / len(est_pos)
            cy = sum(p[1] for p in est_pos.values()) / len(est_pos)
            cur_xy = agent.get_pose().position
            dx0, dy0 = cur_xy[0] - cx, cur_xy[1] - cy
            ang0 = math.atan2(dy0, dx0)
            r_cur = math.hypot(dx0, dy0)
            spread_est = max(math.hypot(p[0] - cx, p[1] - cy) for p in est_pos.values())
            r_safe = max(r_cur, spread_est + 1.35, 2.25)
            r_safe = min(r_safe, self.r_max_est - 0.65)
            # Step 70 deg around the OUTSIDE of the landmark cluster (short, wide-baseline parallax!)
            for d_ang in (math.radians(70.0), math.radians(140.0)):
                ang_p = ang0 + d_ang
                wp = (cx + r_safe * math.cos(ang_p), cy + r_safe * math.sin(ang_p))
                avoid_all = self._avoid_pts(est_pos, bump_points)
                eff_clr = self._effective_clearance(est_pos, rays)
                if min(math.hypot(wp[0] - px, wp[1] - py) for px, py in avoid_all) >= max(eff_clr, 0.90):
                    _safe_transit(
                        agent,
                        wp,
                        avoid_points=avoid_all,
                        clearance=max(eff_clr, 0.85),
                        bump_points=bump_points,
                    )
                    visited_stations.append(agent.get_pose().position)
                    self._sweep_and_update(agent, rays, est_pos)
                    cx = sum(p[0] for p in est_pos.values()) / len(est_pos)
                    cy = sum(p[1] for p in est_pos.values()) / len(est_pos)
            self._emit_reasoning(
                "bootstrap",
                f"Arco perimetrale esterno completato: {len(est_pos)} landmark triangolati",
                est_pos=self._est_dict(est_pos),
            )

    def _safe_wall_cross(
        self,
        agent: Any,
        zu: View,
        zv: View,
        qs: tuple[float, float],
        th: float,
        sign_dir: float,
        probe_d: float,
        est_pos: dict[str, tuple[float, float]],
        bump_points: Optional[list[tuple[float, float]]] = None,
        clr: Optional[float] = None,
    ) -> bool:
        self._sync_est_pos(agent, est_pos)
        eff_clr = self.min_obstacle_clearance if clr is None else clr
        avoid_pts = self._avoid_pts(est_pos, bump_points)
        if not _safe_transit(
            agent, qs, avoid_points=avoid_pts, clearance=eff_clr, bump_points=bump_points
        ):
            self._sync_est_pos(agent, est_pos)
            return False
        for dth in (0.0, -0.05, 0.05):
            if _edge_present_views(agent.graph, zu, zv):
                self._sync_est_pos(agent, est_pos)
                return True
            cur_th = agent.get_pose().theta
            agent.rotate(wrap_angle(th + dth - cur_th))
            pnow = agent.get_pose()
            dir_xy = (sign_dir * math.cos(pnow.theta), sign_dir * math.sin(pnow.theta))
            safe_d = _clamp_ray_to_avoid(
                pnow.position, dir_xy, probe_d, avoid_pts, clearance=eff_clr
            )
            if safe_d > 0.03:
                col0 = agent.collision_count
                moved = agent.translate(sign_dir * safe_d, until_event=True)
                if agent.collision_count > col0 or getattr(agent, "last_proximity_stop", False):
                    _record_bump_point(agent, bump_points, sign_x=sign_dir)
                    if abs(moved) > 0.02:
                        agent.translate(-min(0.20, max(0.05, abs(moved))) * (1.0 if moved >= 0.0 else -1.0))
                    break
                if _edge_present_views(agent.graph, zu, zv):
                    self._sync_est_pos(agent, est_pos)
                    return True
                if abs(moved) < safe_d - 0.03:
                    extra = _clamp_ray_to_avoid(
                        agent.get_pose().position,
                        dir_xy,
                        0.14,
                        avoid_pts,
                        clearance=eff_clr,
                    )
                    if extra > 0.02:
                        col1 = agent.collision_count
                        m_ex = agent.translate(sign_dir * extra)
                        if agent.collision_count > col1 or getattr(agent, "last_proximity_stop", False):
                            _record_bump_point(agent, bump_points, sign_x=sign_dir)
                            if abs(m_ex) > 0.02:
                                agent.translate(-min(0.14, max(0.02, abs(m_ex))) * (1.0 if m_ex >= 0.0 else -1.0))
                            break
                    if _edge_present_views(agent.graph, zu, zv):
                        self._sync_est_pos(agent, est_pos)
                        return True
                if abs(moved) > 1e-6:
                    agent.translate(-moved)
        self._sync_est_pos(agent, est_pos)
        return _edge_present_views(agent.graph, zu, zv)

    def _execute_port_closure(
        self,
        agent: Any,
        rays: dict[str, list[tuple[tuple[float, float], float]]],
        est_pos: dict[str, tuple[float, float]],
        visited_stations: list[tuple[float, float]],
        bump_points: Optional[list[tuple[float, float]]] = None,
        max_attempts: Optional[int] = None,
    ) -> int:
        """Close all remaining unlinked 1-wall edges via targeted crossings."""
        attempts = 0
        budget = self.max_wall_attempts if max_attempts is None else int(max_attempts)
        reanchor_sweeps = 0
        consecutive_misses = 0
        for _pass in range(3):
            self._sync_est_pos(agent, est_pos)
            missing = self._geom._find_missing_single_wall_pairs(agent.graph)
            if not missing or attempts >= budget:
                break
            made_progress = False
            for u, v, w in missing:
                if agent.graph.has_edge(u, v) or attempts >= budget:
                    continue
                self._sync_est_pos(agent, est_pos)
                zu, zv = agent.graph.view_of(u), agent.graph.view_of(v)
                u_let, v_let = agent.graph.node_letter(u), agent.graph.node_letter(v)
                eff_clr = self._effective_clearance(est_pos, rays)
                attempts += 1
                if w.is_relation:
                    plan = self._geom._plan_relation_wall_crossing(zu, zv, w, est_pos)
                    if plan is None:
                        continue
                    qs, th, sign_dir, pd = plan
                    self._emit_reasoning(
                        "missing_wall",
                        f"Chiusura porta {w.kind}({w.a},{w.b}): arco {u_let}↔{v_let} ({len(missing)} residui)",
                        u=u,
                        v=v,
                        wall=[w.kind, w.a, w.b],
                        target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                        est_pos=self._est_dict(est_pos),
                    )
                    visited_stations.append(qs)
                    if self._safe_wall_cross(
                        agent, zu, zv, qs, th, sign_dir, pd, est_pos, bump_points=bump_points, clr=eff_clr
                    ):
                        made_progress = True
                        consecutive_misses = 0
                    else:
                        consecutive_misses += 1
                else:
                    q_cone = self._geom._plan_visibility_cone_station(zu, zv, w.a, est_pos)
                    if q_cone is not None:
                        self._emit_reasoning(
                            "missing_wall",
                            f"Chiusura cono visibilità({w.a}): arco {u_let}↔{v_let} ({len(missing)} residui)",
                            u=u,
                            v=v,
                            wall=[w.kind, w.a, w.b],
                            target_pose=[round(q_cone[0], 3), round(q_cone[1], 3), 0.0],
                            est_pos=self._est_dict(est_pos),
                        )
                        visited_stations.append(q_cone)
                        _safe_transit(
                            agent,
                            q_cone,
                            avoid_points=self._avoid_pts(est_pos, bump_points),
                            clearance=eff_clr,
                            bump_points=bump_points,
                        )
                        self._sweep_and_update(agent, rays, est_pos)
                        if agent.graph.has_edge(u, v):
                            made_progress = True
                            continue
                    rplan = self._geom._plan_visibility_range_crossing(zu, zv, w.a, est_pos)
                    if rplan is not None:
                        qs, th, sign_dir, pd = rplan
                        self._emit_reasoning(
                            "missing_wall",
                            f"Chiusura range visibilità({w.a}): arco {u_let}↔{v_let}",
                            u=u,
                            v=v,
                            wall=[w.kind, w.a, w.b],
                            target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                            est_pos=self._est_dict(est_pos),
                        )
                        visited_stations.append(qs)
                        if self._safe_wall_cross(
                            agent, zu, zv, qs, th, sign_dir, pd, est_pos, bump_points=bump_points, clr=eff_clr
                        ):
                            made_progress = True
            if not made_progress:
                break
        return attempts

    def _plan_vis_cone_candidates_est(
        self,
        zu: View,
        zv: View,
        obj_id: str,
        est_pos: dict[str, tuple[float, float]],
        max_candidates: int = 8,
    ) -> list[tuple[float, float]]:
        """Multi-candidate cone-sweep stations computed purely on self-estimated est_pos."""
        if obj_id not in est_pos:
            return []
        v_big = zu if obj_id in zu.visible else zv
        v_small = zv if obj_id in zu.visible else zu
        ox, oy = est_pos[obj_id]
        avoid_pts = list(est_pos.values())
        clr_req = max(self.min_obstacle_clearance + 0.06, 0.78)
        radii: list[float] = []
        r = self.r_min_est + 0.16
        while r <= self.r_max_est - 0.16:
            radii.append(r)
            r += 0.35
        if not radii:
            radii = [0.5 * (self.r_min_est + self.r_max_est)]
        scored: list[tuple[float, tuple[float, float]]] = []
        for rad in radii:
            for j in range(36):
                ang = _TWO_PI * j / 36.0
                qx, qy = ox + rad * math.cos(ang), oy + rad * math.sin(ang)
                if min(math.hypot(qx - px, qy - py) for px, py in avoid_pts) < clr_req:
                    continue
                if not _check_2d_relations(
                    (qx, qy), v_big, est_pos, self.r_min_est, self.r_max_est, range_margin=0.05, rel_margin=0.03
                ):
                    continue
                ivs_big = _valid_theta_intervals(
                    (qx, qy), v_big, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=0.0
                )
                ivs_sml = _valid_theta_intervals(
                    (qx, qy), v_small, est_pos, self.r_min_est, self.r_max_est, self.alpha_est, ang_margin=0.0
                )
                if not ivs_big or not ivs_sml:
                    continue
                best_gap = 0.0
                for lb, hb in ivs_big:
                    wb = hb - lb
                    for ls, hs in ivs_sml:
                        ws = hs - ls
                        for eb in (lb, hb):
                            for es in (ls, hs):
                                if abs(wrap_angle(eb - es)) < 0.045:
                                    gap = min(wb, ws)
                                    if gap > best_gap:
                                        best_gap = gap
                if best_gap >= 0.05:
                    scored.append((best_gap, (qx, qy)))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [q for _sc, q in scored[:max_candidates]]


# ------------------------------------------------------------------ 1. LandmarkOrbitExplorer


class LandmarkOrbitExplorer(_MetricFreeExplorerBase):
    """Smooth continuous landmark-orbit rings + symbolic 1-wall port closure (no blind fan probes)."""

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)

        rays: dict[str, list[tuple[tuple[float, float], float]]] = {}
        est_pos: dict[str, tuple[float, float]] = {}
        visited_stations: list[tuple[float, float]] = []
        bump_points: list[tuple[float, float]] = []

        self._bootstrap_parallax(
            agent, rays, est_pos, visited_stations, check_opposite_side=True, bump_points=bump_points
        )

        if len(est_pos) >= 2:
            cx = sum(p[0] for p in est_pos.values()) / len(est_pos)
            cy = sum(p[1] for p in est_pos.values()) / len(est_pos)
            spread = max(math.hypot(p[0] - cx, p[1] - cy) for p in est_pos.values())
            r_mid = min(self.r_max_est - 0.65, max(self.r_min_est + 0.65, 0.5 * (self.r_min_est + self.r_max_est)))

            if len(est_pos) <= 2:
                rings = [(max(spread + 1.05, min(r_mid, self.r_max_est - 0.85)), 14)]
            else:
                r_in = max(spread + 0.60, self.r_min_est + 0.95)
                r_out = min(self.r_max_est - 0.55, max(r_in + 0.85, spread + 2.0))
                rings = [(r_in, 18), (r_out, 12)]

            for ring_idx, (rad, n_wp) in enumerate(rings):
                cur_xy = agent.get_pose().position
                ang0 = math.atan2(cur_xy[1] - cy, cur_xy[0] - cx)
                avoid_pts = list(est_pos.values())
                sweep_every = max(3, n_wp // 4)
                for j in range(1, n_wp + 1):
                    ang = ang0 + (_TWO_PI * j) / n_wp
                    qx = cx + rad * math.cos(ang)
                    qy = cy + rad * math.sin(ang)
                    if min(math.hypot(qx - px, qy - py) for px, py in avoid_pts) < self.min_obstacle_clearance + 0.08:
                        continue
                    self._emit_reasoning(
                        "orbit",
                        f"Orbita continua anello {ring_idx + 1}, punto {j}/{n_wp} (r={rad:.2f}m)",
                        ring=ring_idx + 1,
                        waypoint=j,
                        total_waypoints=n_wp,
                        target=[round(qx, 3), round(qy, 3)],
                        est_pos=self._est_dict(est_pos),
                    )
                    _safe_transit(
                        agent,
                        (qx, qy),
                        avoid_points=self._avoid_pts(est_pos, bump_points),
                        clearance=self._effective_clearance(est_pos, rays),
                        bump_points=bump_points,
                    )
                    # Turn toward centroid so continuous orbit keeps landmarks framed and crosses R2/R3 walls
                    pnow = agent.get_pose()
                    look_th = math.atan2(cy - pnow.y, cx - pnow.x)
                    agent.rotate(wrap_angle(look_th - pnow.theta))
                    if j % sweep_every == 0:
                        visited_stations.append(agent.get_pose().position)
                        self._sweep_and_update(agent, rays, est_pos)
                        avoid_pts = self._avoid_pts(est_pos, bump_points)
                        cx = sum(p[0] for p in est_pos.values()) / len(est_pos)
                        cy = sum(p[1] for p in est_pos.values()) / len(est_pos)

            # Phase 3: symbolic closure of any remaining 1-wall edges
            self._execute_port_closure(agent, rays, est_pos, visited_stations, bump_points=bump_points)

        _pg, _tg, gaps_rem = self._geom._compute_gaps(agent.graph, est_pos)
        self._emit_reasoning(
            "done",
            f"LandmarkOrbit completato: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi, {agent.collision_count - c0} col.",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=len(visited_stations),
            est_pos=self._est_dict(est_pos),
        )
        return ExplorationReport(
            explorer_name="LandmarkOrbitExplorer",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=len(visited_stations),
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=gaps_rem,
            estimated_landmarks=dict(est_pos),
        )


# ------------------------------------------------------------------ 2. UnexploredPortExplorer


class UnexploredPortExplorer(_MetricFreeExplorerBase):
    """Symbolic open-port DFS/BFS explorer expanding 1-wall neighbor views directly."""

    def _neighbor_views_1wall(self, zu: View, known_objs: Sequence[str]) -> list[View]:
        out: list[View] = []
        vis_sorted = sorted(zu.visible)
        l_ord = list(zu.left_order())
        f_ord = list(zu.front_order())

        # 1. Visibility drop ports
        for a in vis_sorted:
            l_new = [o for o in l_ord if o != a]
            f_new = [o for o in f_ord if o != a]
            out.append(_view_from_orders(l_new, f_new))

        # 2. Visibility add ports (limit combinatorial expansion for >= 3 visible objects)
        missing_objs = [o for o in known_objs if o not in zu.visible]
        if len(vis_sorted) <= 2 and len(known_objs) <= 5:
            for c in missing_objs:
                for li in range(len(l_ord) + 1):
                    l_new = l_ord[:li] + [c] + l_ord[li:]
                    for fi in range(len(f_ord) + 1):
                        f_new = f_ord[:fi] + [c] + f_ord[fi:]
                        out.append(_view_from_orders(l_new, f_new))

        # 3. Adjacent R2 (left_of) flips
        for i in range(len(l_ord) - 1):
            l_new = list(l_ord)
            l_new[i], l_new[i + 1] = l_new[i + 1], l_new[i]
            out.append(_view_from_orders(l_new, f_ord))

        # 4. Adjacent R3 (in_front_of) flips
        for i in range(len(f_ord) - 1):
            f_new = list(f_ord)
            f_new[i], f_new[i + 1] = f_new[i + 1], f_new[i]
            out.append(_view_from_orders(l_ord, f_new))

        return out

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)

        rays: dict[str, list[tuple[tuple[float, float], float]]] = {}
        est_pos: dict[str, tuple[float, float]] = {}
        visited_stations: list[tuple[float, float]] = []
        bump_points: list[tuple[float, float]] = []

        self._bootstrap_parallax(
            agent, rays, est_pos, visited_stations, check_opposite_side=True, bump_points=bump_points
        )

        tried_ports: set[frozenset[tuple]] = set()
        max_iters = 140 if len(est_pos) <= 4 else 180
        for _it in range(max_iters):
            if len(est_pos) < 2:
                break
            known_objs = sorted(est_pos.keys())
            cur_xy = agent.get_pose().position
            # Gather all candidate open 1-wall ports from discovered nodes
            candidates: list[tuple[int, float, View, View, Any]] = []
            seen_local: set[frozenset[tuple]] = set()
            for u in agent.graph.node_ids():
                zu = agent.graph.view_of(u)
                uk = zu.canonical_key()
                for zv in self._neighbor_views_1wall(zu, known_objs):
                    vk = zv.canonical_key()
                    pk = frozenset((uk, vk))
                    if pk in tried_ports or pk in seen_local:
                        continue
                    seen_local.add(pk)
                    if _edge_present_views(agent.graph, zu, zv):
                        continue
                    ded = deduce_walls(zu, zv, "trans", sign=0)
                    if len(ded.walls) != 1:
                        continue
                    w = ded.walls[0]
                    # Prioritize discovering brand-new nodes (0), then closing edges between known nodes (1)
                    prio = 1 if _node_present_view(agent.graph, zv) else 0
                    if w.is_relation and w.a in est_pos and w.b in est_pos:
                        mx = 0.5 * (est_pos[w.a][0] + est_pos[w.b][0])
                        my = 0.5 * (est_pos[w.a][1] + est_pos[w.b][1])
                        d_est = math.hypot(cur_xy[0] - mx, cur_xy[1] - my)
                    elif w.a in est_pos:
                        d_est = math.hypot(cur_xy[0] - est_pos[w.a][0], cur_xy[1] - est_pos[w.a][1])
                    else:
                        d_est = 5.0
                    candidates.append((prio, d_est, zu, zv, w))

            if not candidates:
                break
            # Pop highest-priority nearest untried open port
            candidates.sort(key=lambda item: (item[0], item[1]))
            prio, _d, zu, zv, w = candidates[0]
            pk = frozenset((zu.canonical_key(), zv.canonical_key()))
            tried_ports.add(pk)

            # Plan single direct motion matching wall type (no blind fan probes!)
            if w.is_relation:
                plan = self._geom._plan_relation_wall_crossing(zu, zv, w, est_pos)
                if plan is None:
                    continue
                qs, th, sign_dir, pd = plan
                self._emit_reasoning(
                    "port_explore",
                    f"Porta {'chiusura' if prio == 1 else 'scoperta'} {w.kind}({w.a},{w.b}) ({len(candidates)} porte aperte)",
                    open_ports=len(candidates),
                    wall=[w.kind, w.a, w.b],
                    target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                    est_pos=self._est_dict(est_pos),
                )
                visited_stations.append(qs)
                self._safe_wall_cross(agent, zu, zv, qs, th, sign_dir, pd, est_pos)
            else:
                q_cone = self._geom._plan_visibility_cone_station(zu, zv, w.a, est_pos)
                if q_cone is not None:
                    self._emit_reasoning(
                        "port_explore",
                        f"Porta cono visibilità({w.a}) ({len(candidates)} porte aperte)",
                        open_ports=len(candidates),
                        wall=[w.kind, w.a, w.b],
                        target_pose=[round(q_cone[0], 3), round(q_cone[1], 3), 0.0],
                        est_pos=self._est_dict(est_pos),
                    )
                    visited_stations.append(q_cone)
                    _safe_transit(
                        agent, q_cone, avoid_points=list(est_pos.values()), clearance=self.min_obstacle_clearance
                    )
                    self._sweep_and_update(agent, rays, est_pos)
                    if _edge_present_views(agent.graph, zu, zv):
                        continue
                rplan = self._geom._plan_visibility_range_crossing(zu, zv, w.a, est_pos)
                if rplan is not None:
                    qs, th, sign_dir, pd = rplan
                    self._emit_reasoning(
                        "port_explore",
                        f"Porta range visibilità({w.a}) ({len(candidates)} porte aperte)",
                        open_ports=len(candidates),
                        wall=[w.kind, w.a, w.b],
                        target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                        est_pos=self._est_dict(est_pos),
                    )
                    visited_stations.append(qs)
                    self._safe_wall_cross(agent, zu, zv, qs, th, sign_dir, pd, est_pos)

        # Final closure pass in case refined est_pos unlocked previously tight ports
        if len(est_pos) >= 2:
            self._execute_port_closure(agent, rays, est_pos, visited_stations)

        _pg, _tg, gaps_rem = self._geom._compute_gaps(agent.graph, est_pos)
        self._emit_reasoning(
            "done",
            f"UnexploredPort completato: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi, {agent.collision_count - c0} col.",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=len(visited_stations),
            est_pos=self._est_dict(est_pos),
        )
        return ExplorationReport(
            explorer_name="UnexploredPortExplorer",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=len(visited_stations),
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=gaps_rem,
            estimated_landmarks=dict(est_pos),
        )


# ------------------------------------------------------------------ 3. TopometricNBVExplorer


class TopometricNBVExplorer(_MetricFreeExplorerBase):
    """Metric-free NBV greedy set-cover over cone-sweep stations + NN crossing tour on est_pos."""

    def _max_est_shift(
        self,
        est_snap: dict[str, tuple[float, float]],
        est_now: dict[str, tuple[float, float]],
    ) -> float:
        if len(est_now) > len(est_snap):
            return math.inf
        shift = 0.0
        for oid, p_old in est_snap.items():
            p_new = est_now.get(oid)
            if p_new is not None:
                d = math.hypot(p_new[0] - p_old[0], p_new[1] - p_old[1])
                if d > shift:
                    shift = d
        return shift

    def _pick_best_crossing_pose(
        self,
        cands: Sequence[tuple[float, tuple[float, float], tuple[float, float], float, float, View, View]],
        est_pos: dict[str, tuple[float, float]],
        bump_points: Sequence[tuple[float, float]],
        clr: float,
    ) -> Optional[tuple[tuple[float, float], float, float, float, View, View]]:
        est_vals = list(est_pos.values())
        for _score, (mx, my), (nx, ny), th_lo, th_hi, zu, zv in cands:
            width = th_hi - th_lo
            if width < 0.025:
                continue
            best_th = None
            best_obliq = 0.0
            for frac in (0.5, 0.25, 0.75):
                th = wrap_angle(th_lo + frac * width)
                obliq = abs(math.cos(th) * nx + math.sin(th) * ny)
                if obliq > best_obliq:
                    best_obliq = obliq
                    best_th = th
            if best_th is None or best_obliq < 0.12:
                continue
            dot_n = math.cos(best_th) * nx + math.sin(best_th) * ny
            sign_dir = 1.0 if dot_n > 0.0 else -1.0
            d_off = min(0.18, 0.09 / max(best_obliq, 0.22))
            qs = (mx - d_off * sign_dir * math.cos(best_th), my - d_off * sign_dir * math.sin(best_th))
            if est_vals and min(math.hypot(qs[0] - px, qs[1] - py) for px, py in est_vals) < clr:
                continue
            if bump_points and min(math.hypot(qs[0] - bx, qs[1] - by) for bx, by in bump_points) < 0.55:
                continue
            probe_d = min(0.55, max(0.22, 2.8 * d_off))
            return (qs, best_th, sign_dir, probe_d, zu, zv)
        return None

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)

        rays: dict[str, list[tuple[tuple[float, float], float]]] = {}
        est_pos: dict[str, tuple[float, float]] = {}
        visited_stations: list[tuple[float, float]] = []
        bump_points: list[tuple[float, float]] = []

        self._bootstrap_parallax(
            agent, rays, est_pos, visited_stations, check_opposite_side=True, bump_points=bump_points
        )

        sc_est = ConeSensorConfig(self.r_min_est, self.r_max_est, self.alpha_est)
        max_rounds = 4

        for round_idx in range(max_rounds):
            if len(est_pos) < 2:
                break
            est_snap = dict(est_pos)
            n_before = agent.graph.num_nodes
            e_before = agent.graph.num_edges
            eff_clr = self._effective_clearance(est_pos, rays)

            # Build EXACT arrangement strictly on self-estimated est_pos (100% metric-free, ZERO GT!)
            synth_obs = [
                ObstacleCircle(oid, p[0], p[1], self.min_obstacle_clearance)
                for oid, p in est_snap.items()
            ]
            plan = build_exact_arrangement_plan(
                objects=est_snap,
                sensor_config=sc_est,
                start_pose=agent.get_pose(),
                obstacles=synth_obs,
                robot_radius=0.0,
            )

            # Deduplicate rotational view-edges across all exact arrangement faces
            all_rot_keys: set[frozenset[tuple]] = set()
            station_items: list[tuple[tuple[float, float], float, list[tuple[frozenset[tuple], View, View]], list[tuple[tuple, View]]]] = []
            for q_xy, area, rot_edges, views in plan.face_stations:
                seen_r: set[frozenset[tuple]] = set()
                r_list: list[tuple[frozenset[tuple], View, View]] = []
                for zu, zv in rot_edges:
                    ek = frozenset((zu.canonical_key(), zv.canonical_key()))
                    if ek not in seen_r:
                        seen_r.add(ek)
                        all_rot_keys.add(ek)
                        r_list.append((ek, zu, zv))
                v_list = [(vw.canonical_key(), vw) for vw in views]
                station_items.append((q_xy, area, r_list, v_list))

            def _missing_rot_count() -> int:
                cnt = 0
                for _q, _ar, r_list, _v_list in station_items:
                    for _ek, zu, zv in r_list:
                        if not _edge_present_views(agent.graph, zu, zv):
                            cnt += 1
                return cnt

            # Phase A: Greedy set-cover over exact arrangement face stations
            tried_stations: list[tuple[float, float]] = []
            cover_budget = max(14, min(110, 2 * _missing_rot_count() + 10))
            replan_needed = False

            for _step in range(cover_budget):
                cur_xy = agent.get_pose().position
                eff_clr = self._effective_clearance(est_pos, rays)
                best_score = 0.0
                best_area = -1.0
                best_q: Optional[tuple[float, float]] = None
                best_gain = 0

                for q_xy, area, r_list, v_list in station_items:
                    if any(math.hypot(q_xy[0] - tx, q_xy[1] - ty) < 0.12 for tx, ty in tried_stations):
                        continue
                    if any(math.hypot(q_xy[0] - px, q_xy[1] - py) < eff_clr for px, py in est_pos.values()):
                        continue
                    if bump_points and any(math.hypot(q_xy[0] - bx, q_xy[1] - by) < 0.55 for bx, by in bump_points):
                        continue
                    miss_r = sum(1 for _ek, zu, zv in r_list if not _edge_present_views(agent.graph, zu, zv))
                    miss_v = sum(1 for _vk, vw in v_list if not _node_present_view(agent.graph, vw))
                    gain = miss_r + 2 * miss_v
                    if gain <= 0:
                        continue
                    dist = math.hypot(q_xy[0] - cur_xy[0], q_xy[1] - cur_xy[1])
                    sc_val = gain / (1.0 + 0.12 * dist)
                    if sc_val > best_score + 1e-9 or (abs(sc_val - best_score) <= 1e-9 and area > best_area):
                        best_score = sc_val
                        best_area = area
                        best_q = q_xy
                        best_gain = miss_r + miss_v

                if best_q is None:
                    break
                tried_stations.append(best_q)
                self._emit_reasoning(
                    "nbv_set_cover",
                    f"NBV R{round_idx + 1} set-cover @ ({best_q[0]:.2f}, {best_q[1]:.2f}) (guadagno ~{best_gain})",
                    target=[round(best_q[0], 3), round(best_q[1], 3)],
                    round=round_idx + 1,
                    est_pos=self._est_dict(est_pos),
                )
                if _safe_transit(
                    agent,
                    best_q,
                    avoid_points=self._avoid_pts(est_pos, bump_points),
                    clearance=eff_clr,
                    bump_points=bump_points,
                ):
                    visited_stations.append(agent.get_pose().position)
                    self._sweep_and_update(agent, rays, est_pos)
                    if self._max_est_shift(est_snap, est_pos) > 0.12 and round_idx < max_rounds - 1:
                        replan_needed = True
                        break

            # Phase B: Nearest-neighbor direct crossings from exact arrangement trans_crossings
            if not replan_needed:
                tried_ek: set[frozenset[tuple]] = set()
                remaining_keys = [
                    ek
                    for ek, cands in plan.trans_crossings.items()
                    if cands and not _edge_present_views(agent.graph, cands[0][5], cands[0][6])
                ]
                max_cross = max(60, min(260, len(remaining_keys) + 20))
                cross_done = 0
                while remaining_keys and cross_done < max_cross:
                    cur_xy = agent.get_pose().position
                    eff_clr = self._effective_clearance(est_pos, rays)
                    best_opt = None
                    best_ek = None
                    best_dist = math.inf
                    next_remaining: list[frozenset[tuple]] = []
                    for ek in remaining_keys:
                        if ek in tried_ek:
                            continue
                        cands = plan.trans_crossings[ek]
                        if _edge_present_views(agent.graph, cands[0][5], cands[0][6]):
                            continue
                        next_remaining.append(ek)
                        pose_opt = self._pick_best_crossing_pose(cands, est_pos, bump_points, eff_clr)
                        if pose_opt is None:
                            continue
                        qs = pose_opt[0]
                        d_q = math.hypot(qs[0] - cur_xy[0], qs[1] - cur_xy[1])
                        if d_q < best_dist:
                            best_dist = d_q
                            best_opt = pose_opt
                            best_ek = ek
                    remaining_keys = next_remaining
                    if best_opt is None or best_ek is None:
                        break
                    tried_ek.add(best_ek)
                    cross_done += 1
                    qs, th, sign_dir, pd, zu, zv = best_opt
                    ded = deduce_walls(zu, zv, "trans", sign=0)
                    w = ded.walls[0] if ded.walls else None
                    w_lbl = f"{w.kind}({w.a},{w.b})" if w is not None else "muro"
                    self._emit_reasoning(
                        "nbv_crossing",
                        f"NBV R{round_idx + 1} attraversamento {w_lbl} ({len(remaining_keys)} residui)",
                        wall=[w.kind, w.a, w.b] if w is not None else None,
                        target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                        round=round_idx + 1,
                        est_pos=self._est_dict(est_pos),
                    )
                    visited_stations.append(qs)
                    self._safe_wall_cross(
                        agent, zu, zv, qs, th, sign_dir, pd, est_pos, bump_points=bump_points, clr=eff_clr
                    )
                    self._sync_est_pos(agent, est_pos)
                    if self._max_est_shift(est_snap, est_pos) > 0.12 and round_idx < max_rounds - 1:
                        replan_needed = True
                        break

            # Phase C: Symbolic 1-wall port closure (dynamic budget)
            if not replan_needed:
                miss_now = self._geom._find_missing_single_wall_pairs(agent.graph)
                if miss_now:
                    dyn_budget = max(self.max_wall_attempts, min(220, len(miss_now)))
                    self._execute_port_closure(
                        agent,
                        rays,
                        est_pos,
                        visited_stations,
                        bump_points=bump_points,
                        max_attempts=dyn_budget,
                    )

            made_new_progress = (
                len(est_pos) > len(est_snap)
                or agent.graph.num_nodes > n_before
                or agent.graph.num_edges > e_before
                or replan_needed
            )
            if not made_new_progress:
                break
            if not replan_needed and not self._geom._find_missing_single_wall_pairs(agent.graph):
                still_missing = any(
                    not _edge_present_views(agent.graph, cands[0][5], cands[0][6])
                    for cands in plan.trans_crossings.values()
                    if cands
                ) or any(
                    not _edge_present_views(agent.graph, zu, zv)
                    for _q, _ar, r_list, _vl in station_items
                    for _ek, zu, zv in r_list
                )
                if not still_missing:
                    break

        _pg, _tg, gaps_rem = self._geom._compute_gaps(agent.graph, est_pos)
        self._emit_reasoning(
            "done",
            f"TopometricNBV completato: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi, {agent.collision_count - c0} col.",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=len(visited_stations),
            est_pos=self._est_dict(est_pos),
        )
        return ExplorationReport(
            explorer_name="TopometricNBVExplorer",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=len(visited_stations),
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=gaps_rem,
            estimated_landmarks=dict(est_pos),
        )
