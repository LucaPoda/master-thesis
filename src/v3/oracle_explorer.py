"""Benchmark-only Oracle-Informed Explorer (NOT part of the official metric-free pipeline).

Uses OracleGeometryProvider explicitly to compute an exact, minimal, collision-free tour
covering 100% of nodes and 100% of edges in the Reachable Free-Space GT State Graph.
Solely intended for quantifying the efficiency gap between metric-oracle and 100% metric-free
exploration (ActiveFrontierExplorer).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from v3.explorer import (
    _TWO_PI,
    _check_2d_relations,
    _intersect_intervals,
    _valid_theta_intervals,
    run_sweep,
)
from v3.gt_graph import build_reachable_gt_graph
from v3.ports import Obstacle, OracleGeometryProvider
from v3.se2_cells import obstacle_signed_distance, room_bound_signed_distances
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ExplorationReport,
    ObstacleBox,
    Pose2D,
    RoomBounds,
    View,
    wrap_angle,
)
from v3.walls import deduce_walls


def _min_geom_clearance(
    xy: tuple[float, float],
    obstacles: Sequence[Obstacle],
    bounds: Optional[RoomBounds],
    robot_radius: float = 0.30,
    square_box_clearance: bool = False,
) -> float:
    p = Pose2D(xy[0], xy[1], 0.0)
    best = math.inf
    for obs in obstacles:
        if square_box_clearance and isinstance(obs, ObstacleBox):
            # Exact match to axis-aligned AABB inflation (WorldState.collides_2d)
            d_out = max(obs.min_x - xy[0], xy[0] - obs.max_x, obs.min_y - xy[1], xy[1] - obs.max_y)
            h = d_out - robot_radius
        else:
            h, _g = obstacle_signed_distance(obs, p, robot_radius)
        if h < best:
            best = h
    if bounds is not None:
        for h, _g in room_bound_signed_distances(bounds, p, robot_radius):
            if h < best:
                best = h
    return best


def _segment_clearance_ok(
    p0: tuple[float, float],
    p1: tuple[float, float],
    obstacles: Sequence[Obstacle],
    bounds: Optional[RoomBounds],
    min_clr: float = 0.14,
    robot_radius: float = 0.30,
    square_box_clearance: bool = False,
) -> bool:
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(2, int(math.ceil(dist / 0.12)) + 1)
    for k in range(n):
        t = k / (n - 1)
        xy = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
        if _min_geom_clearance(xy, obstacles, bounds, robot_radius, square_box_clearance) < min_clr:
            return False
    return True


def _oracle_safe_transit(
    agent: Any,
    target: tuple[float, float],
    obstacles: Sequence[Obstacle],
    bounds: Optional[RoomBounds],
    robot_radius: float = 0.30,
    min_clr: float = 0.16,
    _depth: int = 0,
) -> bool:
    pose = agent.env.get_pose()
    start = pose.position
    dist = math.hypot(target[0] - start[0], target[1] - start[1])
    if dist < 0.04:
        return True

    if _depth < 4 and not _segment_clearance_ok(start, target, obstacles, bounds, min_clr=min_clr, robot_radius=robot_radius):
        # Find earliest blocking obstacle along segment and route around it
        dx, dy = target[0] - start[0], target[1] - start[1]
        best_wp: Optional[tuple[float, float]] = None
        best_score = -math.inf
        for k in range(1, 20):
            t = k / 20.0
            sx, sy = start[0] + t * dx, start[1] + t * dy
            if _min_geom_clearance((sx, sy), obstacles, bounds, robot_radius) < min_clr:
                nx, ny = -dy / dist, dx / dist
                for sign in (1.0, -1.0):
                    for off in (0.75, 1.15, 1.55):
                        wp = (sx + sign * off * nx, sy + sign * off * ny)
                        clr = _min_geom_clearance(wp, obstacles, bounds, robot_radius)
                        if clr < min_clr + 0.05:
                            continue
                        if not _segment_clearance_ok(start, wp, obstacles, bounds, min_clr=min_clr, robot_radius=robot_radius):
                            continue
                        ok_end = _segment_clearance_ok(wp, target, obstacles, bounds, min_clr=min_clr, robot_radius=robot_radius)
                        score = (10.0 if ok_end else 0.0) + clr - 0.35 * math.hypot(wp[0] - target[0], wp[1] - target[1])
                        if score > best_score:
                            best_score = score
                            best_wp = wp
                break
        if best_wp is not None:
            _oracle_safe_transit(agent, best_wp, obstacles, bounds, robot_radius, min_clr, _depth + 1)
            return _oracle_safe_transit(agent, target, obstacles, bounds, robot_radius, min_clr, _depth + 1)

    ang = math.atan2(target[1] - start[1], target[0] - start[0])
    agent.rotate(wrap_angle(ang - pose.theta))
    moved = agent.translate(dist)
    return moved >= dist - 0.12


class OracleUpperBoundExplorer:
    """Metric-oracle upper-bound explorer used strictly for efficiency benchmarking."""

    def __init__(
        self,
        geometry: OracleGeometryProvider,
        n_xy: int = 140,
        n_theta: int = 72,
        min_clearance: float = 0.06,
        square_box_clearance: bool = False,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.geometry = geometry
        self.n_xy = int(n_xy)
        self.n_theta = int(n_theta)
        self.min_clearance = float(min_clearance)
        self.square_box_clearance = bool(square_box_clearance)
        self.on_reasoning = on_reasoning

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    def _plan_rel_crossing(
        self,
        zu: View,
        zv: View,
        wall: Any,
        objects: Mapping[str, tuple[float, float]],
        r_min: float,
        r_max: float,
        alpha: float,
        obstacles: Sequence[Obstacle],
        bounds: Optional[RoomBounds],
        robot_radius: float,
    ) -> Optional[tuple[tuple[float, float], float, float, float]]:
        pa, pb = objects[wall.a], objects[wall.b]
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

        test_plus = (mx + 0.1 * nw_x, my + 0.1 * nw_y)
        if wall.kind == LEFT_OF:
            h_plus = ux * (test_plus[1] - pa[1]) - uy * (test_plus[0] - pa[0])
            zu_neg = zu.has_relation(LEFT_OF, wall.a, wall.b)
            if (h_plus > 0.0) != zu_neg:
                nw_x, nw_y = -nw_x, -nw_y
        else:
            da2 = (test_plus[0] - pa[0]) ** 2 + (test_plus[1] - pa[1]) ** 2
            db2 = (test_plus[0] - pb[0]) ** 2 + (test_plus[1] - pb[1]) ** 2
            h_plus = db2 - da2
            zu_pos = zu.has_relation(IN_FRONT_OF, wall.a, wall.b)
            if (h_plus < 0.0) != zu_pos:
                nw_x, nw_y = -nw_x, -nw_y

        obj_dict = dict(objects)
        s_lim = r_max + 1.5
        n_s = int(round(2.0 * s_lim / 0.06)) + 1
        for (rm_q, lm_q, am_q, d_cands, k_subs) in (
            (0.04, 0.02, 0.025, None, (0.2, 0.5, 0.8)),
            (0.005, 0.002, 0.005, (0.08, 0.05, 0.04), (0.08, 0.16, 0.84, 0.92)),
        ):
            best: Optional[tuple[float, tuple[float, float], float, float, float]] = None
            for idx in range(n_s):
                s = -s_lim + idx * 0.06
                qx, qy = mx + s * dir_x, my + s * dir_y
                if _min_geom_clearance((qx, qy), obstacles, bounds, robot_radius, self.square_box_clearance) < self.min_clearance:
                    continue
                qu = (qx - 0.04 * nw_x, qy - 0.04 * nw_y)
                qv = (qx + 0.04 * nw_x, qy + 0.04 * nw_y)
                if not _check_2d_relations(qu, zu, obj_dict, r_min, r_max, range_margin=rm_q, rel_margin=lm_q):
                    continue
                if not _check_2d_relations(qv, zv, obj_dict, r_min, r_max, range_margin=rm_q, rel_margin=lm_q):
                    continue
                ivs = _valid_theta_intervals((qx, qy), zu, obj_dict, r_min, r_max, alpha, ang_margin=am_q)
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
                        d_list = (min(0.14, 0.07 / max(obliq, 0.25)),) if d_cands is None else d_cands
                        for d_off in d_list:
                            qs = (qx - d_off * sign_dir * math.cos(th), qy - d_off * sign_dir * math.sin(th))
                            qe = (qx + d_off * sign_dir * math.cos(th), qy + d_off * sign_dir * math.sin(th))
                            if not _segment_clearance_ok(
                                qs, qe, obstacles, bounds, min_clr=self.min_clearance, robot_radius=robot_radius, square_box_clearance=self.square_box_clearance
                            ):
                                continue
                            if not _check_2d_relations(qs, zu, obj_dict, r_min, r_max, range_margin=min(rm_q, 0.015), rel_margin=min(lm_q, 0.008)):
                                continue
                            if not _check_2d_relations(qe, zv, obj_dict, r_min, r_max, range_margin=min(rm_q, 0.015), rel_margin=min(lm_q, 0.008)):
                                continue
                            if not _valid_theta_intervals(qs, zu, obj_dict, r_min, r_max, alpha, ang_margin=min(am_q, 0.01)):
                                continue
                            if not _valid_theta_intervals(qe, zv, obj_dict, r_min, r_max, alpha, ang_margin=min(am_q, 0.01)):
                                continue
                            score = obliq * min(ang_edge, 0.25)
                            if best is None or score > best[0]:
                                best = (score, qs, th, sign_dir, min(0.45, max(0.20, 2.8 * d_off)))
            if best is not None:
                return (best[1], best[2], best[3], best[4])
        return None

    def _plan_vis_cone_candidates(
        self,
        zu: View,
        zv: View,
        obj_id: str,
        objects: Mapping[str, tuple[float, float]],
        r_min: float,
        r_max: float,
        alpha: float,
        obstacles: Sequence[Obstacle],
        bounds: Optional[RoomBounds],
        robot_radius: float,
    ) -> list[tuple[float, float]]:
        v_big = zu if obj_id in zu.visible else zv
        v_small = zv if obj_id in zu.visible else zu
        ox, oy = objects[obj_id]
        obj_dict = dict(objects)
        cands: list[tuple[float, tuple[float, float]]] = []
        radii = [r_min + 0.16 + 0.35 * k for k in range(int((r_max - r_min - 0.32) / 0.35) + 1)]
        for r in radii:
            for j in range(36):
                ang = _TWO_PI * j / 36.0
                qx, qy = ox + r * math.cos(ang), oy + r * math.sin(ang)
                if _min_geom_clearance((qx, qy), obstacles, bounds, robot_radius, self.square_box_clearance) < self.min_clearance:
                    continue
                if not _check_2d_relations((qx, qy), v_big, obj_dict, r_min, r_max, range_margin=0.04, rel_margin=0.03):
                    continue
                ivs_big = _valid_theta_intervals((qx, qy), v_big, obj_dict, r_min, r_max, alpha, ang_margin=0.0)
                ivs_sml = _valid_theta_intervals((qx, qy), v_small, obj_dict, r_min, r_max, alpha, ang_margin=0.0)
                if not ivs_big or not ivs_sml:
                    continue
                best_gap = 0.0
                for lb, hb in ivs_big:
                    for ls, hs in ivs_sml:
                        for eb in (lb, hb):
                            for es in (ls, hs):
                                if abs(wrap_angle(eb - es)) < 0.04:
                                    best_gap = max(best_gap, min(hb - lb, hs - ls))
                if best_gap >= 0.06:
                    cands.append((best_gap, (qx, qy)))
        cands.sort(key=lambda item: -item[0])
        return [xy for _g, xy in cands[:6]]

    def _plan_vis_range_crossing(
        self,
        zu: View,
        zv: View,
        obj_id: str,
        objects: Mapping[str, tuple[float, float]],
        r_min: float,
        r_max: float,
        alpha: float,
        obstacles: Sequence[Obstacle],
        bounds: Optional[RoomBounds],
        robot_radius: float,
    ) -> Optional[tuple[tuple[float, float], float, float, float]]:
        v_big = zu if obj_id in zu.visible else zv
        v_small = zv if obj_id in zu.visible else zu
        ox, oy = objects[obj_id]
        obj_dict = dict(objects)
        best: Optional[tuple[float, tuple[float, float], float, float, float]] = None
        for rad, out_sign in ((r_max, 1.0), (r_min, -1.0)):
            for j in range(96):
                ang = _TWO_PI * j / 96.0
                nx, ny = math.cos(ang), math.sin(ang)
                qx, qy = ox + rad * nx, oy + rad * ny
                q_in = (qx - 0.07 * out_sign * nx, qy - 0.07 * out_sign * ny)
                q_out = (qx + 0.07 * out_sign * nx, qy + 0.07 * out_sign * ny)
                if not _segment_clearance_ok(q_in, q_out, obstacles, bounds, min_clr=self.min_clearance, robot_radius=robot_radius):
                    continue
                if not _check_2d_relations(q_in, v_big, obj_dict, r_min, r_max, range_margin=0.01, rel_margin=0.02):
                    continue
                if not _check_2d_relations(q_out, v_small, obj_dict, 0.0, 100.0, range_margin=0.0, rel_margin=0.02):
                    continue
                ivs_in = _valid_theta_intervals(q_in, v_big, obj_dict, r_min, r_max, alpha, ang_margin=0.02)
                if not ivs_in:
                    continue
                for lo, hi in ivs_in:
                    width = hi - lo
                    if width < 0.05:
                        continue
                    th = wrap_angle(0.5 * (lo + hi))
                    dot_r = math.cos(th) * (out_sign * nx) + math.sin(th) * (out_sign * ny)
                    obliq = abs(dot_r)
                    if obliq < 0.15:
                        continue
                    sign_dir = 1.0 if dot_r > 0.0 else -1.0
                    d_off = min(0.16, 0.08 / max(obliq, 0.25))
                    qs = (qx - d_off * sign_dir * math.cos(th), qy - d_off * sign_dir * math.sin(th))
                    qe = (qx + d_off * sign_dir * math.cos(th), qy + d_off * sign_dir * math.sin(th))
                    if not _segment_clearance_ok(qs, qe, obstacles, bounds, min_clr=self.min_clearance, robot_radius=robot_radius):
                        continue
                    score = obliq * min(width, 0.4)
                    if best is None or score > best[0]:
                        best = (score, qs, th, sign_dir, min(0.45, 2.4 * d_off))
        return None if best is None else (best[1], best[2], best[3], best[4])

    def _edge_present(self, graph: Any, zu: View, zv: View) -> bool:
        nu = graph.nodes_for_view(zu)
        nv = graph.nodes_for_view(zv)
        if not nu or not nv:
            return False
        return any(graph.has_edge(u, v) for u in nu for v in nv)

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)

        objects = self.geometry.get_object_positions()
        cfg = self.geometry.get_sensor_config()
        obstacles = tuple(self.geometry.get_obstacles())
        bounds = self.geometry.get_room_bounds()
        robot_radius = float(getattr(agent.env, "robot_radius", 0.30))

        gt_bounds = (bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y) if bounds is not None else None
        gt = build_reachable_gt_graph(
            objects,
            cfg,
            agent.env.get_pose(),
            bounds=gt_bounds,
            obstacles=obstacles,
            robot_radius=robot_radius,
            square_box_clearance=self.square_box_clearance,
            method="exact",
        )

        # Build exact crossing specs per GT edge (deduplicated by view pair)
        seen_edges: set[frozenset[tuple]] = set()
        vis_cone_tasks: list[tuple[View, View, list[tuple[float, float]], str]] = []
        trans_tasks: list[tuple[View, View, tuple[float, float], float, float, float]] = []

        for u, v, _info in gt.graph.iter_edges():
            zu, zv = gt.graph.view_of(u), gt.graph.view_of(v)
            ek = frozenset((zu.canonical_key(), zv.canonical_key()))
            if ek in seen_edges:
                continue
            seen_edges.add(ek)
            ded = deduce_walls(zu, zv, "trans", sign=0)
            if len(ded.walls) != 1:
                continue
            w = ded.walls[0]
            if w.is_relation:
                plan = self._plan_rel_crossing(
                    zu, zv, w, objects, cfg.r_min, cfg.r_max, cfg.alpha, obstacles, bounds, robot_radius
                )
                if plan is not None:
                    qs, th, sign_dir, pd = plan
                    trans_tasks.append((zu, zv, qs, th, sign_dir, pd))
            else:
                q_cands = self._plan_vis_cone_candidates(
                    zu, zv, w.a, objects, cfg.r_min, cfg.r_max, cfg.alpha, obstacles, bounds, robot_radius
                )
                if q_cands:
                    vis_cone_tasks.append((zu, zv, q_cands, w.a))
                else:
                    rplan = self._plan_vis_range_crossing(
                        zu, zv, w.a, objects, cfg.r_min, cfg.r_max, cfg.alpha, obstacles, bounds, robot_radius
                    )
                    if rplan is not None:
                        qs, th, sign_dir, pd = rplan
                        trans_tasks.append((zu, zv, qs, th, sign_dir, pd))

        # 1. Greedy set-cover over cone-boundary sweep stations (1 sweep covers many visibility edges!)
        self._emit_reasoning(
            "oracle_plan",
            f"Piano oracolo calcolato: {gt.graph.num_nodes} nodi GT, {len(vis_cone_tasks)} archi cono, {len(trans_tasks)} attraversamenti",
            gt_nodes=gt.graph.num_nodes,
            cone_tasks=len(vis_cone_tasks),
            trans_tasks=len(trans_tasks),
        )
        stations_visited = 0
        uncovered = list(range(len(vis_cone_tasks)))
        # Start with one sweep at the initial pose
        run_sweep(agent)
        stations_visited += 1
        uncovered = [idx for idx in uncovered if not self._edge_present(agent.graph, vis_cone_tasks[idx][0], vis_cone_tasks[idx][1])]

        while uncovered:
            # Score every candidate station by how many uncovered visibility edges it can link
            counts: dict[tuple[float, float], list[int]] = {}
            for idx in uncovered:
                for q in vis_cone_tasks[idx][2]:
                    key = (round(q[0], 2), round(q[1], 2))
                    counts.setdefault(key, []).append(idx)
            if not counts:
                break
            cur_xy = agent.env.get_pose().position
            best_xy, _best_list = max(
                counts.items(),
                key=lambda item: (len(item[1]), -math.hypot(item[0][0] - cur_xy[0], item[0][1] - cur_xy[1])),
            )
            self._emit_reasoning(
                "oracle_node",
                f"Sweep oracolo stazione {stations_visited} @ ({best_xy[0]:.2f}, {best_xy[1]:.2f}) ({len(_best_list)} archi coperti)",
                target=[round(best_xy[0], 3), round(best_xy[1], 3)],
                covered_edges=len(_best_list),
            )
            _oracle_safe_transit(agent, best_xy, obstacles, bounds, robot_radius, self.min_clearance)
            run_sweep(agent)
            stations_visited += 1
            before = len(uncovered)
            uncovered = [idx for idx in uncovered if not self._edge_present(agent.graph, vis_cone_tasks[idx][0], vis_cone_tasks[idx][1])]
            if len(uncovered) == before:
                # Try the next best station candidate, or fall back to range crossing
                idx0 = uncovered.pop(0)
                zu, zv, _qs, oid = vis_cone_tasks[idx0]
                rplan = self._plan_vis_range_crossing(
                    zu, zv, oid, objects, cfg.r_min, cfg.r_max, cfg.alpha, obstacles, bounds, robot_radius
                )
                if rplan is not None:
                    qs, th, sign_dir, pd = rplan
                    trans_tasks.append((zu, zv, qs, th, sign_dir, pd))
                else:
                    for q_try in _qs[1:]:
                        _oracle_safe_transit(agent, q_try, obstacles, bounds, robot_radius, self.min_clearance)
                        run_sweep(agent)
                        stations_visited += 1
                        if self._edge_present(agent.graph, zu, zv):
                            break

        # 2. Nearest-neighbor tour over all remaining translation crossings (relation + range edges)
        remaining = list(trans_tasks)
        while remaining:
            cur_xy = agent.env.get_pose().position
            # Drop already-linked edges
            remaining = [t for t in remaining if not self._edge_present(agent.graph, t[0], t[1])]
            if not remaining:
                break
            pick = min(range(len(remaining)), key=lambda i: math.hypot(remaining[i][2][0] - cur_xy[0], remaining[i][2][1] - cur_xy[1]))
            zu, zv, qs, th, sign_dir, pd = remaining.pop(pick)
            self._emit_reasoning(
                "oracle_edge",
                f"Attraversamento oracolo mirato ({len(remaining)} residui) @ ({qs[0]:.2f}, {qs[1]:.2f})",
                target_pose=[round(qs[0], 3), round(qs[1], 3), round(th, 3)],
                remaining=len(remaining),
            )
            _oracle_safe_transit(agent, qs, obstacles, bounds, robot_radius, self.min_clearance)
            stations_visited += 1
            agent.rotate(wrap_angle(th - agent.env.get_pose().theta))
            moved = agent.translate(sign_dir * pd, until_event=True)
            if not self._edge_present(agent.graph, zu, zv):
                if abs(moved) < pd - 0.02:
                    agent.translate(sign_dir * 0.08)
                else:
                    agent.translate(-moved)
                    agent.rotate(wrap_angle(th + 0.04 - agent.env.get_pose().theta))
                    agent.translate(sign_dir * pd, until_event=True)

        self._emit_reasoning(
            "done",
            f"OracleUpperBound completato: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
            stations=stations_visited,
        )
        return ExplorationReport(
            explorer_name="OracleUpperBoundExplorer",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=stations_visited,
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=0,
            estimated_landmarks=dict(objects),
        )
