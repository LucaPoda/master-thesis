"""Shared metric-free exploration utilities (zero OracleGeometryProvider imports)."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    NodeID,
    Pose2D,
    View,
    wrap_angle,
)

def star_vertices(
    centre: tuple[float, float],
    radius: float,
    n: int,
    k: int,
    phase: float = -math.pi / 2.0,
) -> list[tuple[float, float]]:
    """Vertices of the star polygon {n/k}; last vertex closes back onto the first."""
    return [
        (
            centre[0] + radius * math.cos(phase + 2.0 * math.pi * k * j / n),
            centre[1] + radius * math.sin(phase + 2.0 * math.pi * k * j / n),
        )
        for j in range(n + 1)
    ]


@dataclass
class FibreArc:
    """Maximal contiguous angular run on the S^1 fibre with constant state NodeID."""

    node: NodeID
    thetas: list[float]


def run_sweep(agent: Any) -> list[FibreArc]:
    """Perform a full 360-degree rotation sweep and return constant-state fibre arcs."""
    i0 = len(agent.trace) - 1
    agent.rotate(2.0 * math.pi)
    runs: list[FibreArc] = []
    for entry in agent.trace[i0:]:
        if runs and runs[-1].node == entry.node:
            runs[-1].thetas.append(entry.pose.theta)
        else:
            runs.append(FibreArc(entry.node, [entry.pose.theta]))
    # Merge start/end arc straddling the initial heading
    if len(runs) > 1 and runs[0].node == runs[-1].node:
        merged_thetas = runs[-1].thetas + runs[0].thetas
        runs[0] = FibreArc(runs[0].node, merged_thetas)
        runs.pop()
    return runs


def _push_away_from_points(
    target: tuple[float, float],
    avoid_points: Sequence[tuple[float, float]],
    min_radius: float = 0.78,
) -> tuple[float, float]:
    tx, ty = target
    for _ in range(3):
        pushed = False
        for px, py in avoid_points:
            dx, dy = tx - px, ty - py
            d = math.hypot(dx, dy)
            if d < min_radius:
                if d < 1e-6:
                    dx, dy, d = 1.0, 0.0, 1.0
                tx = px + (min_radius + 0.02) * (dx / d)
                ty = py + (min_radius + 0.02) * (dy / d)
                pushed = True
        if not pushed:
            break
    return (tx, ty)


def _plan_local_grid_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    avoid_points: Sequence[tuple[float, float]],
    keep_out: float = 0.80,
    cell: float = 0.25,
) -> list[tuple[float, float]]:
    """Fast metric-free 8-connected A* around self-estimated keep-out disks."""
    pad = keep_out + 1.8
    all_xs = [start[0], goal[0]] + [p[0] for p in avoid_points]
    all_ys = [start[1], goal[1]] + [p[1] for p in avoid_points]
    min_x, max_x = min(all_xs) - pad, max(all_xs) + pad
    min_y, max_y = min(all_ys) - pad, max(all_ys) + pad
    nx = max(3, int(math.ceil((max_x - min_x) / cell)) + 1)
    ny = max(3, int(math.ceil((max_y - min_y) / cell)) + 1)

    def to_idx(xy: tuple[float, float]) -> tuple[int, int]:
        ix = max(0, min(nx - 1, int(round((xy[0] - min_x) / cell))))
        iy = max(0, min(ny - 1, int(round((xy[1] - min_y) / cell))))
        return (ix, iy)

    def to_xy(ij: tuple[int, int]) -> tuple[float, float]:
        return (min_x + ij[0] * cell, min_y + ij[1] * cell)

    def is_free_xy(xy: tuple[float, float], rad: float) -> bool:
        return all(math.hypot(xy[0] - px, xy[1] - py) >= rad for px, py in avoid_points)

    s_ij = to_idx(start)
    g_ij = to_idx(goal)
    if s_ij == g_ij:
        return [goal]

    ko2 = keep_out * keep_out
    # Always allow leaving start cell / entering goal cell even if marginally inside keep_out
    def node_free(ij: tuple[int, int]) -> bool:
        if ij == s_ij or ij == g_ij:
            return True
        x = min_x + ij[0] * cell
        y = min_y + ij[1] * cell
        for px, py in avoid_points:
            dx, dy = x - px, y - py
            if dx * dx + dy * dy < ko2:
                return False
        return True

    neighbors = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    )
    open_heap: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, s_ij)]
    g_cost: dict[tuple[int, int], float] = {s_ij: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    found = False
    max_exp = 6000
    exp_cnt = 0
    while open_heap and exp_cnt < max_exp:
        _f, gc, cur = heapq.heappop(open_heap)
        if cur == g_ij:
            found = True
            break
        if gc > g_cost.get(cur, math.inf) + 1e-9:
            continue
        exp_cnt += 1
        cx, cy = cur
        for dx, dy, step_c in neighbors:
            nb = (cx + dx, cy + dy)
            if not (0 <= nb[0] < nx and 0 <= nb[1] < ny):
                continue
            if not node_free(nb):
                continue
            ng = gc + step_c
            if ng < g_cost.get(nb, math.inf) - 1e-9:
                g_cost[nb] = ng
                came_from[nb] = cur
                h = math.hypot(nb[0] - g_ij[0], nb[1] - g_ij[1])
                heapq.heappush(open_heap, (ng + h, ng, nb))
    if not found:
        return [goal]

    raw: list[tuple[float, float]] = [goal]
    cur = g_ij
    while cur in came_from:
        cur = came_from[cur]
        if cur != s_ij:
            raw.append(to_xy(cur))
    raw.reverse()

    # Greedy line-of-sight shortcutting while preserving keep_out clearance
    def seg_clear(a: tuple[float, float], b: tuple[float, float], rad: float) -> bool:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        m = max(2, int(math.ceil(d / 0.10)) + 1)
        for k in range(1, m):
            t = k / (m - 1)
            if not is_free_xy((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), rad):
                return False
        return True

    rad_chk = max(0.68, min(keep_out - 0.04, min(math.hypot(goal[0] - px, goal[1] - py) for px, py in avoid_points) - 0.02))
    pts = [start] + raw
    simplified: list[tuple[float, float]] = []
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not seg_clear(pts[i], pts[j], rad_chk):
            j -= 1
        simplified.append(pts[j])
        i = j
    return simplified


def _record_bump_point(
    agent: Any,
    bump_points: Optional[list[tuple[float, float]]],
    offset: float = 0.35,
    min_sep: float = 0.35,
    sign_x: float = 1.0,
) -> None:
    if bump_points is None:
        return
    p_hit = agent.get_pose()
    rs = getattr(agent, "range_sensor", None)
    if rs is not None:
        scan = rs.scan()
        c_t, s_t = math.cos(p_hit.theta), math.sin(p_hit.theta)
        # Find nearest hit point in the direction of motion and project into odom frame
        best_r = math.inf
        best_pt: Optional[tuple[float, float]] = None
        for r, a, hit in zip(scan.ranges, scan.angles, scan.hit_mask):
            if not hit:
                continue
            xb = r * math.cos(a)
            yb = r * math.sin(a)
            if sign_x * xb <= 0.0:
                continue
            if abs(yb) <= 0.55 and r < best_r:
                best_r = r
                best_pt = (p_hit.x + c_t * xb - s_t * yb, p_hit.y + s_t * xb + c_t * yb)
        if best_pt is not None:
            if all(math.hypot(best_pt[0] - bx, best_pt[1] - by) >= min_sep for bx, by in bump_points):
                bump_points.append(best_pt)
            return
    bp = (
        p_hit.x + sign_x * offset * math.cos(p_hit.theta),
        p_hit.y + sign_x * offset * math.sin(p_hit.theta),
    )
    if all(math.hypot(bp[0] - bx, bp[1] - by) >= min_sep for bx, by in bump_points):
        bump_points.append(bp)


def _safe_transit(
    agent: Any,
    target: tuple[float, float],
    avoid_points: Sequence[tuple[float, float]] = (),
    clearance: float = 0.80,
    max_detours: int = 2,
    _depth: int = 0,
    bump_points: Optional[list[tuple[float, float]]] = None,
) -> bool:
    """Align and translate safely toward target using metric-free local A* around est_pos."""
    if avoid_points:
        target = _push_away_from_points(target, avoid_points, min_radius=0.68)
    pose = agent.get_pose()
    dx = target[0] - pose.x
    dy = target[1] - pose.y
    dist = math.hypot(dx, dy)
    if dist < 0.05:
        return True

    if avoid_points and _depth == 0:
        d2 = dx * dx + dy * dy
        need_plan = False
        for p in avoid_points:
            t_proj = ((p[0] - pose.x) * dx + (p[1] - pose.y) * dy) / d2
            if 0.0 < t_proj < 1.0:
                cx = pose.x + t_proj * dx
                cy = pose.y + t_proj * dy
                perp_d = math.hypot(p[0] - cx, p[1] - cy)
                d_start_p = math.hypot(p[0] - pose.x, p[1] - pose.y)
                if perp_d < min(clearance, max(0.68, d_start_p - 0.01)):
                    need_plan = True
                    break
        if need_plan:
            waypoints = _plan_local_grid_path(pose.position, target, avoid_points, keep_out=max(0.78, clearance))
            ok_all = True
            for wp in waypoints:
                if not _safe_transit(
                    agent,
                    wp,
                    avoid_points=(),
                    clearance=clearance,
                    max_detours=max_detours,
                    _depth=1,
                    bump_points=bump_points,
                ):
                    ok_all = False
                    break
            return ok_all

    ang = math.atan2(dy, dx)
    agent.rotate(wrap_angle(ang - pose.theta))
    col_before = agent.collision_count
    moved = agent.translate(dist)
    prox_stop = bool(getattr(agent, "last_proximity_stop", False))
    collided = agent.collision_count > col_before
    if (not collided) and (not prox_stop) and moved >= dist - 0.12:
        return True

    # Collision or proximity-stop encountered: record obstacle point and back off cleanly.
    if collided or prox_stop:
        _record_bump_point(agent, bump_points)
        if bump_points is not None:
            if moved > 0.02:
                agent.translate(-min(0.25, max(0.05, moved)))
            return False
    if moved > 0.02:
        agent.translate(-min(0.30, max(0.08 if (collided or prox_stop) else 0.0, moved)))
    for side in (1.0, -1.0)[:max_detours]:
        agent.rotate(side * math.radians(65.0))
        c_side = agent.collision_count
        step_d = agent.translate(min(0.60, dist))
        if agent.collision_count > c_side or getattr(agent, "last_proximity_stop", False):
            _record_bump_point(agent, bump_points)
            if step_d > 0.02:
                agent.translate(-min(0.15, max(0.0, step_d)))
            continue
        if step_d > 0.2:
            p2 = agent.get_pose()
            dx2, dy2 = target[0] - p2.x, target[1] - p2.y
            d2 = math.hypot(dx2, dy2)
            agent.rotate(wrap_angle(math.atan2(dy2, dx2) - p2.theta))
            c_leg2 = agent.collision_count
            m2 = agent.translate(d2)
            if agent.collision_count <= c_leg2 and not getattr(agent, "last_proximity_stop", False) and m2 >= d2 - 0.15:
                return True
            if agent.collision_count > c_leg2 or getattr(agent, "last_proximity_stop", False):
                _record_bump_point(agent, bump_points)
            if m2 > 0.02:
                agent.translate(-min(0.20, max(0.0, m2)))
    return False


def _clamp_ray_to_avoid(
    origin: tuple[float, float],
    direction: tuple[float, float],
    reach: float,
    avoid_points: Sequence[tuple[float, float]],
    clearance: float,
) -> float:
    safe_reach = reach
    ox0, oy0 = origin
    dx, dy = direction
    c2 = clearance * clearance
    for px, py in avoid_points:
        rx = px - ox0
        ry = py - oy0
        proj = rx * dx + ry * dy
        if proj <= 0.0:
            continue
        perp_sq = (rx * rx + ry * ry) - proj * proj
        if perp_sq < c2:
            t_hit = proj - math.sqrt(max(0.0, c2 - perp_sq))
            safe_reach = min(safe_reach, max(0.0, t_hit))
    return safe_reach


def _probe_heading(
    agent: Any,
    target_theta: float,
    reach: float,
    avoid_points: Sequence[tuple[float, float]] = (),
    clearance: float = 0.72,
) -> list[Pose2D]:
    """Rotate to target_theta, probe forward/backward until event (collision-guarded), return."""
    start_theta = agent.get_pose().theta
    turn = wrap_angle(target_theta - start_theta)
    agent.rotate(turn)
    event_poses: list[Pose2D] = []

    pose_now = agent.get_pose()
    c_t, s_t = math.cos(pose_now.theta), math.sin(pose_now.theta)
    reach_fwd = _clamp_ray_to_avoid(pose_now.position, (c_t, s_t), reach, avoid_points, clearance) if avoid_points else reach
    if reach_fwd > 0.02:
        d_fwd = agent.translate(reach_fwd, until_event=True)
        if abs(d_fwd) < reach_fwd - 0.05:
            event_poses.append(agent.get_pose())
        if abs(d_fwd) > 1e-6:
            agent.translate(-d_fwd)

    pose_now = agent.get_pose()
    c_t, s_t = math.cos(pose_now.theta), math.sin(pose_now.theta)
    reach_bwd = _clamp_ray_to_avoid(pose_now.position, (-c_t, -s_t), reach, avoid_points, clearance) if avoid_points else reach
    if reach_bwd > 0.02:
        d_bwd = agent.translate(-reach_bwd, until_event=True)
        if abs(d_bwd) < reach_bwd - 0.05:
            event_poses.append(agent.get_pose())
        if abs(d_bwd) > 1e-6:
            agent.translate(-d_bwd)

    agent.rotate(-turn)
    return event_poses


def _circular_mean(angles: Sequence[float]) -> float:
    sx = sum(math.cos(a) for a in angles)
    sy = sum(math.sin(a) for a in angles)
    return math.atan2(sy, sx)


# ------------------------------------------------------------------ S^1 interval & self-estimated view helpers

_TWO_PI = 2.0 * math.pi


def _arc_to_intervals(center: float, half_width: float) -> list[tuple[float, float]]:
    if half_width <= 0.0:
        return []
    if half_width >= math.pi - 1e-12:
        return [(0.0, _TWO_PI)]
    lo = (center - half_width) % _TWO_PI
    hi = (center + half_width) % _TWO_PI
    if lo < hi:
        return [(lo, hi)]
    return [(0.0, hi), (lo, _TWO_PI)]


def _intersect_intervals(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for l1, h1 in a:
        for l2, h2 in b:
            lo = max(l1, l2)
            hi = min(h1, h2)
            if hi > lo + 1e-9:
                out.append((lo, hi))
    return out


def _merge_wrapped_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    ivs_s = sorted(ivs)
    merged: list[tuple[float, float]] = [ivs_s[0]]
    for lo, hi in ivs_s[1:]:
        if lo <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    if len(merged) >= 2 and merged[0][0] <= 1e-9 and merged[-1][1] >= _TWO_PI - 1e-9:
        lo_w, hi_w = merged[-1][0], merged[0][1] + _TWO_PI
        merged[0] = (lo_w, hi_w)
        merged.pop()
    return merged


def _valid_theta_intervals(
    q_xy: tuple[float, float],
    view: View,
    est_pos: dict[str, tuple[float, float]],
    r_min: float,
    r_max: float,
    alpha: float,
    ang_margin: float = 0.0,
) -> list[tuple[float, float]]:
    """Return merged S^1 heading intervals (lo, hi) where view's visibility holds at q_xy."""
    valid = [(0.0, _TWO_PI)]
    for oid, p_obj in est_pos.items():
        dx, dy = p_obj[0] - q_xy[0], p_obj[1] - q_xy[1]
        rho = math.hypot(dx, dy)
        phi = math.atan2(dy, dx)
        if oid in view.visible:
            if not (r_min <= rho <= r_max):
                return []
            if alpha < math.pi - 1e-6:
                half = alpha - ang_margin
                if half <= 0.0:
                    return []
                valid = _intersect_intervals(valid, _arc_to_intervals(phi, half))
        else:
            if rho < r_min or rho > r_max:
                continue
            if alpha >= math.pi - 1e-6:
                return []
            half_out = alpha + ang_margin
            if half_out >= math.pi:
                return []
            valid = _intersect_intervals(valid, _arc_to_intervals(phi + math.pi, math.pi - half_out))
        if not valid:
            return []
    return _merge_wrapped_intervals(valid)


def _check_2d_relations(
    q_xy: tuple[float, float],
    view: View,
    est_pos: dict[str, tuple[float, float]],
    r_min: float,
    r_max: float,
    range_margin: float = 0.0,
    rel_margin: float = 0.0,
) -> bool:
    """Check range bounds and pairwise R2/R3 relations for view at q_xy using est_pos."""
    qx, qy = q_xy
    for oid in view.visible:
        p = est_pos.get(oid)
        if p is None:
            return False
        rho = math.hypot(p[0] - qx, p[1] - qy)
        if not (r_min + range_margin <= rho <= r_max - range_margin):
            return False
    vis = sorted(view.visible)
    for i, a in enumerate(vis):
        pa = est_pos[a]
        da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
        for b in vis[i + 1 :]:
            pb = est_pos[b]
            db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            norm_ab = max(math.hypot(ux, uy), 1e-9)
            h_left = (ux * (qy - pa[1]) - uy * (qx - pa[0])) / norm_ab
            h_front = (db2 - da2) / (2.0 * norm_ab)
            if view.has_relation(LEFT_OF, a, b):
                if h_left >= -rel_margin:
                    return False
            else:
                if h_left <= rel_margin:
                    return False
            if view.has_relation(IN_FRONT_OF, a, b):
                if h_front <= rel_margin:
                    return False
            else:
                if h_front >= -rel_margin:
                    return False
    return True

