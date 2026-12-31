"""Exact mathematical Ground-Truth State Graph builder (zero SE(2) grid discretization).

Constructs the exact 2D planar arrangement of lines and circular arcs induced by:
  - Room bounds (and robot-radius inset free-space boundary)
  - Obstacles (`ObstacleCircle`, `ObstacleBox`, Minkowski-expanded by `robot_radius`)
  - Visibility range circles C(p_i, r_min) and C(p_i, r_max)
  - Pairwise relation lines L_ij (left_of) and B_ij (in_front_of), clipped to
    D(p_i, r_max) ∩ D(p_j, r_max)
  - Pairwise inscribed-angle (2*alpha / 2*(pi-alpha)) circular arcs, clipped to
    D(p_i, r_max) ∩ D(p_j, r_max)

Inside every bounded face F of this arrangement, the exact S^1 fibre decomposition is
computed analytically by an O(k log k) angular sweep-line over the 2k critical angles
{bearing_i ± alpha}. Connected components in SE(2) and all rotational / translational
edges are extracted directly from shared intervals across arrangement edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from semantic_states.core.graph import StateGraph
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    NodeID,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    Relation,
    View,
    wrap_angle,
)
from semantic_states.core.walls import deduce_walls

if TYPE_CHECKING:
    from semantic_states.evaluation.gt_grid import GTStateGraph

_TWO_PI = 2.0 * math.pi
_SNAP_EPS = 1e-7
_RAY_DX = 0.99999987654321
_RAY_DY = 0.000496903994999


# ---------------------------------------------------------------------------
# Angle & clipping helpers (exact closed-form)
# ---------------------------------------------------------------------------

def _wrap_0_2pi(angle: float) -> float:
    a = angle % _TWO_PI
    return a + _TWO_PI if a < 0.0 else a


def _angle_in_arc(phi: float, a0: float, a1: float, tol: float = 1e-9) -> bool:
    span = a1 - a0
    if span >= _TWO_PI - 1e-9:
        return True
    d = (phi - a0) % _TWO_PI
    if d > _TWO_PI - tol:
        d = 0.0
    return -tol <= d <= span + tol


def _arc_param(phi: float, a0: float, a1: float) -> float:
    span = a1 - a0
    if span >= _TWO_PI - 1e-9:
        return _wrap_0_2pi(phi)
    d = (phi - a0) % _TWO_PI
    if d > _TWO_PI - 1e-7:
        d = 0.0
    return a0 + d


def _clip_line_to_box(
    px: float,
    py: float,
    dx: float,
    dy: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> Optional[tuple[float, float]]:
    t0, t1 = -1e18, 1e18
    for p, d, lo, hi in ((px, dx, xmin, xmax), (py, dy, ymin, ymax)):
        if abs(d) < 1e-14:
            if p < lo - 1e-12 or p > hi + 1e-12:
                return None
        else:
            a = (lo - p) / d
            b = (hi - p) / d
            if a > b:
                a, b = b, a
            t0 = max(t0, a)
            t1 = min(t1, b)
            if t0 >= t1 - 1e-12:
                return None
    return (t0, t1)


def _clip_line_to_disk(
    px: float,
    py: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    r: float,
) -> Optional[tuple[float, float]]:
    # Assumes dx^2 + dy^2 == 1.0
    fx = px - cx
    fy = py - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    if disc <= 1e-16:
        return None
    sq = math.sqrt(disc)
    return (0.5 * (-b - sq), 0.5 * (-b + sq))


def _merge_arcs(arcs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not arcs:
        return []
    arcs.sort(key=lambda x: x[0])
    out = [arcs[0]]
    for a0, a1 in arcs[1:]:
        if abs(a0 - out[-1][1]) < 1e-9:
            out[-1] = (out[-1][0], a1)
        elif a0 < out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], a1))
        else:
            out.append((a0, a1))
    if len(out) >= 2 and abs(out[0][0]) < 1e-9 and abs(out[-1][1] - _TWO_PI) < 1e-9:
        out[0] = (out[-1][0] - _TWO_PI, out[0][1])
        out.pop()
    return out


def _clip_circle_to_box(
    cx: float,
    cy: float,
    r: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float]]:
    if r <= 1e-12:
        return []
    if (
        cx - r >= xmin - 1e-11
        and cx + r <= xmax + 1e-11
        and cy - r >= ymin - 1e-11
        and cy + r <= ymax + 1e-11
    ):
        return [(0.0, _TWO_PI)]
    if cx + r < xmin or cx - r > xmax or cy + r < ymin or cy - r > ymax:
        return []
    angles = [0.0, _TWO_PI]
    for xv in (xmin, xmax):
        dx = xv - cx
        if abs(dx) <= r:
            dy = math.sqrt(max(0.0, r * r - dx * dx))
            angles.append(_wrap_0_2pi(math.atan2(dy, dx)))
            angles.append(_wrap_0_2pi(math.atan2(-dy, dx)))
    for yv in (ymin, ymax):
        dy = yv - cy
        if abs(dy) <= r:
            dx = math.sqrt(max(0.0, r * r - dy * dy))
            angles.append(_wrap_0_2pi(math.atan2(dy, dx)))
            angles.append(_wrap_0_2pi(math.atan2(dy, -dx)))
    angles.sort()
    uniq = [angles[0]]
    for a in angles[1:]:
        if a - uniq[-1] > 1e-10:
            uniq.append(a)
    arcs: list[tuple[float, float]] = []
    for k in range(len(uniq) - 1):
        a0, a1 = uniq[k], uniq[k + 1]
        am = 0.5 * (a0 + a1)
        mx = cx + r * math.cos(am)
        my = cy + r * math.sin(am)
        if xmin - 1e-10 <= mx <= xmax + 1e-10 and ymin - 1e-10 <= my <= ymax + 1e-10:
            arcs.append((a0, a1))
    return _merge_arcs(arcs)


def _intersect_arc_with_arcs(
    a0: float,
    a1: float,
    allowed: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if a1 - a0 >= _TWO_PI - 1e-9:
        return list(allowed)
    out: list[tuple[float, float]] = []
    for b0, b1 in allowed:
        if b1 - b0 >= _TWO_PI - 1e-9:
            out.append((a0, a1))
            continue
        for shift in (-_TWO_PI, 0.0, _TWO_PI):
            lo = max(a0, b0 + shift)
            hi = min(a1, b1 + shift)
            if hi - lo > 1e-9:
                out.append((lo, hi))
    return _merge_arcs(out)


def _clip_arc_to_box(
    cx: float,
    cy: float,
    r: float,
    a0: float,
    a1: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float]]:
    box_arcs = _clip_circle_to_box(cx, cy, r, xmin, xmax, ymin, ymax)
    if not box_arcs:
        return []
    return _intersect_arc_with_arcs(a0, a1, box_arcs)


def _clip_arc_to_disk(
    cx: float,
    cy: float,
    r: float,
    a0: float,
    a1: float,
    dcx: float,
    dcy: float,
    dr: float,
) -> list[tuple[float, float]]:
    dx = dcx - cx
    dy = dcy - cy
    d = math.hypot(dx, dy)
    if d + r <= dr + 1e-10:
        return [(a0, a1)]
    if d >= r + dr - 1e-10 or d + dr <= r + 1e-10:
        return []
    if d < 1e-10:
        return [(a0, a1)] if r <= dr + 1e-10 else []

    # Circle-circle intersection angles on circle (cx, cy, r)
    a_len = (r * r - dr * dr + d * d) / (2.0 * d)
    h2 = r * r - a_len * a_len
    if h2 <= 1e-16:
        am = 0.5 * (a0 + a1)
        mx = cx + r * math.cos(am)
        my = cy + r * math.sin(am)
        return [(a0, a1)] if (mx - dcx) ** 2 + (my - dcy) ** 2 <= dr * dr + 1e-9 else []
    h = math.sqrt(h2)
    mx0 = cx + a_len * dx / d
    my0 = cy + a_len * dy / d
    rx = -dy * h / d
    ry = dx * h / d

    splits = [a0, a1]
    for px, py in ((mx0 + rx, my0 + ry), (mx0 - rx, my0 - ry)):
        phi = math.atan2(py - cy, px - cx)
        if _angle_in_arc(phi, a0, a1, tol=1e-9):
            splits.append(_arc_param(phi, a0, a1))
    splits.sort()
    clean = [splits[0]]
    for s in splits[1:]:
        if s - clean[-1] > 1e-10:
            clean.append(s)

    kept: list[tuple[float, float]] = []
    dr2_tol = dr * dr + 1e-9
    for k in range(len(clean) - 1):
        s0, s1 = clean[k], clean[k + 1]
        sm = 0.5 * (s0 + s1)
        px = cx + r * math.cos(sm)
        py = cy + r * math.sin(sm)
        if (px - dcx) ** 2 + (py - dcy) ** 2 <= dr2_tol:
            kept.append((s0, s1))
    if not kept:
        return []
    # Merge contiguous sub-arcs (preserving original span <= 2*pi)
    merged = [kept[0]]
    for s0, s1 in kept[1:]:
        if abs(s0 - merged[-1][1]) < 1e-9:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))
    if (
        len(merged) >= 2
        and a1 - a0 >= _TWO_PI - 1e-9
        and abs(merged[0][0] - a0) < 1e-9
        and abs(merged[-1][1] - a1) < 1e-9
    ):
        merged[0] = (merged[-1][0] - _TWO_PI, merged[0][1])
        merged.pop()
    return merged


@dataclass
class ArrangementPlan:
    """Reusable exact arrangement decomposition for metric-free planning on self-estimated poses."""

    gt: "GTStateGraph"
    face_stations: list[tuple[tuple[float, float], float, list[tuple[View, View]], list[View]]]
    trans_crossings: dict[
        frozenset[tuple],
        list[tuple[float, tuple[float, float], tuple[float, float], float, float, View, View]],
    ]


def _intervals_overlap_span(
    a0: float,
    a1: float,
    b0: float,
    b1: float,
    eps: float = 1e-10,
) -> Optional[tuple[float, float]]:
    best_lo = 0.0
    best_hi = 0.0
    best_w = eps
    for shift in (-_TWO_PI, 0.0, _TWO_PI):
        lo = max(a0, b0 + shift)
        hi = min(a1, b1 + shift)
        w = hi - lo
        if w > best_w:
            best_w = w
            best_lo = lo
            best_hi = hi
    return (best_lo, best_hi) if best_w > eps else None


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float, eps: float = 1e-10) -> bool:
    return _intervals_overlap_span(a0, a1, b0, b1, eps=eps) is not None


# ---------------------------------------------------------------------------
# Edge/cycle geometry queries
# ---------------------------------------------------------------------------

def _ray_hit_edge(ox: float, oy: float, dx: float, dy: float, edge: tuple) -> float:
    _, _, is_arc, data, _, _, _, _, _ = edge
    best = 1e18
    if not is_arc:
        x0, y0, x1, y1, t0, t1 = data
        px0 = x0 + t0 * (x1 - x0)
        py0 = y0 + t0 * (y1 - y0)
        sx = (t1 - t0) * (x1 - x0)
        sy = (t1 - t0) * (y1 - y0)
        den = dx * sy - dy * sx
        if abs(den) < 1e-14:
            return best
        rx = px0 - ox
        ry = py0 - oy
        t = (rx * sy - ry * sx) / den
        u = (rx * dy - ry * dx) / den
        if t > 1e-11 and -1e-9 <= u <= 1.0 + 1e-9:
            return t
        return best

    cx, cy, r, a0, a1 = data
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return best
    sq = math.sqrt(disc)
    for t in (0.5 * (-b - sq), 0.5 * (-b + sq)):
        if t > 1e-11:
            px = ox + t * dx
            py = oy + t * dy
            phi = math.atan2(py - cy, px - cx)
            if _angle_in_arc(phi, a0, a1, tol=1e-8) and t < best:
                best = t
    return best


def _point_in_cycle(px: float, py: float, cyc_he: list[int], edges: list[tuple]) -> bool:
    dx, dy = _RAY_DX, _RAY_DY
    cnt = 0
    for h in cyc_he:
        e = edges[h >> 1]
        if not e[2]:
            x0, y0, x1, y1, t0, t1 = e[3]
            ax = x0 + t0 * (x1 - x0)
            ay = y0 + t0 * (y1 - y0)
            sx = (t1 - t0) * (x1 - x0)
            sy = (t1 - t0) * (y1 - y0)
            den = dx * sy - dy * sx
            if abs(den) < 1e-14:
                continue
            rx = ax - px
            ry = ay - py
            t = (rx * sy - ry * sx) / den
            u = (rx * dy - ry * dx) / den
            if t > 0.0 and 0.0 <= u < 1.0:
                cnt += 1
        else:
            cx, cy, r, a0, a1 = e[3]
            fx = px - cx
            fy = py - cy
            b = 2.0 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - r * r
            disc = b * b - 4.0 * c
            if disc <= 0.0:
                continue
            sq = math.sqrt(disc)
            for t in (0.5 * (-b - sq), 0.5 * (-b + sq)):
                if t > 0.0:
                    hx = px + t * dx
                    hy = py + t * dy
                    phi = math.atan2(hy - cy, hx - cx)
                    if _angle_in_arc(phi, a0, a1, tol=1e-10):
                        cnt += 1
    return (cnt & 1) == 1


# ---------------------------------------------------------------------------
# View encoding / decoding (arbitrary precision Python int — no object limit)
# ---------------------------------------------------------------------------

def _decode_view(code: int, ids: list[str], pair_list: list[tuple[int, int]]) -> View:
    n = len(ids)
    vis_set: set[str] = set()
    vis_bits = code & ((1 << n) - 1)
    for i in range(n):
        if (vis_bits >> i) & 1:
            vis_set.add(ids[i])

    rels: set[Relation] = set()
    offset = n
    for p_idx, (ia, ib) in enumerate(pair_list):
        a = ids[ia]
        b = ids[ib]
        if a in vis_set and b in vis_set:
            s_bit = (code >> (offset + 2 * p_idx)) & 1
            t_bit = (code >> (offset + 2 * p_idx + 1)) & 1
            rels.add(Relation(LEFT_OF, a, b) if s_bit else Relation(LEFT_OF, b, a))
            rels.add(Relation(IN_FRONT_OF, a, b) if t_bit else Relation(IN_FRONT_OF, b, a))
    return View(frozenset(vis_set), frozenset(rels))


# ---------------------------------------------------------------------------
# Exact O(k log k) S^1 fibre sweep-line
# ---------------------------------------------------------------------------

def _eval_fibre(
    qx: float,
    qy: float,
    obj_xy: list[tuple[float, float]],
    sc: ConeSensorConfig,
    pair_list: list[tuple[int, int]],
    pair_index: dict[tuple[int, int], int],
    max_visible_objects: Optional[int] = None,
) -> list[tuple[float, float, int, Optional[tuple[tuple[int, int], tuple[int, int]]]]]:
    n = len(obj_xy)
    in_r: list[int] = []
    bearings: dict[int, float] = {}
    dist2: dict[int, float] = {}
    for i, (px, py) in enumerate(obj_xy):
        dx = px - qx
        dy = py - qy
        d2 = dx * dx + dy * dy
        rho = math.sqrt(d2)
        if sc.r_min <= rho <= sc.r_max:
            in_r.append(i)
            bearings[i] = math.atan2(dy, dx)
            dist2[i] = d2

    if not in_r:
        return [(0.0, _TWO_PI, 0, None)]

    k_max = max_visible_objects if (max_visible_objects is not None and max_visible_objects > 0) else None
    rank_order = sorted(in_r, key=lambda i: (dist2[i], i)) if k_max is not None else in_r

    # Precompute relation bitmask contributions for pairs of in-range objects
    rel_bit_map: dict[tuple[int, int], int] = {}
    if len(in_r) >= 2:
        for u_idx in range(len(in_r)):
            ia = in_r[u_idx]
            pax, pay = obj_xy[ia]
            da2 = dist2[ia]
            for v_idx in range(u_idx + 1, len(in_r)):
                ib = in_r[v_idx]
                pbx, pby = obj_xy[ib]
                cross = (pbx - pax) * (qy - pay) - (pby - pay) * (qx - pax)
                db2 = dist2[ib]
                p_idx = pair_index[(ia, ib)]
                bs = n + 2 * p_idx
                bits = 0
                if cross < 0.0:
                    bits |= 1 << bs
                if db2 > da2:
                    bits |= 1 << (bs + 1)
                rel_bit_map[(ia, ib)] = bits

    def _encode_active(act: set[int]) -> int:
        chosen = [i for i in rank_order if i in act][:k_max] if (k_max is not None and len(act) > k_max) else sorted(act)
        c_val = 0
        for ii in chosen:
            c_val |= 1 << ii
        for uu in range(len(chosen)):
            ia_c = chosen[uu]
            for vv in range(uu + 1, len(chosen)):
                ib_c = chosen[vv]
                pair_c = (ia_c, ib_c) if ia_c < ib_c else (ib_c, ia_c)
                c_val |= rel_bit_map[pair_c]
        return c_val

    if sc.alpha >= math.pi - 1e-6:
        return [(0.0, _TWO_PI, _encode_active(set(in_r)), None)]

    events: list[tuple[float, int, int]] = []
    for i in in_r:
        b = bearings[i]
        events.append((_wrap_0_2pi(b - sc.alpha), i, 1))
        events.append((_wrap_0_2pi(b + sc.alpha), i, -1))
    events.sort(key=lambda x: x[0])
    m = len(events)

    # Initialize active visible set at the midpoint of the wrap interval (events[-1] -> events[0])
    ang_last = events[-1][0]
    ang_first = events[0][0]
    wrap_span = ang_first + _TWO_PI - ang_last
    if wrap_span >= 1e-12:
        th_init = ang_last + 0.5 * wrap_span
    else:
        # Pick midpoint of the largest gap as safe initial angle
        best_gap = -1.0
        best_ang = 0.0
        for k in range(m):
            a0 = events[k][0]
            a1 = events[(k + 1) % m][0]
            sp = (a1 - a0) if (k + 1 < m) else (a1 + _TWO_PI - a0)
            if sp > best_gap:
                best_gap = sp
                best_ang = a0 + 0.5 * sp
        th_init = best_ang
        # Re-check below with a direct seed only for the wrap interval:
        # simply start right before events[0] using the wrap midpoint shifted by 0.
        # In the degenerate wrap_span < 1e-12 case, initialize strictly just after events[-1]
        # by testing wrap_angle(b - th_init) <= alpha.
        th_init = ang_last + 0.5 * max(wrap_span, 1e-12)

    active: set[int] = set()
    code = 0
    for i in in_r:
        if abs(wrap_angle(bearings[i] - th_init)) <= sc.alpha:
            active.add(i)
            code |= 1 << i
    if len(active) >= 2:
        active_list = sorted(active)
        for u_idx in range(len(active_list)):
            ia = active_list[u_idx]
            for v_idx in range(u_idx + 1, len(active_list)):
                ib = active_list[v_idx]
                code |= rel_bit_map[(ia, ib)]

    # If wrap_span is non-trivial, emit it as the wrap interval after sweeping all m events;
    # sweeping from k=0..m-1 keeps active synchronized with the exact event transitions.
    intervals: list[tuple[float, float, int, Optional[tuple[tuple[int, int], tuple[int, int]]]]] = []
    for k in range(m):
        ang0, obj0, sgn0 = events[k]
        ang1, obj1, sgn1 = events[(k + 1) % m]
        if sgn0 > 0:
            if obj0 not in active:
                code |= 1 << obj0
                for other in active:
                    pair = (obj0, other) if obj0 < other else (other, obj0)
                    code |= rel_bit_map[pair]
                active.add(obj0)
        else:
            if obj0 in active:
                active.remove(obj0)
                code &= ~(1 << obj0)
                for other in active:
                    pair = (obj0, other) if obj0 < other else (other, obj0)
                    code &= ~rel_bit_map[pair]
        span = (ang1 - ang0) if (k + 1 < m) else (ang1 + _TWO_PI - ang0)
        if span >= 1e-12:
            emit_code = _encode_active(active) if (k_max is not None and len(active) > k_max) else code
            intervals.append((ang0, ang0 + span, emit_code, ((obj0, sgn0), (obj1, sgn1))))
    return intervals


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def _build_exact_core(
    objects: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    start_pose: Pose2D,
    bounds: Optional[tuple[float, float, float, float]] = None,
    obstacles: Sequence[ObstacleCircle | ObstacleBox] = (),
    robot_radius: float = 0.0,
    square_box_clearance: bool = False,
    tighten_bounds: bool = True,
    collect_plan: bool = False,
    max_visible_objects: Optional[int] = None,
) -> tuple["GTStateGraph", Optional[ArrangementPlan]]:
    """Compute the mathematically exact Reachable Free-Space GT State Graph (and optional plan)."""
    from semantic_states.evaluation.gt_grid import GTStateGraph

    ids = sorted(objects.keys())
    n = len(ids)
    obj_xy = [objects[i] for i in ids]
    pair_list = [(i, j) for i in range(n) for j in range(i + 1, n)]
    pair_index = {p: idx for idx, p in enumerate(pair_list)}

    if ids and tighten_bounds:
        xs_obj = [p[0] for p in obj_xy]
        ys_obj = [p[1] for p in obj_xy]
        pad = sensor_config.r_max + 0.8
        env_xmin = min(min(xs_obj) - pad, start_pose.x - 0.5)
        env_xmax = max(max(xs_obj) + pad, start_pose.x + 0.5)
        env_ymin = min(min(ys_obj) - pad, start_pose.y - 0.5)
        env_ymax = max(max(ys_obj) + pad, start_pose.y + 0.5)
        if bounds is None:
            bounds = (env_xmin, env_xmax, env_ymin, env_ymax)
        else:
            xmin_i = max(bounds[0], env_xmin)
            xmax_i = min(bounds[1], env_xmax)
            ymin_i = max(bounds[2], env_ymin)
            ymax_i = min(bounds[3], env_ymax)
            if xmax_i > xmin_i + 1.0 and ymax_i > ymin_i + 1.0:
                bounds = (xmin_i, xmax_i, ymin_i, ymax_i)
    elif bounds is None:
        if ids:
            xs_obj = [p[0] for p in obj_xy]
            ys_obj = [p[1] for p in obj_xy]
            pad = sensor_config.r_max + 1.0
            bounds = (min(xs_obj) - pad, max(xs_obj) + pad, min(ys_obj) - pad, max(ys_obj) + pad)
        else:
            bounds = (start_pose.x - 2.0, start_pose.x + 2.0, start_pose.y - 2.0, start_pose.y + 2.0)

    xmin, xmax, ymin, ymax = bounds

    # ------------------------------------------------------------------ 1. Critical curves
    segs: list[tuple[float, float, float, float]] = []
    arcs: list[tuple[float, float, float, float, float]] = []

    def _add_clipped_seg(x0: float, y0: float, x1: float, y1: float) -> None:
        dx = x1 - x0
        dy = y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-12:
            return
        ux, uy = dx / L, dy / L
        tb = _clip_line_to_box(x0, y0, ux, uy, xmin, xmax, ymin, ymax)
        if tb is None:
            return
        t0 = max(0.0, tb[0])
        t1 = min(L, tb[1])
        if t1 - t0 > 1e-9:
            segs.append((x0 + t0 * ux, y0 + t0 * uy, x0 + t1 * ux, y0 + t1 * uy))

    # Outer bounding box
    segs.extend([
        (xmin, ymin, xmax, ymin),
        (xmax, ymin, xmax, ymax),
        (xmax, ymax, xmin, ymax),
        (xmin, ymax, xmin, ymin),
    ])

    # Free-space inset box for robot_radius
    if robot_radius > 1e-9:
        ix0 = xmin + robot_radius
        ix1 = xmax - robot_radius
        iy0 = ymin + robot_radius
        iy1 = ymax - robot_radius
        if ix1 > ix0 + 1e-9 and iy1 > iy0 + 1e-9:
            segs.extend([
                (ix0, iy0, ix1, iy0),
                (ix1, iy0, ix1, iy1),
                (ix1, iy1, ix0, iy1),
                (ix0, iy1, ix0, iy0),
            ])

    # Obstacles (Minkowski-expanded by robot_radius)
    for obs in obstacles:
        if isinstance(obs, ObstacleCircle):
            rr = obs.radius + robot_radius
            for a0, a1 in _clip_circle_to_box(obs.x, obs.y, rr, xmin, xmax, ymin, ymax):
                arcs.append((obs.x, obs.y, rr, a0, a1))
        elif isinstance(obs, ObstacleBox):
            r = robot_radius
            if square_box_clearance or r <= 1e-9:
                bx0, bx1 = obs.min_x - r, obs.max_x + r
                by0, by1 = obs.min_y - r, obs.max_y + r
                _add_clipped_seg(bx0, by0, bx1, by0)
                _add_clipped_seg(bx1, by0, bx1, by1)
                _add_clipped_seg(bx1, by1, bx0, by1)
                _add_clipped_seg(bx0, by1, bx0, by0)
            else:
                _add_clipped_seg(obs.min_x, obs.min_y - r, obs.max_x, obs.min_y - r)
                _add_clipped_seg(obs.max_x + r, obs.min_y, obs.max_x + r, obs.max_y)
                _add_clipped_seg(obs.max_x, obs.max_y + r, obs.min_x, obs.max_y + r)
                _add_clipped_seg(obs.min_x - r, obs.max_y, obs.min_x - r, obs.min_y)
                corners = (
                    (obs.max_x, obs.max_y, 0.0, 0.5 * math.pi),
                    (obs.min_x, obs.max_y, 0.5 * math.pi, math.pi),
                    (obs.min_x, obs.min_y, math.pi, 1.5 * math.pi),
                    (obs.max_x, obs.min_y, 1.5 * math.pi, _TWO_PI),
                )
                for ccx, ccy, ca0, ca1 in corners:
                    for sa0, sa1 in _clip_arc_to_box(ccx, ccy, r, ca0, ca1, xmin, xmax, ymin, ymax):
                        arcs.append((ccx, ccy, r, sa0, sa1))

    # Visibility range circles
    for px, py in obj_xy:
        for r in (sensor_config.r_min, sensor_config.r_max):
            for a0, a1 in _clip_circle_to_box(px, py, r, xmin, xmax, ymin, ymax):
                arcs.append((px, py, r, a0, a1))

    # Pairwise relation lines & inscribed-angle (2*alpha) arcs
    alpha = sensor_config.alpha
    has_cone_arcs = alpha < (math.pi - 1e-6)
    if has_cone_arcs:
        gamma = 2.0 * alpha if alpha < (0.5 * math.pi) else 2.0 * (math.pi - alpha)
        sin_g = math.sin(gamma)
        cos_g = math.cos(gamma)
        has_cone_arcs = abs(sin_g) > 1e-9

    for ia, ib in pair_list:
        pa = obj_xy[ia]
        pb = obj_xy[ib]
        d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if d < 1e-12 or d > 2.0 * sensor_config.r_max + 1e-9:
            continue
        ux = (pb[0] - pa[0]) / d
        uy = (pb[1] - pa[1]) / d
        nx, ny = -uy, ux
        mx = 0.5 * (pa[0] + pb[0])
        my = 0.5 * (pa[1] + pb[1])

        # Relation lines L_ij (left_of) and B_ij (in_front_of), clipped to box ∩ D(pa, r_max) ∩ D(pb, r_max)
        for ox, oy, dx, dy in ((mx, my, ux, uy), (mx, my, nx, ny)):
            tb = _clip_line_to_box(ox, oy, dx, dy, xmin, xmax, ymin, ymax)
            ta = _clip_line_to_disk(ox, oy, dx, dy, pa[0], pa[1], sensor_config.r_max)
            tc = _clip_line_to_disk(ox, oy, dx, dy, pb[0], pb[1], sensor_config.r_max)
            if tb is not None and ta is not None and tc is not None:
                lo = max(tb[0], ta[0], tc[0])
                hi = min(tb[1], ta[1], tc[1])
                if hi - lo > 1e-9:
                    segs.append((ox + lo * dx, oy + lo * dy, ox + hi * dx, oy + hi * dy))

        # Inscribed-angle arcs where angle(pa - q, pb - q) == gamma
        if has_cone_arcs:
            R = d / (2.0 * abs(sin_g))
            if abs(cos_g) < 1e-9:
                # Thales circle (alpha == pi/4): both arcs satisfy angle == pi/2
                cand_arcs = [(mx, my, R, 0.0, _TWO_PI)]
            else:
                h = d / (2.0 * math.tan(gamma))
                cand_arcs = []
                for ccx, ccy in ((mx + h * nx, my + h * ny), (mx - h * nx, my - h * ny)):
                    pa_ang = _wrap_0_2pi(math.atan2(pa[1] - ccy, pa[0] - ccx))
                    pb_ang = _wrap_0_2pi(math.atan2(pb[1] - ccy, pb[0] - ccx))
                    if pa_ang > pb_ang:
                        pa_ang, pb_ang = pb_ang, pa_ang
                    for s0, s1 in ((pa_ang, pb_ang), (pb_ang, pa_ang + _TWO_PI)):
                        am = 0.5 * (s0 + s1)
                        qx = ccx + R * math.cos(am)
                        qy = ccy + R * math.sin(am)
                        ang_sub = abs(
                            wrap_angle(
                                math.atan2(pb[1] - qy, pb[0] - qx)
                                - math.atan2(pa[1] - qy, pa[0] - qx)
                            )
                        )
                        if abs(ang_sub - gamma) < 1e-3:
                            cand_arcs.append((ccx, ccy, R, s0, s1))

            for ccx, ccy, cr, ca0, ca1 in cand_arcs:
                for b0, b1 in _clip_arc_to_box(ccx, ccy, cr, ca0, ca1, xmin, xmax, ymin, ymax):
                    for d0, d1 in _clip_arc_to_disk(ccx, ccy, cr, b0, b1, pa[0], pa[1], sensor_config.r_max):
                        for e0, e1 in _clip_arc_to_disk(ccx, ccy, cr, d0, d1, pb[0], pb[1], sensor_config.r_max):
                            arcs.append((ccx, ccy, cr, e0, e1))

    # ------------------------------------------------------------------ 2. Closed-form intersections
    n_seg = len(segs)
    n_arc = len(arcs)
    seg_splits: list[list[float]] = [[0.0, 1.0] for _ in range(n_seg)]
    arc_splits: list[list[float]] = [[a0, a1] for (_, _, _, a0, a1) in arcs]

    seg_bb = [(min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)) for (x0, y0, x1, y1) in segs]
    arc_bb = [(cx - r, cx + r, cy - r, cy + r) for (cx, cy, r, _, _) in arcs]

    def _bb_ov(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
        return (
            b1[0] <= b2[1] + 1e-7
            and b2[0] <= b1[1] + 1e-7
            and b1[2] <= b2[3] + 1e-7
            and b2[2] <= b1[3] + 1e-7
        )

    # Seg-Seg (including collinear overlaps)
    for i in range(n_seg):
        x0, y0, x1, y1 = segs[i]
        dx1 = x1 - x0
        dy1 = y1 - y0
        L1sq = dx1 * dx1 + dy1 * dy1
        if L1sq < 1e-16:
            continue
        bb1 = seg_bb[i]
        for j in range(i + 1, n_seg):
            if not _bb_ov(bb1, seg_bb[j]):
                continue
            u0, v0, u1, v1 = segs[j]
            dx2 = u1 - u0
            dy2 = v1 - v0
            L2sq = dx2 * dx2 + dy2 * dy2
            if L2sq < 1e-16:
                continue
            den = dx1 * dy2 - dy1 * dx2
            rx = u0 - x0
            ry = v0 - y0
            if abs(den) < 1e-10 * math.sqrt(L1sq * L2sq):
                if abs(rx * dy1 - ry * dx1) < 1e-8 * math.sqrt(L1sq):
                    for px, py in ((u0, v0), (u1, v1)):
                        t = ((px - x0) * dx1 + (py - y0) * dy1) / L1sq
                        if -1e-9 <= t <= 1.0 + 1e-9:
                            seg_splits[i].append(min(1.0, max(0.0, t)))
                    for px, py in ((x0, y0), (x1, y1)):
                        s = ((px - u0) * dx2 + (py - v0) * dy2) / L2sq
                        if -1e-9 <= s <= 1.0 + 1e-9:
                            seg_splits[j].append(min(1.0, max(0.0, s)))
                continue
            t = (rx * dy2 - ry * dx2) / den
            s = (rx * dy1 - ry * dx1) / den
            if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= s <= 1.0 + 1e-9:
                seg_splits[i].append(min(1.0, max(0.0, t)))
                seg_splits[j].append(min(1.0, max(0.0, s)))

    # Seg-Arc
    for i in range(n_seg):
        x0, y0, x1, y1 = segs[i]
        dx = x1 - x0
        dy = y1 - y0
        a_q = dx * dx + dy * dy
        if a_q < 1e-16:
            continue
        bb1 = seg_bb[i]
        for j in range(n_arc):
            if not _bb_ov(bb1, arc_bb[j]):
                continue
            cx, cy, r, a0, a1 = arcs[j]
            fx = x0 - cx
            fy = y0 - cy
            b_q = 2.0 * (fx * dx + fy * dy)
            c_q = fx * fx + fy * fy - r * r
            disc = b_q * b_q - 4.0 * a_q * c_q
            if disc < -1e-8 * a_q:
                continue
            sq = math.sqrt(max(0.0, disc))
            roots = (
                ((-b_q - sq) / (2.0 * a_q), (-b_q + sq) / (2.0 * a_q))
                if sq > 1e-12
                else (-b_q / (2.0 * a_q),)
            )
            for t in roots:
                if -1e-9 <= t <= 1.0 + 1e-9:
                    tc = min(1.0, max(0.0, t))
                    px = x0 + tc * dx
                    py = y0 + tc * dy
                    phi = math.atan2(py - cy, px - cx)
                    if _angle_in_arc(phi, a0, a1):
                        seg_splits[i].append(tc)
                        arc_splits[j].append(_arc_param(phi, a0, a1))

    # Arc-Arc (including coincident circles)
    for i in range(n_arc):
        cx1, cy1, r1, a01, a11 = arcs[i]
        bb1 = arc_bb[i]
        for j in range(i + 1, n_arc):
            if not _bb_ov(bb1, arc_bb[j]):
                continue
            cx2, cy2, r2, a02, a12 = arcs[j]
            dx = cx2 - cx1
            dy = cy2 - cy1
            d = math.hypot(dx, dy)
            if d < 1e-8:
                if abs(r1 - r2) < 1e-7:
                    for phi in (a02, a12):
                        if _angle_in_arc(phi, a01, a11):
                            arc_splits[i].append(_arc_param(phi, a01, a11))
                    for phi in (a01, a11):
                        if _angle_in_arc(phi, a02, a12):
                            arc_splits[j].append(_arc_param(phi, a02, a12))
                continue
            if d > r1 + r2 + 1e-8 or d < abs(r1 - r2) - 1e-8:
                continue
            a_len = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
            h2 = r1 * r1 - a_len * a_len
            if h2 < -1e-7:
                continue
            h = math.sqrt(max(0.0, h2))
            mx0 = cx1 + a_len * dx / d
            my0 = cy1 + a_len * dy / d
            rx = -dy * h / d
            ry = dx * h / d
            pts = ((mx0 + rx, my0 + ry), (mx0 - rx, my0 - ry)) if h > 1e-10 else ((mx0, my0),)
            for px, py in pts:
                phi1 = math.atan2(py - cy1, px - cx1)
                phi2 = math.atan2(py - cy2, px - cx2)
                if _angle_in_arc(phi1, a01, a11) and _angle_in_arc(phi2, a02, a12):
                    arc_splits[i].append(_arc_param(phi1, a01, a11))
                    arc_splits[j].append(_arc_param(phi2, a02, a12))

    # Full circles always get >= 3 split points (no single-vertex self-loop edges)
    for j in range(n_arc):
        _, _, _, a0, a1 = arcs[j]
        sp = sorted(arc_splits[j])
        if a1 - a0 >= _TWO_PI - 1e-9:
            sp.extend([a0 + _TWO_PI / 3.0, a0 + 2.0 * _TWO_PI / 3.0])
            sp.sort()
        arc_splits[j] = sp

    # Snap split points into canonical vertices
    raw_pts: list[tuple[float, float]] = []
    seg_pt_idx: list[tuple[list[float], list[int]]] = []
    for i, (x0, y0, x1, y1) in enumerate(segs):
        sp = sorted(seg_splits[i])
        clean = [sp[0]]
        for v in sp[1:]:
            if v - clean[-1] > 1e-10:
                clean.append(v)
        idxs: list[int] = []
        for t in clean:
            idxs.append(len(raw_pts))
            raw_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        seg_pt_idx.append((clean, idxs))

    arc_pt_idx: list[tuple[list[float], list[int]]] = []
    for j, (cx, cy, r, _, _) in enumerate(arcs):
        sp = sorted(arc_splits[j])
        clean = [sp[0]]
        for v in sp[1:]:
            if v - clean[-1] > 1e-10:
                clean.append(v)
        idxs = []
        for phi in clean:
            idxs.append(len(raw_pts))
            raw_pts.append((cx + r * math.cos(phi), cy + r * math.sin(phi)))
        arc_pt_idx.append((clean, idxs))

    tree = cKDTree(np.asarray(raw_pts, dtype=float))
    parent = list(range(len(raw_pts)))

    def _find_v(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in tree.query_pairs(_SNAP_EPS):
        ra, rb = _find_v(a), _find_v(b)
        if ra != rb:
            parent[ra] = rb

    root_to_vid: dict[int, int] = {}
    pt_to_vid = [0] * len(raw_pts)
    for idx in range(len(raw_pts)):
        r = _find_v(idx)
        vid = root_to_vid.get(r)
        if vid is None:
            vid = len(root_to_vid)
            root_to_vid[r] = vid
        pt_to_vid[idx] = vid
    n_v = len(root_to_vid)

    # Deduplicated elementary edges
    edges: list[tuple] = []
    edge_dedup: set[tuple[int, int, int, int]] = set()
    for i, (x0, y0, x1, y1) in enumerate(segs):
        clean, idxs = seg_pt_idx[i]
        dx = x1 - x0
        dy = y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-12:
            continue
        nx, ny = -dy / L, dx / L
        for k in range(len(clean) - 1):
            u = pt_to_vid[idxs[k]]
            v = pt_to_vid[idxs[k + 1]]
            if u == v:
                continue
            tm = 0.5 * (clean[k] + clean[k + 1])
            mx = x0 + tm * dx
            my = y0 + tm * dy
            key = (min(u, v), max(u, v), int(round(mx * 1e4)), int(round(my * 1e4)))
            if key in edge_dedup:
                continue
            edge_dedup.add(key)
            edges.append((u, v, False, (x0, y0, x1, y1, clean[k], clean[k + 1]), mx, my, nx, ny, (clean[k + 1] - clean[k]) * L))

    for j, (cx, cy, r, _, _) in enumerate(arcs):
        clean, idxs = arc_pt_idx[j]
        for k in range(len(clean) - 1):
            u = pt_to_vid[idxs[k]]
            v = pt_to_vid[idxs[k + 1]]
            if u == v:
                continue
            da = clean[k + 1] - clean[k]
            if da < 1e-10:
                continue
            am = 0.5 * (clean[k] + clean[k + 1])
            mx = cx + r * math.cos(am)
            my = cy + r * math.sin(am)
            key = (min(u, v), max(u, v), int(round(mx * 1e4)), int(round(my * 1e4)))
            if key in edge_dedup:
                continue
            edge_dedup.add(key)
            edges.append((u, v, True, (cx, cy, r, clean[k], clean[k + 1]), mx, my, -math.cos(am), -math.sin(am), da * r))

    # ------------------------------------------------------------------ 3. Curved DCEL faces
    n_e = len(edges)
    adj: list[list[tuple[float, float, int]]] = [[] for _ in range(n_v)]
    for ei, e in enumerate(edges):
        u, v, is_arc, data = e[0], e[1], e[2], e[3]
        if not is_arc:
            x0, y0, x1, y1, _, _ = data
            af = _wrap_0_2pi(math.atan2(y1 - y0, x1 - x0))
            adj[u].append((af, 0.0, 2 * ei))
            adj[v].append((_wrap_0_2pi(af + math.pi), 0.0, 2 * ei + 1))
        else:
            _, _, r, p0, p1 = data
            adj[u].append((_wrap_0_2pi(p0 + 0.5 * math.pi), 1.0 / r, 2 * ei))
            adj[v].append((_wrap_0_2pi(p1 - 0.5 * math.pi), -1.0 / r, 2 * ei + 1))

    # Tangency-safe CCW sorting around each vertex (seam placed at largest angular gap)
    he_next = [0] * (2 * n_e)
    for lst in adj:
        m = len(lst)
        if m == 0:
            continue
        if m >= 2:
            lst.sort(key=lambda x: x[0])
            best_gap = -1.0
            best_seam = 0.0
            for k in range(m):
                a0 = lst[k][0]
                a1 = lst[(k + 1) % m][0]
                gap = (a1 - a0) if (k + 1 < m) else (a1 + _TWO_PI - a0)
                if gap > best_gap:
                    best_gap = gap
                    best_seam = _wrap_0_2pi(a0 + 0.5 * gap)
            shifted = [(_wrap_0_2pi(a - best_seam), curv, he) for (a, curv, he) in lst]
            shifted.sort(key=lambda x: x[0])
            # Sort within tangency buckets (within 1e-6 rad) by ascending +signed_curvature
            sorted_he: list[int] = []
            idx_s = 0
            while idx_s < m:
                j_s = idx_s + 1
                while j_s < m and (shifted[j_s][0] - shifted[idx_s][0]) < 1e-6:
                    j_s += 1
                if j_s - idx_s > 1:
                    bucket = sorted(shifted[idx_s:j_s], key=lambda x: x[1])
                    sorted_he.extend(item[2] for item in bucket)
                else:
                    sorted_he.append(shifted[idx_s][2])
                idx_s = j_s
        else:
            sorted_he = [lst[0][2]]

        for k in range(m):
            he_next[sorted_he[k] ^ 1] = sorted_he[(k - 1) % m]

    visited = [False] * (2 * n_e)
    cycles: list[list[int]] = []
    cycle_areas: list[float] = []
    cycle_bbs: list[tuple[float, float, float, float]] = []
    he_cycle = [-1] * (2 * n_e)
    for h0 in range(2 * n_e):
        if visited[h0]:
            continue
        cyc: list[int] = []
        h = h0
        area2 = 0.0
        bx0, bx1, by0, by1 = 1e18, -1e18, 1e18, -1e18
        while not visited[h]:
            visited[h] = True
            he_cycle[h] = len(cycles)
            cyc.append(h)
            ei = h >> 1
            rev = (h & 1) == 1
            e = edges[ei]
            if not e[2]:
                x0, y0, x1, y1, s0, s1 = e[3]
                ax = x0 + s0 * (x1 - x0)
                ay = y0 + s0 * (y1 - y0)
                bx = x0 + s1 * (x1 - x0)
                by = y0 + s1 * (y1 - y0)
                if rev:
                    ax, ay, bx, by = bx, by, ax, ay
                area2 += ax * by - ay * bx
                bx0 = min(bx0, ax, bx)
                bx1 = max(bx1, ax, bx)
                by0 = min(by0, ay, by)
                by1 = max(by1, ay, by)
            else:
                cx, cy, r, p0, p1 = e[3]
                if rev:
                    p0, p1 = p1, p0
                area2 += (
                    r * r * (p1 - p0)
                    + r * cx * (math.sin(p1) - math.sin(p0))
                    - r * cy * (math.cos(p1) - math.cos(p0))
                )
                bx0 = min(bx0, cx - r)
                bx1 = max(bx1, cx + r)
                by0 = min(by0, cy - r)
                by1 = max(by1, cy + r)
            h = he_next[h]
        cycles.append(cyc)
        cycle_areas.append(0.5 * area2)
        cycle_bbs.append((bx0, bx1, by0, by1))

    pos_cycs = [ci for ci, a in enumerate(cycle_areas) if a > 1e-11]
    neg_cycs = [ci for ci, a in enumerate(cycle_areas) if a <= 1e-11]
    unbounded_ci = min(neg_cycs, key=lambda ci: cycle_areas[ci]) if neg_cycs else -1

    face_id_of_cyc: dict[int, int] = {}
    faces_outer: list[list[int]] = []
    faces_holes: list[list[list[int]]] = []
    faces_area: list[float] = []
    faces_outer_area: list[float] = []
    faces_bb: list[tuple[float, float, float, float]] = []
    for ci in pos_cycs:
        fid = len(faces_outer)
        face_id_of_cyc[ci] = fid
        faces_outer.append(cycles[ci])
        faces_holes.append([])
        faces_area.append(cycle_areas[ci])
        faces_outer_area.append(cycle_areas[ci])
        faces_bb.append(cycle_bbs[ci])

    # Hole-to-parent assignment: sample strictly inside parent face (+eps along left normal)
    for ci in neg_cycs:
        if ci == unbounded_ci:
            face_id_of_cyc[ci] = -1
            continue
        h0 = max(cycles[ci], key=lambda h: edges[h >> 1][8])
        ei = h0 >> 1
        rev = (h0 & 1) == 1
        mx, my, nx, ny, elen = edges[ei][4], edges[ei][5], edges[ei][6], edges[ei][7], edges[ei][8]
        if rev:
            nx, ny = -nx, -ny
        eps = min(1e-5, 0.05 * elen)
        px = mx + eps * nx
        py = my + eps * ny
        twin_fid = face_id_of_cyc.get(he_cycle[h0 ^ 1], -1)
        best_fid = -1
        best_area = 1e18
        for fid in range(len(faces_outer)):
            if fid == twin_fid or faces_outer_area[fid] >= best_area:
                continue
            bb = faces_bb[fid]
            if not (bb[0] - 1e-6 <= px <= bb[1] + 1e-6 and bb[2] - 1e-6 <= py <= bb[3] + 1e-6):
                continue
            if _point_in_cycle(px, py, faces_outer[fid], edges):
                best_area = faces_outer_area[fid]
                best_fid = fid
        face_id_of_cyc[ci] = best_fid
        if best_fid >= 0:
            faces_holes[best_fid].append(cycles[ci])
            faces_area[best_fid] += cycle_areas[ci]

    he_face = [face_id_of_cyc[he_cycle[h]] for h in range(2 * n_e)]
    n_faces = len(faces_outer)
    face_edges: list[list[int]] = [[] for _ in range(n_faces)]
    for fid in range(n_faces):
        face_edges[fid].extend(faces_outer[fid])
        for hole in faces_holes[fid]:
            face_edges[fid].extend(hole)

    # ------------------------------------------------------------------ 4. Interior point & 2D reachability
    face_pt: list[tuple[float, float]] = []
    for fid in range(n_faces):
        fhes = face_edges[fid]
        best_h = max(fhes, key=lambda h: edges[h >> 1][8])
        ei = best_h >> 1
        rev = (best_h & 1) == 1
        mx, my, nx, ny = edges[ei][4], edges[ei][5], edges[ei][6], edges[ei][7]
        if rev:
            nx, ny = -nx, -ny
        tmin = 1e18
        for h2 in fhes:
            if h2 == best_h:
                continue
            t = _ray_hit_edge(mx, my, nx, ny, edges[h2 >> 1])
            if t < tmin:
                tmin = t
        if tmin >= 1e17:
            tmin = 1e-4
        step = 0.5 * min(tmin, 1.0)
        face_pt.append((mx + step * nx, my + step * ny))

    def _is_free(px: float, py: float) -> bool:
        if px < xmin + robot_radius - 1e-8 or px > xmax - robot_radius + 1e-8:
            return False
        if py < ymin + robot_radius - 1e-8 or py > ymax - robot_radius + 1e-8:
            return False
        for obs in obstacles:
            if isinstance(obs, ObstacleCircle):
                if (px - obs.x) ** 2 + (py - obs.y) ** 2 < (obs.radius + robot_radius - 1e-8) ** 2:
                    return False
            elif isinstance(obs, ObstacleBox):
                if square_box_clearance or robot_radius <= 1e-9:
                    if (
                        obs.min_x - robot_radius + 1e-8 < px < obs.max_x + robot_radius - 1e-8
                        and obs.min_y - robot_radius + 1e-8 < py < obs.max_y + robot_radius - 1e-8
                    ):
                        return False
                else:
                    cx = min(max(px, obs.min_x), obs.max_x)
                    cy = min(max(py, obs.min_y), obs.max_y)
                    if (px - cx) ** 2 + (py - cy) ** 2 < (robot_radius - 1e-8) ** 2:
                        return False
        return True

    face_free = [_is_free(pt[0], pt[1]) for pt in face_pt]

    def _find_containing_free_face(px: float, py: float) -> int:
        best_fid = -1
        best_sa = 1e18
        for fid in range(n_faces):
            if not face_free[fid] or faces_outer_area[fid] >= best_sa:
                continue
            bb = faces_bb[fid]
            if not (bb[0] - 1e-6 <= px <= bb[1] + 1e-6 and bb[2] - 1e-6 <= py <= bb[3] + 1e-6):
                continue
            if _point_in_cycle(px, py, faces_outer[fid], edges):
                if not any(_point_in_cycle(px, py, hole, edges) for hole in faces_holes[fid]):
                    best_sa = faces_outer_area[fid]
                    best_fid = fid
        return best_fid

    start_fid = _find_containing_free_face(start_pose.x, start_pose.y)
    if start_fid < 0:
        for ox, oy in ((1e-6, 0.0), (-1e-6, 0.0), (0.0, 1e-6), (0.0, -1e-6)):
            start_fid = _find_containing_free_face(start_pose.x + ox, start_pose.y + oy)
            if start_fid >= 0:
                break

    face_adj: list[list[int]] = [[] for _ in range(n_faces)]
    for ei in range(n_e):
        f1 = he_face[2 * ei]
        f2 = he_face[2 * ei + 1]
        if f1 >= 0 and f2 >= 0 and f1 != f2:
            face_adj[f1].append(f2)
            face_adj[f2].append(f1)

    reach_faces: set[int] = set()
    if start_fid >= 0:
        stack = [start_fid]
        reach_faces.add(start_fid)
        while stack:
            u_f = stack.pop()
            for v_f in face_adj[u_f]:
                if face_free[v_f] and v_f not in reach_faces:
                    reach_faces.add(v_f)
                    stack.append(v_f)

    # ------------------------------------------------------------------ 5. Exact S^1 fibres & SE(2) graph
    theo_codes: set[int] = set()
    reach_codes: set[int] = set()
    face_fibres: dict[int, list[tuple[float, float, int, Optional[tuple[tuple[int, int], tuple[int, int]]]]]] = {}
    cell_id: dict[tuple[int, Optional[tuple[tuple[int, int], tuple[int, int]]]], int] = {}
    cell_code: list[int] = []
    cell_vol: list[float] = []
    cell_face: list[int] = []
    decoded_cache: dict[int, View] = {}

    def _get_decoded(code: int) -> View:
        v = decoded_cache.get(code)
        if v is None:
            v = _decode_view(code, ids, pair_list)
            decoded_cache[code] = v
        return v

    for fid in range(n_faces):
        fib = _eval_fibre(face_pt[fid][0], face_pt[fid][1], obj_xy, sensor_config, pair_list, pair_index, max_visible_objects=max_visible_objects)
        for _, _, code, _ in fib:
            theo_codes.add(code)
        if fid in reach_faces:
            face_fibres[fid] = fib
            f_area = max(0.0, faces_area[fid])
            for a0, a1, code, sig in fib:
                reach_codes.add(code)
                cid = len(cell_code)
                cell_id[(fid, sig)] = cid
                cell_code.append(code)
                cell_vol.append(f_area * max(0.0, a1 - a0))
                cell_face.append(fid)

    uf = list(range(len(cell_code)))

    def _ufind(a: int) -> int:
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    def _uunion(a: int, b: int) -> None:
        ra, rb = _ufind(a), _ufind(b)
        if ra != rb:
            uf[ra] = rb

    rot_pairs: list[tuple[int, int, float, int]] = []
    face_stations: list[tuple[tuple[float, float], float, list[tuple[View, View]], list[View]]] = []
    for fid, fib in face_fibres.items():
        m = len(fib)
        f_area = max(0.0, faces_area[fid])
        f_rot_views: list[tuple[View, View]] = []
        f_views_seen: dict[tuple, View] = {}
        if collect_plan:
            for _a0, _a1, code, _sig in fib:
                vw = _get_decoded(code)
                f_views_seen[vw.canonical_key()] = vw
        if m > 1:
            for k in range(m):
                c1 = cell_id[(fid, fib[k][3])]
                c2 = cell_id[(fid, fib[(k + 1) % m][3])]
                code1 = fib[k][2]
                code2 = fib[(k + 1) % m][2]
                if code1 == code2:
                    _uunion(c1, c2)
                else:
                    rot_pairs.append((c1, c2, f_area, fid))
                    if collect_plan:
                        f_rot_views.append((_get_decoded(code1), _get_decoded(code2)))
        if collect_plan:
            face_stations.append((face_pt[fid], f_area, f_rot_views, list(f_views_seen.values())))

    def _lookup_cell(
        fid: int,
        sig: Optional[tuple[tuple[int, int], tuple[int, int]]],
        code: int,
        a0: float,
        a1: float,
    ) -> Optional[int]:
        cid = cell_id.get((fid, sig))
        if cid is not None:
            return cid
        best_cid: Optional[int] = None
        for fa0, fa1, fcode, fsig in face_fibres[fid]:
            if fcode == code:
                cand = cell_id[(fid, fsig)]
                if _intervals_overlap(a0, a1, fa0, fa1, eps=1e-6):
                    return cand
                if best_cid is None:
                    best_cid = cand
        return best_cid

    trans_pairs: list[tuple[int, int, float, int]] = []
    trans_crossings: dict[
        frozenset[tuple],
        list[tuple[float, tuple[float, float], tuple[float, float], float, float, View, View]],
    ] = {}
    for ei in range(n_e):
        f1 = he_face[2 * ei]
        f2 = he_face[2 * ei + 1]
        if f1 not in reach_faces or f2 not in reach_faces or f1 == f2:
            continue
        mx, my, nx, ny, elen = edges[ei][4], edges[ei][5], edges[ei][6], edges[ei][7], edges[ei][8]
        t1 = 1e18
        for h in face_edges[f1]:
            if (h >> 1) == ei:
                continue
            t = _ray_hit_edge(mx, my, nx, ny, edges[h >> 1])
            if t < t1:
                t1 = t
        t2 = 1e18
        for h in face_edges[f2]:
            if (h >> 1) == ei:
                continue
            t = _ray_hit_edge(mx, my, -nx, -ny, edges[h >> 1])
            if t < t2:
                t2 = t
        d1 = min(1e-6, 0.25 * (t1 if t1 < 1e17 else 1e-4))
        d2 = min(1e-6, 0.25 * (t2 if t2 < 1e17 else 1e-4))
        fib1 = _eval_fibre(mx + d1 * nx, my + d1 * ny, obj_xy, sensor_config, pair_list, pair_index, max_visible_objects=max_visible_objects)
        fib2 = _eval_fibre(mx - d2 * nx, my - d2 * ny, obj_xy, sensor_config, pair_list, pair_index, max_visible_objects=max_visible_objects)
        for a0, a1, c1_code, s1 in fib1:
            id1 = _lookup_cell(f1, s1, c1_code, a0, a1)
            if id1 is None:
                continue
            for b0, b1, c2_code, s2 in fib2:
                ov = _intervals_overlap_span(a0, a1, b0, b1)
                if ov is None:
                    continue
                id2 = _lookup_cell(f2, s2, c2_code, b0, b1)
                if id2 is None:
                    continue
                if c1_code == c2_code:
                    _uunion(id1, id2)
                else:
                    ov_lo, ov_hi = ov
                    ov_w = max(0.0, ov_hi - ov_lo)
                    trans_pairs.append((id1, id2, elen * ov_w, ei))
                    if collect_plan and ov_w > 1e-3:
                        zu = _get_decoded(c1_code)
                        zv = _get_decoded(c2_code)
                        ded_p = deduce_walls(zu, zv, "trans", sign=0, max_visible_objects=max_visible_objects)
                        if len(ded_p.walls) == 1:
                            ek = frozenset((zu.canonical_key(), zv.canonical_key()))
                            score = elen * ov_w
                            # Normal (-nx, -ny) points from f1 (zu) across edge into f2 (zv)
                            cand_entry = (score, (mx, my), (-nx, -ny), ov_lo, ov_hi, zu, zv)
                            lst_c = trans_crossings.get(ek)
                            if lst_c is None:
                                trans_crossings[ek] = [cand_entry]
                            elif len(lst_c) < 6:
                                lst_c.append(cand_entry)
                                lst_c.sort(key=lambda item: item[0], reverse=True)
                            elif score > lst_c[-1][0]:
                                lst_c[-1] = cand_entry
                                lst_c.sort(key=lambda item: item[0], reverse=True)

    # Build StateGraph + exact volumes + exact 2D footprint areas
    graph = StateGraph()
    root_to_nid: dict[int, NodeID] = {}
    cell_volumes: dict[NodeID, float] = {}
    node_faces: dict[NodeID, set[int]] = {}
    for cid in range(len(cell_code)):
        r = _ufind(cid)
        nid = root_to_nid.get(r)
        if nid is None:
            nid = graph.add_node(_get_decoded(cell_code[r]))
            root_to_nid[r] = nid
            cell_volumes[nid] = 0.0
            node_faces[nid] = set()
        cell_volumes[nid] += cell_vol[cid]
        node_faces[nid].add(cell_face[cid])

    cell_areas: dict[NodeID, float] = {
        nid: sum(max(0.0, faces_area[fid]) for fid in fids) for nid, fids in node_faces.items()
    }
    voxel_counts: dict[NodeID, int] = {
        nid: max(1, int(round(vol * 1000.0))) for nid, vol in cell_volumes.items()
    }
    aliased_views = [
        v for v in {graph.view_of(nid) for nid in graph.node_ids()} if len(graph.nodes_for_view(v)) > 1
    ]

    face_counts: dict[tuple[NodeID, NodeID], int] = {}
    edge_measures: dict[tuple[NodeID, NodeID], float] = {}
    for pairs_list, kind in ((rot_pairs, "rot"), (trans_pairs, "trans")):
        seen_e: set[tuple[NodeID, NodeID]] = set()
        seen_rot_face: set[tuple[tuple[NodeID, NodeID], int]] = set()
        for c1, c2, meas, geom_id in pairs_list:
            u = root_to_nid[_ufind(c1)]
            v = root_to_nid[_ufind(c2)]
            if u == v:
                continue
            ek = (u, v) if u < v else (v, u)
            if ek not in seen_e:
                seen_e.add(ek)
                zu = graph.view_of(u)
                zv = graph.view_of(v)
                ded = deduce_walls(zu, zv, kind, sign=0, max_visible_objects=max_visible_objects)
                if len(ded.walls) != 1:
                    continue
                w = ded.walls[0]
                if kind == "rot" and w.is_relation:
                    continue
                graph.link(u, v, w, kind, sign=0, category=ded.edge_category)
                if graph.has_edge(u, v):
                    face_counts[ek] = face_counts.get(ek, 0) + 1
            if graph.has_edge(u, v):
                if kind == "rot":
                    rf_key = (ek, geom_id)
                    if rf_key not in seen_rot_face:
                        seen_rot_face.add(rf_key)
                        edge_measures[ek] = edge_measures.get(ek, 0.0) + meas
                else:
                    edge_measures[ek] = edge_measures.get(ek, 0.0) + meas

    theoretical_count = max(len(theo_codes), len(reach_codes))
    unreachable_count = len(theo_codes - reach_codes)

    gt = GTStateGraph(
        graph=graph,
        aliased_views=aliased_views,
        voxel_counts=voxel_counts,
        face_counts=face_counts,
        grid_shape=(0, 0, 0),
        bounds=bounds,
        theoretical_view_count=theoretical_count,
        unreachable_view_count=unreachable_count,
        method="exact",
        cell_volumes=cell_volumes,
        cell_areas=cell_areas,
        edge_measures=edge_measures,
        arrangement_stats={
            "n_segments": n_seg,
            "n_arcs": n_arc,
            "n_vertices": n_v,
            "n_edges": n_e,
            "n_faces": n_faces,
            "n_reachable_faces": len(reach_faces),
            "n_se2_cells": len(cell_code),
        },
    )
    if collect_plan:
        return gt, ArrangementPlan(gt=gt, face_stations=face_stations, trans_crossings=trans_crossings)
    return gt, None


def build_exact_gt_graph(
    objects: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    start_pose: Pose2D,
    bounds: Optional[tuple[float, float, float, float]] = None,
    obstacles: Sequence[ObstacleCircle | ObstacleBox] = (),
    robot_radius: float = 0.0,
    square_box_clearance: bool = False,
    tighten_bounds: bool = True,
    max_visible_objects: Optional[int] = None,
) -> "GTStateGraph":
    """Compute the mathematically exact Reachable Free-Space GT State Graph."""
    gt, _plan = _build_exact_core(
        objects=objects,
        sensor_config=sensor_config,
        start_pose=start_pose,
        bounds=bounds,
        obstacles=obstacles,
        robot_radius=robot_radius,
        square_box_clearance=square_box_clearance,
        tighten_bounds=tighten_bounds,
        collect_plan=False,
        max_visible_objects=max_visible_objects,
    )
    return gt


def build_exact_arrangement_plan(
    objects: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    start_pose: Pose2D,
    bounds: Optional[tuple[float, float, float, float]] = None,
    obstacles: Sequence[ObstacleCircle | ObstacleBox] = (),
    robot_radius: float = 0.0,
    square_box_clearance: bool = False,
    tighten_bounds: bool = True,
    max_visible_objects: Optional[int] = None,
) -> ArrangementPlan:
    """Compute the exact arrangement graph together with face stations and edge crossings."""
    _gt, plan = _build_exact_core(
        objects=objects,
        sensor_config=sensor_config,
        start_pose=start_pose,
        bounds=bounds,
        obstacles=obstacles,
        robot_radius=robot_radius,
        square_box_clearance=square_box_clearance,
        tighten_bounds=tighten_bounds,
        collect_plan=True,
        max_visible_objects=max_visible_objects,
    )
    if plan is None:
        raise RuntimeError("Exact arrangement builder did not produce a plan.")
    return plan
