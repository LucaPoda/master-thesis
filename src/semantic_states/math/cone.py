"""Pure stateless truncated-cone visibility, S^1 fiber arcs, state catalog, and SE(2) slice computation.

Strictly imports only numerical stdlib, numpy, scipy, and semantic_states.core.types.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ImageDetection,
    Pose2D,
    Relation,
    View,
    wrap_angle,
)

Grad3 = tuple[float, float, float]
ValGrad = tuple[float, Grad3]

_IDRA_RED = "#C8102E"
_VIS_BLUE = "#2E66B2"


def _index_to_letters(index: int) -> str:
    """Convert 0-based index to Excel-style lowercase letters (a, b, ..., z, aa, ...)."""
    n = index + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))


def format_view_key(
    visible: Sequence[str],
    relations: Sequence[tuple[str, str, str]],
) -> str:
    """Deterministic canonical string key shared 1-to-1 with JS `local_cone.js`."""
    vis_s = ",".join(sorted(visible))
    rel_parts = sorted(f"{k}:{a}:{b}" for k, a, b in relations)
    return f"{vis_s}|{','.join(rel_parts)}"


def _short_relations_str(relations: Sequence[tuple[str, str, str]]) -> str:
    if not relations:
        return ""
    parts: list[str] = []
    for k, a, b in sorted(relations, key=lambda rr: (rr[0], rr[1], rr[2])):
        sa = a.replace("OBJ_", "")
        sb = b.replace("OBJ_", "")
        parts.append(f"{sa} <L {sb}" if k == LEFT_OF else f"{sa} <F {sb}")
    return ", ".join(parts)


def default_scene_bounds(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
) -> tuple[float, float, float, float]:
    """Compute default square-ish planar bounds around landmarks."""
    if not objects:
        r = cfg.r_max + 1.0
        return (-r, r, -r, r)
    xs = [p[0] for p in objects.values()]
    ys = [p[1] for p in objects.values()]
    pad = min(cfg.r_max + 0.6, 5.5)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def bearing_to_ux(bearing: float, alpha: float) -> float:
    """Project angular bearing (rad) onto normalized image horizontal coord u_x in [-1, 1]."""
    tan_a = math.tan(min(float(alpha), math.radians(85.0)))
    return max(-1.0, min(1.0, math.tan(max(-1.45, min(1.45, bearing))) / max(tan_a, 1e-6)))


def make_image_detection(
    obj_id: str,
    bearing: float,
    depth: float,
    cfg: ConeSensorConfig,
) -> ImageDetection:
    """Construct an instantaneous ImageDetection with exact cone margins."""
    return ImageDetection(
        obj_id=obj_id,
        bearing=float(bearing),
        u_x=bearing_to_ux(bearing, cfg.alpha),
        depth=float(depth),
        margin_left=float(cfg.alpha - bearing),
        margin_right=float(cfg.alpha + bearing),
        margin_near=float(depth - cfg.r_min),
        margin_far=float(cfg.r_max - depth),
    )


def g_max_with_grad(p: tuple[float, float], pose: Pose2D, cfg: ConeSensorConfig) -> ValGrad:
    """g_i^max = r_max - rho_i (meters, positive inside)."""
    dx = p[0] - pose.x
    dy = p[1] - pose.y
    rho = math.hypot(dx, dy)
    rho_safe = max(rho, 1e-9)
    return (cfg.r_max - rho, (dx / rho_safe, dy / rho_safe, 0.0))


def g_min_with_grad(p: tuple[float, float], pose: Pose2D, cfg: ConeSensorConfig) -> ValGrad:
    """g_i^min = rho_i - r_min (meters, positive inside)."""
    dx = p[0] - pose.x
    dy = p[1] - pose.y
    rho = math.hypot(dx, dy)
    rho_safe = max(rho, 1e-9)
    return (rho - cfg.r_min, (-dx / rho_safe, -dy / rho_safe, 0.0))


def g_plus_with_grad(p: tuple[float, float], pose: Pose2D, cfg: ConeSensorConfig) -> ValGrad:
    """g_i^+ = x_b*sin(alpha) - y_b*cos(alpha) (left cone boundary, meters)."""
    xb, yb = pose.to_body(p)
    sin_a = math.sin(cfg.alpha)
    cos_a = math.cos(cfg.alpha)
    val = xb * sin_a - yb * cos_a
    ta = pose.theta + cfg.alpha
    return (val, (-math.sin(ta), math.cos(ta), xb * cos_a + yb * sin_a))


def g_minus_with_grad(p: tuple[float, float], pose: Pose2D, cfg: ConeSensorConfig) -> ValGrad:
    """g_i^- = x_b*sin(alpha) + y_b*cos(alpha) (right cone boundary, meters)."""
    xb, yb = pose.to_body(p)
    sin_a = math.sin(cfg.alpha)
    cos_a = math.cos(cfg.alpha)
    val = xb * sin_a + yb * cos_a
    ta = pose.theta - cfg.alpha
    return (val, (math.sin(ta), -math.cos(ta), yb * sin_a - xb * cos_a))


def visibility_walls_with_grad(
    p: tuple[float, float],
    pose: Pose2D,
    cfg: ConeSensorConfig,
) -> list[tuple[str, ValGrad]]:
    """All smooth visibility wall evaluations for landmark p at pose."""
    walls: list[tuple[str, ValGrad]] = [
        ("rmax", g_max_with_grad(p, pose, cfg)),
        ("rmin", g_min_with_grad(p, pose, cfg)),
    ]
    if cfg.alpha < (math.pi - 1e-6):
        walls.append(("cone_plus", g_plus_with_grad(p, pose, cfg)))
        walls.append(("cone_minus", g_minus_with_grad(p, pose, cfg)))
    return walls


def is_visible_in_cone(p: tuple[float, float], pose: Pose2D, cfg: ConeSensorConfig) -> bool:
    """Exact membership test of planar point p inside truncated sensor cone."""
    xb, yb = pose.to_body(p)
    rho = math.hypot(xb, yb)
    if not (cfg.r_min <= rho <= cfg.r_max):
        return False
    if cfg.alpha >= math.pi - 1e-6:
        return True
    if cfg.alpha < (math.pi / 2.0 - 1e-9):
        sin_a = math.sin(cfg.alpha)
        cos_a = math.cos(cfg.alpha)
        return (xb * sin_a - yb * cos_a) >= 0.0 and (xb * sin_a + yb * cos_a) >= 0.0
    return abs(math.atan2(yb, xb)) <= cfg.alpha


def segment_intersects_aabb_3d(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    min_xyz: tuple[float, float, float],
    max_xyz: tuple[float, float, float],
    t_lo: float = 0.02,
    t_hi: float = 0.98,
) -> bool:
    """3D Kay-Kajiya slab intersection test between segment p0->p1 and an AABB."""
    t_min, t_max = t_lo, t_hi
    for axis in range(3):
        d = p1[axis] - p0[axis]
        o = p0[axis]
        if abs(d) < 1e-12:
            if o < min_xyz[axis] or o > max_xyz[axis]:
                return False
        else:
            t1 = (min_xyz[axis] - o) / d
            t2 = (max_xyz[axis] - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def observe_at_pose(
    objects: Mapping[str, tuple[float, float]],
    pose: Pose2D,
    cfg: ConeSensorConfig,
) -> tuple[View, tuple[ImageDetection, ...]]:
    """Compute exact qualitative View and instantaneous detections at a pose."""
    vis: list[str] = []
    dets: list[ImageDetection] = []
    for oid in sorted(objects):
        p = objects[oid]
        if not is_visible_in_cone(p, pose, cfg):
            continue
        xb, yb = pose.to_body(p)
        rho = math.hypot(xb, yb)
        bearing = math.atan2(yb, xb)
        vis.append(oid)
        dets.append(make_image_detection(oid, bearing, rho, cfg))

    rels: set[Relation] = set()
    qx, qy = pose.x, pose.y
    for i, a in enumerate(vis):
        pa = objects[a]
        da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
        for b in vis[i + 1 :]:
            pb = objects[b]
            db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
            cross = (pb[0] - pa[0]) * (qy - pa[1]) - (pb[1] - pa[1]) * (qx - pa[0])
            if cross < 0.0:
                rels.add(Relation(LEFT_OF, a, b))
            elif cross > 0.0:
                rels.add(Relation(LEFT_OF, b, a))
            if db2 > da2:
                rels.add(Relation(IN_FRONT_OF, a, b))
            elif da2 > db2:
                rels.add(Relation(IN_FRONT_OF, b, a))
    return View(frozenset(vis), frozenset(rels)), tuple(dets)


def _subtract_arc_complement(lo: float, hi: float) -> list[tuple[float, float]]:
    """Return intervals in [-pi, pi] inside [lo, hi] mod 2pi."""
    span = hi - lo
    if span >= 2.0 * math.pi - 1e-12:
        return [(-math.pi, math.pi)]
    if span <= 1e-12:
        return []
    a = wrap_angle(lo)
    b = wrap_angle(hi)
    if a <= b:
        return [(a, b)]
    return [(a, math.pi), (-math.pi, b)]


def _view_to_key(view: View) -> str:
    return format_view_key(
        tuple(sorted(view.visible)),
        tuple((r.kind, r.a, r.b) for r in view.relations),
    )


def compute_s1_fiber(
    objects: Mapping[str, tuple[float, float]],
    qx: float,
    qy: float,
    cfg: ConeSensorConfig,
) -> dict[str, Any]:
    """Analytically compute the S^1 visibility fiber above fixed position q* = (qx, qy).

    At fixed q*, relations sigma and tau are constant (R1 invariance); only visibility
    arcs of half-width alpha centered at each in-range landmark bearing vary with theta.
    """
    in_range: list[dict[str, Any]] = []
    cut_angles: list[float] = [-math.pi, math.pi]

    for oid in sorted(objects):
        ox, oy = objects[oid]
        dx = ox - qx
        dy = oy - qy
        rho = math.hypot(dx, dy)
        phi = math.atan2(dy, dx)
        ok_range = cfg.r_min <= rho <= cfg.r_max
        arcs: list[tuple[float, float]] = []
        if ok_range:
            arcs = _subtract_arc_complement(phi - cfg.alpha, phi + cfg.alpha)
            for s, e in arcs:
                cut_angles.append(s)
                cut_angles.append(e)
        in_range.append(
            {
                "obj_id": oid,
                "rho": round(rho, 4),
                "bearing_world_rad": round(phi, 5),
                "bearing_world_deg": round(math.degrees(phi), 2),
                "in_range": ok_range,
                "reason": "in_range" if ok_range else ("too_close" if rho < cfg.r_min else "too_far"),
                "arcs_rad": [[round(s, 5), round(e, 5)] for s, e in arcs],
            }
        )

    cuts = sorted(cut_angles)
    uniq: list[float] = [cuts[0]]
    for a in cuts[1:]:
        if a - uniq[-1] > 1e-7:
            uniq.append(a)

    base_left: list[list[str]] = []
    base_front: list[list[str]] = []
    ids = sorted(objects)
    for i, a in enumerate(ids):
        pa = objects[a]
        da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
        for b in ids[i + 1 :]:
            pb = objects[b]
            db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
            cross = (pb[0] - pa[0]) * (qy - pa[1]) - (pb[1] - pa[1]) * (qx - pa[0])
            if cross < 0.0:
                base_left.append([a, b])
            elif cross > 0.0:
                base_left.append([b, a])
            if db2 > da2:
                base_front.append([a, b])
            elif da2 > db2:
                base_front.append([b, a])

    raw_sectors: list[dict[str, Any]] = []
    for i in range(len(uniq) - 1):
        t0, t1 = uniq[i], uniq[i + 1]
        if t1 - t0 < 1e-6:
            continue
        t_mid = 0.5 * (t0 + t1)
        view, _dets = observe_at_pose(objects, Pose2D(qx, qy, t_mid), cfg)
        vis_sorted = sorted(view.visible)
        raw_sectors.append(
            {
                "theta_start_rad": t0,
                "theta_end_rad": t1,
                "visible": vis_sorted,
                "view_key": _view_to_key(view),
                "left_order": list(view.left_order()),
                "front_order": list(view.front_order()),
                "level": len(vis_sorted),
            }
        )

    merged: list[dict[str, Any]] = []
    for sec in raw_sectors:
        if merged and merged[-1]["view_key"] == sec["view_key"]:
            merged[-1]["theta_end_rad"] = sec["theta_end_rad"]
        else:
            merged.append(dict(sec))
    if len(merged) > 1 and merged[0]["view_key"] == merged[-1]["view_key"]:
        merged[-1]["theta_end_rad"] = merged[0]["theta_end_rad"] + 2.0 * math.pi
        merged.pop(0)

    sectors_out: list[dict[str, Any]] = []
    for idx, sec in enumerate(merged):
        t0 = float(sec["theta_start_rad"])
        t1 = float(sec["theta_end_rad"])
        span = t1 - t0
        t_mid = 0.5 * (t0 + t1)
        sectors_out.append(
            {
                "index": idx,
                "theta_start_rad": round(t0, 5),
                "theta_end_rad": round(t1, 5),
                "theta_start_deg": round(math.degrees(t0), 2),
                "theta_end_deg": round(math.degrees(t1), 2),
                "start_deg": round(math.degrees(t0), 2),
                "end_deg": round(math.degrees(t1), 2),
                "mid_deg": round(math.degrees(t_mid), 2),
                "span_deg": round(math.degrees(span), 2),
                "level": int(sec["level"]),
                "view_key": sec["view_key"],
                "visible": sec["visible"],
                "label": "∅" if not sec["visible"] else ",".join(sec["visible"]),
                "left_order": sec["left_order"],
                "front_order": sec["front_order"],
            }
        )

    return {
        "q": [round(float(qx), 4), round(float(qy), 4)],
        "sensor": {
            "r_min": float(cfg.r_min),
            "r_max": float(cfg.r_max),
            "alpha_deg": round(math.degrees(cfg.alpha), 2),
        },
        "landmarks": in_range,
        "base_relations": {"left_of": base_left, "in_front_of": base_front},
        "sectors": sectors_out,
        "num_distinct_states": len({s["view_key"] for s in sectors_out}),
    }


def _pack_views_at_grid(
    X: np.ndarray,
    Y: np.ndarray,
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    theta_rad: float,
) -> tuple[np.ndarray, list[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]]]:
    """Vectorized computation of unique qualitative views across an (ny, nx) grid at theta_rad.

    Returns (label_idx_grid [0..U-1], views_list) where views_list[i] = (vis_tuple, rels_tuple).
    """
    ids = sorted(objects)
    n_objs = len(ids)
    ny, nx = X.shape
    r_min = float(cfg.r_min)
    r_max = float(cfg.r_max)
    cos_a = math.cos(float(cfg.alpha))
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)

    vis_mask = np.zeros((ny, nx), dtype=np.int32)
    for idx, oid in enumerate(ids):
        ox, oy = objects[oid]
        dx = ox - X
        dy = oy - Y
        rho = np.hypot(dx, dy)
        ok = (rho >= r_min) & (rho <= r_max)
        if cfg.alpha < math.pi - 1e-6:
            dot = (dx * ct + dy * st) / np.maximum(rho, 1e-12)
            ok &= dot >= cos_a - 1e-12
        vis_mask |= (ok.astype(np.int32) << idx)

    idx_grid = np.zeros((ny, nx), dtype=np.int32)
    views_list: list[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]] = []

    for vm_val in np.unique(vis_mask).tolist():
        vm_int = int(vm_val)
        mask_vm = vis_mask == vm_int
        vis_objs = tuple(ids[i] for i in range(n_objs) if (vm_int >> i) & 1)
        if len(vis_objs) <= 1:
            idx_grid[mask_vm] = len(views_list)
            views_list.append((vis_objs, ()))
            continue

        py, px = np.nonzero(mask_vm)
        if py.size == 0:
            continue
        qx = X[py, px]
        qy = Y[py, px]
        d2_cache = {oid: (qx - objects[oid][0]) ** 2 + (qy - objects[oid][1]) ** 2 for oid in vis_objs}

        pairs: list[tuple[str, str]] = []
        cols: list[np.ndarray] = []
        for i, a in enumerate(vis_objs):
            pa = objects[a]
            da2 = d2_cache[a]
            for b in vis_objs[i + 1 :]:
                pb = objects[b]
                db2 = d2_cache[b]
                ux, uy = pb[0] - pa[0], pb[1] - pa[1]
                is_left = (ux * (qy - pa[1]) - uy * (qx - pa[0])) < 0.0
                is_front = db2 > da2
                pairs.append((a, b))
                cols.append(is_left)
                cols.append(is_front)

        bits = np.stack(cols, axis=1).astype(np.uint8)
        packed = np.packbits(bits, axis=1)
        uniq_rows, first_idx, inv = np.unique(packed, axis=0, return_index=True, return_inverse=True)

        base_id = len(views_list)
        for f_i in first_idx.tolist():
            rels: list[tuple[str, str, str]] = []
            for p_i, (a, b) in enumerate(pairs):
                rels.append((LEFT_OF, a, b) if bits[f_i, 2 * p_i] else (LEFT_OF, b, a))
                rels.append((IN_FRONT_OF, a, b) if bits[f_i, 2 * p_i + 1] else (IN_FRONT_OF, b, a))
            views_list.append((vis_objs, tuple(sorted(rels))))
        idx_grid[py, px] = base_id + inv

    return idx_grid, views_list


def _make_view_obj(vis_t: tuple[str, ...], rels_t: tuple[tuple[str, str, str], ...]) -> View:
    return View(frozenset(vis_t), frozenset(Relation(*r) for r in rels_t))


def _direct_edge_category(
    va: tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]],
    vb: tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]],
) -> Optional[str]:
    """Return 'visibility' or 'relation' if va and vb are separated by a single elementary wall."""
    vis_a, rels_a = set(va[0]), set(va[1])
    vis_b, rels_b = set(vb[0]), set(vb[1])
    sym_diff = vis_a ^ vis_b
    if len(sym_diff) == 1:
        common = vis_a & vis_b
        ra_c = {r for r in rels_a if r[1] in common and r[2] in common}
        rb_c = {r for r in rels_b if r[1] in common and r[2] in common}
        return "visibility" if ra_c == rb_c else None
    if len(sym_diff) == 0 and vis_a:
        # Pairwise canonical flip count (each flipped pair changes 2 directed relations: a->b and b->a)
        only_a = rels_a - rels_b
        if len(only_a) == 1:
            return "relation"
    return None


def build_scene_state_catalog(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    bounds: Optional[tuple[float, float, float, float]] = None,
    n_xy: int = 26,
    n_theta: int = 16,
) -> dict[str, Any]:
    """Build canonical reachable state catalog & Palopoli-layered graph for a scene.

    Uses fast vectorized grid + heading sampling (always includes empty view ∅).
    """
    b = default_scene_bounds(objects, cfg) if bounds is None else tuple(float(v) for v in bounds)
    min_x, max_x, min_y, max_y = b
    xs = np.linspace(min_x, max_x, max(8, int(n_xy)), dtype=np.float64)
    ys = np.linspace(min_y, max_y, max(8, int(n_xy)), dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)

    found: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]] = {}
    empty_key = format_view_key((), ())
    found[empty_key] = ((), ())

    # Always sample at exact landmark-centered angles as well as uniform headings
    n_th = max(4, int(n_theta))
    for k in range(n_th):
        th = -math.pi + (2.0 * math.pi * k) / n_th
        _ig, vlist = _pack_views_at_grid(X, Y, objects, cfg, th)
        for vis_t, rels_t in vlist:
            key = format_view_key(vis_t, rels_t)
            if key not in found:
                found[key] = (vis_t, rels_t)

    # Also ensure every cell's full-visibility base combination appears
    sorted_items = sorted(
        found.items(),
        key=lambda kv: (len(kv[1][0]), kv[1][0], kv[1][1]),
    )

    nodes: list[dict[str, Any]] = []
    view_key_to_node: dict[str, int] = {}
    letter_idx = 0
    raw_views: list[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]] = []

    for nid, (vkey, (vis_t, rels_t)) in enumerate(sorted_items):
        if len(vis_t) == 0:
            letter = "∅"
        else:
            letter = _index_to_letters(letter_idx)
            letter_idx += 1
        v_obj = _make_view_obj(vis_t, rels_t)
        view_key_to_node[vkey] = nid
        raw_views.append((vis_t, rels_t))
        nodes.append(
            {
                "id": nid,
                "letter": letter,
                "view_key": vkey,
                "level": len(vis_t),
                "visible": list(vis_t),
                "left_order": list(v_obj.left_order()),
                "front_order": list(v_obj.front_order()),
                "relations_short": _short_relations_str(rels_t),
                "view": {
                    "visible": list(vis_t),
                    "relations": [[k, a, c] for k, a, c in rels_t],
                },
            }
        )

    edges: list[dict[str, Any]] = []
    n_nodes = len(raw_views)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            cat = _direct_edge_category(raw_views[i], raw_views[j])
            if cat is not None:
                edges.append(
                    {
                        "u": i,
                        "v": j,
                        "u_view_key": nodes[i]["view_key"],
                        "v_view_key": nodes[j]["view_key"],
                        "category": cat,
                    }
                )

    return {
        "bounds": [min_x, max_x, min_y, max_y],
        "nodes": nodes,
        "edges": edges,
        "view_key_to_node": view_key_to_node,
    }


def _clip_line_to_rect_interval(
    p0: tuple[float, float],
    direction: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> Optional[tuple[float, float]]:
    min_x, max_x, min_y, max_y = bounds
    x0, y0 = p0
    dx, dy = direction
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return None
    t_min, t_max = -1e9, 1e9
    for p, q in (
        (-dx, x0 - min_x),
        (dx, max_x - x0),
        (-dy, y0 - min_y),
        (dy, max_y - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t_max:
                    return None
                t_min = max(t_min, t)
            else:
                if t < t_min:
                    return None
                t_max = min(t_max, t)
    if t_min >= t_max:
        return None
    return (t_min, t_max)


def _clip_line_to_disk_interval(
    p0: tuple[float, float],
    direction: tuple[float, float],
    center: tuple[float, float],
    radius: float,
) -> Optional[tuple[float, float]]:
    dx, dy = direction
    a = dx * dx + dy * dy
    if a < 1e-12:
        return None
    fx = p0[0] - center[0]
    fy = p0[1] - center[1]
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    return ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a))


def compute_analytic_walls_overlay(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    pose: Pose2D,
    bounds: Optional[tuple[float, float, float, float]] = None,
) -> dict[str, Any]:
    """Compute room-clipped analytic visibility circles, cone rays, and relation lines."""
    b = default_scene_bounds(objects, cfg) if bounds is None else tuple(float(v) for v in bounds)
    ids = sorted(objects.keys())
    circles: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    cone_rays: list[dict[str, Any]] = []

    for idx, oid in enumerate(ids):
        ox, oy = objects[oid]
        short = oid.replace("OBJ_", "")
        lbl_ang = round(0.45 + 0.58 * idx, 3)
        circles.append(
            {
                "kind": "rmax",
                "objects": [oid],
                "label": f"Max({short}) [g_max=0]",
                "label_angle": lbl_ang,
                "center": [round(ox, 3), round(oy, 3)],
                "radius": round(cfg.r_max, 3),
                "dashed": False,
                "color": _VIS_BLUE,
            }
        )
        circles.append(
            {
                "kind": "rmin",
                "objects": [oid],
                "label": f"Min({short}) [g_min=0]",
                "label_angle": round(lbl_ang + 0.35, 3),
                "center": [round(ox, 3), round(oy, 3)],
                "radius": round(cfg.r_min, 3),
                "dashed": True,
                "color": _VIS_BLUE,
            }
        )

    if cfg.alpha < math.pi - 1e-6:
        for side_lbl, ang in (
            ("Cono sin. [g_+=0]", pose.theta + cfg.alpha),
            ("Cono des. [g_-=0]", pose.theta - cfg.alpha),
        ):
            cone_rays.append(
                {
                    "label": side_lbl,
                    "origin": [round(pose.x, 3), round(pose.y, 3)],
                    "end": [
                        round(pose.x + cfg.r_max * math.cos(ang), 3),
                        round(pose.y + cfg.r_max * math.sin(ang), 3),
                    ],
                }
            )

    def _clip_pair_line(
        p0: tuple[float, float],
        direction: tuple[float, float],
        pa: tuple[float, float],
        pb: tuple[float, float],
    ) -> Optional[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
        tb = _clip_line_to_rect_interval(p0, direction, b)
        ta = _clip_line_to_disk_interval(p0, direction, pa, cfg.r_max)
        tc = _clip_line_to_disk_interval(p0, direction, pb, cfg.r_max)
        if tb is None or ta is None or tc is None:
            return None
        lo = max(tb[0], ta[0], tc[0])
        hi = min(tb[1], ta[1], tc[1])
        if hi - lo <= 1e-3:
            return None
        p1 = (p0[0] + lo * direction[0], p0[1] + lo * direction[1])
        p2 = (p0[0] + hi * direction[0], p0[1] + hi * direction[1])
        t_lbl = lo + 0.78 * (hi - lo)
        lp = (p0[0] + t_lbl * direction[0], p0[1] + t_lbl * direction[1])
        return (p1, p2, lp)

    max_pair_d = 2.0 * cfg.r_max
    for i, a in enumerate(ids):
        pa = objects[a]
        sa = a.replace("OBJ_", "")
        for b_id in ids[i + 1 :]:
            pb = objects[b_id]
            sb = b_id.replace("OBJ_", "")
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            dist = math.hypot(ux, uy)
            if dist < 1e-6 or dist > max_pair_d:
                continue
            ux, uy = ux / dist, uy / dist
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            seg_l = _clip_pair_line(pa, (ux, uy), pa, pb)
            if seg_l is not None:
                p1, p2, lp = seg_l
                lines.append(
                    {
                        "kind": LEFT_OF,
                        "objects": [a, b_id],
                        "label": f"h_L({sa},{sb})=0",
                        "label_pos": [round(lp[0], 3), round(lp[1], 3)],
                        "p1": [round(p1[0], 3), round(p1[1], 3)],
                        "p2": [round(p2[0], 3), round(p2[1], 3)],
                        "midpoint": [round(mx, 3), round(my, 3)],
                        "dashed": False,
                        "color": _IDRA_RED,
                    }
                )
            seg_f = _clip_pair_line((mx, my), (-uy, ux), pa, pb)
            if seg_f is not None:
                p1, p2, lp = seg_f
                lines.append(
                    {
                        "kind": IN_FRONT_OF,
                        "objects": [a, b_id],
                        "label": f"h_F({sa},{sb})=0",
                        "label_pos": [round(lp[0], 3), round(lp[1], 3)],
                        "p1": [round(p1[0], 3), round(p1[1], 3)],
                        "p2": [round(p2[0], 3), round(p2[1], 3)],
                        "midpoint": [round(mx, 3), round(my, 3)],
                        "dashed": True,
                        "color": _IDRA_RED,
                    }
                )

    return {"circles": circles, "lines": lines, "cone_rays": cone_rays}


def compute_theta_slice(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    theta_rad: float,
    bounds: Optional[tuple[float, float, float, float]] = None,
    nx: int = 180,
    ny: int = 180,
    catalog: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compute vectorized constant-heading SE(2) slice with canonical IDs and uint16 grid.

    Returns `label_grid_u16` (row-major uint16 numpy array, `y_order="asc"`, 0 = unmapped,
    1..M = `label_idx` in `states`). Callers serializing to JSON should base64-encode
    `label_grid_u16.astype("<u2").tobytes()` and omit the raw numpy array.
    """
    b = default_scene_bounds(objects, cfg) if bounds is None else tuple(float(v) for v in bounds)
    min_x, max_x, min_y, max_y = b
    xs = np.linspace(min_x, max_x, nx, dtype=np.float64)
    ys = np.linspace(min_y, max_y, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    dx_grid = (max_x - min_x) / max(nx - 1, 1)
    dy_grid = (max_y - min_y) / max(ny - 1, 1)
    cell_area = dx_grid * dy_grid

    idx_grid, views_list = _pack_views_at_grid(X, Y, objects, cfg, float(theta_rad))

    cat_map: dict[str, dict[str, Any]] = {}
    if catalog is not None:
        for nd in catalog.get("nodes", ()):
            cat_map[str(nd["view_key"])] = nd

    label_grid = np.zeros((ny, nx), dtype=np.uint16)
    states: list[dict[str, Any]] = []
    auto_letter_idx = 0

    for u_idx, (vis_t, rels_t) in enumerate(views_list):
        m = idx_grid == u_idx
        cnt = int(np.count_nonzero(m))
        if cnt == 0:
            continue
        label_idx = len(states) + 1
        label_grid[m] = np.uint16(label_idx)

        ys_m, xs_m = np.nonzero(m)
        mean_x = float(np.mean(xs[xs_m]))
        mean_y = float(np.mean(ys[ys_m]))
        ix_c = int(np.clip(round((mean_x - min_x) / max(dx_grid, 1e-9)), 0, nx - 1))
        iy_c = int(np.clip(round((mean_y - min_y) / max(dy_grid, 1e-9)), 0, ny - 1))
        if m[iy_c, ix_c]:
            cx, cy = mean_x, mean_y
        else:
            edt = ndi.distance_transform_edt(m)
            by, bx = divmod(int(np.argmax(edt)), nx)
            cx, cy = float(xs[bx]), float(ys[by])

        vkey = format_view_key(vis_t, rels_t)
        cnode = cat_map.get(vkey)
        if cnode is not None:
            nid = int(cnode["id"])
            letter = str(cnode["letter"])
        else:
            nid = 1000 + label_idx
            if not vis_t:
                letter = "∅"
            else:
                letter = _index_to_letters(auto_letter_idx)
                auto_letter_idx += 1

        states.append(
            {
                "id": nid,
                "label_idx": label_idx,
                "letter": letter,
                "view_key": vkey,
                "level": len(vis_t),
                "visible": list(vis_t),
                "relations_short": _short_relations_str(rels_t),
                "area_m2": round(cnt * cell_area, 3),
                "centroid": [round(cx, 3), round(cy, 3)],
            }
        )

    return {
        "bounds": [min_x, max_x, min_y, max_y],
        "nx": int(nx),
        "ny": int(ny),
        "y_order": "asc",
        "theta_rad": round(float(theta_rad), 5),
        "theta_deg": round(math.degrees(theta_rad), 2),
        "states": states,
        "label_grid_u16": label_grid,
        "num_states": len(states),
    }


__all__ = [
    "bearing_to_ux",
    "build_scene_state_catalog",
    "compute_analytic_walls_overlay",
    "compute_s1_fiber",
    "compute_theta_slice",
    "default_scene_bounds",
    "format_view_key",
    "g_max_with_grad",
    "g_min_with_grad",
    "g_minus_with_grad",
    "g_plus_with_grad",
    "is_visible_in_cone",
    "make_image_detection",
    "observe_at_pose",
    "segment_intersects_aabb_3d",
    "visibility_walls_with_grad",
]
