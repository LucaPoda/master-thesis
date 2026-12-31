"""Pure stateless vectorized NumPy evaluators for SE(2) walls, barriers, and S^1-union grids.

Strictly imports only stdlib math/typing, numpy, scipy, semantic_states.core.types,
and semantic_states.math.cone. Zero I/O, zero base64, zero HTTP caches.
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
    Pose2D,
    View,
    Wall,
    make_wall,
)
from semantic_states.math.cone import (
    compute_s1_fiber,
    compute_theta_slice,
    format_view_key,
    g_max_with_grad,
    g_min_with_grad,
    g_minus_with_grad,
    g_plus_with_grad,
    observe_at_pose,
)
from semantic_states.math.se2 import h_front_with_grad, h_left_with_grad

NPValGrad = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _relation_sign_for_view(view: View, kind: str, a: str, b: str) -> int:
    if kind == LEFT_OF:
        return -1 if view.has_relation(LEFT_OF, a, b) else 1
    return 1 if view.has_relation(IN_FRONT_OF, a, b) else -1


def eval_visibility_walls_np(
    ox: float,
    oy: float,
    X: np.ndarray,
    Y: np.ndarray,
    theta_rad: float,
    cfg: ConeSensorConfig,
) -> list[NPValGrad]:
    """Vectorized visibility walls (val, gx, gy, gth) matching math.cone.visibility_walls_with_grad.

    Uses the linear body-frame form ``x_b * sin(alpha) ∓ y_b * cos(alpha)`` consistently
    for all ``alpha < pi`` (algebraically identical to ``rho * sin(alpha ∓ b_ang)``).
    """
    dx = ox - X
    dy = oy - Y
    rho = np.hypot(dx, dy)
    rho_safe = np.maximum(rho, 1e-9)
    zeros = np.zeros_like(X, dtype=np.float64)
    gmax_gx = dx / rho_safe
    gmax_gy = dy / rho_safe
    out: list[NPValGrad] = [
        (cfg.r_max - rho, gmax_gx, gmax_gy, zeros),
        (rho - cfg.r_min, -gmax_gx, -gmax_gy, zeros),
    ]
    if cfg.alpha < (math.pi - 1e-6):
        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        sin_a, cos_a = math.sin(cfg.alpha), math.cos(cfg.alpha)
        xb = ct * dx + st * dy
        yb = -st * dx + ct * dy
        ta_p = theta_rad + cfg.alpha
        ta_m = theta_rad - cfg.alpha
        sp, cp = math.sin(ta_p), math.cos(ta_p)
        sm, cm_a = math.sin(ta_m), math.cos(ta_m)
        out.append((
            xb * sin_a - yb * cos_a,
            np.full_like(X, -sp, dtype=np.float64),
            np.full_like(X, cp, dtype=np.float64),
            xb * cos_a + yb * sin_a,
        ))
        out.append((
            xb * sin_a + yb * cos_a,
            np.full_like(X, sm, dtype=np.float64),
            np.full_like(X, -cm_a, dtype=np.float64),
            yb * sin_a - xb * cos_a,
        ))
    return out


def eval_relation_wall_np(
    pa: tuple[float, float],
    pb: tuple[float, float],
    kind: str,
    sign: int,
    X: np.ndarray,
    Y: np.ndarray,
) -> NPValGrad:
    """Vectorized relation wall (val, gx, gy, gth) matching math.se2.h_left/h_front_with_grad."""
    ux = pb[0] - pa[0]
    uy = pb[1] - pa[1]
    norm_ab = max(math.hypot(ux, uy), 1e-9)
    zeros = np.zeros_like(X, dtype=np.float64)
    sgn = 1.0 if sign >= 0 else -1.0
    if kind == LEFT_OF:
        val = (ux * (Y - pa[1]) - uy * (X - pa[0])) / norm_ab
        return (
            sgn * val,
            np.full_like(X, sgn * (-uy / norm_ab), dtype=np.float64),
            np.full_like(X, sgn * (ux / norm_ab), dtype=np.float64),
            zeros,
        )
    da2 = (X - pa[0]) ** 2 + (Y - pa[1]) ** 2
    db2 = (X - pb[0]) ** 2 + (Y - pb[1]) ** 2
    val = (db2 - da2) / (2.0 * norm_ab)
    return (
        sgn * val,
        np.full_like(X, sgn * (-ux / norm_ab), dtype=np.float64),
        np.full_like(X, sgn * (-uy / norm_ab), dtype=np.float64),
        zeros,
    )


def eval_obstacle_terms_np(
    objects: Mapping[str, tuple[float, float]],
    room_bounds: tuple[float, float, float, float],
    clearance: float,
    X: np.ndarray,
    Y: np.ndarray,
    obstacle_radius: float = 0.22,
) -> list[NPValGrad]:
    """Vectorized obstacle and room-boundary signed distances with gradients."""
    out: list[NPValGrad] = []
    zeros = np.zeros_like(X, dtype=np.float64)
    r_tot = float(obstacle_radius) + float(clearance)
    for _oid, (ox, oy) in objects.items():
        dx = X - ox
        dy = Y - oy
        dist = np.hypot(dx, dy)
        safe = dist < 1e-9
        ds = np.where(safe, 1.0, dist)
        gx = np.where(safe, 1.0, dx / ds)
        gy = np.where(safe, 0.0, dy / ds)
        val = np.where(safe, -r_tot, dist - r_tot)
        out.append((val, gx, gy, zeros))
    min_x, max_x, min_y, max_y = room_bounds
    ones = np.ones_like(X, dtype=np.float64)
    out.append((X - min_x - clearance, ones, zeros, zeros))
    out.append((max_x - X - clearance, -ones, zeros, zeros))
    out.append((Y - min_y - clearance, zeros, ones, zeros))
    out.append((max_y - Y - clearance, zeros, -ones, zeros))
    return out


def eval_exclusion_np(
    vis_walls: Sequence[NPValGrad],
    beta_excl: float,
    cbf_exact: bool = False,
) -> NPValGrad:
    """Vectorized shifted soft-max exclusion matching math.barriers.exclusion[_cbf]_with_grad."""
    n_walls = len(vis_walls)
    shift = math.log(n_walls) / beta_excl if n_walls > 1 else 0.0
    neg_v = np.stack([-t[0] for t in vis_walls], axis=0)
    neg_gx = np.stack([-t[1] for t in vis_walls], axis=0)
    neg_gy = np.stack([-t[2] for t in vis_walls], axis=0)
    neg_gt = np.stack([-t[3] for t in vis_walls], axis=0)
    hi = np.max(neg_v, axis=0)
    exps = np.exp(beta_excl * (neg_v - hi))
    denom = np.sum(exps, axis=0)
    W = exps / denom
    val = hi if cbf_exact else (hi + np.log(denom) / beta_excl - shift)
    return (
        val,
        np.sum(W * neg_gx, axis=0),
        np.sum(W * neg_gy, axis=0),
        np.sum(W * neg_gt, axis=0),
    )


def eval_softmin_sat_np(
    terms: Sequence[NPValGrad],
    beta: float,
    cap: float = 1.0,
) -> NPValGrad:
    """Vectorized C^1 saturated soft-min and exact chain-rule SE(2) gradient."""
    if not terms:
        z = np.zeros((1, 1), dtype=np.float64)
        return (z, z, z, z)
    V = np.stack([t[0] for t in terms], axis=0)
    GX = np.stack([t[1] for t in terms], axis=0)
    GY = np.stack([t[2] for t in terms], axis=0)
    GT = np.stack([t[3] for t in terms], axis=0)
    pos = V > 0.0
    th = np.tanh(np.where(pos, V / cap, 0.0))
    SV = np.where(pos, cap * th, V)
    SD = np.where(pos, 1.0 - th * th, 1.0)
    lo = np.min(SV, axis=0)
    E = np.exp(-beta * (SV - lo))
    denom = np.sum(E, axis=0)
    phi = lo - np.log(denom) / beta
    W = (E / denom) * SD
    return (
        phi,
        np.sum(W * GX, axis=0),
        np.sum(W * GY, axis=0),
        np.sum(W * GT, axis=0),
    )


def compute_s1_union_grid(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    view: View,
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    n_theta: int = 72,
) -> dict[str, Any]:
    """Compute pure NumPy S^1-union projection pi_xy(C_u) (zero base64, zero HTTP cache)."""
    min_x, max_x, min_y, max_y = bounds
    xs = np.linspace(min_x, max_x, nx, dtype=np.float64)
    ys = np.linspace(min_y, max_y, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    dx_grid = (max_x - min_x) / max(nx - 1, 1)
    dy_grid = (max_y - min_y) / max(ny - 1, 1)
    cell_area = dx_grid * dy_grid
    px_step = math.hypot(dx_grid, dy_grid)

    r_min = float(cfg.r_min)
    r_max = float(cfg.r_max)
    alpha = float(cfg.alpha)
    ca = math.cos(alpha)

    obj_ids = sorted(objects.keys())
    vis_ids = sorted(oid for oid in view.visible if oid in objects)
    non_vis_ids = [oid for oid in obj_ids if oid not in view.visible]

    phi_map: dict[str, np.ndarray] = {}
    in_range_map: dict[str, np.ndarray] = {}
    base_ok = np.ones((ny, nx), dtype=bool)
    if len(vis_ids) != len(view.visible):
        base_ok[:] = False

    for oid in obj_ids:
        ox, oy = objects[oid]
        dx = ox - X
        dy = oy - Y
        rho = np.hypot(dx, dy)
        phi_map[oid] = np.arctan2(dy, dx)
        ir = (rho >= r_min) & (rho <= r_max)
        in_range_map[oid] = ir
        if oid in view.visible:
            base_ok &= ir

    for i, a in enumerate(vis_ids):
        pa = objects[a]
        da2 = (X - pa[0]) ** 2 + (Y - pa[1]) ** 2
        for b in vis_ids[i + 1 :]:
            pb = objects[b]
            db2 = (X - pb[0]) ** 2 + (Y - pb[1]) ** 2
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            norm_ab = max(math.hypot(ux, uy), 1e-9)
            h_left = (ux * (Y - pa[1]) - uy * (X - pa[0])) / norm_ab
            h_front = (db2 - da2) / (2.0 * norm_ab)
            g_l = -h_left if view.has_relation(LEFT_OF, a, b) else h_left
            g_f = h_front if view.has_relation(IN_FRONT_OF, a, b) else -h_front
            base_ok &= (g_l > 0.0) & (g_f > 0.0)

    s1_count = np.zeros((ny, nx), dtype=np.int32)
    cand_y, cand_x = np.nonzero(base_ok)
    if cand_y.size > 0:
        cos_phi_vis = [np.cos(phi_map[oid][cand_y, cand_x]) for oid in vis_ids]
        sin_phi_vis = [np.sin(phi_map[oid][cand_y, cand_x]) for oid in vis_ids]
        cos_phi_nv = [np.cos(phi_map[oid][cand_y, cand_x]) for oid in non_vis_ids]
        sin_phi_nv = [np.sin(phi_map[oid][cand_y, cand_x]) for oid in non_vis_ids]
        ir_nv = [in_range_map[oid][cand_y, cand_x] for oid in non_vis_ids]
        thetas = np.linspace(-math.pi, math.pi, n_theta, endpoint=False)
        for th_rad in thetas.tolist():
            ct = math.cos(th_rad)
            st = math.sin(th_rad)
            ok = np.ones(cand_y.size, dtype=bool)
            for c_p, s_p in zip(cos_phi_vis, sin_phi_vis):
                ok &= (c_p * ct + s_p * st) >= ca - 1e-12
                if not np.any(ok):
                    break
            if np.any(ok):
                for c_p, s_p, ir_arr in zip(cos_phi_nv, sin_phi_nv, ir_nv):
                    in_cone = (c_p * ct + s_p * st) >= ca - 1e-12
                    ok &= ~(ir_arr & in_cone)
                    if not np.any(ok):
                        break
            if np.any(ok):
                s1_count[cand_y[ok], cand_x[ok]] += 1

    s1_inside = s1_count > 0
    if np.any(s1_inside) and np.any(~s1_inside):
        dist_in = ndi.distance_transform_edt(s1_inside, sampling=(dy_grid, dx_grid))
        dist_out = ndi.distance_transform_edt(~s1_inside, sampling=(dy_grid, dx_grid))
        s1_sdf = np.where(s1_inside, dist_in, -dist_out)
    elif np.all(s1_inside):
        s1_sdf = np.full((ny, nx), 1.0, dtype=np.float64)
    else:
        s1_sdf = np.full((ny, nx), -1.0, dtype=np.float64)

    aa_s1 = np.clip(0.5 + s1_sdf / max(1.1 * px_step, 1e-4), 0.0, 1.0)
    dens = 0.72 + 0.28 * (s1_count / max(n_theta, 1))
    s1_u8 = np.round(255.0 * aa_s1 * np.where(s1_inside, dens, 1.0)).astype(np.uint8)
    s1_area_m2 = round(float(np.count_nonzero(s1_inside) * cell_area), 3)

    return {
        "s1_sdf": s1_sdf,
        "s1_u8": s1_u8,
        "s1_area_m2": s1_area_m2,
        "n_theta": int(n_theta),
    }


def compute_barrier_grids(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    view: View,
    theta_rad: float,
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    beta: float,
    beta_excl: float,
    *,
    s1_grid: Optional[Mapping[str, Any]] = None,
    n_theta: int = 72,
) -> dict[str, Any]:
    """Compute exact SDF, soft-min Phi_beta grid, anti-aliased slice mask, and S^1-union."""
    min_x, max_x, min_y, max_y = bounds
    xs = np.linspace(min_x, max_x, nx, dtype=np.float64)
    ys = np.linspace(min_y, max_y, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    dx_grid = (max_x - min_x) / max(nx - 1, 1)
    dy_grid = (max_y - min_y) / max(ny - 1, 1)
    cell_area = dx_grid * dy_grid
    px_step = math.hypot(dx_grid, dy_grid)

    terms: list[NPValGrad] = []
    for oid in sorted(objects):
        ox, oy = objects[oid]
        vis_walls = eval_visibility_walls_np(ox, oy, X, Y, theta_rad, cfg)
        if oid in view.visible:
            terms.extend(vis_walls)
        else:
            terms.append(eval_exclusion_np(vis_walls, beta_excl=beta_excl, cbf_exact=False))

    vis_sorted = sorted(view.visible)
    for i, a in enumerate(vis_sorted):
        pa = objects[a]
        for b in vis_sorted[i + 1 :]:
            pb = objects[b]
            for rk in (LEFT_OF, IN_FRONT_OF):
                terms.append(eval_relation_wall_np(pa, pb, rk, _relation_sign_for_view(view, rk, a, b), X, Y))

    if not terms:
        exact_sdf = np.zeros((ny, nx), dtype=np.float64)
        phi_beta = np.zeros((ny, nx), dtype=np.float64)
    else:
        exact_sdf = np.min(np.stack([t[0] for t in terms], axis=0), axis=0)
        phi_beta, _gx, _gy, _gt = eval_softmin_sat_np(terms, beta=beta, cap=1.0)

    aa = np.clip(0.5 + exact_sdf / max(1.1 * px_step, 1e-4), 0.0, 1.0)
    slice_u8 = np.round(aa * 255.0).astype(np.uint8)
    slice_area_m2 = round(float(np.count_nonzero(exact_sdf >= 0.0) * cell_area), 3)

    s1_info = (
        s1_grid
        if s1_grid is not None
        else compute_s1_union_grid(objects, cfg, view, bounds, nx, ny, n_theta=n_theta)
    )

    best_idx = int(np.argmax(phi_beta))
    by, bx = divmod(best_idx, nx)
    return {
        "bounds": [min_x, max_x, min_y, max_y],
        "nx": int(nx),
        "ny": int(ny),
        "y_order": "asc",
        "exact_sdf": exact_sdf,
        "phi_beta": phi_beta,
        "slice_u8": slice_u8,
        "s1_sdf": s1_info["s1_sdf"],
        "s1_u8": s1_info["s1_u8"],
        "slice_area_m2": slice_area_m2,
        "s1_area_m2": s1_info["s1_area_m2"],
        "analytic_center": [round(float(xs[bx]), 4), round(float(ys[by]), 4)],
        "max_phi_beta": round(float(phi_beta[by, bx]), 4),
    }


def eval_barrier_field_np(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    src_view: View,
    X: np.ndarray,
    Y: np.ndarray,
    theta_rad: float,
    beta: float,
    beta_excl: float,
    *,
    stage: str,
    dst_view: Optional[View] = None,
    gate_wall: Optional[Wall] = None,
    gate_case: str = "",
    gate_sign_u: int = 1,
    room_bounds: Optional[tuple[float, float, float, float]] = None,
    clearance: float = 0.42,
    obstacle_radius: float = 0.22,
) -> NPValGrad:
    """Fast vectorized evaluation of (phi, gx, gy, gth) matching SE2CellModel."""
    has_cone = cfg.alpha < (math.pi - 1e-6)
    vis_kinds = ("rmax", "rmin", "cone_plus", "cone_minus") if has_cone else ("rmax", "rmin")
    kind_idx = {wk: idx for idx, wk in enumerate(vis_kinds)}

    vis_cache: dict[str, list[NPValGrad]] = {
        oid: eval_visibility_walls_np(objects[oid][0], objects[oid][1], X, Y, theta_rad, cfg)
        for oid in sorted(objects)
    }

    terms: list[NPValGrad] = []
    if stage == "open_gate" and gate_wall is not None and gate_case != "fallback":
        obj_tag = gate_wall.a
        for oid in sorted(objects):
            if oid in src_view.visible:
                vw = vis_cache[oid]
                for wk in vis_kinds:
                    if gate_case == "leave" and make_wall(wk, oid) == gate_wall:
                        continue
                    terms.append(vw[kind_idx[wk]])
            else:
                if gate_case == "enter" and oid == obj_tag:
                    continue
                terms.append(eval_exclusion_np(vis_cache[oid], beta_excl=beta_excl, cbf_exact=True))

        src_sorted = sorted(src_view.visible)
        for i, a in enumerate(src_sorted):
            for b in src_sorted[i + 1 :]:
                for rk in (LEFT_OF, IN_FRONT_OF):
                    w = make_wall(rk, a, b)
                    if gate_case == "rel" and w == gate_wall:
                        continue
                    terms.append(
                        eval_relation_wall_np(objects[a], objects[b], rk, _relation_sign_for_view(src_view, rk, a, b), X, Y)
                    )

        if gate_case == "enter" and dst_view is not None and obj_tag in vis_cache:
            vw = vis_cache[obj_tag]
            for wk in vis_kinds:
                if make_wall(wk, obj_tag) != gate_wall:
                    terms.append(vw[kind_idx[wk]])
            for other in src_sorted:
                a, b = (obj_tag, other) if obj_tag < other else (other, obj_tag)
                for rk in (LEFT_OF, IN_FRONT_OF):
                    terms.append(
                        eval_relation_wall_np(objects[a], objects[b], rk, _relation_sign_for_view(dst_view, rk, a, b), X, Y)
                    )

        if room_bounds is not None:
            terms.extend(
                eval_obstacle_terms_np(
                    objects,
                    room_bounds,
                    clearance,
                    X,
                    Y,
                    obstacle_radius=obstacle_radius,
                )
            )

        # Inverted gate term (defensive: never KeyError on fallback/non-adjacent walls)
        if gate_wall.kind in kind_idx and gate_wall.a in vis_cache:
            gv, ggx, ggy, ggt = vis_cache[gate_wall.a][kind_idx[gate_wall.kind]]
            sg = 1.0 if gate_sign_u >= 0 else -1.0
            gv, ggx, ggy, ggt = sg * gv, sg * ggx, sg * ggy, sg * ggt
            terms.append((-gv, -ggx, -ggy, -ggt))
        elif gate_wall.kind in (LEFT_OF, IN_FRONT_OF) and gate_wall.a in objects and gate_wall.b in objects:
            gv, ggx, ggy, ggt = eval_relation_wall_np(objects[gate_wall.a], objects[gate_wall.b], gate_wall.kind, gate_sign_u, X, Y)
            terms.append((-gv, -ggx, -ggy, -ggt))
    else:
        for oid in sorted(objects):
            if oid in src_view.visible:
                terms.extend(vis_cache[oid])
            else:
                terms.append(eval_exclusion_np(vis_cache[oid], beta_excl=beta_excl, cbf_exact=False))
        src_sorted = sorted(src_view.visible)
        for i, a in enumerate(src_sorted):
            for b in src_sorted[i + 1 :]:
                for rk in (LEFT_OF, IN_FRONT_OF):
                    terms.append(
                        eval_relation_wall_np(objects[a], objects[b], rk, _relation_sign_for_view(src_view, rk, a, b), X, Y)
                    )

    return eval_softmin_sat_np(terms, beta=beta, cap=1.0)


def eval_barrier_field_s1_opt_np(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    src_view: View,
    X: np.ndarray,
    Y: np.ndarray,
    beta: float,
    beta_excl: float,
    *,
    n_theta: int = 36,
    **field_kw: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate max_{theta in S^1} smooth barrier field over a uniform heading sweep."""
    best_phi = np.full(X.shape, -np.inf, dtype=np.float64)
    best_gx = np.zeros(X.shape, dtype=np.float64)
    best_gy = np.zeros(X.shape, dtype=np.float64)
    best_gt = np.zeros(X.shape, dtype=np.float64)
    best_th = np.zeros(X.shape, dtype=np.float64)
    for th_val in np.linspace(-math.pi, math.pi, max(4, int(n_theta)), endpoint=False).tolist():
        pk, gxk, gyk, gtk = eval_barrier_field_np(
            objects, cfg, src_view, X, Y, th_val, beta, beta_excl, **field_kw
        )
        better = pk > best_phi
        if np.any(better):
            best_phi = np.where(better, pk, best_phi)
            best_gx = np.where(better, gxk, best_gx)
            best_gy = np.where(better, gyk, best_gy)
            best_gt = np.where(better, gtk, best_gt)
            best_th = np.where(better, th_val, best_th)
    return (best_phi, best_gx, best_gy, best_gt, best_th)


def compute_pose_signed_margins(
    objects: Mapping[str, tuple[float, float]],
    pose: Pose2D,
    cfg: ConeSensorConfig,
    catalog: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate exact qualitative state, detections, and signed wall margins at a pose."""
    view, dets = observe_at_pose(objects, pose, cfg)
    vkey = format_view_key(tuple(sorted(view.visible)), tuple((r.kind, r.a, r.b) for r in view.relations))
    node_id = catalog["view_key_to_node"].get(vkey) if catalog is not None else None
    letter = catalog["nodes"][node_id]["letter"] if node_id is not None else ("∅" if not view.visible else "?")
    vis_margins = [
        {
            "obj_id": oid,
            "visible": oid in view.visible,
            "g_max": round(g_max_with_grad(objects[oid], pose, cfg)[0], 4),
            "g_min": round(g_min_with_grad(objects[oid], pose, cfg)[0], 4),
            "g_plus": round(g_plus_with_grad(objects[oid], pose, cfg)[0], 4),
            "g_minus": round(g_minus_with_grad(objects[oid], pose, cfg)[0], 4),
        }
        for oid in sorted(objects)
    ]
    ids = sorted(objects)
    pair_margins = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            hl = h_left_with_grad(objects[a], objects[b], pose)[0]
            hf = h_front_with_grad(objects[a], objects[b], pose)[0]
            pair_margins.append(
                {
                    "pair": [a, b],
                    "both_visible": (a in view.visible and b in view.visible),
                    "h_left": round(hl, 4),
                    "left_rel": f"{a} left_of {b}" if hl < 0 else f"{b} left_of {a}",
                    "h_front": round(hf, 4),
                    "front_rel": f"{a} in_front_of {b}" if hf > 0 else f"{b} in_front_of {a}",
                }
            )
    return {
        "pose": [round(pose.x, 4), round(pose.y, 4), round(math.degrees(pose.theta), 2)],
        "view_key": vkey,
        "current_node_id": node_id,
        "current_letter": letter,
        "visible": sorted(view.visible),
        "left_order": list(view.left_order()),
        "front_order": list(view.front_order()),
        "detections": [d.to_dict() for d in dets],
        "visibility_margins": vis_margins,
        "pair_margins": pair_margins,
    }


def find_witness_pose(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    bounds: tuple[float, float, float, float],
    target_view: View,
    theta_rad: float,
    catalog: Mapping[str, Any],
) -> Pose2D:
    """Locate an interior witness Pose2D strictly observing target_view."""
    sl = compute_theta_slice(objects, cfg, theta_rad, bounds=bounds, nx=84, ny=84, catalog=catalog)
    t_key = format_view_key(tuple(sorted(target_view.visible)), tuple((r.kind, r.a, r.b) for r in target_view.relations))
    for st in sl["states"]:
        if st["view_key"] == t_key:
            p = Pose2D(float(st["centroid"][0]), float(st["centroid"][1]), theta_rad)
            if observe_at_pose(objects, p, cfg)[0] == target_view:
                return p
    xs = np.linspace(bounds[0] + 0.4, bounds[1] - 0.4, 15)
    ys = np.linspace(bounds[2] + 0.4, bounds[3] - 0.4, 15)
    for y in ys:
        for x in xs:
            fib = compute_s1_fiber(objects, float(x), float(y), cfg)
            for sec in fib["sectors"]:
                if sec["view_key"] == t_key:
                    p = Pose2D(float(x), float(y), math.radians(float(sec["mid_deg"])))
                    if observe_at_pose(objects, p, cfg)[0] == target_view:
                        return p
    return Pose2D(0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]), theta_rad)


__all__ = [
    "NPValGrad",
    "compute_barrier_grids",
    "compute_pose_signed_margins",
    "compute_s1_union_grid",
    "eval_barrier_field_np",
    "eval_barrier_field_s1_opt_np",
    "eval_exclusion_np",
    "eval_obstacle_terms_np",
    "eval_relation_wall_np",
    "eval_softmin_sat_np",
    "eval_visibility_walls_np",
    "find_witness_pose",
]
