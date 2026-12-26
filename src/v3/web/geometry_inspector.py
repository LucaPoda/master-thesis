"""Exact smooth SE(2) cell-area SDF, edge-boundary, gradient-field, and wall-overlay inspector."""

from __future__ import annotations

import base64
import math
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

from v3.graph import EdgeInfo, StateGraph
from v3.ports import Obstacle, OracleGeometryProvider
from v3.se2_cells import SE2CellModel, SignedTerm, obstacle_terms_from_geometry
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    NodeID,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    Relation,
    RoomBounds,
    View,
    Wall,
    wrap_angle,
)
from v3.walls import deduce_walls

IDRA_RED = "#C8102E"
VIS_BLUE = "#2E66B2"


def _compute_bounds(
    object_positions: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    room_bounds: Optional[RoomBounds],
) -> tuple[float, float, float, float]:
    if room_bounds is not None:
        return (
            float(room_bounds.min_x),
            float(room_bounds.max_x),
            float(room_bounds.min_y),
            float(room_bounds.max_y),
        )
    if not object_positions:
        r = sensor_config.r_max + 1.0
        return (-r, r, -r, r)
    xs = [p[0] for p in object_positions.values()]
    ys = [p[1] for p in object_positions.values()]
    pad = sensor_config.r_max + 0.5
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def _free_space_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    obstacles: Sequence[Obstacle],
    room_bounds: Optional[RoomBounds],
    robot_radius: float,
    square_box_clearance: bool,
) -> np.ndarray:
    """Exact signed distance (meters, positive inside free space)."""
    sdf = np.full(X.shape, 10.0, dtype=np.float64)
    if room_bounds is not None:
        sdf = np.minimum(sdf, X - (room_bounds.min_x + robot_radius))
        sdf = np.minimum(sdf, (room_bounds.max_x - robot_radius) - X)
        sdf = np.minimum(sdf, Y - (room_bounds.min_y + robot_radius))
        sdf = np.minimum(sdf, (room_bounds.max_y - robot_radius) - Y)
    for obs in obstacles:
        if isinstance(obs, ObstacleCircle):
            dist = np.hypot(X - obs.x, Y - obs.y)
            sdf = np.minimum(sdf, dist - (obs.radius + robot_radius))
        elif isinstance(obs, ObstacleBox):
            if square_box_clearance:
                d_out = np.maximum.reduce(
                    [obs.min_x - X, X - obs.max_x, obs.min_y - Y, Y - obs.max_y]
                )
                sdf = np.minimum(sdf, d_out - robot_radius)
            else:
                cx = np.clip(X, obs.min_x, obs.max_x)
                cy = np.clip(Y, obs.min_y, obs.max_y)
                dx = X - cx
                dy = Y - cy
                d_ext = np.hypot(dx, dy)
                d_in = np.minimum.reduce(
                    [X - obs.min_x, obs.max_x - X, Y - obs.min_y, obs.max_y - Y]
                )
                signed = np.where(d_ext > 1e-9, d_ext, -d_in)
                sdf = np.minimum(sdf, signed - robot_radius)
    return sdf


def _encode_sdf_u8(sdf: np.ndarray, span: float = 0.6) -> str:
    """Map continuous signed distance [-span, +span] linearly to uint8 [0, 255] (128 == 0.0)."""
    norm = np.clip(0.5 + 0.5 * (sdf / max(span, 1e-6)), 0.0, 1.0)
    return base64.b64encode(np.round(norm * 255.0).astype(np.uint8).tobytes()).decode("ascii")


def _softmin_stack(arrs: list[np.ndarray], beta: float = 8.0) -> np.ndarray:
    """Vectorized numerically stable soft-min over a list of 2D arrays."""
    if not arrs:
        return np.zeros((1, 1), dtype=np.float64)
    stacked = np.stack(arrs, axis=0)
    lo = np.min(stacked, axis=0)
    s = np.sum(np.exp(-beta * (stacked - lo)), axis=0)
    return lo - np.log(s) / beta


def _softmax_stack(arrs: list[np.ndarray], beta: float = 14.0) -> np.ndarray:
    stacked = np.stack(arrs, axis=0)
    hi = np.max(stacked, axis=0)
    s = np.sum(np.exp(beta * (stacked - hi)), axis=0)
    return hi + np.log(s) / beta


def compute_node_area(
    view: View,
    object_positions: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    obstacles: Sequence[Obstacle] = (),
    room_bounds: Optional[RoomBounds] = None,
    theta_deg: float = 0.0,
    mode: str = "both",
    nx: int = 160,
    ny: int = 160,
    n_theta: int = 72,
    robot_radius: float = 0.30,
    square_box_clearance: bool = False,
    occlusion_fn: Optional[Callable[[float, float, str], bool]] = None,
    beta: float = 8.0,
    beta_excl: float = 14.0,
) -> dict[str, Any]:
    """Compute smooth anti-aliased 2D slice SDF, Palopoli Phi_beta inner SDF, and S^1-union.

    Arrays are row-major uint8 base64 with `y_order="asc"` (row 0 corresponds to min_y).
    """
    min_x, max_x, min_y, max_y = _compute_bounds(object_positions, sensor_config, room_bounds)
    xs = np.linspace(min_x, max_x, nx, dtype=np.float64)
    ys = np.linspace(min_y, max_y, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    dx_grid = (max_x - min_x) / max(nx - 1, 1)
    dy_grid = (max_y - min_y) / max(ny - 1, 1)
    cell_area = dx_grid * dy_grid
    px_step = math.hypot(dx_grid, dy_grid)

    free_sdf = _free_space_sdf(X, Y, obstacles, room_bounds, robot_radius, square_box_clearance)
    free = free_sdf >= 0.0

    r_min = float(sensor_config.r_min)
    r_max = float(sensor_config.r_max)
    alpha = float(sensor_config.alpha)
    sin_a = math.sin(alpha)
    cos_a = math.cos(alpha)
    use_lin_cone = alpha < (math.pi / 2.0 - 1e-9)

    obj_ids = sorted(object_positions.keys())
    vis_ids = sorted(oid for oid in view.visible if oid in object_positions)
    non_vis_ids = [oid for oid in obj_ids if oid not in view.visible]

    dx_map: dict[str, np.ndarray] = {}
    dy_map: dict[str, np.ndarray] = {}
    rho_map: dict[str, np.ndarray] = {}
    phi_map: dict[str, np.ndarray] = {}
    in_range_map: dict[str, np.ndarray] = {}

    base_ok = free.copy()
    base_sdf = free_sdf.copy()
    rel_terms_list: list[np.ndarray] = []

    for oid in obj_ids:
        ox, oy = object_positions[oid]
        dx = ox - X
        dy = oy - Y
        rho = np.hypot(dx, dy)
        phi = np.arctan2(dy, dx)
        dx_map[oid] = dx
        dy_map[oid] = dy
        rho_map[oid] = rho
        phi_map[oid] = phi
        ir = (rho >= r_min) & (rho <= r_max)
        in_range_map[oid] = ir
        if oid in view.visible:
            base_ok &= ir
            base_sdf = np.minimum(base_sdf, r_max - rho)
            base_sdf = np.minimum(base_sdf, rho - r_min)

    if len(vis_ids) != len(view.visible):
        base_ok[:] = False
        base_sdf[:] = -1.0

    for i, a in enumerate(vis_ids):
        pa = object_positions[a]
        da2 = (X - pa[0]) ** 2 + (Y - pa[1]) ** 2
        for b in vis_ids[i + 1 :]:
            pb = object_positions[b]
            db2 = (X - pb[0]) ** 2 + (Y - pb[1]) ** 2
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            norm_ab = max(math.hypot(ux, uy), 1e-9)
            h_left = (ux * (Y - pa[1]) - uy * (X - pa[0])) / norm_ab
            h_front = (db2 - da2) / (2.0 * norm_ab)
            g_l = -h_left if view.has_relation(LEFT_OF, a, b) else h_left
            g_f = h_front if view.has_relation(IN_FRONT_OF, a, b) else -h_front
            base_ok &= (g_l > 0.0) & (g_f > 0.0)
            base_sdf = np.minimum(base_sdf, np.minimum(g_l, g_f))
            rel_terms_list.extend([g_l, g_f])

    # Optional 3D occlusion evaluated strictly on surviving candidate pixels
    if occlusion_fn is not None and np.any(base_ok):
        cand_y, cand_x = np.nonzero(base_ok)
        for iy, ix in zip(cand_y.tolist(), cand_x.tolist()):
            qx, qy = float(X[iy, ix]), float(Y[iy, ix])
            for oid in vis_ids:
                if occlusion_fn(qx, qy, oid):
                    base_ok[iy, ix] = False
                    base_sdf[iy, ix] = min(base_sdf[iy, ix], -0.05)
                    break

    non_vis_unoccluded: dict[str, np.ndarray] = {}
    if occlusion_fn is not None and np.any(base_ok) and non_vis_ids:
        cand_y, cand_x = np.nonzero(base_ok)
        for oid in non_vis_ids:
            ir = in_range_map[oid]
            unocc = ir.copy()
            for iy, ix in zip(cand_y.tolist(), cand_x.tolist()):
                if not ir[iy, ix]:
                    continue
                if occlusion_fn(float(X[iy, ix]), float(Y[iy, ix]), oid):
                    unocc[iy, ix] = False
            non_vis_unoccluded[oid] = unocc
    else:
        for oid in non_vis_ids:
            non_vis_unoccluded[oid] = in_range_map[oid]

    def _eval_slice_sdf(theta_rad: float) -> tuple[np.ndarray, np.ndarray]:
        ct = math.cos(theta_rad)
        st = math.sin(theta_rad)
        hard_sdf = free_sdf.copy()
        soft_terms: list[np.ndarray] = [free_sdf] + rel_terms_list
        if len(vis_ids) != len(view.visible):
            neg = np.full(X.shape, -1.0, dtype=np.float64)
            return (neg, neg)

        for oid in vis_ids:
            rho = rho_map[oid]
            dx, dy = dx_map[oid], dy_map[oid]
            xb = ct * dx + st * dy
            yb = -st * dx + ct * dy
            g_max = r_max - rho
            g_min = rho - r_min
            hard_sdf = np.minimum(hard_sdf, np.minimum(g_max, g_min))
            soft_terms.extend([g_max, g_min])
            if alpha < math.pi - 1e-6:
                if use_lin_cone:
                    gp = xb * sin_a - yb * cos_a
                    gm = xb * sin_a + yb * cos_a
                else:
                    b_ang = np.arctan2(yb, xb)
                    gp = rho * np.sin(alpha - b_ang)
                    gm = rho * np.sin(alpha + b_ang)
                hard_sdf = np.minimum(hard_sdf, np.minimum(gp, gm))
                soft_terms.extend([gp, gm])

        shift_4 = math.log(4.0) / beta_excl
        for oid in non_vis_ids:
            rho = rho_map[oid]
            dx, dy = dx_map[oid], dy_map[oid]
            xb = ct * dx + st * dy
            yb = -st * dx + ct * dy
            g_max = r_max - rho
            g_min = rho - r_min
            if alpha < math.pi - 1e-6:
                if use_lin_cone:
                    gp = xb * sin_a - yb * cos_a
                    gm = xb * sin_a + yb * cos_a
                else:
                    b_ang = np.arctan2(yb, xb)
                    gp = rho * np.sin(alpha - b_ang)
                    gm = rho * np.sin(alpha + b_ang)
                neg_list = [-g_max, -g_min, -gp, -gm]
                e_hard = np.maximum.reduce(neg_list)
                e_soft = _softmax_stack(neg_list, beta=beta_excl) - shift_4
            else:
                neg_list = [-g_max, -g_min]
                e_hard = np.maximum.reduce(neg_list)
                e_soft = _softmax_stack(neg_list, beta=beta_excl) - (math.log(2.0) / beta_excl)

            if occlusion_fn is not None:
                # Occluded pixels automatically satisfy exclusion
                occ_mask = in_range_map[oid] & (~non_vis_unoccluded[oid])
                e_hard = np.where(occ_mask, np.maximum(e_hard, 0.5), e_hard)
                e_soft = np.where(occ_mask, np.maximum(e_soft, 0.5), e_soft)

            hard_sdf = np.minimum(hard_sdf, e_hard)
            soft_terms.append(e_soft)

        for r_t in rel_terms_list:
            hard_sdf = np.minimum(hard_sdf, r_t)

        # Keep exact hard_sdf zero where occlusion blocked a visible object
        if occlusion_fn is not None:
            hard_sdf = np.where(base_ok, hard_sdf, np.minimum(hard_sdf, -0.05))
        phi_beta = _softmin_stack(soft_terms, beta=beta)
        return (hard_sdf, phi_beta)

    def _eval_slice_on_indices(theta_rad: float, cy: np.ndarray, cx: np.ndarray) -> np.ndarray:
        ok = np.ones(cy.size, dtype=bool)
        if cy.size == 0:
            return ok
        ct = math.cos(theta_rad)
        st = math.sin(theta_rad)
        ca = math.cos(alpha)
        for oid in vis_ids:
            phi = phi_map[oid][cy, cx]
            ok &= (np.cos(phi) * ct + np.sin(phi) * st) >= ca - 1e-12
            if not np.any(ok):
                return ok
        for oid in non_vis_ids:
            need_out = non_vis_unoccluded[oid][cy, cx]
            if not np.any(need_out):
                continue
            phi = phi_map[oid][cy, cx]
            in_cone = (np.cos(phi) * ct + np.sin(phi) * st) >= ca - 1e-12
            ok &= ~(need_out & in_cone)
            if not np.any(ok):
                return ok
        return ok

    slice_b64 = ""
    sdf_slice_b64 = ""
    sdf_beta_b64 = ""
    slice_area = 0.0
    if mode in ("slice", "both"):
        hard_sdf, phi_beta = _eval_slice_sdf(math.radians(float(theta_deg)))
        # Anti-aliased subpixel alpha mask (smooth continuous edges, zero pixelation!)
        aa = np.clip(0.5 + hard_sdf / max(1.1 * px_step, 1e-4), 0.0, 1.0)
        slice_mask = np.round(aa * 255.0).astype(np.uint8)
        slice_b64 = base64.b64encode(slice_mask.tobytes()).decode("ascii")
        sdf_slice_b64 = _encode_sdf_u8(hard_sdf, span=0.6)
        sdf_beta_b64 = _encode_sdf_u8(phi_beta, span=0.6)
        slice_area = float(np.count_nonzero(hard_sdf >= 0.0) * cell_area)

    s1_count = np.zeros((ny, nx), dtype=np.int32)
    valid_thetas_deg: list[float] = []
    if mode in ("s1_union", "both"):
        cand_y, cand_x = np.nonzero(base_ok)
        thetas = np.linspace(-math.pi, math.pi, n_theta, endpoint=False)
        for th_rad in thetas.tolist():
            hits = _eval_slice_on_indices(th_rad, cand_y, cand_x)
            if np.any(hits):
                s1_count[cand_y[hits], cand_x[hits]] += 1
                valid_thetas_deg.append(round(math.degrees(th_rad), 1))

    s1_b64 = ""
    sdf_s1_b64 = ""
    if mode in ("s1_union", "both"):
        s1_inside = s1_count > 0
        if np.any(s1_inside) and np.any(~s1_inside):
            dist_in = ndi.distance_transform_edt(s1_inside, sampling=(dy_grid, dx_grid))
            dist_out = ndi.distance_transform_edt(~s1_inside, sampling=(dy_grid, dx_grid))
            s1_sdf = np.where(s1_inside, dist_in, -dist_out)
        elif np.all(s1_inside):
            s1_sdf = np.full((ny, nx), 1.0, dtype=np.float64)
        else:
            s1_sdf = np.full((ny, nx), -1.0, dtype=np.float64)
        sdf_s1_b64 = _encode_sdf_u8(s1_sdf, span=0.6)
        aa_s1 = np.clip(0.5 + s1_sdf / max(1.1 * px_step, 1e-4), 0.0, 1.0)
        dens = 0.72 + 0.28 * (s1_count / max(n_theta, 1))
        s1_u8 = np.round(255.0 * aa_s1 * np.where(s1_inside, dens, 1.0)).astype(np.uint8)
        s1_b64 = base64.b64encode(s1_u8.tobytes()).decode("ascii")
    s1_area = float(np.count_nonzero(s1_count) * cell_area)

    return {
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "nx": int(nx),
        "ny": int(ny),
        "n_theta": int(n_theta),
        "y_order": "asc",
        "theta_deg": float(theta_deg),
        "mode": mode,
        "slice_b64": slice_b64,
        "sdf_slice_b64": sdf_slice_b64,
        "sdf_beta_b64": sdf_beta_b64,
        "sdf_s1_b64": sdf_s1_b64,
        "s1_b64": s1_b64,
        "slice_area_m2": round(slice_area, 3),
        "s1_area_m2": round(s1_area, 3),
        "valid_thetas_deg": valid_thetas_deg,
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


def _clip_line_to_rect(
    p0: tuple[float, float],
    direction: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    iv = _clip_line_to_rect_interval(p0, direction, bounds)
    if iv is None:
        return None
    x0, y0 = p0
    dx, dy = direction
    return ((x0 + iv[0] * dx, y0 + iv[0] * dy), (x0 + iv[1] * dx, y0 + iv[1] * dy))


def _clip_line_to_disk_interval(
    p0: tuple[float, float],
    direction: tuple[float, float],
    center: tuple[float, float],
    r: float,
) -> Optional[tuple[float, float]]:
    """Exact interval [t_lo, t_hi] where p0 + t*direction (unit) lies inside D(center, r)."""
    fx = p0[0] - center[0]
    fy = p0[1] - center[1]
    dx, dy = direction
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    if disc <= 1e-12:
        return None
    sq = math.sqrt(disc)
    return (0.5 * (-b - sq), 0.5 * (-b + sq))


def compute_edge_boundary(
    u: NodeID,
    v: NodeID,
    zu: View,
    zv: View,
    edge_info: Optional[EdgeInfo],
    object_positions: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    room_bounds: Optional[RoomBounds],
    crossings: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    bounds = _compute_bounds(object_positions, sensor_config, room_bounds)
    ded = deduce_walls(zu, zv, "trans", sign=0)
    walls_set = set(edge_info.walls) if edge_info is not None else set()
    for w in ded.walls:
        walls_set.add(w)
    walls_sorted = sorted(walls_set)

    lines: list[dict[str, Any]] = []
    circles: list[dict[str, Any]] = []
    rays: list[dict[str, Any]] = []
    crossing_markers: list[dict[str, Any]] = []

    for w in walls_sorted:
        if w.kind == LEFT_OF and w.a in object_positions and w.b in object_positions:
            pa, pb = object_positions[w.a], object_positions[w.b]
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            norm_ab = math.hypot(ux, uy)
            if norm_ab < 1e-9:
                continue
            ux, uy = ux / norm_ab, uy / norm_ab
            seg = _clip_line_to_rect(pa, (ux, uy), bounds)
            if seg is not None:
                mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
                nx, ny = -uy, ux
                if not zu.has_relation(LEFT_OF, w.a, w.b):
                    nx, ny = -nx, -ny
                lines.append(
                    {
                        "wall": [w.kind, w.a, w.b],
                        "label": f"Sinistra/Destra ({w.a.replace('OBJ_', '')},{w.b.replace('OBJ_', '')}) [h_L=0]",
                        "color": IDRA_RED,
                        "dashed": False,
                        "p1": [round(seg[0][0], 4), round(seg[0][1], 4)],
                        "p2": [round(seg[1][0], 4), round(seg[1][1], 4)],
                        "midpoint": [round(mx, 4), round(my, 4)],
                        "normal": [round(nx, 4), round(ny, 4)],
                    }
                )
        elif w.kind == IN_FRONT_OF and w.a in object_positions and w.b in object_positions:
            pa, pb = object_positions[w.a], object_positions[w.b]
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            norm_ab = math.hypot(ux, uy)
            if norm_ab < 1e-9:
                continue
            ux, uy = ux / norm_ab, uy / norm_ab
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            seg = _clip_line_to_rect((mx, my), (-uy, ux), bounds)
            if seg is not None:
                nx, ny = ux, uy
                if zu.has_relation(IN_FRONT_OF, w.a, w.b):
                    nx, ny = -nx, -ny
                lines.append(
                    {
                        "wall": [w.kind, w.a, w.b],
                        "label": f"Davanti/Dietro ({w.a.replace('OBJ_', '')},{w.b.replace('OBJ_', '')}) [h_F=0]",
                        "color": IDRA_RED,
                        "dashed": True,
                        "p1": [round(seg[0][0], 4), round(seg[0][1], 4)],
                        "p2": [round(seg[1][0], 4), round(seg[1][1], 4)],
                        "midpoint": [round(mx, 4), round(my, 4)],
                        "normal": [round(nx, 4), round(ny, 4)],
                    }
                )
        elif w.is_visibility and w.a in object_positions:
            ox, oy = object_positions[w.a]
            sa = w.a.replace("OBJ_", "")
            circles.append(
                {
                    "wall": [w.kind, w.a, w.b],
                    "label": f"Dist. min {sa} [g_min={sensor_config.r_min:.2f}m]",
                    "color": VIS_BLUE,
                    "dashed": True,
                    "center": [round(ox, 4), round(oy, 4)],
                    "radius": round(float(sensor_config.r_min), 4),
                    "object": w.a,
                }
            )
            circles.append(
                {
                    "wall": [w.kind, w.a, w.b],
                    "label": f"Dist. max {sa} [g_max={sensor_config.r_max:.2f}m]",
                    "color": VIS_BLUE,
                    "dashed": False,
                    "center": [round(ox, 4), round(oy, 4)],
                    "radius": round(float(sensor_config.r_max), 4),
                    "object": w.a,
                }
            )

    vis_obj_names = [w.a for w in walls_sorted if w.is_visibility and w.a in object_positions]
    for cr in crossings:
        pose = cr.get("pose")
        if not pose or len(pose) < 3:
            continue
        px, py, th = float(pose[0]), float(pose[1]), float(pose[2])
        kind = str(cr.get("kind", "trans"))
        crossing_markers.append(dict(cr))
        if vis_obj_names:
            for oid in vis_obj_names:
                ox, oy = object_positions[oid]
                bearing = math.atan2(oy - py, ox - px)
                ray_plus = wrap_angle(th + sensor_config.alpha)
                ray_minus = wrap_angle(th - sensor_config.alpha)
                err_plus = abs(wrap_angle(bearing - ray_plus))
                err_minus = abs(wrap_angle(bearing - ray_minus))
                if kind == "rot" or min(err_plus, err_minus) < math.radians(10.0):
                    ray_ang, side_lbl = (ray_plus, "+α") if err_plus <= err_minus else (ray_minus, "−α")
                    side_txt = "sin." if side_lbl == "+α" else "des."
                    so = oid.replace("OBJ_", "")
                    rlen = float(sensor_config.r_max)
                    rays.append(
                        {
                            "object": oid,
                            "label": f"Bordo {side_txt} cono {so} [g_{side_lbl}=0]",
                            "color": VIS_BLUE,
                            "origin": [round(px, 4), round(py, 4)],
                            "end": [round(px + rlen * math.cos(ray_ang), 4), round(py + rlen * math.sin(ray_ang), 4)],
                            "angle_rad": round(ray_ang, 4),
                            "kind": kind,
                        }
                    )

    return {
        "u": int(u),
        "v": int(v),
        "category": edge_info.category if edge_info is not None else ded.edge_category,
        "kinds": sorted(edge_info.kinds) if edge_info is not None else [],
        "traversals": int(edge_info.traversals) if edge_info is not None else 0,
        "walls": [[w.kind, w.a, w.b] for w in walls_sorted],
        "primitives": {"lines": lines, "circles": circles, "rays": rays, "crossings": crossing_markers},
    }


def compute_gradient_field(
    geometry: OracleGeometryProvider,
    src_view: View,
    dst_view: Optional[View],
    edge_walls: Sequence[Wall],
    pose_hint: Pose2D,
    theta_deg: float,
    stage: str = "auto",
    grid_n: int = 31,
    robot_radius: float = 0.30,
) -> dict[str, Any]:
    """Compute Palopoli's smooth gradient vector field: Centre (Phi_u) vs Open Gate (Phi_{u->v})."""
    sc = geometry.get_sensor_config()
    objects = dict(geometry.get_object_positions())
    bounds_obj = geometry.get_room_bounds()
    bounds = _compute_bounds(objects, sc, bounds_obj)
    cm = SE2CellModel(sc)

    resolved_stage = stage if stage in ("centre", "open_gate") else ("open_gate" if dst_view is not None else "centre")
    gate_wall_list: Optional[list[str]] = None
    gate_label = ""
    guard_labels: list[str] = []
    pre_pose_ser: Optional[list[float]] = None
    face_pose_ser: Optional[list[float]] = None
    post_pose_ser: Optional[list[float]] = None

    if resolved_stage == "open_gate" and dst_view is not None:
        prob = cm.build_face_problem(
            geometry=geometry,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=edge_walls,
            pose=pose_hint,
            robot_radius=robot_radius,
            safety_margin=0.08,
        )
        inv_gate = SignedTerm(
            label=f"-{prob.gate_term.label}",
            eval_fn=lambda p, gt=prob.gate_term: (
                -gt.eval_fn(p)[0],
                (-gt.eval_fn(p)[1][0], -gt.eval_fn(p)[1][1], -gt.eval_fn(p)[1][2]),
            ),
        )
        terms: tuple[SignedTerm, ...] = prob.face_cbf_terms + (inv_gate,)
        gw = prob.gate_wall
        gate_wall_list = [gw.kind, gw.a, gw.b]
        ga = gw.a.replace("OBJ_", "")
        gb = gw.b.replace("OBJ_", "")
        if gw.kind == LEFT_OF:
            gate_label = f"Apri porta: sinistra/destra {ga}–{gb} (−h_L)"
        elif gw.kind == IN_FRONT_OF:
            gate_label = f"Apri porta: davanti/dietro {ga}–{gb} (−h_F)"
        elif gw.kind == "rmax":
            gate_label = f"Apri porta: distanza max {ga} (−g_max)"
        elif gw.kind == "rmin":
            gate_label = f"Apri porta: distanza min {ga} (−g_min)"
        elif gw.kind == "cone_plus":
            gate_label = f"Apri porta: bordo sin. cono {ga} (−g_+)"
        elif gw.kind == "cone_minus":
            gate_label = f"Apri porta: bordo des. cono {ga} (−g_-)"
        else:
            gate_label = f"Apri porta: visibilità {ga} (−g)"
        guard_labels = [t.label for t in prob.face_cbf_terms[:8]]
        pre_pose_ser = [round(prob.pre_pose.x, 3), round(prob.pre_pose.y, 3), round(prob.pre_pose.theta, 3)]
        face_pose_ser = [round(prob.face_pose.x, 3), round(prob.face_pose.y, 3), round(prob.face_pose.theta, 3)]
        post_pose_ser = [round(prob.post_pose.x, 3), round(prob.post_pose.y, 3), round(prob.post_pose.theta, 3)]
    else:
        resolved_stage = "centre"
        cell_terms = tuple(cm.cell_terms(objects, src_view))
        obs_terms = tuple(obstacle_terms_from_geometry(geometry, robot_radius + 0.04))
        terms = cell_terms + obs_terms
        gate_label = "Centra nella cella u (∇Φ_u)"
        guard_labels = [t.label for t in cell_terms[:8]]

    th_rad = math.radians(float(theta_deg))
    min_x, max_x, min_y, max_y = bounds
    xs = np.linspace(min_x + 0.35, max_x - 0.35, grid_n)
    ys = np.linspace(min_y + 0.35, max_y - 0.35, grid_n)

    arrows: list[dict[str, Any]] = []
    for y in ys.tolist():
        for x in xs.tolist():
            p = Pose2D(float(x), float(y), th_rad)
            phi, grad = cm.terms_potential_with_grad(terms, p, saturated=True)
            gnorm = math.hypot(grad[0], grad[1])
            if gnorm < 1e-4:
                continue
            arrows.append(
                {
                    "x": round(float(x), 3),
                    "y": round(float(y), 3),
                    "gx": round(float(grad[0]), 4),
                    "gy": round(float(grad[1]), 4),
                    "gth": round(float(grad[2]), 4),
                    "phi": round(float(phi), 3),
                    "inside": bool(phi >= -0.02),
                }
            )

    return {
        "stage": resolved_stage,
        "theta_deg": round(float(theta_deg), 1),
        "grid_n": int(grid_n),
        "gate_wall": gate_wall_list,
        "gate_label": gate_label,
        "guard_labels": guard_labels,
        "pre_pose": pre_pose_ser,
        "face_pose": face_pose_ser,
        "post_pose": post_pose_ser,
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "arrows": arrows,
    }


def compute_all_walls_overlay(
    object_positions: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    room_bounds: Optional[RoomBounds],
    pose: Pose2D,
) -> dict[str, Any]:
    """Compute all room-clipped analytic visibility & relation walls with Palopoli formula labels."""
    bounds = _compute_bounds(object_positions, sensor_config, room_bounds)
    ids = sorted(object_positions.keys())
    circles: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    cone_rays: list[dict[str, Any]] = []

    for idx, oid in enumerate(ids):
        ox, oy = object_positions[oid]
        short = oid.replace("OBJ_", "")
        lbl_ang = round(0.45 + 0.58 * idx, 3)
        circles.append(
            {
                "kind": "rmax",
                "objects": [oid],
                "label": f"Max({short}) [g_max=0]",
                "label_angle": lbl_ang,
                "center": [round(ox, 3), round(oy, 3)],
                "radius": round(sensor_config.r_max, 3),
                "dashed": False,
                "color": VIS_BLUE,
            }
        )
        circles.append(
            {
                "kind": "rmin",
                "objects": [oid],
                "label": f"Min({short}) [g_min=0]",
                "label_angle": round(lbl_ang + 0.35, 3),
                "center": [round(ox, 3), round(oy, 3)],
                "radius": round(sensor_config.r_min, 3),
                "dashed": True,
                "color": VIS_BLUE,
            }
        )

    # Active cone boundary walls g_+ = 0 and g_- = 0 from current robot pose
    if sensor_config.alpha < math.pi - 1e-6:
        for side_lbl, ang in (
            ("Cono sin. [g_+=0]", pose.theta + sensor_config.alpha),
            ("Cono des. [g_-=0]", pose.theta - sensor_config.alpha),
        ):
            cone_rays.append(
                {
                    "label": side_lbl,
                    "origin": [round(pose.x, 3), round(pose.y, 3)],
                    "end": [
                        round(pose.x + sensor_config.r_max * math.cos(ang), 3),
                        round(pose.y + sensor_config.r_max * math.sin(ang), 3),
                    ],
                }
            )

    def _clip_pair_line(
        p0: tuple[float, float],
        direction: tuple[float, float],
        pa: tuple[float, float],
        pb: tuple[float, float],
    ) -> Optional[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
        tb = _clip_line_to_rect_interval(p0, direction, bounds)
        ta = _clip_line_to_disk_interval(p0, direction, pa, sensor_config.r_max)
        tc = _clip_line_to_disk_interval(p0, direction, pb, sensor_config.r_max)
        if tb is None or ta is None or tc is None:
            return None
        lo = max(tb[0], ta[0], tc[0])
        hi = min(tb[1], ta[1], tc[1])
        if hi - lo <= 1e-3:
            return None
        p1 = (p0[0] + lo * direction[0], p0[1] + lo * direction[1])
        p2 = (p0[0] + hi * direction[0], p0[1] + hi * direction[1])
        t_lbl = lo + 0.78 * (hi - lo)
        lbl_pos = (p0[0] + t_lbl * direction[0], p0[1] + t_lbl * direction[1])
        return (p1, p2, lbl_pos)

    # Relation walls clipped strictly to co-visibility lens D(pa, r_max) ∩ D(pb, r_max)
    max_pair_d = 2.0 * sensor_config.r_max
    for i, a in enumerate(ids):
        pa = object_positions[a]
        sa = a.replace("OBJ_", "")
        for b in ids[i + 1 :]:
            pb = object_positions[b]
            sb = b.replace("OBJ_", "")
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
                        "objects": [a, b],
                        "label": f"Sin/Des({sa},{sb}) [h_L=0]",
                        "label_pos": [round(lp[0], 3), round(lp[1], 3)],
                        "p1": [round(p1[0], 3), round(p1[1], 3)],
                        "p2": [round(p2[0], 3), round(p2[1], 3)],
                        "midpoint": [round(mx, 3), round(my, 3)],
                        "dashed": False,
                        "color": IDRA_RED,
                    }
                )
            seg_f = _clip_pair_line((mx, my), (-uy, ux), pa, pb)
            if seg_f is not None:
                p1, p2, lp = seg_f
                lines.append(
                    {
                        "kind": IN_FRONT_OF,
                        "objects": [a, b],
                        "label": f"Dav/Die({sa},{sb}) [h_F=0]",
                        "label_pos": [round(lp[0], 3), round(lp[1], 3)],
                        "p1": [round(p1[0], 3), round(p1[1], 3)],
                        "p2": [round(p2[0], 3), round(p2[1], 3)],
                        "midpoint": [round(mx, 3), round(my, 3)],
                        "dashed": True,
                        "color": IDRA_RED,
                    }
                )

    return {"circles": circles, "lines": lines, "cone_rays": cone_rays}


def _short_relations_str(view: View) -> str:
    if not view.relations:
        return ""
    parts: list[str] = []
    for r in sorted(view.relations, key=lambda rr: (rr.kind, rr.a, rr.b)):
        sa = r.a.replace("OBJ_", "")
        sb = r.b.replace("OBJ_", "")
        parts.append(
            f"{sa} a sin. di {sb} ({sa}<L {sb})"
            if r.kind == LEFT_OF
            else f"{sa} davanti a {sb} ({sa}<F {sb})"
        )
    return ", ".join(parts)


def compute_theta_slice_partition(
    graph: StateGraph,
    object_positions: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    obstacles: Sequence[Obstacle] = (),
    room_bounds: Optional[RoomBounds] = None,
    theta_deg: float = 0.0,
    nx: int = 320,
    ny: int = 320,
    robot_radius: float = 0.30,
    square_box_clearance: bool = False,
    occlusion_fn: Optional[Callable[[float, float, str], bool]] = None,
    include_boundary: bool = False,
) -> dict[str, Any]:
    """Vectorized multi-state SE(2) tessellation at fixed heading theta_deg over a complete graph.

    Encodes `label_grid_b64` as little-endian uint16 (row-major, y_order="asc"):
      0 = obstacle / out of bounds / unmapped, 1..K = index into `states` list.
    """
    min_x, max_x, min_y, max_y = _compute_bounds(object_positions, sensor_config, room_bounds)
    xs = np.linspace(min_x, max_x, nx, dtype=np.float64)
    ys = np.linspace(min_y, max_y, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    dx_grid = (max_x - min_x) / max(nx - 1, 1)
    dy_grid = (max_y - min_y) / max(ny - 1, 1)
    cell_area = dx_grid * dy_grid

    free = _free_space_sdf(X, Y, obstacles, room_bounds, robot_radius, square_box_clearance) >= 0.0

    r_min = float(sensor_config.r_min)
    r_max = float(sensor_config.r_max)
    cos_a = math.cos(float(sensor_config.alpha))
    th_rad = math.radians(float(theta_deg))
    ct = math.cos(th_rad)
    st = math.sin(th_rad)

    obj_ids = sorted(object_positions.keys())
    n_objs = len(obj_ids)
    vis_mask = np.zeros((ny, nx), dtype=np.int32)

    for idx, oid in enumerate(obj_ids):
        ox, oy = object_positions[oid]
        dx = ox - X
        dy = oy - Y
        rho = np.hypot(dx, dy)
        in_range = free & (rho >= r_min) & (rho <= r_max)
        if sensor_config.alpha < math.pi - 1e-6:
            dot = (dx * ct + dy * st) / np.maximum(rho, 1e-12)
            in_fov = in_range & (dot >= cos_a - 1e-12)
        else:
            in_fov = in_range
        if occlusion_fn is not None and np.any(in_fov):
            cy, cx = np.nonzero(in_fov)
            for iy, ix in zip(cy.tolist(), cx.tolist()):
                if occlusion_fn(float(X[iy, ix]), float(Y[iy, ix]), oid):
                    in_fov[iy, ix] = False
        vis_mask |= (in_fov.astype(np.int32) << idx)

    view_to_node: dict[View, int] = {graph.view_of(nid): int(nid) for nid in graph.node_ids()}
    node_grid = np.full((ny, nx), -1, dtype=np.int32)

    if np.any(free):
        unique_vms = np.unique(vis_mask[free])
    else:
        unique_vms = np.empty((0,), dtype=np.int32)

    for vm_val in unique_vms.tolist():
        vm_int = int(vm_val)
        mask_vm = free & (vis_mask == vm_int)
        vis_objs = [obj_ids[i] for i in range(n_objs) if (vm_int >> i) & 1]
        if len(vis_objs) <= 1:
            v = View(frozenset(vis_objs), frozenset())
            node_grid[mask_vm] = view_to_node.get(v, -1)
            continue

        py, px = np.nonzero(mask_vm)
        if py.size == 0:
            continue
        qx = X[py, px]
        qy = Y[py, px]

        pairs: list[tuple[str, str]] = []
        cols: list[np.ndarray] = []
        d2_cache: dict[str, np.ndarray] = {}
        for oid in vis_objs:
            ox, oy = object_positions[oid]
            d2_cache[oid] = (qx - ox) ** 2 + (qy - oy) ** 2

        for i, a in enumerate(vis_objs):
            pa = object_positions[a]
            da2 = d2_cache[a]
            for b in vis_objs[i + 1 :]:
                pb = object_positions[b]
                db2 = d2_cache[b]
                ux, uy = pb[0] - pa[0], pb[1] - pa[1]
                # h_left < 0 iff a <L b (positive sign of norm_ab irrelevant)
                is_left = (ux * (qy - pa[1]) - uy * (qx - pa[0])) < 0.0
                is_front = db2 > da2
                pairs.append((a, b))
                cols.append(is_left)
                cols.append(is_front)

        bits = np.stack(cols, axis=1).astype(np.uint8)
        packed = np.packbits(bits, axis=1)
        uniq_rows, first_idx, inv = np.unique(packed, axis=0, return_index=True, return_inverse=True)

        fset_vis = frozenset(vis_objs)
        row_nids = np.full(uniq_rows.shape[0], -1, dtype=np.int32)
        for u_i, f_i in enumerate(first_idx.tolist()):
            rels: list[Relation] = []
            for p_i, (a, b) in enumerate(pairs):
                if bits[f_i, 2 * p_i]:
                    rels.append(Relation(LEFT_OF, a, b))
                else:
                    rels.append(Relation(LEFT_OF, b, a))
                if bits[f_i, 2 * p_i + 1]:
                    rels.append(Relation(IN_FRONT_OF, a, b))
                else:
                    rels.append(Relation(IN_FRONT_OF, b, a))
            v = View(fset_vis, frozenset(rels))
            row_nids[u_i] = view_to_node.get(v, -1)

        node_grid[py, px] = row_nids[inv]

    present_nids = [int(n) for n in np.unique(node_grid).tolist() if n >= 0]
    label_grid = np.zeros((ny, nx), dtype=np.uint16)
    states: list[dict[str, Any]] = []

    for label_idx, nid in enumerate(present_nids, start=1):
        m = node_grid == nid
        cnt = int(np.count_nonzero(m))
        if cnt == 0:
            continue
        label_grid[m] = np.uint16(label_idx)
        ys_m, xs_m = np.nonzero(m)
        mean_x = float(np.mean(xs[xs_m]))
        mean_y = float(np.mean(ys[ys_m]))
        ix_c = int(np.clip(round((mean_x - min_x) / max(dx_grid, 1e-9)), 0, nx - 1))
        iy_c = int(np.clip(round((mean_y - min_y) / max(dy_grid, 1e-9)), 0, ny - 1))
        if m[iy_c, ix_c]:
            cx, cy = mean_x, mean_y
        else:
            # Visual pole of inaccessibility inside non-convex cell
            edt = ndi.distance_transform_edt(m)
            best_flat = int(np.argmax(edt))
            by, bx = divmod(best_flat, nx)
            cx, cy = float(xs[bx]), float(ys[by])

        v = graph.view_of(NodeID(nid))
        states.append(
            {
                "id": nid,
                "label_idx": label_idx,
                "letter": graph.node_letter(NodeID(nid)),
                "level": len(v.visible),
                "visible": sorted(v.visible),
                "relations_short": _short_relations_str(v),
                "area_m2": round(cnt * cell_area, 3),
                "centroid": [round(cx, 3), round(cy, 3)],
            }
        )

    boundary_b64 = ""
    if include_boundary:
        boundary = np.zeros((ny, nx), dtype=np.uint8)
        if ny > 1:
            diff_v = label_grid[1:, :] != label_grid[:-1, :]
            boundary[1:, :] |= diff_v.astype(np.uint8) * 255
            boundary[:-1, :] |= diff_v.astype(np.uint8) * 255
        if nx > 1:
            diff_h = label_grid[:, 1:] != label_grid[:, :-1]
            boundary[:, 1:] |= diff_h.astype(np.uint8) * 255
            boundary[:, :-1] |= diff_h.astype(np.uint8) * 255
        boundary_b64 = base64.b64encode(boundary.tobytes()).decode("ascii")

    return {
        "nx": int(nx),
        "ny": int(ny),
        "y_order": "asc",
        "theta_deg": round(float(theta_deg), 1),
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "states": states,
        "label_grid_b64": base64.b64encode(label_grid.astype("<u2").tobytes()).decode("ascii"),
        "boundary_b64": boundary_b64,
    }
