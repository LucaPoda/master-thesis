"""Unified 2D scenario presets and procedural generator driven by config/v3_scenarios.yaml."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from v3.config import load_v3_config
from v3.types import ConeSensorConfig, ObstacleCircle, Pose2D, RoomBounds

_LABELS = "ABCDEFGHIJ"


def _max_dist_to_nearest_object(
    world: dict[str, tuple[float, float]],
    bounds: RoomBounds,
    robot_radius: float,
    grid_n: int = 9,
) -> float:
    """Return max distance from any reachable point (inset corners + grid) to its nearest object."""
    if not world:
        return 0.0
    ix0 = bounds.min_x + robot_radius
    ix1 = bounds.max_x - robot_radius
    iy0 = bounds.min_y + robot_radius
    iy1 = bounds.max_y - robot_radius
    if ix1 < ix0:
        ix0 = ix1 = 0.5 * (bounds.min_x + bounds.max_x)
    if iy1 < iy0:
        iy0 = iy1 = 0.5 * (bounds.min_y + bounds.max_y)
    pts = list(world.values())
    max_d = 0.0
    for i in range(grid_n):
        fx = i / max(1, grid_n - 1)
        qx = ix0 + fx * (ix1 - ix0)
        for j in range(grid_n):
            fy = j / max(1, grid_n - 1)
            qy = iy0 + fy * (iy1 - iy0)
            d_near = min(math.hypot(qx - ox, qy - oy) for ox, oy in pts)
            if d_near > max_d:
                max_d = d_near
    return max_d


def _fit_room_bounds(
    world: dict[str, tuple[float, float]],
    start_pose: Pose2D,
    sc: ConeSensorConfig,
    robot_radius: float,
    extra_margin: Optional[float] = None,
) -> RoomBounds:
    """Fit lab-scale room bounds around objects so >=1 object is visible within r_max at 360°."""
    cfg_sc = load_v3_config().scenarios
    if extra_margin is not None:
        wall_margin = max(1.8, float(sc.r_max) * float(cfg_sc.wall_margin_frac) + float(extra_margin) - 0.5)
    else:
        wall_margin = max(1.8, float(cfg_sc.wall_margin_frac) * float(sc.r_max))
    start_margin = robot_radius + float(cfg_sc.start_margin)
    xs = [p[0] for p in world.values()]
    ys = [p[1] for p in world.values()]
    min_x = min([px - wall_margin for px in xs] + [start_pose.x - start_margin])
    max_x = max([px + wall_margin for px in xs] + [start_pose.x + start_margin])
    min_y = min([py - wall_margin for py in ys] + [start_pose.y - start_margin])
    max_y = max([py + wall_margin for py in ys] + [start_pose.y + start_margin])
    bounds = RoomBounds(
        min_x=math.floor(min_x * 2.0) / 2.0,
        max_x=math.ceil(max_x * 2.0) / 2.0,
        min_y=math.floor(min_y * 2.0) / 2.0,
        max_y=math.ceil(max_y * 2.0) / 2.0,
    )

    if cfg_sc.ensure_visible_360 and world:
        target_d = float(sc.r_max) - 0.25
        # Minimum safe wall limits around object bbox + start pose (preserve full FOV clearance!)
        min_safe_pad = max(2.8, float(sc.r_min) + robot_radius + 1.2)
        lim_min_x = min(min(xs) - min_safe_pad, start_pose.x - start_margin)
        lim_max_x = max(max(xs) + min_safe_pad, start_pose.x + start_margin)
        lim_min_y = min(min(ys) - min_safe_pad, start_pose.y - start_margin)
        lim_max_y = max(max(ys) + min_safe_pad, start_pose.y + start_margin)

        pts = list(world.values())
        for _ in range(16):
            if _max_dist_to_nearest_object(world, bounds, robot_radius) <= target_d:
                break
            # Identify farthest inset corner and pull its two adjacent walls inward by 0.25 m
            ix0, ix1 = bounds.min_x + robot_radius, bounds.max_x - robot_radius
            iy0, iy1 = bounds.min_y + robot_radius, bounds.max_y - robot_radius
            corners = [
                ("min_x", "min_y", ix0, iy0),
                ("min_x", "max_y", ix0, iy1),
                ("max_x", "min_y", ix1, iy0),
                ("max_x", "max_y", ix1, iy1),
            ]
            wx_name, wy_name, _cx, _cy = max(
                corners,
                key=lambda c: min(math.hypot(c[2] - ox, c[3] - oy) for ox, oy in pts),
            )
            changed = False
            nx0, nx1, ny0, ny1 = bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y
            if wx_name == "min_x" and nx0 + 0.25 <= lim_min_x:
                nx0 += 0.25
                changed = True
            elif wx_name == "max_x" and nx1 - 0.25 >= lim_max_x:
                nx1 -= 0.25
                changed = True
            if wy_name == "min_y" and ny0 + 0.25 <= lim_min_y:
                ny0 += 0.25
                changed = True
            elif wy_name == "max_y" and ny1 - 0.25 >= lim_max_y:
                ny1 -= 0.25
                changed = True
            if not changed:
                break
            bounds = RoomBounds(nx0, nx1, ny0, ny1)

    return bounds


def _ensure_visible_sensor_config(
    world: dict[str, tuple[float, float]],
    bounds: RoomBounds,
    sc: ConeSensorConfig,
    robot_radius: float,
    ensure_visible_360: bool,
) -> ConeSensorConfig:
    """Ensure every reachable point in `bounds` sees >=1 object within `r_max`."""
    if (not ensure_visible_360) or (not world):
        return sc
    max_d = _max_dist_to_nearest_object(world, bounds, robot_radius)
    if max_d > sc.r_max - 0.25:
        new_r_max = math.ceil((max_d + 0.35) * 2.0) / 2.0
        return ConeSensorConfig(r_min=sc.r_min, r_max=new_r_max, alpha=sc.alpha)
    return sc


def _choose_visible_start_pose(
    world: dict[str, tuple[float, float]],
    r_obj: float,
    robot_radius: float,
    sc: ConeSensorConfig,
    fallback: Pose2D,
) -> Pose2D:
    """Pick a safe south-side start pose where at least one object lies well inside [r_min, r_max]."""
    if not world:
        return fallback
    pts = list(world.values())
    cx = sum(p[0] for p in pts) / len(pts)
    min_y_obj = min(p[1] for p in pts)
    safe_r = r_obj + robot_radius + 0.45
    candidates = [
        (fallback.x, fallback.y),
        (cx, min_y_obj - max(1.35, r_obj + robot_radius + 0.75)),
        (cx, min_y_obj - max(1.05, r_obj + robot_radius + 0.55)),
        (cx - 0.9, min_y_obj - 1.3),
        (cx + 0.9, min_y_obj - 1.3),
    ]
    for qx, qy in candidates:
        d_min = min(math.hypot(qx - ox, qy - oy) for ox, oy in pts)
        if d_min >= safe_r and d_min <= sc.r_max - 0.60:
            # Face toward nearest object so the start view is non-trivial if desired
            return Pose2D(round(float(qx), 3), round(float(qy), 3), fallback.theta)
    # Closest safe offset to nearest object
    ox, oy = min(pts, key=lambda p: p[1])
    return Pose2D(round(float(ox), 3), round(float(oy - max(1.2, safe_r + 0.1)), 3), fallback.theta)


def generate_2d_scenario(
    n_objects: int = 2,
    layout: str = "default",
    seed: int = 0,
    robot_radius: Optional[float] = None,
) -> dict[str, Any]:
    """Generate a guaranteed non-overlapping 2D scenario with 2..10 objects.

    All preset coordinates, radii, sensor defaults, and wall margins are loaded
    from `config/v3_scenarios.yaml` and `config/v3_sensor.yaml`.
    """
    cfg = load_v3_config()
    sc_cfg = cfg.scenarios
    rr = float(cfg.sensor.robot_radius if robot_radius is None else robot_radius)

    n = int(n_objects)
    if not (2 <= n <= 10):
        raise ValueError(f"n_objects must be in [2, 10], got {n}")
    layout_clean = layout if layout in ("default", "random", "touching_cluster") else "default"

    preset_key = f"{n}obj"
    if layout_clean == "default" and preset_key in sc_cfg.presets:
        pr = sc_cfg.presets[preset_key]
        world = {str(k): (float(v[0]), float(v[1])) for k, v in pr["world"].items()}
        radii = pr.get("radii", {})
        s_pr = pr.get("sensor", {})
        sc = ConeSensorConfig(
            r_min=float(s_pr.get("r_min", cfg.sensor.r_min)),
            r_max=float(s_pr.get("r_max", cfg.sensor.r_max)),
            alpha=math.radians(float(s_pr.get("alpha_deg", cfg.sensor.alpha_deg))),
        )
        sp = pr.get("start_pose", [0.0, -2.0, 0.0])
        start = Pose2D(float(sp[0]), float(sp[1]), float(sp[2]))
        obs = [
            ObstacleCircle(oid, xy[0], xy[1], float(radii.get(oid, 0.25)))
            for oid, xy in world.items()
        ]
        bounds = _fit_room_bounds(world, start, sc, rr)
        sc = _ensure_visible_sensor_config(world, bounds, sc, rr, sc_cfg.ensure_visible_360)
        return {"world": world, "sensor_config": sc, "start_pose": start, "obstacles": obs, "room_bounds": bounds}

    dp = sc_cfg.default_procedural
    sc = ConeSensorConfig(
        r_min=float(dp.get("r_min", 0.85)),
        r_max=float(dp.get("r_max", 4.5)),
        alpha=math.radians(float(dp.get("alpha_deg", cfg.sensor.alpha_deg))),
    )
    start_y = float(dp.get("start_y_small", -3.2)) if n <= 5 else float(dp.get("start_y_large", -3.8))
    start = Pose2D(0.0, start_y, 0.0)
    r_obj = float(dp.get("r_obj", 0.25))

    world: dict[str, tuple[float, float]] = {}
    obs: list[ObstacleCircle] = []

    if layout_clean == "touching_cluster":
        cy = 0.6
        if n <= 3:
            pts = [(-r_obj, cy), (r_obj, cy), (0.0, cy + math.sqrt(3.0) * r_obj)]
        else:
            chord = 2.0 * r_obj
            n_ring = min(n, 8)
            r_ring = max(0.55, chord / (2.0 * math.sin(math.pi / max(n_ring, 3))))
            pts = []
            for i in range(n_ring):
                ang = (2.0 * math.pi * i) / n_ring
                pts.append((r_ring * math.cos(ang), cy + r_ring * math.sin(ang)))
            for k in range(n_ring, n):
                ang = math.radians(35.0 + 55.0 * (k - n_ring))
                dist_out = r_ring + 2.0 * r_obj
                pts.append((dist_out * math.cos(ang), cy + dist_out * math.sin(ang)))

        for i in range(n):
            lbl = _LABELS[i]
            px, py = round(float(pts[i][0]), 4), round(float(pts[i][1]), 4)
            world[lbl] = (px, py)
            obs.append(ObstacleCircle(lbl, px, py, r_obj))
        bounds = _fit_room_bounds(world, start, sc, rr)
        sc = _ensure_visible_sensor_config(world, bounds, sc, rr, sc_cfg.ensure_visible_360)
        return {"world": world, "sensor_config": sc, "start_pose": start, "obstacles": obs, "room_bounds": bounds}

    rng = np.random.default_rng(int(seed) + 17 * n)
    placed: list[tuple[float, float]] = []
    span = float(dp.get("span_small", 2.3)) if n <= 5 else float(dp.get("span_large", 3.2))
    for i in range(n):
        lbl = _LABELS[i]
        ok = False
        for _attempt in range(500):
            px = float(rng.uniform(-span, span))
            py = float(rng.uniform(-span + 0.8, span + 0.8))
            if math.hypot(px - start.x, py - start.y) < r_obj + rr + 0.55:
                continue
            if any(math.hypot(px - qx, py - qy) < 2.0 * r_obj + 1e-4 for qx, qy in placed):
                continue
            placed.append((px, py))
            world[lbl] = (round(px, 3), round(py, 3))
            obs.append(ObstacleCircle(lbl, round(px, 3), round(py, 3), r_obj))
            ok = True
            break
        if not ok:
            ang = 0.6 * i
            px = (1.5 + 0.6 * (i // 4)) * math.cos(ang)
            py = 1.0 + (1.5 + 0.6 * (i // 4)) * math.sin(ang)
            placed.append((px, py))
            world[lbl] = (round(px, 3), round(py, 3))
            obs.append(ObstacleCircle(lbl, round(px, 3), round(py, 3), r_obj))

    start = _choose_visible_start_pose(world, r_obj, rr, sc, start)
    bounds = _fit_room_bounds(world, start, sc, rr)
    sc = _ensure_visible_sensor_config(world, bounds, sc, rr, sc_cfg.ensure_visible_360)
    return {"world": world, "sensor_config": sc, "start_pose": start, "obstacles": obs, "room_bounds": bounds}
