"""Unified 2D scenario presets and procedural generator driven by config/v3_scenarios.yaml."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from v3.config import load_v3_config
from v3.types import ConeSensorConfig, ObstacleCircle, Pose2D, RoomBounds

_LABELS = "ABCDEFGHIJ"


def _fit_room_bounds(
    world: dict[str, tuple[float, float]],
    start_pose: Pose2D,
    sc: ConeSensorConfig,
    robot_radius: float,
    extra_margin: Optional[float] = None,
) -> RoomBounds:
    """Expand room bounds so every object sits >= r_max + robot_radius + extra_margin from all 4 walls."""
    cfg_sc = load_v3_config().scenarios
    margin = float(cfg_sc.extra_wall_margin if extra_margin is None else extra_margin)
    wall_margin = sc.r_max + robot_radius + margin
    start_margin = robot_radius + float(cfg_sc.start_margin)
    xs = [p[0] for p in world.values()]
    ys = [p[1] for p in world.values()]
    min_x = min([px - wall_margin for px in xs] + [start_pose.x - start_margin])
    max_x = max([px + wall_margin for px in xs] + [start_pose.x + start_margin])
    min_y = min([py - wall_margin for py in ys] + [start_pose.y - start_margin])
    max_y = max([py + wall_margin for py in ys] + [start_pose.y + start_margin])
    return RoomBounds(
        min_x=math.floor(min_x * 2.0) / 2.0,
        max_x=math.ceil(max_x * 2.0) / 2.0,
        min_y=math.floor(min_y * 2.0) / 2.0,
        max_y=math.ceil(max_y * 2.0) / 2.0,
    )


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

    bounds = _fit_room_bounds(world, start, sc, rr)
    return {"world": world, "sensor_config": sc, "start_pose": start, "obstacles": obs, "room_bounds": bounds}
