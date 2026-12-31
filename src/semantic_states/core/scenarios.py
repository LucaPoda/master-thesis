"""Unified 2D scenario presets and procedural generator driven by config/scenarios.yaml."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from semantic_states.core.config import load_config
from semantic_states.core.types import ConeSensorConfig, ObstacleCircle, Pose2D, RoomBounds

_LABELS = "ABCDEFGHIJ"


def _max_dist_to_nearest_object(
    world: dict[str, tuple[float, float]],
    bounds: RoomBounds,
    robot_radius: float,
    grid_n: int = 9,
) -> float:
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
        qx = ix0 + (i / max(1, grid_n - 1)) * (ix1 - ix0)
        for j in range(grid_n):
            qy = iy0 + (j / max(1, grid_n - 1)) * (iy1 - iy0)
            d_near = min(math.hypot(qx - ox, qy - oy) for ox, oy in pts)
            if d_near > max_d:
                max_d = d_near
    return max_d


def _fit_room_bounds(
    world: dict[str, tuple[float, float]],
    start_pose: Pose2D,
    sc: ConeSensorConfig,
    robot_radius: float,
) -> RoomBounds:
    cfg_sc = load_config().scenarios
    wall_margin = max(1.8, float(cfg_sc.wall_margin_frac) * float(sc.r_max))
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


def _ensure_visible_sensor_config(
    world: dict[str, tuple[float, float]],
    bounds: RoomBounds,
    sc: ConeSensorConfig,
    robot_radius: float,
    ensure_visible_360: bool,
) -> ConeSensorConfig:
    if (not ensure_visible_360) or (not world):
        return sc
    max_d = _max_dist_to_nearest_object(world, bounds, robot_radius)
    if max_d > sc.r_max - 0.25:
        new_r_max = math.ceil((max_d + 0.35) * 2.0) / 2.0
        return ConeSensorConfig(r_min=sc.r_min, r_max=new_r_max, alpha=sc.alpha)
    return sc


def list_scenario_presets() -> list[dict[str, Any]]:
    """Return metadata for all configured named scenario presets."""
    cfg = load_config()
    out: list[dict[str, Any]] = []
    for name, pr in cfg.scenarios.presets.items():
        s_pr = pr.get("sensor", {})
        out.append(
            {
                "name": str(name),
                "label": str(pr.get("label", name)),
                "n_objects": len(pr.get("world", {})),
                "world": {str(k): [float(v[0]), float(v[1])] for k, v in pr.get("world", {}).items()},
                "sensor": {
                    "r_min": float(s_pr.get("r_min", cfg.sensor.r_min)),
                    "r_max": float(s_pr.get("r_max", cfg.sensor.r_max)),
                    "alpha_deg": float(s_pr.get("alpha_deg", cfg.sensor.alpha_deg)),
                },
                "start_pose": [float(v) for v in pr.get("start_pose", [0.0, -2.0, 1.5708])],
            }
        )
    return out


def load_scenario_preset(name: str, robot_radius: Optional[float] = None) -> dict[str, Any]:
    """Load a named preset from config/scenarios.yaml."""
    cfg = load_config()
    if name not in cfg.scenarios.presets:
        raise KeyError(f"Unknown scenario preset: {name!r}")
    rr = float(cfg.sensor.robot_radius if robot_radius is None else robot_radius)
    pr = cfg.scenarios.presets[name]
    world = {str(k): (float(v[0]), float(v[1])) for k, v in pr["world"].items()}
    radii = pr.get("radii", {})
    s_pr = pr.get("sensor", {})
    sc = ConeSensorConfig(
        r_min=float(s_pr.get("r_min", cfg.sensor.r_min)),
        r_max=float(s_pr.get("r_max", cfg.sensor.r_max)),
        alpha=math.radians(float(s_pr.get("alpha_deg", cfg.sensor.alpha_deg))),
    )
    sp = pr.get("start_pose", [0.0, -2.0, 1.5708])
    start = Pose2D(float(sp[0]), float(sp[1]), float(sp[2]))
    obs = [
        ObstacleCircle(oid, xy[0], xy[1], float(radii.get(oid, cfg.scenarios.default_obstacle_radius)))
        for oid, xy in world.items()
    ]
    bounds = _fit_room_bounds(world, start, sc, rr)
    return {
        "name": str(name),
        "label": str(pr.get("label", name)),
        "world": world,
        "sensor_config": sc,
        "start_pose": start,
        "obstacles": obs,
        "room_bounds": bounds,
    }


def generate_2d_scenario(
    n_objects: int = 2,
    layout: str = "default",
    seed: int = 0,
    robot_radius: Optional[float] = None,
) -> dict[str, Any]:
    """Generate a guaranteed non-overlapping 2D scenario with 2..10 objects."""
    cfg = load_config()
    sc_cfg = cfg.scenarios
    rr = float(cfg.sensor.robot_radius if robot_radius is None else robot_radius)

    n = int(n_objects)
    if not (2 <= n <= 10):
        raise ValueError(f"n_objects must be in [2, 10], got {n}")
    preset_key = f"{n}obj"
    if layout == "default" and preset_key in sc_cfg.presets:
        return load_scenario_preset(preset_key, robot_radius=rr)

    dp = sc_cfg.default_procedural
    sc = ConeSensorConfig(
        r_min=float(dp.get("r_min", 0.85)),
        r_max=float(dp.get("r_max", 5.0)),
        alpha=math.radians(float(dp.get("alpha_deg", cfg.sensor.alpha_deg))),
    )
    start_y = float(dp.get("start_y_small", -2.4)) if n <= 5 else float(dp.get("start_y_large", -3.0))
    start = Pose2D(0.0, start_y, math.pi / 2.0)
    r_obj = float(dp.get("r_obj", 0.25))

    rng = np.random.default_rng(int(seed) + 17 * n)
    placed: list[tuple[float, float]] = []
    world: dict[str, tuple[float, float]] = {}
    obs: list[ObstacleCircle] = []
    span = float(dp.get("span_small", 2.3)) if n <= 5 else float(dp.get("span_large", 3.2))

    for i in range(n):
        lbl = _LABELS[i]
        ok = False
        for _ in range(500):
            px = float(rng.uniform(-span, span))
            py = float(rng.uniform(-span + 0.8, span + 0.8))
            if math.hypot(px - start.x, py - start.y) < r_obj + rr + 0.55:
                continue
            if any(math.hypot(px - qx, py - qy) < 2.0 * r_obj + 0.1 for qx, qy in placed):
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
    sc = _ensure_visible_sensor_config(world, bounds, sc, rr, sc_cfg.ensure_visible_360)
    return {
        "name": f"random_{n}obj_s{seed}",
        "label": f"Random {n} objects (seed={seed})",
        "world": world,
        "sensor_config": sc,
        "start_pose": start,
        "obstacles": obs,
        "room_bounds": bounds,
    }
