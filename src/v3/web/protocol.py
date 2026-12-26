"""Versioned, simulator-agnostic JSON WebSocket message schema (future ROS 2 bridge ready).

A future ROS 2 bridge node can publish the exact same messages over WebSocket without
modifying any line of the web frontend.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Optional, Sequence

PROTOCOL_VERSION = "v3.1-ros-ready"


def _envelope(msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "type": msg_type,
        "ts": time.time(),
        **payload,
    }


def make_world_init(
    run_id: int,
    config: Mapping[str, Any],
    room_bounds: Optional[Mapping[str, float]],
    obstacles: Sequence[Mapping[str, Any]],
    objects: Mapping[str, Sequence[float]],
    sensor_config: Mapping[str, float],
    robot_radius: float,
    start_pose: Sequence[float],
    gt_ghost: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    return _envelope(
        "world_init",
        {
            "run_id": int(run_id),
            "config": dict(config),
            "room_bounds": None if room_bounds is None else dict(room_bounds),
            "obstacles": [dict(o) for o in obstacles],
            "objects": {k: [float(v[0]), float(v[1])] for k, v in objects.items()},
            "sensor_config": {k: float(v) for k, v in sensor_config.items()},
            "robot_radius": float(robot_radius),
            "start_pose": [float(start_pose[0]), float(start_pose[1]), float(start_pose[2])],
            "gt_ghost": None if gt_ghost is None else dict(gt_ghost),
        },
    )


def make_tick(
    run_id: int,
    step: int,
    pose: Sequence[float],
    current_node: Optional[int],
    current_letter: str,
    visible: Sequence[str],
    phase: str,
    potential: Optional[float],
    min_clearance: Optional[float],
    collisions: int,
    trajectory_delta: Sequence[Mapping[str, Any]],
    est_pos: Optional[Mapping[str, Sequence[float]]] = None,
    frontier_candidates: Optional[Sequence[Sequence[float]]] = None,
    planned_path: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    return _envelope(
        "tick",
        {
            "run_id": int(run_id),
            "step": int(step),
            "pose": [float(pose[0]), float(pose[1]), float(pose[2])],
            "current_node": current_node,
            "current_letter": current_letter,
            "visible": list(visible),
            "phase": phase,
            "potential": None if potential is None else float(potential),
            "min_clearance": None if min_clearance is None else float(min_clearance),
            "collisions": int(collisions),
            "trajectory_delta": list(trajectory_delta),
            "est_pos": {} if est_pos is None else {k: [float(v[0]), float(v[1])] for k, v in est_pos.items()},
            "frontier_candidates": [] if frontier_candidates is None else [list(c) for c in frontier_candidates],
            "planned_path": [] if planned_path is None else list(planned_path),
        },
    )


def make_graph_update(
    run_id: int,
    graph: Mapping[str, Any],
    node_meta: Mapping[int, Mapping[str, Any]],
    edge_crossings: Mapping[str, Sequence[Mapping[str, Any]]],
    gt_comparison: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    return _envelope(
        "graph_update",
        {
            "run_id": int(run_id),
            "graph": dict(graph),
            "node_meta": {str(k): dict(v) for k, v in node_meta.items()},
            "edge_crossings": {str(k): list(v) for k, v in edge_crossings.items()},
            "gt_comparison": None if gt_comparison is None else dict(gt_comparison),
        },
    )


def make_reasoning_event(
    run_id: int,
    step: int,
    phase: str,
    message: str,
    details: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    return _envelope(
        "reasoning",
        {
            "run_id": int(run_id),
            "step": int(step),
            "phase": phase,
            "message": message,
            "details": {} if details is None else dict(details),
        },
    )


def make_status_update(
    run_id: int,
    status: str,
    mode: str,
    paused: bool,
    speed: float,
    message: str = "",
) -> dict[str, Any]:
    return _envelope(
        "status",
        {
            "run_id": int(run_id),
            "status": status,
            "mode": mode,
            "paused": bool(paused),
            "speed": float(speed),
            "message": message,
        },
    )


def make_gt_stats(run_id: int, gt_comparison: Mapping[str, Any]) -> dict[str, Any]:
    return _envelope(
        "gt_stats",
        {
            "run_id": int(run_id),
            "gt_comparison": dict(gt_comparison),
        },
    )
