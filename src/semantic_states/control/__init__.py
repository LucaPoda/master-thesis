"""Intra-cell feedback controllers and single-hop runner for Semantic States v4."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from semantic_states.control._cell_model import (
    FaceProblem,
    SE2CellModel,
    SignedTerm,
    obstacle_terms_from_geometry,
)
from semantic_states.control.clf_cbf import CLFCBFCellController
from semantic_states.control.egocentric import EgocentricImageController, image_wall_value_and_grad
from semantic_states.control.funnel import FaceTargetedFunnel
from semantic_states.core.types import Pose2D, VelocityCmd, View, Wall


def _world_to_body_xy(vx_w: float, vy_w: float, theta: float) -> tuple[float, float]:
    c = math.cos(theta)
    s = math.sin(theta)
    return (c * vx_w + s * vy_w, -s * vx_w + c * vy_w)


def _clamp_val(val: float, lim: float) -> float:
    return max(-lim, min(lim, val))


def run_single_hop(
    backend: Any,
    sensor: Any,
    controller: Any,
    src_view: View,
    dst_view: View,
    edge_walls: Sequence[Wall],
    geometry: Optional[Any] = None,
    dt: float = 0.05,
    max_steps: int = 260,
    record_frames: bool = False,
    center_at_goal: bool = False,
    settle_steps: int = 80,
) -> dict[str, Any]:
    """Execute one controlled crossing attempt from src_view toward dst_view on any backend.

    When `center_at_goal=True` and the robot reaches `dst_view`, runs a brief final
    `settle` phase moving smoothly toward the interior center of `dst_view` while
    strictly preserving membership in `dst_view`.
    """
    pose: Pose2D = backend.get_gt_pose() if hasattr(backend, "get_gt_pose") and backend.get_gt_pose() is not None else backend.get_pose()
    cur_view = sensor.observe(backend)
    controller.reset_edge(src_view, dst_view, edge_walls, pose, geometry)

    collisions = 0
    min_clr = math.inf
    frames: list[dict[str, Any]] = []
    if record_frames:
        frames.append(
            {
                "pose": [round(pose.x, 4), round(pose.y, 4), round(pose.theta, 4)],
                "phase": str(getattr(controller, "last_phase", "align")),
                "potential": round(float(getattr(controller, "last_potential", 0.0)), 4),
                "clearance": None,
            }
        )

    reached = cur_view == dst_view
    steps = 0
    final_view = cur_view
    for step_i in range(1, max(1, int(max_steps)) + 1):
        if reached:
            break
        pose = backend.get_gt_pose() if hasattr(backend, "get_gt_pose") and backend.get_gt_pose() is not None else backend.get_pose()
        cmd = controller.compute_velocity(pose, src_view, dst_view, edge_walls, geometry, dt)
        pot = float(getattr(controller, "last_potential", 0.0))
        clr = float(getattr(controller, "last_min_clearance", math.inf))
        phase = str(getattr(controller, "last_phase", "align"))
        if math.isfinite(clr) and clr < min_clr:
            min_clr = clr

        bstate = backend.step_velocity(cmd, dt)
        collided = bool(bstate.collided)
        if collided:
            collisions += 1
        steps = step_i
        final_view = sensor.observe(backend)
        if record_frames:
            np_pose = bstate.gt_pose if bstate.gt_pose is not None else bstate.odom_pose
            frames.append(
                {
                    "pose": [round(np_pose.x, 4), round(np_pose.y, 4), round(np_pose.theta, 4)],
                    "phase": phase,
                    "potential": round(pot, 4),
                    "clearance": round(clr, 4) if math.isfinite(clr) else None,
                    "collided": collided,
                }
            )
        if final_view == dst_view:
            reached = True
            break
        if final_view != src_view:
            break
        if getattr(controller, "is_stalled", False):
            break

    # Optional final settling/centering phase inside dst_view
    if reached and center_at_goal and int(settle_steps) > 0:
        has_ego_center = hasattr(controller, "compute_center_velocity")
        has_model_center = (not has_ego_center) and hasattr(controller, "cell_model") and (geometry is not None)
        obs_terms = ()
        if has_model_center:
            obs_terms = tuple(
                obstacle_terms_from_geometry(
                    geometry,
                    float(getattr(controller, "robot_radius", 0.30))
                    + float(getattr(controller, "safety_margin", 0.12)),
                )
            )
        v_max = float(getattr(controller, "v_max", 1.2))
        omega_max = float(getattr(controller, "omega_max", 2.4))
        kin = str(getattr(controller, "kinematics", "holonomic"))
        slow_streak = 0
        no_imp_streak = 0
        best_pot = -math.inf

        for _ in range(int(settle_steps)):
            pose = backend.get_gt_pose() if hasattr(backend, "get_gt_pose") and backend.get_gt_pose() is not None else backend.get_pose()
            phase = "settle"
            if has_ego_center:
                cmd = controller.compute_center_velocity(getattr(sensor, "last_visual", None), dst_view, dt)
                pot = float(getattr(controller, "last_potential", 0.0))
                clr = float(getattr(controller, "last_min_clearance", math.inf))
            elif has_model_center:
                phi, grad = controller.cell_model.cell_potential_with_grad(
                    geometry.get_object_positions(),
                    dst_view,
                    pose,
                    extra_terms=obs_terms,
                    saturated=True,
                )
                rg = controller.cell_model.riemannian_grad(grad)
                bx, by = _world_to_body_xy(rg[0], rg[1], pose.theta)
                if kin == "diff_drive":
                    vx_c = _clamp_val(0.9 * bx, 0.55 * v_max)
                    vy_c = 0.0
                    om_c = _clamp_val(0.9 * rg[2], 0.65 * omega_max)
                else:
                    vx_c = 0.9 * bx
                    vy_c = 0.9 * by
                    vn = math.hypot(vx_c, vy_c)
                    if vn > 0.60 * v_max and vn > 1e-12:
                        sc = (0.60 * v_max) / vn
                        vx_c *= sc
                        vy_c *= sc
                    om_c = _clamp_val(0.9 * rg[2], 0.65 * omega_max)
                cmd = VelocityCmd(vx_c, vy_c, om_c)
                if hasattr(controller, "_discrete_safety_filter"):
                    rs = getattr(controller, "range_sensor", None)
                    scan = rs.scan() if rs is not None else None
                    cmd = controller._discrete_safety_filter(pose, cmd, geometry, dt, scan=scan)
                pot = float(phi)
                clr = float(getattr(controller, "last_min_clearance", math.inf))
            else:
                break

            if math.isfinite(clr) and clr < min_clr:
                min_clr = clr

            bstate = backend.step_velocity(cmd, dt)
            next_view = sensor.observe(backend)
            if next_view != dst_view:
                # Invariance safeguard: step back immediately so we stay strictly inside dst_view
                backend.step_velocity(VelocityCmd(-cmd.vx, -cmd.vy, -cmd.omega), dt)
                final_view = sensor.observe(backend)
                break

            collided = bool(bstate.collided)
            if collided:
                collisions += 1
            steps += 1
            final_view = next_view
            if record_frames:
                np_pose = bstate.gt_pose if bstate.gt_pose is not None else bstate.odom_pose
                frames.append(
                    {
                        "pose": [round(np_pose.x, 4), round(np_pose.y, 4), round(np_pose.theta, 4)],
                        "phase": phase,
                        "potential": round(pot, 4),
                        "clearance": round(clr, 4) if math.isfinite(clr) else None,
                        "collided": collided,
                    }
                )

            speed_metric = math.hypot(cmd.vx, cmd.vy) + 0.35 * abs(cmd.omega)
            slow_streak = slow_streak + 1 if speed_metric < 0.05 else 0
            if pot > best_pot + 1e-3:
                best_pot = pot
                no_imp_streak = 0
            elif pot > 0.12:
                no_imp_streak += 1
            if slow_streak >= 4 or no_imp_streak >= 10:
                break

    return {
        "success": bool(reached and final_view == dst_view and collisions == 0),
        "reached_target": bool(reached and final_view == dst_view),
        "steps": int(steps),
        "collisions": int(collisions),
        "min_clearance": round(float(min_clr), 4) if math.isfinite(min_clr) else None,
        "final_view": final_view,
        "stalled": bool(getattr(controller, "is_stalled", False)),
        "frames": frames,
    }


__all__ = [
    "CLFCBFCellController",
    "EgocentricImageController",
    "FaceProblem",
    "FaceTargetedFunnel",
    "SE2CellModel",
    "SignedTerm",
    "image_wall_value_and_grad",
    "run_single_hop",
]
