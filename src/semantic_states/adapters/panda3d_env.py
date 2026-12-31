"""Panda3D simulator adapter for Semantic States v4 (ROS REP-103 everywhere outside this file).

All Panda3D (+Y forward at yaw=0, degrees CCW, body vel [v_right, v_fwd, v_up]) <->
ROS REP-103 (+X forward, +Y left, radians CCW, body vel [vx_fwd, vy_left, omega])
coordinate conversions are strictly confined to this module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import yaml

from semantic_states.adapters._panda3d_runtime import MovementCommand, WorldState, make_graphic_engine
from semantic_states.core.types import (
    BackendCapabilities,
    BackendState,
    ConeSensorConfig,
    ImageDetection,
    KinematicsMode,
    Obstacle,
    ObstacleBox,
    OccluderAABB3D,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    VisualObservation,
    wrap_angle,
)
from semantic_states.math.cone import is_visible_in_cone, make_image_detection, segment_intersects_aabb_3d
from semantic_states.math.se2 import raycast_2d_scan

_CAMERA_Z_OFFSET = 0.10


def panda_to_rep103_pose(position_xyz: Sequence[float], yaw_deg: float) -> Pose2D:
    """Convert Panda3D pose ([x, y, z], yaw_deg where yaw=0 -> +Y) to REP-103 Pose2D."""
    theta = wrap_angle(math.radians(float(yaw_deg)) + math.pi / 2.0)
    return Pose2D(float(position_xyz[0]), float(position_xyz[1]), theta)


def rep103_to_panda_yaw_deg(theta_rad: float) -> float:
    """Convert REP-103 heading (theta=0 -> +X) to Panda3D yaw degrees (yaw=0 -> +Y)."""
    return math.degrees(wrap_angle(float(theta_rad)) - math.pi / 2.0)


def rep103_vel_to_panda_cmd(cmd: VelocityCmd, dt: float) -> MovementCommand:
    """Convert REP-103 body velocity (vx_fwd, vy_left, omega) to Panda3D MovementCommand."""
    return MovementCommand(
        velocity=np.array([-float(cmd.vy), float(cmd.vx), 0.0], dtype=float),
        yaw_delta=math.degrees(float(cmd.omega) * float(dt)),
        pitch_delta=0.0,
        body_frame=True,
    )


def _is_structural_wall(obj_id: str) -> bool:
    return obj_id.startswith("WALL_H_") or obj_id.startswith("WALL_V_")


class Panda3DBackend:
    """Adapter wrapping internalized WorldState + optional GraphicEngine behind RobotBackend."""

    def __init__(
        self,
        map_path: str | Path,
        kinematics: KinematicsMode = "holonomic",
        headless: bool = True,
        use_graphics: bool = True,
        occlusion_3d: bool = False,
        robot_radius: float = 0.30,
        range_num_beams: int = 72,
        range_max_range: float = 2.5,
    ) -> None:
        self.map_path = Path(map_path)
        self.map_cfg = yaml.safe_load(self.map_path.read_text(encoding="utf-8"))
        self.world_state = WorldState(self.map_cfg, sensor_config=None)
        self._kinematics: KinematicsMode = kinematics
        self._robot_radius = float(robot_radius)
        self._use_graphics = bool(use_graphics)
        self._headless = bool(headless)
        self.occlusion_3d = bool(occlusion_3d)
        self._range_num_beams = int(range_num_beams)
        self._range_max_range = float(range_max_range)
        self._estop_active = False
        self._vis_seq = 0
        self.vy_nonzero_violations = 0
        self.collision_count = 0

        sc = self.map_cfg.get("v3_sensor", self.map_cfg.get("sensor", {}))
        self._sensor_config = ConeSensorConfig(
            r_min=float(sc.get("r_min", 1.0)),
            r_max=float(sc.get("r_max", 4.2)),
            alpha=math.radians(float(sc.get("alpha_deg", 45.0))),
        )
        self.start_pose = panda_to_rep103_pose(
            self.world_state.agent.position,
            self.world_state.agent.yaw,
        )
        self._odom_pose = Pose2D(0.0, 0.0, 0.0)

        self._object_positions: dict[str, tuple[float, float]] = {}
        self._obstacles: list[ObstacleBox] = []
        self._occluder_aabbs_3d: list[OccluderAABB3D] = []
        for obj_id, data in sorted(self.world_state.objects.items()):
            cx, cy, cz = [float(v) for v in data["center"]]
            hx, hy, hz = [float(v) for v in data["extensions"]]
            self._occluder_aabbs_3d.append(
                (obj_id, (cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz))
            )
            if not _is_structural_wall(obj_id):
                self._object_positions[obj_id] = (cx, cy)
                self._obstacles.append(
                    ObstacleBox(name=obj_id, min_x=cx - hx, max_x=cx + hx, min_y=cy - hy, max_y=cy + hy)
                )

        if self.world_state.bounds_x is not None and self.world_state.bounds_y is not None:
            self._room_bounds: Optional[RoomBounds] = RoomBounds(
                min_x=float(self.world_state.bounds_x[0]),
                max_x=float(self.world_state.bounds_x[1]),
                min_y=float(self.world_state.bounds_y[0]),
                max_y=float(self.world_state.bounds_y[1]),
            )
        else:
            self._room_bounds = None

        self.graphic_engine = None
        if self._use_graphics:
            view_cfg = {"window_title": f"Semantic States v4 — {self.map_path.stem}", "global_fov": 120.0}
            sensor_cfg = {
                "fov_horizontal": math.degrees(2.0 * self._sensor_config.alpha),
                "fov_vertical": 60.0,
                "max_range": self._sensor_config.r_max,
            }
            self.graphic_engine = make_graphic_engine(view_cfg, sensor_cfg, headless=self._headless)
            self.graphic_engine.initialize_world_graphics(self.world_state.objects)
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_kind="panda3d",
            kinematics=self._kinematics,
            supports_teleport=True,
            supports_gt_pose=True,
            supports_occlusion_3d=True,
            supports_camera_rgb=bool(self._use_graphics),
            supports_real_time_estop=True,
        )

    @property
    def kinematics(self) -> KinematicsMode:
        return self._kinematics

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    @property
    def sensor_config(self) -> ConeSensorConfig:
        return self._sensor_config

    def _is_occluded(self, obj_id: str, cam_pos: tuple[float, float, float], obj_xy: tuple[float, float]) -> bool:
        target_z = cam_pos[2]
        for occ_id, mn, mx in self._occluder_aabbs_3d:
            if occ_id == obj_id:
                target_z = 0.5 * (mn[2] + mx[2])
                break
        target = (obj_xy[0], obj_xy[1], target_z)
        for occ_id, mn, mx in self._occluder_aabbs_3d:
            if occ_id == obj_id:
                continue
            if segment_intersects_aabb_3d(cam_pos, target, mn, mx):
                return True
        return False

    def _build_state(self) -> BackendState:
        return BackendState(
            connected=True,
            estop_active=self._estop_active,
            collided=bool(self.world_state.last_collision),
            odom_pose=self._odom_pose,
            range_scan=self.get_range_scan(),
            visual_obs=self.observe_visual(),
            gt_pose=self.get_pose(),
        )

    # ------------------------------------------------------------------ RobotBackend

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState:
        if self._estop_active:
            return self._build_state()
        vx, vy, omega = float(cmd.vx), float(cmd.vy), float(cmd.omega)
        if self._kinematics == "diff_drive":
            if abs(vy) > 1e-9:
                self.vy_nonzero_violations += 1
            vy = 0.0
        p3d_cmd = rep103_vel_to_panda_cmd(VelocityCmd(vx, vy, omega), dt)
        self.world_state.step_motion(p3d_cmd, float(dt))
        collided = bool(self.world_state.last_collision)
        if collided:
            self.collision_count += 1
        else:
            co = math.cos(self._odom_pose.theta)
            so = math.sin(self._odom_pose.theta)
            self._odom_pose = Pose2D(
                self._odom_pose.x + (co * vx - so * vy) * float(dt),
                self._odom_pose.y + (so * vx + co * vy) * float(dt),
                wrap_angle(self._odom_pose.theta + omega * float(dt)),
            )
        if self.graphic_engine is not None:
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})
            if not self._headless:
                self.graphic_engine.taskMgr.step()
        return self._build_state()

    def emergency_stop(self) -> BackendState:
        self._estop_active = True
        return self._build_state()

    def clear_estop(self) -> None:
        self._estop_active = False

    def get_odometry(self) -> Pose2D:
        return self._odom_pose

    def get_range_scan(self) -> Optional[RangeScan]:
        cboxes = [
            ObstacleBox(name=f"cbox_{i}", min_x=b[0], max_x=b[1], min_y=b[2], max_y=b[3])
            for i, b in enumerate(self.world_state.collision_boxes)
        ]
        return raycast_2d_scan(
            pose=self.get_pose(),
            obstacles=cboxes,
            room_bounds=self._room_bounds,
            num_beams=self._range_num_beams,
            max_range=self._range_max_range,
        )

    def observe_visual(self) -> Optional[VisualObservation]:
        pose = self.get_pose()
        cam_pos = (pose.x, pose.y, self.get_camera_z())
        dets: list[ImageDetection] = []
        for oid in sorted(self._object_positions):
            p = self._object_positions[oid]
            if not is_visible_in_cone(p, pose, self._sensor_config):
                continue
            if self.occlusion_3d and self._is_occluded(oid, cam_pos, p):
                continue
            xb, yb = pose.to_body(p)
            dets.append(make_image_detection(oid, math.atan2(yb, xb), math.hypot(xb, yb), self._sensor_config))
        self._vis_seq += 1
        return VisualObservation(
            detections=tuple(dets),
            alpha=float(self._sensor_config.alpha),
            r_min=float(self._sensor_config.r_min),
            r_max=float(self._sensor_config.r_max),
            seq=self._vis_seq,
        )

    def get_gt_pose(self) -> Optional[Pose2D]:
        return self.get_pose()

    def set_gt_pose(self, pose: Pose2D) -> None:
        self.set_pose(pose)
        self._estop_active = False

    # ------------------------------------------------------------------ RobotEnv compatibility

    def get_pose(self) -> Pose2D:
        return panda_to_rep103_pose(self.world_state.agent.position, self.world_state.agent.yaw)

    def set_pose(self, pose: Pose2D) -> None:
        z = float(self.world_state.agent.position[2])
        self.world_state.teleport_agent([float(pose.x), float(pose.y), z], rep103_to_panda_yaw_deg(pose.theta))
        if self.graphic_engine is not None:
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})

    def last_collision(self) -> bool:
        return bool(self.world_state.last_collision)

    def close(self) -> None:
        if self.graphic_engine is not None:
            try:
                self.graphic_engine.destroy()
            finally:
                self.graphic_engine = None

    def __enter__(self) -> "Panda3DBackend":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ OracleGeometryProvider

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        return dict(self._object_positions)

    def get_sensor_config(self) -> ConeSensorConfig:
        return self._sensor_config

    def get_obstacles(self) -> Sequence[Obstacle]:
        return tuple(self._obstacles)

    def get_room_bounds(self) -> Optional[RoomBounds]:
        return self._room_bounds

    def get_occluder_aabbs_3d(self) -> Sequence[OccluderAABB3D]:
        return tuple(self._occluder_aabbs_3d)

    def get_camera_z(self) -> float:
        return float(self.world_state.agent.position[2]) + _CAMERA_Z_OFFSET


__all__ = [
    "Panda3DBackend",
    "panda_to_rep103_pose",
    "rep103_to_panda_yaw_deg",
    "rep103_vel_to_panda_cmd",
]
