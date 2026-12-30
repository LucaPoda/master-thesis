"""Panda3D simulator adapter for Semantic States v3.0.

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

from core_types import MovementCommand
from v3.config import RangeSensorCfg
from v3.ports import Obstacle, OccluderAABB3D
from v3.range_sensor import raycast_2d_scan
from v3.types import (
    ConeSensorConfig,
    KinematicsMode,
    ObstacleBox,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    wrap_angle,
)
from world_state import WorldState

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


class Panda3DEnv:
    """Adapter wrapping WorldState + optional GraphicEngine behind RobotEnv & OracleGeometryProvider."""

    def __init__(
        self,
        map_path: str | Path,
        kinematics: KinematicsMode = "holonomic",
        headless: bool = True,
        use_graphics: bool = True,
        robot_radius: float = 0.30,
    ) -> None:
        self.map_path = Path(map_path)
        self.map_cfg = yaml.safe_load(self.map_path.read_text(encoding="utf-8"))
        self.world_state = WorldState(self.map_cfg, sensor_config=None)
        self._kinematics: KinematicsMode = kinematics
        self._robot_radius = float(robot_radius)
        self._use_graphics = bool(use_graphics)
        self._headless = bool(headless)
        self.vy_nonzero_violations = 0
        self.collision_count = 0

        sc = self.map_cfg.get("v3_sensor", {})
        self._sensor_config = ConeSensorConfig(
            r_min=float(sc.get("r_min", 1.0)),
            r_max=float(sc.get("r_max", 4.2)),
            alpha=math.radians(float(sc.get("alpha_deg", 45.0))),
        )
        self.start_pose = panda_to_rep103_pose(
            self.world_state.agent.position,
            self.world_state.agent.yaw,
        )

        # Precompute semantic landmarks (excluding structural perimeter walls), obstacles, and 3D AABBs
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
                    ObstacleBox(
                        name=obj_id,
                        min_x=cx - hx,
                        max_x=cx + hx,
                        min_y=cy - hy,
                        max_y=cy + hy,
                    )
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
            from graphic_engine import GraphicEngine

            view_cfg = {"window_title": f"Semantic States v3.0 — {self.map_path.stem}", "global_fov": 120.0}
            sensor_cfg = {
                "fov_horizontal": math.degrees(2.0 * self._sensor_config.alpha),
                "fov_vertical": 60.0,
                "max_range": self._sensor_config.r_max,
            }
            self.graphic_engine = GraphicEngine(view_cfg, sensor_cfg, headless=self._headless)
            self.graphic_engine.initialize_world_graphics(self.world_state.objects)
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})

    # ------------------------------------------------------------------ RobotEnv

    @property
    def kinematics(self) -> KinematicsMode:
        return self._kinematics

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    def get_pose(self) -> Pose2D:
        return panda_to_rep103_pose(
            self.world_state.agent.position,
            self.world_state.agent.yaw,
        )

    def set_pose(self, pose: Pose2D) -> None:
        z = float(self.world_state.agent.position[2])
        self.world_state.teleport_agent(
            [float(pose.x), float(pose.y), z],
            rep103_to_panda_yaw_deg(pose.theta),
        )
        if self.graphic_engine is not None:
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})

    def last_collision(self) -> bool:
        return bool(self.world_state.last_collision)

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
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
        if self.graphic_engine is not None:
            self.graphic_engine.sync_collision_traverser(self.world_state.agent)
            self.graphic_engine.update_render(self.world_state.agent, {})
            if not self._headless:
                self.graphic_engine.taskMgr.step()
        return (self.get_pose(), collided)

    def close(self) -> None:
        if self.graphic_engine is not None:
            try:
                self.graphic_engine.destroy()
            finally:
                self.graphic_engine = None

    def __enter__(self) -> "Panda3DEnv":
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

    # ------------------------------------------------------------------ LocalRangeSensor factory

    def make_range_sensor(
        self,
        cfg: Optional[RangeSensorCfg] = None,
        seed: int = 0,
    ) -> "Panda3DRangeSensor":
        """Create a body-frame 2D rangefinder adapter matching WorldState.collides_2d."""
        return Panda3DRangeSensor(self, cfg=cfg, seed=seed)


class Panda3DRangeSensor:
    """Body-frame LocalRangeSensor adapter wrapping Panda3DEnv (exposes zero global coords)."""

    def __init__(
        self,
        env: Panda3DEnv,
        cfg: Optional[RangeSensorCfg] = None,
        seed: int = 0,
    ) -> None:
        self._env = env
        self._cfg = cfg if cfg is not None else RangeSensorCfg()
        self._rng = np.random.default_rng(int(seed)) if self._cfg.noise_std > 0.0 else None

    @property
    def max_range(self) -> float:
        return float(self._cfg.max_range)

    def _collision_boxes_as_obstacles(self) -> list[ObstacleBox]:
        return [
            ObstacleBox(name=f"cbox_{i}", min_x=b[0], max_x=b[1], min_y=b[2], max_y=b[3])
            for i, b in enumerate(self._env.world_state.collision_boxes)
        ]

    def scan(self) -> RangeScan:
        return raycast_2d_scan(
            pose=self._env.get_pose(),
            obstacles=self._collision_boxes_as_obstacles(),
            room_bounds=self._env.get_room_bounds(),
            cfg=self._cfg,
            rng=self._rng,
        )
