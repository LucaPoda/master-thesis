"""Fast pure-Python 2D simulation adapter implementing RobotEnv and OracleGeometryProvider."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from v3.config import RangeSensorCfg
from v3.ports import Obstacle, OccluderAABB3D
from v3.range_sensor import raycast_2d_scan
from v3.se2_cells import obstacle_signed_distance, room_bound_signed_distances
from v3.types import (
    ConeSensorConfig,
    KinematicsMode,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    wrap_angle,
)


class Sim2DEnv:
    """Planar ROS REP-103 sandbox environment with optional collision enforcement."""

    def __init__(
        self,
        world: Mapping[str, tuple[float, float]],
        sensor_config: ConeSensorConfig,
        start_pose: Pose2D,
        kinematics: KinematicsMode = "holonomic",
        obstacles: Sequence[Obstacle] = (),
        room_bounds: Optional[RoomBounds] = None,
        robot_radius: float = 0.30,
        enforce_collisions: bool = True,
    ) -> None:
        self._world = {k: (float(v[0]), float(v[1])) for k, v in world.items()}
        self._sensor_config = sensor_config
        self._pose = Pose2D(float(start_pose.x), float(start_pose.y), wrap_angle(float(start_pose.theta)))
        self.start_pose = self._pose
        self._kinematics: KinematicsMode = kinematics
        self._obstacles: tuple[Obstacle, ...] = tuple(obstacles)
        self._room_bounds = room_bounds
        self._robot_radius = float(robot_radius)
        self._enforce_collisions = bool(enforce_collisions)
        self._last_collision = False
        self.vy_nonzero_violations = 0
        self.collision_count = 0

    # ------------------------------------------------------------------ RobotEnv

    @property
    def kinematics(self) -> KinematicsMode:
        return self._kinematics

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    def get_pose(self) -> Pose2D:
        return self._pose

    def set_pose(self, pose: Pose2D) -> None:
        self._pose = Pose2D(float(pose.x), float(pose.y), wrap_angle(float(pose.theta)))
        self._last_collision = False

    def last_collision(self) -> bool:
        return self._last_collision

    def collides_at(self, x: float, y: float, radius: Optional[float] = None) -> bool:
        r = self._robot_radius if radius is None else radius
        p = Pose2D(x, y, 0.0)
        for obs in self._obstacles:
            if obstacle_signed_distance(obs, p, r)[0] < 0.0:
                return True
        if self._room_bounds is not None:
            for val, _g in room_bound_signed_distances(self._room_bounds, p, r):
                if val < 0.0:
                    return True
        return False

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
        vx = float(cmd.vx)
        vy = float(cmd.vy)
        omega = float(cmd.omega)
        if self._kinematics == "diff_drive":
            if abs(vy) > 1e-9:
                self.vy_nonzero_violations += 1
            vy = 0.0

        c = math.cos(self._pose.theta)
        s = math.sin(self._pose.theta)
        dx = (c * vx - s * vy) * dt
        dy = (s * vx + c * vy) * dt
        new_x = self._pose.x + dx
        new_y = self._pose.y + dy
        new_theta = wrap_angle(self._pose.theta + omega * dt)

        collided = False
        if self._enforce_collisions and (self._obstacles or self._room_bounds is not None):
            if not self.collides_at(self._pose.x, self._pose.y) and self.collides_at(new_x, new_y):
                new_x, new_y = self._pose.x, self._pose.y
                collided = True
                self.collision_count += 1

        self._last_collision = collided
        self._pose = Pose2D(new_x, new_y, new_theta)
        return (self._pose, collided)

    def close(self) -> None:
        return None

    def __enter__(self) -> "Sim2DEnv":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ OracleGeometryProvider

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        return dict(self._world)

    def get_sensor_config(self) -> ConeSensorConfig:
        return self._sensor_config

    def get_obstacles(self) -> Sequence[Obstacle]:
        return self._obstacles

    def get_room_bounds(self) -> Optional[RoomBounds]:
        return self._room_bounds

    def get_occluder_aabbs_3d(self) -> Sequence[OccluderAABB3D]:
        return ()

    def get_camera_z(self) -> float:
        return 1.0

    # ------------------------------------------------------------------ LocalRangeSensor factory

    def make_range_sensor(
        self,
        cfg: Optional[RangeSensorCfg] = None,
        seed: int = 0,
    ) -> "Sim2DRangeSensor":
        """Create a body-frame 2D rangefinder adapter for this environment."""
        return Sim2DRangeSensor(self, cfg=cfg, seed=seed)


class Sim2DRangeSensor:
    """Body-frame LocalRangeSensor adapter wrapping Sim2DEnv (exposes zero global coords)."""

    def __init__(
        self,
        env: Sim2DEnv,
        cfg: Optional[RangeSensorCfg] = None,
        seed: int = 0,
    ) -> None:
        self._env = env
        self._cfg = cfg if cfg is not None else RangeSensorCfg()
        self._rng = np.random.default_rng(int(seed)) if self._cfg.noise_std > 0.0 else None
        self._cached_pose_key: Optional[tuple[float, float, float]] = None
        self._cached_scan: Optional[RangeScan] = None

    @property
    def max_range(self) -> float:
        return float(self._cfg.max_range)

    def scan(self) -> RangeScan:
        pose = self._env.get_pose()
        if self._rng is None:
            key = (float(pose.x), float(pose.y), float(pose.theta))
            if key == self._cached_pose_key and self._cached_scan is not None:
                return self._cached_scan
            res = raycast_2d_scan(
                pose=pose,
                obstacles=self._env.get_obstacles(),
                room_bounds=self._env.get_room_bounds(),
                cfg=self._cfg,
                rng=None,
            )
            self._cached_pose_key = key
            self._cached_scan = res
            return res
        return raycast_2d_scan(
            pose=pose,
            obstacles=self._env.get_obstacles(),
            room_bounds=self._env.get_room_bounds(),
            cfg=self._cfg,
            rng=self._rng,
        )
