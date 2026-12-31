"""Pure-Python 2D simulation adapter implementing RobotBackend, RobotEnv, and OracleGeometryProvider."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from semantic_states.core.types import (
    BackendCapabilities,
    BackendState,
    ConeSensorConfig,
    KinematicsMode,
    Obstacle,
    OccluderAABB3D,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    VisualObservation,
    wrap_angle,
)
from semantic_states.math.barriers import obstacle_signed_distance, room_bound_signed_distances
from semantic_states.math.cone import observe_at_pose
from semantic_states.math.se2 import raycast_2d_scan


class Sim2DBackend:
    """Planar ROS REP-103 sandbox backend with collision enforcement and E-Stop support."""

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
        range_num_beams: int = 72,
        range_max_range: float = 2.5,
    ) -> None:
        self._world = {str(k): (float(v[0]), float(v[1])) for k, v in world.items()}
        self._sensor_config = sensor_config
        self._pose = Pose2D(float(start_pose.x), float(start_pose.y), wrap_angle(float(start_pose.theta)))
        self.start_pose = self._pose
        self._odom_pose = Pose2D(0.0, 0.0, 0.0)
        self._kinematics: KinematicsMode = kinematics
        self._obstacles: tuple[Obstacle, ...] = tuple(obstacles)
        self._room_bounds = room_bounds
        self._robot_radius = float(robot_radius)
        self._enforce_collisions = bool(enforce_collisions)
        self._range_num_beams = int(range_num_beams)
        self._range_max_range = float(range_max_range)
        self._last_collision = False
        self._estop_active = False
        self._vis_seq = 0
        self.vy_nonzero_violations = 0
        self.collision_count = 0

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_kind="sim2d",
            kinematics=self._kinematics,
            supports_teleport=True,
            supports_gt_pose=True,
            supports_occlusion_3d=False,
            supports_camera_rgb=False,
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

    def _collides_at(self, x: float, y: float, radius: Optional[float] = None) -> bool:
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

    def _build_state(self) -> BackendState:
        return BackendState(
            connected=True,
            estop_active=self._estop_active,
            collided=self._last_collision,
            odom_pose=self._odom_pose,
            range_scan=self.get_range_scan(),
            visual_obs=self.observe_visual(),
            gt_pose=self._pose,
        )

    def _integrate(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
        if self._estop_active:
            return (self._pose, False)
        vx = float(cmd.vx)
        vy = float(cmd.vy)
        omega = float(cmd.omega)
        if self._kinematics == "diff_drive":
            if abs(vy) > 1e-9:
                self.vy_nonzero_violations += 1
            vy = 0.0

        c = math.cos(self._pose.theta)
        s = math.sin(self._pose.theta)
        new_x = self._pose.x + (c * vx - s * vy) * dt
        new_y = self._pose.y + (s * vx + c * vy) * dt
        new_theta = wrap_angle(self._pose.theta + omega * dt)

        collided = False
        if self._enforce_collisions and (self._obstacles or self._room_bounds is not None):
            if not self._collides_at(self._pose.x, self._pose.y) and self._collides_at(new_x, new_y):
                new_x, new_y = self._pose.x, self._pose.y
                collided = True
                self.collision_count += 1

        if not collided:
            co = math.cos(self._odom_pose.theta)
            so = math.sin(self._odom_pose.theta)
            self._odom_pose = Pose2D(
                self._odom_pose.x + (co * vx - so * vy) * dt,
                self._odom_pose.y + (so * vx + co * vy) * dt,
                wrap_angle(self._odom_pose.theta + omega * dt),
            )
        else:
            self._odom_pose = Pose2D(
                self._odom_pose.x,
                self._odom_pose.y,
                wrap_angle(self._odom_pose.theta + omega * dt),
            )

        self._last_collision = collided
        self._pose = Pose2D(new_x, new_y, new_theta)
        return (self._pose, collided)

    # ------------------------------------------------------------------ RobotBackend

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState:
        self._integrate(cmd, float(dt))
        return self._build_state()

    def emergency_stop(self) -> BackendState:
        self._estop_active = True
        return self._build_state()

    def clear_estop(self) -> None:
        self._estop_active = False

    def get_odometry(self) -> Pose2D:
        return self._odom_pose

    def get_range_scan(self) -> Optional[RangeScan]:
        return raycast_2d_scan(
            pose=self._pose,
            obstacles=self._obstacles,
            room_bounds=self._room_bounds,
            num_beams=self._range_num_beams,
            max_range=self._range_max_range,
        )

    def observe_visual(self) -> Optional[VisualObservation]:
        self._vis_seq += 1
        _view, dets = observe_at_pose(self._world, self._pose, self._sensor_config)
        return VisualObservation(
            detections=dets,
            alpha=float(self._sensor_config.alpha),
            r_min=float(self._sensor_config.r_min),
            r_max=float(self._sensor_config.r_max),
            seq=self._vis_seq,
        )

    def get_gt_pose(self) -> Optional[Pose2D]:
        return self._pose

    def set_gt_pose(self, pose: Pose2D) -> None:
        self._pose = Pose2D(float(pose.x), float(pose.y), wrap_angle(float(pose.theta)))
        self._last_collision = False
        self._estop_active = False

    # ------------------------------------------------------------------ RobotEnv compatibility

    def get_pose(self) -> Pose2D:
        return self._pose

    def set_pose(self, pose: Pose2D) -> None:
        self.set_gt_pose(pose)

    def last_collision(self) -> bool:
        return self._last_collision

    def close(self) -> None:
        return None

    def __enter__(self) -> "Sim2DBackend":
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


__all__ = ["Sim2DBackend"]
