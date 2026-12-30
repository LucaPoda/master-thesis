"""Local relative odometry providers in ROS REP-103 (`odom` frame).

Pure Python + NumPy (zero simulator or ROS imports). Designed so ROS 2 integration
needs only a thin wrapper feeding `nav_msgs/Odometry` into `ExternalOdometry`.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from v3.config import OdomProfileCfg
from v3.types import Pose2D, VelocityCmd, wrap_angle


class LocalOdometry:
    """Dead-reckoning local odometry starting at (0, 0, 0) with configurable drift."""

    def __init__(
        self,
        profile: Optional[OdomProfileCfg] = None,
        seed: int = 0,
        start_pose: Pose2D = Pose2D(0.0, 0.0, 0.0),
    ) -> None:
        self.profile: OdomProfileCfg = profile if profile is not None else OdomProfileCfg(name="zero")
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._pose = Pose2D(float(start_pose.x), float(start_pose.y), wrap_angle(float(start_pose.theta)))
        self.total_distance_m: float = 0.0
        self.total_rotation_rad: float = 0.0
        # Draw deterministic sign for scale bias when bias is non-zero
        if self.profile.lin_bias_scale != 0.0 or self.profile.ang_bias_scale != 0.0:
            self._lin_bias = float(self._rng.uniform(-self.profile.lin_bias_scale, self.profile.lin_bias_scale))
            self._ang_bias = float(self._rng.uniform(-self.profile.ang_bias_scale, self.profile.ang_bias_scale))
        else:
            self._lin_bias = 0.0
            self._ang_bias = 0.0

    def get_pose(self) -> Pose2D:
        return self._pose

    def reset(self, pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._pose = Pose2D(float(pose.x), float(pose.y), wrap_angle(float(pose.theta)))
        self.total_distance_m = 0.0
        self.total_rotation_rad = 0.0

    def snapshot(self) -> tuple[Pose2D, float, float]:
        return (self._pose, self.total_distance_m, self.total_rotation_rad)

    def restore(self, state: tuple[Pose2D, float, float]) -> None:
        self._pose, self.total_distance_m, self.total_rotation_rad = state

    def update(self, cmd: VelocityCmd, dt: float, collided: bool = False) -> Pose2D:
        dt_f = float(dt)
        if collided:
            dx_b = 0.0
            dy_b = 0.0
        else:
            dx_b = float(cmd.vx) * dt_f
            dy_b = float(cmd.vy) * dt_f
        dth = float(cmd.omega) * dt_f

        ds = math.hypot(dx_b, dy_b)
        self.total_distance_m += ds
        self.total_rotation_rad += abs(dth)

        if self.profile.is_zero:
            c = math.cos(self._pose.theta)
            s = math.sin(self._pose.theta)
            new_x = self._pose.x + (c * dx_b - s * dy_b)
            new_y = self._pose.y + (s * dx_b + c * dy_b)
            new_th = wrap_angle(self._pose.theta + dth)
            self._pose = Pose2D(new_x, new_y, new_th)
            return self._pose

        # Drift model: scale bias + random walk variance proportional to traveled |ds|, |dth|
        if ds > 1e-12:
            sqrt_ds = math.sqrt(ds)
            sigma_lin = self.profile.lin_std_per_sqrt_m * sqrt_ds
            dx_b = dx_b * (1.0 + self._lin_bias) + float(self._rng.normal(0.0, sigma_lin))
            dy_b = dy_b * (1.0 + self._lin_bias) + float(self._rng.normal(0.0, sigma_lin))
        if abs(dth) > 1e-12 or ds > 1e-12:
            sigma_ang = math.sqrt(
                (self.profile.ang_std_per_sqrt_rad ** 2) * abs(dth)
                + (self.profile.ang_from_trans_std ** 2) * ds
            )
            dth = dth * (1.0 + self._ang_bias) + (
                float(self._rng.normal(0.0, sigma_ang)) if sigma_ang > 0.0 else 0.0
            )

        th_mid = self._pose.theta + 0.5 * dth
        c = math.cos(th_mid)
        s = math.sin(th_mid)
        new_x = self._pose.x + (c * dx_b - s * dy_b)
        new_y = self._pose.y + (s * dx_b + c * dy_b)
        new_th = wrap_angle(self._pose.theta + dth)
        self._pose = Pose2D(new_x, new_y, new_th)
        return self._pose


class ExternalOdometry:
    """Thin ROS-ready odometry sink fed externally from `nav_msgs/Odometry`."""

    def __init__(self, initial_pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        self._pose = Pose2D(
            float(initial_pose.x),
            float(initial_pose.y),
            wrap_angle(float(initial_pose.theta)),
        )

    def ingest_pose(self, pose: Pose2D) -> None:
        self._pose = Pose2D(float(pose.x), float(pose.y), wrap_angle(float(pose.theta)))

    def get_pose(self) -> Pose2D:
        return self._pose

    def update(self, cmd: VelocityCmd, dt: float, collided: bool = False) -> Pose2D:
        _ = (cmd, dt, collided)
        return self._pose

    def reset(self, pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        self.ingest_pose(pose)


class LegacyEnvPoseProvider:
    """Backward-compatible v3.0 pose provider delegating directly to RobotEnv.

    Used strictly when SemanticAgent is instantiated without an explicit pose_provider.
    """

    def __init__(self, robot_env: object) -> None:
        self._robot_env = robot_env

    def get_pose(self) -> Pose2D:
        return self._robot_env.get_pose()  # type: ignore[attr-defined]

    def update(self, cmd: VelocityCmd, dt: float, collided: bool = False) -> Pose2D:
        _ = (cmd, dt, collided)
        return self._robot_env.get_pose()  # type: ignore[attr-defined]

    def reset(self, pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        self._robot_env.set_pose(pose)  # type: ignore[attr-defined]

    def snapshot(self) -> Pose2D:
        return self._robot_env.get_pose()  # type: ignore[attr-defined]

    def restore(self, state: Pose2D) -> None:
        self._robot_env.set_pose(state)  # type: ignore[attr-defined]


def transform_odom_to_world(start_world_pose: Pose2D, odom_pose: Pose2D) -> Pose2D:
    """Transform a pose from local `odom` frame to world frame given initial world pose."""
    c = math.cos(start_world_pose.theta)
    s = math.sin(start_world_pose.theta)
    wx = start_world_pose.x + c * odom_pose.x - s * odom_pose.y
    wy = start_world_pose.y + s * odom_pose.x + c * odom_pose.y
    wth = wrap_angle(start_world_pose.theta + odom_pose.theta)
    return Pose2D(wx, wy, wth)


def transform_point_odom_to_world(
    start_world_pose: Pose2D,
    pt_odom: tuple[float, float],
) -> tuple[float, float]:
    """Transform a 2D point from local `odom` frame to world frame."""
    c = math.cos(start_world_pose.theta)
    s = math.sin(start_world_pose.theta)
    return (
        start_world_pose.x + c * pt_odom[0] - s * pt_odom[1],
        start_world_pose.y + s * pt_odom[0] + c * pt_odom[1],
    )


def rotate_cov_2x2(
    cov: Sequence[Sequence[float]],
    theta_rad: float,
) -> list[float]:
    """Rotate symmetric 2x2 covariance from `odom` frame into world frame.

    Returns compact symmetric entries `[w00, w01, w11]` of R(theta) * Sigma * R(theta)^T.
    """
    a = float(cov[0][0])
    b = float(cov[0][1])
    d = float(cov[1][1])
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    cc = c * c
    ss = s * s
    cs = c * s
    w00 = cc * a - 2.0 * cs * b + ss * d
    w01 = cs * (a - d) + (cc - ss) * b
    w11 = ss * a + 2.0 * cs * b + cc * d
    return [round(w00, 6), round(w01, 6), round(w11, 6)]


def compute_body_landmark_rmse(
    odom_pose: Pose2D,
    true_world_pose: Pose2D,
    est_positions_odom: Mapping[str, tuple[float, float]],
    true_positions_world: Mapping[str, tuple[float, float]],
) -> Optional[float]:
    """RMSE (meters) of estimated landmarks in the robot body frame vs true world landmarks."""
    sq_errs: list[float] = []
    for oid, (tx, ty) in true_positions_world.items():
        pe = est_positions_odom.get(oid)
        if pe is None:
            continue
        eb = odom_pose.to_body((float(pe[0]), float(pe[1])))
        tb = true_world_pose.to_body((float(tx), float(ty)))
        dx = eb[0] - tb[0]
        dy = eb[1] - tb[1]
        sq_errs.append(dx * dx + dy * dy)
    if not sq_errs:
        return None
    return math.sqrt(sum(sq_errs) / len(sq_errs))
