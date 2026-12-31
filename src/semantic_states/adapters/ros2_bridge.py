"""ROS 2 topic contract, MockROS2Backend (CI/Web), and lazy-rclpy ROS2Backend stub.

CRITICAL: `rclpy` is NEVER imported at module level, so this module imports cleanly
on macOS/CI machines without ROS 2 installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from semantic_states.core.types import (
    BackendCapabilities,
    BackendState,
    ConeSensorConfig,
    KinematicsMode,
    Pose2D,
    RangeScan,
    VelocityCmd,
    VisualObservation,
    wrap_angle,
)


@dataclass(frozen=True)
class ROS2TopicContract:
    """Standard ROS 2 topic names shared between MockROS2Backend and real ROS2Backend."""

    cmd_vel: str = "/cmd_vel"
    odom: str = "/odom"
    scan: str = "/scan"
    camera_rgb: str = "/camera/image_raw"
    command: str = "/semantic_states/command"
    snapshot: str = "/semantic_states/snapshot"
    gt_odom: str = "/ground_truth/odom"

    def as_dict(self) -> dict[str, str]:
        return {
            "cmd_vel": self.cmd_vel,
            "odom": self.odom,
            "scan": self.scan,
            "camera_rgb": self.camera_rgb,
            "command": self.command,
            "snapshot": self.snapshot,
            "gt_odom": self.gt_odom,
        }


class MockROS2Backend:
    """Zero-dependency mock ROS 2 backend matching ROS2TopicContract for CI and Web testing."""

    def __init__(
        self,
        sensor_config: Optional[ConeSensorConfig] = None,
        kinematics: KinematicsMode = "holonomic",
        robot_radius: float = 0.30,
        topics: Optional[ROS2TopicContract] = None,
    ) -> None:
        self._sensor_config = sensor_config or ConeSensorConfig()
        self._kinematics: KinematicsMode = kinematics
        self._robot_radius = float(robot_radius)
        self.topics = topics or ROS2TopicContract()
        self._odom_pose = Pose2D(0.0, 0.0, 0.0)
        self._estop_active = False
        self._last_scan: Optional[RangeScan] = None
        self._last_vis: Optional[VisualObservation] = None
        self.published_cmd_vel: list[tuple[float, float, float]] = []

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_kind="ros2_mock",
            kinematics=self._kinematics,
            supports_teleport=False,
            supports_gt_pose=False,
            supports_occlusion_3d=False,
            supports_camera_rgb=False,
            supports_real_time_estop=True,
        )

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    @property
    def sensor_config(self) -> ConeSensorConfig:
        return self._sensor_config

    def _build_state(self) -> BackendState:
        return BackendState(
            connected=True,
            estop_active=self._estop_active,
            collided=False,
            odom_pose=self._odom_pose,
            range_scan=self._last_scan,
            visual_obs=self._last_vis,
            gt_pose=None,
        )

    def ingest_scan(self, scan: RangeScan) -> None:
        self._last_scan = scan

    def ingest_visual(self, obs: VisualObservation) -> None:
        self._last_vis = obs

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState:
        if self._estop_active:
            self.published_cmd_vel.append((0.0, 0.0, 0.0))
            return self._build_state()
        vx = float(cmd.vx)
        vy = 0.0 if self._kinematics == "diff_drive" else float(cmd.vy)
        omega = float(cmd.omega)
        self.published_cmd_vel.append((vx, vy, omega))
        c = math.cos(self._odom_pose.theta)
        s = math.sin(self._odom_pose.theta)
        self._odom_pose = Pose2D(
            self._odom_pose.x + (c * vx - s * vy) * float(dt),
            self._odom_pose.y + (s * vx + c * vy) * float(dt),
            wrap_angle(self._odom_pose.theta + omega * float(dt)),
        )
        return self._build_state()

    def emergency_stop(self) -> BackendState:
        self._estop_active = True
        self.published_cmd_vel.append((0.0, 0.0, 0.0))
        return self._build_state()

    def clear_estop(self) -> None:
        self._estop_active = False

    def get_odometry(self) -> Pose2D:
        return self._odom_pose

    def get_range_scan(self) -> Optional[RangeScan]:
        return self._last_scan

    def observe_visual(self) -> Optional[VisualObservation]:
        return self._last_vis

    def get_gt_pose(self) -> Optional[Pose2D]:
        return None

    def set_gt_pose(self, pose: Pose2D) -> None:
        raise NotImplementedError("MockROS2Backend does not support GT teleportation")

    def close(self) -> None:
        return None


class ROS2Backend:
    """Lazy-rclpy RobotBackend stub ready for Gazebo Harmonic / LIMO rover deployment."""

    def __init__(
        self,
        node_name: str = "semantic_states_bridge",
        sensor_config: Optional[ConeSensorConfig] = None,
        kinematics: KinematicsMode = "diff_drive",
        robot_radius: float = 0.25,
        topics: Optional[ROS2TopicContract] = None,
    ) -> None:
        self.node_name = node_name
        self._sensor_config = sensor_config or ConeSensorConfig()
        self._kinematics: KinematicsMode = kinematics
        self._robot_radius = float(robot_radius)
        self.topics = topics or ROS2TopicContract()
        self._node = None
        self._cmd_pub = None
        self._estop_active = False
        self._odom_pose = Pose2D(0.0, 0.0, 0.0)
        self._last_scan: Optional[RangeScan] = None
        self._last_vis: Optional[VisualObservation] = None

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_kind="ros2",
            kinematics=self._kinematics,
            supports_teleport=False,
            supports_gt_pose=False,
            supports_occlusion_3d=False,
            supports_camera_rgb=True,
            supports_real_time_estop=True,
        )

    @property
    def robot_radius(self) -> float:
        return self._robot_radius

    @property
    def sensor_config(self) -> ConeSensorConfig:
        return self._sensor_config

    def connect(self) -> None:
        """Lazily import rclpy and bind publishers/subscribers."""
        import rclpy  # type: ignore[import-not-found]
        from geometry_msgs.msg import Twist  # type: ignore[import-not-found]

        if not rclpy.ok():
            rclpy.init(args=None)
        self._node = rclpy.create_node(self.node_name)
        self._cmd_pub = self._node.create_publisher(Twist, self.topics.cmd_vel, 10)

    def _publish_twist(self, vx: float, vy: float, omega: float) -> None:
        if self._cmd_pub is None:
            raise RuntimeError("ROS2Backend is not connected; call connect() inside a ROS 2 environment.")
        from geometry_msgs.msg import Twist  # type: ignore[import-not-found]

        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = 0.0 if self._kinematics == "diff_drive" else float(vy)
        msg.angular.z = float(omega)
        self._cmd_pub.publish(msg)

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState:
        if self._estop_active:
            self._publish_twist(0.0, 0.0, 0.0)
        else:
            self._publish_twist(cmd.vx, cmd.vy, cmd.omega)
        return BackendState(
            connected=self._node is not None,
            estop_active=self._estop_active,
            collided=False,
            odom_pose=self._odom_pose,
            range_scan=self._last_scan,
            visual_obs=self._last_vis,
            gt_pose=None,
        )

    def emergency_stop(self) -> BackendState:
        self._estop_active = True
        if self._cmd_pub is not None:
            self._publish_twist(0.0, 0.0, 0.0)
        return BackendState(
            connected=self._node is not None,
            estop_active=True,
            collided=False,
            odom_pose=self._odom_pose,
            range_scan=self._last_scan,
            visual_obs=self._last_vis,
            gt_pose=None,
        )

    def get_odometry(self) -> Pose2D:
        return self._odom_pose

    def get_range_scan(self) -> Optional[RangeScan]:
        return self._last_scan

    def observe_visual(self) -> Optional[VisualObservation]:
        return self._last_vis

    def get_gt_pose(self) -> Optional[Pose2D]:
        return None

    def set_gt_pose(self, pose: Pose2D) -> None:
        raise NotImplementedError("ROS2Backend does not support GT teleportation")

    def close(self) -> None:
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
            self._cmd_pub = None


__all__ = ["MockROS2Backend", "ROS2Backend", "ROS2TopicContract"]
