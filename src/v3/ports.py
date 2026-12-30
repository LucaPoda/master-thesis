"""Hexagonal port definitions (typing.Protocol) for Semantic States v3.0.

Static isolation contract:
  - Metric-free modules (walls, graph, planner, explorer, agent) MUST NOT import
    OracleGeometryProvider or any simulator adapter.
  - Only v3.0 GT-assisted modules (se2_cells, controllers, gt_graph, sensors.oracle,
    adapters) depend on OracleGeometryProvider.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

from v3.types import (
    ConeSensorConfig,
    ExplorationReport,
    KinematicsMode,
    NodeID,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
)

Obstacle = ObstacleCircle | ObstacleBox
OccluderAABB3D = tuple[str, tuple[float, float, float], tuple[float, float, float]]


@runtime_checkable
class RobotEnv(Protocol):
    """Minimal robot environment port (2D sandbox, Panda3D, Gazebo, or real hardware)."""

    @property
    def kinematics(self) -> KinematicsMode:
        """Kinematic mode supported by the robot ('holonomic' or 'diff_drive')."""
        ...

    @property
    def robot_radius(self) -> float:
        """Physical planar footprint radius in meters."""
        ...

    def get_pose(self) -> Pose2D:
        """Return current pose (x, y, theta) in ROS REP-103."""
        ...

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
        """Apply body-frame velocity command over dt seconds.

        Returns (new_pose, collided).
        """
        ...

    def set_pose(self, pose: Pose2D) -> None:
        """Teleport the robot to pose (used for benchmark setup and unit tests)."""
        ...

    def last_collision(self) -> bool:
        """Return True if the last motion step hit a wall or obstacle."""
        ...

    def close(self) -> None:
        """Release any simulator or hardware resources."""
        ...


@runtime_checkable
class LocalPoseProvider(Protocol):
    """Relative odometry pose port in the local `odom` frame (starts at (0, 0, 0)).

    ROS 2 mapping: thin wrapper feeding nav_msgs/Odometry into ExternalOdometry.
    """

    def get_pose(self) -> Pose2D:
        """Return current pose (x, y, theta) in the local `odom` frame."""
        ...

    def update(self, cmd: VelocityCmd, dt: float, collided: bool = False) -> Pose2D:
        """Advance odometry using body-frame command and contact flag."""
        ...

    def reset(self, pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        """Reset local odometry origin."""
        ...


@runtime_checkable
class LocalRangeSensor(Protocol):
    """Body-frame 2D planar rangefinder port (mirrors sensor_msgs/LaserScan).

    ROS 2 mapping: thin wrapper feeding /scan into ExternalRangeSensor.
    """

    @property
    def max_range(self) -> float:
        """Maximum effective range in meters."""
        ...

    def scan(self) -> RangeScan:
        """Return current RangeScan expressed strictly in the robot body frame."""
        ...


@runtime_checkable
class LocalGeometryProvider(Protocol):
    """Geometry interface consumed by SE2CellModel and CellController.

    OracleGeometryProvider is a structural subtype (used only in legacy v3.0 mode),
    while EstimatedGeometryProvider implements this port in the local `odom` frame.
    """

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        """Return mapping obj_id -> (x, y) in the controller's active frame."""
        ...

    def get_sensor_config(self) -> ConeSensorConfig:
        """Return truncated-cone sensor parameters."""
        ...

    def get_obstacles(self) -> Sequence[Obstacle]:
        """Return solid planar obstacles (empty when using LocalRangeSensor CBFs)."""
        ...

    def get_room_bounds(self) -> Optional[RoomBounds]:
        """Return interior room bounds, or None if unavailable/unbounded."""
        ...


@runtime_checkable
class OracleGeometryProvider(Protocol):
    """Ground-truth geometric oracle used strictly in v3.0 (replaced in v3.1)."""

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        """Return mapping obj_id -> (x, y) in ROS REP-103."""
        ...

    def get_sensor_config(self) -> ConeSensorConfig:
        """Return truncated-cone sensor parameters."""
        ...

    def get_obstacles(self) -> Sequence[Obstacle]:
        """Return all solid planar obstacles (including out-of-FOV objects)."""
        ...

    def get_room_bounds(self) -> Optional[RoomBounds]:
        """Return interior room bounds, or None if unbounded."""
        ...

    def get_occluder_aabbs_3d(self) -> Sequence[OccluderAABB3D]:
        """Return 3D AABBs (obj_id, min_xyz, max_xyz) for 3D ray-occlusion tests."""
        ...

    def get_camera_z(self) -> float:
        """Return optical camera height in meters."""
        ...


@runtime_checkable
class QualitativeSensor(Protocol):
    """Qualitative sensor port turning environment state into z = (V, R)."""

    @property
    def sensor_config(self) -> ConeSensorConfig:
        """Return cone sensor geometry parameters."""
        ...

    def observe(self, env: RobotEnv) -> View:
        """Produce qualitative observation View(visible, relations) at current pose."""
        ...


@runtime_checkable
class EgocentricVisualSensor(Protocol):
    """Layer-1 camera-frame visual sensor producing instantaneous (bearing, relative depth)."""

    last_visual: Optional[VisualObservation]

    def observe_visual(self, env: RobotEnv) -> VisualObservation:
        """Produce instantaneous VisualObservation strictly over currently visible objects."""
        ...


@runtime_checkable
class StateResolver(Protocol):
    """Maps a qualitative View to a graph NodeID (decouples E3 from aliasing)."""

    def resolve(
        self,
        view: View,
        graph: Any,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "start",
        obs_seq: Optional[int] = None,
    ) -> NodeID:
        """Return existing NodeID or create a new NodeID in graph for view."""
        ...


@runtime_checkable
class CellController(Protocol):
    """Intra-cell feedback controller driving edge crossing u -> v."""

    last_phase: str
    last_potential: float
    last_min_clearance: float
    is_stalled: bool

    def reset_edge(
        self,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        pose: Pose2D,
        geometry: LocalGeometryProvider,
    ) -> None:
        """Prepare controller internal state for crossing src_view -> dst_view."""
        ...

    def compute_velocity(
        self,
        pose: Pose2D,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        geometry: LocalGeometryProvider,
        dt: float,
    ) -> VelocityCmd:
        """Compute body-frame REP-103 velocity command toward the shared face F_uv."""
        ...


@runtime_checkable
class Explorer(Protocol):
    """Autonomous or baseline exploration strategy building agent.graph."""

    def explore(self, agent: Any) -> ExplorationReport:
        """Execute exploration manoeuvres on agent and return an ExplorationReport."""
        ...
