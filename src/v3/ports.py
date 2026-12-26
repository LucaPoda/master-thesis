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
    RoomBounds,
    VelocityCmd,
    View,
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
class StateResolver(Protocol):
    """Maps a qualitative View to a graph NodeID (decouples E3 from aliasing)."""

    def resolve(
        self,
        view: View,
        graph: Any,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "start",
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
        geometry: OracleGeometryProvider,
    ) -> None:
        """Prepare controller internal state for crossing src_view -> dst_view."""
        ...

    def compute_velocity(
        self,
        pose: Pose2D,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        geometry: OracleGeometryProvider,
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
