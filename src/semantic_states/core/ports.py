"""Hexagonal port definitions (typing.Protocol) for Semantic States v4."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Optional, Protocol, Sequence, runtime_checkable

from semantic_states.core.types import (
    BackendCapabilities,
    BackendState,
    CommandAck,
    CommandResult,
    ConeSensorConfig,
    ExplorationReport,
    InferenceResult,
    KinematicsMode,
    NavOutcome,
    NavPlan,
    NodeID,
    ObservationEvent,
    Obstacle,
    OccluderAABB3D,
    Pose2D,
    ProbeScore,
    QSRBeliefSummary,
    RangeScan,
    RobotCommand,
    RoomBounds,
    SalienceConfig,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
)


@runtime_checkable
class RobotEnv(Protocol):
    """Minimal robot environment port (Sim2D, Panda3D, Gazebo, or real hardware)."""

    @property
    def kinematics(self) -> KinematicsMode:
        ...

    @property
    def robot_radius(self) -> float:
        ...

    def get_pose(self) -> Pose2D:
        ...

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
        ...

    def set_pose(self, pose: Pose2D) -> None:
        ...

    def last_collision(self) -> bool:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class RobotBackend(Protocol):
    """Unified backend contract shared by Sim2DBackend, Panda3DBackend, and ROS2Backend."""

    @property
    def capabilities(self) -> BackendCapabilities:
        ...

    @property
    def robot_radius(self) -> float:
        ...

    @property
    def sensor_config(self) -> ConeSensorConfig:
        ...

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState:
        ...

    def emergency_stop(self) -> BackendState:
        ...

    def get_odometry(self) -> Pose2D:
        ...

    def get_range_scan(self) -> Optional[RangeScan]:
        ...

    def observe_visual(self) -> Optional[VisualObservation]:
        ...

    def get_gt_pose(self) -> Optional[Pose2D]:
        ...

    def set_gt_pose(self, pose: Pose2D) -> None:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class CommandBus(Protocol):
    """Unified command bus connecting CLI / Web / ROS 2 to the runtime."""

    def submit(self, cmd: RobotCommand) -> CommandAck:
        ...

    def cancel_active(self, reason: str = "estop") -> None:
        ...

    def poll_next(self) -> Optional[RobotCommand]:
        ...

    def complete(self, result: CommandResult) -> None:
        ...

    def get_result(self, cmd_id: str) -> Optional[CommandResult]:
        ...


@runtime_checkable
class LocalPoseProvider(Protocol):
    """Relative odometry pose port in the local `odom` frame."""

    def get_pose(self) -> Pose2D:
        ...

    def update(self, cmd: VelocityCmd, dt: float, collided: bool = False) -> Pose2D:
        ...

    def reset(self, pose: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> None:
        ...


@runtime_checkable
class LocalRangeSensor(Protocol):
    """Body-frame 2D planar rangefinder port (mirrors sensor_msgs/LaserScan)."""

    @property
    def max_range(self) -> float:
        ...

    def scan(self) -> RangeScan:
        ...


@runtime_checkable
class LocalGeometryProvider(Protocol):
    """Geometry interface consumed only by analytical comparison controllers."""

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        ...

    def get_sensor_config(self) -> ConeSensorConfig:
        ...

    def get_obstacles(self) -> Sequence[Obstacle]:
        ...

    def get_room_bounds(self) -> Optional[RoomBounds]:
        ...


@runtime_checkable
class OracleGeometryProvider(Protocol):
    """Ground-truth geometric oracle strictly isolated to evaluation & analytical controls."""

    def get_object_positions(self) -> Mapping[str, tuple[float, float]]:
        ...

    def get_sensor_config(self) -> ConeSensorConfig:
        ...

    def get_obstacles(self) -> Sequence[Obstacle]:
        ...

    def get_room_bounds(self) -> Optional[RoomBounds]:
        ...

    def get_occluder_aabbs_3d(self) -> Sequence[OccluderAABB3D]:
        ...

    def get_camera_z(self) -> float:
        ...


@runtime_checkable
class QualitativeSensor(Protocol):
    """Qualitative sensor port turning backend state into z = (V, R)."""

    @property
    def sensor_config(self) -> ConeSensorConfig:
        ...

    @property
    def is_noisy(self) -> bool:
        ...

    def observe(self, backend: Any) -> View:
        ...

    def observe_visual(self, backend: Any) -> Optional[VisualObservation]:
        ...

    def reset(self) -> None:
        ...


@runtime_checkable
class EgocentricVisualSensor(Protocol):
    """Layer-1 camera-frame visual sensor producing instantaneous (bearing, relative depth)."""

    last_visual: Optional[VisualObservation]

    def observe_visual(self, env: Any) -> VisualObservation:
        ...


@runtime_checkable
class DepthOrderEstimator(Protocol):
    """Ephemeral relative depth estimator (e.g. motion parallax); discards internal rho_hat."""

    def update(self, odom_pose: Pose2D, vis_obs: VisualObservation, dt: float) -> dict[tuple[str, str], int]:
        ...

    def reset(self) -> None:
        ...


@runtime_checkable
class StateResolver(Protocol):
    """Maps a qualitative View to a graph NodeID (decouples E3 from perceptual aliasing)."""

    def resolve(
        self,
        view: View,
        graph: Any,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "start",
        obs_seq: Optional[int] = None,
    ) -> NodeID:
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
        ...


@runtime_checkable
class QSRInferenceEngine(Protocol):
    """Metric-free engine mapping O_{0:t} into the 5-class QSR taxonomy."""

    def reset(self, landmark_ids: Sequence[str], cone_cfg: ConeSensorConfig) -> None:
        ...

    def update(
        self,
        history: Sequence[ObservationEvent],
        confirmed_views: Mapping[NodeID, View],
        blocked_edges: set[tuple[NodeID, Wall]],
        salience_cfg: SalienceConfig,
    ) -> InferenceResult:
        ...

    def belief_summary(self) -> QSRBeliefSummary:
        ...


@runtime_checkable
class ProbeSelector(Protocol):
    """Selects the next information-seeking probe e* = argmax U(e)."""

    def rank_probes(
        self,
        u_cur: NodeID,
        graph: Any,
        inference: QSRInferenceEngine,
        criterion: Literal["ig", "vss", "emc", "bald"] = "bald",
    ) -> list[ProbeScore]:
        ...

    def select_best(
        self,
        u_cur: NodeID,
        graph: Any,
        inference: QSRInferenceEngine,
        tau_stop: float,
        criterion: Literal["ig", "vss", "emc", "bald"] = "bald",
    ) -> Optional[ProbeScore]:
        ...


@runtime_checkable
class Navigator(Protocol):
    """Symbolic planner/executor over CONF U CERT with lazy on-demand verification."""

    def plan(self, u_cur: NodeID, goal_nodes: set[NodeID], graph: Any) -> Optional[NavPlan]:
        ...

    def navigate(
        self,
        u_cur: NodeID,
        goal_nodes: set[NodeID],
        history: list[ObservationEvent],
        graph: Any,
        inference: Optional[QSRInferenceEngine] = None,
        max_replans: int = 10,
    ) -> NavOutcome:
        ...


@runtime_checkable
class Explorer(Protocol):
    """Autonomous or baseline exploration strategy building StateGraph."""

    def explore(self, agent: Any) -> ExplorationReport:
        ...
