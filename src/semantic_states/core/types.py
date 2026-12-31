"""Core immutable value types for Semantic States v4 (ROS REP-103 everywhere).

Coordinate convention:
  - +X: forward
  - +Y: left
  - theta: heading in radians, CCW positive from +X
  - body velocity: (vx forward, vy left, omega CCW)

Note: Zero persistent landmark centroid types exist in this module by design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Mapping, NamedTuple, Optional, Sequence

NodeID = int

LEFT_OF = "left_of"
IN_FRONT_OF = "in_front_of"

PrimitiveKind = Literal["start", "rot", "trans", "holonomic"]
EventKind = Literal["start", "rot", "trans", "blocked"]
WallKind = Literal[
    "rmax",
    "rmin",
    "cone_plus",
    "cone_minus",
    "visibility",
    "left_of",
    "in_front_of",
]
KinematicsMode = Literal["holonomic", "diff_drive"]
EdgeCategory = Literal["visibility", "relation", "mixed", "none"]
BackendKind = Literal["sim2d", "panda3d", "ros2_mock", "ros2"]
CommandType = Literal[
    "teleop",
    "estop",
    "single_hop",
    "sweep_360",
    "fast_tour",
    "active_probe_step",
    "run_active_qsr",
    "lazy_navigate",
    "pause",
    "resume",
    "step",
    "set_speed",
    "reset",
]
CommandSource = Literal["web", "cli", "script", "ros2"]
ViewKey = tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class StateClass(str, Enum):
    """Formal 5-class taxonomy separating Level 1 (free-plane) and Level 2 (physical)."""

    CONF = "CONF"  # Physically observed in O_{0:t}
    CERT = "CERT"  # Present in all h in H_t (usable for lazy navigation)
    HYP = "HYP"    # Present only in a subset of H_t (candidate for active probing)
    IMP = "IMP"    # Absent in all h in H_t (pruned at Level 1)
    BLK = "BLK"    # Physically blocked or out-of-range (Level 2 only)


class Pose2D(NamedTuple):
    """Planar pose (x, y, theta) in ROS REP-103 coordinates (radians CCW)."""

    x: float
    y: float
    theta: float

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)

    def to_body(self, p: tuple[float, float]) -> tuple[float, float]:
        """Transform a world point p into the robot body frame (forward, left)."""
        dx = p[0] - self.x
        dy = p[1] - self.y
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        return (c * dx + s * dy, -s * dx + c * dy)

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return wrap_angle(angle)


class VelocityCmd(NamedTuple):
    """Body-frame velocity command in ROS REP-103 (+vx forward, +vy left, +omega CCW)."""

    vx: float
    vy: float
    omega: float


@dataclass(frozen=True)
class ConeSensorConfig:
    """Truncated cone sensor parameters in the robot body frame."""

    r_min: float = 1.0
    r_max: float = 4.2
    alpha: float = math.radians(45.0)

    def __post_init__(self) -> None:
        if not (0.0 < self.r_min < self.r_max):
            raise ValueError(
                f"ConeSensorConfig requires 0 < r_min < r_max, got r_min={self.r_min}, r_max={self.r_max}"
            )
        if not (0.0 < self.alpha <= math.pi + 1e-9):
            raise ValueError(f"ConeSensorConfig requires 0 < alpha <= pi, got alpha={self.alpha}")


@dataclass(frozen=True)
class ObstacleCircle:
    """Circular planar obstacle."""

    name: str
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned rectangular planar obstacle."""

    name: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float


Obstacle = ObstacleCircle | ObstacleBox
OccluderAABB3D = tuple[str, tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class RoomBounds:
    """Interior planar room boundaries [min_x, max_x] x [min_y, max_y]."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float


class Relation(NamedTuple):
    """Directed egocentric qualitative relation: `a kind b`."""

    kind: str
    a: str
    b: str


class View(NamedTuple):
    """Qualitative observation z = (V, R)."""

    visible: frozenset[str]
    relations: frozenset[Relation]

    def has_relation(self, kind: str, a: str, b: str) -> bool:
        return Relation(kind, a, b) in self.relations

    def left_order(self) -> tuple[str, ...]:
        """Return visible objects sorted left-to-right."""
        ids = sorted(self.visible)
        if len(ids) <= 1:
            return tuple(ids)
        wins = {i: 0 for i in ids}
        for r in self.relations:
            if r.kind == LEFT_OF and r.a in wins and r.b in wins:
                wins[r.a] += 1
        return tuple(sorted(ids, key=lambda i: (-wins[i], i)))

    def front_order(self) -> tuple[str, ...]:
        """Return visible objects sorted near-to-far."""
        ids = sorted(self.visible)
        if len(ids) <= 1:
            return tuple(ids)
        wins = {i: 0 for i in ids}
        for r in self.relations:
            if r.kind == IN_FRONT_OF and r.a in wins and r.b in wins:
                wins[r.a] += 1
        return tuple(sorted(ids, key=lambda i: (-wins[i], i)))

    def canonical_key(self) -> ViewKey:
        """Deterministic JSON-safe canonical representation."""
        vis = tuple(sorted(self.visible))
        rels = tuple(sorted((r.kind, r.a, r.b) for r in self.relations))
        return (vis, rels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "visible": sorted(self.visible),
            "relations": sorted([r.kind, r.a, r.b] for r in self.relations),
        }


def make_wall(kind: str, a: str, b: str = "") -> "Wall":
    """Build a canonical Wall (for relation walls, enforce a < b)."""
    if b and a > b:
        return Wall(kind, b, a)
    return Wall(kind, a, b)


class Wall(NamedTuple):
    """Identifier of a visibility or relation wall (canonical ordering a < b for relations)."""

    kind: str
    a: str
    b: str = ""

    def canonical(self) -> "Wall":
        if self.b and self.a > self.b:
            return Wall(self.kind, self.b, self.a)
        return self

    @property
    def is_relation(self) -> bool:
        return self.kind in (LEFT_OF, IN_FRONT_OF) and self.b != ""

    @property
    def is_visibility(self) -> bool:
        return not self.is_relation


@dataclass(frozen=True)
class InvarianceViolation:
    """Non-destructive record of a violated qualitative invariance rule (R1-R3, E2)."""

    rule: str
    message: str
    z0: View
    z1: View
    primitive_kind: str


@dataclass(frozen=True)
class WallDeductionResult:
    """Symbolic wall deduction output from z0 -> z1 and primitive metadata."""

    walls: tuple[Wall, ...]
    violations: tuple[InvarianceViolation, ...]
    edge_category: EdgeCategory


@dataclass(frozen=True)
class Event:
    """Detected qualitative state transition event."""

    trace_index: int
    wall: Wall
    all_walls: tuple[Wall, ...]
    kind: str
    src: NodeID
    dst: NodeID
    sign: int = 0
    violations: tuple[InvarianceViolation, ...] = ()


@dataclass(frozen=True)
class ObservationEvent:
    """Consolidated event recorded in the QSR observation log O_{0:t}."""

    seq: int
    kind: EventKind
    src: NodeID
    wall: Optional[Wall]
    dst: Optional[NodeID]
    obs: Optional[View]
    raw_sign: int = 0
    ts: float = 0.0


@dataclass(frozen=True)
class SweepCluster:
    """Connected component of states linked strictly by R1 rotation arcs (shared base q_r)."""

    cluster_id: int
    node_ids: tuple[NodeID, ...]
    partial_sigma: tuple[tuple[str, str, int], ...]
    partial_tau: tuple[tuple[str, str, int], ...]
    covisible_sets: tuple[frozenset[str], ...]
    cyclic_bearing_order: tuple[str, ...]


@dataclass(frozen=True)
class SalienceConfig:
    """Stratified dynamic salience config without hard Top-K object dropping."""

    keep_all_presence: bool = True
    k_left: Optional[int] = 6
    k_front: Optional[int] = 4
    min_depth_margin_m: float = 0.15


@dataclass(frozen=True)
class Level2Feasibility:
    """Physical Level-2 feasibility annotation (never propagated into Level-1 H_t)."""

    inscribed_radius_est: Optional[float]
    in_range_prob: float
    nyquist_prob: float
    physically_blocked: bool
    weight: float


@dataclass(frozen=True)
class TraceEntry:
    """Single logged robot pose and semantic state."""

    pose: Pose2D
    kind: str
    node: NodeID
    collided: bool = False
    potential: Optional[float] = None
    min_obstacle_clearance: Optional[float] = None


GoalPredicate = Callable[[NodeID, View], bool]


class StateGoal:
    """Navigation goal targeting a specific graph NodeID."""

    def __init__(self, node_id: NodeID) -> None:
        self.node_id = int(node_id)

    def __call__(self, node_id: NodeID, view: View) -> bool:
        return node_id == self.node_id

    def __repr__(self) -> str:
        return f"StateGoal({self.node_id})"


def make_goal(spec: Any) -> GoalPredicate:
    """Construct a GoalPredicate from a dict spec, StateGoal, NodeID, or callable."""
    if isinstance(spec, StateGoal):
        return spec
    if isinstance(spec, int):
        return StateGoal(spec)
    if callable(spec):
        return spec
    if isinstance(spec, dict):
        if "node_id" in spec:
            return StateGoal(int(spec["node_id"]))
        vis = frozenset(spec.get("visible", ()))
        rels = frozenset(Relation(*r) for r in spec.get("relations", ()))
        exact = bool(spec.get("exact", False))
        if exact:
            return lambda _nid, z: z.visible == vis and z.relations == rels
        return lambda _nid, z: vis <= z.visible and rels <= z.relations
    raise TypeError(f"Unsupported goal specification: {spec!r}")


@dataclass
class NavResult:
    """Outcome summary of one symbolic navigation episode."""

    success: bool
    planned: list[NodeID]
    visited: list[NodeID]
    attempts: int
    replans: int
    steps: int
    start_index: int
    end_index: int
    collisions: int = 0
    min_obstacle_clearance: float = math.inf
    segments: list[dict[str, Any]] = field(default_factory=list)

    @property
    def exactly_planned(self) -> bool:
        return bool(self.success and self.visited == self.planned)


@dataclass
class ExplorationReport:
    """Summary metrics returned by an Explorer implementation."""

    explorer_name: str
    nodes_discovered: int
    edges_discovered: int
    stations_visited: int
    steps: int
    collisions: int
    invariance_violations: int
    order_type_gaps_remaining: int = 0


@dataclass(frozen=True)
class RangeScan:
    """2D planar body-frame rangefinder scan (mirrors sensor_msgs/LaserScan)."""

    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: tuple[float, ...]
    angles: tuple[float, ...]
    hit_mask: tuple[bool, ...]

    @classmethod
    def from_laser_scan(
        cls,
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
        ranges: Sequence[float],
    ) -> "RangeScan":
        a0 = float(angle_min)
        da = float(angle_increment)
        r_min = float(range_min)
        r_max = float(range_max)
        rng_t = tuple(float(r) for r in ranges)
        ang_t = tuple(wrap_angle(a0 + i * da) for i in range(len(rng_t)))
        hit_t = tuple(math.isfinite(r) and (r_min <= r <= r_max) for r in rng_t)
        return cls(
            angle_min=a0,
            angle_increment=da,
            range_min=r_min,
            range_max=r_max,
            ranges=rng_t,
            angles=ang_t,
            hit_mask=hit_t,
        )

    def body_hit_points(self, max_dist: Optional[float] = None) -> list[tuple[float, float]]:
        lim = self.range_max if max_dist is None else min(self.range_max, float(max_dist))
        pts: list[tuple[float, float]] = []
        for r, a, hit in zip(self.ranges, self.angles, self.hit_mask):
            if hit and r <= lim:
                pts.append((r * math.cos(a), r * math.sin(a)))
        return pts

    def min_hit_range(self) -> float:
        best = math.inf
        for r, hit in zip(self.ranges, self.hit_mask):
            if hit and r < best:
                best = r
        return best


@dataclass(frozen=True)
class ImageDetection:
    """Instantaneous egocentric camera-frame detection for one currently visible object."""

    obj_id: str
    bearing: float
    u_x: float
    depth: float
    margin_left: float
    margin_right: float
    margin_near: float
    margin_far: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "bearing": round(float(self.bearing), 4),
            "u_x": round(float(self.u_x), 4),
            "depth": round(float(self.depth), 4),
            "margin_left": round(float(self.margin_left), 4),
            "margin_right": round(float(self.margin_right), 4),
            "margin_near": round(float(self.margin_near), 4),
            "margin_far": round(float(self.margin_far), 4),
        }


@dataclass(frozen=True)
class VisualObservation:
    """Instantaneous Layer-1 camera observation strictly over currently visible objects."""

    detections: tuple[ImageDetection, ...]
    alpha: float
    r_min: float
    r_max: float
    seq: int = 0

    def by_id(self) -> dict[str, ImageDetection]:
        return {d.obj_id: d for d in self.detections}

    def get(self, oid: str) -> Optional[ImageDetection]:
        for d in self.detections:
            if d.obj_id == oid:
                return d
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(float(self.alpha), 4),
            "r_min": round(float(self.r_min), 4),
            "r_max": round(float(self.r_max), 4),
            "seq": int(self.seq),
            "detections": [d.to_dict() for d in self.detections],
        }


@dataclass(frozen=True)
class EdgeVisualSignature:
    """Directed egocentric visual transition signature stored on edge (u -> v)."""

    anchors: dict[str, tuple[float, float]]
    exit_motion: tuple[float, float, float]
    kind: str
    sign: int = 0
    count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchors": {k: [round(float(v[0]), 4), round(float(v[1]), 4)] for k, v in sorted(self.anchors.items())},
            "exit_motion": [round(float(x), 4) for x in self.exit_motion],
            "kind": self.kind,
            "sign": int(self.sign),
            "count": int(self.count),
        }


@dataclass(frozen=True)
class BackendCapabilities:
    """Advertised capabilities of a RobotBackend adapter."""

    backend_kind: BackendKind
    kinematics: KinematicsMode
    supports_teleport: bool
    supports_gt_pose: bool
    supports_occlusion_3d: bool
    supports_camera_rgb: bool
    supports_real_time_estop: bool


@dataclass(frozen=True)
class BackendState:
    """Unified state bundle returned by RobotBackend motion calls."""

    connected: bool
    estop_active: bool
    collided: bool
    odom_pose: Pose2D
    range_scan: Optional[RangeScan] = None
    visual_obs: Optional[VisualObservation] = None
    gt_pose: Optional[Pose2D] = None


@dataclass(frozen=True)
class RobotCommand:
    """Unified command envelope routed through CommandBus."""

    cmd_id: str
    cmd_type: CommandType
    params: Mapping[str, Any] = field(default_factory=dict)
    source: CommandSource = "web"
    ts: float = 0.0


@dataclass(frozen=True)
class CommandAck:
    """Immediate acceptance acknowledgement returned by CommandBus.submit()."""

    cmd_id: str
    accepted: bool
    status: Literal["queued", "running", "rejected"]
    reason: str = ""


@dataclass(frozen=True)
class CommandResult:
    """Terminal result of an executed RobotCommand."""

    cmd_id: str
    ok: bool
    status: Literal["done", "cancelled", "estop", "failed"]
    payload: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class QSRBeliefSummary:
    """Metric-free summary of the QSR belief state exportable in snapshots."""

    engine_mode: Literal["exact_n3", "qcn_smc"]
    num_hypotheses_exact: Optional[int]
    entropy_bits: float
    n_eff: float
    class_counts: Mapping[str, int]
    active_constraints_stats: Mapping[str, int]
    top_probes: tuple[Mapping[str, Any], ...] = ()
    # Normalized C_n preview ONLY for Tab 5 diagnostics (p1=(0,0), p2=(1,0); zero world coords)
    shape_preview_cn: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class StateSnapshot:
    """Versioned full snapshot for WS late-joiners, Replay, and ROS 2 monitoring."""

    protocol_version: str
    seq: int
    run_id: str
    mode: Literal["live", "replay"]
    backend_kind: BackendKind
    status: Literal["idle", "running", "paused", "estop", "done", "error"]
    step: int
    odom_pose: tuple[float, float, float]
    gt_pose: Optional[tuple[float, float, float]]
    current_node: Optional[NodeID]
    current_class: Optional[StateClass]
    phase: str
    collisions: int
    min_clearance: Optional[float]
    graph: Mapping[str, Any]
    qsr_belief: Optional[QSRBeliefSummary]
    visual_obs: Optional[Mapping[str, Any]]
    range_scan: Optional[Mapping[str, Any]]
    planned_path: tuple[NodeID, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StateDelta:
    """Low-latency incremental update envelope for tick / graph_delta streams."""

    protocol_version: str
    seq: int
    run_id: str
    step: int
    added_nodes: tuple[Mapping[str, Any], ...] = ()
    updated_nodes: tuple[Mapping[str, Any], ...] = ()
    added_edges: tuple[Mapping[str, Any], ...] = ()
    updated_edges: tuple[Mapping[str, Any], ...] = ()
    trajectory_delta: tuple[Mapping[str, Any], ...] = ()
    qsr_belief: Optional[QSRBeliefSummary] = None


@dataclass(frozen=True)
class CandidateStateClassification:
    """5-class QSR classification for a candidate qualitative View."""

    view_key: ViewKey
    state_class: StateClass
    p_exist: float
    level2: Level2Feasibility


@dataclass(frozen=True)
class CandidateEdgeClassification:
    """5-class QSR classification for a candidate wall crossing edge."""

    src: NodeID
    wall: Wall
    dst_key: Optional[ViewKey]
    state_class: StateClass
    p_exist: float
    level2: Level2Feasibility


@dataclass(frozen=True)
class InferenceResult:
    """Purely qualitative output of QSRInferenceEngine.update()."""

    clusters: tuple[SweepCluster, ...]
    state_labels: Mapping[ViewKey, CandidateStateClassification]
    edge_labels: tuple[CandidateEdgeClassification, ...]
    summary: QSRBeliefSummary
    v1_v5_violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProbeCandidate:
    """Candidate active-probing wall crossing."""

    u_src: NodeID
    wall: Wall
    target_key: Optional[ViewKey]
    cost_dijkstra: float
    n_cert_hops: int
    n_fail: int
    w_l2: float


@dataclass(frozen=True)
class ProbeScore:
    """Information-theoretic score bundle for a ProbeCandidate."""

    candidate: ProbeCandidate
    ig_bits: float
    vs_shrinkage: float
    emc_nav: float
    eig_bald: float
    total_cost: float
    utility: float


@dataclass(frozen=True)
class NavPlan:
    """Planned symbolic route over CONF U CERT."""

    nodes: tuple[NodeID, ...]
    walls: tuple[Optional[Wall], ...]
    estimated_cost: float
    uses_cert_edges: int


@dataclass(frozen=True)
class NavOutcome:
    """Terminal result of lazy on-demand symbolic navigation."""

    status: Literal["SUCCESS", "UNREACHABLE", "MAX_REPLANS", "ESTOP"]
    final_node: NodeID
    steps: int
    replans: int
    collisions: int
    visited: tuple[NodeID, ...]
    newly_confirmed: tuple[NodeID, ...]
    newly_blocked: tuple[tuple[NodeID, Wall], ...]
    unexpected_events: tuple[ObservationEvent, ...]
