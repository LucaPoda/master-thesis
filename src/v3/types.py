"""Core value types for Semantic States v3.0 (ROS REP-103 everywhere).

Coordinate convention:
  - +X: forward
  - +Y: left
  - theta: heading in radians, CCW positive from +X
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, NamedTuple, Optional, Sequence

NodeID = int

LEFT_OF = "left_of"
IN_FRONT_OF = "in_front_of"

PrimitiveKind = Literal["start", "rot", "trans", "holonomic"]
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


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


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

    def canonical_key(self) -> tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]:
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
    """Identifier of a visibility or relation wall.

    For relation walls (`left_of`, `in_front_of`), callers should prefer canonical
    ordering `a < b` (or use `make_wall`).
    """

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
    estimated_landmarks: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class RangeScan:
    """2D planar rangefinder scan in ROS REP-103 body frame (mirrors sensor_msgs/LaserScan)."""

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
        """Build a RangeScan directly from ROS sensor_msgs/LaserScan fields."""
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
        """Return valid hit points (x_b, y_b) in the robot body frame (base_link)."""
        lim = self.range_max if max_dist is None else min(self.range_max, float(max_dist))
        pts: list[tuple[float, float]] = []
        for r, a, hit in zip(self.ranges, self.angles, self.hit_mask):
            if hit and r <= lim:
                pts.append((r * math.cos(a), r * math.sin(a)))
        return pts

    def min_hit_range(self) -> float:
        """Return minimum finite hit distance in meters (math.inf if no hit)."""
        best = math.inf
        for r, hit in zip(self.ranges, self.hit_mask):
            if hit and r < best:
                best = r
        return best


@dataclass(frozen=True)
class LandmarkEstimate:
    """Local landmark estimate (mean, 2x2 covariance) expressed in the odom frame."""

    obj_id: str
    mean: tuple[float, float]
    cov: tuple[tuple[float, float], tuple[float, float]]
    initialized: bool
    n_updates: int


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
    """Directed egocentric visual transition signature stored on edge (u -> v).

    Contains ONLY relative camera-frame (bearing, depth) anchors of objects visible in u
    and the unit body-frame crossing command (vx, vy, omega). Zero world/odom coordinates.
    """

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
