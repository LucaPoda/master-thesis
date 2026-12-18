# src/core_types.py
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set, Tuple


@dataclass
class AgentState:
    position: np.ndarray  # [x, y, z]
    yaw: float            # Rotation around Z axis in degrees (+CCW / LEFT in Panda3D Z-up frame)
    pitch: float          # Rotation around local X axis in degrees (+UP, -DOWN)
    roll: float = 0.0     # Rotation around local Y (forward) axis in degrees (+CW, -CCW)

    def get_forward_vector(self) -> np.ndarray:
        """Forward unit vector in Panda3D Z-up right-handed frame (+Y at yaw=0, -X at yaw=+90)."""
        rad = np.radians(self.yaw)
        return np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=float)

    def to_dict(self) -> dict:
        """Converts the state to a JSON-serializable dictionary."""
        return {
            "position": self.position.tolist() if isinstance(self.position, np.ndarray) else list(self.position),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
        }


@dataclass
class MovementCommand:
    velocity: np.ndarray     # World-frame [vx, vy, vz] if body_frame=False; body-frame [v_sway_right, v_surge_fwd, v_heave_up] if body_frame=True
    yaw_delta: float         # Delta yaw in degrees (+CCW / TURN_LEFT, -CW / TURN_RIGHT in Panda3D Z-up)
    pitch_delta: float       # Delta pitch in degrees (+TILT_UP, -TILT_DOWN)
    roll_delta: float = 0.0  # Delta roll in degrees (+ROLL_CW, -ROLL_CCW)
    body_frame: bool = False # When True, velocity is interpreted purely in robot body frame (metric-free)


@dataclass
class ContinuousMotion:
    """
    6-DOF continuous proprioceptive motion increment in the robot body frame
    between frame t-1 and frame t (metric-free wrt global map coordinates):
      - dx, dy, dz: local surge (+fwd), sway (+right), heave (+up) in meters
      - droll, dpitch, dyaw: local roll (+CW), pitch (+up), yaw (+CCW / left) in deg
      - std: 1-sigma combined actuator + sensor uncertainty per DOF
    """
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    droll: float = 0.0
    dpitch: float = 0.0
    dyaw: float = 0.0
    std: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def as_vector(self) -> np.ndarray:
        return np.array([self.dx, self.dy, self.dz, self.droll, self.dpitch, self.dyaw], dtype=float)

    def std_vector(self) -> np.ndarray:
        return np.array(self.std, dtype=float)

    def weighted_norm(
        self,
        lin_scale: float = 0.45,
        ang_scale: float = 9.0,
    ) -> float:
        """Dimensionless motion magnitude combining translations and rotations."""
        trans_n = float(np.linalg.norm([self.dx, self.dy, self.dz])) / max(lin_scale, 1e-6)
        rot_n = float(np.linalg.norm([self.droll, self.dpitch, self.dyaw])) / max(ang_scale, 1e-6)
        return float(np.hypot(trans_n, rot_n))

    def direction_unit(self, min_norm: float = 1e-3) -> Optional[np.ndarray]:
        """Returns normalized 6D motion direction vector, or None if effectively stationary."""
        v = np.array([
            self.dx / 0.45,
            self.dy / 0.45,
            self.dz / 0.45,
            self.droll / 9.0,
            self.dpitch / 9.0,
            self.dyaw / 9.0,
        ], dtype=float)
        n = float(np.linalg.norm(v))
        if n < min_norm:
            return None
        return v / n

    def spherical_visual_flows(self, ref_dist: float = 5.0) -> Tuple[float, float, float]:
        """
        Computes apparent optical shift of stationary landmarks in the camera FOV:
          - phi_horiz (deg, + = objects drift RIGHT, - = objects drift LEFT)
            In Panda3D Z-up: +dyaw rotates camera LEFT (CCW), so stationary objects drift RIGHT (+dyaw);
            +dy sways robot RIGHT, so stationary objects drift LEFT (-dy / ref_dist).
          - phi_vert  (deg, + = objects drift UP,    - = objects drift DOWN)
            +dpitch tilts camera UP and +dz climbs UP, so stationary objects drift DOWN.
          - phi_depth (m,   + = robot advances toward front objects)
        """
        inv_d_deg = float(np.degrees(1.0 / max(ref_dist, 0.5)))
        phi_horiz = self.dyaw - self.dy * inv_d_deg
        phi_vert = -self.dpitch - self.dz * inv_d_deg
        phi_depth = self.dx
        return float(phi_horiz), float(phi_vert), float(phi_depth)

    def flow_uncertainties(self, ref_dist: float = 5.0) -> Tuple[float, float, float]:
        """1-sigma uncertainty of the three optical flows (deg, deg, m)."""
        sx, sy, sz, _, spitch, syaw = self.std
        inv_d_deg = float(np.degrees(1.0 / max(ref_dist, 0.5)))
        sig_h = float(np.hypot(syaw, sy * inv_d_deg))
        sig_v = float(np.hypot(spitch, sz * inv_d_deg))
        sig_d = float(sx)
        return sig_h, sig_v, sig_d

    def to_dict(self) -> dict:
        return {
            "dx": round(float(self.dx), 5),
            "dy": round(float(self.dy), 5),
            "dz": round(float(self.dz), 5),
            "droll": round(float(self.droll), 4),
            "dpitch": round(float(self.dpitch), 4),
            "dyaw": round(float(self.dyaw), 4),
            "std": [round(float(s), 5) for s in self.std],
        }


@dataclass(frozen=True)
class SpatialRelation:
    subject: str
    relation: str
    target: str


@dataclass
class SemanticState:
    visible_objects: Set[str] = field(default_factory=set)
    relations: Set[SpatialRelation] = field(default_factory=set)
    recalled_objects: Set[str] = field(default_factory=set)
    object_confidences: Dict[str, float] = field(default_factory=dict)
    relation_confidences: Dict[SpatialRelation, float] = field(default_factory=dict)
    capture_timestamp: Optional[float] = None

    def to_frozen_key(self) -> frozenset:
        """Combines visible objects and relations into a single frozenset for hashing."""
        rel_tuples = [(r.subject, r.relation, r.target) for r in self.relations]
        return frozenset(list(self.visible_objects) + rel_tuples)


class PerceptionInput:
    """
    Flexible subscriber buffer mimicking ROS 2 topics.
    Each perception, reasoning, or control component accesses only its required topics.
    """
    def __init__(self, **kwargs):
        self._data = kwargs

    def get(self, key: str) -> Any:
        if key not in self._data or self._data[key] is None:
            raise ValueError(f"Missing required input field/topic: '{key}'")
        return self._data[key]

    def has(self, key: str) -> bool:
        return key in self._data and self._data[key] is not None
