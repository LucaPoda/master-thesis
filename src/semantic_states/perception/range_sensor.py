"""Body-frame 2D rangefinder sink and safety/clearance helpers (ROS REP-103).

Metric-free module: zero imports of OracleGeometryProvider, adapters, or ROS.
Delegates raycasting to pure stateless `semantic_states.math.se2.raycast_2d_scan`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from semantic_states.core.config import RangeSensorCfg
from semantic_states.core.types import Obstacle, Pose2D, RangeScan, RoomBounds
from semantic_states.math.se2 import raycast_2d_scan

_BEAM_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_beam_trig(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _BEAM_CACHE.get(n)
    if cached is not None:
        return cached
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / n
    raw = angle_min + np.arange(n, dtype=np.float64) * angle_inc
    ang_b = np.arctan2(np.sin(raw), np.cos(raw))
    cached = (np.cos(ang_b), np.sin(ang_b))
    _BEAM_CACHE[n] = cached
    return cached


def raycast_scan_cfg(
    pose: Pose2D,
    obstacles: Sequence[Obstacle],
    room_bounds: Optional[RoomBounds],
    cfg: RangeSensorCfg,
    rng: Optional[np.random.Generator] = None,
) -> RangeScan:
    """Thin wrapper converting RangeSensorCfg into pure raycast_2d_scan call."""
    return raycast_2d_scan(
        pose=pose,
        obstacles=obstacles,
        room_bounds=room_bounds,
        num_beams=cfg.num_beams,
        min_range=cfg.min_range,
        max_range=cfg.max_range,
        noise_std=cfg.noise_std,
        rng=rng,
    )


class BackendRangeSensor:
    """Adapter exposing LocalRangeSensor protocol from any backend providing get_range_scan()."""

    def __init__(self, backend: Any, default_max_range: float = 2.5) -> None:
        self._backend = backend
        self._default_max_range = float(default_max_range)

    @property
    def max_range(self) -> float:
        sc = self._backend.get_range_scan()
        return float(sc.range_max) if sc is not None else self._default_max_range

    def scan(self) -> RangeScan:
        sc = self._backend.get_range_scan()
        assert sc is not None
        return sc


class ExternalRangeSensor:
    """Thin ROS-ready rangefinder sink fed externally from `sensor_msgs/LaserScan`."""

    def __init__(self, max_range: float = 2.5) -> None:
        self._max_range = float(max_range)
        self._latest: Optional[RangeScan] = None

    @property
    def max_range(self) -> float:
        return self._max_range

    def ingest_scan(self, scan: RangeScan) -> None:
        self._latest = scan
        self._max_range = float(scan.range_max)

    def scan(self) -> RangeScan:
        if self._latest is None:
            return RangeScan(
                angle_min=-math.pi,
                angle_increment=2.0 * math.pi,
                range_min=0.0,
                range_max=self._max_range,
                ranges=(),
                angles=(),
                hit_mask=(),
            )
        return self._latest


def filter_scan_hit_points(
    scan: RangeScan,
    max_dist: float,
    sector_deg: float = 15.0,
) -> list[tuple[float, float]]:
    """Return closest body-frame hit point per angular sector within max_dist."""
    lim = min(scan.range_max, float(max_dist))
    sector_rad = max(math.radians(float(sector_deg)), 1e-3)
    best_by_sector: dict[int, tuple[float, float]] = {}
    n = len(scan.ranges)
    if n == 0:
        return []
    use_tbl = n == len(scan.angles)
    if use_tbl:
        cos_b, sin_b = _get_beam_trig(n)
    for i, (r, a, hit) in enumerate(zip(scan.ranges, scan.angles, scan.hit_mask)):
        if not hit or r > lim:
            continue
        sec = int(math.floor((a + math.pi) / sector_rad))
        prev = best_by_sector.get(sec)
        if prev is None or r < prev[0]:
            best_by_sector[sec] = (r, i if use_tbl else a)
    if use_tbl:
        return [(r * float(cos_b[int(idx)]), r * float(sin_b[int(idx)])) for r, idx in best_by_sector.values()]
    return [(r * math.cos(a), r * math.sin(a)) for r, a in best_by_sector.values()]


def scan_hit_points_all(scan: RangeScan, max_dist: Optional[float] = None) -> list[tuple[float, float]]:
    """Extract all finite body-frame hit points (reusing precomputed trig tables)."""
    n = len(scan.ranges)
    if n == 0:
        return []
    lim = scan.range_max if max_dist is None else min(scan.range_max, float(max_dist))
    if n == len(scan.angles):
        cos_b, sin_b = _get_beam_trig(n)
        c_list = cos_b.tolist()
        s_list = sin_b.tolist()
        return [
            (r * c_list[i], r * s_list[i])
            for i, (r, hit) in enumerate(zip(scan.ranges, scan.hit_mask))
            if hit and r <= lim
        ]
    return [
        (r * math.cos(a), r * math.sin(a))
        for r, a, hit in zip(scan.ranges, scan.angles, scan.hit_mask)
        if hit and r <= lim
    ]


def points_step_is_safe(
    hit_pts: Sequence[tuple[float, float]],
    dx_b: float,
    dy_b: float,
    safe_radius: float,
) -> bool:
    """Fast O(|hits|) collision check against pre-extracted body-frame hit points."""
    sr2 = float(safe_radius) ** 2
    for hx, hy in hit_pts:
        xb = hx - dx_b
        yb = hy - dy_b
        if xb * xb + yb * yb < sr2:
            return False
    return True


def scan_min_clearance(scan: RangeScan, robot_radius: float) -> float:
    """Minimum obstacle clearance (meters) estimated from current body-frame scan."""
    mr = scan.min_hit_range()
    if not math.isfinite(mr):
        return math.inf
    return mr - float(robot_radius)


def scan_step_is_safe(
    scan: RangeScan,
    dx_b: float,
    dy_b: float,
    safe_radius: float,
) -> bool:
    """Return True if shifting robot origin by (dx_b, dy_b) stays >= safe_radius from all hits."""
    return points_step_is_safe(scan_hit_points_all(scan, max_dist=scan.range_max), dx_b, dy_b, safe_radius)


def scan_direction_safe_distance(
    scan: RangeScan,
    sign_x: float,
    max_dist: float,
    corridor_half_width: float,
    stop_clearance: float,
) -> float:
    """Max safe travel along body +X (sign_x > 0) or -X (sign_x < 0) before obstacle contact."""
    sgn = 1.0 if sign_x >= 0.0 else -1.0
    safe = float(max_dist)
    hw = float(corridor_half_width)
    clr = float(stop_clearance)
    for r, a, hit in zip(scan.ranges, scan.angles, scan.hit_mask):
        if not hit:
            continue
        xb = sgn * r * math.cos(a)
        yb = r * math.sin(a)
        if xb <= 0.0:
            continue
        if abs(yb) <= hw:
            avail = max(0.0, xb - clr)
            if avail < safe:
                safe = avail
    return safe


def serialize_range_scan(
    scan: RangeScan,
    robot_radius: float,
    cbf_activation_margin: float,
) -> dict[str, Any]:
    """Compact JSON-safe serializer for WebSocket live view and Replay logs."""
    return {
        "angle_min": round(float(scan.angle_min), 5),
        "angle_increment": round(float(scan.angle_increment), 5),
        "max_range": round(float(scan.range_max), 3),
        "cbf_thresh": round(float(robot_radius) + float(cbf_activation_margin), 3),
        "ranges": [round(float(r), 3) if hit else -1.0 for r, hit in zip(scan.ranges, scan.hit_mask)],
    }


__all__ = [
    "BackendRangeSensor",
    "ExternalRangeSensor",
    "filter_scan_hit_points",
    "points_step_is_safe",
    "raycast_2d_scan",
    "raycast_scan_cfg",
    "scan_direction_safe_distance",
    "scan_hit_points_all",
    "scan_min_clearance",
    "scan_step_is_safe",
    "serialize_range_scan",
]
