"""2D planar body-frame rangefinder raycasting and safety helpers (ROS REP-103).

Pure Python + NumPy (zero simulator or ROS imports). Designed so ROS 2 integration
needs only a thin wrapper feeding `sensor_msgs/LaserScan` via `RangeScan.from_laser_scan`
into `ExternalRangeSensor`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from v3.config import RangeSensorCfg
from v3.ports import Obstacle
from v3.types import (
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RangeScan,
    RoomBounds,
    wrap_angle,
)


def _ray_circle_dist(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    r: float,
) -> float:
    """Smallest positive distance along unit ray (ox, oy) + t*(dx, dy) to circle."""
    fx = ox - cx
    fy = oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0.0:
        return math.inf
    sq = math.sqrt(disc)
    t1 = -b - sq
    if t1 >= 0.0:
        return t1
    t2 = -b + sq
    if t2 >= 0.0:
        return 0.0  # Origin strictly inside circle
    return math.inf


def _ray_aabb_dist(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> float:
    """2D slab intersection distance along unit ray (ox, oy) + t*(dx, dy) to AABB."""
    t_min = 0.0
    t_max = math.inf

    if abs(dx) < 1e-12:
        if ox < min_x or ox > max_x:
            return math.inf
    else:
        inv_d = 1.0 / dx
        t1 = (min_x - ox) * inv_d
        t2 = (max_x - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return math.inf

    if abs(dy) < 1e-12:
        if oy < min_y or oy > max_y:
            return math.inf
    else:
        inv_d = 1.0 / dy
        t1 = (min_y - oy) * inv_d
        t2 = (max_y - oy) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return math.inf

    return t_min if t_min >= 0.0 else math.inf


def _ray_room_bounds_dist(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    bounds: RoomBounds,
) -> float:
    """Smallest positive distance to the 4 interior walls of RoomBounds."""
    best = math.inf
    if dx > 1e-12:
        t = (bounds.max_x - ox) / dx
        if t >= 0.0 and t < best:
            best = t
    elif dx < -1e-12:
        t = (bounds.min_x - ox) / dx
        if t >= 0.0 and t < best:
            best = t
    if dy > 1e-12:
        t = (bounds.max_y - oy) / dy
        if t >= 0.0 and t < best:
            best = t
    elif dy < -1e-12:
        t = (bounds.min_y - oy) / dy
        if t >= 0.0 and t < best:
            best = t
    return best


_BEAM_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...]]] = {}


def _get_beam_tables(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...]]:
    cached = _BEAM_CACHE.get(n)
    if cached is not None:
        return cached
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / n
    raw = angle_min + np.arange(n, dtype=np.float64) * angle_inc
    ang_b = np.arctan2(np.sin(raw), np.cos(raw))
    cos_b = np.cos(ang_b)
    sin_b = np.sin(ang_b)
    tup = tuple(float(a) for a in ang_b)
    cached = (ang_b, cos_b, sin_b, tup)
    _BEAM_CACHE[n] = cached
    return cached


def raycast_2d_scan(
    pose: Pose2D,
    obstacles: Sequence[Obstacle],
    room_bounds: Optional[RoomBounds],
    cfg: RangeSensorCfg,
    rng: Optional[np.random.Generator] = None,
) -> RangeScan:
    """Vectorized NumPy 360-deg planar raycast returning a body-frame RangeScan."""
    n = max(4, int(cfg.num_beams))
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / n
    _ang_b, cos_b, sin_b, angles_tup = _get_beam_tables(n)

    ox, oy, th = float(pose.x), float(pose.y), float(pose.theta)
    ct = math.cos(th)
    st = math.sin(th)
    dx = ct * cos_b - st * sin_b
    dy = st * cos_b + ct * sin_b

    r_min = float(cfg.min_range)
    r_max = float(cfg.max_range)
    noise_std = float(cfg.noise_std)
    best = np.full(n, r_max + 1.0, dtype=np.float64)

    for obs in obstacles:
        if isinstance(obs, ObstacleCircle):
            fx = ox - float(obs.x)
            fy = oy - float(obs.y)
            r = float(obs.radius)
            max_d = r_max + r + 0.05
            if fx * fx + fy * fy > max_d * max_d:
                continue
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - r * r
            disc = b * b - c
            valid = disc >= 0.0
            if np.any(valid):
                sq = np.sqrt(np.maximum(disc, 0.0))
                t1 = -b - sq
                t2 = -b + sq
                d = np.where(t1 >= 0.0, t1, np.where(t2 >= 0.0, 0.0, np.inf))
                d = np.where(valid, d, np.inf)
                np.minimum(best, d, out=best)
        elif isinstance(obs, ObstacleBox):
            min_x, max_x = float(obs.min_x), float(obs.max_x)
            min_y, max_y = float(obs.min_y), float(obs.max_y)
            t_min = np.zeros(n, dtype=np.float64)
            t_max = np.full(n, np.inf, dtype=np.float64)

            par_x = np.abs(dx) < 1e-12
            if ox < min_x or ox > max_x:
                t_min = np.where(par_x, np.inf, t_min)
            inv_dx = np.where(par_x, 1.0, 1.0 / np.where(par_x, 1.0, dx))
            tx1 = (min_x - ox) * inv_dx
            tx2 = (max_x - ox) * inv_dx
            tx_lo = np.minimum(tx1, tx2)
            tx_hi = np.maximum(tx1, tx2)
            t_min = np.where(par_x, t_min, np.maximum(t_min, tx_lo))
            t_max = np.where(par_x, t_max, np.minimum(t_max, tx_hi))

            par_y = np.abs(dy) < 1e-12
            if oy < min_y or oy > max_y:
                t_min = np.where(par_y, np.inf, t_min)
            inv_dy = np.where(par_y, 1.0, 1.0 / np.where(par_y, 1.0, dy))
            ty1 = (min_y - oy) * inv_dy
            ty2 = (max_y - oy) * inv_dy
            ty_lo = np.minimum(ty1, ty2)
            ty_hi = np.maximum(ty1, ty2)
            t_min = np.where(par_y, t_min, np.maximum(t_min, ty_lo))
            t_max = np.where(par_y, t_max, np.minimum(t_max, ty_hi))

            d = np.where((t_min <= t_max) & (t_min >= 0.0), t_min, np.inf)
            np.minimum(best, d, out=best)

    if room_bounds is not None:
        pos_x = dx > 1e-12
        neg_x = dx < -1e-12
        tx = np.where(
            pos_x,
            (float(room_bounds.max_x) - ox) / np.where(pos_x, dx, 1.0),
            np.where(neg_x, (float(room_bounds.min_x) - ox) / np.where(neg_x, dx, -1.0), np.inf),
        )
        np.minimum(best, np.where(tx >= 0.0, tx, np.inf), out=best)

        pos_y = dy > 1e-12
        neg_y = dy < -1e-12
        ty = np.where(
            pos_y,
            (float(room_bounds.max_y) - oy) / np.where(pos_y, dy, 1.0),
            np.where(neg_y, (float(room_bounds.min_y) - oy) / np.where(neg_y, dy, -1.0), np.inf),
        )
        np.minimum(best, np.where(ty >= 0.0, ty, np.inf), out=best)

    in_rmax = best <= r_max
    if noise_std > 0.0 and rng is not None and np.any(in_rmax):
        vals = best.copy()
        vals[in_rmax] += rng.normal(0.0, noise_std, size=int(np.count_nonzero(in_rmax)))
    else:
        vals = best

    hit_arr = in_rmax & (vals >= r_min) & (vals <= r_max)
    out_arr = np.where(hit_arr, vals, np.where(vals > r_max, np.inf, np.maximum(0.0, vals)))

    return RangeScan(
        angle_min=angle_min,
        angle_increment=angle_inc,
        range_min=r_min,
        range_max=r_max,
        ranges=tuple(out_arr.tolist()),
        angles=angles_tup,
        hit_mask=tuple(hit_arr.tolist()),
    )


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


# ------------------------------------------------------------------ Body-frame safety helpers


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
    use_tbl = (n == len(scan.angles))
    if use_tbl:
        _ang_b, cos_b, sin_b, _ang_tup = _get_beam_tables(n)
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
    """Extract all finite body-frame hit points once (reusing precomputed trig tables)."""
    n = len(scan.ranges)
    if n == 0:
        return []
    lim = scan.range_max if max_dist is None else min(scan.range_max, float(max_dist))
    if n == len(scan.angles):
        _ang_b, cos_b, sin_b, _ang_tup = _get_beam_tables(n)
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
