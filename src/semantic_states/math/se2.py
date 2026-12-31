"""Pure stateless SE(2) geometry, qualitative signs, and 2D raycasting (ROS REP-103).

Strictly imports only numerical stdlib, numpy, and semantic_states.core.types.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from semantic_states.core.types import (
    Obstacle,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RangeScan,
    RoomBounds,
    wrap_angle,
)

Grad3 = tuple[float, float, float]
ValGrad = tuple[float, Grad3]


def rot2d(theta: float) -> np.ndarray:
    """2x2 CCW rotation matrix for heading theta (rad)."""
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def world_to_body(pose: Pose2D, point_xy: tuple[float, float]) -> tuple[float, float]:
    """Transform a world point (x, y) into the robot body frame (fwd, left)."""
    dx = point_xy[0] - pose.x
    dy = point_xy[1] - pose.y
    c = math.cos(pose.theta)
    s = math.sin(pose.theta)
    return (c * dx + s * dy, -s * dx + c * dy)


def body_to_world(pose: Pose2D, point_b: tuple[float, float]) -> tuple[float, float]:
    """Transform a body-frame point (fwd, left) into world coordinates (x, y)."""
    c = math.cos(pose.theta)
    s = math.sin(pose.theta)
    return (pose.x + c * point_b[0] - s * point_b[1], pose.y + s * point_b[0] + c * point_b[1])


def se2_distance(p1: Pose2D, p2: Pose2D, characteristic_length: float = 1.0) -> float:
    """Riemannian distance approximation under ds^2 = dx^2 + dy^2 + L^2 dtheta^2."""
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    dt = wrap_angle(p1.theta - p2.theta)
    return math.sqrt(dx * dx + dy * dy + (characteristic_length * dt) ** 2)


def se2_dist_sq_with_grad(p1: Pose2D, p2: Pose2D, characteristic_length: float = 1.0) -> ValGrad:
    """Squared SE(2) Lie-group distance ||q1-q2||^2 + 2 L^2 (1 - cos(theta1-theta2))."""
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    dt = p1.theta - p2.theta
    L2 = characteristic_length * characteristic_length
    d2 = dx * dx + dy * dy + 2.0 * L2 * (1.0 - math.cos(dt))
    return (d2, (2.0 * dx, 2.0 * dy, 2.0 * L2 * math.sin(dt)))


def riemannian_grad(grad_world: Grad3, characteristic_length: float = 1.0) -> Grad3:
    """Natural gradient under ds^2 = dx^2 + dy^2 + L^2 dtheta^2."""
    L2 = characteristic_length * characteristic_length
    return (grad_world[0], grad_world[1], grad_world[2] / L2)


def riemannian_norm(grad_world: Grad3, characteristic_length: float = 1.0) -> float:
    """Norm of the Riemannian gradient under ds^2 = dx^2 + dy^2 + L^2 dtheta^2."""
    return math.sqrt(
        grad_world[0] ** 2
        + grad_world[1] ** 2
        + (grad_world[2] / characteristic_length) ** 2
    )


def cross2d(
    origin: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """2D oriented cross product (a - origin) x (b - origin)."""
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def dist_sq(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Squared Euclidean distance between two planar points."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def sigma_left_of(
    pa: tuple[float, float],
    pb: tuple[float, float],
    q: tuple[float, float],
    tol: float = 1e-12,
) -> int:
    """Chirotope sign sigma_ab(q) = sgn((p_b - p_a) x (q - p_a)).

    Sign convention:
      a left_of b  <=>  sigma_ab(q) == -1
      b left_of a  <=>  sigma_ab(q) == +1
    """
    val = cross2d(pa, pb, q)
    if val > tol:
        return 1
    if val < -tol:
        return -1
    return 0


def tau_in_front_of(
    pa: tuple[float, float],
    pb: tuple[float, float],
    q: tuple[float, float],
    tol: float = 1e-12,
) -> int:
    """Depth order sign tau_ab(q) = sgn(||q - p_b||^2 - ||q - p_a||^2).

    Sign convention:
      a in_front_of b  <=>  tau_ab(q) == +1
      b in_front_of a  <=>  tau_ab(q) == -1
    """
    val = dist_sq(q, pb) - dist_sq(q, pa)
    if val > tol:
        return 1
    if val < -tol:
        return -1
    return 0


def h_left_with_grad(
    pa: tuple[float, float],
    pb: tuple[float, float],
    pose: Pose2D,
) -> ValGrad:
    """Signed distance wall h_ab^L(q) = ((p_b - p_a) x (q - p_a)) / ||p_b - p_a|| (meters).

    a left_of b  <=>  h_left < 0.
    """
    ux = pb[0] - pa[0]
    uy = pb[1] - pa[1]
    norm_ab = max(math.hypot(ux, uy), 1e-9)
    qx = pose.x - pa[0]
    qy = pose.y - pa[1]
    val = (ux * qy - uy * qx) / norm_ab
    return (val, (-uy / norm_ab, ux / norm_ab, 0.0))


def h_front_with_grad(
    pa: tuple[float, float],
    pb: tuple[float, float],
    pose: Pose2D,
) -> ValGrad:
    """Signed distance wall h_ab^F(q) = (||q - p_b||^2 - ||q - p_a||^2) / (2 ||p_b - p_a||) (meters).

    a in_front_of b  <=>  h_front > 0.
    """
    ux = pb[0] - pa[0]
    uy = pb[1] - pa[1]
    norm_ab = max(math.hypot(ux, uy), 1e-9)
    val = (dist_sq((pose.x, pose.y), pb) - dist_sq((pose.x, pose.y), pa)) / (2.0 * norm_ab)
    return (val, (-ux / norm_ab, -uy / norm_ab, 0.0))


_BEAM_CACHE: dict[int, tuple[np.ndarray, np.ndarray, tuple[float, ...]]] = {}


def _get_beam_tables(n: int) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    cached = _BEAM_CACHE.get(n)
    if cached is not None:
        return cached
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / n
    raw = angle_min + np.arange(n, dtype=np.float64) * angle_inc
    ang_b = np.arctan2(np.sin(raw), np.cos(raw))
    cached = (np.cos(ang_b), np.sin(ang_b), tuple(float(a) for a in ang_b))
    _BEAM_CACHE[n] = cached
    return cached


def raycast_2d_scan(
    pose: Pose2D,
    obstacles: Sequence[Obstacle],
    room_bounds: Optional[RoomBounds],
    num_beams: int = 72,
    min_range: float = 0.05,
    max_range: float = 2.5,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> RangeScan:
    """Vectorized 360-degree planar raycast returning a body-frame RangeScan."""
    n = max(4, int(num_beams))
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / n
    cos_b, sin_b, angles_tup = _get_beam_tables(n)

    ox, oy, th = float(pose.x), float(pose.y), float(pose.theta)
    ct = math.cos(th)
    st = math.sin(th)
    dx = ct * cos_b - st * sin_b
    dy = st * cos_b + ct * sin_b

    r_min = float(min_range)
    r_max = float(max_range)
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
            t_min = np.where(par_x, t_min, np.maximum(t_min, np.minimum(tx1, tx2)))
            t_max = np.where(par_x, t_max, np.minimum(t_max, np.maximum(tx1, tx2)))

            par_y = np.abs(dy) < 1e-12
            if oy < min_y or oy > max_y:
                t_min = np.where(par_y, np.inf, t_min)
            inv_dy = np.where(par_y, 1.0, 1.0 / np.where(par_y, 1.0, dy))
            ty1 = (min_y - oy) * inv_dy
            ty2 = (max_y - oy) * inv_dy
            t_min = np.where(par_y, t_min, np.maximum(t_min, np.minimum(ty1, ty2)))
            t_max = np.where(par_y, t_max, np.minimum(t_max, np.maximum(ty1, ty2)))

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
        vals[in_rmax] += rng.normal(0.0, float(noise_std), size=int(np.count_nonzero(in_rmax)))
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


__all__ = [
    "Grad3",
    "ValGrad",
    "body_to_world",
    "cross2d",
    "dist_sq",
    "h_front_with_grad",
    "h_left_with_grad",
    "raycast_2d_scan",
    "riemannian_grad",
    "riemannian_norm",
    "rot2d",
    "se2_dist_sq_with_grad",
    "se2_distance",
    "sigma_left_of",
    "tau_in_front_of",
    "world_to_body",
    "wrap_angle",
]
