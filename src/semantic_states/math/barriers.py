"""Pure stateless smooth barriers: soft-min Phi_beta, shifted soft-max e_j, and obstacle SDFs.

Strictly imports only numerical stdlib, numpy, and semantic_states.core.types.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Obstacle,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RoomBounds,
    View,
)
from semantic_states.math.cone import visibility_walls_with_grad
from semantic_states.math.se2 import Grad3, ValGrad, h_front_with_grad, h_left_with_grad


def saturate_with_deriv(u: float, cap: float = 1.0) -> tuple[float, float]:
    """C^1 smooth positive saturation: linear for u <= 0, cap*tanh(u/cap) for u > 0."""
    if u <= 0.0:
        return (u, 1.0)
    t = math.tanh(u / cap)
    return (cap * t, 1.0 - t * t)


def softmin_with_grad(terms: Sequence[ValGrad], beta: float = 8.0) -> ValGrad:
    """Numerically stable log-sum-exp soft-min and exact chain-rule gradient."""
    if not terms:
        return (0.0, (0.0, 0.0, 0.0))
    vals = [t[0] for t in terms]
    lo = min(vals)
    exps = [math.exp(-beta * (v - lo)) for v in vals]
    s = sum(exps)
    phi = lo - math.log(s) / beta
    gx = gy = gt = 0.0
    for w_raw, (_v, g) in zip(exps, terms):
        w = w_raw / s
        gx += w * g[0]
        gy += w * g[1]
        gt += w * g[2]
    return (phi, (gx, gy, gt))


def softmax_with_grad(terms: Sequence[ValGrad], beta: float = 14.0) -> ValGrad:
    """Numerically stable log-sum-exp soft-max and exact chain-rule gradient."""
    if not terms:
        return (0.0, (0.0, 0.0, 0.0))
    vals = [t[0] for t in terms]
    hi = max(vals)
    exps = [math.exp(beta * (v - hi)) for v in vals]
    s = sum(exps)
    val = hi + math.log(s) / beta
    gx = gy = gt = 0.0
    for w_raw, (_v, g) in zip(exps, terms):
        w = w_raw / s
        gx += w * g[0]
        gy += w * g[1]
        gt += w * g[2]
    return (val, (gx, gy, gt))


def exclusion_with_grad(
    p: tuple[float, float],
    pose: Pose2D,
    cfg: ConeSensorConfig,
    beta_excl: float = 14.0,
) -> ValGrad:
    """Shifted smooth soft-max exclusion e_j(x) <= max_k(-g_j^k(x)).

    Guarantees e_j(x) >= 0 => object j is strictly outside the truncated cone.
    """
    walls = visibility_walls_with_grad(p, pose, cfg)
    neg_terms = [(-v, (-g[0], -g[1], -g[2])) for _k, (v, g) in walls]
    shift = math.log(len(neg_terms)) / beta_excl if len(neg_terms) > 1 else 0.0
    s_val, s_grad = softmax_with_grad(neg_terms, beta=beta_excl)
    return (s_val - shift, s_grad)


def exclusion_cbf_with_grad(
    p: tuple[float, float],
    pose: Pose2D,
    cfg: ConeSensorConfig,
    beta_excl: float = 14.0,
) -> ValGrad:
    """Exact exclusion margin with smooth soft-max convex-combination gradient."""
    walls = visibility_walls_with_grad(p, pose, cfg)
    neg_terms = [(-v, (-g[0], -g[1], -g[2])) for _k, (v, g) in walls]
    exact_val = max(t[0] for t in neg_terms)
    _s_val, s_grad = softmax_with_grad(neg_terms, beta=beta_excl)
    return (exact_val, s_grad)


def obstacle_signed_distance(
    obs: Obstacle,
    pose: Pose2D,
    clearance: float = 0.0,
) -> ValGrad:
    """Exact smooth signed distance from pose.position to an obstacle minus clearance."""
    qx, qy = pose.x, pose.y
    if isinstance(obs, ObstacleCircle):
        dx = qx - obs.x
        dy = qy - obs.y
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            return (-(obs.radius + clearance), (1.0, 0.0, 0.0))
        return (dist - (obs.radius + clearance), (dx / dist, dy / dist, 0.0))

    cx = min(max(qx, obs.min_x), obs.max_x)
    cy = min(max(qy, obs.min_y), obs.max_y)
    dx = qx - cx
    dy = qy - cy
    dist = math.hypot(dx, dy)
    if dist > 1e-9:
        return (dist - clearance, (dx / dist, dy / dist, 0.0))

    dl = qx - obs.min_x
    dr = obs.max_x - qx
    db = qy - obs.min_y
    dt = obs.max_y - qy
    m = min(dl, dr, db, dt)
    if m == dl:
        return (-dl - clearance, (-1.0, 0.0, 0.0))
    if m == dr:
        return (-dr - clearance, (1.0, 0.0, 0.0))
    if m == db:
        return (-db - clearance, (0.0, -1.0, 0.0))
    return (-dt - clearance, (0.0, 1.0, 0.0))


def room_bound_signed_distances(
    bounds: RoomBounds,
    pose: Pose2D,
    clearance: float = 0.0,
) -> list[ValGrad]:
    """Four affine room-wall signed distances (positive strictly inside)."""
    return [
        (pose.x - bounds.min_x - clearance, (1.0, 0.0, 0.0)),
        (bounds.max_x - pose.x - clearance, (-1.0, 0.0, 0.0)),
        (pose.y - bounds.min_y - clearance, (0.0, 1.0, 0.0)),
        (bounds.max_y - pose.y - clearance, (0.0, -1.0, 0.0)),
    ]


def min_obstacle_clearance_pure(
    obstacles: Sequence[Obstacle],
    room_bounds: Optional[RoomBounds],
    pose: Pose2D,
    robot_radius: float,
) -> float:
    """Exact minimum clearance (meters) from robot footprint to all obstacles and walls."""
    vals = [obstacle_signed_distance(obs, pose, robot_radius)[0] for obs in obstacles]
    if room_bounds is not None:
        vals.extend(v for v, _g in room_bound_signed_distances(room_bounds, pose, robot_radius))
    return min(vals) if vals else math.inf


def cell_potential_with_grad(
    objects: Mapping[str, tuple[float, float]],
    view: View,
    pose: Pose2D,
    cfg: ConeSensorConfig,
    beta: float = 8.0,
    beta_excl: float = 14.0,
    cap: float = 1.0,
    saturated: bool = True,
) -> ValGrad:
    """Pure stateless soft-min cell potential Phi_beta and exact SE(2) gradient."""
    raw: list[ValGrad] = []
    for oid in sorted(objects):
        p = objects[oid]
        if oid in view.visible:
            for _k, vg in visibility_walls_with_grad(p, pose, cfg):
                raw.append(vg)
        else:
            raw.append(exclusion_with_grad(p, pose, cfg, beta_excl=beta_excl))

    vis_sorted = sorted(view.visible)
    for i, a in enumerate(vis_sorted):
        pa = objects[a]
        for b in vis_sorted[i + 1 :]:
            pb = objects[b]
            hl, gl = h_left_with_grad(pa, pb, pose)
            sl = -1.0 if view.has_relation(LEFT_OF, a, b) else 1.0
            raw.append((sl * hl, (sl * gl[0], sl * gl[1], 0.0)))
            hf, gf = h_front_with_grad(pa, pb, pose)
            sf = 1.0 if view.has_relation(IN_FRONT_OF, a, b) else -1.0
            raw.append((sf * hf, (sf * gf[0], sf * gf[1], 0.0)))

    if saturated:
        sat_raw: list[ValGrad] = []
        for v, g in raw:
            sv, sd = saturate_with_deriv(v, cap)
            sat_raw.append((sv, (sd * g[0], sd * g[1], sd * g[2])))
        raw = sat_raw
    return softmin_with_grad(raw, beta=beta)


def open_gate_potential_with_grad(
    gate_val_grad: ValGrad,
    guard_terms: Sequence[ValGrad],
    beta: float = 8.0,
    cap: float = 1.0,
    gate_weight: float = 1.5,
) -> ValGrad:
    """Smooth Open-the-Gate objective combining guard soft-min and negative gate push."""
    sat_guards: list[ValGrad] = []
    for v, g in guard_terms:
        sv, sd = saturate_with_deriv(v, cap)
        sat_guards.append((sv, (sd * g[0], sd * g[1], sd * g[2])))
    phi_g, gg = softmin_with_grad(sat_guards, beta=beta)
    gv, g_grad = gate_val_grad
    return (
        phi_g - gate_weight * gv,
        (
            gg[0] - gate_weight * g_grad[0],
            gg[1] - gate_weight * g_grad[1],
            gg[2] - gate_weight * g_grad[2],
        ),
    )


__all__ = [
    "Grad3",
    "ValGrad",
    "cell_potential_with_grad",
    "exclusion_cbf_with_grad",
    "exclusion_with_grad",
    "min_obstacle_clearance_pure",
    "obstacle_signed_distance",
    "open_gate_potential_with_grad",
    "room_bound_signed_distances",
    "saturate_with_deriv",
    "softmax_with_grad",
    "softmin_with_grad",
]
