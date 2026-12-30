"""Exact smooth SE(2) wall signed-distance functions, soft-max exclusion, Riemannian metric,
and shared-face optimization for Semantic States v3.0.

All geometric formulas match Palopoli's sslam.tex (slides 22, 26, 28-30) in units of meters,
with zero acos cusps and zero atan2 branch-cuts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from v3.ports import LocalGeometryProvider, Obstacle
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RoomBounds,
    View,
    Wall,
    make_wall,
    wrap_angle,
)

Grad3 = tuple[float, float, float]
ValGrad = tuple[float, Grad3]
TermEval = Callable[[Pose2D], ValGrad]


@dataclass(frozen=True)
class SignedTerm:
    """Single smooth scalar constraint with analytical SE(2) gradient."""

    label: str
    eval_fn: TermEval
    wall: Optional[Wall] = None
    sign: int = 1


@dataclass(frozen=True)
class FaceProblem:
    """Shared-face geometry bundle for crossing u -> v across F_uv = partial(u) cap partial(v)."""

    case: str
    gate_wall: Wall
    gate_term: SignedTerm
    u_guard_terms: tuple[SignedTerm, ...]
    v_guard_terms: tuple[SignedTerm, ...]
    all_face_guards: tuple[SignedTerm, ...]
    u_cbf_terms: tuple[SignedTerm, ...]
    face_cbf_terms: tuple[SignedTerm, ...]
    obstacle_terms: tuple[SignedTerm, ...]
    pre_pose: Pose2D
    face_pose: Pose2D
    post_pose: Pose2D
    face_guard_margin: float
    prefer_ccw_sign: int = 0


def saturate_with_deriv(u: float, cap: float = 1.0) -> tuple[float, float]:
    """C^1 smooth positive saturation: linear for u <= 0, cap*tanh(u/cap) for u > 0."""
    if u <= 0.0:
        return (u, 1.0)
    t = math.tanh(u / cap)
    return (cap * t, 1.0 - t * t)


def softmin_with_grad(terms: Sequence[ValGrad], beta: float = 8.0) -> ValGrad:
    """Numerically stable log-sum-exp soft-min and its exact chain-rule gradient."""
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
    """Numerically stable log-sum-exp soft-max and its exact chain-rule gradient."""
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

    # ObstacleBox
    cx = min(max(qx, obs.min_x), obs.max_x)
    cy = min(max(qy, obs.min_y), obs.max_y)
    dx = qx - cx
    dy = qy - cy
    dist = math.hypot(dx, dy)
    if dist > 1e-9:
        return (dist - clearance, (dx / dist, dy / dist, 0.0))

    # Inside box: return negative distance to nearest face with outward normal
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


def obstacle_terms_from_geometry(
    geometry: LocalGeometryProvider,
    clearance: float,
) -> list[SignedTerm]:
    """Build SignedTerms for ALL solid obstacles (including out-of-FOV) and room walls."""
    terms: list[SignedTerm] = []
    for obs in geometry.get_obstacles():
        terms.append(
            SignedTerm(
                label=f"obs:{obs.name}",
                eval_fn=lambda p, o=obs, c=clearance: obstacle_signed_distance(o, p, c),
            )
        )
    bounds = geometry.get_room_bounds()
    if bounds is not None:
        terms.append(
            SignedTerm(
                label="wall:min_x",
                eval_fn=lambda p, b=bounds, c=clearance: (p.x - b.min_x - c, (1.0, 0.0, 0.0)),
            )
        )
        terms.append(
            SignedTerm(
                label="wall:max_x",
                eval_fn=lambda p, b=bounds, c=clearance: (b.max_x - p.x - c, (-1.0, 0.0, 0.0)),
            )
        )
        terms.append(
            SignedTerm(
                label="wall:min_y",
                eval_fn=lambda p, b=bounds, c=clearance: (p.y - b.min_y - c, (0.0, 1.0, 0.0)),
            )
        )
        terms.append(
            SignedTerm(
                label="wall:max_y",
                eval_fn=lambda p, b=bounds, c=clearance: (b.max_y - p.y - c, (0.0, -1.0, 0.0)),
            )
        )
    return terms


def min_obstacle_clearance(
    geometry: LocalGeometryProvider,
    pose: Pose2D,
    robot_radius: float,
) -> float:
    """Exact minimum clearance (meters) from robot footprint to all obstacles and walls."""
    vals: list[float] = []
    for obs in geometry.get_obstacles():
        vals.append(obstacle_signed_distance(obs, pose, robot_radius)[0])
    bounds = geometry.get_room_bounds()
    if bounds is not None:
        vals.extend(v for v, _g in room_bound_signed_distances(bounds, pose, robot_radius))
    return min(vals) if vals else math.inf


class SE2CellModel:
    """Analytic smooth cell geometry over SE(2) = R^2 x S^1 with coherent Riemannian metric."""

    def __init__(
        self,
        sensor: ConeSensorConfig,
        beta: float = 8.0,
        beta_excl: float = 14.0,
        cap: float = 1.0,
        characteristic_length: float = 1.0,
    ) -> None:
        self.sensor = sensor
        self.beta = float(beta)
        self.beta_excl = float(beta_excl)
        self.cap = float(cap)
        self.L = float(characteristic_length)
        self._has_cone_walls = sensor.alpha < (math.pi - 1e-6)
        self._sin_a = math.sin(sensor.alpha)
        self._cos_a = math.cos(sensor.alpha)
        self._shift_4 = math.log(4.0) / self.beta_excl
        self._shift_2 = math.log(2.0) / self.beta_excl

    # ------------------------------------------------------------------ exact wall functions

    def g_max(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """g_i^max = r_max - rho_i (units: meters)."""
        dx = p[0] - pose.x
        dy = p[1] - pose.y
        rho = math.hypot(dx, dy)
        rho_safe = max(rho, 1e-9)
        return (self.sensor.r_max - rho, (dx / rho_safe, dy / rho_safe, 0.0))

    def g_min(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """g_i^min = rho_i - r_min (units: meters)."""
        dx = p[0] - pose.x
        dy = p[1] - pose.y
        rho = math.hypot(dx, dy)
        rho_safe = max(rho, 1e-9)
        return (rho - self.sensor.r_min, (-dx / rho_safe, -dy / rho_safe, 0.0))

    def g_plus(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """g_i^+ = rho_i * sin(alpha - b_i) = x_b*sin(alpha) - y_b*cos(alpha)."""
        xb, yb = pose.to_body(p)
        val = xb * self._sin_a - yb * self._cos_a
        ta = pose.theta + self.sensor.alpha
        gx = -math.sin(ta)
        gy = math.cos(ta)
        gt = xb * self._cos_a + yb * self._sin_a
        return (val, (gx, gy, gt))

    def g_minus(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """g_i^- = rho_i * sin(alpha + b_i) = x_b*sin(alpha) + y_b*cos(alpha)."""
        xb, yb = pose.to_body(p)
        val = xb * self._sin_a + yb * self._cos_a
        ta = pose.theta - self.sensor.alpha
        gx = math.sin(ta)
        gy = -math.cos(ta)
        gt = yb * self._sin_a - xb * self._cos_a
        return (val, (gx, gy, gt))

    def h_left(
        self,
        pa: tuple[float, float],
        pb: tuple[float, float],
        pose: Pose2D,
    ) -> ValGrad:
        """h_ab^L = ((pb - pa) x (q - pa)) / ||pb - pa||.

        a left of b  <=>  h_left < 0  (sigma_ab = -1).
        """
        ux = pb[0] - pa[0]
        uy = pb[1] - pa[1]
        norm_ab = max(math.hypot(ux, uy), 1e-9)
        qx = pose.x - pa[0]
        qy = pose.y - pa[1]
        val = (ux * qy - uy * qx) / norm_ab
        return (val, (-uy / norm_ab, ux / norm_ab, 0.0))

    def h_front(
        self,
        pa: tuple[float, float],
        pb: tuple[float, float],
        pose: Pose2D,
    ) -> ValGrad:
        """h_ab^F = (||q - pb||^2 - ||q - pa||^2) / (2 ||pb - pa||).

        a in front of b  <=>  h_front > 0  (tau_ab = +1).
        """
        ux = pb[0] - pa[0]
        uy = pb[1] - pa[1]
        norm_ab = max(math.hypot(ux, uy), 1e-9)
        db2 = (pose.x - pb[0]) ** 2 + (pose.y - pb[1]) ** 2
        da2 = (pose.x - pa[0]) ** 2 + (pose.y - pa[1]) ** 2
        val = (db2 - da2) / (2.0 * norm_ab)
        return (val, (-ux / norm_ab, -uy / norm_ab, 0.0))

    def visibility_walls_with_grad(
        self,
        p: tuple[float, float],
        pose: Pose2D,
    ) -> list[tuple[str, ValGrad]]:
        walls: list[tuple[str, ValGrad]] = [
            ("rmax", self.g_max(p, pose)),
            ("rmin", self.g_min(p, pose)),
        ]
        if self._has_cone_walls:
            walls.append(("cone_plus", self.g_plus(p, pose)))
            walls.append(("cone_minus", self.g_minus(p, pose)))
        return walls

    def exclusion_with_grad(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """Shifted smooth soft-max exclusion e_j(x) <= max_k(-g_j^k(x)).

        Guarantees e_j(x) >= 0 => object j is strictly outside the truncated cone.
        """
        neg_terms: list[ValGrad] = []
        shift = self._shift_4 if self._has_cone_walls else self._shift_2
        for _kind, (v, g) in self.visibility_walls_with_grad(p, pose):
            neg_terms.append((-v, (-g[0], -g[1], -g[2])))
        s_val, s_grad = softmax_with_grad(neg_terms, beta=self.beta_excl)
        return (s_val - shift, s_grad)

    def exclusion_cbf_with_grad(self, p: tuple[float, float], pose: Pose2D) -> ValGrad:
        """Exact exclusion signed margin with smooth soft-max convex-combination gradient.

        Value is strictly > 0 everywhere object j is excluded (avoids shifted-softmax
        negative strip near walls inside QP CBFs), while gradient stays smooth via soft-max.
        """
        neg_terms: list[ValGrad] = []
        for _kind, (v, g) in self.visibility_walls_with_grad(p, pose):
            neg_terms.append((-v, (-g[0], -g[1], -g[2])))
        exact_val = max(t[0] for t in neg_terms)
        _s_val, s_grad = softmax_with_grad(neg_terms, beta=self.beta_excl)
        return (exact_val, s_grad)

    def wall_value_with_grad(
        self,
        objects: Mapping[str, tuple[float, float]],
        wall: Wall,
        pose: Pose2D,
    ) -> ValGrad:
        """Evaluate canonical wall function (positive when condition True)."""
        if wall.kind == "rmax":
            return self.g_max(objects[wall.a], pose)
        if wall.kind == "rmin":
            return self.g_min(objects[wall.a], pose)
        if wall.kind == "cone_plus":
            return self.g_plus(objects[wall.a], pose)
        if wall.kind == "cone_minus":
            return self.g_minus(objects[wall.a], pose)
        if wall.kind == LEFT_OF:
            return self.h_left(objects[wall.a], objects[wall.b], pose)
        if wall.kind == IN_FRONT_OF:
            return self.h_front(objects[wall.a], objects[wall.b], pose)
        raise ValueError(f"Unsupported wall kind for analytic evaluation: {wall.kind!r}")

    # ------------------------------------------------------------------ SE(2) metric helpers

    def riemannian_grad(self, grad_world: Grad3) -> Grad3:
        """Natural gradient under ds^2 = dx^2 + dy^2 + L^2 dtheta^2."""
        return (grad_world[0], grad_world[1], grad_world[2] / (self.L * self.L))

    def riemannian_norm(self, grad_world: Grad3) -> float:
        """Norm of the Riemannian gradient under ds^2 = dx^2 + dy^2 + L^2 dtheta^2."""
        return math.sqrt(
            grad_world[0] ** 2 + grad_world[1] ** 2 + (grad_world[2] / self.L) ** 2
        )

    def se2_dist_sq_with_grad(self, p1: Pose2D, p2: Pose2D) -> ValGrad:
        """Squared SE(2) Lie-group distance ||q1-q2||^2 + 2 L^2 (1 - cos(theta1-theta2))."""
        dx = p1.x - p2.x
        dy = p1.y - p2.y
        dt = p1.theta - p2.theta
        d2 = dx * dx + dy * dy + 2.0 * (self.L * self.L) * (1.0 - math.cos(dt))
        return (d2, (2.0 * dx, 2.0 * dy, 2.0 * (self.L * self.L) * math.sin(dt)))

    # ------------------------------------------------------------------ cell terms & potentials

    def _sat_term(self, vg: ValGrad) -> ValGrad:
        val, g = vg
        sv, sd = saturate_with_deriv(val, self.cap)
        return (sv, (sd * g[0], sd * g[1], sd * g[2]))

    def make_wall_term(
        self,
        objects: Mapping[str, tuple[float, float]],
        wall: Wall,
        sign: int,
    ) -> SignedTerm:
        w = wall.canonical()
        if sign >= 0:
            return SignedTerm(
                label=f"+{w.kind}:{w.a}:{w.b}",
                wall=w,
                sign=1,
                eval_fn=lambda p, ww=w: self.wall_value_with_grad(objects, ww, p),
            )
        return SignedTerm(
            label=f"-{w.kind}:{w.a}:{w.b}",
            wall=w,
            sign=-1,
            eval_fn=lambda p, ww=w: (
                -self.wall_value_with_grad(objects, ww, p)[0],
                tuple(-c for c in self.wall_value_with_grad(objects, ww, p)[1]),  # type: ignore[arg-type]
            ),
        )

    def _relation_sign_for_view(self, view: View, kind: str, a: str, b: str) -> int:
        """Return sign multiplier on canonical h_left / h_front so sign*h > 0 inside view.

        Note:
          - h_left < 0  <=>  a left of b
          - h_front > 0 <=>  a in front of b
        """
        if kind == LEFT_OF:
            return -1 if view.has_relation(LEFT_OF, a, b) else 1
        return 1 if view.has_relation(IN_FRONT_OF, a, b) else -1

    def cell_terms(
        self,
        objects: Mapping[str, tuple[float, float]],
        view: View,
    ) -> list[SignedTerm]:
        """Exact smooth inequality terms defining the cell of `view`."""
        terms: list[SignedTerm] = []
        vis_kinds = ("rmax", "rmin", "cone_plus", "cone_minus") if self._has_cone_walls else ("rmax", "rmin")
        for obj_id in sorted(objects):
            if obj_id in view.visible:
                for wk in vis_kinds:
                    terms.append(self.make_wall_term(objects, make_wall(wk, obj_id), +1))
            else:
                p_obj = objects[obj_id]
                terms.append(
                    SignedTerm(
                        label=f"excl:{obj_id}",
                        wall=make_wall("visibility", obj_id),
                        sign=-1,
                        eval_fn=lambda p, po=p_obj: self.exclusion_with_grad(po, p),
                    )
                )
        vis_sorted = sorted(view.visible)
        for i, a in enumerate(vis_sorted):
            for b in vis_sorted[i + 1 :]:
                for rk in (LEFT_OF, IN_FRONT_OF):
                    sg = self._relation_sign_for_view(view, rk, a, b)
                    terms.append(self.make_wall_term(objects, make_wall(rk, a, b), sg))
        return terms

    def cell_potential_with_grad(
        self,
        objects: Mapping[str, tuple[float, float]],
        view: View,
        pose: Pose2D,
        extra_terms: Sequence[SignedTerm] = (),
        saturated: bool = True,
    ) -> ValGrad:
        """Compute smooth soft-min cell potential Phi_beta and exact gradient."""
        raw = [t.eval_fn(pose) for t in self.cell_terms(objects, view)]
        raw.extend(t.eval_fn(pose) for t in extra_terms)
        if saturated:
            raw = [self._sat_term(vg) for vg in raw]
        return softmin_with_grad(raw, beta=self.beta)

    def terms_potential_with_grad(
        self,
        terms: Sequence[SignedTerm],
        pose: Pose2D,
        saturated: bool = True,
    ) -> ValGrad:
        raw = [t.eval_fn(pose) for t in terms]
        if saturated:
            raw = [self._sat_term(vg) for vg in raw]
        return softmin_with_grad(raw, beta=self.beta)

    # ------------------------------------------------------------------ shared-face solver

    def _candidate_gates(
        self,
        objects: Mapping[str, tuple[float, float]],
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
    ) -> list[tuple[Wall, int, str, str]]:
        """Return candidate (canonical_wall, sign_in_u, case, obj_or_pair) separating src and dst.

        case in {"rel", "enter", "leave"}.
        """
        enter = sorted(dst_view.visible - src_view.visible)
        leave = sorted(src_view.visible - dst_view.visible)
        vis_kinds = ("rmax", "rmin", "cone_plus", "cone_minus") if self._has_cone_walls else ("rmax", "rmin")

        cands: list[tuple[Wall, int, str, str]] = []
        hinted_kinds = {w.kind for w in edge_walls if w.kind in vis_kinds}

        if len(enter) == 1 and not leave:
            obj = enter[0]
            ordered = [wk for wk in vis_kinds if wk in hinted_kinds] + [
                wk for wk in vis_kinds if wk not in hinted_kinds
            ]
            for wk in ordered:
                cands.append((make_wall(wk, obj), -1, "enter", obj))
            return cands

        if len(leave) == 1 and not enter:
            obj = leave[0]
            ordered = [wk for wk in vis_kinds if wk in hinted_kinds] + [
                wk for wk in vis_kinds if wk not in hinted_kinds
            ]
            for wk in ordered:
                cands.append((make_wall(wk, obj), +1, "leave", obj))
            return cands

        keep = sorted(src_view.visible & dst_view.visible)
        for i, a in enumerate(keep):
            for b in keep[i + 1 :]:
                for rk in (LEFT_OF, IN_FRONT_OF):
                    s0 = self._relation_sign_for_view(src_view, rk, a, b)
                    s1 = self._relation_sign_for_view(dst_view, rk, a, b)
                    if s0 != s1:
                        cands.append((make_wall(rk, a, b), s0, "rel", f"{a},{b}"))
        return cands

    def _optimize_face_pose(
        self,
        gate_term: SignedTerm,
        guards: Sequence[SignedTerm],
        starts: Sequence[Pose2D],
        target_gate_margin: float,
        bounds_xy: Optional[RoomBounds],
        ref_pose: Pose2D,
        gate_weight: float = 35.0,
        reg_weight: float = 0.04,
    ) -> tuple[Pose2D, float]:
        """Maximize min guard margin while holding gate_term == target_gate_margin."""
        b_list = None
        if bounds_xy is not None:
            b_list = [
                (bounds_xy.min_x + 0.05, bounds_xy.max_x - 0.05),
                (bounds_xy.min_y + 0.05, bounds_xy.max_y - 0.05),
                (None, None),
            ]

        def obj(arr: np.ndarray) -> tuple[float, np.ndarray]:
            p = Pose2D(float(arr[0]), float(arr[1]), float(arr[2]))
            gv, gg = gate_term.eval_fn(p)
            phi, pg = self.terms_potential_with_grad(guards, p, saturated=True)
            err = gv - target_gate_margin
            d2, dg = self.se2_dist_sq_with_grad(p, ref_pose)
            val = -phi + gate_weight * err * err + reg_weight * d2
            gx = -pg[0] + 2.0 * gate_weight * err * gg[0] + reg_weight * dg[0]
            gy = -pg[1] + 2.0 * gate_weight * err * gg[1] + reg_weight * dg[1]
            gt = -pg[2] + 2.0 * gate_weight * err * gg[2] + reg_weight * dg[2]
            return val, np.array([gx, gy, gt], dtype=float)

        best_pose = ref_pose
        best_score = -math.inf
        for st in starts:
            x0 = np.array([st.x, st.y, st.theta], dtype=float)
            res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=b_list, options={"maxiter": 45})
            cand = Pose2D(float(res.x[0]), float(res.x[1]), wrap_angle(float(res.x[2])))
            min_g = min((t.eval_fn(cand)[0] for t in guards), default=1.0)
            g_err = abs(gate_term.eval_fn(cand)[0] - target_gate_margin)
            score = min_g - 2.0 * g_err
            if score > best_score:
                best_score = score
                best_pose = cand
        return best_pose, best_score

    def _generate_face_starts(
        self,
        objects: Mapping[str, tuple[float, float]],
        src_view: View,
        dst_view: View,
        gate_wall: Wall,
        case: str,
        pose: Pose2D,
    ) -> list[Pose2D]:
        starts: list[Pose2D] = [pose]
        focus_ids = sorted(src_view.visible | dst_view.visible)
        if focus_ids:
            cx = sum(objects[i][0] for i in focus_ids) / len(focus_ids)
            cy = sum(objects[i][1] for i in focus_ids) / len(focus_ids)
            th_c = math.atan2(cy - pose.y, cx - pose.x)
            starts.append(Pose2D(pose.x, pose.y, th_c))
            # Rotate around focus centroid at mid-range from multiple angles
            r_mid = 0.5 * (self.sensor.r_min + self.sensor.r_max)
            for ang_deg in (-135.0, -45.0, 45.0, 135.0):
                ang = math.radians(ang_deg)
                qx = cx + r_mid * math.cos(ang)
                qy = cy + r_mid * math.sin(ang)
                starts.append(Pose2D(qx, qy, math.atan2(cy - qy, cx - qx)))
        if case in ("enter", "leave") and gate_wall.a in objects:
            ox, oy = objects[gate_wall.a]
            th_o = math.atan2(oy - pose.y, ox - pose.x)
            # Always include both angular boundary orientations around gate_wall.a
            starts.insert(1, Pose2D(pose.x, pose.y, wrap_angle(th_o - self.sensor.alpha)))
            starts.insert(2, Pose2D(pose.x, pose.y, wrap_angle(th_o + self.sensor.alpha)))
            if gate_wall.kind == "rmax":
                dx, dy = pose.x - ox, pose.y - oy
                d = max(math.hypot(dx, dy), 1e-6)
                qx, qy = ox + self.sensor.r_max * dx / d, oy + self.sensor.r_max * dy / d
                starts.append(Pose2D(qx, qy, math.atan2(oy - qy, ox - qx)))
            elif gate_wall.kind == "rmin":
                dx, dy = pose.x - ox, pose.y - oy
                d = max(math.hypot(dx, dy), 1e-6)
                qx, qy = ox + self.sensor.r_min * dx / d, oy + self.sensor.r_min * dy / d
                starts.append(Pose2D(qx, qy, math.atan2(oy - qy, ox - qx)))
        return starts[:5]

    def build_face_problem(
        self,
        geometry: LocalGeometryProvider,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        pose: Pose2D,
        robot_radius: float = 0.30,
        safety_margin: float = 0.12,
        pre_margin: float = 0.14,
        post_margin: float = 0.22,
    ) -> FaceProblem:
        """Select optimal shared-face gate and solve for (pre_pose, face_pose, post_pose)."""
        objects = geometry.get_object_positions()
        bounds = geometry.get_room_bounds()
        obs_terms = tuple(obstacle_terms_from_geometry(geometry, robot_radius + safety_margin))
        # When running with LocalRangeSensor (empty geometry obstacles), use nominal keep-out
        # disks around estimated landmarks ONLY for placing face/pre/post targets.
        target_obs_terms: tuple[SignedTerm, ...] = obs_terms
        if not obs_terms and hasattr(geometry, "get_estimated_keepout_obstacles"):
            est_obs = geometry.get_estimated_keepout_obstacles()
            clr = robot_radius + safety_margin
            target_obs_terms = tuple(
                SignedTerm(
                    label=f"est_obs:{o.name}",
                    eval_fn=lambda p, ob=o, c=clr: obstacle_signed_distance(ob, p, c),
                )
                for o in est_obs
            )
        cands = self._candidate_gates(objects, src_view, dst_view, edge_walls)

        if not cands:
            fallback_gate = (
                make_wall("visibility", sorted(dst_view.visible)[0])
                if dst_view.visible
                else make_wall("rmin", next(iter(objects)))
            )
            dummy_term = SignedTerm("dummy", lambda _p: (0.0, (0.0, 0.0, 0.0)), fallback_gate, 1)
            return FaceProblem(
                case="fallback",
                gate_wall=fallback_gate,
                gate_term=dummy_term,
                u_guard_terms=obs_terms,
                v_guard_terms=obs_terms,
                all_face_guards=obs_terms,
                u_cbf_terms=obs_terms,
                face_cbf_terms=obs_terms,
                obstacle_terms=obs_terms,
                pre_pose=pose,
                face_pose=pose,
                post_pose=pose,
                face_guard_margin=0.0,
            )

        vis_kinds = ("rmax", "rmin", "cone_plus", "cone_minus") if self._has_cone_walls else ("rmax", "rmin")
        best_problem: Optional[FaceProblem] = None
        best_rank = (-math.inf, -math.inf)

        for gate_wall, sign_u, case, obj_tag in cands:
            gate_term = self.make_wall_term(objects, gate_wall, sign_u)
            u_guards: list[SignedTerm] = []
            u_cbf: list[SignedTerm] = []
            v_guards: list[SignedTerm] = []

            # Constraints of u (except the gate wall itself)
            for oid in sorted(objects):
                if oid in src_view.visible:
                    for wk in vis_kinds:
                        w = make_wall(wk, oid)
                        if w == gate_wall and case == "leave":
                            continue
                        term = self.make_wall_term(objects, w, +1)
                        u_guards.append(term)
                        u_cbf.append(term)
                else:
                    p_obj = objects[oid]
                    # Keep soft-max exclusion active in u (including entering object during align!)
                    u_guards.append(
                        SignedTerm(
                            label=f"excl:{oid}",
                            wall=make_wall("visibility", oid),
                            sign=-1,
                            eval_fn=lambda p, po=p_obj: self.exclusion_with_grad(po, p),
                        )
                    )
                    u_cbf.append(
                        SignedTerm(
                            label=f"excl:{oid}",
                            wall=make_wall("visibility", oid),
                            sign=-1,
                            eval_fn=lambda p, po=p_obj: self.exclusion_cbf_with_grad(po, p),
                        )
                    )

            src_vis_sorted = sorted(src_view.visible)
            for i, a in enumerate(src_vis_sorted):
                for b in src_vis_sorted[i + 1 :]:
                    for rk in (LEFT_OF, IN_FRONT_OF):
                        w = make_wall(rk, a, b)
                        if w == gate_wall and case == "rel":
                            continue
                        sg = self._relation_sign_for_view(src_view, rk, a, b)
                        term = self.make_wall_term(objects, w, sg)
                        u_guards.append(term)
                        u_cbf.append(term)

            # Additional constraints of v active on the shared face F_uv
            if case == "enter":
                for wk in vis_kinds:
                    w = make_wall(wk, obj_tag)
                    if w != gate_wall:
                        v_guards.append(self.make_wall_term(objects, w, +1))
                for other in sorted(src_view.visible):
                    a, b = (obj_tag, other) if obj_tag < other else (other, obj_tag)
                    for rk in (LEFT_OF, IN_FRONT_OF):
                        sg = self._relation_sign_for_view(dst_view, rk, a, b)
                        v_guards.append(self.make_wall_term(objects, make_wall(rk, a, b), sg))

            # Union of guards active on the shared face F_uv (exclude excl of entering object!)
            all_face: list[SignedTerm] = [
                t for t in u_guards if not (case == "enter" and t.label == f"excl:{obj_tag}")
            ]
            all_face.extend(v_guards)
            all_face.extend(obs_terms)

            face_cbf: list[SignedTerm] = [
                t for t in u_cbf if not (case == "enter" and t.label == f"excl:{obj_tag}")
            ]
            face_cbf.extend(v_guards)
            face_cbf.extend(obs_terms)

            opt_face_cbf = face_cbf if obs_terms else (face_cbf + list(target_obs_terms))
            starts = self._generate_face_starts(objects, src_view, dst_view, gate_wall, case, pose)
            # First find optimal point directly on the face F_uv (gate_margin == 0)
            face_pose, _face_score = self._optimize_face_pose(
                gate_term, opt_face_cbf, starts, target_gate_margin=0.0, bounds_xy=bounds, ref_pose=pose
            )
            min_face_guard = min((t.eval_fn(face_pose)[0] for t in opt_face_cbf), default=1.0)
            feasible_flag = 1.0 if min_face_guard > 0.01 else 0.0

            _gv, gg = gate_term.eval_fn(face_pose)
            rng = self.riemannian_grad(gg)
            rn = max(self.riemannian_norm(gg), 1e-9)
            step_dir = (rng[0] / rn, rng[1] / rn, rng[2] / rn)
            pre_pose = Pose2D(
                face_pose.x + pre_margin * step_dir[0],
                face_pose.y + pre_margin * step_dir[1],
                wrap_angle(face_pose.theta + pre_margin * step_dir[2]),
            )
            post_pose = Pose2D(
                face_pose.x - post_margin * step_dir[0],
                face_pose.y - post_margin * step_dir[1],
                wrap_angle(face_pose.theta - post_margin * step_dir[2]),
            )
            if bounds is not None:
                pre_pose = Pose2D(
                    min(max(pre_pose.x, bounds.min_x + robot_radius + 0.02), bounds.max_x - robot_radius - 0.02),
                    min(max(pre_pose.y, bounds.min_y + robot_radius + 0.02), bounds.max_y - robot_radius - 0.02),
                    pre_pose.theta,
                )
                post_pose = Pose2D(
                    min(max(post_pose.x, bounds.min_x + robot_radius + 0.02), bounds.max_x - robot_radius - 0.02),
                    min(max(post_pose.y, bounds.min_y + robot_radius + 0.02), bounds.max_y - robot_radius - 0.02),
                    post_pose.theta,
                )

            # Segment obstruction score along both S^1 arcs between pose and pre_pose
            u_cbf_check = u_cbf if case == "enter" else (u_cbf + [gate_term])
            dth_short = wrap_angle(pre_pose.theta - pose.theta)
            sample_ts = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)

            def _count_viol(dth_arc: float) -> int:
                viols = 0
                for st_t in sample_ts:
                    ps = Pose2D(
                        pose.x + st_t * (pre_pose.x - pose.x),
                        pose.y + st_t * (pre_pose.y - pose.y),
                        wrap_angle(pose.theta + st_t * dth_arc),
                    )
                    if min((t.eval_fn(ps)[0] for t in u_cbf_check), default=1.0) < -0.02:
                        viols += 1
                return viols

            v_short = _count_viol(dth_short)
            prefer_ccw = 0
            min_viol = v_short
            if abs(dth_short) > 0.3:
                dth_alt = dth_short - math.copysign(2.0 * math.pi, dth_short)
                v_alt = _count_viol(dth_alt)
                if v_alt < v_short:
                    min_viol = v_alt
                    prefer_ccw = 1 if dth_alt > 0.0 else -1
                elif v_alt > v_short:
                    prefer_ccw = 1 if dth_short > 0.0 else -1

            obs_viol_frac = min_viol / 6.0
            d_se2 = math.sqrt(self.se2_dist_sq_with_grad(pose, face_pose)[0])
            rot_bonus = 0.08 if gate_wall.kind in ("cone_plus", "cone_minus") else 0.0
            rank = (feasible_flag, min(min_face_guard, 0.22) - 0.10 * d_se2 - 0.45 * obs_viol_frac + rot_bonus)
            if rank > best_rank:
                best_rank = rank
                best_problem = FaceProblem(
                    case=case,
                    gate_wall=gate_wall,
                    gate_term=gate_term,
                    u_guard_terms=tuple(u_guards),
                    v_guard_terms=tuple(v_guards),
                    all_face_guards=tuple(all_face),
                    u_cbf_terms=tuple(u_cbf),
                    face_cbf_terms=tuple(face_cbf),
                    obstacle_terms=obs_terms,
                    pre_pose=pre_pose,
                    face_pose=face_pose,
                    post_pose=post_pose,
                    face_guard_margin=min_face_guard,
                    prefer_ccw_sign=prefer_ccw,
                )

        if best_problem is None:
            raise RuntimeError("Failed to construct a valid FaceProblem.")
        return best_problem
