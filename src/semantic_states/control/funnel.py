"""Two-stage analytical FaceTargetedFunnel controller (Centre + Open the Gate)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from semantic_states.control._cell_model import (
    FaceProblem,
    SE2CellModel,
    SignedTerm,
    min_obstacle_clearance,
    obstacle_signed_distance,
    room_bound_signed_distances,
)
from semantic_states.core.ports import LocalGeometryProvider, LocalRangeSensor
from semantic_states.core.types import Pose2D, RangeScan, VelocityCmd, View, Wall, wrap_angle
from semantic_states.perception.range_sensor import (
    filter_scan_hit_points,
    scan_min_clearance,
    scan_step_is_safe,
)


def _world_to_body_vel(vx_w: float, vy_w: float, omega: float, theta: float) -> VelocityCmd:
    c = math.cos(theta)
    s = math.sin(theta)
    return VelocityCmd(c * vx_w + s * vy_w, -s * vx_w + c * vy_w, omega)


def _clamp_holonomic(cmd: VelocityCmd, v_max: float, omega_max: float) -> VelocityCmd:
    v_norm = math.hypot(cmd.vx, cmd.vy)
    if v_norm > v_max and v_norm > 1e-12:
        scale = v_max / v_norm
        vx, vy = cmd.vx * scale, cmd.vy * scale
    else:
        vx, vy = cmd.vx, cmd.vy
    return VelocityCmd(vx, vy, min(max(cmd.omega, -omega_max), omega_max))


def _se2_dist_sq_directed(
    cm: SE2CellModel,
    pose: Pose2D,
    target: Pose2D,
    prefer_ccw_sign: int,
) -> tuple[float, tuple[float, float, float]]:
    d2, grad = cm.se2_dist_sq_with_grad(pose, target)
    if prefer_ccw_sign != 0:
        dth = wrap_angle(target.theta - pose.theta)
        if dth * prefer_ccw_sign < 0.0:
            dth = dth + prefer_ccw_sign * 2.0 * math.pi
        grad_th = -2.0 * (cm.L * cm.L) * dth
        d2 = (pose.x - target.x) ** 2 + (pose.y - target.y) ** 2 + (cm.L * cm.L) * dth * dth
        return (d2, (grad[0], grad[1], grad_th))
    return (d2, grad)


class FaceTargetedFunnel:
    """Two-stage smooth funnel controller targeting shared face F_uv = partial(u) cap partial(v)."""

    def __init__(
        self,
        cell_model: SE2CellModel,
        v_max: float = 1.2,
        omega_max: float = 2.4,
        align_tol: float = 0.08,
        max_align_steps: int = 180,
        vortex_gain: float = 0.9,
        robot_radius: float = 0.30,
        safety_margin: float = 0.12,
        range_sensor: Optional[LocalRangeSensor] = None,
    ) -> None:
        self.cell_model = cell_model
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.align_tol = float(align_tol)
        self.max_align_steps = int(max_align_steps)
        self.vortex_gain = float(vortex_gain)
        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.range_sensor: Optional[LocalRangeSensor] = range_sensor

        self.last_phase: str = "align"
        self.last_potential: float = 0.0
        self.last_min_clearance: float = math.inf
        self.is_stalled: bool = False

        self._problem: Optional[FaceProblem] = None
        self._align_steps: int = 0
        self._cross_steps: int = 0
        self._prev_pose: Optional[Pose2D] = None
        self._stall_steps: int = 0
        self._committed_ccw: int = 0

    def reset_edge(
        self,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        pose: Pose2D,
        geometry: LocalGeometryProvider,
    ) -> None:
        self._problem = self.cell_model.build_face_problem(
            geometry=geometry,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=edge_walls,
            pose=pose,
            robot_radius=self.robot_radius,
            safety_margin=self.safety_margin,
            pre_margin=0.14,
            post_margin=0.22,
        )
        self.last_phase = "align"
        self._align_steps = 0
        self._cross_steps = 0
        self._prev_pose = None
        self._stall_steps = 0
        self._committed_ccw = self._problem.prefer_ccw_sign
        self.is_stalled = False

    def _safe_step_filter(
        self,
        pose: Pose2D,
        cmd: VelocityCmd,
        geometry: LocalGeometryProvider,
        dt: float,
        scan: Optional[RangeScan] = None,
    ) -> VelocityCmd:
        if scan is not None:
            clearance_req = self.robot_radius + 0.08
            hit_pts = filter_scan_hit_points(scan, max_dist=clearance_req + 0.6, sector_deg=15.0)
            vx_b, vy_b = cmd.vx, cmd.vy
            for xb, yb in hit_pts:
                d = math.hypot(xb, yb)
                if d < 1e-6:
                    continue
                nx, ny = -xb / d, -yb / d
                h = d - clearance_req
                dot = vx_b * nx + vy_b * ny
                if h + dot * dt < 0.0 and dot < 0.0:
                    vx_b -= (dot + h / max(dt, 1e-3)) * nx
                    vy_b -= (dot + h / max(dt, 1e-3)) * ny
            if not scan_step_is_safe(scan, vx_b * dt, vy_b * dt, clearance_req):
                lo, hi = 0.0, 1.0
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    if scan_step_is_safe(scan, mid * vx_b * dt, mid * vy_b * dt, clearance_req):
                        lo = mid
                    else:
                        hi = mid
                vx_b *= lo
                vy_b *= lo
            return _clamp_holonomic(VelocityCmd(vx_b, vy_b, cmd.omega), self.v_max, self.omega_max)

        obs = geometry.get_obstacles()
        bounds = geometry.get_room_bounds()
        if not obs and bounds is None:
            return cmd

        c = math.cos(pose.theta)
        s = math.sin(pose.theta)
        vx_w = c * cmd.vx - s * cmd.vy
        vy_w = s * cmd.vx + c * cmd.vy

        clearance_req = self.robot_radius + 0.02
        for o in obs:
            h, g = obstacle_signed_distance(o, pose, clearance_req)
            dot = vx_w * g[0] + vy_w * g[1]
            if h + dot * dt < 0.0 and dot < 0.0:
                vx_w -= (dot + h / max(dt, 1e-3)) * g[0]
                vy_w -= (dot + h / max(dt, 1e-3)) * g[1]
        if bounds is not None:
            for h, g in room_bound_signed_distances(bounds, pose, clearance_req):
                dot = vx_w * g[0] + vy_w * g[1]
                if h + dot * dt < 0.0 and dot < 0.0:
                    vx_w -= (dot + h / max(dt, 1e-3)) * g[0]
                    vy_w -= (dot + h / max(dt, 1e-3)) * g[1]

        return _clamp_holonomic(_world_to_body_vel(vx_w, vy_w, cmd.omega, pose.theta), self.v_max, self.omega_max)

    def compute_velocity(
        self,
        pose: Pose2D,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        geometry: LocalGeometryProvider,
        dt: float,
    ) -> VelocityCmd:
        if self._problem is None:
            self.reset_edge(src_view, dst_view, edge_walls, pose, geometry)
        assert self._problem is not None
        prob = self._problem
        cm = self.cell_model

        scan: Optional[RangeScan] = self.range_sensor.scan() if self.range_sensor is not None else None
        if scan is not None:
            self.last_min_clearance = scan_min_clearance(scan, self.robot_radius)
        else:
            self.last_min_clearance = min_obstacle_clearance(geometry, pose, self.robot_radius)

        if self._prev_pose is not None:
            moved = math.sqrt(cm.se2_dist_sq_with_grad(pose, self._prev_pose)[0])
            self._stall_steps = self._stall_steps + 1 if moved < 1e-4 else 0
        self._prev_pose = pose
        if self._stall_steps >= 25:
            self.is_stalled = True

        gate_val, _ = prob.gate_term.eval_fn(pose)
        all_face_min = min((t.eval_fn(pose)[0] for t in prob.face_cbf_terms), default=1.0)
        d_pre = math.sqrt(cm.se2_dist_sq_with_grad(pose, prob.pre_pose)[0])
        gate_ok = (0.0 < gate_val < 0.28) if prob.case == "enter" else (gate_val < 0.28)

        if self.last_phase == "align":
            if (
                (all_face_min > 0.025 and gate_ok)
                or (d_pre < self.align_tol and all_face_min > 0.01)
                or (self._align_steps >= self.max_align_steps and all_face_min > -0.01)
            ):
                self.last_phase = "cross"

        if self.last_phase == "align":
            self._align_steps += 1
            u_terms = (
                prob.u_cbf_terms + prob.obstacle_terms
                if prob.case == "enter"
                else prob.u_cbf_terms + (prob.gate_term,) + prob.obstacle_terms
            )
            phi_u, grad_u = cm.terms_potential_with_grad(u_terms, pose, saturated=True)
            if self._committed_ccw != 0 and abs(wrap_angle(prob.pre_pose.theta - pose.theta)) <= 0.35:
                self._committed_ccw = 0
            d2, grad_d2 = _se2_dist_sq_directed(cm, pose, prob.pre_pose, self._committed_ccw)
            self.last_potential = phi_u

            min_u = min((t.eval_fn(pose)[0] for t in u_terms), default=1.0)
            if min_u < 0.0:
                w_bar, w_att = 6.0, 0.3
            elif min_u < 0.06:
                w_bar, w_att = 3.0, 0.8
            else:
                w_bar, w_att = 0.25, 2.5

            gx = w_bar * grad_u[0] - w_att * 0.5 * grad_d2[0]
            gy = w_bar * grad_u[1] - w_att * 0.5 * grad_d2[1]
            gt = w_bar * grad_u[2] - w_att * 0.5 * grad_d2[2]

            if self.vortex_gain > 0.0 and min_u < 0.08 and d2 > 0.04:
                rg_bar = cm.riemannian_grad(grad_u)
                rg_att = cm.riemannian_grad((-grad_d2[0], -grad_d2[1], -grad_d2[2]))
                bn2 = sum(c * c for c in rg_bar)
                if bn2 > 1e-9:
                    dot = sum(a * b for a, b in zip(rg_att, rg_bar))
                    if dot < 0.0:
                        tang = tuple(a - (dot / bn2) * b for a, b in zip(rg_att, rg_bar))
                        gx += self.vortex_gain * tang[0]
                        gy += self.vortex_gain * tang[1]
                        gt += self.vortex_gain * tang[2] * (cm.L * cm.L)

            r_grad = cm.riemannian_grad((gx, gy, gt))
            r_norm = cm.riemannian_norm((gx, gy, gt))
            speed = min(self.v_max, max(0.5, 2.2 * math.sqrt(d2)))
            if r_norm > 1e-9:
                scale = speed / r_norm
                vx_w, vy_w, omega = r_grad[0] * scale, r_grad[1] * scale, r_grad[2] * scale
            else:
                vx_w = vy_w = omega = 0.0

            nxt = Pose2D(pose.x + vx_w * dt, pose.y + vy_w * dt, wrap_angle(pose.theta + omega * dt))
            for t in u_terms:
                tv_cur, tg = t.eval_fn(pose)
                if tv_cur > 0.0 and t.eval_fn(nxt)[0] <= 0.002:
                    rg_t = cm.riemannian_grad(tg)
                    bn2 = sum(c * c for c in rg_t)
                    if bn2 > 1e-9:
                        dot = vx_w * rg_t[0] + vy_w * rg_t[1] + omega * rg_t[2]
                        if dot < 0.0:
                            proj = (dot + (tv_cur - 0.003) / max(dt, 1e-3)) / bn2
                            vx_w -= proj * rg_t[0]
                            vy_w -= proj * rg_t[1]
                            omega -= proj * rg_t[2]
                            nxt = Pose2D(pose.x + vx_w * dt, pose.y + vy_w * dt, wrap_angle(pose.theta + omega * dt))

            pos_u = [(t, t.eval_fn(pose)[0]) for t in u_terms]
            pos_u = [(t, v0) for t, v0 in pos_u if v0 > 0.002]
            if pos_u:
                def _align_safe(eta: float) -> bool:
                    p_try = Pose2D(
                        pose.x + eta * vx_w * dt,
                        pose.y + eta * vy_w * dt,
                        wrap_angle(pose.theta + eta * omega * dt),
                    )
                    return all(t.eval_fn(p_try)[0] > 0.001 for t, _v0 in pos_u)

                if not _align_safe(1.0):
                    lo, hi = 0.0, 1.0
                    for _ in range(10):
                        mid = 0.5 * (lo + hi)
                        if _align_safe(mid):
                            lo = mid
                        else:
                            hi = mid
                    vx_w *= lo
                    vy_w *= lo
                    omega *= lo
        else:
            self._cross_steps += 1
            inv_gate = SignedTerm(
                label="inv_gate",
                eval_fn=lambda p, gt=prob.gate_term: (
                    -gt.eval_fn(p)[0],
                    tuple(-c for c in gt.eval_fn(p)[1]),  # type: ignore[arg-type]
                ),
            )
            cross_terms = prob.face_cbf_terms + (inv_gate,)
            phi_c, grad_c = cm.terms_potential_with_grad(cross_terms, pose, saturated=True)
            self.last_potential = phi_c
            _d2p, grad_dp = cm.se2_dist_sq_with_grad(pose, prob.post_pose)
            min_f = min((t.eval_fn(pose)[0] for t in prob.face_cbf_terms), default=1.0)
            w_bar, w_post = (4.0, 0.2) if min_f < 0.02 else (1.5, 2.0)
            gx = w_bar * grad_c[0] - w_post * 0.5 * grad_dp[0]
            gy = w_bar * grad_c[1] - w_post * 0.5 * grad_dp[1]
            gt = w_bar * grad_c[2] - w_post * 0.5 * grad_dp[2]

            r_grad = cm.riemannian_grad((gx, gy, gt))
            r_norm = cm.riemannian_norm((gx, gy, gt))
            if r_norm > 1e-9:
                scale = self.v_max / r_norm
                vx_w, vy_w, omega = r_grad[0] * scale, r_grad[1] * scale, r_grad[2] * scale
            else:
                vx_w = vy_w = omega = 0.0

        cmd = _clamp_holonomic(_world_to_body_vel(vx_w, vy_w, omega, pose.theta), self.v_max, self.omega_max)
        return self._safe_step_filter(pose, cmd, geometry, dt, scan=scan)


__all__ = ["FaceTargetedFunnel"]
