"""CLF-CBF-QP cell controller (Ames et al., ECC 2019) for holonomic & differential-drive robots."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from semantic_states.control._cell_model import (
    FaceProblem,
    SE2CellModel,
    SignedTerm,
    min_obstacle_clearance,
    obstacle_signed_distance,
    obstacle_terms_from_geometry,
    room_bound_signed_distances,
)
from semantic_states.control.funnel import _clamp_holonomic, _se2_dist_sq_directed, _world_to_body_vel
from semantic_states.core.ports import LocalGeometryProvider, LocalRangeSensor
from semantic_states.core.types import KinematicsMode, Pose2D, RangeScan, VelocityCmd, View, Wall, wrap_angle
from semantic_states.perception.range_sensor import (
    filter_scan_hit_points,
    scan_min_clearance,
    scan_step_is_safe,
)


class CLFCBFCellController:
    """CLF-CBF-QP controller supporting holonomic and differential-drive (vy == 0.0 strictly)."""

    def __init__(
        self,
        cell_model: SE2CellModel,
        kinematics: KinematicsMode = "holonomic",
        v_max: float = 1.2,
        omega_max: float = 2.5,
        clf_rate: float = 2.2,
        cbf_wall_gamma: float = 2.0,
        cbf_obs_gamma: float = 4.0,
        p_clf: float = 25.0,
        p_guard: float = 5000.0,
        robot_radius: float = 0.30,
        safety_margin: float = 0.12,
        lookahead: float = 0.18,
        max_align_steps: int = 160,
        range_sensor: Optional[LocalRangeSensor] = None,
    ) -> None:
        self.cell_model = cell_model
        self.kinematics: KinematicsMode = kinematics
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.clf_rate = float(clf_rate)
        self.cbf_wall_gamma = float(cbf_wall_gamma)
        self.cbf_obs_gamma = float(cbf_obs_gamma)
        self.p_clf = float(p_clf)
        self.p_guard = float(p_guard)
        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.lookahead = float(lookahead)
        self.max_align_steps = int(max_align_steps)
        self.range_sensor: Optional[LocalRangeSensor] = range_sensor

        self.last_phase: str = "align"
        self.last_potential: float = 0.0
        self.last_min_clearance: float = math.inf
        self.is_stalled: bool = False

        self._problem: Optional[FaceProblem] = None
        self._align_steps: int = 0
        self._prev_pose: Optional[Pose2D] = None
        self._stall_steps: int = 0
        self._tack_sign: float = 1.0
        self._committed_ccw: int = 0
        self._best_d_pre: float = math.inf
        self._no_progress_steps: int = 0
        self._drive_sign: int = 0
        self._orbiting: bool = False
        self._orbit_dir: int = 0
        self._orbit_steps: int = 0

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
        self._prev_pose = None
        self._stall_steps = 0
        self._tack_sign = 1.0
        self._committed_ccw = self._problem.prefer_ccw_sign
        self._best_d_pre = math.inf
        self._no_progress_steps = 0
        self._drive_sign = 0
        self._orbiting = False
        self._orbit_dir = 0
        self._orbit_steps = 0
        self.is_stalled = False

    def _lie_g_holonomic(self, grad_w: tuple[float, float, float], theta: float) -> tuple[float, float, float]:
        c = math.cos(theta)
        s = math.sin(theta)
        return (c * grad_w[0] + s * grad_w[1], -s * grad_w[0] + c * grad_w[1], grad_w[2])

    def _lie_g_diff_drive(self, grad_w: tuple[float, float, float], theta: float) -> tuple[float, float]:
        c = math.cos(theta)
        s = math.sin(theta)
        return (c * grad_w[0] + s * grad_w[1], grad_w[2])

    def _hard_min_clearance(self, geometry: LocalGeometryProvider, pose: Pose2D, radius: float) -> float:
        return min_obstacle_clearance(geometry, pose, radius)

    def _discrete_safety_filter(
        self,
        pose: Pose2D,
        cmd: VelocityCmd,
        geometry: LocalGeometryProvider,
        dt: float,
        scan: Optional[RangeScan] = None,
    ) -> VelocityCmd:
        if scan is not None:
            safe_r = self.robot_radius + 0.08
            if scan_step_is_safe(scan, cmd.vx * dt, cmd.vy * dt, safe_r):
                return cmd
            if not scan_step_is_safe(scan, 0.0, 0.0, safe_r):
                pts = scan.body_hit_points(max_dist=safe_r + 0.25)
                if not pts:
                    return VelocityCmd(0.0, 0.0, cmd.omega)
                cx, cy = min(pts, key=lambda p: p[0] * p[0] + p[1] * p[1])
                if cmd.vx * (-cx) + cmd.vy * (-cy) > 0.0:
                    return cmd
                return VelocityCmd(0.0, 0.0, cmd.omega)
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if scan_step_is_safe(scan, mid * cmd.vx * dt, mid * cmd.vy * dt, safe_r):
                    lo = mid
                else:
                    hi = mid
            return VelocityCmd(lo * cmd.vx, 0.0 if self.kinematics == "diff_drive" else lo * cmd.vy, cmd.omega)

        obs = geometry.get_obstacles()
        bounds = geometry.get_room_bounds()
        if not obs and bounds is None:
            return cmd

        safe_r = self.robot_radius + 1e-3
        c = math.cos(pose.theta)
        s = math.sin(pose.theta)

        def is_safe(eta: float) -> bool:
            vx_w = c * (eta * cmd.vx) - s * (eta * cmd.vy)
            vy_w = s * (eta * cmd.vx) + c * (eta * cmd.vy)
            nxt = Pose2D(pose.x + vx_w * dt, pose.y + vy_w * dt, pose.theta)
            return self._hard_min_clearance(geometry, nxt, safe_r) >= 0.0

        if is_safe(1.0):
            return cmd
        if not is_safe(0.0):
            return VelocityCmd(0.0, 0.0, cmd.omega)
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if is_safe(mid):
                lo = mid
            else:
                hi = mid
        return VelocityCmd(lo * cmd.vx, 0.0 if self.kinematics == "diff_drive" else lo * cmd.vy, cmd.omega)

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
            self.last_min_clearance = self._hard_min_clearance(geometry, pose, self.robot_radius)

        if self.last_min_clearance < 0.0:
            if scan is not None:
                pts = scan.body_hit_points(max_dist=self.robot_radius + 0.5)
                if pts:
                    bx, by = min(pts, key=lambda p: p[0] * p[0] + p[1] * p[1])
                    d = max(math.hypot(bx, by), 1e-6)
                    nx, ny = -bx / d, -by / d
                    if self.kinematics == "diff_drive":
                        v = math.copysign(min(self.v_max, 0.5), nx) if abs(nx) > 1e-4 else 0.0
                        return VelocityCmd(v, 0.0, 0.0)
                    return _clamp_holonomic(VelocityCmd(nx * 0.6, ny * 0.6, 0.0), self.v_max, self.omega_max)
            else:
                worst_h = math.inf
                worst_g = (1.0, 0.0, 0.0)
                for o in geometry.get_obstacles():
                    h, g = obstacle_signed_distance(o, pose, self.robot_radius)
                    if h < worst_h:
                        worst_h, worst_g = h, g
                bounds = geometry.get_room_bounds()
                if bounds is not None:
                    for h, g in room_bound_signed_distances(bounds, pose, self.robot_radius):
                        if h < worst_h:
                            worst_h, worst_g = h, g
                if self.kinematics == "diff_drive":
                    lg = self._lie_g_diff_drive(worst_g, pose.theta)
                    v = math.copysign(min(self.v_max, 0.5), lg[0]) if abs(lg[0]) > 1e-4 else 0.0
                    return VelocityCmd(v, 0.0, 0.0)
                lg3 = self._lie_g_holonomic(worst_g, pose.theta)
                return _clamp_holonomic(VelocityCmd(lg3[0] * 0.6, lg3[1] * 0.6, 0.0), self.v_max, self.omega_max)

        moved_step = 0.0
        if self._prev_pose is not None:
            moved_step = math.sqrt(cm.se2_dist_sq_with_grad(pose, self._prev_pose)[0])
            if moved_step < 1e-4:
                self._stall_steps += 1
                if self._stall_steps > 0 and self._stall_steps % 6 == 0:
                    self._tack_sign = -self._tack_sign
            else:
                self._stall_steps = 0
        self._prev_pose = pose
        if self._stall_steps >= 35:
            self.is_stalled = True

        gate_val, _ = prob.gate_term.eval_fn(pose)
        all_face_min = min((t.eval_fn(pose)[0] for t in prob.face_cbf_terms), default=1.0)
        d_pre = math.sqrt(cm.se2_dist_sq_with_grad(pose, prob.pre_pose)[0])
        gate_ok = (0.0 < gate_val < 0.25) if prob.case == "enter" else (gate_val < 0.25)

        if self.last_phase == "align":
            if d_pre < self._best_d_pre - 0.02:
                self._best_d_pre = d_pre
                self._no_progress_steps = 0
            elif not (self._orbiting and moved_step > 0.004 and self._orbit_steps < 140):
                self._no_progress_steps += 1
                if self._no_progress_steps > 0 and self._no_progress_steps % 20 == 0:
                    self._tack_sign = -self._tack_sign
                if self._no_progress_steps >= (120 if self.kinematics == "diff_drive" else 60):
                    self.is_stalled = True

            if self.kinematics == "diff_drive" and prob.gate_wall.kind in ("cone_plus", "cone_minus"):
                pos_face_min = min(
                    (
                        t.eval_fn(pose)[0]
                        for t in prob.face_cbf_terms
                        if t.wall is None or t.wall.kind not in ("cone_plus", "cone_minus")
                    ),
                    default=1.0,
                )
                p_obj = geometry.get_object_positions()[prob.gate_wall.a]
                phi_obj = math.atan2(p_obj[1] - pose.y, p_obj[0] - pose.x)
                theta_wall = phi_obj - cm.sensor.alpha if prob.gate_wall.kind == "cone_plus" else phi_obj + cm.sensor.alpha
                if prob.gate_wall.kind == "cone_plus":
                    theta_cross = wrap_angle(theta_wall - 0.08 if prob.case == "leave" else theta_wall + 0.08)
                else:
                    theta_cross = wrap_angle(theta_wall + 0.08 if prob.case == "leave" else theta_wall - 0.08)
                cross_face_min = min(
                    (t.eval_fn(Pose2D(pose.x, pose.y, theta_cross))[0] for t in prob.face_cbf_terms),
                    default=1.0,
                )
                if pos_face_min > 0.02 and cross_face_min > 0.02 and (
                    (prob.case == "enter" and all_face_min > 0.015 and 0.0 < gate_val < 0.45)
                    or (prob.case == "leave" and gate_val > 0.0)
                ):
                    self.last_phase = "cross"
                    self._drive_sign = 0
                    self._orbiting = False
                    self._orbit_dir = 0
                    self._orbit_steps = 0

        if self.last_phase == "align":
            if (
                (all_face_min > 0.025 and gate_ok)
                or (d_pre < 0.12 and all_face_min > 0.01)
                or (self._align_steps >= self.max_align_steps and all_face_min > -0.01)
            ):
                self.last_phase = "cross"
                self._drive_sign = 0
                self._orbiting = False
                self._orbit_dir = 0
                self._orbit_steps = 0

        if self.last_phase == "align":
            self._align_steps += 1
            target = prob.pre_pose
            guard_terms: list[SignedTerm] = (
                list(prob.u_cbf_terms)
                if prob.case == "enter"
                else list(prob.u_cbf_terms) + [prob.gate_term]
            )
            for vt in prob.v_guard_terms:
                if vt.eval_fn(pose)[0] >= 0.04:
                    guard_terms.append(vt)
        else:
            target = prob.post_pose
            guard_terms = list(prob.face_cbf_terms)
            if self.kinematics == "diff_drive" and prob.gate_wall.kind in ("cone_plus", "cone_minus"):
                p_obj = geometry.get_object_positions()[prob.gate_wall.a]
                phi_obj = math.atan2(p_obj[1] - pose.y, p_obj[0] - pose.x)
                theta_wall = phi_obj - cm.sensor.alpha if prob.gate_wall.kind == "cone_plus" else phi_obj + cm.sensor.alpha
                if prob.gate_wall.kind == "cone_plus":
                    theta_tgt = wrap_angle(theta_wall - 0.35) if prob.case == "leave" else wrap_angle(theta_wall + 0.35)
                else:
                    theta_tgt = wrap_angle(theta_wall + 0.35) if prob.case == "leave" else wrap_angle(theta_wall - 0.35)
                target = Pose2D(pose.x, pose.y, theta_tgt)

        dx = pose.x - target.x
        dy = pose.y - target.y
        rho = math.hypot(dx, dy)

        obs_clear_req = self.robot_radius + (max(self.safety_margin, 0.14) if scan is not None else self.safety_margin)
        body_hits = (
            filter_scan_hit_points(scan, max_dist=obs_clear_req + 0.85, sector_deg=15.0)
            if scan is not None
            else []
        )
        hard_obs_terms = () if scan is not None else obstacle_terms_from_geometry(geometry, obs_clear_req)

        if self.kinematics == "holonomic":
            if self.last_phase == "align":
                if self._committed_ccw != 0 and abs(wrap_angle(target.theta - pose.theta)) <= 0.35:
                    self._committed_ccw = 0
                v_val, v_grad = _se2_dist_sq_directed(cm, pose, target, self._committed_ccw)
            else:
                v_val, v_grad = cm.se2_dist_sq_with_grad(pose, target)
            v_val *= 0.5
            v_grad = (0.5 * v_grad[0], 0.5 * v_grad[1], 0.5 * v_grad[2])
        else:
            des_xy = (target.x, target.y)
            orbit_active = False
            if rho > 0.05:
                dir_x, dir_y = -dx, -dy
                psi = math.atan2(dir_y, dir_x)
                if self.last_phase == "align" and rho > 0.25:
                    hv_thresh = 0.72 if self._orbiting else 0.40
                    dot_thresh = 0.05 * rho if self._orbiting else -0.15 * rho
                    blk_candidates: list[tuple[float, tuple[float, float, float]]] = []
                    for gt in guard_terms:
                        if gt.wall is not None and gt.wall.kind == "rmin":
                            hv, hg = gt.eval_fn(pose)
                            if hv < hv_thresh and (dir_x * hg[0] + dir_y * hg[1]) < dot_thresh:
                                blk_candidates.append((hv, hg))
                    for ot in hard_obs_terms:
                        hv, hg = ot.eval_fn(pose)
                        if hv < hv_thresh and (dir_x * hg[0] + dir_y * hg[1]) < dot_thresh:
                            blk_candidates.append((hv, hg))
                    if scan is not None and body_hits:
                        c_o, s_o = math.cos(pose.theta), math.sin(pose.theta)
                        for xb, yb in body_hits:
                            d_b = math.hypot(xb, yb)
                            if d_b < 1e-6:
                                continue
                            hv_b = d_b - obs_clear_req
                            if hv_b < hv_thresh:
                                nbx, nby = -xb / d_b, -yb / d_b
                                hg_w = (c_o * nbx - s_o * nby, s_o * nbx + c_o * nby, 0.0)
                                if (dir_x * hg_w[0] + dir_y * hg_w[1]) < dot_thresh:
                                    blk_candidates.append((hv_b, hg_w))
                    if blk_candidates:
                        self._orbiting = True
                        self._orbit_steps += 1
                        hv_blk, g_blk = min(blk_candidates, key=lambda item: item[0])
                        t1 = (-g_blk[1], g_blk[0])
                        t2 = (g_blk[1], -g_blk[0])
                        if self._orbit_dir == 0:
                            d1 = dir_x * t1[0] + dir_y * t1[1]
                            d2 = dir_x * t2[0] + dir_y * t2[1]
                            self._orbit_dir = (
                                (1 if self._tack_sign >= 0.0 else -1)
                                if abs(d1 - d2) < 0.25 * rho
                                else (1 if d1 >= d2 else -1)
                            )
                        tx, ty = t1 if self._orbit_dir >= 0 else t2
                        out_w = 0.35 if hv_blk < 0.30 else (0.15 if hv_blk < 0.50 else 0.0)
                        psi = math.atan2(ty + out_w * g_blk[1], tx + out_w * g_blk[0])
                        des_xy = (pose.x + 0.8 * math.cos(psi), pose.y + 0.8 * math.sin(psi))
                        orbit_active = True
                    else:
                        self._orbiting = False
                        self._orbit_dir = 0
                        self._orbit_steps = 0
                else:
                    self._orbiting = False
                    self._orbit_dir = 0
                    self._orbit_steps = 0

                def _heading_blocked(th_cand: float) -> bool:
                    dth = wrap_angle(th_cand - pose.theta)
                    if abs(dth) < 0.08:
                        return False
                    sgn = 1.0 if dth > 0.0 else -1.0
                    for gt in guard_terms:
                        gv, gg = gt.eval_fn(pose)
                        if gv < 0.25 and sgn * gg[2] < -0.15:
                            return True
                    return False

                th_a, th_b = psi, wrap_angle(psi + math.pi)
                blk_a, blk_b = _heading_blocked(th_a), _heading_blocked(th_b)
                if blk_a and not blk_b:
                    self._drive_sign = -1
                elif blk_b and not blk_a:
                    self._drive_sign = 1
                elif blk_a and blk_b:
                    self._drive_sign = 0

                if self._drive_sign == 1:
                    psi_fwd = th_a
                elif self._drive_sign == -1:
                    psi_fwd = th_b
                else:
                    psi_fwd = th_a if abs(wrap_angle(th_a - pose.theta)) <= math.pi / 2.0 else th_b
                if self._drive_sign != 0 and abs(wrap_angle(psi_fwd - pose.theta)) < 1.2:
                    self._drive_sign = 0

                c_t, s_t = math.cos(pose.theta), math.sin(pose.theta)
                if abs(-s_t * dir_x + c_t * dir_y) > 0.08 and abs(c_t * dir_x + s_t * dir_y) < 0.12:
                    min_range_g = min(
                        (
                            t.eval_fn(pose)[0]
                            for t in guard_terms
                            if t.wall is not None and t.wall.kind in ("rmin", "rmax")
                        ),
                        default=1.0,
                    )
                    if min_range_g < 0.06:
                        self._tack_sign = -self._tack_sign
                if orbit_active or rho > 0.18:
                    theta_des = psi_fwd
                else:
                    w_pos = (rho - 0.05) / 0.13
                    theta_des = wrap_angle(target.theta + w_pos * wrap_angle(psi_fwd - target.theta))
            else:
                self._orbiting = False
                self._orbit_dir = 0
                self._orbit_steps = 0
                theta_des = target.theta
            des_pose = Pose2D(des_xy[0], des_xy[1], theta_des)
            if self.last_phase == "align" and rho <= 0.05:
                v_val, v_grad = _se2_dist_sq_directed(cm, pose, des_pose, self._committed_ccw)
            elif self.last_phase == "cross" and prob.gate_wall.kind in ("cone_plus", "cone_minus"):
                ccw_use = self._committed_ccw if abs(wrap_angle(target.theta - pose.theta)) > 1.5 else 0
                v_val, v_grad = _se2_dist_sq_directed(cm, pose, target, ccw_use)
            else:
                v_val, v_grad = cm.se2_dist_sq_with_grad(pose, des_pose)
            v_val *= 0.5
            v_grad = (0.5 * v_grad[0], 0.5 * v_grad[1], 0.5 * v_grad[2])

        self.last_potential = -v_val

        is_holo = self.kinematics == "holonomic"
        n_u = 3 if is_holo else 2
        idx_d_clf, idx_d_guard_pos, idx_d_guard_neg = n_u, n_u + 1, n_u + 2
        n_z = n_u + (3 if is_holo else 4)

        rows_A: list[list[float]] = []
        rows_b: list[float] = []

        lg_v = self._lie_g_holonomic(v_grad, pose.theta) if is_holo else self._lie_g_diff_drive(v_grad, pose.theta)
        row_clf = list(lg_v) + [0.0] * (n_z - n_u)
        row_clf[idx_d_clf] = -1.0
        rows_A.append(row_clf)
        rows_b.append(-self.clf_rate * v_val)

        for gt in guard_terms:
            gv, gg = gt.eval_fn(pose)
            if gv > 0.65:
                continue
            lg_g = self._lie_g_holonomic(gg, pose.theta) if is_holo else self._lie_g_diff_drive(gg, pose.theta)
            row = [-c for c in lg_g] + [0.0] * (n_z - n_u)
            if gv >= 0.0:
                row[idx_d_guard_pos] = -1.0
                rhs = self.cbf_wall_gamma * (gv - min(0.02, 0.5 * gv))
            else:
                row[idx_d_guard_neg] = -1.0
                rhs = self.cbf_wall_gamma * gv
            rows_A.append(row)
            rows_b.append(rhs)

        eps_dt = 0.5 * self.v_max * dt
        if scan is not None:
            for xb, yb in body_hits:
                d_b = math.hypot(xb, yb)
                if d_b < 1e-6:
                    continue
                hv = d_b - obs_clear_req
                nx, ny = -xb / d_b, -yb / d_b
                row = ([-nx, -ny, 0.0] if is_holo else [-nx, 0.0]) + [0.0] * (n_z - n_u)
                rows_A.append(row)
                rows_b.append(self.cbf_obs_gamma * (hv - eps_dt))
        else:
            for ot in hard_obs_terms:
                hv, hg = ot.eval_fn(pose)
                lg_h = self._lie_g_holonomic(hg, pose.theta) if is_holo else self._lie_g_diff_drive(hg, pose.theta)
                rows_A.append([-c for c in lg_h] + [0.0] * (n_z - n_u))
                rows_b.append(self.cbf_obs_gamma * (hv - eps_dt))

        if not is_holo:
            if scan is not None:
                for xb, yb in body_hits:
                    dlx, dly = self.lookahead - xb, -yb
                    dl = math.hypot(dlx, dly)
                    if dl < 1e-6 or (dl - obs_clear_req) > 0.6:
                        continue
                    rows_A.append([-(dlx / dl), -self.lookahead * (dly / dl), 0.0, 0.0, 0.0, -1.0])
                    rows_b.append(self.cbf_obs_gamma * (dl - obs_clear_req))
            else:
                ql = Pose2D(
                    pose.x + self.lookahead * math.cos(pose.theta),
                    pose.y + self.lookahead * math.sin(pose.theta),
                    pose.theta,
                )
                c_t, s_t = math.cos(pose.theta), math.sin(pose.theta)
                for ot in hard_obs_terms:
                    hv, hg = ot.eval_fn(ql)
                    if hv > 0.6:
                        continue
                    lv = c_t * hg[0] + s_t * hg[1]
                    lw = self.lookahead * (-s_t * hg[0] + c_t * hg[1])
                    rows_A.append([-lv, -lw, 0.0, 0.0, 0.0, -1.0])
                    rows_b.append(self.cbf_obs_gamma * hv)

        A = np.asarray(rows_A, dtype=float)
        b = np.asarray(rows_b, dtype=float)
        if is_holo:
            H_diag = np.array([1.0, 1.0, 0.6, self.p_clf, 2000.0, 500.0], dtype=float)
            c_lin = np.array([0.0, 0.0, 0.0, 0.0, 400.0, 100.0], dtype=float)
            bounds = [(-self.v_max, self.v_max), (-self.v_max, self.v_max), (-self.omega_max, self.omega_max), (0.0, 1e4), (0.0, 1e4), (0.0, 1e4)]
        else:
            H_diag = np.array([1.0, 0.4, self.p_clf, 2000.0, 500.0, 100.0], dtype=float)
            c_lin = np.array([0.0, 0.0, 0.0, 400.0, 100.0, 40.0], dtype=float)
            bounds = [(-self.v_max, self.v_max), (-self.omega_max, self.omega_max), (0.0, 1e4), (0.0, 1e4), (0.0, 1e4), (0.0, 1e4)]

        inv_s = 1.0 / 50.0
        Hs, cs = H_diag * inv_s, c_lin * inv_s
        res = minimize(
            fun=lambda z: 0.5 * float(np.sum(Hs * z * z)) + float(np.dot(cs, z)),
            x0=np.zeros(n_z, dtype=float),
            jac=lambda z: Hs * z + cs,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": lambda z: b - A @ z, "jac": lambda _z: -A},
            options={"maxiter": 60, "ftol": 1e-7},
        )
        if res.success and np.all(np.isfinite(res.x)):
            raw_cmd = VelocityCmd(float(res.x[0]), float(res.x[1]), float(res.x[2])) if is_holo else VelocityCmd(float(res.x[0]), 0.0, float(res.x[1]))
        else:
            raw_cmd = VelocityCmd(0.0, 0.0, 0.0)

        v_norm_raw = math.hypot(raw_cmd.vx, raw_cmd.vy)
        if is_holo and v_norm_raw > self.v_max and v_norm_raw > 1e-12:
            sc = self.v_max / v_norm_raw
            cmd = _clamp_holonomic(VelocityCmd(raw_cmd.vx * sc, raw_cmd.vy * sc, raw_cmd.omega * sc), self.v_max, self.omega_max)
        else:
            cmd = _clamp_holonomic(raw_cmd, self.v_max, self.omega_max)
        if not is_holo:
            cmd = VelocityCmd(cmd.vx, 0.0, cmd.omega)
        cmd = self._discrete_safety_filter(pose, cmd, geometry, dt, scan=scan)

        if self.last_phase == "align" and d_pre < 0.08 and all_face_min > 0.005:
            self.last_phase = "cross"
            self._drive_sign = 0
            self._orbiting = False
            self._orbit_dir = 0
            self._orbit_steps = 0

        if self.last_phase == "align":
            u_align_check = prob.u_cbf_terms if prob.case == "enter" else (prob.u_cbf_terms + (prob.gate_term,))
            pos_u = [(t, t.eval_fn(pose)[0]) for t in u_align_check]
            pos_u = [(t, v0) for t, v0 in pos_u if v0 > 0.0]
            if pos_u:
                c_t, s_t = math.cos(pose.theta), math.sin(pose.theta)

                def _stage1_safe(eta: float) -> bool:
                    vx_w = c_t * (eta * cmd.vx) - s_t * (eta * cmd.vy)
                    vy_w = s_t * (eta * cmd.vx) + c_t * (eta * cmd.vy)
                    p_try = Pose2D(pose.x + vx_w * dt, pose.y + vy_w * dt, wrap_angle(pose.theta + eta * cmd.omega * dt))
                    return all(t.eval_fn(p_try)[0] > min(0.001, 0.5 * v0) for t, v0 in pos_u)

                if not _stage1_safe(1.0):
                    lo, hi = 0.0, 1.0
                    for _ in range(10):
                        mid = 0.5 * (lo + hi)
                        if _stage1_safe(mid):
                            lo = mid
                        else:
                            hi = mid
                    if lo > 0.05:
                        cmd = VelocityCmd(lo * cmd.vx, 0.0 if not is_holo else lo * cmd.vy, lo * cmd.omega)
                    else:
                        t_worst, _ = min(pos_u, key=lambda item: item[1])
                        _wv, wg = t_worst.eval_fn(pose)
                        if is_holo:
                            rg = cm.riemannian_grad(wg)
                            rn = max(cm.riemannian_norm(wg), 1e-9)
                            cmd = _clamp_holonomic(_world_to_body_vel(0.25 * rg[0] / rn, 0.25 * rg[1] / rn, 0.25 * rg[2] / rn, pose.theta), self.v_max, self.omega_max)
                        else:
                            lg = self._lie_g_diff_drive(wg, pose.theta)
                            if abs(lg[1]) > 0.05:
                                cmd = VelocityCmd(0.0, 0.0, math.copysign(min(0.4, self.omega_max), lg[1]))
                            elif abs(lg[0]) > 0.05:
                                cmd = VelocityCmd(math.copysign(min(0.25, self.v_max), lg[0]), 0.0, 0.0)
                            else:
                                cmd = VelocityCmd(0.0, 0.0, 0.0)
                        cmd = self._discrete_safety_filter(pose, cmd, geometry, dt, scan=scan)
        return cmd


__all__ = ["CLFCBFCellController"]
