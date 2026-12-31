"""100% egocentric image-space CLF-CBF controller (zero centroids, zero world/odom pose).

Metric-free module: zero imports of OracleGeometryProvider, adapters, web, or ROS,
and zero `env.get_pose()` / `backend.get_gt_pose()` calls.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from semantic_states.core.ports import LocalGeometryProvider, LocalRangeSensor
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    EdgeVisualSignature,
    KinematicsMode,
    Pose2D,
    Relation,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
    wrap_angle,
)
from semantic_states.perception.range_sensor import (
    filter_scan_hit_points,
    points_step_is_safe,
    scan_hit_points_all,
    scan_min_clearance,
)

Grad3 = tuple[float, float, float]


def image_wall_value_and_grad(
    vis_obs: VisualObservation,
    wall_kind: str,
    a: str,
    b: str = "",
    sign: int = 1,
) -> Optional[tuple[float, Grad3]]:
    """Return exact (val, (dval/dvx, dval/dvy, dval/domega)) in robot body frame."""
    s = 1.0 if sign >= 0 else -1.0
    da = vis_obs.get(a)
    if da is None:
        return None
    ba = float(da.bearing)
    ra = float(da.depth)
    ra_inv = 1.0 / max(ra, 0.25)
    ca, sa = math.cos(ba), math.sin(ba)

    if wall_kind in ("g_max", "rmax"):
        return (float(vis_obs.r_max) - ra, (ca, sa, 0.0))
    if wall_kind in ("g_min", "rmin"):
        return (ra - float(vis_obs.r_min), (-ca, -sa, 0.0))
    if wall_kind in ("g_left", "cone_plus"):
        return (float(vis_obs.alpha) - ba, (-sa * ra_inv, ca * ra_inv, 1.0))
    if wall_kind in ("g_right", "cone_minus"):
        return (float(vis_obs.alpha) + ba, (sa * ra_inv, -ca * ra_inv, -1.0))

    if wall_kind in (LEFT_OF, IN_FRONT_OF):
        db = vis_obs.get(b)
        if db is None:
            return None
        bb = float(db.bearing)
        rb = float(db.depth)
        rb_inv = 1.0 / max(rb, 0.25)
        cb, sb = math.cos(bb), math.sin(bb)
        if wall_kind == LEFT_OF:
            val = s * wrap_angle(ba - bb)
            gvx = s * (sa * ra_inv - sb * rb_inv)
            gvy = s * (cb * rb_inv - ca * ra_inv)
            return (val, (gvx, gvy, 0.0))
        val = s * (rb - ra)
        return (val, (s * (ca - cb), s * (sa - sb), 0.0))

    return None


def _clamp_cmd(cmd: VelocityCmd, kinematics: KinematicsMode, v_max: float, omega_max: float) -> VelocityCmd:
    vx = float(cmd.vx)
    vy = 0.0 if kinematics == "diff_drive" else float(cmd.vy)
    vn = math.hypot(vx, vy)
    if vn > v_max and vn > 1e-12:
        sc = v_max / vn
        vx *= sc
        vy *= sc
    om = min(max(float(cmd.omega), -omega_max), omega_max)
    return VelocityCmd(vx, vy, om)


def _active_rel_sign(view: View, kind: str, a: str, b: str) -> Optional[int]:
    if Relation(kind, a, b) in view.relations:
        return 1
    if Relation(kind, b, a) in view.relations:
        return -1
    return None


class EgocentricImageController:
    """Image-space CLF-CBF CellController operating solely on live VisualObservation & RangeScan."""

    def __init__(
        self,
        sensor_config: ConeSensorConfig,
        kinematics: KinematicsMode = "holonomic",
        range_sensor: Optional[LocalRangeSensor] = None,
        sensor: Optional[Any] = None,
        v_max: float = 1.2,
        omega_max: float = 2.4,
        robot_radius: float = 0.30,
        safety_margin: float = 0.12,
        clf_rate: float = 1.6,
        cbf_obs_gamma: float = 3.0,
        cbf_guard_gamma: float = 2.0,
        smooth_weight: float = 0.22,
    ) -> None:
        self.sensor_config = sensor_config
        self.kinematics: KinematicsMode = "diff_drive" if kinematics == "diff_drive" else "holonomic"
        self.range_sensor: Optional[LocalRangeSensor] = range_sensor
        self.sensor: Optional[Any] = sensor
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.clf_rate = float(clf_rate)
        self.cbf_obs_gamma = float(cbf_obs_gamma)
        self.cbf_guard_gamma = float(cbf_guard_gamma)
        self.smooth_weight = max(0.0, float(smooth_weight))

        self.last_phase: str = "align"
        self.last_potential: float = 0.0
        self.last_min_clearance: float = math.inf
        self.is_stalled: bool = False

        self._prev_cmd: Optional[VelocityCmd] = None
        self._next_view: Optional[View] = None
        self._next_walls: tuple[Wall, ...] = ()
        self._fused_rot: bool = False
        self._edge_sig: Optional[EdgeVisualSignature] = None
        self._edge_rev_sig: Optional[EdgeVisualSignature] = None
        self._edge_rot_sign: int = 0
        self._edge_is_rot: bool = False
        self._edge_retry_count: int = 0
        self._mode: str = "relation"
        self._target_wall: Optional[Wall] = None
        self._target_obj: str = ""
        self._steps: int = 0
        self._align_steps: int = 0
        self._empty_rot_acc: float = 0.0
        self._empty_leg_steps: int = 0
        self._prev_img_sig: Optional[tuple[tuple[str, float, float], ...]] = None
        self._stall_steps: int = 0
        self._vis_stage: str = "align"
        self._sweep_reversals: int = 0
        self._sig_push_steps: int = 0
        self._orb_sign: int = 1
        self._orb_block_ticks: int = 0
        self._dd_orb_rev: bool = False
        self._dd_wall_rev: bool = False
        self._dd_block_ticks: int = 0
        self._last_push_wall: Optional[Wall] = None
        self._entry_center_steps: int = 0
        self._push_dir_ema: Optional[tuple[float, float]] = None
        self._in_transit: bool = False

    @property
    def _is_noisy(self) -> bool:
        return bool(getattr(self.sensor, "is_noisy", False))

    def reset_navigation(self) -> None:
        self._prev_cmd = None
        self._next_view = None
        self._next_walls = ()
        self._fused_rot = False
        self._push_dir_ema = None
        self._in_transit = False

    def set_lookahead_context(
        self,
        next_view: Optional[View],
        next_edge_walls: Sequence[Wall],
        *,
        fused_rot: bool = False,
        in_transit: bool = False,
    ) -> None:
        self._next_view = next_view
        self._next_walls = tuple(next_edge_walls)
        self._fused_rot = bool(fused_rot)
        self._in_transit = bool(in_transit)

    def set_edge_context(self, u: int, v: int, edge_info: Any, sensor: Any, *, retry_count: int = 0) -> None:
        if sensor is not None:
            self.sensor = sensor
        self._edge_sig = None
        self._edge_rev_sig = None
        self._edge_rot_sign = 0
        self._edge_is_rot = False
        self._edge_retry_count = max(0, int(retry_count))
        if edge_info is None:
            return
        self._edge_sig = edge_info.signature(u, v) if hasattr(edge_info, "signature") else None
        self._edge_rev_sig = edge_info.signature(v, u) if hasattr(edge_info, "signature") else None
        kinds = getattr(edge_info, "kinds", set())
        self._edge_is_rot = ("rot" in kinds) and ("trans" not in kinds) and ("holonomic" not in kinds)
        if self._edge_sig is not None and self._edge_sig.kind == "rot" and self._edge_sig.sign != 0:
            self._edge_rot_sign = 1 if self._edge_sig.sign > 0 else -1
            self._edge_is_rot = True
        if self._edge_rot_sign == 0:
            for src, dst, kind, sgn in sorted(getattr(edge_info, "moves", ())):
                if src == u and dst == v and kind == "rot" and sgn != 0:
                    self._edge_rot_sign = 1 if sgn > 0 else -1
                    self._edge_is_rot = True
                    break
        if self._edge_rot_sign == 0 and self._edge_rev_sig is not None and self._edge_rev_sig.kind == "rot":
            if self._edge_rev_sig.sign != 0:
                self._edge_rot_sign = -1 if self._edge_rev_sig.sign > 0 else 1

    def reset_edge(
        self,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        pose: Pose2D,
        geometry: Optional[LocalGeometryProvider] = None,
    ) -> None:
        _ = (pose, geometry)
        self._steps = 0
        self._align_steps = 0
        self._empty_rot_acc = 0.0
        self._empty_leg_steps = 0
        self._prev_img_sig = None
        self._stall_steps = 0
        self.is_stalled = False
        self.last_potential = 0.0
        self._vis_stage = "align"
        self._sweep_reversals = 0
        self._sig_push_steps = 0
        self._orb_sign = 1
        self._orb_block_ticks = 0
        self._dd_orb_rev = False
        self._dd_wall_rev = False
        self._dd_block_ticks = 0
        self._last_push_wall = None
        self._entry_center_steps = 0
        self._push_dir_ema = None

        entering = sorted(dst_view.visible - src_view.visible)
        exiting = sorted(src_view.visible - dst_view.visible)
        rel_walls = [w for w in edge_walls if w.is_relation and w.a in src_view.visible and w.b in src_view.visible]

        if entering:
            self._mode = "vis_entry"
            self._target_obj = entering[0]
            self._target_wall = edge_walls[0] if edge_walls else None
            has_shared = bool(src_view.visible & dst_view.visible)
            if has_shared and self._edge_retry_count >= 1 and (not self._edge_is_rot):
                self._vis_stage = "orbit"
                self._orb_sign = 1 if (self._edge_retry_count % 2 == 1) else -1
                self.last_phase = "cross"
            else:
                has_anc = bool(
                    (not self._edge_is_rot)
                    and (not self._fused_rot)
                    and self._edge_sig is not None
                    and self._edge_sig.count >= (2 if self.kinematics == "diff_drive" else 1)
                    and self._edge_sig.anchors
                    and has_shared
                )
                self._vis_stage = "align" if has_anc else "sweep"
                self._orb_sign = self._edge_rot_sign if self._edge_rot_sign != 0 else 1
                self.last_phase = "align" if has_anc else "cross"
        elif exiting:
            self._mode = "vis_exit"
            self._target_obj = exiting[0]
            self._target_wall = edge_walls[0] if edge_walls else None
            self.last_phase = "cross"
        elif rel_walls:
            self._mode = "relation"
            self._target_wall = rel_walls[0]
            self._target_obj = ""
            self.last_phase = "cross"
        else:
            self._mode = "vis_entry"
            self._target_obj = ""
            self._target_wall = edge_walls[0] if edge_walls else None
            self.last_phase = "cross"

    def _corner_cut_shift(
        self,
        vis_obs: VisualObservation,
        current_view: View,
        tx: float,
        ty: float,
        val_lo: float,
        val_hi: float,
        val_cur: float,
    ) -> float:
        if self.kinematics == "diff_drive" or (not self._in_transit) or (not self._next_walls):
            return val_cur
        nw = self._next_walls[0]
        if not nw.a:
            return val_cur
        vg2: Optional[tuple[float, Grad3]] = None
        if nw.is_relation:
            sgn2 = _active_rel_sign(current_view, nw.kind, nw.a, nw.b)
            if sgn2 is None and self._next_view is not None:
                ns = _active_rel_sign(self._next_view, nw.kind, nw.a, nw.b)
                sgn2 = -ns if ns is not None else 1
            vg2 = image_wall_value_and_grad(vis_obs, nw.kind, nw.a, nw.b, sign=(sgn2 if sgn2 is not None else 1))
        else:
            da2 = vis_obs.get(nw.a)
            if da2 is not None:
                wk = min(
                    (da2.margin_left, "g_left"),
                    (da2.margin_right, "g_right"),
                    (da2.margin_far, "g_max"),
                    (da2.margin_near, "g_min"),
                    key=lambda x: x[0],
                )[1]
                vg2 = image_wall_value_and_grad(vis_obs, wk, nw.a)
        if vg2 is None:
            return val_cur
        val2, (g2x, g2y, _g2w) = vg2
        dval2_dt = g2x * tx + g2y * ty
        if abs(dval2_dt) < 0.08:
            return val_cur
        step = min(0.85, max(0.20, 0.70 * abs(float(val2)) / max(abs(dval2_dt), 0.25)))
        target = val_cur + (step if dval2_dt < 0.0 else -step)
        return max(val_lo, min(val_hi, target))

    def _lookahead_nudge(self, vis_obs: VisualObservation, current_view: View) -> tuple[float, float, float]:
        if not self._next_walls:
            return (0.0, 0.0, 0.0)
        gain = 0.26 if (self._in_transit and self.kinematics != "diff_drive") else 0.18
        for nw in self._next_walls:
            if not nw.a:
                continue
            if nw.is_relation:
                sgn = _active_rel_sign(current_view, nw.kind, nw.a, nw.b)
                if sgn is None and self._next_view is not None:
                    ns = _active_rel_sign(self._next_view, nw.kind, nw.a, nw.b)
                    sgn = -ns if ns is not None else 1
                vg = image_wall_value_and_grad(vis_obs, nw.kind, nw.a, nw.b, sign=(sgn if sgn is not None else 1))
                if vg is None:
                    continue
                _val, (gx, gy, gw) = vg
                norm = math.sqrt(gx * gx + gy * gy + 1e-12)
                if norm < 1e-4:
                    continue
                sc = gain * self.v_max / norm
                return (-gx * sc, (0.0 if self.kinematics == "diff_drive" else -gy * sc), -gain * gw)
            da = vis_obs.get(nw.a)
            if da is not None:
                return (0.0, 0.0, -gain * self.omega_max if da.margin_left <= da.margin_right else gain * self.omega_max)
        return (0.0, 0.0, 0.0)

    def _apply_lidar_cbf(self, cmd: VelocityCmd, dt: float) -> VelocityCmd:
        cmd = _clamp_cmd(cmd, self.kinematics, self.v_max, self.omega_max)
        if self.range_sensor is None:
            self.last_min_clearance = math.inf
            self._prev_cmd = cmd
            return cmd
        scan = self.range_sensor.scan()
        self.last_min_clearance = float(scan_min_clearance(scan, self.robot_radius))
        clearance_req = self.robot_radius + 0.14
        hit_pts = filter_scan_hit_points(scan, max_dist=clearance_req + 0.85, sector_deg=15.0)
        vx, vy, om = cmd.vx, cmd.vy, cmd.omega

        for xb, yb in hit_pts:
            d = math.hypot(xb, yb)
            if d < 1e-6:
                continue
            nx, ny = -xb / d, -yb / d
            h = d - clearance_req
            dot = vx * nx + vy * ny
            min_dot = -self.cbf_obs_gamma * h
            if dot < min_dot:
                if self.kinematics == "diff_drive":
                    if abs(nx) > 0.15:
                        vx_lim = min_dot / nx
                        vx = max(vx, vx_lim) if nx > 0.0 else min(vx, vx_lim)
                    if xb > 0.0 and h < 0.25 and abs(om) < 0.35:
                        om = -self.omega_max * 0.55 if yb >= 0.0 else self.omega_max * 0.55
                else:
                    push = min_dot - dot
                    vx += push * nx
                    vy += push * ny

        out = _clamp_cmd(VelocityCmd(vx, vy, om), self.kinematics, self.v_max, self.omega_max)
        safe_r = self.robot_radius + 0.14
        all_hits = scan_hit_points_all(scan, max_dist=safe_r + max(self.v_max * dt, 0.30))
        if points_step_is_safe(all_hits, out.vx * dt, out.vy * dt, safe_r):
            self._prev_cmd = out
            return out
        if not points_step_is_safe(all_hits, 0.0, 0.0, safe_r):
            if not all_hits:
                res_cmd = VelocityCmd(0.0, 0.0, out.omega)
                self._prev_cmd = res_cmd
                return res_cmd
            cx, cy = min(all_hits, key=lambda p: p[0] * p[0] + p[1] * p[1])
            if out.vx * (-cx) + out.vy * (-cy) > 0.0:
                self._prev_cmd = out
                return out
            res_cmd = VelocityCmd(0.0, 0.0, out.omega)
            self._prev_cmd = res_cmd
            return res_cmd
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if points_step_is_safe(all_hits, mid * out.vx * dt, mid * out.vy * dt, safe_r):
                lo = mid
            else:
                hi = mid
        res_cmd = VelocityCmd(lo * out.vx, 0.0 if self.kinematics == "diff_drive" else lo * out.vy, out.omega)
        self._prev_cmd = res_cmd
        return res_cmd

    def _collect_fov_guards(
        self,
        vis_obs: VisualObservation,
        keep_ids: Sequence[str],
        skip_wall: Optional[Wall] = None,
    ) -> list[tuple[float, Grad3]]:
        guards: list[tuple[float, Grad3]] = []
        skip_kind = skip_wall.kind if skip_wall is not None else ""
        skip_a = skip_wall.a if skip_wall is not None else ""
        for oid in keep_ids:
            for wk in ("g_max", "g_min", "g_left", "g_right"):
                if skip_kind in ("rmax", "rmin", "cone_plus", "cone_minus") and oid == skip_a and (
                    (wk == "g_max" and skip_kind == "rmax")
                    or (wk == "g_min" and skip_kind == "rmin")
                    or (wk == "g_left" and skip_kind == "cone_plus")
                    or (wk == "g_right" and skip_kind == "cone_minus")
                ):
                    continue
                vg = image_wall_value_and_grad(vis_obs, wk, oid)
                if vg is not None:
                    guards.append(vg)
        return guards

    @staticmethod
    def _adjacent_rel_pairs(view: View, keep_ids: set[str], kind: str) -> Optional[list[tuple[str, str, int]]]:
        items = sorted(keep_ids)
        k = len(items)
        if k < 2:
            return []
        expected = k * (k - 1) // 2
        indeg: dict[str, int] = {x: 0 for x in items}
        adj: dict[str, list[str]] = {x: [] for x in items}
        n_edges = 0
        for r in view.relations:
            if r.kind == kind and r.a in keep_ids and r.b in keep_ids and r.a != r.b:
                adj[r.a].append(r.b)
                indeg[r.b] += 1
                n_edges += 1
        if n_edges != expected:
            return None
        ready = sorted(x for x in items if indeg[x] == 0)
        order: list[str] = []
        while ready:
            u = ready.pop(0)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
        if len(order) != k:
            return None
        return [
            (order[i], order[i + 1], 1) if order[i] < order[i + 1] else (order[i + 1], order[i], -1)
            for i in range(k - 1)
        ]

    def _collect_rel_guards(
        self,
        vis_obs: VisualObservation,
        view: View,
        keep_ids: set[str],
        skip_wall: Optional[Wall] = None,
    ) -> list[tuple[float, Grad3]]:
        if len(keep_ids) < 2:
            return []
        skip_key = (skip_wall.kind, skip_wall.a, skip_wall.b) if (skip_wall is not None and skip_wall.is_relation) else None
        guards: list[tuple[float, Grad3]] = []
        adj_ok = True
        cand_pairs: list[tuple[str, str, str, int]] = []
        for kind in (LEFT_OF, IN_FRONT_OF):
            ap = self._adjacent_rel_pairs(view, keep_ids, kind)
            if ap is None:
                adj_ok = False
                break
            for lo, hi, sgn in ap:
                if skip_key == (kind, lo, hi):
                    continue
                cand_pairs.append((kind, lo, hi, sgn))
        if adj_ok:
            for kind, lo, hi, sgn in cand_pairs:
                vg = image_wall_value_and_grad(vis_obs, kind, lo, hi, sign=sgn)
                if vg is not None:
                    guards.append(vg)
        else:
            seen_pairs: set[tuple[str, str, str]] = set()
            for r in view.relations:
                if r.a not in keep_ids or r.b not in keep_ids:
                    continue
                lo, hi, sgn = (r.a, r.b, 1) if r.a < r.b else (r.b, r.a, -1)
                key = (r.kind, lo, hi)
                if key in seen_pairs or key == skip_key:
                    continue
                seen_pairs.add(key)
                vg = image_wall_value_and_grad(vis_obs, r.kind, lo, hi, sign=sgn)
                if vg is not None:
                    guards.append(vg)
        return guards

    def _solve_image_qp(
        self,
        u_nom: tuple[float, float, float],
        guards: Sequence[tuple[float, Grad3]],
        gate: Optional[tuple[float, Grad3]] = None,
        guard_margin: float = 0.08,
    ) -> VelocityCmd:
        """Fast pure-NumPy Hildreth dual QP over (vx, [vy,] omega, slack[, gate_slack])."""
        is_dd = self.kinematics == "diff_drive"
        ux0, uy0, uw0 = float(u_nom[0]), (0.0 if is_dd else float(u_nom[1])), float(u_nom[2])
        eff_sw = max(self.smooth_weight, 0.55) if self._is_noisy else self.smooth_weight
        sw = eff_sw if self._prev_cmd is not None else 0.0
        px = float(self._prev_cmd.vx) if self._prev_cmd is not None else ux0
        py = float(self._prev_cmd.vy) if self._prev_cmd is not None else uy0
        pw = float(self._prev_cmd.omega) if self._prev_cmd is not None else uw0

        d_s = 1.0 + sw
        ux_f = (ux0 + sw * px) / d_s
        uy_f = 0.0 if is_dd else (uy0 + sw * py) / d_s
        uw_f = (0.4 * uw0 + 0.35 * sw * pw) / (0.4 + 0.35 * sw)
        u_fast = _clamp_cmd(VelocityCmd(ux_f, uy_f, uw_f), self.kinematics, self.v_max, self.omega_max)

        if guards:
            gm, gam = float(guard_margin), self.cbf_guard_gamma
            guards = [
                (val, g)
                for val, g in guards
                if val < 0.70 or -(g[0] * u_fast.vx + g[1] * u_fast.vy + g[2] * u_fast.omega) > gam * (val - gm) - 0.15
            ]
        if not guards and gate is None:
            return u_fast

        has_gate = gate is not None
        if is_dd:
            h_list = [2.0 * (1.0 + sw), 2.0 * (0.4 + 0.35 * sw), 50.0]
            f_list = [2.0 * (ux0 + sw * px), 2.0 * (0.4 * uw0 + 0.35 * sw * pw), 0.0]
            n_u = 2
        else:
            h_list = [2.0 * (1.0 + sw), 2.0 * (1.0 + sw), 2.0 * (0.4 + 0.35 * sw), 50.0]
            f_list = [2.0 * (ux0 + sw * px), 2.0 * (uy0 + sw * py), 2.0 * (0.4 * uw0 + 0.35 * sw * pw), 0.0]
            n_u = 3
        if has_gate:
            h_list.append(4.0)
            f_list.append(0.0)
        dim = len(h_list)
        c_rows: list[list[float]] = []
        d_vals: list[float] = []

        limits = ((0, self.v_max), (1, self.omega_max)) if is_dd else ((0, self.v_max), (1, self.v_max), (2, self.omega_max))
        for idx, lim in limits:
            rp = [0.0] * dim
            rp[idx] = 1.0
            c_rows.append(rp)
            d_vals.append(lim)
            rn = [0.0] * dim
            rn[idx] = -1.0
            c_rows.append(rn)
            d_vals.append(lim)

        rs = [0.0] * dim
        rs[n_u] = -1.0
        c_rows.append(rs)
        d_vals.append(0.0)
        if has_gate:
            rsg = [0.0] * dim
            rsg[n_u + 1] = -1.0
            c_rows.append(rsg)
            d_vals.append(0.0)

        for val, g in guards:
            row = [0.0] * dim
            row[0] = -float(g[0])
            if is_dd:
                row[1] = -float(g[2])
            else:
                row[1] = -float(g[1])
                row[2] = -float(g[2])
            row[n_u] = -1.0
            c_rows.append(row)
            d_vals.append(self.cbf_guard_gamma * (float(val) - guard_margin))

        if has_gate and gate is not None:
            gv, gg = gate
            row = [0.0] * dim
            row[0] = float(gg[0])
            if is_dd:
                row[1] = float(gg[2])
            else:
                row[1] = float(gg[1])
                row[2] = float(gg[2])
            row[n_u + 1] = -1.0
            c_rows.append(row)
            d_vals.append(-self.clf_rate * (float(gv) + 0.08))

        h_inv = 1.0 / np.asarray(h_list, dtype=float)
        x_star = h_inv * np.asarray(f_list, dtype=float)
        C = np.asarray(c_rows, dtype=float)
        d = np.asarray(d_vals, dtype=float)
        k_vec = d - C @ x_star
        if float(np.min(k_vec)) >= -1e-6:
            return _clamp_cmd(
                VelocityCmd(float(x_star[0]), 0.0 if is_dd else float(x_star[1]), float(x_star[1 if is_dd else 2])),
                self.kinematics, self.v_max, self.omega_max,
            )

        CH = C * h_inv
        P = CH @ C.T
        m = P.shape[0]
        p_rows = P.tolist()
        k_list = k_vec.tolist()
        diag_list = [p_rows[i][i] for i in range(m)]
        lam_list = [0.0] * m
        active_idx = [i for i in range(m) if diag_list[i] > 1e-12]
        for _ in range(35):
            max_dl = 0.0
            for i in active_idx:
                row_i = p_rows[i]
                acc = k_list[i]
                for j in range(m):
                    lj = lam_list[j]
                    if lj != 0.0:
                        acc += row_i[j] * lj
                l_old = lam_list[i]
                l_new = max(0.0, l_old - acc / diag_list[i])
                dl = abs(l_new - l_old)
                if dl > max_dl:
                    max_dl = dl
                lam_list[i] = l_new
            if max_dl < 1e-5:
                break

        x = x_star - CH.T @ np.asarray(lam_list, dtype=float)
        return _clamp_cmd(
            VelocityCmd(float(x[0]), 0.0 if is_dd else float(x[1]), float(x[1 if is_dd else 2])),
            self.kinematics, self.v_max, self.omega_max,
        )

    def compute_wall_push(
        self,
        vis_obs: Optional[VisualObservation],
        current_view: View,
        wall: Optional[Wall],
        dt: float,
        *,
        prefer_face: Optional[str] = None,
        target_obj: Optional[str] = None,
    ) -> VelocityCmd:
        if vis_obs is None:
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.4 * self.omega_max), dt)

        if wall is not None and wall.is_relation:
            if wall != self._last_push_wall:
                self._last_push_wall = wall
                self._dd_wall_rev = False
                self._dd_block_ticks = 0
                self._entry_center_steps = 0
                self._push_dir_ema = None
            sgn = _active_rel_sign(current_view, wall.kind, wall.a, wall.b)
            if sgn is None:
                return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.0), dt)
            vg = image_wall_value_and_grad(vis_obs, wall.kind, wall.a, wall.b, sign=sgn)
            if vg is None:
                return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.35 * self.omega_max), dt)
            val, (gvx, gvy, _gw) = vg
            self.last_potential = float(val)

            da = vis_obs.get(wall.a)
            db = vis_obs.get(wall.b)
            is_dd = self.kinematics == "diff_drive"
            ux_nom, uy_nom, uw_nom = 0.0, 0.0, 0.0

            center_cap = 10 if is_dd else 8
            if (is_dd or (not self._in_transit)) and da is not None and db is not None and len(current_view.visible) >= 2 and self._entry_center_steps < center_cap:
                all_dets_c = [d for oid in current_view.visible if (d := vis_obs.get(oid)) is not None]
                if len(all_dets_c) >= 2:
                    min_ang_m = min(min(d.margin_left, d.margin_right) for d in all_dets_c)
                    min_r_m = min(d.margin_near for d in all_dets_c)
                    max_r_m = min(d.margin_far for d in all_dets_c)
                    need_center = (min_ang_m < 0.09) if is_dd else (min_ang_m < 0.08 or min_r_m < 0.14 or max_r_m < 0.14)
                    if need_center:
                        self._entry_center_steps += 1
                        alpha_c = float(self.sensor_config.alpha)
                        b_lo_c = min(float(d.bearing) for d in all_dets_c)
                        b_hi_c = max(float(d.bearing) for d in all_dets_c)
                        b_center_c = wrap_angle(0.5 * (b_lo_c + b_hi_c))
                        b_span_c = b_hi_c - b_lo_c
                        uw_c = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 2.4 * b_center_c))
                        ux_c = 0.0
                        if not is_dd:
                            if b_span_c > 2.0 * alpha_c - 0.28 or min_r_m < 0.22:
                                ux_c = -0.55 * self.v_max
                            elif max_r_m < 0.22:
                                ux_c = 0.55 * self.v_max
                        keep_ids_c = sorted(current_view.visible)
                        c_guards = self._collect_fov_guards(vis_obs, keep_ids_c)
                        c_guards.extend(self._collect_rel_guards(vis_obs, current_view, set(keep_ids_c)))
                        cmd_c = self._solve_image_qp((ux_c, 0.0, uw_c), c_guards, guard_margin=0.05)
                        self.last_phase = "align"
                        return self._apply_lidar_cbf(cmd_c, dt)

            self.last_phase = "cross"
            if da is not None and db is not None:
                pax, pay = da.depth * math.cos(da.bearing), da.depth * math.sin(da.bearing)
                pbx, pby = db.depth * math.cos(db.bearing), db.depth * math.sin(db.bearing)
                dx, dy = pbx - pax, pby - pay
                l_ab = max(math.hypot(dx, dy), 1e-6)
                r_min = float(self.sensor_config.r_min)
                r_max = float(self.sensor_config.r_max)
                alpha = float(self.sensor_config.alpha)
                if wall.kind == LEFT_OF:
                    h_metric = (dx * (-pay) - dy * (-pax)) / l_ab
                    sgn_h = 1.0 if h_metric >= 0.0 else -1.0
                    nx_cross, ny_cross = -sgn_h * (-dy / l_ab), -sgn_h * (dx / l_ab)
                    if Relation(IN_FRONT_OF, wall.a, wall.b) in current_view.relations or (
                        Relation(IN_FRONT_OF, wall.b, wall.a) not in current_view.relations and da.depth <= db.depth
                    ):
                        pfx, pfy, r_front, p_bk_x, p_bk_y = pax, pay, float(da.depth), pbx, pby
                    else:
                        pfx, pfy, r_front, p_bk_x, p_bk_y = pbx, pby, float(db.depth), pax, pay
                    ux_ray, uy_ray = (pfx - p_bk_x) / l_ab, (pfy - p_bk_y) / l_ab
                    m_r = min(0.35, max(0.12, 0.25 * max(0.0, (r_max - r_min) - l_ab)))
                    t_lo = r_min + m_r
                    t_hi = max(t_lo, r_max - l_ab - m_r)
                    t_star = self._corner_cut_shift(vis_obs, current_view, ux_ray, uy_ray, t_lo, t_hi, max(t_lo, min(t_hi, r_front)))
                    qx = pfx + t_star * ux_ray + 0.25 * nx_cross
                    qy = pfy + t_star * uy_ray + 0.25 * ny_cross
                else:
                    h_metric = (db.depth * db.depth - da.depth * da.depth) / (2.0 * l_ab)
                    mx, my = 0.5 * (pax + pbx), 0.5 * (pay + pby)
                    if Relation(IN_FRONT_OF, wall.a, wall.b) in current_view.relations:
                        sgn_h = 1.0
                    elif Relation(IN_FRONT_OF, wall.b, wall.a) in current_view.relations:
                        sgn_h = -1.0
                    else:
                        sgn_h = 1.0 if db.depth >= da.depth else -1.0
                    nx_cross, ny_cross = sgn_h * (dx / l_ab), sgn_h * (dy / l_ab)
                    if Relation(LEFT_OF, wall.a, wall.b) in current_view.relations:
                        nx_side, ny_side = dy / l_ab, -dx / l_ab
                    elif Relation(LEFT_OF, wall.b, wall.a) in current_view.relations:
                        nx_side, ny_side = -dy / l_ab, dx / l_ab
                    else:
                        cx, cy = dy / l_ab, -dx / l_ab
                        nx_side, ny_side = (cx, cy) if cx * (-mx) + cy * (-my) >= 0.0 else (-cx, -cy)
                    s_fov = (0.5 * l_ab) / max(math.tan(max(0.25, alpha - 0.20)), 0.2)
                    s_rmin = math.sqrt(max(0.0, (r_min + 0.25) ** 2 - (0.5 * l_ab) ** 2))
                    s_rmax = math.sqrt(max(0.0, (r_max - 0.25) ** 2 - (0.5 * l_ab) ** 2))
                    s_lo = max(s_fov, s_rmin)
                    s_hi = max(s_lo, s_rmax)
                    s_cur = max(0.5, (-mx) * nx_side + (-my) * ny_side)
                    s_star = self._corner_cut_shift(vis_obs, current_view, nx_side, ny_side, s_lo, s_hi, max(s_lo, min(s_hi, s_cur)))
                    qx = mx + s_star * nx_side + 0.25 * nx_cross
                    qy = my + s_star * ny_side + 0.25 * ny_cross

                dist_q = max(math.hypot(qx, qy), 1e-6)
                speed_mag = max(0.40, min(self.v_max, 1.3 * dist_q + 0.30))
                dir_x, dir_y = qx / dist_q, qy / dist_q
                self.last_potential = float(abs(h_metric))
                b_mid = wrap_angle(0.5 * (da.bearing + db.bearing))
                if is_dd:
                    kept_dets = [d for oid in current_view.visible if (d := vis_obs.get(oid)) is not None]
                    if kept_dets:
                        psi_min = max(d.bearing - (alpha - 0.20) for d in kept_dets)
                        psi_max = min(d.bearing + (alpha - 0.20) for d in kept_dets)
                        if psi_min > psi_max:
                            psi_min = psi_max = 0.5 * (psi_min + psi_max)
                        min_d = min(float(d.depth) for d in kept_dets)
                        max_d = max(float(d.depth) for d in kept_dets)
                        b_min_d = min(float(d.bearing) for d in kept_dets)
                        b_max_d = max(float(d.bearing) for d in kept_dets)
                        b_center, b_span = 0.5 * (b_min_d + b_max_d), 0.5 * (b_max_d - b_min_d)
                    else:
                        psi_min, psi_max, min_d, max_d, b_center, b_span = -0.5 * alpha, 0.5 * alpha, r_min + 1.0, r_max - 1.0, 0.0, 0.0

                    ang = math.atan2(dir_y, dir_x)
                    psi_f = max(psi_min, min(psi_max, ang))
                    err_f = abs(wrap_angle(ang - psi_f))
                    can_direct = self._dd_block_ticks == 0
                    if self._dd_block_ticks > 0:
                        self._dd_block_ticks -= 1
                    if min_d <= r_min + 0.45:
                        self._dd_wall_rev = True
                    elif max_d >= r_max - 0.55:
                        self._dd_wall_rev = False
                    ok_f = can_direct and (not self._dd_wall_rev) and err_f <= 0.35 and min_d > r_min + 0.35
                    ang_r = wrap_angle(ang + math.pi)
                    psi_r = max(psi_min, min(psi_max, ang_r))
                    err_r = abs(wrap_angle(ang_r - psi_r))
                    ok_r = can_direct and err_r <= 0.35 and max_d < r_max - 0.35
                    if ok_f and (not ok_r or err_f <= err_r):
                        uw_nom = max(-0.80 * self.omega_max, min(0.80 * self.omega_max, 2.2 * psi_f))
                        ux_nom = speed_mag
                    elif ok_r:
                        uw_nom = max(-0.80 * self.omega_max, min(0.80 * self.omega_max, 2.2 * psi_r))
                        ux_nom = -speed_mag
                    else:
                        lat_sign = 1.0 if dir_y >= 0.0 else -1.0
                        b_crab = max(0.18, min(0.50, (alpha - 0.22) - b_span))
                        if not self._dd_wall_rev:
                            uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 2.4 * wrap_angle(b_center + lat_sign * b_crab)))
                            ux_nom = speed_mag if (lat_sign * b_center <= 0.05) else 0.0
                        else:
                            uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 2.4 * wrap_angle(b_center - lat_sign * b_crab)))
                            ux_nom = -speed_mag if (lat_sign * b_center >= -0.05) else 0.0
                else:
                    all_dets = [d for oid in current_view.visible if (d := vis_obs.get(oid)) is not None]
                    b_center_all = wrap_angle(0.5 * (min(float(d.bearing) for d in all_dets) + max(float(d.bearing) for d in all_dets))) if all_dets else b_mid
                    ux_nom, uy_nom = speed_mag * dir_x, speed_mag * dir_y
                    uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 1.9 * b_center_all))
            else:
                desired_rate = -max(0.28, self.clf_rate * max(0.0, val + 0.06))
                if is_dd:
                    ux_nom = max(-self.v_max, min(self.v_max, desired_rate / gvx)) if abs(gvx) > 0.14 else 0.0
                else:
                    jn2 = gvx * gvx + gvy * gvy
                    if jn2 > 1e-4:
                        ux_nom, uy_nom = gvx * (desired_rate / jn2), gvy * (desired_rate / jn2)

            lnx, lny, lnw = self._lookahead_nudge(vis_obs, current_view)
            keep_ids = sorted(current_view.visible)
            guards = self._collect_fov_guards(vis_obs, keep_ids)
            guards.extend(self._collect_rel_guards(vis_obs, current_view, set(keep_ids), skip_wall=wall))
            cmd = self._solve_image_qp((ux_nom + lnx, uy_nom + lny, uw_nom + lnw), guards, guard_margin=0.06)
            out = self._apply_lidar_cbf(cmd, dt)
            if is_dd and abs(ux_nom) > 0.25 and abs(out.vx) < 0.08:
                self._dd_wall_rev = not self._dd_wall_rev
                self._dd_block_ticks = 25
            return out

        obj_id = target_obj or (wall.a if wall is not None else "")
        if not obj_id:
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.0), dt)
        da = vis_obs.get(obj_id)
        if da is None:
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.0), dt)

        other_ids = [oid for oid in sorted(current_view.visible) if oid != obj_id]
        other_dets = [d for oid in other_ids if (d := vis_obs.get(oid)) is not None]
        raw_margins = {"g_left": da.margin_left, "g_right": da.margin_right, "g_max": da.margin_far, "g_min": da.margin_near}
        if prefer_face in raw_margins:
            wk = prefer_face
        else:
            m_left = da.margin_left + (10.0 if any(od.bearing > da.bearing for od in other_dets) else 0.0)
            m_right = da.margin_right + (10.0 if any(od.bearing < da.bearing for od in other_dets) else 0.0)
            m_far = da.margin_far + 0.35 + (10.0 if any(od.depth > da.depth + 0.15 for od in other_dets) else 0.0)
            m_near = da.margin_near + 0.35 + (10.0 if any(od.depth < da.depth - 0.15 for od in other_dets) else 0.0)
            wk = min((m_left, "g_left"), (m_right, "g_right"), (m_far, "g_max"), (m_near, "g_min"), key=lambda x: x[0])[1]

        self.last_potential = float(raw_margins[wk])
        ca, sa = math.cos(da.bearing), math.sin(da.bearing)
        if wk == "g_left":
            u_nom = (0.0, 0.0, -0.75 * self.omega_max)
        elif wk == "g_right":
            u_nom = (0.0, 0.0, 0.75 * self.omega_max)
        elif wk == "g_max":
            u_nom = (-0.75 * self.v_max * ca, 0.0 if self.kinematics == "diff_drive" else -0.75 * self.v_max * sa, 0.0)
        else:
            u_nom = (0.75 * self.v_max * ca, 0.0 if self.kinematics == "diff_drive" else 0.75 * self.v_max * sa, 0.0)

        lnx, lny, lnw = self._lookahead_nudge(vis_obs, current_view)
        guards = self._collect_fov_guards(vis_obs, other_ids)
        guards.extend(self._collect_rel_guards(vis_obs, current_view, set(other_ids)))
        gate = image_wall_value_and_grad(vis_obs, wk, obj_id)
        cmd = self._solve_image_qp((u_nom[0] + lnx, u_nom[1] + lny, u_nom[2] + lnw), guards, gate=gate, guard_margin=0.05)
        return self._apply_lidar_cbf(cmd, dt)

    def _compute_anchor_servo(
        self,
        vis_obs: VisualObservation,
        sig: EdgeVisualSignature,
        shared_ids: Sequence[str],
    ) -> tuple[VelocityCmd, float]:
        rows: list[list[float]] = []
        rhs: list[float] = []
        max_err = 0.0
        is_dd = self.kinematics == "diff_drive"
        b_lim = max(0.05, float(self.sensor_config.alpha) - 0.24)
        r_lo = float(self.sensor_config.r_min) + 0.30
        r_hi = max(r_lo, float(self.sensor_config.r_max) - 0.30)

        for oid in shared_ids:
            det = vis_obs.get(oid)
            anc = sig.anchors.get(oid)
            if det is None or anc is None:
                continue
            b_tar = max(-b_lim, min(b_lim, float(anc[0])))
            r_tar = max(r_lo, min(r_hi, float(anc[1])))
            eb = wrap_angle(b_tar - det.bearing)
            er = r_tar - det.depth
            max_err = max(max_err, abs(eb), 0.5 * abs(er))
            ra_inv = 1.0 / max(det.depth, 0.25)
            cb, sb = math.cos(det.bearing), math.sin(det.bearing)
            if is_dd:
                rows.append([-cb, 0.0])
                rhs.append(1.1 * er)
                rows.append([sb * ra_inv, -1.0])
                rhs.append(1.5 * eb)
            else:
                rows.append([-cb, -sb, 0.0])
                rhs.append(1.1 * er)
                rows.append([sb * ra_inv, -cb * ra_inv, -1.0])
                rhs.append(1.5 * eb)

        if not rows:
            return VelocityCmd(0.0, 0.0, 0.0), math.inf
        J = np.asarray(rows, dtype=float)
        y = np.asarray(rhs, dtype=float)
        u = np.linalg.solve(J.T @ J + 0.12 * np.eye(J.shape[1]), J.T @ y)
        return _clamp_cmd(
            VelocityCmd(float(u[0]), 0.0 if is_dd else float(u[1]), float(u[1 if is_dd else 2])),
            self.kinematics, self.v_max, self.omega_max,
        ), max_err

    def compute_velocity(
        self,
        pose: Pose2D,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        geometry: Optional[LocalGeometryProvider],
        dt: float,
    ) -> VelocityCmd:
        _ = (pose, geometry)
        self._steps += 1
        vis_obs: Optional[VisualObservation] = getattr(self.sensor, "last_visual", None) if self.sensor is not None else None

        if vis_obs is not None:
            sig_now = tuple((d.obj_id, round(d.bearing, 2), round(d.depth, 2)) for d in vis_obs.detections)
            self._stall_steps = self._stall_steps + 1 if (sig_now == self._prev_img_sig and self._mode != "vis_entry") else 0
            self._prev_img_sig = sig_now
            if self._stall_steps > 55:
                self.is_stalled = True

        if self._mode == "relation" and self._target_wall is not None:
            self.last_phase = "cross"
            return self.compute_wall_push(vis_obs, src_view, self._target_wall, dt)

        if self._mode == "vis_exit" and self._target_obj:
            self.last_phase = "cross"
            w = self._target_wall if (self._target_wall is not None and self._target_wall.a == self._target_obj) else None
            return self.compute_wall_push(vis_obs, src_view, w, dt, target_obj=self._target_obj)

        if not src_view.visible:
            self.last_phase = "cross"
            if self._empty_leg_steps > 0:
                self._empty_leg_steps -= 1
                return self._apply_lidar_cbf(VelocityCmd(0.75 * self.v_max, 0.0, 0.0), dt)
            rot_cmd = 0.75 * self.omega_max * (self._edge_rot_sign if self._edge_rot_sign != 0 else 1)
            self._empty_rot_acc += abs(rot_cmd) * dt
            if self._empty_rot_acc >= 2.0 * math.pi:
                self._empty_rot_acc = 0.0
                self._empty_leg_steps = 25
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, rot_cmd), dt)

        sig = self._edge_sig
        shared = sorted(src_view.visible & dst_view.visible)
        shared_dets = [d for oid in shared if vis_obs is not None and (d := vis_obs.get(oid)) is not None]

        if shared_dets and vis_obs is not None:
            if self._vis_stage == "align" and sig is not None and sig.anchors and self._align_steps < 45:
                self._align_steps += 1
                self.last_phase = "align"
                servo_cmd, max_err = self._compute_anchor_servo(vis_obs, sig, shared)
                self.last_potential = float(max_err) if math.isfinite(max_err) else 1.0
                if max_err < 0.22:
                    self._vis_stage = "sig_push" if (self.kinematics != "diff_drive" and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10) else "sweep"
                else:
                    sv_nom = _clamp_cmd(servo_cmd, self.kinematics, 0.72 * self.v_max, 0.60 * self.omega_max)
                    a_guards = self._collect_fov_guards(vis_obs, shared)
                    a_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                    return self._apply_lidar_cbf(self._solve_image_qp((sv_nom.vx, sv_nom.vy, sv_nom.omega), a_guards, guard_margin=0.05), dt)
            elif self._vis_stage == "align":
                self._vis_stage = "sig_push" if (self.kinematics != "diff_drive" and sig is not None and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10) else "sweep"

            if self._vis_stage == "sig_push" and sig is not None and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10 and self._sig_push_steps < 35:
                self._sig_push_steps += 1
                self.last_phase = "cross"
                bx, by = float(sig.exit_motion[0]), float(sig.exit_motion[1])
                bn = math.hypot(bx, by)
                if bn > 1e-4:
                    bx, by = bx / bn, by / bn
                    if self.kinematics == "diff_drive":
                        u_p = ((0.75 * self.v_max) if bx >= 0.0 else (-0.75 * self.v_max), 0.0, max(-0.7 * self.omega_max, min(0.7 * self.omega_max, 1.5 * math.atan2(by, max(abs(bx), 0.2)))))
                    else:
                        u_p = (0.75 * self.v_max * bx, 0.75 * self.v_max * by, 0.0)
                    p_guards = self._collect_fov_guards(vis_obs, shared)
                    p_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                    out = self._apply_lidar_cbf(self._solve_image_qp(u_p, p_guards, guard_margin=0.05), dt)
                    if math.hypot(out.vx, out.vy) >= 0.06:
                        return out
                self._vis_stage = "sweep"
            elif self._vis_stage == "sig_push":
                self._vis_stage = "sweep"

            if self._vis_stage == "sweep":
                self.last_phase = "cross"
                sgn = self._edge_rot_sign if self._edge_rot_sign != 0 else 1
                edge_thr = min(0.24, 0.35 * float(self.sensor_config.alpha))
                at_edge = (min(d.margin_right for d in shared_dets) <= edge_thr) if sgn > 0 else (min(d.margin_left for d in shared_dets) <= edge_thr)
                if at_edge:
                    if self._sweep_reversals == 0:
                        self._edge_rot_sign = -sgn
                        self._sweep_reversals = 1
                        sgn = -sgn
                    else:
                        self._vis_stage = "orbit"
                        self._orb_sign = sgn
                if self._vis_stage == "sweep":
                    return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, sgn * 0.45 * self.omega_max), dt)

            self.last_phase = "cross"
            b_a = math.atan2(sum(math.sin(d.bearing) for d in shared_dets), sum(math.cos(d.bearing) for d in shared_dets))
            rho_a = sum(d.depth for d in shared_dets) / len(shared_dets)
            r_min, r_max = float(self.sensor_config.r_min), float(self.sensor_config.r_max)
            if sig is not None and sig.anchors:
                anc_r = [sig.anchors[oid][1] for oid in shared if oid in sig.anchors]
                rho_des = (sum(anc_r) / len(anc_r)) if anc_r else 0.5 * (r_min + r_max)
            else:
                rho_des = 0.5 * (r_min + r_max)
            rho_des = max(r_min + 0.45, min(r_max - 0.55, rho_des))
            self.last_potential = float(abs(rho_a - rho_des))

            if self.kinematics == "holonomic":
                v_rad = max(-0.65, min(0.65, 0.9 * (rho_a - rho_des)))
                v_tan = self._orb_sign * 0.72 * self.v_max
                vx = v_rad * math.cos(b_a) - v_tan * math.sin(b_a)
                vy = v_rad * math.sin(b_a) + v_tan * math.cos(b_a)
                om = (vx * math.sin(b_a) - vy * math.cos(b_a)) / max(rho_a, 0.35) + 1.8 * b_a
                orb_cmd = VelocityCmd(vx, vy, om)
                if len(shared) >= 2:
                    o_guards = self._collect_fov_guards(vis_obs, shared)
                    o_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                    orb_cmd = self._solve_image_qp((vx, vy, om), o_guards, guard_margin=0.06)
                out = self._apply_lidar_cbf(orb_cmd, dt)
                if math.hypot(out.vx, out.vy) < 0.08:
                    self._orb_block_ticks += 1
                    if self._orb_block_ticks >= 3:
                        self._orb_sign = -self._orb_sign
                        self._orb_block_ticks = 0
                else:
                    self._orb_block_ticks = 0
                return out

            min_rho = min(d.depth for d in shared_dets)
            max_rho = max(d.depth for d in shared_dets)
            if min_rho <= r_min + 0.55:
                self._dd_orb_rev = True
            elif max_rho >= r_max - 0.55:
                self._dd_orb_rev = False
            b_lim = min(0.50, 0.65 * float(self.sensor_config.alpha))
            vx = (-0.68 if self._dd_orb_rev else 0.68) * self.v_max
            b_tar = (-self._orb_sign if self._dd_orb_rev else self._orb_sign) * b_lim
            om = (vx * math.sin(b_a)) / max(rho_a, 0.35) + 2.2 * wrap_angle(b_a - b_tar)
            o_guards = self._collect_fov_guards(vis_obs, shared)
            o_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
            out = self._apply_lidar_cbf(self._solve_image_qp((vx, 0.0, om), o_guards, guard_margin=0.06), dt)
            if abs(out.vx) < 0.08:
                self._dd_orb_rev = not self._dd_orb_rev
                self._orb_sign = -self._orb_sign
            return out

        self.last_phase = "cross"
        sgn = self._edge_rot_sign if self._edge_rot_sign != 0 else 1
        return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, sgn * 0.70 * self.omega_max), dt)

    def compute_center_velocity(
        self,
        vis_obs: Optional[VisualObservation],
        current_view: View,
        dt: float,
    ) -> VelocityCmd:
        """Metric-free egocentric centering command maximizing smooth margin inside current_view."""
        if vis_obs is None or not current_view.visible:
            self.last_phase = "settle"
            self.last_potential = 0.0
            return VelocityCmd(0.0, 0.0, 0.0)

        keep_ids = sorted(current_view.visible)
        guards = self._collect_fov_guards(vis_obs, keep_ids)
        guards.extend(self._collect_rel_guards(vis_obs, current_view, set(keep_ids)))
        if not guards:
            self.last_phase = "settle"
            self.last_potential = 0.0
            return VelocityCmd(0.0, 0.0, 0.0)

        beta = 6.0
        cap = 1.0
        sat_vals: list[float] = []
        sat_derivs: list[float] = []
        min_val = math.inf
        for v, _g in guards:
            fv = float(v)
            if fv < min_val:
                min_val = fv
            if fv <= 0.0:
                sat_vals.append(fv)
                sat_derivs.append(1.0)
            else:
                t = math.tanh(fv / cap)
                sat_vals.append(cap * t)
                sat_derivs.append(1.0 - t * t)

        lo = min(sat_vals)
        exps = [math.exp(-beta * (sv - lo)) for sv in sat_vals]
        denom = sum(exps) or 1.0
        gvx = 0.0
        gvy = 0.0
        gw = 0.0
        for ew, sd, (_v, g) in zip(exps, sat_derivs, guards):
            w = (ew / denom) * sd
            gvx += w * float(g[0])
            gvy += w * float(g[1])
            gw += w * float(g[2])

        gain = 0.9
        is_dd = self.kinematics == "diff_drive"
        ux = gain * gvx
        uy = 0.0 if is_dd else gain * gvy
        uw = gain * gw

        v_lim = 0.55 * self.v_max
        w_lim = 0.65 * self.omega_max
        vn = math.hypot(ux, uy)
        if vn > v_lim and vn > 1e-12:
            sc = v_lim / vn
            ux *= sc
            uy *= sc
        uw = max(-w_lim, min(w_lim, uw))

        self.last_phase = "settle"
        self.last_potential = float(min_val) if math.isfinite(min_val) else 0.0
        cmd = self._solve_image_qp((ux, uy, uw), guards, guard_margin=0.04)
        return self._apply_lidar_cbf(cmd, dt)


__all__ = ["EgocentricImageController", "image_wall_value_and_grad"]
