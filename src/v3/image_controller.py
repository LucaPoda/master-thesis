"""100% egocentric image-space CLF-CBF controller (zero centroids, zero world/odom pose).

Pure Python + NumPy + SciPy — zero imports of OracleGeometryProvider, LocalLandmarkEstimator,
adapters, web, or ROS. Designed for thin ROS 2 wrapper nodes:
  VisualObservation (Layer-1 bbox bearing + noisy relative depth) + RangeScan (/scan)
    -> EgocentricImageController -> VelocityCmd (geometry_msgs/Twist).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from v3.ports import LocalGeometryProvider, LocalRangeSensor
from v3.range_sensor import (
    filter_scan_hit_points,
    points_step_is_safe,
    scan_hit_points_all,
    scan_min_clearance,
)
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    EdgeVisualSignature,
    KinematicsMode,
    Pose2D,
    RangeScan,
    Relation,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
    wrap_angle,
)

Grad3 = tuple[float, float, float]


# ------------------------------------------------------------------ Exact Image-Space Wall Jacobians


def image_wall_value_and_grad(
    vis_obs: VisualObservation,
    wall_kind: str,
    a: str,
    b: str = "",
    sign: int = 1,
) -> Optional[tuple[float, Grad3]]:
    """Return exact (val, (dval/dvx, dval/dvy, dval/domega)) in robot body frame.

    Body-frame kinematics (ROS REP-103: +X forward, +Y left, +theta CCW):
      rho_dot = -vx*cos(b) - vy*sin(b)
      b_dot   = (sin(b)/rho)*vx - (cos(b)/rho)*vy - omega

    Supported wall_kind values:
      - 'g_max' / 'rmax':     r_max - rho_a
      - 'g_min' / 'rmin':     rho_a - r_min
      - 'g_left' / 'cone_plus':  alpha - b_a
      - 'g_right' / 'cone_minus': alpha + b_a
      - 'left_of':            sign * (b_a - b_b)         [sign=+1 => a left of b]
      - 'in_front_of':        sign * (rho_b - rho_a)     [sign=+1 => a in front of b]
    """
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
        # IN_FRONT_OF
        val = s * (rb - ra)
        gvx = s * (ca - cb)
        gvy = s * (sa - sb)
        return (val, (gvx, gvy, 0.0))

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


# ------------------------------------------------------------------ EgocentricImageController


class EgocentricImageController:
    """Image-space CLF-CBF CellController operating solely on live VisualObservation & RangeScan.

    Never reads robot world/odom pose coordinates or landmark centroids.
    """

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
        self._mode: str = "relation"  # "relation" | "vis_exit" | "vis_entry"
        self._target_wall: Optional[Wall] = None
        self._target_obj: str = ""
        self._steps: int = 0
        self._align_steps: int = 0
        self._empty_rot_acc: float = 0.0
        self._empty_leg_steps: int = 0
        self._empty_leg_dir: float = 0.0
        self._prev_img_sig: Optional[tuple[tuple[str, float, float], ...]] = None
        self._stall_steps: int = 0
        self._fallback_ccw: int = 1
        self._align_sign: int = 1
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
        """Reset per-navigation continuity state (called once at SymbolicNavigator.go start)."""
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
        """Attach lightweight lookahead context for the next edge (v -> w) in the planned path."""
        self._next_view = next_view
        self._next_walls = tuple(next_edge_walls)
        self._fused_rot = bool(fused_rot)
        self._in_transit = bool(in_transit)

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
        """Shift crossing target along wall tangent toward the next planned wall w2 (2-hop corner cutting)."""
        if self.kinematics == "diff_drive" or (not self._in_transit) or (not self._next_walls):
            return val_cur
        nw = self._next_walls[0]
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
        """Small clamped body-frame bias toward next wall (v -> w) if its object(s) are already visible."""
        if not self._next_walls:
            return (0.0, 0.0, 0.0)
        gain = 0.26 if (self._in_transit and self.kinematics != "diff_drive") else 0.18
        for nw in self._next_walls:
            if nw.is_relation:
                sgn = _active_rel_sign(current_view, nw.kind, nw.a, nw.b)
                if sgn is None and self._next_view is not None:
                    # Opposite of next_view relation if not in current_view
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
                if da.margin_left <= da.margin_right:
                    return (0.0, 0.0, -gain * self.omega_max)
                return (0.0, 0.0, gain * self.omega_max)
        return (0.0, 0.0, 0.0)

    def set_edge_context(self, u: int, v: int, edge_info: Any, sensor: Any, *, retry_count: int = 0) -> None:
        """Bind directed EdgeVisualSignature and live camera sensor before crossing u -> v."""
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
                # Skip align/sweep that already failed from the same side; orbit directly around anchor!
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

    # ------------------------------------------------------------------ Safety layer (LiDAR body frame)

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

        # Project inward components smoothly away from nearby LiDAR hits (hard CBF)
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
                        if nx > 0.0:
                            vx = max(vx, vx_lim)
                        else:
                            vx = min(vx, vx_lim)
                    # Gentle turning bias away from obstacle if blocking ahead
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
        vy_out = 0.0 if self.kinematics == "diff_drive" else lo * out.vy
        res_cmd = VelocityCmd(lo * out.vx, vy_out, out.omega)
        self._prev_cmd = res_cmd
        return res_cmd

    # ------------------------------------------------------------------ Guard builders & QP solver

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
        """Topologically sort `keep_ids` by `kind`; return k-1 adjacent canonical (lo, hi, sgn) pairs if complete & acyclic."""
        items = sorted(keep_ids)
        k = len(items)
        if k < 2:
            return []
        expected_edges = k * (k - 1) // 2
        indeg: dict[str, int] = {x: 0 for x in items}
        adj: dict[str, list[str]] = {x: [] for x in items}
        n_edges = 0
        for r in view.relations:
            if r.kind == kind and r.a in keep_ids and r.b in keep_ids and r.a != r.b:
                adj[r.a].append(r.b)
                indeg[r.b] += 1
                n_edges += 1
        if n_edges != expected_edges:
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
        out: list[tuple[str, str, int]] = []
        for i in range(k - 1):
            a, b = order[i], order[i + 1]
            if a < b:
                out.append((a, b, 1))
            else:
                out.append((b, a, -1))
        return out

    def _collect_rel_guards(
        self,
        vis_obs: VisualObservation,
        view: View,
        keep_ids: set[str],
        skip_wall: Optional[Wall] = None,
    ) -> list[tuple[float, Grad3]]:
        if len(keep_ids) < 2:
            return []
        skip_key = (
            (skip_wall.kind, skip_wall.a, skip_wall.b)
            if (skip_wall is not None and skip_wall.is_relation)
            else None
        )
        guards: list[tuple[float, Grad3]] = []
        used_adj = False
        if skip_key is None and len(keep_ids) >= 3:
            adj_l = self._adjacent_rel_pairs(view, keep_ids, LEFT_OF)
            adj_f = self._adjacent_rel_pairs(view, keep_ids, IN_FRONT_OF)
            if adj_l is not None and adj_f is not None:
                used_adj = True
                for lo, hi, sgn in adj_l:
                    vg = image_wall_value_and_grad(vis_obs, LEFT_OF, lo, hi, sign=sgn)
                    if vg is not None:
                        guards.append(vg)
                for lo, hi, sgn in adj_f:
                    vg = image_wall_value_and_grad(vis_obs, IN_FRONT_OF, lo, hi, sign=sgn)
                    if vg is not None:
                        guards.append(vg)
        if not used_adj:
            # When skipping a specific wall (pushing through it), use adjacent pairs excluding it,
            # or fall back to full set when order is incomplete/cyclic or skip_wall splits a pair.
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
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    if skip_key == key:
                        continue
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
        """Fast pure-NumPy Hildreth dual QP over (vx, [vy,] omega, slack[, gate_slack]).

        Strictly convex diagonal Hessian minimizing:
          ||u - u_nom||^2_Q + sw*||u - u_prev||^2_Q + 25*s^2 (+ 2*s_g^2 if gate is set).
        """
        is_dd = self.kinematics == "diff_drive"
        ux0, uy0, uw0 = float(u_nom[0]), (0.0 if is_dd else float(u_nom[1])), float(u_nom[2])
        eff_sw = max(self.smooth_weight, 0.55) if self._is_noisy else self.smooth_weight
        sw = eff_sw if self._prev_cmd is not None else 0.0
        px = float(self._prev_cmd.vx) if self._prev_cmd is not None else ux0
        py = float(self._prev_cmd.vy) if self._prev_cmd is not None else uy0
        pw = float(self._prev_cmd.omega) if self._prev_cmd is not None else uw0

        # Compute unconstrained smooth-damped optimum and active-set pre-filter guards
        d_s = 1.0 + sw
        ux_f = (ux0 + sw * px) / d_s
        uy_f = 0.0 if is_dd else (uy0 + sw * py) / d_s
        uw_f = (0.4 * uw0 + 0.35 * sw * pw) / (0.4 + 0.35 * sw)
        u_fast = _clamp_cmd(VelocityCmd(ux_f, uy_f, uw_f), self.kinematics, self.v_max, self.omega_max)

        if guards:
            gm = float(guard_margin)
            gam = self.cbf_guard_gamma
            ux_c, uy_c, uw_c = u_fast.vx, u_fast.vy, u_fast.omega
            guards = [
                (val, g)
                for val, g in guards
                if val < 0.70 or -(g[0] * ux_c + g[1] * uy_c + g[2] * uw_c) > gam * (val - gm) - 0.15
            ]

        # Fast unconstrained path
        if not guards and gate is None:
            return u_fast

        has_gate = gate is not None
        if is_dd:
            # Variables: [vx, omega, s, (s_g)]
            h_list = [2.0 * (1.0 + sw), 2.0 * (0.4 + 0.35 * sw), 50.0]
            f_list = [2.0 * (ux0 + sw * px), 2.0 * (0.4 * uw0 + 0.35 * sw * pw), 0.0]
            if has_gate:
                h_list.append(4.0)
                f_list.append(0.0)
            dim = len(h_list)
            c_rows: list[list[float]] = []
            d_vals: list[float] = []
            # Box bounds: vx, omega
            for idx, lim in ((0, self.v_max), (1, self.omega_max)):
                row_p = [0.0] * dim
                row_p[idx] = 1.0
                c_rows.append(row_p)
                d_vals.append(lim)
                row_n = [0.0] * dim
                row_n[idx] = -1.0
                c_rows.append(row_n)
                d_vals.append(lim)
            # s >= 0 -> -s <= 0
            rs = [0.0] * dim
            rs[2] = -1.0
            c_rows.append(rs)
            d_vals.append(0.0)
            if has_gate:
                rsg = [0.0] * dim
                rsg[3] = -1.0
                c_rows.append(rsg)
                d_vals.append(0.0)
            # Guards: -(gx*vx + gw*om + s) <= gamma*(val - guard_margin)
            for val, g in guards:
                rhs = -self.cbf_guard_gamma * (float(val) - guard_margin)
                row = [0.0] * dim
                row[0] = -float(g[0])
                row[1] = -float(g[2])
                row[2] = -1.0
                c_rows.append(row)
                d_vals.append(-rhs)
            if has_gate and gate is not None:
                gv, gg = gate
                g_target = -self.clf_rate * (float(gv) + 0.08)
                row = [0.0] * dim
                row[0] = float(gg[0])
                row[1] = float(gg[2])
                row[3] = -1.0
                c_rows.append(row)
                d_vals.append(g_target)
        else:
            # Variables: [vx, vy, omega, s, (s_g)]
            h_list = [2.0 * (1.0 + sw), 2.0 * (1.0 + sw), 2.0 * (0.4 + 0.35 * sw), 50.0]
            f_list = [2.0 * (ux0 + sw * px), 2.0 * (uy0 + sw * py), 2.0 * (0.4 * uw0 + 0.35 * sw * pw), 0.0]
            if has_gate:
                h_list.append(4.0)
                f_list.append(0.0)
            dim = len(h_list)
            c_rows = []
            d_vals = []
            for idx, lim in ((0, self.v_max), (1, self.v_max), (2, self.omega_max)):
                row_p = [0.0] * dim
                row_p[idx] = 1.0
                c_rows.append(row_p)
                d_vals.append(lim)
                row_n = [0.0] * dim
                row_n[idx] = -1.0
                c_rows.append(row_n)
                d_vals.append(lim)
            rs = [0.0] * dim
            rs[3] = -1.0
            c_rows.append(rs)
            d_vals.append(0.0)
            if has_gate:
                rsg = [0.0] * dim
                rsg[4] = -1.0
                c_rows.append(rsg)
                d_vals.append(0.0)
            for val, g in guards:
                rhs = -self.cbf_guard_gamma * (float(val) - guard_margin)
                row = [0.0] * dim
                row[0] = -float(g[0])
                row[1] = -float(g[1])
                row[2] = -float(g[2])
                row[3] = -1.0
                c_rows.append(row)
                d_vals.append(-rhs)
            if has_gate and gate is not None:
                gv, gg = gate
                g_target = -self.clf_rate * (float(gv) + 0.08)
                row = [0.0] * dim
                row[0] = float(gg[0])
                row[1] = float(gg[1])
                row[2] = float(gg[2])
                row[4] = -1.0
                c_rows.append(row)
                d_vals.append(g_target)

        h_inv = 1.0 / np.asarray(h_list, dtype=float)
        x_star = h_inv * np.asarray(f_list, dtype=float)
        C = np.asarray(c_rows, dtype=float)
        d = np.asarray(d_vals, dtype=float)
        k_vec = d - C @ x_star  # want P @ lam + k_vec >= 0, lam >= 0
        if float(np.min(k_vec)) >= -1e-6:
            if is_dd:
                return _clamp_cmd(VelocityCmd(float(x_star[0]), 0.0, float(x_star[1])), self.kinematics, self.v_max, self.omega_max)
            return _clamp_cmd(VelocityCmd(float(x_star[0]), float(x_star[1]), float(x_star[2])), self.kinematics, self.v_max, self.omega_max)

        # Hildreth's dual coordinate descent (Gauss-Seidel with incremental primal residual)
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
                l_new = l_old - acc / diag_list[i]
                if l_new < 0.0:
                    l_new = 0.0
                dl = abs(l_new - l_old)
                if dl > max_dl:
                    max_dl = dl
                lam_list[i] = l_new
            if max_dl < 1e-5:
                break

        x = x_star - CH.T @ np.asarray(lam_list, dtype=float)
        if is_dd:
            return _clamp_cmd(VelocityCmd(float(x[0]), 0.0, float(x[1])), self.kinematics, self.v_max, self.omega_max)
        return _clamp_cmd(VelocityCmd(float(x[0]), float(x[1]), float(x[2])), self.kinematics, self.v_max, self.omega_max)

    # ------------------------------------------------------------------ Wall-push helper (shared with explorer!)

    def compute_wall_push(
        self,
        vis_obs: Optional[VisualObservation],
        current_view: View,
        wall: Wall,
        dt: float,
        *,
        prefer_face: Optional[str] = None,
    ) -> VelocityCmd:
        """Compute a safe body-frame VelocityCmd that drives `wall` toward crossing."""
        if vis_obs is None:
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.4 * self.omega_max), dt)

        # Case A: Relation wall (left_of / in_front_of)
        if wall.is_relation:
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

            # Exact instantaneous body-frame unit normal pointing directly to the crossing surface
            # (zero centroids, zero world/odom pose — computed strictly from live detections (b, rho)!)
            da = vis_obs.get(wall.a)
            db = vis_obs.get(wall.b)
            is_dd = self.kinematics == "diff_drive"
            ux_nom, uy_nom, uw_nom = 0.0, 0.0, 0.0

            # Anti-zig-zag entry-margin centering: skipped on holonomic during multi-hop transit so
            # intermediate nodes are crossed smoothly without pulling back to cell centers.
            center_cap = 10 if is_dd else 8
            if (
                (is_dd or (not self._in_transit))
                and da is not None
                and db is not None
                and len(current_view.visible) >= 2
                and self._entry_center_steps < center_cap
            ):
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
                        c_guards.extend(
                            self._collect_rel_guards(vis_obs, current_view, set(keep_ids_c), skip_wall=None)
                        )
                        cmd_c = self._solve_image_qp((ux_c, 0.0, uw_c), c_guards, gate=None, guard_margin=0.05)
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
                    # Signed perpendicular distance from body origin to line A-B
                    h_metric = (dx * (-pay) - dy * (-pax)) / l_ab
                    sgn_h = 1.0 if h_metric >= 0.0 else -1.0
                    nx_cross = -sgn_h * (-dy / l_ab)
                    ny_cross = -sgn_h * (dx / l_ab)
                    if Relation(IN_FRONT_OF, wall.a, wall.b) in current_view.relations:
                        pfx, pfy, r_front = pax, pay, float(da.depth)
                        p_bk_x, p_bk_y = pbx, pby
                    elif Relation(IN_FRONT_OF, wall.b, wall.a) in current_view.relations:
                        pfx, pfy, r_front = pbx, pby, float(db.depth)
                        p_bk_x, p_bk_y = pax, pay
                    elif da.depth <= db.depth:
                        pfx, pfy, r_front = pax, pay, float(da.depth)
                        p_bk_x, p_bk_y = pbx, pby
                    else:
                        pfx, pfy, r_front = pbx, pby, float(db.depth)
                        p_bk_x, p_bk_y = pax, pay
                    ux_ray = (pfx - p_bk_x) / l_ab
                    uy_ray = (pfy - p_bk_y) / l_ab
                    m_r = min(0.35, max(0.12, 0.25 * max(0.0, (r_max - r_min) - l_ab)))
                    t_lo = r_min + m_r
                    t_hi = max(t_lo, r_max - l_ab - m_r)
                    t_star = max(t_lo, min(t_hi, r_front))
                    t_star = self._corner_cut_shift(vis_obs, current_view, ux_ray, uy_ray, t_lo, t_hi, t_star)
                    q_star_x = pfx + t_star * ux_ray
                    q_star_y = pfy + t_star * uy_ray
                    qx = q_star_x + 0.25 * nx_cross
                    qy = q_star_y + 0.25 * ny_cross
                else:
                    # IN_FRONT_OF: target safe cone point along bisector side preserving current LEFT_OF
                    h_metric = (db.depth * db.depth - da.depth * da.depth) / (2.0 * l_ab)
                    mx, my = 0.5 * (pax + pbx), 0.5 * (pay + pby)
                    if Relation(IN_FRONT_OF, wall.a, wall.b) in current_view.relations:
                        sgn_h = 1.0
                    elif Relation(IN_FRONT_OF, wall.b, wall.a) in current_view.relations:
                        sgn_h = -1.0
                    else:
                        sgn_h = 1.0 if db.depth >= da.depth else -1.0
                    nx_cross = sgn_h * (dx / l_ab)
                    ny_cross = sgn_h * (dy / l_ab)
                    if Relation(LEFT_OF, wall.a, wall.b) in current_view.relations:
                        nx_side, ny_side = dy / l_ab, -dx / l_ab
                    elif Relation(LEFT_OF, wall.b, wall.a) in current_view.relations:
                        nx_side, ny_side = -dy / l_ab, dx / l_ab
                    else:
                        cand_x, cand_y = dy / l_ab, -dx / l_ab
                        if cand_x * (-mx) + cand_y * (-my) >= 0.0:
                            nx_side, ny_side = cand_x, cand_y
                        else:
                            nx_side, ny_side = -cand_x, -cand_y
                    s_fov = (0.5 * l_ab) / max(math.tan(max(0.25, alpha - 0.20)), 0.2)
                    s_rmin = math.sqrt(max(0.0, (r_min + 0.25) ** 2 - (0.5 * l_ab) ** 2))
                    s_rmax = math.sqrt(max(0.0, (r_max - 0.25) ** 2 - (0.5 * l_ab) ** 2))
                    s_lo = max(s_fov, s_rmin)
                    s_hi = max(s_lo, s_rmax)
                    s_cur = max(0.5, (-mx) * nx_side + (-my) * ny_side)
                    s_star = max(s_lo, min(s_hi, s_cur))
                    s_star = self._corner_cut_shift(vis_obs, current_view, nx_side, ny_side, s_lo, s_hi, s_star)
                    qx = mx + s_star * nx_side + 0.25 * nx_cross
                    qy = my + s_star * ny_side + 0.25 * ny_cross

                dist_q = max(math.hypot(qx, qy), 1e-6)
                speed_mag = max(0.40, min(self.v_max, 1.3 * dist_q + 0.30))
                dir_x, dir_y = qx / dist_q, qy / dist_q
                if self._is_noisy:
                    if self._push_dir_ema is not None:
                        dth = (float(self._prev_cmd.omega) * dt) if self._prev_cmd is not None else 0.0
                        cd, sd = math.cos(dth), math.sin(dth)
                        px_e, py_e = self._push_dir_ema
                        rx_e = cd * px_e + sd * py_e
                        ry_e = -sd * px_e + cd * py_e
                        bx = 0.72 * rx_e + 0.28 * dir_x
                        by = 0.72 * ry_e + 0.28 * dir_y
                        bn = math.hypot(bx, by)
                        if bn > 1e-4:
                            dir_x, dir_y = bx / bn, by / bn
                    self._push_dir_ema = (dir_x, dir_y)
                    h_abs = abs(h_metric)
                    near_cap = 0.45 if wall.kind == IN_FRONT_OF else 0.58
                    if h_abs < 0.70:
                        t_s = max(0.0, min(1.0, (h_abs - 0.28) / 0.42))
                        speed_cap = near_cap + t_s * (self.v_max - near_cap)
                        speed_mag = min(speed_mag, speed_cap)
                self.last_potential = float(abs(h_metric))
                b_mid = wrap_angle(0.5 * (da.bearing + db.bearing))
                if is_dd:
                    r_min_d = float(self.sensor_config.r_min)
                    r_max_d = float(self.sensor_config.r_max)
                    kept_dets = [d for oid in current_view.visible if (d := vis_obs.get(oid)) is not None]
                    fov_margin = 0.20
                    if kept_dets:
                        psi_min = max(d.bearing - (alpha - fov_margin) for d in kept_dets)
                        psi_max = min(d.bearing + (alpha - fov_margin) for d in kept_dets)
                        if psi_min > psi_max:
                            mid_p = 0.5 * (psi_min + psi_max)
                            psi_min = mid_p
                            psi_max = mid_p
                        min_d = min(float(d.depth) for d in kept_dets)
                        max_d = max(float(d.depth) for d in kept_dets)
                        b_min_d = min(float(d.bearing) for d in kept_dets)
                        b_max_d = max(float(d.bearing) for d in kept_dets)
                        b_center = 0.5 * (b_min_d + b_max_d)
                        b_span = 0.5 * (b_max_d - b_min_d)
                    else:
                        psi_min, psi_max = -0.5 * alpha, 0.5 * alpha
                        min_d, max_d = r_min_d + 1.0, r_max_d - 1.0
                        b_center, b_span = 0.0, 0.0

                    ang = math.atan2(dir_y, dir_x)
                    psi_f = max(psi_min, min(psi_max, ang))
                    err_f = abs(wrap_angle(ang - psi_f))
                    can_direct = self._dd_block_ticks == 0
                    if self._dd_block_ticks > 0:
                        self._dd_block_ticks -= 1
                    ok_f = can_direct and (err_f <= 0.35) and (min_d > r_min_d + 0.35)

                    ang_r = wrap_angle(ang + math.pi)
                    psi_r = max(psi_min, min(psi_max, ang_r))
                    err_r = abs(wrap_angle(ang_r - psi_r))
                    ok_r = can_direct and (err_r <= 0.35) and (max_d < r_max_d - 0.35)

                    if ok_f and (not ok_r or err_f <= err_r):
                        uw_nom = max(-0.80 * self.omega_max, min(0.80 * self.omega_max, 2.2 * psi_f))
                        ux_nom = speed_mag
                    elif ok_r:
                        uw_nom = max(-0.80 * self.omega_max, min(0.80 * self.omega_max, 2.2 * psi_r))
                        ux_nom = -speed_mag
                    else:
                        # Lateral sawtooth crab preserving FOV and radial margins
                        lat_sign = 1.0 if dir_y >= 0.0 else -1.0
                        if min_d <= r_min_d + 0.45:
                            self._dd_wall_rev = True
                        elif max_d >= r_max_d - 0.55:
                            self._dd_wall_rev = False
                        elif self._dd_wall_rev and qx > 0.60 and min_d >= r_min_d + 1.15:
                            self._dd_wall_rev = False
                        elif (not self._dd_wall_rev) and qx < -0.60 and max_d <= r_max_d - 1.15:
                            self._dd_wall_rev = True

                        b_crab = max(0.18, min(0.50, (alpha - 0.22) - b_span))
                        if not self._dd_wall_rev:
                            b_des = -lat_sign * b_crab
                            uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 2.4 * wrap_angle(b_center - b_des)))
                            ux_nom = speed_mag if (lat_sign * b_center <= 0.05) else 0.0
                        else:
                            b_des = lat_sign * b_crab
                            uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 2.4 * wrap_angle(b_center - b_des)))
                            ux_nom = -speed_mag if (lat_sign * b_center >= -0.05) else 0.0
                else:
                    # Center yaw on the FULL visible cluster (keeps 3rd–5th objects inside ±alpha!)
                    all_dets = [d for oid in current_view.visible if (d := vis_obs.get(oid)) is not None]
                    if all_dets:
                        b_lo = min(float(d.bearing) for d in all_dets)
                        b_hi = max(float(d.bearing) for d in all_dets)
                        b_center_all = wrap_angle(0.5 * (b_lo + b_hi))
                    else:
                        b_center_all = b_mid
                    ux_nom = speed_mag * dir_x
                    uy_nom = speed_mag * dir_y
                    uw_nom = max(-0.85 * self.omega_max, min(0.85 * self.omega_max, 1.9 * b_center_all))
            else:
                desired_rate = -max(0.28, self.clf_rate * max(0.0, val + 0.06))
                if is_dd:
                    ux_nom = max(-self.v_max, min(self.v_max, desired_rate / gvx)) if abs(gvx) > 0.14 else 0.0
                else:
                    j_norm2 = gvx * gvx + gvy * gvy
                    if j_norm2 > 1e-4:
                        ux_nom = gvx * (desired_rate / j_norm2)
                        uy_nom = gvy * (desired_rate / j_norm2)

            lnx, lny, lnw = self._lookahead_nudge(vis_obs, current_view)
            keep_ids = sorted(current_view.visible)
            guards = self._collect_fov_guards(vis_obs, keep_ids)
            guards.extend(self._collect_rel_guards(vis_obs, current_view, set(keep_ids), skip_wall=wall))

            # Multi-object guard relief: nudge away from saturated secondary guards before QP
            if len(keep_ids) >= 3:
                rx_sum, ry_sum, rw_sum = 0.0, 0.0, 0.0
                for gval, gg in guards:
                    if gval < 0.20:
                        wt = (0.20 - float(gval)) * 1.4
                        rx_sum += wt * float(gg[0])
                        ry_sum += wt * float(gg[1])
                        rw_sum += wt * float(gg[2])
                rn = math.hypot(rx_sum, ry_sum)
                if rn > 0.35 * self.v_max:
                    sc_r = (0.35 * self.v_max) / rn
                    rx_sum *= sc_r
                    ry_sum *= sc_r
                rw_sum = max(-0.35 * self.omega_max, min(0.35 * self.omega_max, rw_sum))
                ux_nom += rx_sum
                if not is_dd:
                    uy_nom += ry_sum
                uw_nom += rw_sum

            cmd = self._solve_image_qp((ux_nom + lnx, uy_nom + lny, uw_nom + lnw), guards, gate=None, guard_margin=0.06)
            out = self._apply_lidar_cbf(cmd, dt)
            if is_dd and abs(ux_nom) > 0.25 and abs(out.vx) < 0.08:
                self._dd_wall_rev = not self._dd_wall_rev
                self._dd_block_ticks = 25
            return out

        # Case B: Visibility exit wall on object `wall.a`
        da = vis_obs.get(wall.a)
        if da is None:
            return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, 0.0), dt)

        # Choose nearest FOV boundary to exit cleanly (left/right rotation preferred!),
        # penalizing faces blocked by another kept visible object so exiting wall.a does not drop it.
        other_ids = [oid for oid in sorted(current_view.visible) if oid != wall.a]
        other_dets = [d for oid in other_ids if (d := vis_obs.get(oid)) is not None]
        raw_margins = {
            "g_left": da.margin_left,
            "g_right": da.margin_right,
            "g_max": da.margin_far,
            "g_min": da.margin_near,
        }
        m_left = da.margin_left + (10.0 if any(od.bearing > da.bearing for od in other_dets) else 0.0)
        m_right = da.margin_right + (10.0 if any(od.bearing < da.bearing for od in other_dets) else 0.0)
        m_far = da.margin_far + 0.35 + (10.0 if any(od.depth > da.depth + 0.15 for od in other_dets) else 0.0)
        m_near = da.margin_near + 0.35 + (10.0 if any(od.depth < da.depth - 0.15 for od in other_dets) else 0.0)
        if prefer_face in raw_margins:
            wk = prefer_face
        else:
            best = min(
                (m_left, "g_left"),
                (m_right, "g_right"),
                (m_far, "g_max"),
                (m_near, "g_min"),
                key=lambda x: x[0],
            )
            wk = best[1]
        self.last_potential = float(raw_margins[wk])
        if wk == "g_left":
            # Push bearing > +alpha -> b_dot > 0 -> omega < 0
            u_nom = (0.0, 0.0, -0.75 * self.omega_max)
        elif wk == "g_right":
            u_nom = (0.0, 0.0, 0.75 * self.omega_max)
        elif wk == "g_max":
            ca, sa = math.cos(da.bearing), math.sin(da.bearing)
            u_nom = (-0.75 * self.v_max * ca, 0.0 if self.kinematics == "diff_drive" else -0.75 * self.v_max * sa, 0.0)
        else:
            ca, sa = math.cos(da.bearing), math.sin(da.bearing)
            u_nom = (0.75 * self.v_max * ca, 0.0 if self.kinematics == "diff_drive" else 0.75 * self.v_max * sa, 0.0)

        lnx, lny, lnw = self._lookahead_nudge(vis_obs, current_view)
        guards = self._collect_fov_guards(vis_obs, other_ids)
        guards.extend(self._collect_rel_guards(vis_obs, current_view, set(other_ids)))
        gate = image_wall_value_and_grad(vis_obs, wk, wall.a)
        cmd = self._solve_image_qp((u_nom[0] + lnx, u_nom[1] + lny, u_nom[2] + lnw), guards, gate=gate, guard_margin=0.05)
        return self._apply_lidar_cbf(cmd, dt)

    # ------------------------------------------------------------------ Visual-servoing alignment (vis_entry)

    def _compute_anchor_servo(
        self,
        vis_obs: VisualObservation,
        sig: EdgeVisualSignature,
        shared_ids: Sequence[str],
    ) -> tuple[VelocityCmd, float]:
        """Image-Jacobian visual servoing driving shared objects to edge_sig.anchors."""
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
            b_tar, r_tar = anc
            b_tar = max(-b_lim, min(b_lim, float(b_tar)))
            r_tar = max(r_lo, min(r_hi, float(r_tar)))
            eb = wrap_angle(b_tar - det.bearing)
            er = r_tar - det.depth
            max_err = max(max_err, abs(eb), 0.5 * abs(er))
            ra_inv = 1.0 / max(det.depth, 0.25)
            cb, sb = math.cos(det.bearing), math.sin(det.bearing)
            # rho_dot = -cos(b)*vx - sin(b)*vy
            # b_dot   = (sin(b)/rho)*vx - (cos(b)/rho)*vy - omega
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
        lam = 0.12
        jtj = J.T @ J + lam * np.eye(J.shape[1])
        u = np.linalg.solve(jtj, J.T @ y)
        if is_dd:
            return _clamp_cmd(VelocityCmd(float(u[0]), 0.0, float(u[1])), self.kinematics, self.v_max, self.omega_max), max_err
        return _clamp_cmd(VelocityCmd(float(u[0]), float(u[1]), float(u[2])), self.kinematics, self.v_max, self.omega_max), max_err

    # ------------------------------------------------------------------ CellController.compute_velocity

    def compute_velocity(
        self,
        pose: Pose2D,
        src_view: View,
        dst_view: View,
        edge_walls: Sequence[Wall],
        geometry: Optional[LocalGeometryProvider],
        dt: float,
    ) -> VelocityCmd:
        """Compute body-frame VelocityCmd strictly from live VisualObservation & RangeScan."""
        _ = (pose, geometry)
        self._steps += 1
        vis_obs: Optional[VisualObservation] = getattr(self.sensor, "last_visual", None) if self.sensor is not None else None

        # Image-space stall detection (zero pose.x/y usage!)
        if vis_obs is not None:
            sig_now = tuple((d.obj_id, round(d.bearing, 2), round(d.depth, 2)) for d in vis_obs.detections)
            if sig_now == self._prev_img_sig and self._mode != "vis_entry":
                self._stall_steps += 1
            else:
                self._stall_steps = 0
            self._prev_img_sig = sig_now
            if self._stall_steps > 55:
                self.is_stalled = True

        # 1. Relation crossing (both a and b visible in src_view)
        if self._mode == "relation" and self._target_wall is not None:
            self.last_phase = "cross"
            return self.compute_wall_push(vis_obs, src_view, self._target_wall, dt)

        # 2. Visibility exit (object in src_view leaving FOV)
        if self._mode == "vis_exit" and self._target_obj:
            self.last_phase = "cross"
            w = self._target_wall if (self._target_wall is not None and self._target_wall.a == self._target_obj) else Wall("visibility", self._target_obj, "")
            return self.compute_wall_push(vis_obs, src_view, w, dt)

        # 3. Visibility entry (object not yet in camera frame)
        # 3a. Empty state (u == empty): pure 360° camera rotation (no LiDAR corridor planning!).
        # If a full 360° rotation still sees nothing (only in synthetic tests), take a short forward step
        # shielded exclusively by the proximity collision barrier.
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

        # 3-Stage Bounded Sweep + Egocentric Anchor Orbit (zero centroids, zero odom!)
        sig = self._edge_sig
        shared = sorted(src_view.visible & dst_view.visible)
        shared_dets = [d for oid in shared if vis_obs is not None and (d := vis_obs.get(oid)) is not None]

        if shared_dets and vis_obs is not None:
            # Stage 1: anchor alignment guarded by full FOV + relation guards
            if self._vis_stage == "align" and sig is not None and sig.anchors and self._align_steps < 45:
                self._align_steps += 1
                self.last_phase = "align"
                servo_cmd, max_err = self._compute_anchor_servo(vis_obs, sig, shared)
                self.last_potential = float(max_err) if math.isfinite(max_err) else 1.0
                if max_err < 0.22:
                    if self.kinematics != "diff_drive" and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10:
                        self._vis_stage = "sig_push"
                        self._sig_push_steps = 0
                    else:
                        self._vis_stage = "sweep"
                else:
                    sv_nom = _clamp_cmd(servo_cmd, self.kinematics, 0.72 * self.v_max, 0.60 * self.omega_max)
                    a_guards = self._collect_fov_guards(vis_obs, shared)
                    a_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                    cmd = self._solve_image_qp((sv_nom.vx, sv_nom.vy, sv_nom.omega), a_guards, guard_margin=0.05)
                    return self._apply_lidar_cbf(cmd, dt)
            elif self._vis_stage == "align":
                if self.kinematics != "diff_drive" and sig is not None and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10:
                    self._vis_stage = "sig_push"
                    self._sig_push_steps = 0
                else:
                    self._vis_stage = "sweep"

            # Stage 1b: brief signature-guided translational push along recorded exit_motion
            if (
                self._vis_stage == "sig_push"
                and sig is not None
                and math.hypot(sig.exit_motion[0], sig.exit_motion[1]) > 0.10
                and self._sig_push_steps < 35
            ):
                self._sig_push_steps += 1
                self.last_phase = "cross"
                bx, by = float(sig.exit_motion[0]), float(sig.exit_motion[1])
                bn = math.hypot(bx, by)
                if bn > 1e-4:
                    bx, by = bx / bn, by / bn
                    if self.kinematics == "diff_drive":
                        ux_p = (0.75 * self.v_max) if bx >= 0.0 else (-0.75 * self.v_max)
                        uy_p = 0.0
                        uw_p = max(-0.7 * self.omega_max, min(0.7 * self.omega_max, 1.5 * math.atan2(by, max(abs(bx), 0.2))))
                    else:
                        ux_p = 0.75 * self.v_max * bx
                        uy_p = 0.75 * self.v_max * by
                        uw_p = 0.0
                    p_guards = self._collect_fov_guards(vis_obs, shared)
                    p_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                    cmd = self._solve_image_qp((ux_p, uy_p, uw_p), p_guards, guard_margin=0.05)
                    out = self._apply_lidar_cbf(cmd, dt)
                    if math.hypot(out.vx, out.vy) >= 0.06:
                        return out
                self._vis_stage = "sweep"
            elif self._vis_stage == "sig_push":
                self._vis_stage = "sweep"

            # Stage 2: bounded in-place rotation that NEVER drops shared anchor(s) out of FOV
            if self._vis_stage == "sweep":
                self.last_phase = "cross"
                sgn = self._edge_rot_sign if self._edge_rot_sign != 0 else 1
                edge_thr = min(0.24, 0.35 * float(self.sensor_config.alpha))
                at_edge = (
                    min(d.margin_right for d in shared_dets) <= edge_thr
                    if sgn > 0
                    else min(d.margin_left for d in shared_dets) <= edge_thr
                )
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

            # Stage 3: smooth egocentric camera-space orbit around shared anchor(s)
            self.last_phase = "cross"
            sx_b = sum(math.cos(d.bearing) for d in shared_dets)
            sy_b = sum(math.sin(d.bearing) for d in shared_dets)
            b_a = math.atan2(sy_b, sx_b)
            rho_a = sum(d.depth for d in shared_dets) / len(shared_dets)
            r_min = float(self.sensor_config.r_min)
            r_max = float(self.sensor_config.r_max)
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

            # diff_drive (vy == 0): sawtooth orbit keeping ALL anchors continuously inside [r_min, r_max] & +/-alpha
            min_rho = min(d.depth for d in shared_dets)
            max_rho = max(d.depth for d in shared_dets)
            if min_rho <= r_min + 0.55:
                self._dd_orb_rev = True
            elif max_rho >= r_max - 0.55:
                self._dd_orb_rev = False
            b_lim = min(0.50, 0.65 * float(self.sensor_config.alpha))
            if not self._dd_orb_rev:
                vx = 0.68 * self.v_max
                b_tar = self._orb_sign * b_lim
            else:
                vx = -0.68 * self.v_max
                b_tar = -self._orb_sign * b_lim
            om = (vx * math.sin(b_a)) / max(rho_a, 0.35) + 2.2 * wrap_angle(b_a - b_tar)
            orb_cmd = VelocityCmd(vx, 0.0, om)
            if shared:
                o_guards = self._collect_fov_guards(vis_obs, shared)
                o_guards.extend(self._collect_rel_guards(vis_obs, src_view, set(shared)))
                orb_cmd = self._solve_image_qp((vx, 0.0, om), o_guards, guard_margin=0.06)
            out = self._apply_lidar_cbf(orb_cmd, dt)
            if abs(out.vx) < 0.08:
                self._dd_orb_rev = not self._dd_orb_rev
                self._orb_sign = -self._orb_sign
            return out

        # Fallback: rotate in place to search for entering object when no shared anchor is visible
        self.last_phase = "cross"
        sgn = self._edge_rot_sign if self._edge_rot_sign != 0 else 1
        return self._apply_lidar_cbf(VelocityCmd(0.0, 0.0, sgn * 0.70 * self.omega_max), dt)
