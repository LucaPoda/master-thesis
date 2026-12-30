"""Metric-free event-driven SemanticAgent coordinating RobotEnv, QualitativeSensor, and StateGraph."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

from v3.graph import ExactViewResolver, StateGraph, TelemetryJSONLWriter
from v3.odometry import LegacyEnvPoseProvider
from v3.ports import LocalPoseProvider, LocalRangeSensor, QualitativeSensor, RobotEnv, StateResolver
from v3.range_sensor import scan_direction_safe_distance
from v3.types import (
    Event,
    InvarianceViolation,
    NodeID,
    Pose2D,
    TraceEntry,
    VelocityCmd,
    View,
    VisualObservation,
    make_wall,
)
from v3.walls import deduce_walls


class SemanticAgent:
    """Executes primitives/controls, detects qualitative events, and grows StateGraph.

    Metric-free: depends only on RobotEnv, QualitativeSensor, StateResolver, and StateGraph.
    """

    def __init__(
        self,
        env: RobotEnv,
        sensor: QualitativeSensor,
        graph: Optional[StateGraph] = None,
        resolver: Optional[StateResolver] = None,
        telemetry: Optional[TelemetryJSONLWriter] = None,
        rot_resolution: float = math.radians(1.0),
        trans_resolution: float = 0.02,
        on_step: Optional[Callable[[dict[str, Any]], None]] = None,
        on_event: Optional[Callable[[Event, Pose2D, Pose2D], None]] = None,
        pose_provider: Optional[LocalPoseProvider] = None,
        range_sensor: Optional[LocalRangeSensor] = None,
        allow_bisect: Optional[bool] = None,
        proximity_stop_margin: float = 0.16,
    ) -> None:
        self.env = env
        self.sensor = sensor
        self.graph = graph if graph is not None else StateGraph()
        self.resolver: StateResolver = resolver if resolver is not None else ExactViewResolver()
        self.telemetry = telemetry
        self.on_step = on_step
        self.on_event = on_event
        self.rot_resolution = float(rot_resolution)
        self.trans_resolution = float(trans_resolution)
        self.pose_provider: LocalPoseProvider = (
            pose_provider if pose_provider is not None else LegacyEnvPoseProvider(env)
        )
        self.range_sensor: Optional[LocalRangeSensor] = range_sensor
        self._allow_bisect: bool = (pose_provider is None) if allow_bisect is None else bool(allow_bisect)
        self.proximity_stop_margin: float = float(proximity_stop_margin)
        self.last_proximity_stop: bool = False
        self._in_navigation: bool = False

        self.current_view: View = self.sensor.observe(self.env)
        p0 = self.get_pose()
        self.current_node: NodeID = self.resolver.resolve(
            self.current_view,
            self.graph,
            current_node=None,
            pose_hint=p0,
            motion_kind="start",
            obs_seq=getattr(self.sensor, "observation_seq", None),
        )
        self.trace: list[TraceEntry] = [
            TraceEntry(pose=p0, kind="start", node=self.current_node, collided=False)
        ]
        self.events: list[Event] = []
        self.violations: list[InvarianceViolation] = []
        self.collision_count: int = 0
        self._emit_telemetry("start", False, None, None)

    @property
    def last_visual(self) -> Optional[VisualObservation]:
        """Return latest instantaneous camera-frame VisualObservation (zero centroids)."""
        return getattr(self.sensor, "last_visual", None)

    def set_navigation_mode(self, active: bool) -> None:
        """Track whether the agent is executing closed-loop symbolic navigation."""
        self._in_navigation = bool(active)

    def get_pose(self) -> Pose2D:
        """Return current robot pose from LocalPoseProvider (local `odom` in v3.1-A)."""
        return self.pose_provider.get_pose()

    def _emit_telemetry(
        self,
        kind: str,
        collided: bool,
        potential: Optional[float],
        min_clearance: Optional[float],
    ) -> None:
        if self.telemetry is None and self.on_step is None:
            return
        pose = self.get_pose()
        rec = {
            "step": len(self.trace) - 1,
            "pose": [pose.x, pose.y, pose.theta],
            "kind": kind,
            "node": self.current_node,
            "letter": self.graph.node_letter(self.current_node),
            "visible": sorted(self.current_view.visible),
            "collided": bool(collided),
            "potential": None if potential is None else float(potential),
            "min_clearance": None if min_clearance is None else float(min_clearance),
        }
        if self.telemetry is not None:
            self.telemetry.write(rec)
        if self.on_step is not None:
            self.on_step(rec)

    def sync_observation(self) -> bool:
        """Re-observe after an external teleport (env.set_pose) and update current node."""
        z_new = self.sensor.observe(self.env)
        pose = self.get_pose()
        changed = z_new != self.current_view
        self.current_view = z_new
        self.current_node = self.resolver.resolve(
            z_new,
            self.graph,
            current_node=self.current_node,
            pose_hint=pose,
            motion_kind="start",
            obs_seq=getattr(self.sensor, "observation_seq", None),
        )
        self.trace.append(TraceEntry(pose=pose, kind="start", node=self.current_node, collided=False))
        return changed

    def _record_transition(
        self,
        z_new: View,
        new_pose: Pose2D,
        kind: str,
        sign: int,
        old_pose: Optional[Pose2D] = None,
        *,
        skip_multiwall_link: bool = False,
        resolved_node: Optional[NodeID] = None,
        prev_visual: Optional[VisualObservation] = None,
        cmd: Optional[VelocityCmd] = None,
    ) -> bool:
        prev_pose = old_pose if old_pose is not None else self.trace[-1].pose
        old_view = self.current_view
        old_node = self.current_node
        if resolved_node is None:
            if z_new == self.current_view:
                return False
            new_node = self.resolver.resolve(
                z_new,
                self.graph,
                current_node=old_node,
                pose_hint=new_pose,
                motion_kind=kind,
                obs_seq=getattr(self.sensor, "observation_seq", None),
            )
        else:
            new_node = resolved_node
        # If BayesianStateResolver suppressed a noisy glitch/split, do NOT emit a fake self-loop or EKF update
        if new_node == old_node:
            return False
        canon_view = self.graph.view_of(new_node)
        k_max = getattr(self.sensor, "max_visible_objects", None)
        ded = deduce_walls(old_view, canon_view, kind, sign=sign, max_visible_objects=k_max)
        if ded.violations:
            self.violations.extend(ded.violations)
        if skip_multiwall_link and len(ded.walls) > 1:
            self.current_view = canon_view
            self.current_node = new_node
            return True
        conf = (
            float(self.resolver.last_belief_summary().get("confidence", 1.0))
            if hasattr(self.resolver, "last_belief_summary")
            else 1.0
        )
        is_noisy = bool(getattr(self.sensor, "is_noisy", False))
        walls_to_link = ded.walls if ded.walls else (make_wall("visibility", ""),)
        if is_noisy and k_max is not None:
            if (
                len(old_view.visible) == k_max
                and len(canon_view.visible) == k_max
                and len(old_view.visible ^ canon_view.visible) == 2
                and prev_visual is not None
            ):
                left_id = next(iter(old_view.visible - canon_view.visible))
                kept_ids = old_view.visible & canon_view.visible
                d_left = prev_visual.get(left_id)
                kept_depths = [d.depth for oid in kept_ids if (d := prev_visual.get(oid)) is not None]
                if d_left is not None and kept_depths:
                    near_boundary = (
                        min(d_left.margin_left, d_left.margin_right) <= 0.22
                        or d_left.margin_near <= 0.35
                        or d_left.margin_far <= 0.35
                    )
                    is_farthest = d_left.depth >= max(kept_depths) - 0.35
                    if (not near_boundary) and (not is_farthest):
                        self.current_view = canon_view
                        self.current_node = new_node
                        return True
        for w in walls_to_link:
            self.graph.link(
                old_node,
                new_node,
                w,
                kind,
                sign=sign,
                category=ded.edge_category,
                confidence=(conf if is_noisy else None),
            )
        evt = Event(
            trace_index=len(self.trace),
            wall=walls_to_link[0],
            all_walls=ded.walls,
            kind=kind,
            src=old_node,
            dst=new_node,
            sign=sign,
            violations=ded.violations,
        )
        self.events.append(evt)
        self.current_view = canon_view
        self.current_node = new_node
        if hasattr(self.graph, "record_visual_signature"):
            self.graph.record_visual_signature(old_node, new_node, prev_visual, cmd, kind, sign=sign)
        if self.on_event is not None:
            self.on_event(evt, prev_pose, new_pose)
        return True

    def _step_primitive_atomic(
        self,
        cmd: VelocityCmd,
        dt: float,
        kind: str,
        sign: int,
        depth: int = 0,
        *,
        skip_multiwall_link: bool = False,
        allow_physical_retry: bool = True,
    ) -> tuple[bool, bool]:
        """Execute one primitive step; bisect in oracle mode or micro-reverse physically in local mode."""
        old_pose = self.get_pose()
        old_view = self.current_view
        prev_visual = self.last_visual
        _env_pose, collided = self.env.step_velocity(cmd, dt)
        if collided:
            self.collision_count += 1
        if hasattr(self.sensor, "set_motion_kind"):
            self.sensor.set_motion_kind(kind)
        z_new = self.sensor.observe(self.env)
        is_noisy = bool(getattr(self.sensor, "is_noisy", False))
        if z_new != old_view:
            k_max = getattr(self.sensor, "max_visible_objects", None)
            ded = deduce_walls(old_view, z_new, kind, sign=sign, max_visible_objects=k_max)
            if (not collided) and (not is_noisy) and len(ded.walls) > 1:
                if self._allow_bisect and depth < 10:
                    self.pose_provider.reset(old_pose)
                    h1, c1 = self._step_primitive_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                    h2, c2 = self._step_primitive_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                    return (h1 or h2, c1 or c2)
                if (not self._allow_bisect) and allow_physical_retry:
                    # Physical (non-teleport!) reverse and 4x fine forward traversal across thin cell
                    rev_cmd = VelocityCmd(-cmd.vx, -cmd.vy, -cmd.omega)
                    _rev_p, rev_col = self.env.step_velocity(rev_cmd, dt)
                    if not rev_col:
                        sub_dt = 0.25 * dt
                        hit_any = False
                        col_any = False
                        for _sub in range(4):
                            h_s, c_s = self._step_primitive_atomic(
                                cmd,
                                sub_dt,
                                kind,
                                sign,
                                depth + 1,
                                skip_multiwall_link=True,
                                allow_physical_retry=False,
                            )
                            hit_any = hit_any or h_s
                            col_any = col_any or c_s
                            if c_s:
                                break
                        return (hit_any, col_any)

        new_pose = self.pose_provider.update(cmd, dt, collided=collided)
        hit = False
        if getattr(self.resolver, "is_recursive_bayes", False):
            ds = math.hypot(new_pose.x - old_pose.x, new_pose.y - old_pose.y)
            dth = math.atan2(math.sin(new_pose.theta - old_pose.theta), math.cos(new_pose.theta - old_pose.theta))
            new_node = self.resolver.resolve(
                z_new,
                self.graph,
                current_node=self.current_node,
                pose_hint=new_pose,
                motion_kind=kind,
                sign=sign,
                delta_s=ds,
                delta_theta=dth,
                obs_seq=getattr(self.sensor, "observation_seq", None),
            )
            if new_node != self.current_node:
                hit = self._record_transition(
                    z_new,
                    new_pose,
                    kind,
                    sign,
                    old_pose=old_pose,
                    skip_multiwall_link=(skip_multiwall_link or (not self._allow_bisect) or is_noisy),
                    resolved_node=new_node,
                    prev_visual=prev_visual,
                    cmd=cmd,
                )
        elif z_new != self.current_view:
            hit = self._record_transition(
                z_new,
                new_pose,
                kind,
                sign,
                old_pose=old_pose,
                skip_multiwall_link=(skip_multiwall_link or (not self._allow_bisect) or is_noisy),
                prev_visual=prev_visual,
                cmd=cmd,
            )

        self.trace.append(TraceEntry(pose=new_pose, kind=kind, node=self.current_node, collided=collided))
        self._emit_telemetry(kind, collided, None, None)
        return (hit, collided)

    def rotate(self, angle: float, until_event: bool = False) -> float:
        """Rotate in place by `angle` radians (CCW positive). Returns executed signed angle."""
        if abs(angle) < 1e-12:
            return 0.0
        n = max(1, int(math.ceil(abs(angle) / self.rot_resolution)))
        dtheta = angle / n
        sign = 1 if dtheta > 0.0 else -1
        cmd = VelocityCmd(0.0, 0.0, dtheta)
        executed = 0.0
        for _ in range(n):
            hit, _col = self._step_primitive_atomic(cmd, 1.0, "rot", sign)
            executed += dtheta
            if hit and until_event:
                break
        return executed

    def translate(self, dist: float, until_event: bool = False) -> float:
        """Translate along body +X axis by `dist` meters. Range/collision-guarded; returns actual distance."""
        self.last_proximity_stop = False
        if abs(dist) < 1e-12:
            return 0.0
        n = max(1, int(math.ceil(abs(dist) / self.trans_resolution)))
        ds = dist / n
        sign = 1 if ds > 0.0 else -1
        cmd = VelocityCmd(ds, 0.0, 0.0)
        executed = 0.0
        corridor_hw = float(self.env.robot_radius) + 0.12
        stop_clr = float(self.env.robot_radius) + self.proximity_stop_margin
        for _ in range(n):
            if self.range_sensor is not None:
                avail = scan_direction_safe_distance(
                    self.range_sensor.scan(),
                    sign_x=float(sign),
                    max_dist=abs(ds) + 0.05,
                    corridor_half_width=corridor_hw,
                    stop_clearance=stop_clr,
                )
                if avail < abs(ds) - 1e-6:
                    self.last_proximity_stop = True
                    break
            p_before = self.get_pose()
            hit, collided = self._step_primitive_atomic(cmd, 1.0, "trans", sign)
            p_after = self.get_pose()
            step_disp = math.hypot(p_after.x - p_before.x, p_after.y - p_before.y)
            executed += sign * step_disp
            if collided:
                break
            if hit and until_event:
                break
        return executed

    def _step_control_atomic(
        self,
        cmd: VelocityCmd,
        dt: float,
        kind: str,
        sign: int,
        depth: int = 0,
    ) -> tuple[Pose2D, bool, bool]:
        """Execute one coupled physical step, bisecting only in legacy oracle mode."""
        old_pose = self.get_pose()
        prev_visual = self.last_visual
        _env_pose, collided = self.env.step_velocity(cmd, dt)
        if collided:
            self.collision_count += 1
        if hasattr(self.sensor, "set_motion_kind"):
            self.sensor.set_motion_kind(kind)
        z_new = self.sensor.observe(self.env)
        if self._allow_bisect and (not getattr(self.sensor, "is_noisy", False)) and z_new != self.current_view:
            k_max = getattr(self.sensor, "max_visible_objects", None)
            ded = deduce_walls(self.current_view, z_new, kind, sign=sign, max_visible_objects=k_max)
            if (not collided) and len(ded.walls) > 1 and depth < 4:
                self.pose_provider.reset(old_pose)
                _p1, h1, c1 = self._step_control_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                p2, h2, c2 = self._step_control_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                return (p2, h1 or h2, c1 or c2)

        new_pose = self.pose_provider.update(cmd, dt, collided=collided)
        hit = False
        is_noisy = bool(getattr(self.sensor, "is_noisy", False))
        if getattr(self.resolver, "is_recursive_bayes", False):
            ds = math.hypot(new_pose.x - old_pose.x, new_pose.y - old_pose.y)
            dth = math.atan2(math.sin(new_pose.theta - old_pose.theta), math.cos(new_pose.theta - old_pose.theta))
            new_node = self.resolver.resolve(
                z_new,
                self.graph,
                current_node=self.current_node,
                pose_hint=new_pose,
                motion_kind=kind,
                sign=sign,
                delta_s=ds,
                delta_theta=dth,
                obs_seq=getattr(self.sensor, "observation_seq", None),
            )
            if new_node != self.current_node:
                hit = self._record_transition(
                    z_new,
                    new_pose,
                    kind,
                    sign,
                    old_pose=old_pose,
                    skip_multiwall_link=((not self._allow_bisect) or is_noisy),
                    resolved_node=new_node,
                    prev_visual=prev_visual,
                    cmd=cmd,
                )
        elif z_new != self.current_view:
            hit = self._record_transition(
                z_new,
                new_pose,
                kind,
                sign,
                old_pose=old_pose,
                skip_multiwall_link=((not self._allow_bisect) or is_noisy),
                prev_visual=prev_visual,
                cmd=cmd,
            )
        return (new_pose, hit, collided)

    def step_control(
        self,
        cmd: VelocityCmd,
        dt: float,
        potential: Optional[float] = None,
        min_clearance: Optional[float] = None,
    ) -> tuple[bool, bool]:
        """Execute one coupled closed-loop control tick without phantom split-step exits."""
        if getattr(self.sensor, "is_noisy", False) and getattr(self.resolver, "is_uncertain", False):
            cmd = VelocityCmd(0.42 * cmd.vx, 0.42 * cmd.vy, 0.50 * cmd.omega)
        has_trans = abs(cmd.vx) > 1e-9 or abs(cmd.vy) > 1e-9
        has_rot = abs(cmd.omega) > 1e-9
        if (not has_trans) and has_rot:
            kind = "rot"
            sign = 1 if cmd.omega >= 0.0 else -1
        elif has_trans and has_rot:
            kind = "holonomic"
            sign = 1 if cmd.vx >= 0.0 else -1
        else:
            kind = "trans"
            sign = 1 if cmd.vx >= 0.0 else -1

        final_pose, hit_any, collided_any = self._step_control_atomic(cmd, dt, kind, sign, depth=0)
        trace_kind = "trans" if (hit_any and kind == "trans") else ("rot" if kind == "rot" else "holonomic")

        self.trace.append(
            TraceEntry(
                pose=final_pose,
                kind=trace_kind,
                node=self.current_node,
                collided=collided_any,
                potential=potential,
                min_obstacle_clearance=min_clearance,
            )
        )
        self._emit_telemetry(trace_kind, collided_any, potential, min_clearance)
        return (hit_any, collided_any)
