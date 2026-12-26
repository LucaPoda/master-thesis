"""Metric-free event-driven SemanticAgent coordinating RobotEnv, QualitativeSensor, and StateGraph."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

from v3.graph import ExactViewResolver, StateGraph, TelemetryJSONLWriter
from v3.ports import QualitativeSensor, RobotEnv, StateResolver
from v3.types import (
    Event,
    InvarianceViolation,
    NodeID,
    Pose2D,
    TraceEntry,
    VelocityCmd,
    View,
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

        self.current_view: View = self.sensor.observe(self.env)
        self.current_node: NodeID = self.resolver.resolve(
            self.current_view,
            self.graph,
            current_node=None,
            pose_hint=self.env.get_pose(),
            motion_kind="start",
        )
        self.trace: list[TraceEntry] = [
            TraceEntry(pose=self.env.get_pose(), kind="start", node=self.current_node, collided=False)
        ]
        self.events: list[Event] = []
        self.violations: list[InvarianceViolation] = []
        self.collision_count: int = 0
        self._emit_telemetry("start", False, None, None)

    def _emit_telemetry(
        self,
        kind: str,
        collided: bool,
        potential: Optional[float],
        min_clearance: Optional[float],
    ) -> None:
        if self.telemetry is None and self.on_step is None:
            return
        pose = self.env.get_pose()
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
        pose = self.env.get_pose()
        changed = z_new != self.current_view
        self.current_view = z_new
        self.current_node = self.resolver.resolve(
            z_new,
            self.graph,
            current_node=self.current_node,
            pose_hint=pose,
            motion_kind="start",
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
    ) -> bool:
        if z_new == self.current_view:
            return False
        prev_pose = old_pose if old_pose is not None else self.trace[-1].pose
        ded = deduce_walls(self.current_view, z_new, kind, sign=sign)
        if ded.violations:
            self.violations.extend(ded.violations)
        old_node = self.current_node
        new_node = self.resolver.resolve(
            z_new,
            self.graph,
            current_node=old_node,
            pose_hint=new_pose,
            motion_kind=kind,
        )
        walls_to_link = ded.walls if ded.walls else (make_wall("visibility", ""),)
        for w in walls_to_link:
            self.graph.link(old_node, new_node, w, kind, sign=sign, category=ded.edge_category)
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
        self.current_view = z_new
        self.current_node = new_node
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
    ) -> tuple[bool, bool]:
        """Execute one primitive step, bisecting in simulation when >1 wall flips without collision.

        Returns (event_occurred, collided).
        """
        old_pose = self.env.get_pose()
        new_pose, collided = self.env.step_velocity(cmd, dt)
        if collided:
            self.collision_count += 1
        z_new = self.sensor.observe(self.env)
        hit = False
        if z_new != self.current_view:
            ded = deduce_walls(self.current_view, z_new, kind, sign=sign)
            if (not collided) and len(ded.walls) > 1 and depth < 10:
                # Bisect exact motion step cleanly (works for both 2D and Panda3D)
                self.env.set_pose(old_pose)
                h1, c1 = self._step_primitive_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                h2, c2 = self._step_primitive_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                return (h1 or h2, c1 or c2)
            hit = self._record_transition(z_new, new_pose, kind, sign, old_pose=old_pose)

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
        """Translate along body +X axis by `dist` meters. Collision-guarded; returns actual distance."""
        if abs(dist) < 1e-12:
            return 0.0
        n = max(1, int(math.ceil(abs(dist) / self.trans_resolution)))
        ds = dist / n
        sign = 1 if ds > 0.0 else -1
        cmd = VelocityCmd(ds, 0.0, 0.0)
        executed = 0.0
        for _ in range(n):
            p_before = self.env.get_pose()
            hit, collided = self._step_primitive_atomic(cmd, 1.0, "trans", sign)
            p_after = self.env.get_pose()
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
        """Execute one coupled physical step, bisecting if >1 wall flips without collision."""
        old_pose = self.env.get_pose()
        new_pose, collided = self.env.step_velocity(cmd, dt)
        if collided:
            self.collision_count += 1
        z_new = self.sensor.observe(self.env)
        hit = False
        if z_new != self.current_view:
            ded = deduce_walls(self.current_view, z_new, kind, sign=sign)
            if (not collided) and len(ded.walls) > 1 and depth < 4:
                self.env.set_pose(old_pose)
                _p1, h1, c1 = self._step_control_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                p2, h2, c2 = self._step_control_atomic(cmd, 0.5 * dt, kind, sign, depth + 1)
                return (p2, h1 or h2, c1 or c2)
            hit = self._record_transition(z_new, new_pose, kind, sign, old_pose=old_pose)
        return (new_pose, hit, collided)

    def step_control(
        self,
        cmd: VelocityCmd,
        dt: float,
        potential: Optional[float] = None,
        min_clearance: Optional[float] = None,
    ) -> tuple[bool, bool]:
        """Execute one coupled closed-loop control tick without phantom split-step exits."""
        has_trans = abs(cmd.vx) > 1e-9 or abs(cmd.vy) > 1e-9
        has_rot = abs(cmd.omega) > 1e-9
        if (not has_trans) and has_rot:
            kind = "rot"
            sign = 1 if cmd.omega >= 0.0 else -1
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
