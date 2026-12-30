"""Unified 100% vision-driven Trajectory-Aware Adjacent-Transposition Open-Port explorer.

Pure Python + NumPy — zero imports of OracleGeometryProvider, gt_graph, adapters, web, or ROS.
Uses ONLY:
  - live camera-frame VisualObservation (b_i, rho_hat_i) and spatial-gated 360° station sweeps
    (discarded immediately after each repositioning leg — zero persistent centroids),
  - symbolic StateGraph adjacent-transposition open ports + EgocentricImageController.

The proximity/distance sensor (`LocalRangeSensor`) is NEVER used here for exploration or
corridor planning — it is passed strictly to the controller / agent as a local anti-collision
safety barrier (CBF / stop shield).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from v3.image_controller import EgocentricImageController
from v3.planner import DijkstraPlanner, SymbolicNavigator
from v3.ports import LocalRangeSensor
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ExplorationReport,
    KinematicsMode,
    NodeID,
    Relation,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
    make_wall,
    wrap_angle,
)

_TWO_PI = 2.0 * math.pi


@dataclass
class _PortState:
    nav_fails: int = 0
    push_fails: int = 0
    edges_at_fail: int = 0
    cooldown_until: int = 0
    last_tier: int = 2

    def is_eligible(self, attempt_idx: int, num_edges: int, max_nav_fails: int = 2, max_push_fails: Optional[int] = None) -> bool:
        mp = (3 if self.last_tier <= 1 else 2) if max_push_fails is None else max_push_fails
        if self.nav_fails >= max_nav_fails or self.push_fails >= mp:
            return False
        if num_edges > self.edges_at_fail and self.nav_fails > 0:
            return True
        return attempt_idx >= self.cooldown_until


def _circular_mean(angles: Sequence[float]) -> float:
    sx = sum(math.cos(a) for a in angles)
    sy = sum(math.sin(a) for a in angles)
    return math.atan2(sy, sx)


def _local_station_sweep(agent: Any, n_steps: int = 60) -> dict[str, tuple[float, float]]:
    """Perform a full 360° in-place sweep; returned angles are discarded before translating away."""
    dth = _TWO_PI / max(24, int(n_steps))
    samples: dict[str, tuple[list[float], list[float]]] = {}
    cum = 0.0

    def _collect(rel_h: float) -> None:
        vis_obs = getattr(agent, "last_visual", None)
        if vis_obs is None:
            return
        for d in vis_obs.detections:
            ang = wrap_angle(rel_h + d.bearing)
            b_list, r_list = samples.setdefault(d.obj_id, ([], []))
            b_list.append(ang)
            r_list.append(float(d.depth))

    _collect(0.0)
    for _ in range(int(n_steps)):
        executed = agent.rotate(dth, until_event=False)
        cum += executed
        _collect(cum)

    out: dict[str, tuple[float, float]] = {}
    for oid, (angs, depths) in sorted(samples.items()):
        if angs:
            out[oid] = (_circular_mean(angs), float(sum(depths) / len(depths)))
    return out


def adjacent_pairs_for_order(
    visible: frozenset[str],
    relations: frozenset[Relation],
    kind: str,
) -> list[tuple[str, str]]:
    """Topologically sort `visible` by relation `kind` and return ONLY adjacent pairs (O(k))."""
    items = sorted(visible)
    if len(items) < 2:
        return []
    indeg: dict[str, int] = {x: 0 for x in items}
    adj: dict[str, list[str]] = {x: [] for x in items}
    for r in relations:
        if r.kind == kind and r.a in visible and r.b in visible and r.a != r.b:
            adj[r.a].append(r.b)
            indeg[r.b] += 1
    ready = sorted(x for x in items if indeg[x] == 0)
    order: list[str] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()
    if len(order) < len(items):
        seen = set(order)
        order.extend(x for x in items if x not in seen)
    return [(order[i], order[i + 1]) for i in range(len(order) - 1)]


def _estimate_wall_body_dir(
    vis_obs: Optional[VisualObservation],
    view: View,
    wall: Wall,
) -> Optional[tuple[float, float]]:
    """Estimate instantaneous body-frame direction to cross `wall` (for forward-alignment scoring)."""
    if vis_obs is None:
        return None
    if wall.is_relation:
        da = vis_obs.get(wall.a)
        db = vis_obs.get(wall.b)
        if da is None or db is None:
            return None
        pax, pay = da.depth * math.cos(da.bearing), da.depth * math.sin(da.bearing)
        pbx, pby = db.depth * math.cos(db.bearing), db.depth * math.sin(db.bearing)
        dx, dy = pbx - pax, pby - pay
        l_ab = math.hypot(dx, dy)
        if l_ab < 1e-6:
            return None
        if wall.kind == LEFT_OF:
            h_m = (dx * (-pay) - dy * (-pax)) / l_ab
            sgn = 1.0 if h_m >= 0.0 else -1.0
            return (-sgn * (-dy / l_ab), -sgn * (dx / l_ab))
        if Relation(IN_FRONT_OF, wall.a, wall.b) in view.relations:
            sgn = 1.0
        elif Relation(IN_FRONT_OF, wall.b, wall.a) in view.relations:
            sgn = -1.0
        else:
            sgn = 1.0 if db.depth >= da.depth else -1.0
        return (sgn * (dx / l_ab), sgn * (dy / l_ab))
    da = vis_obs.get(wall.a)
    if da is None:
        return None
    if da.margin_left <= da.margin_right or da.margin_right <= da.margin_far:
        return (1.0, 0.0)
    ca, sa = math.cos(da.bearing), math.sin(da.bearing)
    return (-ca, -sa) if da.margin_far <= da.margin_near else (ca, sa)


def _port_is_closed(graph: Any, nid: NodeID, wall: Wall) -> bool:
    """Return True if `wall` from `nid` already leads to a corresponding neighbor edge."""
    vis = graph.view_of(nid).visible
    if wall.is_relation:
        cw = wall.canonical()
        for _v, einfo in graph.neighbors(nid).items():
            for w in einfo.walls:
                if w.canonical() == cw:
                    return True
        return False
    target_vis = vis - {wall.a}
    for v in graph.neighbors(nid):
        nv = graph.view_of(v).visible
        if nv == target_vis:
            return True
        # Top-K 1-for-1 swap closes visibility exit on wall.a cleanly
        if len(nv) == len(vis) and wall.a not in nv and len(vis - nv) == 1:
            return True
    return False


class EgocentricFrontierExplorer:
    """Unified 100% vision-driven Trajectory-Aware Adjacent-Transposition Open-Port explorer."""

    def __init__(
        self,
        sensor_config: Optional[ConeSensorConfig] = None,
        kinematics: KinematicsMode = "holonomic",
        dt: float = 0.05,
        range_sensor: Optional[LocalRangeSensor] = None,
        v_max: float = 1.2,
        omega_max: float = 2.4,
        robot_radius: float = 0.30,
        safety_margin: float = 0.12,
        max_iterations: Optional[int] = None,
        max_open_space_hops: int = 24,
        max_push_steps: int = 160,
        max_total_steps: int = 160000,
        sweep_dist_m: float = 0.85,
        min_macro_dwell: int = 4,
        remote_horizon_cost: float = 9.0,
        on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.sensor_config = sensor_config if sensor_config is not None else ConeSensorConfig()
        self.kinematics: KinematicsMode = "diff_drive" if kinematics == "diff_drive" else "holonomic"
        self.dt = float(dt)
        self.range_sensor = range_sensor
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.max_iterations: Optional[int] = None if max_iterations is None else int(max_iterations)
        self.max_open_space_hops = int(max_open_space_hops)
        self.max_push_steps = int(max_push_steps)
        self.max_total_steps = int(max_total_steps)
        self.sweep_dist_m = float(sweep_dist_m)
        self.min_macro_dwell = max(0, int(min_macro_dwell))
        self.remote_horizon_cost = float(remote_horizon_cost)
        self.on_reasoning = on_reasoning

    def _emit_reasoning(self, phase: str, message: str, **details: Any) -> None:
        if self.on_reasoning is not None:
            self.on_reasoning({"phase": phase, "message": message, **details})

    def _choose_vision_leg(
        self,
        station_obs: dict[str, tuple[float, float]],
        orb_sign: int,
        prefer_crosscut: bool,
        has_multi_obj_node: bool,
        emergency_idx: int,
    ) -> tuple[float, float, int]:
        """Choose a camera-driven repositioning leg (zero distance-sensor path planning)."""
        r_min = float(self.sensor_config.r_min)
        r_max = float(self.sensor_config.r_max)
        base_len = min(2.0, max(1.1, 0.40 * r_max))

        # Emergency fallback if nothing was visible in a 360° sweep (synthetic distant test):
        # never reverse 180° — sweep forward with alternating +65° heading shifts.
        if not station_obs:
            ang = math.radians(65.0) if (emergency_idx % 2 == 0) else math.radians(-40.0)
            return (ang, base_len, orb_sign)

        angs = [v[0] for v in station_obs.values()]
        depths = [v[1] for v in station_obs.values()]
        phi_c = _circular_mean(angs)
        rho_bar = sum(depths) / max(1, len(depths))

        # Case A: approach the visible object cluster if far away or no multi-object view found yet
        if (not has_multi_obj_node and len(station_obs) >= 1) or rho_bar > 0.65 * r_max:
            step_len = min(2.0, max(0.65, rho_bar - 0.42 * r_max))
            return (phi_c, step_len, orb_sign)

        # Case B: interior angular gap cross-cut (essential for entering 3–5 object inner cells!)
        if prefer_crosscut and len(station_obs) >= 2:
            cut_len = min(2.4, max(1.3, 0.48 * r_max))
            ordered = sorted(angs)
            best_gap = math.radians(25.0)
            best_bis: Optional[float] = None
            n = len(ordered)
            for i in range(n):
                a0 = ordered[i]
                a1 = ordered[(i + 1) % n]
                gap = wrap_angle(a1 - a0)
                if gap <= 0.0:
                    gap += _TWO_PI
                if best_gap < gap < math.radians(170.0):
                    best_gap = gap
                    best_bis = wrap_angle(a0 + 0.5 * gap)
            if best_bis is not None:
                return (best_bis, cut_len, orb_sign)

        # Case C: smooth tangential visual orbit around the observed cluster center
        delta_rad = 0.0
        if rho_bar > 0.58 * r_max:
            delta_rad = -orb_sign * 0.35
        elif rho_bar < 1.50 * r_min:
            delta_rad = orb_sign * 0.45
        ang = wrap_angle(phi_c + orb_sign * (0.5 * math.pi) + delta_rad)
        return (ang, base_len, orb_sign)

    @staticmethod
    def _dijkstra_from(graph: Any, src: NodeID) -> tuple[dict[NodeID, float], dict[NodeID, Optional[NodeID]]]:
        planner = DijkstraPlanner(graph)
        dist: dict[NodeID, float] = {src: 0.0}
        first_hop: dict[NodeID, Optional[NodeID]] = {src: None}
        heap: list[tuple[float, NodeID]] = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, math.inf):
                continue
            for v in graph.neighbors(u):
                c = d + planner._weight(u, v)
                if c < dist.get(v, math.inf):
                    dist[v] = c
                    first_hop[v] = v if u == src else first_hop[u]
                    heapq.heappush(heap, (c, v))
        return dist, first_hop

    @staticmethod
    def adjacent_open_ports(
        graph: Any,
        current_node: NodeID,
        blocked: set[tuple[NodeID, Wall]],
        prev_node: Optional[NodeID] = None,
        vis_obs: Optional[VisualObservation] = None,
        node_visits: Optional[Mapping[NodeID, int]] = None,
        skip_tentative_remote: bool = False,
        node_dwell: Optional[Mapping[NodeID, int]] = None,
        min_macro_dwell: int = 0,
        max_remote_cost: Optional[float] = None,
    ) -> list[tuple[int, float, NodeID, Wall]]:
        """Generate trajectory-aware adjacent-transposition relation ports + exact vis-exit ports.

        Uses purely topological signals (`node_visits`, `node_dwell`, `sat_1hop`, local `max_remote_cost`)
        to expand outer wavefront macro-states without metric pose data or long cross-room treks.

        Tiers:
          0: pure-rotation visibility exit on current node (zero translation)
          1: local adjacent relation / radial visibility exit on current node (forward-aligned first)
          2: remote ports within horizon (rel AND vis_exit, equal footing!) scored by Dijkstra + inversion + visits + sat_1hop - unseen/wavefront bonuses
        """
        seen_rel_dirs: set[tuple[str, str, str]] = set()
        sat_cache: dict[NodeID, float] = {}
        for nid in graph.node_ids():
            vw = graph.view_of(nid)
            for r in vw.relations:
                seen_rel_dirs.add((r.kind, r.a, r.b))
            k = len(vw.visible)
            if k == 0:
                sat_cache[nid] = 0.0
            else:
                exp_p = float(k + 2 * max(0, k - 1))
                sat_cache[nid] = min(1.0, float(len(graph.neighbors(nid))) / exp_p)

        dist_from, first_hop = EgocentricFrontierExplorer._dijkstra_from(graph, current_node)
        out: list[tuple[int, float, NodeID, Wall]] = []

        for nid in graph.node_ids():
            if nid not in dist_from:
                continue
            vw = graph.view_of(nid)
            vis = vw.visible
            if not vis:
                continue

            nbr_map = graph.neighbors(nid)
            visits = int(node_visits.get(nid, 0)) if node_visits is not None else 0
            d_cost = dist_from[nid]
            # Local-horizon & online macro-state gating (tier 0/1 local ports stay unrestricted)
            if nid != current_node:
                if max_remote_cost is not None and d_cost > max_remote_cost:
                    continue
                if skip_tentative_remote and len(nbr_map) <= 1 and visits <= 1:
                    continue
                if min_macro_dwell > 0 and node_dwell is not None and len(vis) >= 3:
                    if node_dwell.get(nid, 0) < min_macro_dwell and visits < 2:
                        continue

            nbr_walls: set[Wall] = set()
            nbr_vis_sets: set[frozenset[str]] = set()
            for v, einfo in nbr_map.items():
                nbr_vis_sets.add(graph.view_of(v).visible)
                for w in einfo.walls:
                    nbr_walls.add(w.canonical())

            inv_pen = 1.0 if (prev_node is not None and first_hop.get(nid) == prev_node) else 0.0
            if nbr_map:
                sat_1hop = (sat_cache.get(nid, 0.0) + sum(sat_cache.get(v, 0.0) for v in nbr_map)) / float(1 + len(nbr_map))
            else:
                sat_1hop = sat_cache.get(nid, 0.0)
            v_pen = 0.85 * math.log1p(visits)
            s_pen = 1.6 * sat_1hop
            low_bonus = 1.8 if visits <= 2 else 0.0
            wf_bonus = 2.5 if (d_cost <= 3.5 and visits <= 3) else 0.0

            # 1. Adjacent-transposition relation ports (O(k) realizable walls) for |vis| >= 2
            if len(vis) >= 2:
                for kind in (LEFT_OF, IN_FRONT_OF):
                    for a, b in adjacent_pairs_for_order(vis, vw.relations, kind):
                        w = make_wall(kind, a, b)
                        if w in nbr_walls or (nid, w) in blocked:
                            continue
                        if Relation(kind, a, b) in vw.relations:
                            unseen = (kind, b, a) not in seen_rel_dirs
                        else:
                            unseen = (kind, a, b) not in seen_rel_dirs
                        bonus = 1.0 if unseen else 0.0
                        if nid == current_node:
                            wdir = _estimate_wall_body_dir(vis_obs, vw, w)
                            fwd_align = wdir[0] if wdir is not None else 0.0
                            score = -fwd_align - 2.0 * bonus
                            out.append((1, score, nid, w))
                        else:
                            score = d_cost + 1.2 * inv_pen + v_pen + s_pen - 2.5 * bonus - low_bonus - wf_bonus
                            out.append((2, score, nid, w))

            # 2. Visibility-exit ports for ALL |vis| >= 1 nodes (exact target set vis - {oid} or Top-K swap)
            for oid in sorted(vis):
                w = make_wall("visibility", oid)
                if (nid, w) in blocked:
                    continue
                if (vis - {oid}) in nbr_vis_sets or any(
                    len(nv) == len(vis) and oid not in nv and len(vis - nv) == 1 for nv in nbr_vis_sets
                ):
                    continue
                if nid == current_node:
                    det = vis_obs.get(oid) if vis_obs is not None else None
                    is_rot_exit = (
                        det is not None
                        and min(det.margin_left, det.margin_right) <= min(det.margin_far, det.margin_near) + 0.35
                    )
                    if is_rot_exit:
                        out.append((0, min(det.margin_left, det.margin_right), nid, w))
                    else:
                        out.append((1, 0.25, nid, w))
                else:
                    # Equal footing with remote relation ports so vis edges never starve
                    out.append((2, d_cost + 1.2 * inv_pen + v_pen + s_pen - low_bonus - wf_bonus + 0.15, nid, w))

        out.sort(key=lambda t: (t[0], t[1], t[2], t[3].kind, t[3].a, t[3].b))
        return out

    def explore(self, agent: Any) -> ExplorationReport:
        i0 = len(agent.trace) - 1
        c0 = agent.collision_count
        v0 = len(agent.violations)
        r_sensor = self.range_sensor if self.range_sensor is not None else getattr(agent, "range_sensor", None)

        img_ctrl = EgocentricImageController(
            sensor_config=self.sensor_config,
            kinematics=self.kinematics,
            range_sensor=r_sensor,
            sensor=agent.sensor,
            v_max=self.v_max,
            omega_max=self.omega_max,
            robot_radius=self.robot_radius,
            safety_margin=self.safety_margin,
        )
        navigator = SymbolicNavigator(
            agent,
            img_ctrl,
            geometry=None,
            dt=self.dt,
            max_edge_steps=260,
            max_attempts=40,
            abort_on_oscillation=(self.kinematics == "holonomic"),
        )

        stations = 0
        spatial_legs = 0
        legs_since_cut = 0
        orb_sign = 1
        seen_objs: set[str] = set()
        station_obs: dict[str, tuple[float, float]] = {}
        port_states: dict[tuple[NodeID, Wall], _PortState] = {}
        prev_node: Optional[NodeID] = None
        consec_nav_fails = 0
        is_noisy = bool(getattr(getattr(agent, "sensor", None), "is_noisy", False))

        # Purely topological visitation, dwell-time & sweep gating (zero odometry usage!)
        node_visits: dict[NodeID, int] = {}
        node_dwell_steps: dict[NodeID, int] = {}
        swept_nodes: set[NodeID] = set()
        steps_since_sweep = 0
        last_trace_idx = max(0, len(agent.trace) - 1)
        if agent.trace:
            n_init = agent.trace[-1].node
            node_visits[n_init] = 1
            node_dwell_steps[n_init] = 1
            last_trace_idx = len(agent.trace)

        port_attempts = 0
        no_progress_attempts = 0
        last_node_disc_step = 0
        recent_edge_steps: deque[int] = deque()
        prev_edges_seen = agent.graph.num_edges
        prev_nodes_seen = agent.graph.num_nodes

        def _sync_visits() -> None:
            nonlocal last_trace_idx, steps_since_sweep
            tr = agent.trace
            n_tr = len(tr)
            if last_trace_idx >= n_tr:
                return
            steps_since_sweep += n_tr - last_trace_idx
            prev_nid = tr[last_trace_idx - 1].node if last_trace_idx > 0 else None
            for i in range(last_trace_idx, n_tr):
                nid = tr[i].node
                node_dwell_steps[nid] = node_dwell_steps.get(nid, 0) + 1
                if nid != prev_nid:
                    node_visits[nid] = node_visits.get(nid, 0) + 1
                    prev_nid = nid
            last_trace_idx = n_tr

        def _update_progress_window(cur_steps: int) -> None:
            nonlocal last_node_disc_step, prev_edges_seen, prev_nodes_seen
            nn = agent.graph.num_nodes
            ne = agent.graph.num_edges
            if nn > prev_nodes_seen:
                last_node_disc_step = cur_steps
                prev_nodes_seen = nn
            if ne > prev_edges_seen:
                for _ in range(ne - prev_edges_seen):
                    recent_edge_steps.append(cur_steps)
                prev_edges_seen = ne
            cutoff = cur_steps - 10000
            while recent_edge_steps and recent_edge_steps[0] < cutoff:
                recent_edge_steps.popleft()

        def _count_rel_nodes() -> int:
            return sum(1 for nid in agent.graph.node_ids() if len(agent.graph.view_of(nid).visible) >= 2)

        def _has_unclosed_vis_exit(nid: NodeID) -> bool:
            vw = agent.graph.view_of(nid)
            if not vw.visible:
                return False
            nbr_vis_sets = {agent.graph.view_of(v).visible for v in agent.graph.neighbors(nid)}
            return any((vw.visible - {oid}) not in nbr_vis_sets for oid in vw.visible)

        def _do_sweep(label: str, n_steps: int = 56) -> None:
            nonlocal stations, station_obs, steps_since_sweep
            start_nid = agent.current_node
            station_obs = _local_station_sweep(agent, n_steps=n_steps)
            stations += 1
            seen_objs.update(station_obs.keys())
            swept_nodes.add(start_nid)
            _sync_visits()
            steps_since_sweep = 0
            self._emit_reasoning(
                "sweep_360",
                f"{label}: {len(seen_objs)} oggetti visti, {agent.graph.num_nodes} nodi",
                station=stations,
                nodes=agent.graph.num_nodes,
                edges=agent.graph.num_edges,
            )

        def _do_vision_leg(reason: str) -> bool:
            nonlocal spatial_legs, legs_since_cut, orb_sign, prev_node
            if spatial_legs >= self.max_open_space_hops:
                return False
            has_multi = _count_rel_nodes() > 0
            prefer_cut = (legs_since_cut >= 1 and len(station_obs) >= 2)
            ang, dist, orb_sign = _choose_vision_leg_wrap(
                station_obs, orb_sign, prefer_cut, has_multi, spatial_legs
            )
            prev_node = agent.current_node
            self._emit_reasoning(
                "open_space",
                f"{reason} (len={dist:.2f}m, θ={math.degrees(ang):.0f}°)",
                hop=spatial_legs + 1,
                nodes=agent.graph.num_nodes,
                edges=agent.graph.num_edges,
            )
            agent.rotate(ang)
            moved = agent.translate(dist)
            _sync_visits()
            spatial_legs += 1
            legs_since_cut = 0 if prefer_cut else (legs_since_cut + 1)
            if abs(moved) < 0.30:
                orb_sign = -orb_sign
            if abs(moved) < 0.12:
                # Blocked by a room wall: rebound away so one wall hit never ends exploration
                agent.rotate(orb_sign * math.radians(105.0))
                moved2 = agent.translate(min(1.6, dist))
                _sync_visits()
                return abs(moved2) >= 0.12
            return True

        def _choose_vision_leg_wrap(
            obs: dict[str, tuple[float, float]],
            sgn: int,
            prefer_cut: bool,
            has_multi: bool,
            em_idx: int,
        ) -> tuple[float, float, int]:
            return self._choose_vision_leg(obs, sgn, prefer_cut, has_multi, em_idx)

        def _blocked_set() -> set[tuple[NodeID, Wall]]:
            n_edges = agent.graph.num_edges
            return {
                key
                for key, st in port_states.items()
                if not st.is_eligible(port_attempts, n_edges)
            }

        # ---------------- Single Unified Trajectory-Aware Vision-Driven Loop ----------------
        _do_sweep("Sweep 360° iniziale", n_steps=60)

        while (len(agent.trace) - 1) - i0 < self.max_total_steps:
            _sync_visits()

            cur_steps = (len(agent.trace) - 1) - i0
            _update_progress_window(cur_steps)
            n_nodes_now = agent.graph.num_nodes
            n_edges_now = agent.graph.num_edges
            max_ports = (
                self.max_iterations
                if self.max_iterations is not None
                else max(180, 6 * n_nodes_now + 120)
            )
            plateau_limit = max(45, n_nodes_now + 20)
            min_spatial_legs = max(4, 2 * max(2, len(seen_objs)) + 1)
            eff_max_hops = max(self.max_open_space_hops, 6 * len(seen_objs)) if len(seen_objs) >= 4 else self.max_open_space_hops
            max_spatial_cap = min(eff_max_hops, max(min_spatial_legs, 3 * max(2, len(seen_objs)) + 2))
            if port_attempts >= max_ports:
                break
            # Diminishing-returns early exit on dense graphs (avoids burning 80k+ steps on micro-edges)
            if (
                n_nodes_now >= 40
                and spatial_legs >= min_spatial_legs
                and (cur_steps - last_node_disc_step) >= 22000
                and len(recent_edge_steps) < 3
            ):
                break
            if no_progress_attempts >= plateau_limit:
                if spatial_legs < max_spatial_cap and _do_vision_leg("Riposizionamento visivo (sblocco plateau)"):
                    no_progress_attempts = 0
                    _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                    continue
                break

            # Purely topological 360° sweep gate + local horizon / macro-dwell gating on dense graphs (>=32 nodes)
            eff_horizon = self.remote_horizon_cost if n_nodes_now >= 32 else None
            eff_min_dwell = self.min_macro_dwell if n_nodes_now >= 32 else 0
            cur_rel_nodes = _count_rel_nodes()
            cur_nid = agent.current_node
            blocked = _blocked_set()
            cands = self.adjacent_open_ports(
                agent.graph,
                cur_nid,
                blocked,
                prev_node=prev_node,
                vis_obs=getattr(agent, "last_visual", None),
                node_visits=node_visits,
                skip_tentative_remote=is_noisy,
                node_dwell=node_dwell_steps,
                min_macro_dwell=eff_min_dwell,
                max_remote_cost=eff_horizon,
            )

            if (
                node_visits.get(cur_nid, 0) <= 2
                and cur_nid not in swept_nodes
                and steps_since_sweep >= 400
                and _has_unclosed_vis_exit(cur_nid)
            ):
                _do_sweep("Sweep 360° nodo inesplorato", n_steps=48)
                continue

            # Ensure we have seen a multi-object configuration when objects are nearby
            if cur_rel_nodes == 0 and spatial_legs < max_spatial_cap:
                if _do_vision_leg("Avvicinamento visivo al cluster"):
                    _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                    continue

            # Never treat ports in temporary cooldown as permanently exhausted!
            if not cands:
                # Under local-horizon cap, shift to a fresh macro-region before falling back to long remote treks
                if eff_horizon is not None and spatial_legs < max_spatial_cap:
                    if _do_vision_leg("Riposizionamento visivo (nuova regione locale)"):
                        _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                        continue
                hard_blocked = {
                    key
                    for key, st in port_states.items()
                    if st.nav_fails >= 2 or st.push_fails >= (3 if st.last_tier <= 1 else 2)
                }
                retry_cands = self.adjacent_open_ports(
                    agent.graph,
                    cur_nid,
                    hard_blocked,
                    prev_node=prev_node,
                    vis_obs=getattr(agent, "last_visual", None),
                    node_visits=node_visits,
                    skip_tentative_remote=is_noisy,
                    node_dwell=node_dwell_steps,
                    min_macro_dwell=eff_min_dwell,
                    max_remote_cost=(1.5 * eff_horizon if (eff_horizon is not None and n_nodes_now >= 40) else None),
                )
                if retry_cands:
                    cands = retry_cands
                else:
                    if spatial_legs < max_spatial_cap and _do_vision_leg("Riposizionamento visivo (copertura)"):
                        _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                        continue
                    break
            elif spatial_legs < min_spatial_legs and (
                (cands[0][0] >= 2 and (spatial_legs == 0 or port_attempts % 12 == 0))
                or (len(seen_objs) >= 4 and port_attempts > 0 and port_attempts % 25 == 0)
            ):
                if _do_vision_leg("Cross-cut / orbita visiva tra oggetti"):
                    _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                    continue

            tier, _score, target_u, wall = cands[0]
            port_attempts += 1
            pkey = (target_u, wall)
            pst = port_states.setdefault(pkey, _PortState())
            pst.last_tier = int(tier)
            u_let = agent.graph.node_letter(target_u)
            self._emit_reasoning(
                "open_port",
                f"Porta adiacente {u_let}: {wall.kind}({wall.a}{',' + wall.b if wall.b else ''}) [tier={tier}]",
                node=target_u,
                letter=u_let,
                tier=tier,
                nodes=n_nodes_now,
                edges=n_edges_now,
            )

            if agent.current_node != target_u:
                prev_node = agent.current_node
                navigator.max_attempts = (
                    12
                    if (eff_horizon is not None and self.kinematics == "holonomic")
                    else (16 if eff_horizon is not None else max(35, min(90, 2 * n_nodes_now + 15)))
                )
                nav_res = navigator.go(target_u)
                _sync_visits()
                if not nav_res.success or agent.current_node != target_u:
                    pst.nav_fails += 1
                    pst.edges_at_fail = agent.graph.num_edges
                    pst.cooldown_until = port_attempts + 6
                    consec_nav_fails += 1
                    if agent.graph.num_nodes > n_nodes_now or agent.graph.num_edges > n_edges_now:
                        no_progress_attempts = 0
                    else:
                        no_progress_attempts += 1
                    if self.kinematics == "holonomic" and consec_nav_fails >= 3 and spatial_legs < max_spatial_cap:
                        consec_nav_fails = 0
                        if _do_vision_leg("Cambio regione (nav bloccata)"):
                            _do_sweep("Sweep 360° nuova stazione", n_steps=48)
                    continue
                consec_nav_fails = 0

            # Push directly across the open wall in image space
            img_ctrl.is_stalled = False
            img_ctrl.reset_navigation()
            push_budget = max(self.max_push_steps, 180) if self.kinematics == "diff_drive" else self.max_push_steps
            last_push_cmd: Optional[VelocityCmd] = None
            push_col = False
            for _step in range(push_budget):
                if agent.current_node != target_u:
                    prev_node = target_u
                    break
                cmd = img_ctrl.compute_wall_push(
                    getattr(agent, "last_visual", None),
                    agent.current_view,
                    wall,
                    self.dt,
                )
                last_push_cmd = cmd
                hit, col = agent.step_control(
                    cmd,
                    self.dt,
                    potential=img_ctrl.last_potential,
                    min_clearance=img_ctrl.last_min_clearance,
                )
                if col:
                    push_col = True
                if col or hit or agent.current_node != target_u:
                    if agent.current_node != target_u:
                        prev_node = target_u
                    break
            if (
                is_noisy
                and wall.is_relation
                and (not push_col)
                and agent.current_node != target_u
                and last_push_cmd is not None
            ):
                landed_push = agent.current_node
                raw_s = VelocityCmd(0.35 * last_push_cmd.vx, 0.35 * last_push_cmd.vy, 0.35 * last_push_cmd.omega)
                for _st in range(3):
                    s_cmd = img_ctrl._apply_lidar_cbf(raw_s, self.dt)
                    _sh, s_col = agent.step_control(
                        s_cmd,
                        self.dt,
                        potential=img_ctrl.last_potential,
                        min_clearance=img_ctrl.last_min_clearance,
                    )
                    if s_col or agent.current_node != landed_push:
                        break
            _sync_visits()

            if not _port_is_closed(agent.graph, target_u, wall):
                pst.push_fails += 1
                pst.edges_at_fail = agent.graph.num_edges
                pst.cooldown_until = port_attempts + 4

            if agent.graph.num_nodes > n_nodes_now or agent.graph.num_edges > n_edges_now:
                no_progress_attempts = 0
            else:
                no_progress_attempts += 1

        # Topological tentative -> confirmed pruning under noisy perception:
        # remove degree<=1, >=3-object spur nodes visited only once and never confirmed.
        if is_noisy and hasattr(agent.graph, "remove_node"):
            to_prune = [
                nid
                for nid in list(agent.graph.node_ids())
                if nid != agent.current_node
                and len(agent.graph.view_of(nid).visible) >= 3
                and len(agent.graph.neighbors(nid)) <= 1
                and node_visits.get(nid, 0) <= 1
            ]
            for nid in to_prune:
                agent.graph.remove_node(nid)

        # Recompute remaining unseen adjacent orientations
        rem_cands = self.adjacent_open_ports(agent.graph, agent.current_node, set())
        seen_rel_dirs: set[tuple[str, str, str]] = set()
        for nid in agent.graph.node_ids():
            for r in agent.graph.view_of(nid).relations:
                seen_rel_dirs.add((r.kind, r.a, r.b))
        remaining_unseen = 0
        for _t, _sc, nid, w in rem_cands:
            if not w.is_relation:
                continue
            vw = agent.graph.view_of(nid)
            opp = (w.kind, w.b, w.a) if Relation(w.kind, w.a, w.b) in vw.relations else (w.kind, w.a, w.b)
            if opp not in seen_rel_dirs:
                remaining_unseen += 1

        self._emit_reasoning(
            "done",
            f"EgocentricFrontier completato: {agent.graph.num_nodes} nodi, {agent.graph.num_edges} archi, {agent.collision_count - c0} col.",
            nodes=agent.graph.num_nodes,
            edges=agent.graph.num_edges,
        )
        return ExplorationReport(
            explorer_name="egocentric_frontier",
            nodes_discovered=agent.graph.num_nodes,
            edges_discovered=agent.graph.num_edges,
            stations_visited=stations,
            steps=(len(agent.trace) - 1) - i0,
            collisions=agent.collision_count - c0,
            invariance_violations=len(agent.violations) - v0,
            order_type_gaps_remaining=remaining_unseen,
            estimated_landmarks={},
        )
