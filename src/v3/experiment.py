"""Unified headless ExperimentRunner for single runs, chained navigations, and multi-seed suites."""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from v3.agent import SemanticAgent
from v3.analytics import (
    BENCHMARK_MODES,
    build_discovery_curve_point,
    classify_version_tag,
    evaluate_gt_wall_residual,
    fit_empirical_walls,
)
from v3.config import V3Config, load_v3_config
from v3.gt_graph import compare_state_graphs
from v3.odometry import (
    LocalOdometry,
    transform_odom_to_world,
    transform_point_odom_to_world,
)
from v3.planner import DijkstraPlanner, SymbolicNavigator
from v3.range_sensor import serialize_range_scan
from v3.replay import ReplayRecorder, slugify_label
from v3.runtime import (
    RunSpec,
    build_controller,
    build_env,
    build_explorer,
    build_gt_for_env,
    build_perception_stack,
    serialize_edge,
    serialize_graph,
    serialize_node,
    serialize_world,
)
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import Event, NodeID, Pose2D, wrap_angle


def select_nav_tasks(
    graph: Any,
    start_node: NodeID,
    mode: str = "chained",
    k: int = 4,
    explicit_pairs: Sequence[tuple[str, str]] = (),
    seed: int = 0,
) -> list[tuple[NodeID, NodeID, str]]:
    """Select navigation subtasks [(src, dst, title), ...] after exploration."""
    nids = graph.node_ids()
    if len(nids) < 2 or mode == "none" or (mode != "explicit" and mode != "all_pairs" and k <= 0):
        return []

    letter_to_id = {graph.node_letter(nid): nid for nid in nids}

    def _resolve_ref(ref: str) -> Optional[NodeID]:
        if ref in letter_to_id:
            return letter_to_id[ref]
        try:
            i = int(ref)
            return i if i in nids else None
        except ValueError:
            return None

    if mode == "explicit":
        out: list[tuple[NodeID, NodeID, str]] = []
        for s_ref, d_ref in explicit_pairs:
            u = _resolve_ref(str(s_ref))
            v = _resolve_ref(str(d_ref))
            if u is None or v is None or u == v:
                continue
            out.append((u, v, f"Nav {graph.node_letter(u)} → {graph.node_letter(v)}"))
        return out

    if mode == "all_pairs":
        out = []
        cur = start_node
        for u in nids:
            for v in nids:
                if u == v:
                    continue
                out.append((u, v, f"Nav {graph.node_letter(u)} → {graph.node_letter(v)}"))
                cur = v
        _ = cur
        return out[: max(k, 1)] if k > 0 and len(nids) > 4 else out

    # Default: chained multi-hop navigation starting from current node
    planner = DijkstraPlanner(graph)
    tasks: list[tuple[NodeID, NodeID, str]] = []
    visited_goals: set[NodeID] = {start_node}
    cur = start_node
    for step_i in range(k):
        dist_map = planner.cost_to_go(lambda nid, _v, c=cur: nid == c)
        # Prefer unvisited nodes at topological distance >= 2 (interesting multi-hop paths!)
        cands = [n for n in nids if n != cur and n in dist_map]
        if not cands:
            break
        unvis = [n for n in cands if n not in visited_goals]
        pool = unvis if unvis else cands
        # Prefer well-confirmed nodes (purely metric-free traversal evidence!)
        confirmed = [
            n
            for n in pool
            if sum(int(getattr(info, "traversals", 0)) for info in graph.neighbors(n).values()) >= 3
        ]
        if confirmed:
            pool = confirmed
        # Deterministic diversity using seed & distance ranking
        pool.sort(key=lambda n: (dist_map[n], ((int(n) * 7 + seed * 3 + step_i) % 13)), reverse=True)
        # Pick top multi-hop target (alternate slightly by seed for variety)
        pick_idx = min(len(pool) - 1, (seed + step_i) % min(3, len(pool)))
        dst = pool[pick_idx]
        visited_goals.add(dst)
        tasks.append((cur, dst, f"Nav {graph.node_letter(cur)} → {graph.node_letter(dst)}"))
        cur = dst
    return tasks


def _edge_key(u: int, v: int) -> str:
    return f"{u}-{v}" if u < v else f"{v}-{u}"


def _snapshot_checkpoint(
    agent: SemanticAgent,
    env: Any,
    node_meta: Mapping[int, Mapping[str, Any]],
    edge_crossings: Mapping[str, Sequence[Mapping[str, Any]]],
    step: int,
    *,
    odom_pose_world: Optional[Sequence[float]] = None,
    drift_m: Optional[float] = None,
    semantic_wall_err_m: Optional[float] = None,
    max_drift_m: Optional[float] = None,
) -> dict[str, Any]:
    pose = env.get_pose()
    cp: dict[str, Any] = {
        "step": int(step),
        "pose": [round(pose.x, 4), round(pose.y, 4), round(pose.theta, 4)],
        "current_node": int(agent.current_node),
        "current_letter": agent.graph.node_letter(agent.current_node),
        "visible": sorted(agent.current_view.visible),
        "collisions": int(agent.collision_count),
        "graph": serialize_graph(agent.graph),
        "node_meta": {str(k): dict(v) for k, v in node_meta.items()},
        "edge_crossings": {str(k): list(v) for k, v in edge_crossings.items()},
    }
    if odom_pose_world is not None:
        cp["odom_pose_world"] = [round(float(x), 4) for x in odom_pose_world]
    if drift_m is not None:
        cp["drift_m"] = round(float(drift_m), 4)
    if max_drift_m is not None:
        cp["max_drift_m"] = round(float(max_drift_m), 4)
    if semantic_wall_err_m is not None:
        cp["semantic_wall_err_m"] = round(float(semantic_wall_err_m), 4)
    return cp


def _compute_stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0}
    s = sorted(float(v) for v in values)
    n = len(s)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return {
        "mean": round(statistics.mean(s), 4),
        "median": round(statistics.median(s), 4),
        "std": round(statistics.pstdev(s), 4) if n > 1 else 0.0,
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "iqr": round(q3 - q1, 4),
    }


class ExperimentRunner:
    """Runs one RunSpec or a full multi-seed suite and saves compressed Replay artifacts."""

    def __init__(
        self,
        runs_dir: Optional[str | Path] = None,
        cfg: Optional[V3Config] = None,
    ) -> None:
        self.cfg = load_v3_config() if cfg is None else cfg
        self.runs_dir = Path(runs_dir) if runs_dir is not None else (self.cfg.root_dir / self.cfg.benchmarks.runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_single(
        self,
        spec: RunSpec,
        *,
        save_replay: bool = True,
    ) -> dict[str, Any]:
        ns = spec.normalized()
        t_start = time.perf_counter()
        env, start_pose, sq_box = build_env(ns, self.cfg, headless=True, use_graphics=False)
        try:
            sc = env.get_sensor_config()
            dt = float(self.cfg.sensor.dt)
            gt, gt_ghost = build_gt_for_env(env, start_pose, ns, square_box_clearance=sq_box)
            sensor, resolver = build_perception_stack(env, ns, self.cfg)
            world_dict = serialize_world(env, gt_ghost=gt_ghost, start_pose=start_pose)

            use_local_pose = ns.pose_source == "odom"
            use_ego_image = ns.geometry_source == "egocentric_image"
            odom_prof = self.cfg.odometry.get_profile(ns.odom_profile)
            local_odom = LocalOdometry(odom_prof, seed=ns.seed) if use_local_pose else None
            range_sensor = (
                env.make_range_sensor(self.cfg.odometry.range_sensor, seed=ns.seed)
                if (use_local_pose or use_ego_image)
                else None
            )
            nav_geometry = None if use_ego_image else env

            recorder: Optional[ReplayRecorder] = None
            if save_replay:
                run_label = ns.label or f"{ns.backend}_{ns.n_objects}obj_{ns.explorer}_{ns.controller}_{ns.kinematics}_s{ns.seed}"
                if ns.attempt > 0:
                    run_label = f"{run_label}_a{ns.attempt}"
                recorder = ReplayRecorder(
                    runs_dir=self.runs_dir,
                    spec=ns.to_dict(),
                    world=world_dict,
                    label=run_label,
                    suite_id=ns.suite_id,
                )

            node_meta: dict[int, dict[str, Any]] = {}
            edge_crossings: dict[str, list[dict[str, Any]]] = {}
            latest_frontiers: list[list[float]] = []
            max_odom_drift_m = 0.0
            wall_err_ema: list[Optional[float]] = [None]
            wall_err_sum: list[float] = [0.0]
            wall_err_count: list[int] = [0]
            world_objs_tel = world_dict.get("objects") or {}
            sc_tel = world_dict.get("sensor_config") or {}
            step_counter = [0]
            active_phase = ["start"]
            active_ctrl: list[Any] = [None]
            active_planned: list[list[int]] = [[]]
            seen_nodes_in_subtask: set[int] = set()
            prev_world_pose: list[Pose2D] = [env.get_pose()]
            cbf_margin = float(self.cfg.odometry.range_sensor.cbf_activation_margin)
            discovery_curve: list[dict[str, int]] = []
            last_curve_sig: list[Optional[tuple[int, int, int]]] = [None]

            def _track_discovery_curve(step: int, force: bool = False) -> None:
                pt = build_discovery_curve_point(step, agent.graph)
                sig = (pt["nodes"], pt["vis_edges"], pt["rel_edges"])
                if force or sig != last_curve_sig[0]:
                    discovery_curve.append(pt)
                    last_curve_sig[0] = sig

            def _world_odom_and_drift() -> tuple[Optional[list[float]], Optional[float]]:
                nonlocal max_odom_drift_m
                if local_odom is None:
                    return None, None
                ow = transform_odom_to_world(start_pose, local_odom.get_pose())
                tw = env.get_pose()
                d_m = math.hypot(ow.x - tw.x, ow.y - tw.y)
                if d_m > max_odom_drift_m:
                    max_odom_drift_m = d_m
                return [ow.x, ow.y, ow.theta], d_m

            def record_node_pose(nid: NodeID, pose: Pose2D, step: int) -> None:
                pa = [round(float(pose.x), 4), round(float(pose.y), 4), round(float(pose.theta), 4)]
                m = node_meta.get(int(nid))
                if m is None:
                    node_meta[int(nid)] = {"discovery_pose": pa, "discovery_step": int(step), "visit_count": 1}
                else:
                    m["visit_count"] = int(m["visit_count"]) + 1

            def on_event(evt: Event, _old_pose: Pose2D, _new_pose: Pose2D) -> None:
                true_pose = env.get_pose()
                old_w = prev_world_pose[0]
                u_l = agent.graph.node_letter(evt.src)
                v_l = agent.graph.node_letter(evt.dst)
                ek = _edge_key(int(evt.src), int(evt.dst))
                w_arr = [evt.wall.kind, evt.wall.a, evt.wall.b]
                w_err = evaluate_gt_wall_residual(
                    [true_pose.x, true_pose.y, true_pose.theta],
                    w_arr,
                    world_objs_tel,
                    sc_tel,
                )
                if w_err is not None:
                    wall_err_sum[0] += float(w_err)
                    wall_err_count[0] += 1
                    wall_err_ema[0] = float(w_err) if wall_err_ema[0] is None else (0.35 * float(w_err) + 0.65 * wall_err_ema[0])
                cr = {
                    "from": int(evt.src),
                    "to": int(evt.dst),
                    "from_letter": u_l,
                    "to_letter": v_l,
                    "pose": [round(true_pose.x, 4), round(true_pose.y, 4), round(true_pose.theta, 4)],
                    "prev_pose": [round(old_w.x, 4), round(old_w.y, 4), round(old_w.theta, 4)],
                    "kind": str(evt.kind),
                    "sign": int(evt.sign),
                    "step": int(step_counter[0]),
                    "wall": w_arr,
                    "err_m": round(float(w_err), 4) if w_err is not None else None,
                }
                lst = edge_crossings.setdefault(ek, [])
                appended = False
                if len(lst) < 24:
                    lst.append(cr)
                    appended = True
                record_node_pose(evt.dst, true_pose, step_counter[0])
                if active_phase[0] == "explore":
                    _track_discovery_curve(step_counter[0])
                if recorder is not None:
                    recorder.record_transition(
                        step_counter[0],
                        int(evt.src),
                        int(evt.dst),
                        u_l,
                        v_l,
                        str(evt.kind),
                        [evt.wall.kind, evt.wall.a, evt.wall.b],
                        [true_pose.x, true_pose.y, true_pose.theta],
                    )
                    dst_i = int(evt.dst)
                    node_d = None
                    if dst_i not in seen_nodes_in_subtask:
                        seen_nodes_in_subtask.add(dst_i)
                        node_d = serialize_node(agent.graph, dst_i)
                    recorder.record_graph_delta(
                        step_counter[0],
                        node=node_d,
                        edge=serialize_edge(agent.graph, evt.src, evt.dst),
                        node_id=dst_i,
                        node_meta=dict(node_meta[dst_i]),
                        edge_key=ek if appended else None,
                        crossing=cr if appended else None,
                    )

            def on_reasoning(entry: dict[str, Any]) -> None:
                nonlocal latest_frontiers
                det = entry.get("details") or {}
                if det.get("frontier_candidates"):
                    if local_odom is not None:
                        latest_frontiers = [
                            [*transform_point_odom_to_world(start_pose, (float(c[0]), float(c[1]))), *c[2:]]
                            for c in det["frontier_candidates"]
                        ]
                    else:
                        latest_frontiers = list(det["frontier_candidates"])
                if recorder is not None:
                    recorder.record_reasoning(
                        step_counter[0],
                        str(entry.get("phase", "info")),
                        str(entry.get("message", "")),
                        det,
                    )

            def on_step(rec: dict[str, Any]) -> None:
                true_w = env.get_pose()
                prev_world_pose[0] = true_w
                if active_phase[0] == "start":
                    return
                step_counter[0] += 1
                if recorder is None:
                    return
                collided_b = bool(rec.get("collided", False))
                if not recorder.will_record_frame(
                    step_counter[0], [true_w.x, true_w.y, true_w.theta], rec["node"], collided=collided_b
                ):
                    return
                ctrl = active_ctrl[0]
                pot = rec.get("potential")
                if pot is None and ctrl is not None and math.isfinite(ctrl.last_potential):
                    pot = float(ctrl.last_potential)
                clr = rec.get("min_clearance")
                if clr is None and ctrl is not None and math.isfinite(ctrl.last_min_clearance):
                    clr = float(ctrl.last_min_clearance)
                cph = str(ctrl.last_phase) if ctrl is not None else ""
                odom_pw, drift_m = _world_odom_and_drift()
                scan_dict = (
                    serialize_range_scan(range_sensor.scan(), float(env.robot_radius), cbf_margin)
                    if range_sensor is not None
                    else None
                )
                vis_obs_now = getattr(sensor, "last_visual", None)
                recorder.record_frame(
                    step=step_counter[0],
                    pose=[true_w.x, true_w.y, true_w.theta],
                    current_node=rec["node"],
                    current_letter=rec["letter"],
                    visible=rec["visible"],
                    phase=active_phase[0],
                    collided=collided_b,
                    potential=pot,
                    min_clearance=clr,
                    controller_phase=cph,
                    planned_path=active_planned[0] if active_phase[0] == "nav" else None,
                    frontier_candidates=latest_frontiers if active_phase[0] == "explore" else None,
                    odom_pose_world=odom_pw,
                    drift_m=drift_m,
                    semantic_wall_err_m=wall_err_ema[0],
                    range_scan=scan_dict,
                    visual_obs=vis_obs_now.to_dict() if vis_obs_now is not None else None,
                )

            agent = SemanticAgent(
                env,
                sensor,
                resolver=resolver,
                on_event=on_event,
                on_step=on_step,
                pose_provider=local_odom,
                range_sensor=range_sensor,
            )
            record_node_pose(agent.current_node, env.get_pose(), 0)
            _track_discovery_curve(0, force=True)

            # -------------------------------------------------- Subtask 0: Exploration
            active_phase[0] = "explore"
            if recorder is not None:
                seen_nodes_in_subtask.clear()
                seen_nodes_in_subtask.update(int(n) for n in agent.graph.node_ids())
                odom_pw0, drift0 = _world_odom_and_drift()
                init_cp = _snapshot_checkpoint(
                    agent, env, node_meta, edge_crossings, 0,
                    odom_pose_world=odom_pw0,
                    drift_m=drift0,
                    semantic_wall_err_m=wall_err_ema[0],
                    max_drift_m=max_odom_drift_m if local_odom is not None else None,
                )
                recorder.begin_subtask(
                    subtask_id="explore",
                    kind="explore",
                    title=f"Esplorazione ({ns.explorer})",
                    initial_checkpoint=init_cp,
                    src_node=int(agent.current_node),
                    src_letter=agent.graph.node_letter(agent.current_node),
                )
                p0 = env.get_pose()
                scan0 = (
                    serialize_range_scan(range_sensor.scan(), float(env.robot_radius), cbf_margin)
                    if range_sensor is not None
                    else None
                )
                recorder.record_frame(
                    0, [p0.x, p0.y, p0.theta], int(agent.current_node),
                    agent.graph.node_letter(agent.current_node),
                    sorted(agent.current_view.visible), "explore",
                    odom_pose_world=odom_pw0,
                    drift_m=drift0,
                    semantic_wall_err_m=wall_err_ema[0],
                    range_scan=scan0,
                    force=True,
                )

            explorer = build_explorer(
                ns.explorer,
                sc,
                env,
                n_objects=ns.n_objects,
                kinematics=ns.kinematics,
                dt=dt,
                range_sensor=range_sensor,
                on_reasoning=on_reasoning,
            )
            exp_report = explorer.explore(agent)
            exp_steps = step_counter[0]
            _track_discovery_curve(exp_steps, force=True)
            exp_collisions = int(agent.collision_count)
            gt_cmp = compare_state_graphs(
                gt.graph,
                agent.graph,
                gt_meta=gt,
                min_cell_area_m2=self.cfg.scenarios.min_cell_area_m2,
                min_cell_volume_m2rad=self.cfg.scenarios.min_cell_volume_m2rad,
            )
            gt_cmp_dict = gt_cmp.to_dict()

            if recorder is not None:
                recorder.end_subtask(
                    {
                        "steps": exp_steps,
                        "collisions": exp_collisions,
                        "nodes_discovered": exp_report.nodes_discovered,
                        "edges_discovered": exp_report.edges_discovered,
                        "stations_visited": exp_report.stations_visited,
                        "node_f1": gt_cmp.node_f1,
                        "edge_f1": gt_cmp.edge_f1,
                        "weighted_node_volume_recall": gt_cmp.weighted_node_volume_recall,
                        "weighted_edge_recall": gt_cmp.weighted_edge_recall,
                    }
                )

            # -------------------------------------------------- Subtasks 1..K: Navigation
            nav_tasks = select_nav_tasks(
                agent.graph,
                agent.current_node,
                mode=ns.nav_mode,
                k=ns.nav_k,
                explicit_pairs=ns.nav_pairs,
                seed=ns.seed,
            )
            nav_results: list[dict[str, Any]] = []
            cc = self.cfg.controllers
            active_phase[0] = "nav"
            for idx, (u_nid, v_nid, title) in enumerate(nav_tasks, start=1):
                if agent.current_node != u_nid:
                    if ns.nav_mode == "chained":
                        # Never teleport physical robot in chained mode! Chain seamlessly from current_node.
                        u_nid = agent.current_node
                        if u_nid == v_nid:
                            continue
                        title = f"Nav {agent.graph.node_letter(u_nid)} → {agent.graph.node_letter(v_nid)}"
                    else:
                        # Explicit / all_pairs mode may teleport to witness pose of u_nid
                        dp = node_meta.get(int(u_nid), {}).get("discovery_pose")
                        if dp and len(dp) >= 3:
                            new_w = Pose2D(float(dp[0]), float(dp[1]), float(dp[2]))
                            env.set_pose(new_w)
                            if local_odom is not None:
                                dx_w = new_w.x - start_pose.x
                                dy_w = new_w.y - start_pose.y
                                c0 = math.cos(-start_pose.theta)
                                s0 = math.sin(-start_pose.theta)
                                local_odom.reset(
                                    Pose2D(
                                        c0 * dx_w - s0 * dy_w,
                                        s0 * dx_w + c0 * dy_w,
                                        wrap_angle(new_w.theta - start_pose.theta),
                                    )
                                )
                            prev_world_pose[0] = new_w
                            agent.sync_observation()
                ctrl = build_controller(
                    ns.controller,
                    ns.kinematics,
                    sc,
                    float(env.robot_radius),
                    self.cfg,
                    range_sensor=range_sensor,
                    geometry_source=ns.geometry_source,
                    sensor=sensor,
                )
                active_ctrl[0] = ctrl
                nav = SymbolicNavigator(
                    agent,
                    ctrl,
                    nav_geometry,
                    dt=dt,
                    max_edge_steps=cc.max_edge_steps,
                    max_attempts=cc.max_attempts,
                    rot_cost=cc.rot_cost,
                    trans_cost=cc.trans_cost,
                )
                planner = DijkstraPlanner(agent.graph, rot_cost=cc.rot_cost, trans_cost=cc.trans_cost)
                planned_preview = planner.plan(agent.current_node, lambda c, _v, t=v_nid: c == t) or []
                active_planned[0] = [int(n) for n in planned_preview]

                col_before = int(agent.collision_count)
                step_before = step_counter[0]
                if recorder is not None:
                    seen_nodes_in_subtask.clear()
                    seen_nodes_in_subtask.update(int(n) for n in agent.graph.node_ids())
                    odom_pwn, driftn = _world_odom_and_drift()
                    cp_nav = _snapshot_checkpoint(
                        agent, env, node_meta, edge_crossings, step_before,
                        odom_pose_world=odom_pwn,
                        drift_m=driftn,
                        semantic_wall_err_m=wall_err_ema[0],
                        max_drift_m=max_odom_drift_m if local_odom is not None else None,
                    )
                    recorder.begin_subtask(
                        subtask_id=f"nav_{idx}",
                        kind="nav",
                        title=title,
                        initial_checkpoint=cp_nav,
                        src_node=int(agent.current_node),
                        dst_node=int(v_nid),
                        src_letter=agent.graph.node_letter(agent.current_node),
                        dst_letter=agent.graph.node_letter(v_nid),
                    )
                    p_cur = env.get_pose()
                    scann = (
                        serialize_range_scan(range_sensor.scan(), float(env.robot_radius), cbf_margin)
                        if range_sensor is not None
                        else None
                    )
                    recorder.record_frame(
                        step_before, [p_cur.x, p_cur.y, p_cur.theta], int(agent.current_node),
                        agent.graph.node_letter(agent.current_node),
                        sorted(agent.current_view.visible), "nav",
                        planned_path=active_planned[0],
                        odom_pose_world=odom_pwn,
                        drift_m=driftn,
                        semantic_wall_err_m=wall_err_ema[0],
                        range_scan=scann,
                        force=True,
                    )

                res = nav.go(lambda cand, _v, tgt=v_nid: cand == tgt)
                nav_item = {
                    "id": f"nav_{idx}",
                    "title": title,
                    "src_node": int(u_nid),
                    "dst_node": int(v_nid),
                    "src_letter": agent.graph.node_letter(u_nid),
                    "dst_letter": agent.graph.node_letter(v_nid),
                    "success": bool(res.success),
                    "exactly_planned": bool(res.exactly_planned),
                    "steps": int(res.steps),
                    "collisions": int(agent.collision_count - col_before),
                    "planned": [int(n) for n in res.planned],
                    "visited": [int(n) for n in res.visited],
                }
                nav_results.append(nav_item)
                if recorder is not None:
                    recorder.end_subtask(nav_item)

            elapsed_s = round(time.perf_counter() - t_start, 3)
            nav_succ_rate = (
                sum(1 for r in nav_results if r["success"]) / len(nav_results) if nav_results else 1.0
            )
            nav_exact_rate = (
                sum(1 for r in nav_results if r["exactly_planned"]) / len(nav_results) if nav_results else 1.0
            )
            nav_steps_list = [r["steps"] for r in nav_results if r["success"]]

            odom_drift_m = 0.0
            odom_drift_rad = 0.0
            if local_odom is not None:
                odom_w = transform_odom_to_world(start_pose, local_odom.get_pose())
                true_w = env.get_pose()
                odom_drift_m = math.hypot(odom_w.x - true_w.x, odom_w.y - true_w.y)
                odom_drift_rad = abs(wrap_angle(odom_w.theta - true_w.theta))
            wall_err_mean_m = (
                round(wall_err_sum[0] / wall_err_count[0], 4)
                if wall_err_count[0] > 0
                else None
            )

            version_tag, _version_label = classify_version_tag(ns.to_dict())
            filt_diag = sensor.get_diagnostics() if hasattr(sensor, "get_diagnostics") else {}
            res_diag = resolver.last_belief_summary() if hasattr(resolver, "last_belief_summary") else {}
            summary = {
                "backend": ns.backend,
                "version_tag": version_tag,
                "n_objects": ns.n_objects,
                "layout": ns.layout,
                "seed": ns.seed,
                "attempt": ns.attempt,
                "explorer": ns.explorer,
                "controller": ns.controller,
                "kinematics": ns.kinematics,
                "occlusion_3d": ns.occlusion_3d,
                "pose_source": ns.pose_source,
                "geometry_source": ns.geometry_source,
                "odom_profile": ns.odom_profile,
                "noise_profile": ns.noise_profile,
                "filter_mode": ns.filter_mode,
                "max_visible_objects": ns.max_visible_objects,
                "rejected_r2r3_flips": int(filt_diag.get("rejected_r2r3_flips", 0)),
                "suppressed_splits": int(res_diag.get("suppressed_splits", 0)),
                "hmm_confidence": float(res_diag.get("confidence", 1.0)) if res_diag else None,
                "odom_drift_m": round(odom_drift_m, 4),
                "max_odom_drift_m": round(max(max_odom_drift_m, odom_drift_m), 4),
                "odom_drift_rad": round(odom_drift_rad, 4),
                "semantic_wall_err_mean_m": wall_err_mean_m,
                "explore_steps": exp_steps,
                "explore_collisions": exp_collisions,
                "total_steps": step_counter[0],
                "total_collisions": int(agent.collision_count),
                "invariance_violations": len(agent.violations),
                "nodes_discovered": int(agent.graph.num_nodes),
                "edges_discovered": int(agent.graph.num_edges),
                "gt_nodes": int(gt_cmp.gt_nodes),
                "gt_edges": int(gt_cmp.gt_edges),
                "gt_method": gt.method,
                "node_f1": float(gt_cmp.node_f1),
                "edge_f1": float(gt_cmp.edge_f1),
                "vis_edge_f1": float(gt_cmp.vis_edge_f1),
                "rel_edge_f1": float(gt_cmp.rel_edge_f1),
                "weighted_node_area_recall": float(gt_cmp.weighted_node_area_recall),
                "weighted_node_volume_recall": float(gt_cmp.weighted_node_volume_recall),
                "weighted_edge_recall": float(gt_cmp.weighted_edge_recall),
                "sig_min_area_m2": float(gt_cmp.sig_min_area_m2),
                "sig_min_volume_m2rad": float(gt_cmp.sig_min_volume_m2rad),
                "sig_gt_nodes": int(gt_cmp.sig_gt_nodes),
                "sig_nodes_found": int(gt_cmp.sig_nodes_found),
                "sig_node_recall": float(gt_cmp.sig_node_recall),
                "sig_node_f1": float(gt_cmp.sig_node_f1),
                "sig_gt_edges": int(gt_cmp.sig_gt_edges),
                "sig_edges_found": int(gt_cmp.sig_edges_found),
                "sig_edge_recall": float(gt_cmp.sig_edge_recall),
                "sig_edge_f1": float(gt_cmp.sig_edge_f1),
                "sig_vis_edge_recall": float(gt_cmp.sig_vis_edge_recall),
                "sig_rel_edge_recall": float(gt_cmp.sig_rel_edge_recall),
                "nav_tasks": len(nav_results),
                "nav_success_rate": round(nav_succ_rate, 4),
                "nav_exact_rate": round(nav_exact_rate, 4),
                "nav_median_steps": round(float(statistics.median(nav_steps_list)), 1) if nav_steps_list else 0.0,
                "elapsed_s": elapsed_s,
                "navigation": nav_results,
            }

            run_id = None
            if recorder is not None:
                final_true_w = env.get_pose()
                final_odom_pw, _ = _world_odom_and_drift()
                final_emp_walls = fit_empirical_walls(edge_crossings, world_objs_tel, sc_tel)
                manifest = recorder.finalize(
                    summary=summary,
                    gt_comparison=gt_cmp_dict,
                    final_graph=serialize_graph(agent.graph),
                    final_node_meta={str(k): dict(v) for k, v in node_meta.items()},
                    final_edge_crossings={str(k): list(v) for k, v in edge_crossings.items()},
                    discovery_curve=discovery_curve,
                    elapsed_s=elapsed_s,
                    version_tag=version_tag,
                    final_empirical_walls=final_emp_walls,
                    final_pose=[final_true_w.x, final_true_w.y, final_true_w.theta],
                    final_odom_pose_world=final_odom_pw,
                )
                run_id = manifest["run_id"]
                summary["run_id"] = run_id
                summary["label"] = manifest["label"]
                summary["timestamp"] = manifest["timestamp"]

            return summary
        finally:
            if "recorder" in locals() and recorder is not None:
                recorder.close()
            env.close()

    def run_suite(
        self,
        suite_name: str,
        *,
        label_override: Optional[str] = None,
        seeds_override: Optional[Sequence[int]] = None,
        attempts_override: Optional[int] = None,
        max_visible_objects_override: Optional[int] = None,
        save_replay: bool = True,
    ) -> dict[str, Any]:
        if suite_name not in self.cfg.benchmarks.suites:
            raise ValueError(f"Suite '{suite_name}' non definita in config/v3_benchmarks.yaml.")
        scfg = self.cfg.benchmarks.suites[suite_name]
        suite_label = label_override or str(scfg.get("label", f"suite_{suite_name}"))
        ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
        suite_id = f"{ts}__{slugify_label(suite_label)}"

        specs: list[RunSpec] = []
        attempts = int(attempts_override if attempts_override is not None else scfg.get("attempts", 1))
        base_backend = str(scfg.get("backend", "2d"))
        base_nav_mode = str(scfg.get("nav_mode", "chained"))
        base_nav_k = int(scfg.get("nav_k", 4))

        if "cases" in scfg:
            for case in scfg["cases"]:
                c_seeds = list(seeds_override) if seeds_override is not None else [int(s) for s in case.get("seeds", scfg.get("seeds", [0]))]
                c_modes = [str(m) for m in (case.get("modes") or scfg.get("modes") or ["v3.0_oracle"])]
                for mode_id in c_modes:
                    md = BENCHMARK_MODES.get(mode_id, BENCHMARK_MODES["v3.0_oracle"])
                    exp = str(case.get("explorer", scfg.get("explorer", "active_frontier")))
                    if exp == "oracle_upper_bound" and md["pose_source"] == "odom":
                        continue
                    for s in c_seeds:
                        for att in range(attempts):
                            ctrl = str(case.get("controller", scfg.get("controller", "clf_cbf")))
                            kin = str(case.get("kinematics", scfg.get("kinematics", "holonomic")))
                            n_obj = int(case.get("n_objects", 2))
                            layout = str(case.get("layout", scfg.get("layout", "default")))
                            occ = bool(case.get("occlusion_3d", False))
                            raw_k = max_visible_objects_override if max_visible_objects_override is not None else case.get("max_visible_objects", case.get("k_max", scfg.get("max_visible_objects", scfg.get("k_max"))))
                            k_val = int(raw_k) if (raw_k is not None and int(raw_k) > 0) else None
                            mode_suffix = f"_{mode_id}" if (len(c_modes) > 1 or mode_id != "v3.0_oracle") else ""
                            k_suffix = f"_k{k_val}" if k_val is not None else ""
                            r_lbl = f"{suite_label}_{n_obj}obj_{layout}_{exp}_{ctrl}_{kin}{mode_suffix}{k_suffix}{'_occ3d' if occ else ''}_s{s}"
                            specs.append(
                                RunSpec(
                                    backend=str(case.get("backend", base_backend)),
                                    n_objects=n_obj,
                                    layout=layout,
                                    seed=int(s),
                                    attempt=att,
                                    explorer=exp,
                                    controller=ctrl,
                                    kinematics=kin,
                                    occlusion_3d=occ,
                                    pose_source=md["pose_source"],
                                    geometry_source=md["geometry_source"],
                                    odom_profile=md["odom_profile"],
                                    noise_profile=md["noise_profile"],
                                    filter_mode=md["filter_mode"],
                                    max_visible_objects=k_val,
                                    nav_mode=str(case.get("nav_mode", base_nav_mode)),
                                    nav_k=int(case.get("nav_k", base_nav_k)),
                                    label=r_lbl,
                                    suite_id=suite_id,
                                )
                            )
        else:
            seeds = list(seeds_override) if seeds_override is not None else [int(s) for s in scfg.get("seeds", [0])]
            n_list = [int(n) for n in scfg.get("n_objects_list", [2])]
            explorers = [str(e) for e in scfg.get("explorers", [scfg.get("explorer", "active_frontier")])]
            modes = [str(m) for m in (scfg.get("modes") or ["v3.0_oracle"])]
            ctrl_cfgs = list(scfg.get("configs", [{"controller": scfg.get("controller", "clf_cbf"), "kinematics": scfg.get("kinematics", "holonomic")}]))
            layout = str(scfg.get("layout", "default"))
            for n_obj in n_list:
                for exp in explorers:
                    for mode_id in modes:
                        md = BENCHMARK_MODES.get(mode_id, BENCHMARK_MODES["v3.0_oracle"])
                        if exp == "oracle_upper_bound" and md["pose_source"] == "odom":
                            continue
                        for cc_d in ctrl_cfgs:
                            for s in seeds:
                                for att in range(attempts):
                                    ctrl = str(cc_d.get("controller", "clf_cbf"))
                                    kin = str(cc_d.get("kinematics", "holonomic"))
                                    raw_k = max_visible_objects_override if max_visible_objects_override is not None else scfg.get("max_visible_objects", scfg.get("k_max"))
                                    k_val = int(raw_k) if (raw_k is not None and int(raw_k) > 0) else None
                                    mode_suffix = f"_{mode_id}" if (len(modes) > 1 or mode_id != "v3.0_oracle") else ""
                                    k_suffix = f"_k{k_val}" if k_val is not None else ""
                                    r_lbl = f"{suite_label}_{n_obj}obj_{exp}_{ctrl}_{kin}{mode_suffix}{k_suffix}_s{s}"
                                    specs.append(
                                        RunSpec(
                                            backend=base_backend,
                                            n_objects=n_obj,
                                            layout=layout,
                                            seed=int(s),
                                            attempt=att,
                                            explorer=exp,
                                            controller=ctrl,
                                            kinematics=kin,
                                            occlusion_3d=False,
                                            pose_source=md["pose_source"],
                                            geometry_source=md["geometry_source"],
                                            odom_profile=md["odom_profile"],
                                            noise_profile=md["noise_profile"],
                                            filter_mode=md["filter_mode"],
                                            max_visible_objects=k_val,
                                            nav_mode=base_nav_mode,
                                            nav_k=base_nav_k,
                                            label=r_lbl,
                                            suite_id=suite_id,
                                        )
                                    )

        runs_summary: list[dict[str, Any]] = []
        for sp in specs:
            res = self.run_single(sp, save_replay=save_replay)
            runs_summary.append(res)

        agg = {
            "edge_f1": _compute_stats([r["edge_f1"] for r in runs_summary]),
            "node_f1": _compute_stats([r["node_f1"] for r in runs_summary]),
            "weighted_node_volume_recall": _compute_stats([r["weighted_node_volume_recall"] for r in runs_summary]),
            "weighted_edge_recall": _compute_stats([r["weighted_edge_recall"] for r in runs_summary]),
            "explore_steps": _compute_stats([r["explore_steps"] for r in runs_summary]),
            "total_collisions": _compute_stats([r["total_collisions"] for r in runs_summary]),
            "nav_success_rate": _compute_stats([r["nav_success_rate"] for r in runs_summary]),
            "nav_exact_rate": _compute_stats([r["nav_exact_rate"] for r in runs_summary]),
        }

        suite_manifest = {
            "suite_id": suite_id,
            "suite_name": suite_name,
            "suite_label": suite_label,
            "description": str(scfg.get("description", "")),
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "n_runs": len(runs_summary),
            "aggregates": agg,
            "runs": runs_summary,
        }
        suites_dir = self.runs_dir / "_suites"
        suites_dir.mkdir(parents=True, exist_ok=True)
        (suites_dir / f"{suite_id}.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
        return suite_manifest
