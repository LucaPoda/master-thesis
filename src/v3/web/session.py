"""Thread-safe live simulation session manager for Semantic States v3 web visualizer."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from v3.agent import SemanticAgent
from v3.config import load_v3_config
from v3.gt_graph import GTStateGraph, compare_state_graphs
from v3.planner import SymbolicNavigator
from v3.replay import ReplayRecorder
from v3.runtime import (
    RunSpec,
    SharedGTCache,
    build_controller,
    build_env,
    build_explorer,
    build_gt_for_env,
    get_shared_gt_cache,
    make_point_occlusion_fn,
    serialize_edge,
    serialize_graph,
    serialize_node,
    serialize_obstacles,
    serialize_world,
)
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import Event, NodeID, Pose2D
from v3.web.geometry_inspector import (
    compute_all_walls_overlay,
    compute_edge_boundary,
    compute_gradient_field,
    compute_node_area,
)
from v3.web.protocol import (
    PROTOCOL_VERSION,
    make_graph_update,
    make_gt_stats,
    make_reasoning_event,
    make_status_update,
    make_tick,
    make_world_init,
)

_MAX_TRAJ_POINTS = 25000
_MAX_REASONING_LOG = 200
_MAX_NODE_SAMPLE_POSES = 80
_MAX_EDGE_CROSSINGS = 40
_AREA_CACHE_SIZE = 128

Broadcaster = Callable[[dict[str, Any]], None]


class _StopSimulation(Exception):
    """Internal control-flow exception raised when the user stops/restarts a run."""


@dataclass
class SimConfig:
    backend: str = "2d"  # "2d" | "panda3d"
    scenario: str = "2obj"  # legacy alias ("2obj" | "3obj" | "Nobj")
    n_objects: int = 2  # 2..10 for Sim 2D; 2..3 for Panda3D
    layout: str = "default"  # "default" | "random" | "touching_cluster"
    seed: int = 0
    explorer: str = "active_frontier"  # "active_frontier" | "orbit_port" | "unexplored_port" | "nbv_set_cover" | "sweep_probe" | "oracle_upper_bound"
    controller: str = "clf_cbf"  # "clf_cbf" | "funnel"
    kinematics: str = "holonomic"  # "holonomic" | "diff_drive"
    occlusion_3d: bool = False
    speed: float = 6.0  # 0 or >= 60 means Max (no artificial sleep)
    save_replay: bool = False
    replay_label: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimConfig":
        backend = str(data.get("backend", "2d"))
        if backend not in ("2d", "panda3d"):
            raise ValueError(f"Unsupported backend: {backend}")
        raw_sc = str(data.get("scenario", "2obj"))
        if "n_objects" in data and data["n_objects"] is not None:
            n_obj = int(data["n_objects"])
        elif raw_sc == "3obj":
            n_obj = 3
        elif raw_sc == "2obj":
            n_obj = 2
        else:
            n_obj = 2
        if not (2 <= n_obj <= 10):
            raise ValueError(f"n_objects must be in [2, 10], got {n_obj}")
        if backend == "panda3d" and n_obj > 3:
            n_obj = 3
        layout = str(data.get("layout", "default"))
        if layout not in ("default", "random", "touching_cluster"):
            layout = "default"
        explorer = str(data.get("explorer", "active_frontier"))
        if explorer not in (
            "active_frontier",
            "orbit_port",
            "unexplored_port",
            "nbv_set_cover",
            "sweep_probe",
            "oracle_upper_bound",
        ):
            raise ValueError(f"Unsupported explorer: {explorer}")
        controller = str(data.get("controller", "clf_cbf"))
        if controller not in ("clf_cbf", "funnel"):
            raise ValueError(f"Unsupported controller: {controller}")
        kinematics = str(data.get("kinematics", "holonomic"))
        if kinematics not in ("holonomic", "diff_drive"):
            raise ValueError(f"Unsupported kinematics: {kinematics}")
        return cls(
            backend=backend,
            scenario=f"{n_obj}obj",
            n_objects=n_obj,
            layout=layout,
            seed=int(data.get("seed", 0)),
            explorer=explorer,
            controller=controller,
            kinematics=kinematics,
            occlusion_3d=bool(data.get("occlusion_3d", False)),
            speed=float(data.get("speed", 6.0)),
            save_replay=bool(data.get("save_replay", False)),
            replay_label=str(data.get("replay_label", "") or ""),
        )


class SimulationSessionManager:
    """Manages one active exploration/navigation session and streams ROS-ready JSON events."""

    def __init__(
        self,
        broadcaster: Optional[Broadcaster] = None,
        runs_dir: Optional[str | Path] = None,
    ) -> None:
        self._broadcaster: Optional[Broadcaster] = broadcaster
        self._runs_dir: Optional[Path] = Path(runs_dir) if runs_dir is not None else None
        self._recorder: Optional[ReplayRecorder] = None
        self._saved_replay_run_id: Optional[str] = None
        self._replay_nav_idx = 0
        self._replay_summary: dict[str, Any] = {}
        self._replay_seen_nodes: set[int] = set()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None

        self._stop_flag = False
        self._paused = False
        self._step_budget = 0
        self._speed = 6.0

        self._run_id = 0
        self._status = "idle"  # "idle" | "running" | "paused" | "done" | "error"
        self._mode = "explore"  # "explore" | "nav"
        self._config = SimConfig()
        self._env = None
        self._sensor: Optional[OracleQualitativeSensor] = None
        self._agent: Optional[SemanticAgent] = None
        self._square_box_clearance = False
        self._gt: Optional[GTStateGraph] = None
        self._gt_ghost: Optional[dict[str, Any]] = None
        self._gt_cache: SharedGTCache = get_shared_gt_cache()
        self._area_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

        self._node_meta: dict[int, dict[str, Any]] = {}
        self._edge_crossings: dict[str, list[dict[str, Any]]] = {}
        self._trajectory: list[dict[str, Any]] = []
        self._traj_pending: list[dict[str, Any]] = []
        self._reasoning_log: deque[dict[str, Any]] = deque(maxlen=_MAX_REASONING_LOG)
        self._est_pos: dict[str, list[float]] = {}
        self._frontier_candidates: list[list[float]] = []
        self._planned_path: list[int] = []
        self._dijkstra_costs: dict[str, float] = {}
        self._edge_weights: dict[str, float] = {}
        self._active_nav_edge: Optional[list[int]] = None
        self._controller_phase = ""
        self._potential_history: deque[dict[str, Any]] = deque(maxlen=600)
        self._current_phase = "idle"
        self._last_potential: Optional[float] = None
        self._last_clearance: Optional[float] = None
        self._last_emit_ts = 0.0
        self._last_gt_cmp: Optional[dict[str, Any]] = None
        self._error_message = ""
        self._last_node_seen: Optional[int] = None

    def set_broadcaster(self, broadcaster: Optional[Broadcaster]) -> None:
        with self._lock:
            self._broadcaster = broadcaster

    def _broadcast(self, msg: dict[str, Any]) -> None:
        with self._lock:
            cb = self._broadcaster
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    # ------------------------------------------------------------------ GT graph helper

    def _get_or_build_gt(self, cfg: SimConfig, env, start_pose: Pose2D, sq_box: bool) -> tuple[GTStateGraph, dict[str, Any]]:
        spec = RunSpec(
            backend=cfg.backend,
            n_objects=cfg.n_objects,
            layout=cfg.layout,
            seed=cfg.seed,
            kinematics=cfg.kinematics,
            occlusion_3d=bool(cfg.occlusion_3d and cfg.backend == "panda3d"),
        )
        return build_gt_for_env(env, start_pose, spec, square_box_clearance=sq_box, gt_cache=self._gt_cache)

    # ------------------------------------------------------------------ metadata helpers

    def _record_node_pose(self, nid: NodeID, pose: Pose2D, step: int) -> None:
        p_arr = [round(float(pose.x), 4), round(float(pose.y), 4), round(float(pose.theta), 4)]
        meta = self._node_meta.get(int(nid))
        if meta is None:
            self._node_meta[int(nid)] = {
                "discovery_pose": p_arr,
                "discovery_step": int(step),
                "visit_count": 1,
                "poses_sample": [p_arr],
            }
            return
        if self._last_node_seen != int(nid):
            meta["visit_count"] = int(meta["visit_count"]) + 1
        samples = meta["poses_sample"]
        if len(samples) < _MAX_NODE_SAMPLE_POSES:
            last = samples[-1]
            if math.hypot(p_arr[0] - last[0], p_arr[1] - last[1]) > 0.25 or abs(p_arr[2] - last[2]) > 0.45:
                samples.append(p_arr)

    def _append_trajectory_point(self, rec: dict[str, Any]) -> None:
        pt = {
            "x": round(float(rec["pose"][0]), 4),
            "y": round(float(rec["pose"][1]), 4),
            "theta": round(float(rec["pose"][2]), 4),
            "node": int(rec["node"]),
            "phase": self._mode,
            "kind": str(rec["kind"]),
            "collided": bool(rec["collided"]),
        }
        self._trajectory.append(pt)
        self._traj_pending.append(pt)
        if len(self._trajectory) > _MAX_TRAJ_POINTS:
            # Keep every 2nd older point while preserving the most recent tail
            head = self._trajectory[:-2000:2]
            self._trajectory = head + self._trajectory[-2000:]

    def _edge_key(self, u: int, v: int) -> str:
        lo, hi = (u, v) if u < v else (v, u)
        return f"{lo}-{hi}"

    def _update_gt_comparison(self) -> Optional[dict[str, Any]]:
        if self._gt is None or self._agent is None:
            return None
        cmp = compare_state_graphs(self._gt.graph, self._agent.graph, gt_meta=self._gt)
        d = cmp.to_dict()
        # Keep payload concise for live streaming
        self._last_gt_cmp = {
            "gt_nodes": d["gt_nodes"],
            "recon_nodes": d["recon_nodes"],
            "gt_edges": d["gt_edges"],
            "recon_edges": d["recon_edges"],
            "gt_vis_edges": d["gt_vis_edges"],
            "recon_vis_edges": d["recon_vis_edges"],
            "gt_rel_edges": d["gt_rel_edges"],
            "recon_rel_edges": d["recon_rel_edges"],
            "node_f1": round(d["node_f1"], 4),
            "edge_f1": round(d["edge_f1"], 4),
            "vis_edge_f1": round(d["vis_edge_f1"], 4),
            "rel_edge_f1": round(d["rel_edge_f1"], 4),
            "node_precision": round(d["node_precision"], 4),
            "node_recall": round(d["node_recall"], 4),
            "edge_precision": round(d["edge_precision"], 4),
            "edge_recall": round(d["edge_recall"], 4),
            "weighted_node_area_recall": round(d["weighted_node_area_recall"], 4),
            "weighted_node_volume_recall": round(d["weighted_node_volume_recall"], 4),
            "weighted_node_f1": round(d["weighted_node_f1"], 4),
            "weighted_edge_recall": round(d["weighted_edge_recall"], 4),
            "weighted_vis_edge_recall": round(d["weighted_vis_edge_recall"], 4),
            "weighted_rel_edge_recall": round(d["weighted_rel_edge_recall"], 4),
            "weighted_edge_f1": round(d["weighted_edge_f1"], 4),
            "missing_nodes_volume_share": round(d["missing_nodes_volume_share"], 4),
            "missing_nodes_area_share": round(d["missing_nodes_area_share"], 4),
            "missing_edges_measure_share": round(d["missing_edges_measure_share"], 4),
            "theoretical_nodes": int(self._gt.theoretical_view_count),
            "unreachable_nodes": int(self._gt.unreachable_view_count),
            "gt_method": str(self._gt.method),
        }
        return self._last_gt_cmp

    # ------------------------------------------------------------------ worker callbacks

    def _on_agent_step(self, rec: dict[str, Any]) -> None:
        flush_msg: Optional[dict[str, Any]] = None
        sleep_s = 0.0
        with self._cond:
            if self._stop_flag:
                raise _StopSimulation()

            while self._paused and self._step_budget <= 0 and not self._stop_flag:
                self._cond.wait(timeout=0.1)
            if self._stop_flag:
                raise _StopSimulation()
            if self._paused and self._step_budget > 0:
                self._step_budget -= 1

            nid = int(rec["node"])
            pose = Pose2D(float(rec["pose"][0]), float(rec["pose"][1]), float(rec["pose"][2]))
            self._record_node_pose(nid, pose, int(rec["step"]))
            self._last_node_seen = nid
            self._append_trajectory_point(rec)
            self._last_potential = rec.get("potential")
            self._last_clearance = rec.get("min_clearance")
            if self._mode == "nav" and self._last_potential is not None:
                self._potential_history.append(
                    {
                        "step": int(rec["step"]),
                        "potential": round(float(self._last_potential), 4),
                        "phase": self._controller_phase or "align",
                        "node": nid,
                    }
                )
            if self._recorder is not None and self._recorder._active_subtask is not None:
                self._recorder.record_frame(
                    step=int(rec["step"]),
                    pose=rec["pose"],
                    current_node=nid,
                    current_letter=str(rec["letter"]),
                    visible=rec["visible"],
                    phase=self._current_phase,
                    collided=bool(rec["collided"]),
                    potential=self._last_potential,
                    min_clearance=self._last_clearance,
                    controller_phase=self._controller_phase,
                    planned_path=self._planned_path if self._mode == "nav" else None,
                    est_pos=self._est_pos or None,
                    frontier_candidates=self._frontier_candidates or None,
                )

            now = time.monotonic()
            force_flush = self._paused or (self._speed > 0.0 and self._speed <= 2.0) or bool(rec["collided"])
            if force_flush or (now - self._last_emit_ts) >= 0.035:
                self._last_emit_ts = now
                delta = self._traj_pending
                self._traj_pending = []
                flush_msg = make_tick(
                    run_id=self._run_id,
                    step=int(rec["step"]),
                    pose=rec["pose"],
                    current_node=nid,
                    current_letter=str(rec["letter"]),
                    visible=rec["visible"],
                    phase=self._current_phase,
                    potential=self._last_potential,
                    min_clearance=self._last_clearance,
                    collisions=self._agent.collision_count if self._agent is not None else 0,
                    trajectory_delta=delta,
                    est_pos=self._est_pos,
                    frontier_candidates=self._frontier_candidates,
                    planned_path=self._planned_path,
                )

            if not self._paused and 0.0 < self._speed < 60.0:
                sleep_s = 0.04 / max(self._speed, 0.25)

        if flush_msg is not None:
            self._broadcast(flush_msg)
        if sleep_s > 0.0:
            time.sleep(min(sleep_s, 0.25))

    def _on_agent_event(self, evt: Event, old_pose: Pose2D, new_pose: Pose2D) -> None:
        graph_msg: Optional[dict[str, Any]] = None
        with self._lock:
            if self._agent is None:
                return
            ek = self._edge_key(int(evt.src), int(evt.dst))
            cr_list = self._edge_crossings.setdefault(ek, [])
            cr_entry: Optional[dict[str, Any]] = None
            if len(cr_list) < _MAX_EDGE_CROSSINGS:
                cr_entry = {
                    "from": int(evt.src),
                    "to": int(evt.dst),
                    "from_letter": self._agent.graph.node_letter(evt.src),
                    "to_letter": self._agent.graph.node_letter(evt.dst),
                    "pose": [round(new_pose.x, 4), round(new_pose.y, 4), round(new_pose.theta, 4)],
                    "prev_pose": [round(old_pose.x, 4), round(old_pose.y, 4), round(old_pose.theta, 4)],
                    "kind": str(evt.kind),
                    "sign": int(evt.sign),
                    "step": int(evt.trace_index),
                    "wall": [evt.wall.kind, evt.wall.a, evt.wall.b],
                }
                cr_list.append(cr_entry)
            self._record_node_pose(evt.dst, new_pose, evt.trace_index)
            gt_cmp = self._update_gt_comparison()
            g_dict = serialize_graph(self._agent.graph)
            if self._recorder is not None and self._recorder._active_subtask is not None:
                self._recorder.record_transition(
                    step=int(evt.trace_index),
                    src=int(evt.src),
                    dst=int(evt.dst),
                    src_letter=self._agent.graph.node_letter(evt.src),
                    dst_letter=self._agent.graph.node_letter(evt.dst),
                    kind=str(evt.kind),
                    wall=[evt.wall.kind, evt.wall.a, evt.wall.b],
                    pose=[new_pose.x, new_pose.y, new_pose.theta],
                )
                dst_i = int(evt.dst)
                node_d = None
                if dst_i not in self._replay_seen_nodes:
                    self._replay_seen_nodes.add(dst_i)
                    node_d = serialize_node(self._agent.graph, dst_i)
                meta_d = dict(self._node_meta[dst_i]) if dst_i in self._node_meta else None
                self._recorder.record_graph_delta(
                    step=int(evt.trace_index),
                    node=node_d,
                    edge=serialize_edge(self._agent.graph, evt.src, evt.dst),
                    node_id=dst_i if meta_d is not None else None,
                    node_meta=meta_d,
                    edge_key=ek if cr_entry is not None else None,
                    crossing=cr_entry,
                )
            graph_msg = make_graph_update(
                run_id=self._run_id,
                graph=g_dict,
                node_meta=self._node_meta,
                edge_crossings=self._edge_crossings,
                gt_comparison=gt_cmp,
            )
        if graph_msg is not None:
            self._broadcast(graph_msg)

    def _on_reasoning(self, payload: dict[str, Any]) -> None:
        phase = str(payload.get("phase", "info"))
        message = str(payload.get("message", ""))
        details = {k: v for k, v in payload.items() if k not in ("phase", "message")}
        with self._lock:
            self._current_phase = phase
            if "est_pos" in details and isinstance(details["est_pos"], dict):
                self._est_pos = {
                    str(k): [float(v[0]), float(v[1])] for k, v in details["est_pos"].items()
                }
            if phase == "frontier" and "top_candidates" in details:
                self._frontier_candidates = list(details["top_candidates"])
            elif phase in ("done", "missing_wall", "nav_plan", "nav_done"):
                self._frontier_candidates = []
            if phase in ("nav_plan", "nav_edge") and "planned" in details:
                self._planned_path = [int(n) for n in details["planned"]]
            elif phase in ("nav_done", "done"):
                self._planned_path = []
                self._active_nav_edge = None
                self._controller_phase = ""
            if "cost_to_go" in details and isinstance(details["cost_to_go"], dict):
                self._dijkstra_costs = {str(k): float(v) for k, v in details["cost_to_go"].items()}
            if "edge_weights" in details and isinstance(details["edge_weights"], dict):
                self._edge_weights = {str(k): float(v) for k, v in details["edge_weights"].items()}
            if phase == "nav_edge" and "u" in details and "v" in details:
                self._active_nav_edge = [int(details["u"]), int(details["v"])]
            if "controller_phase" in details:
                self._controller_phase = str(details["controller_phase"])

            step = len(self._agent.trace) - 1 if self._agent is not None else 0
            entry = {
                "ts": time.time(),
                "step": step,
                "phase": phase,
                "message": message,
                "details": details,
            }
            self._reasoning_log.append(entry)
            if self._recorder is not None and self._recorder._active_subtask is not None:
                self._recorder.record_reasoning(step=step, phase=phase, message=message, details=details)
            msg = make_reasoning_event(self._run_id, step, phase, message, details)
        self._broadcast(msg)

    def _flush_final_tick(self) -> None:
        msg: Optional[dict[str, Any]] = None
        graph_msg: Optional[dict[str, Any]] = None
        with self._lock:
            if self._agent is None or self._env is None:
                return
            pose = self._env.get_pose()
            delta = self._traj_pending
            self._traj_pending = []
            msg = make_tick(
                run_id=self._run_id,
                step=max(0, len(self._agent.trace) - 1),
                pose=[pose.x, pose.y, pose.theta],
                current_node=int(self._agent.current_node),
                current_letter=self._agent.graph.node_letter(self._agent.current_node),
                visible=sorted(self._agent.current_view.visible),
                phase=self._current_phase,
                potential=self._last_potential,
                min_clearance=self._last_clearance,
                collisions=self._agent.collision_count,
                trajectory_delta=delta,
                est_pos=self._est_pos,
                frontier_candidates=self._frontier_candidates,
                planned_path=self._planned_path,
            )
            gt_cmp = self._update_gt_comparison()
            graph_msg = make_graph_update(
                run_id=self._run_id,
                graph=serialize_graph(self._agent.graph),
                node_meta=self._node_meta,
                edge_crossings=self._edge_crossings,
                gt_comparison=gt_cmp,
            )
        if msg is not None:
            self._broadcast(msg)
        if graph_msg is not None:
            self._broadcast(graph_msg)

    # ------------------------------------------------------------------ public control API

    def _join_worker(self) -> None:
        with self._cond:
            self._stop_flag = True
            self._paused = False
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=5.0)
        with self._lock:
            self._worker = None

    def _replay_checkpoint(self, step: int) -> dict[str, Any]:
        env = self._env
        agent = self._agent
        if env is None or agent is None:
            return {}
        pose = env.get_pose()
        return {
            "step": int(step),
            "pose": [round(pose.x, 4), round(pose.y, 4), round(pose.theta, 4)],
            "current_node": int(agent.current_node),
            "current_letter": agent.graph.node_letter(agent.current_node),
            "visible": sorted(agent.current_view.visible),
            "collisions": int(agent.collision_count),
            "graph": serialize_graph(agent.graph),
            "node_meta": {str(k): dict(v) for k, v in self._node_meta.items()},
            "edge_crossings": {str(k): list(v) for k, v in self._edge_crossings.items()},
            "est_pos": {str(k): [round(float(v[0]), 4), round(float(v[1]), 4)] for k, v in self._est_pos.items()},
        }

    def _close_recorder(self) -> None:
        with self._lock:
            rec = self._recorder
            self._recorder = None
        if rec is not None:
            try:
                rec.close()
            except Exception:
                pass

    def start_exploration(self, config_data: Mapping[str, Any]) -> dict[str, Any]:
        cfg = SimConfig.from_dict(config_data)
        self._join_worker()
        self._close_recorder()

        # Close previous env safely
        with self._lock:
            prev_env = self._env
            self._env = None
        if prev_env is not None:
            try:
                prev_env.close()
            except Exception:
                pass

        spec = RunSpec(
            backend=cfg.backend,
            n_objects=cfg.n_objects,
            layout=cfg.layout,
            seed=cfg.seed,
            explorer=cfg.explorer,
            controller=cfg.controller,
            kinematics=cfg.kinematics,
            occlusion_3d=bool(cfg.occlusion_3d and cfg.backend == "panda3d"),
            label=cfg.replay_label or f"live_{cfg.backend}_{cfg.n_objects}obj_{cfg.explorer}",
        )
        env, start_pose, sq_box = build_env(spec)
        sc = env.get_sensor_config()
        occ_3d = bool(cfg.occlusion_3d and cfg.backend == "panda3d")
        sensor = OracleQualitativeSensor(env, occlusion_3d=occ_3d)
        gt, gt_ghost = self._get_or_build_gt(cfg, env, start_pose, sq_box)

        with self._cond:
            self._run_id += 1
            run_id = self._run_id
            self._config = cfg
            self._speed = float(cfg.speed)
            self._stop_flag = False
            self._paused = False
            self._step_budget = 0
            self._status = "running"
            self._mode = "explore"
            self._current_phase = "starting"
            self._error_message = ""
            self._env = env
            self._sensor = sensor
            self._square_box_clearance = sq_box
            self._gt = gt
            self._gt_ghost = gt_ghost
            self._area_cache.clear()
            self._saved_replay_run_id = None
            self._replay_nav_idx = 0
            self._replay_summary = {}

            self._node_meta = {}
            self._edge_crossings = {}
            self._trajectory = []
            self._traj_pending = []
            self._reasoning_log.clear()
            self._est_pos = {}
            self._frontier_candidates = []
            self._planned_path = []
            self._dijkstra_costs = {}
            self._edge_weights = {}
            self._active_nav_edge = None
            self._controller_phase = ""
            self._potential_history.clear()
            self._last_potential = None
            self._last_clearance = None
            self._last_emit_ts = 0.0
            self._last_node_seen = None

            self._agent = SemanticAgent(
                env,
                sensor,
                on_step=self._on_agent_step,
                on_event=self._on_agent_event,
            )
            init_pose = env.get_pose()
            self._record_node_pose(self._agent.current_node, init_pose, 0)
            self._last_node_seen = int(self._agent.current_node)
            self._append_trajectory_point(
                {
                    "pose": [init_pose.x, init_pose.y, init_pose.theta],
                    "node": self._agent.current_node,
                    "kind": "start",
                    "collided": False,
                }
            )
            gt_cmp = self._update_gt_comparison()

            if cfg.save_replay:
                v3_cfg = load_v3_config()
                rdir = (
                    self._runs_dir
                    if self._runs_dir is not None
                    else (v3_cfg.root_dir / v3_cfg.benchmarks.runs_dir)
                )
                self._recorder = ReplayRecorder(
                    runs_dir=rdir,
                    spec=spec.to_dict(),
                    world=serialize_world(env, gt_ghost=gt_ghost),
                    label=spec.label,
                )
                self._saved_replay_run_id = self._recorder.run_id
                self._replay_seen_nodes = {int(n) for n in self._agent.graph.node_ids()}
                self._recorder.begin_subtask(
                    "explore",
                    "explore",
                    f"Esplorazione ({cfg.explorer})",
                    initial_checkpoint=self._replay_checkpoint(0),
                )

            bounds = env.get_room_bounds()
            world_msg = make_world_init(
                run_id=run_id,
                config=asdict(cfg),
                room_bounds=(
                    None
                    if bounds is None
                    else {
                        "min_x": bounds.min_x,
                        "max_x": bounds.max_x,
                        "min_y": bounds.min_y,
                        "max_y": bounds.max_y,
                    }
                ),
                obstacles=serialize_obstacles(env.get_obstacles()),
                objects=env.get_object_positions(),
                sensor_config={"r_min": sc.r_min, "r_max": sc.r_max, "alpha": sc.alpha},
                robot_radius=float(env.robot_radius),
                start_pose=[init_pose.x, init_pose.y, init_pose.theta],
                gt_ghost=gt_ghost,
            )
            graph_msg = make_graph_update(
                run_id=run_id,
                graph=serialize_graph(self._agent.graph),
                node_meta=self._node_meta,
                edge_crossings=self._edge_crossings,
                gt_comparison=gt_cmp,
            )
            status_msg = make_status_update(run_id, "running", "explore", False, self._speed, "Esplorazione avviata")

            explorer = build_explorer(
                cfg.explorer,
                sc,
                env,
                n_objects=cfg.n_objects,
                on_reasoning=self._on_reasoning,
            )

            def _run() -> None:
                try:
                    self._on_reasoning(
                        {
                            "phase": "start",
                            "message": f"Avvio {cfg.explorer} su {cfg.backend}/{cfg.scenario} (occlusion_3d={occ_3d})",
                        }
                    )
                    report = explorer.explore(self._agent)
                    self._flush_final_tick()
                    with self._cond:
                        self._status = "done"
                        self._current_phase = "done"
                        gt_final = self._update_gt_comparison()
                        if self._recorder is not None:
                            self._replay_summary = {
                                "nodes_discovered": int(report.nodes_discovered),
                                "edges_discovered": int(report.edges_discovered),
                                "explore_steps": int(report.steps),
                                "explore_collisions": int(report.collisions),
                                "total_collisions": int(self._agent.collision_count) if self._agent else 0,
                                "edge_f1": gt_final.get("edge_f1") if gt_final else None,
                                "node_f1": gt_final.get("node_f1") if gt_final else None,
                                "weighted_node_volume_recall": gt_final.get("weighted_node_volume_recall") if gt_final else None,
                                "weighted_edge_f1": gt_final.get("weighted_edge_f1") if gt_final else None,
                            }
                            self._recorder.end_subtask(
                                {
                                    "nodes": int(report.nodes_discovered),
                                    "edges": int(report.edges_discovered),
                                    "steps": int(report.steps),
                                    "collisions": int(report.collisions),
                                }
                            )
                            self._recorder.flush_manifest(
                                summary=self._replay_summary,
                                gt_comparison=gt_final,
                                final_graph=serialize_graph(self._agent.graph) if self._agent else None,
                                final_node_meta={str(k): dict(v) for k, v in self._node_meta.items()},
                                final_edge_crossings={str(k): list(v) for k, v in self._edge_crossings.items()},
                            )
                    self._broadcast(
                        make_status_update(
                            run_id,
                            "done",
                            "explore",
                            False,
                            self._speed,
                            f"Completato: {report.nodes_discovered} nodi, {report.edges_discovered} archi, {report.collisions} collisioni",
                        )
                    )
                    if gt_final is not None:
                        self._broadcast(make_gt_stats(run_id, gt_final))
                except _StopSimulation:
                    with self._cond:
                        self._status = "idle"
                        self._current_phase = "stopped"
                        if self._recorder is not None:
                            self._recorder.end_subtask({"stopped": True})
                            self._recorder.flush_manifest(
                                summary=self._replay_summary,
                                gt_comparison=self._last_gt_cmp,
                                final_graph=serialize_graph(self._agent.graph) if self._agent else None,
                                final_node_meta={str(k): dict(v) for k, v in self._node_meta.items()},
                                final_edge_crossings={str(k): list(v) for k, v in self._edge_crossings.items()},
                            )
                    self._flush_final_tick()
                    self._broadcast(make_status_update(run_id, "idle", "explore", False, self._speed, "Simulazione fermata"))
                except Exception as exc:
                    with self._cond:
                        self._status = "error"
                        self._current_phase = "error"
                        self._error_message = str(exc)
                    self._broadcast(make_status_update(run_id, "error", "explore", False, self._speed, f"Errore: {exc}"))

            self._worker = threading.Thread(target=_run, name=f"v3-sim-{run_id}", daemon=True)
            self._worker.start()

        self._broadcast(world_msg)
        self._broadcast(graph_msg)
        self._broadcast(status_msg)
        return {
            "ok": True,
            "run_id": run_id,
            "status": "running",
            "config": asdict(cfg),
            "saved_replay_run_id": self._saved_replay_run_id,
        }

    def navigate_to_node(
        self,
        target_node: int,
        controller: Optional[str] = None,
        kinematics: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._agent is None or self._env is None:
                raise ValueError("Avvia prima una simulazione di esplorazione.")
            if self._status == "running":
                raise ValueError("Attendi la fine o ferma la run corrente prima di navigare.")
            if target_node not in self._agent.graph.node_ids():
                raise ValueError(f"Nodo {target_node} non presente nel grafo.")

            ctrl_name = controller if controller in ("clf_cbf", "funnel") else self._config.controller
            kin_name = (
                "diff_drive"
                if (kinematics or self._config.kinematics) == "diff_drive"
                else "holonomic"
            )
            self._config.controller = ctrl_name
            self._config.kinematics = kin_name
            if hasattr(self._env, "_kinematics"):
                self._env._kinematics = kin_name

            sc = self._env.get_sensor_config()
            ctrl = build_controller(ctrl_name, kin_name, sc, robot_radius=float(self._env.robot_radius))
            nav = SymbolicNavigator(
                self._agent,
                ctrl,
                self._env,
                dt=0.05,
                max_edge_steps=350,
                on_reasoning=self._on_reasoning,
            )

            self._stop_flag = False
            self._paused = False
            self._step_budget = 0
            self._status = "running"
            self._mode = "nav"
            self._current_phase = "nav_plan"
            run_id = self._run_id
            src_node = int(self._agent.current_node)
            src_letter = self._agent.graph.node_letter(src_node)
            tgt_letter = self._agent.graph.node_letter(target_node)

            if self._recorder is not None:
                self._replay_nav_idx += 1
                self._replay_seen_nodes = {int(n) for n in self._agent.graph.node_ids()}
                nav_id = f"nav_{self._replay_nav_idx}"
                step_now = max(0, len(self._agent.trace) - 1)
                self._recorder.begin_subtask(
                    nav_id,
                    "nav",
                    f"Nav {src_letter} → {tgt_letter}",
                    initial_checkpoint=self._replay_checkpoint(step_now),
                    src_node=src_node,
                    dst_node=int(target_node),
                    src_letter=src_letter,
                    dst_letter=tgt_letter,
                )

            def _run_nav() -> None:
                try:
                    self._on_reasoning(
                        {
                            "phase": "nav_plan",
                            "message": f"Navigazione chiusa verso nodo {tgt_letter} (#{target_node}) con {ctrl_name}/{kin_name}",
                        }
                    )
                    res = nav.go(lambda cand, _v, tgt=int(target_node): cand == tgt)
                    self._flush_final_tick()
                    with self._cond:
                        self._status = "done"
                        self._current_phase = "nav_done"
                        self._planned_path = []
                        if self._recorder is not None:
                            gt_final = self._update_gt_comparison()
                            self._replay_summary["total_collisions"] = int(self._agent.collision_count) if self._agent else 0
                            self._recorder.end_subtask(
                                {
                                    "success": bool(res.success),
                                    "steps": int(res.steps),
                                    "collisions": int(res.collisions),
                                    "planned_path": [int(n) for n in getattr(res, "planned_path", ())],
                                }
                            )
                            self._recorder.flush_manifest(
                                summary=self._replay_summary,
                                gt_comparison=gt_final,
                                final_graph=serialize_graph(self._agent.graph) if self._agent else None,
                                final_node_meta={str(k): dict(v) for k, v in self._node_meta.items()},
                                final_edge_crossings={str(k): list(v) for k, v in self._edge_crossings.items()},
                            )
                    self._broadcast(
                        make_status_update(
                            run_id,
                            "done",
                            "nav",
                            False,
                            self._speed,
                            f"Navigazione verso {tgt_letter}: {'OK' if res.success else 'fallita'} ({res.steps} step, {res.collisions} col)",
                        )
                    )
                except _StopSimulation:
                    with self._cond:
                        self._status = "idle"
                        self._current_phase = "stopped"
                        self._planned_path = []
                        if self._recorder is not None:
                            self._recorder.end_subtask({"stopped": True})
                            self._recorder.flush_manifest(
                                summary=self._replay_summary,
                                gt_comparison=self._last_gt_cmp,
                                final_graph=serialize_graph(self._agent.graph) if self._agent else None,
                                final_node_meta={str(k): dict(v) for k, v in self._node_meta.items()},
                                final_edge_crossings={str(k): list(v) for k, v in self._edge_crossings.items()},
                            )
                    self._flush_final_tick()
                    self._broadcast(make_status_update(run_id, "idle", "nav", False, self._speed, "Navigazione fermata"))
                except Exception as exc:
                    with self._cond:
                        self._status = "error"
                        self._current_phase = "error"
                        self._error_message = str(exc)
                    self._broadcast(make_status_update(run_id, "error", "nav", False, self._speed, f"Errore nav: {exc}"))

            self._worker = threading.Thread(target=_run_nav, name=f"v3-nav-{run_id}", daemon=True)
            self._worker.start()

        self._broadcast(
            make_status_update(run_id, "running", "nav", False, self._speed, f"Navigazione verso {tgt_letter}...")
        )
        return {"ok": True, "run_id": run_id, "target_node": int(target_node), "target_letter": tgt_letter}

    def pause(self) -> dict[str, Any]:
        with self._cond:
            self._paused = True
            if self._status == "running":
                self._status = "paused"
            msg = make_status_update(self._run_id, self._status, self._mode, True, self._speed, "In pausa")
        self._broadcast(msg)
        return {"ok": True, "paused": True, "status": self._status}

    def resume(self) -> dict[str, Any]:
        with self._cond:
            self._paused = False
            if self._status == "paused":
                self._status = "running"
            self._cond.notify_all()
            msg = make_status_update(self._run_id, self._status, self._mode, False, self._speed, "In esecuzione")
        self._broadcast(msg)
        return {"ok": True, "paused": False, "status": self._status}

    def step_once(self, steps: int = 1) -> dict[str, Any]:
        n = max(1, min(int(steps), 500))
        with self._cond:
            self._paused = True
            self._step_budget += n
            self._cond.notify_all()
        return {"ok": True, "step_budget": n}

    def set_speed(self, speed: float) -> dict[str, Any]:
        with self._cond:
            self._speed = max(0.0, float(speed))
            msg = make_status_update(self._run_id, self._status, self._mode, self._paused, self._speed)
        self._broadcast(msg)
        return {"ok": True, "speed": self._speed}

    def stop(self) -> dict[str, Any]:
        self._join_worker()
        with self._cond:
            if self._status in ("running", "paused"):
                self._status = "idle"
            self._current_phase = "stopped"
            msg = make_status_update(self._run_id, self._status, self._mode, False, self._speed, "Fermato")
        self._broadcast(msg)
        return {"ok": True, "status": self._status}

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        """Wait for the active worker thread to finish (handy for deterministic tests)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                worker = self._worker
                st = self._status
            if worker is None or (not worker.is_alive() and st in ("idle", "done", "error")):
                return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------ inspection API

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self._run_id,
                "status": self._status,
                "mode": self._mode,
                "paused": self._paused,
                "speed": self._speed,
                "phase": self._current_phase,
                "config": asdict(self._config),
                "nodes": self._agent.graph.num_nodes if self._agent is not None else 0,
                "edges": self._agent.graph.num_edges if self._agent is not None else 0,
                "steps": max(0, len(self._agent.trace) - 1) if self._agent is not None else 0,
                "collisions": self._agent.collision_count if self._agent is not None else 0,
                "error": self._error_message,
                "saved_replay_run_id": self._saved_replay_run_id,
            }

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            env = self._env
            agent = self._agent
            if env is None or agent is None:
                return {
                    "protocol_version": PROTOCOL_VERSION,
                    "type": "snapshot",
                    "run_id": self._run_id,
                    "status": self._status,
                    "mode": self._mode,
                    "paused": self._paused,
                    "speed": self._speed,
                    "config": asdict(self._config),
                    "world": None,
                    "graph": {"nodes": [], "edges": []},
                    "node_meta": {},
                    "edge_crossings": {},
                    "trajectory": [],
                    "reasoning_log": list(self._reasoning_log),
                    "est_pos": {},
                    "frontier_candidates": [],
                    "planned_path": [],
                    "gt_comparison": None,
                }
            sc = env.get_sensor_config()
            bounds = env.get_room_bounds()
            pose = env.get_pose()
            return {
                "protocol_version": PROTOCOL_VERSION,
                "type": "snapshot",
                "run_id": self._run_id,
                "status": self._status,
                "mode": self._mode,
                "paused": self._paused,
                "speed": self._speed,
                "phase": self._current_phase,
                "config": asdict(self._config),
                "world": {
                    "room_bounds": (
                        None
                        if bounds is None
                        else {
                            "min_x": bounds.min_x,
                            "max_x": bounds.max_x,
                            "min_y": bounds.min_y,
                            "max_y": bounds.max_y,
                        }
                    ),
                    "obstacles": serialize_obstacles(env.get_obstacles()),
                    "objects": {k: [float(v[0]), float(v[1])] for k, v in env.get_object_positions().items()},
                    "sensor_config": {"r_min": sc.r_min, "r_max": sc.r_max, "alpha": sc.alpha},
                    "robot_radius": float(env.robot_radius),
                    "gt_ghost": self._gt_ghost,
                },
                "pose": [pose.x, pose.y, pose.theta],
                "current_node": int(agent.current_node),
                "current_letter": agent.graph.node_letter(agent.current_node),
                "visible": sorted(agent.current_view.visible),
                "step": max(0, len(agent.trace) - 1),
                "collisions": agent.collision_count,
                "potential": self._last_potential,
                "min_clearance": self._last_clearance,
                "graph": serialize_graph(agent.graph),
                "node_meta": {str(k): dict(v) for k, v in self._node_meta.items()},
                "edge_crossings": {str(k): list(v) for k, v in self._edge_crossings.items()},
                "trajectory": list(self._trajectory),
                "reasoning_log": list(self._reasoning_log),
                "est_pos": dict(self._est_pos),
                "frontier_candidates": list(self._frontier_candidates),
                "planned_path": list(self._planned_path),
                "dijkstra_costs": dict(self._dijkstra_costs),
                "edge_weights": dict(self._edge_weights),
                "active_nav_edge": list(self._active_nav_edge) if self._active_nav_edge else None,
                "controller_phase": self._controller_phase,
                "potential_history": list(self._potential_history),
                "gt_comparison": self._last_gt_cmp,
                "saved_replay_run_id": self._saved_replay_run_id,
            }

    def get_cell_area(
        self,
        node_id: int,
        theta_deg: Optional[float] = None,
        mode: str = "both",
    ) -> dict[str, Any]:
        with self._lock:
            if self._env is None or self._agent is None:
                raise ValueError("Nessuna simulazione attiva.")
            if node_id not in self._agent.graph.node_ids():
                raise ValueError(f"Nodo {node_id} inesistente.")
            view = self._agent.graph.view_of(node_id)
            meta = self._node_meta.get(int(node_id))
            if theta_deg is None:
                if meta and meta.get("discovery_pose"):
                    theta_deg = math.degrees(float(meta["discovery_pose"][2]))
                else:
                    theta_deg = 0.0
            mode_clean = mode if mode in ("slice", "s1_union", "both") else "both"
            cache_key = (self._run_id, int(node_id), round(float(theta_deg), 1), mode_clean)
            cached = self._area_cache.get(cache_key)
            if cached is not None:
                self._area_cache.move_to_end(cache_key)
                return cached

            objects = dict(self._env.get_object_positions())
            sc = self._env.get_sensor_config()
            obstacles = tuple(self._env.get_obstacles())
            bounds = self._env.get_room_bounds()
            robot_r = float(self._env.robot_radius)
            sq_box = self._square_box_clearance
            occ_3d = bool(self._config.occlusion_3d and self._config.backend == "panda3d")
            occ_fn = make_point_occlusion_fn(self._env, occ_3d)
            letter = self._agent.graph.node_letter(node_id)

        result = compute_node_area(
            view=view,
            object_positions=objects,
            sensor_config=sc,
            obstacles=obstacles,
            room_bounds=bounds,
            theta_deg=float(theta_deg),
            mode=mode_clean,
            nx=144,
            ny=144,
            n_theta=72,
            robot_radius=robot_r,
            square_box_clearance=sq_box,
            occlusion_fn=occ_fn,
        )
        result["node_id"] = int(node_id)
        result["letter"] = letter
        result["visible"] = sorted(view.visible)
        result["relations"] = sorted([r.kind, r.a, r.b] for r in view.relations)

        with self._lock:
            self._area_cache[cache_key] = result
            while len(self._area_cache) > _AREA_CACHE_SIZE:
                self._area_cache.popitem(last=False)
        return result

    def get_edge_wall(self, u: int, v: int) -> dict[str, Any]:
        with self._lock:
            if self._env is None or self._agent is None:
                raise ValueError("Nessuna simulazione attiva.")
            if u not in self._agent.graph.node_ids() or v not in self._agent.graph.node_ids():
                raise ValueError(f"Arco ({u}, {v}) invalido.")
            zu = self._agent.graph.view_of(u)
            zv = self._agent.graph.view_of(v)
            edge_info = self._agent.graph.edge(u, v)
            objects = dict(self._env.get_object_positions())
            sc = self._env.get_sensor_config()
            bounds = self._env.get_room_bounds()
            ek = self._edge_key(int(u), int(v))
            crossings = list(self._edge_crossings.get(ek, ()))
            u_letter = self._agent.graph.node_letter(u)
            v_letter = self._agent.graph.node_letter(v)

        res = compute_edge_boundary(
            u=u,
            v=v,
            zu=zu,
            zv=zv,
            edge_info=edge_info,
            object_positions=objects,
            sensor_config=sc,
            room_bounds=bounds,
            crossings=crossings,
        )
        res["u_letter"] = u_letter
        res["v_letter"] = v_letter
        return res

    def get_gradient_field(
        self,
        node_id: Optional[int] = None,
        target_node_id: Optional[int] = None,
        stage: str = "auto",
        theta_deg: Optional[float] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._env is None or self._agent is None:
                raise ValueError("Nessuna simulazione attiva.")
            u = int(node_id) if node_id is not None else int(self._agent.current_node)
            if u not in self._agent.graph.node_ids():
                raise ValueError(f"Nodo {u} inesistente.")
            zu = self._agent.graph.view_of(u)
            zv = None
            edge_walls: tuple = ()
            v_id = int(target_node_id) if target_node_id is not None else (
                self._active_nav_edge[1] if self._active_nav_edge and self._active_nav_edge[0] == u else None
            )
            if v_id is not None and v_id in self._agent.graph.node_ids() and v_id != u:
                zv = self._agent.graph.view_of(v_id)
                ei = self._agent.graph.edge(u, v_id)
                edge_walls = tuple(sorted(ei.walls)) if ei is not None else ()
            pose = self._env.get_pose()
            if theta_deg is None:
                meta = self._node_meta.get(u)
                if zv is None and meta and meta.get("discovery_pose"):
                    theta_deg = math.degrees(float(meta["discovery_pose"][2]))
                else:
                    theta_deg = math.degrees(pose.theta)
            env = self._env
            robot_r = float(env.robot_radius)
        return compute_gradient_field(
            geometry=env,
            src_view=zu,
            dst_view=zv,
            edge_walls=edge_walls,
            pose_hint=pose,
            theta_deg=float(theta_deg),
            stage=stage,
            grid_n=33,
            robot_radius=robot_r,
        )

    def get_walls_overlay(self, use_estimated: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._env is None or self._agent is None:
                raise ValueError("Nessuna simulazione attiva.")
            if use_estimated and self._est_pos:
                objects = {k: (float(v[0]), float(v[1])) for k, v in self._est_pos.items()}
            else:
                objects = dict(self._env.get_object_positions())
            sc = self._env.get_sensor_config()
            bounds = self._env.get_room_bounds()
            pose = self._env.get_pose()
        return compute_all_walls_overlay(objects, sc, bounds, pose)

    def close(self) -> None:
        self._join_worker()
        self._close_recorder()
        with self._lock:
            env = self._env
            self._env = None
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
