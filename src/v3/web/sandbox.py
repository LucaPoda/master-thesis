"""Isolated movement Sandbox backend operating on the complete exact GT StateGraph."""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any, Mapping, Optional

from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import load_v3_config
from v3.controllers import CLFCBFCellController, FaceTargetedFunnel
from v3.exact_gt import build_exact_arrangement_plan
from v3.graph import StateGraph
from v3.planner import DijkstraPlanner
from v3.replay import ReplayStore, rebuild_graph_from_dict, reconstruct_env_for_replay
from v3.runtime import (
    RunSpec,
    build_env,
    build_gt_for_env,
    deserialize_obstacles,
    get_shared_gt_cache,
    make_point_occlusion_fn,
    serialize_edge,
    serialize_graph,
    serialize_node,
    serialize_view_key,
    serialize_world,
)
from v3.se2_cells import SE2CellModel
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    NodeID,
    Pose2D,
    Relation,
    RoomBounds,
    VelocityCmd,
    View,
    Wall,
    wrap_angle,
)
from v3.analytics import fit_empirical_walls
from v3.walls import deduce_walls
from v3.web.geometry_inspector import (
    compute_all_walls_overlay,
    compute_edge_boundary,
    compute_gradient_field,
    compute_node_area,
    compute_theta_slice_partition,
)


class SandboxSession:
    """Interactive clean-room lab supporting exact GT scenarios and loaded Replay/Live runs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._backend = "2d"
        self._scenario = "2obj"
        self._n_objects = 2
        self._layout = "default"
        self._seed = 0
        self._occlusion_3d = False
        self._env = None
        self._start_pose: Pose2D = Pose2D(0.0, 0.0, 0.0)
        self._sensor: Optional[OracleQualitativeSensor] = None
        self._cell_model: Optional[SE2CellModel] = None
        self._sq_box = False

        self._source_mode: str = "procedural"  # "procedural" | "replay" | "live_transfer"
        self._source_label: str = ""
        self._source_run_id: Optional[str] = None
        self._gt_graph: Optional[StateGraph] = None
        self._compare_gt: bool = False
        self._empirical_walls: dict[str, Any] = {}

        self._graph: StateGraph = StateGraph()
        self._view_to_node: dict[View, NodeID] = {}
        self._current_view: View = View(frozenset(), frozenset())
        self._current_node: Optional[NodeID] = NodeID(0)
        self._gt_method: str = "exact"

        self._node_meta: dict[int, dict[str, Any]] = {}
        self._edge_crossings: dict[str, list[dict[str, Any]]] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=80)
        self._move_events: list[dict[str, Any]] = []
        self._step_counter = 0
        self._last_collided = False
        self._partition_cache: dict[tuple[float, bool, bool], dict[str, Any]] = {}
        self._last_sent_theta_key: Optional[tuple[float, bool]] = None

    def _active_object_positions(self) -> dict[str, tuple[float, float]]:
        if self._env is None:
            raise RuntimeError("Sandbox is not initialized.")
        return dict(self._env.get_object_positions())

    def _active_geometry(self) -> Any:
        if self._env is None:
            raise RuntimeError("Sandbox is not initialized.")
        return self._env

    def _edge_key(self, u: int, v: int) -> str:
        lo, hi = (u, v) if u < v else (v, u)
        return f"{lo}-{hi}"

    def _resolve_node(self, view: View) -> Optional[NodeID]:
        nid = self._view_to_node.get(view)
        if nid is not None:
            return nid
        if self._source_mode != "procedural":
            # In replay/live_transfer mode, keep robot's reconstructed graph unmodified!
            return None
        nid = self._graph.add_node(view)
        self._view_to_node[view] = nid
        return nid

    def _record_node_pose(self, nid: NodeID, pose: Pose2D, step: int, increment: bool = True) -> None:
        p = [round(float(pose.x), 4), round(float(pose.y), 4), round(float(pose.theta), 4)]
        meta = self._node_meta.get(int(nid))
        if meta is None:
            self._node_meta[int(nid)] = {
                "discovery_pose": p,
                "discovery_step": int(step),
                "visit_count": 1 if increment else 0,
            }
        elif increment:
            meta["visit_count"] = int(meta["visit_count"]) + 1

    def _compute_view_at(self, qx: float, qy: float, th: float) -> View:
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        objects = dict(self._env.get_object_positions())
        sc = self._env.get_sensor_config()
        occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
        ids = sorted(objects.keys())
        cos_a = math.cos(sc.alpha)
        ct, st = math.cos(th), math.sin(th)
        vis: list[str] = []
        for oid in ids:
            ox, oy = objects[oid]
            dx, dy = ox - qx, oy - qy
            rho = math.hypot(dx, dy)
            if not (sc.r_min <= rho <= sc.r_max):
                continue
            if sc.alpha < math.pi - 1e-6:
                if ((dx * ct + dy * st) / max(rho, 1e-12)) < cos_a - 1e-12:
                    continue
            if occ_fn is not None and occ_fn(qx, qy, oid):
                continue
            vis.append(oid)
        if len(vis) <= 1:
            return View(frozenset(vis), frozenset())
        rels: list[Relation] = []
        for i, a in enumerate(vis):
            pa = objects[a]
            da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
            for b in vis[i + 1 :]:
                pb = objects[b]
                db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
                cross = (pb[0] - pa[0]) * (qy - pa[1]) - (pb[1] - pa[1]) * (qx - pa[0])
                rels.append(Relation(LEFT_OF, a, b) if cross < 0.0 else Relation(LEFT_OF, b, a))
                rels.append(Relation(IN_FRONT_OF, a, b) if db2 > da2 else Relation(IN_FRONT_OF, b, a))
        return View(frozenset(vis), frozenset(rels))

    def _populate_witness_poses_exact(self, face_stations: list[Any]) -> None:
        """Assign an exact interior (x, y, theta) witness pose for each GT node."""
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        objects = dict(self._env.get_object_positions())
        sc = self._env.get_sensor_config()
        best_area: dict[int, float] = {}
        ids = sorted(objects.keys())

        for pt, f_area, _rot_views, views in face_stations:
            qx, qy = float(pt[0]), float(pt[1])
            # Filter candidate views not yet beaten by a larger face area
            needed = []
            for v in views:
                nid = self._view_to_node.get(v)
                if nid is not None and f_area > best_area.get(int(nid), -1.0):
                    needed.append(int(nid))
            if not needed:
                continue
            # Build exact critical angles at (qx, qy)
            in_range_objs: list[tuple[str, float]] = []
            crit: list[float] = [-math.pi, math.pi]
            for oid in ids:
                ox, oy = objects[oid]
                dx, dy = ox - qx, oy - qy
                rho = math.hypot(dx, dy)
                if sc.r_min <= rho <= sc.r_max:
                    phi = math.atan2(dy, dx)
                    in_range_objs.append((oid, phi))
                    if sc.alpha < math.pi - 1e-6:
                        crit.append(wrap_angle(phi - sc.alpha))
                        crit.append(wrap_angle(phi + sc.alpha))
            crit.sort()
            uniq_c = [crit[0]]
            for a in crit[1:]:
                if a - uniq_c[-1] > 1e-7:
                    uniq_c.append(a)
            if len(uniq_c) < 2:
                uniq_c = [-math.pi, math.pi]
            # Evaluate mid-angle of every angular interval
            best_span: dict[int, tuple[float, float]] = {}
            for k in range(len(uniq_c) - 1):
                a0, a1 = uniq_c[k], uniq_c[k + 1]
                span = a1 - a0
                if span <= 1e-6:
                    continue
                mid = 0.5 * (a0 + a1)
                vw = self._compute_view_at(qx, qy, mid)
                nid_obj = self._view_to_node.get(vw)
                if nid_obj is None:
                    continue
                ni = int(nid_obj)
                if f_area > best_area.get(ni, -1.0):
                    prev = best_span.get(ni)
                    if prev is None or span > prev[0]:
                        best_span[ni] = (span, mid)
            for ni, (_sp, mid_th) in best_span.items():
                best_area[ni] = f_area
                self._node_meta[ni] = {
                    "discovery_pose": [round(qx, 4), round(qy, 4), round(mid_th, 4)],
                    "discovery_step": 0,
                    "visit_count": 0,
                }

    def _record_transition(
        self,
        old_node: NodeID,
        old_view: View,
        old_pose: Pose2D,
        new_node: NodeID,
        new_view: View,
        new_pose: Pose2D,
        kind: str,
    ) -> dict[str, Any]:
        self._step_counter += 1
        ded = deduce_walls(old_view, new_view, kind, sign=0)
        wall = ded.walls[0] if ded.walls else Wall(kind="visibility", a="", b="")
        ek = self._edge_key(int(old_node), int(new_node))
        cr = {
            "from": int(old_node),
            "to": int(new_node),
            "from_letter": self._graph.node_letter(old_node),
            "to_letter": self._graph.node_letter(new_node),
            "pose": [round(new_pose.x, 4), round(new_pose.y, 4), round(new_pose.theta, 4)],
            "prev_pose": [round(old_pose.x, 4), round(old_pose.y, 4), round(old_pose.theta, 4)],
            "kind": str(kind),
            "sign": 0,
            "step": int(self._step_counter),
            "wall": [wall.kind, wall.a, wall.b],
        }
        lst = self._edge_crossings.setdefault(ek, [])
        if len(lst) < 30:
            lst.append(cr)
        self._record_node_pose(new_node, new_pose, self._step_counter, increment=True)
        self._move_events.append(cr)
        self._recent_events.append(cr)
        return cr

    def _infer_motion_kind(self, old_pose: Pose2D, new_pose: Pose2D) -> str:
        d_xy = math.hypot(new_pose.x - old_pose.x, new_pose.y - old_pose.y)
        d_th = abs(wrap_angle(new_pose.theta - old_pose.theta))
        if d_th > 1e-4 and d_xy < 1e-3:
            return "rot"
        return "trans"

    def _observe_and_log(self, old_pose: Pose2D, new_pose: Pose2D, kind: Optional[str] = None) -> Optional[dict[str, Any]]:
        if not (self._env is not None and self._sensor is not None):
            raise RuntimeError("Sandbox is not initialized.")
        new_view = self._sensor.observe(self._env)
        if new_view == self._current_view:
            return None
        old_view = self._current_view
        old_node = self._current_node
        new_node = self._resolve_node(new_view)
        self._current_view = new_view
        self._current_node = new_node
        if new_node is None or old_node is None or new_node == old_node:
            return None
        eff_kind = kind if kind is not None else self._infer_motion_kind(old_pose, new_pose)
        return self._record_transition(old_node, old_view, old_pose, new_node, new_view, new_pose, eff_kind)

    def _compute_gt_graph_for_env(self, env: Any, start_pose: Pose2D, sq_box: bool) -> tuple[StateGraph, str]:
        sc = env.get_sensor_config()
        objects = dict(env.get_object_positions())
        obstacles = tuple(env.get_obstacles())
        bounds_obj = env.get_room_bounds()
        gt_bounds = (
            None
            if bounds_obj is None
            else (bounds_obj.min_x, bounds_obj.max_x, bounds_obj.min_y, bounds_obj.max_y)
        )
        robot_r = float(env.robot_radius)
        if not self._occlusion_3d:
            plan = build_exact_arrangement_plan(
                objects=objects,
                sensor_config=sc,
                start_pose=start_pose,
                bounds=gt_bounds,
                obstacles=obstacles,
                robot_radius=robot_r,
                square_box_clearance=sq_box,
            )
            return plan.gt.graph, "exact"
        spec = RunSpec(
            backend=self._backend,
            n_objects=len(objects),
            layout=self._layout,
            seed=self._seed,
            kinematics="holonomic",
            occlusion_3d=True,
        )
        gt, _ghost = build_gt_for_env(
            env, start_pose, spec, square_box_clearance=sq_box, gt_cache=get_shared_gt_cache()
        )
        return gt.graph, gt.method

    def _build_gt_diff(self) -> Optional[dict[str, Any]]:
        if self._gt_graph is None:
            return None
        gt_g = self._gt_graph
        found_views = set(self._view_to_node.keys())
        gt_id_by_view = {gt_g.view_of(nid): int(nid) for nid in gt_g.node_ids()}
        missing_nodes = []
        for nid in gt_g.node_ids():
            vw = gt_g.view_of(nid)
            if vw not in found_views:
                missing_nodes.append(serialize_node(gt_g, nid))
        found_edge_keys: set[frozenset[View]] = set()
        for u, v, _info in self._graph.iter_edges():
            found_edge_keys.add(frozenset((self._graph.view_of(u), self._graph.view_of(v))))
        missing_edges = []
        for u, v, _info in gt_g.iter_edges():
            vu, vv = gt_g.view_of(u), gt_g.view_of(v)
            if frozenset((vu, vv)) not in found_edge_keys:
                ed = serialize_edge(gt_g, u, v)
                ed["u_view_key"] = serialize_view_key(vu)
                ed["v_view_key"] = serialize_view_key(vv)
                ed["u_in_recon"] = vu in self._view_to_node
                ed["v_in_recon"] = vv in self._view_to_node
                missing_edges.append(ed)
        _ = gt_id_by_view
        return {
            "gt_nodes_count": int(gt_g.num_nodes),
            "found_nodes_count": int(self._graph.num_nodes),
            "gt_edges_count": int(gt_g.num_edges),
            "found_edges_count": int(self._graph.num_edges),
            "missing_nodes_count": len(missing_nodes),
            "missing_edges_count": len(missing_edges),
            "missing_gt_nodes": missing_nodes,
            "missing_gt_edges": missing_edges,
        }

    def load_from_replay(
        self,
        run_id: str,
        runs_dir: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Load a saved Replay run into Tab 2 using the robot's reconstructed graph & EKF estimates."""
        store = ReplayStore(runs_dir=runs_dir)
        manifest = store.load_manifest(run_id)
        with self._lock:
            self.close()
            spec_d = manifest.get("spec") or {}
            world_d = manifest.get("world") or {}
            self._source_mode = "replay"
            self._source_run_id = str(manifest.get("run_id", run_id))
            self._source_label = str(manifest.get("label", self._source_run_id))
            self._backend = str(spec_d.get("backend", "2d"))
            self._n_objects = int(spec_d.get("n_objects", len(world_d.get("objects", {}))))
            self._scenario = f"{self._n_objects}obj"
            self._layout = str(spec_d.get("layout", "default"))
            self._seed = int(spec_d.get("seed", 0))
            self._occlusion_3d = bool(spec_d.get("occlusion_3d", False) and self._backend == "panda3d")
            self._sq_box = self._backend == "panda3d"

            env = reconstruct_env_for_replay(manifest)
            sc = env.get_sensor_config()
            sensor = OracleQualitativeSensor(env, occlusion_3d=False)
            self._env = env
            self._sensor = sensor
            self._cell_model = SE2CellModel(sc)
            self._start_pose = env.get_pose()

            fg = manifest.get("final_graph") or (
                manifest["subtasks"][0]["initial_checkpoint"]["graph"]
                if manifest.get("subtasks")
                else {"nodes": [], "edges": []}
            )
            self._graph = rebuild_graph_from_dict(fg)
            self._view_to_node = {self._graph.view_of(nid): nid for nid in self._graph.node_ids()}

            # Compute exact GT graph for optional `compare_gt` overlay
            self._gt_graph, self._gt_method = self._compute_gt_graph_for_env(env, self._start_pose, self._sq_box)
            self._compare_gt = False

            # Restore empirical semantic wall crossings if present (zero centroids)
            self._node_meta = {int(k): dict(v) for k, v in (manifest.get("final_node_meta") or {}).items()}
            self._edge_crossings = {str(k): list(v) for k, v in (manifest.get("final_edge_crossings") or {}).items()}
            sc_e = env.get_sensor_config()
            self._empirical_walls = manifest.get("final_empirical_walls") or fit_empirical_walls(
                self._edge_crossings,
                env.get_object_positions(),
                {"r_min": sc_e.r_min, "r_max": sc_e.r_max, "alpha": sc_e.alpha},
            )
            self._recent_events.clear()
            self._move_events = []
            self._step_counter = 0
            self._last_collided = False
            self._partition_cache.clear()
            self._last_sent_theta_key = None

            # Place robot at a sensible witness pose (final subtask start or node 0)
            p_set = None
            if manifest.get("subtasks"):
                p_last = (manifest["subtasks"][-1].get("initial_checkpoint") or {}).get("pose")
                if p_last and len(p_last) >= 3:
                    p_set = Pose2D(float(p_last[0]), float(p_last[1]), float(p_last[2]))
            if p_set is not None:
                env.set_pose(p_set)
            self._current_view = sensor.observe(env)
            self._current_node = self._resolve_node(self._current_view)
            return self._build_state_payload([])

    def load_from_live_snapshot(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Load a live snapshot exported by SimulationSessionManager into Tab 2."""
        with self._lock:
            self.close()
            spec_d = payload.get("spec") or {}
            world_d = payload.get("world") or {}
            self._source_mode = str(payload.get("source_mode", "live_transfer"))
            self._source_run_id = payload.get("source_run_id")
            self._source_label = str(payload.get("source_label", "Live"))
            self._backend = str(spec_d.get("backend", "2d"))
            objects = {str(k): (float(v[0]), float(v[1])) for k, v in (world_d.get("objects") or {}).items()}
            self._n_objects = int(spec_d.get("n_objects", len(objects)))
            self._scenario = f"{self._n_objects}obj"
            self._layout = str(spec_d.get("layout", "default"))
            self._seed = int(spec_d.get("seed", 0))
            self._occlusion_3d = bool(spec_d.get("occlusion_3d", False) and self._backend == "panda3d")
            self._sq_box = self._backend == "panda3d"

            sc_d = world_d["sensor_config"]
            sc = ConeSensorConfig(r_min=float(sc_d["r_min"]), r_max=float(sc_d["r_max"]), alpha=float(sc_d["alpha"]))
            obs = deserialize_obstacles(world_d.get("obstacles", ()))
            rb_d = world_d.get("room_bounds")
            rb = (
                None
                if rb_d is None
                else RoomBounds(
                    min_x=float(rb_d["min_x"]),
                    max_x=float(rb_d["max_x"]),
                    min_y=float(rb_d["min_y"]),
                    max_y=float(rb_d["max_y"]),
                )
            )
            p_arr = payload.get("pose") or [0.0, 0.0, 0.0]
            start_p = Pose2D(float(p_arr[0]), float(p_arr[1]), float(p_arr[2]))
            kin = "diff_drive" if str(spec_d.get("kinematics", "holonomic")) == "diff_drive" else "holonomic"
            env = Sim2DEnv(world=objects, sensor_config=sc, start_pose=start_p, kinematics=kin, obstacles=obs, room_bounds=rb)
            sensor = OracleQualitativeSensor(env, occlusion_3d=False)

            self._env = env
            self._sensor = sensor
            self._cell_model = SE2CellModel(sc)
            self._start_pose = start_p
            self._graph = rebuild_graph_from_dict(payload.get("graph") or {"nodes": [], "edges": []})
            self._view_to_node = {self._graph.view_of(nid): nid for nid in self._graph.node_ids()}
            self._gt_graph, self._gt_method = self._compute_gt_graph_for_env(env, start_p, self._sq_box)
            self._compare_gt = False

            self._node_meta = {int(k): dict(v) for k, v in (payload.get("node_meta") or {}).items()}
            self._edge_crossings = {str(k): list(v) for k, v in (payload.get("edge_crossings") or {}).items()}
            self._empirical_walls = dict(payload.get("empirical_walls") or {})
            self._recent_events.clear()
            self._move_events = []
            self._step_counter = 0
            self._last_collided = False
            self._partition_cache.clear()
            self._last_sent_theta_key = None

            self._current_view = sensor.observe(env)
            self._current_node = self._resolve_node(self._current_view)
            return self._build_state_payload([])

    def set_wall_source(self, compare_gt: Optional[bool] = None) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if compare_gt is not None:
                self._compare_gt = bool(compare_gt)
            state = self._build_state_payload([])
            state["walls_overlay"] = self.get_walls_overlay()
            return state

    def init(
        self,
        backend: str = "2d",
        scenario: str = "2obj",
        occlusion_3d: bool = False,
        n_objects: Optional[int] = None,
        layout: str = "default",
        seed: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            self.close()
            self._backend = backend if backend in ("2d", "panda3d") else "2d"
            if n_objects is not None:
                n_obj = max(2, min(10, int(n_objects)))
            else:
                n_obj = 3 if scenario == "3obj" else 2
            if self._backend == "panda3d" and n_obj > 3:
                n_obj = 3
            self._n_objects = n_obj
            self._scenario = f"{n_obj}obj"
            self._layout = layout if layout in ("default", "random", "touching_cluster") else "default"
            self._seed = int(seed)
            self._occlusion_3d = bool(occlusion_3d and self._backend == "panda3d")

            spec = RunSpec(
                backend=self._backend,
                n_objects=self._n_objects,
                layout=self._layout,
                seed=self._seed,
                kinematics="holonomic",
                occlusion_3d=self._occlusion_3d,
            )
            env, start_pose, sq_box = build_env(spec)
            sc = env.get_sensor_config()
            sensor = OracleQualitativeSensor(env, occlusion_3d=self._occlusion_3d)
            cm = SE2CellModel(sc)
            self._env = env
            self._start_pose = start_pose
            self._sensor = sensor
            self._cell_model = cm
            self._sq_box = sq_box
            self._node_meta = {}
            self._edge_crossings = {}
            self._recent_events.clear()
            self._move_events = []
            self._step_counter = 0
            self._last_collided = False
            self._partition_cache.clear()
            self._last_sent_theta_key = None
            self._source_mode = "procedural"
            self._source_label = ""
            self._source_run_id = None
            self._gt_graph = None
            self._compare_gt = False
            self._empirical_walls = {}

            objects = dict(env.get_object_positions())
            obstacles = tuple(env.get_obstacles())
            bounds_obj = env.get_room_bounds()
            gt_bounds = (
                None
                if bounds_obj is None
                else (bounds_obj.min_x, bounds_obj.max_x, bounds_obj.min_y, bounds_obj.max_y)
            )
            robot_r = float(env.robot_radius)

            # Pre-load the COMPLETE exact Ground-Truth StateGraph (shared LRU cache for occ3d)
            if not self._occlusion_3d:
                plan = build_exact_arrangement_plan(
                    objects=objects,
                    sensor_config=sc,
                    start_pose=start_pose,
                    bounds=gt_bounds,
                    obstacles=obstacles,
                    robot_radius=robot_r,
                    square_box_clearance=sq_box,
                )
                gt = plan.gt
                self._gt_method = "exact"
                self._graph = gt.graph
                self._view_to_node = {self._graph.view_of(nid): nid for nid in self._graph.node_ids()}
                self._populate_witness_poses_exact(plan.face_stations)
            else:
                spec = RunSpec(
                    backend=self._backend,
                    n_objects=self._n_objects,
                    layout=self._layout,
                    seed=self._seed,
                    kinematics="holonomic",
                    occlusion_3d=True,
                )
                gt, _ghost = build_gt_for_env(
                    env, start_pose, spec, square_box_clearance=sq_box, gt_cache=get_shared_gt_cache()
                )
                self._gt_method = gt.method
                self._graph = gt.graph
                self._view_to_node = {self._graph.view_of(nid): nid for nid in self._graph.node_ids()}

            # Resolve initial pose against complete graph
            self._current_view = sensor.observe(env)
            self._current_node = self._resolve_node(self._current_view)
            self._record_node_pose(self._current_node, env.get_pose(), 0, increment=True)
            return self._build_state_payload([])

    def reset(self) -> dict[str, Any]:
        with self._lock:
            return self.init(
                self._backend,
                self._scenario,
                self._occlusion_3d,
                n_objects=self._n_objects,
                layout=self._layout,
                seed=self._seed,
            )

    def ensure_initialized(self) -> None:
        with self._lock:
            if self._env is None or self._sensor is None:
                self.init(self._backend, self._scenario, self._occlusion_3d)

    def move(self, params: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None and self._sensor is not None):
                raise RuntimeError("Sandbox is not initialized.")
            mode = str(params.get("mode", "rotate"))
            self._move_events = []
            collided_any = False

            if mode == "rotate":
                dtheta_rad = math.radians(float(params.get("dtheta_deg", 0.0)))
                step_sz = math.radians(5.0)
                n_steps = max(1, int(math.ceil(abs(dtheta_rad) / step_sz)))
                omega = dtheta_rad / n_steps
                for _i in range(n_steps):
                    old_p = self._env.get_pose()
                    new_p, col = self._env.step_velocity(VelocityCmd(0.0, 0.0, omega), dt=1.0)
                    collided_any = collided_any or bool(col)
                    self._observe_and_log(old_p, new_p, kind="rot")
            elif mode == "translate":
                dist = float(params.get("dist", 0.0))
                step_sz = 0.05
                n_steps = max(1, int(math.ceil(abs(dist) / step_sz)))
                vx = dist / n_steps
                for _i in range(n_steps):
                    old_p = self._env.get_pose()
                    new_p, col = self._env.step_velocity(VelocityCmd(vx, 0.0, 0.0), dt=1.0)
                    collided_any = collided_any or bool(col)
                    self._observe_and_log(old_p, new_p, kind="trans")
                    if col:
                        break
            elif mode == "set_pose":
                cur = self._env.get_pose()
                tx = float(params.get("x", cur.x))
                ty = float(params.get("y", cur.y))
                tgt_th = float(params["theta"]) if params.get("theta") is not None else cur.theta
                dist = math.hypot(tx - cur.x, ty - cur.y)
                dth = wrap_angle(tgt_th - cur.theta)
                n_steps = max(1, min(36, int(max(dist / 0.08, abs(dth) / math.radians(5.0)))))
                for i in range(n_steps):
                    p = self._env.get_pose()
                    rem_x, rem_y = tx - p.x, ty - p.y
                    rem_d = math.hypot(rem_x, rem_y)
                    rem_th = wrap_angle(tgt_th - p.theta)
                    if rem_d < 0.004 and abs(rem_th) < 0.004:
                        break
                    step_frac = 1.0 / max(1, n_steps - i)
                    dx_w = rem_x * step_frac
                    dy_w = rem_y * step_frac
                    c, s = math.cos(p.theta), math.sin(p.theta)
                    vx = c * dx_w + s * dy_w
                    vy = -s * dx_w + c * dy_w
                    omega = rem_th * step_frac
                    new_p, col = self._env.step_velocity(VelocityCmd(vx, vy, omega), dt=1.0)
                    collided_any = collided_any or bool(col)
                    self._observe_and_log(p, new_p)
                    if col:
                        break
            else:
                raise ValueError(f"Modalità sandbox non valida: {mode}")

            self._last_collided = collided_any
            evts = list(self._move_events)
            return self._build_state_payload(evts, delta=bool(params.get("delta", False)))

    def _compute_wall_proximities(self, pose: Pose2D) -> list[dict[str, Any]]:
        if not (self._env is not None and self._cell_model is not None):
            raise RuntimeError("Sandbox is not initialized.")
        objects = self._active_object_positions()
        cm = self._cell_model
        view = self._current_view
        items: list[dict[str, Any]] = []
        ids = sorted(objects.keys())

        for oid in ids:
            p = objects[oid]
            short = oid.replace("OBJ_", "")
            g_max = cm.g_max(p, pose)[0]
            g_min = cm.g_min(p, pose)[0]
            items.append(
                {"label": f"dist. max {short} (g_max)", "wall": ["rmax", oid, ""], "category": "visibility", "dist": round(g_max, 3), "active": g_max >= 0}
            )
            items.append(
                {"label": f"dist. min {short} (g_min)", "wall": ["rmin", oid, ""], "category": "visibility", "dist": round(g_min, 3), "active": g_min >= 0}
            )
            if cm._has_cone_walls:
                gp = cm.g_plus(p, pose)[0]
                gm = cm.g_minus(p, pose)[0]
                items.append(
                    {"label": f"bordo sin. cono {short} (g_+)", "wall": ["cone_plus", oid, ""], "category": "visibility", "dist": round(gp, 3), "active": gp >= 0}
                )
                items.append(
                    {"label": f"bordo des. cono {short} (g_-)", "wall": ["cone_minus", oid, ""], "category": "visibility", "dist": round(gm, 3), "active": gm >= 0}
                )

        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if a not in view.visible or b not in view.visible:
                    continue
                sa, sb = a.replace("OBJ_", ""), b.replace("OBJ_", "")
                hl = cm.h_left(objects[a], objects[b], pose)[0]
                hf = cm.h_front(objects[a], objects[b], pose)[0]
                items.append(
                    {"label": f"{sa}↔{sb} sin./des. (h_L)", "wall": ["left_of", a, b], "category": "relation", "dist": round(hl, 3), "active": hl < 0}
                )
                items.append(
                    {"label": f"{sa}↔{sb} davanti/dietro (h_F)", "wall": ["in_front_of", a, b], "category": "relation", "dist": round(hf, 3), "active": hf > 0}
                )

        items.sort(key=lambda d: abs(d["dist"]))
        return items

    def _compute_fibre_s1(self, pose: Pose2D, n_bins: int = 72) -> list[dict[str, Any]]:
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        objects = dict(self._env.get_object_positions())
        sc = self._env.get_sensor_config()
        occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
        ids = sorted(objects.keys())
        cos_a = math.cos(sc.alpha)

        # Position-only pairwise relations computed once at (qx, qy)
        qx, qy = pose.x, pose.y
        pair_rels: dict[tuple[str, str], tuple[Relation, Relation]] = {}
        for i, a in enumerate(ids):
            pa = objects[a]
            da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
            for b in ids[i + 1 :]:
                pb = objects[b]
                db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
                cross = (pb[0] - pa[0]) * (qy - pa[1]) - (pb[1] - pa[1]) * (qx - pa[0])
                r_l = Relation(LEFT_OF, a, b) if cross < 0.0 else Relation(LEFT_OF, b, a)
                r_f = Relation(IN_FRONT_OF, a, b) if db2 > da2 else Relation(IN_FRONT_OF, b, a)
                pair_rels[(a, b)] = (r_l, r_f)

        in_range_objs: list[tuple[str, float, float]] = []
        for oid in ids:
            ox, oy = objects[oid]
            dx, dy = ox - qx, oy - qy
            rho = math.hypot(dx, dy)
            if not (sc.r_min <= rho <= sc.r_max):
                continue
            if occ_fn is not None and occ_fn(qx, qy, oid):
                continue
            in_range_objs.append((oid, dx / max(rho, 1e-9), dy / max(rho, 1e-9)))

        bins: list[dict[str, Any]] = []
        for k in range(n_bins):
            deg = -180.0 + (360.0 * k) / n_bins
            th = math.radians(deg)
            ct, st = math.cos(th), math.sin(th)
            vis = [oid for oid, ux, uy in in_range_objs if (ux * ct + uy * st) >= cos_a - 1e-12]
            rels: list[Relation] = []
            if len(vis) >= 2:
                for i in range(len(vis)):
                    for j in range(i + 1, len(vis)):
                        rl, rf = pair_rels[(vis[i], vis[j])]
                        rels.append(rl)
                        rels.append(rf)
            vw = View(frozenset(vis), frozenset(rels))
            nid = self._view_to_node.get(vw)
            nid_int = int(nid) if nid is not None else -1
            letter = self._graph.node_letter(nid) if nid is not None else "∅" if not vis else "?"
            lbl = "∅" if not vis else ",".join(o.replace("OBJ_", "") for o in vis)
            bins.append(
                {
                    "deg": round(deg, 1),
                    "level": len(vis),
                    "visible": vis,
                    "label": lbl,
                    "node_id": nid_int,
                    "letter": letter,
                }
            )
        return bins

    def _compute_fibre_sectors(self, pose: Pose2D) -> tuple[list[dict[str, Any]], list[int]]:
        """Exact analytical S^1 angular sectors mapped to complete GT graph NodeIDs."""
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        objects = dict(self._env.get_object_positions())
        sc = self._env.get_sensor_config()
        ids = sorted(objects.keys())
        qx, qy = pose.x, pose.y

        if self._occlusion_3d:
            bins = self._compute_fibre_s1(pose, n_bins=144)
            step_deg = 360.0 / len(bins)
            raw_sectors: list[dict[str, Any]] = []
            for b in bins:
                s0 = b["deg"] - 0.5 * step_deg
                s1 = b["deg"] + 0.5 * step_deg
                if raw_sectors and raw_sectors[-1]["node_id"] == b["node_id"]:
                    raw_sectors[-1]["end_deg"] = s1
                else:
                    raw_sectors.append(
                        {
                            "node_id": b["node_id"],
                            "letter": b["letter"],
                            "level": b["level"],
                            "start_deg": s0,
                            "end_deg": s1,
                            "visible": list(b["visible"]),
                            "label": b["label"],
                        }
                    )
        else:
            crit_rad: list[float] = [-math.pi, math.pi]
            for oid in ids:
                ox, oy = objects[oid]
                dx, dy = ox - qx, oy - qy
                rho = math.hypot(dx, dy)
                if sc.r_min <= rho <= sc.r_max and sc.alpha < math.pi - 1e-6:
                    phi = math.atan2(dy, dx)
                    crit_rad.append(wrap_angle(phi - sc.alpha))
                    crit_rad.append(wrap_angle(phi + sc.alpha))
            crit_rad.sort()
            uniq: list[float] = [crit_rad[0]]
            for a in crit_rad[1:]:
                if a - uniq[-1] > 1e-7:
                    uniq.append(a)
            if uniq[-1] < math.pi - 1e-7:
                uniq.append(math.pi)
            raw_sectors = []
            for k in range(len(uniq) - 1):
                a0, a1 = uniq[k], uniq[k + 1]
                if a1 - a0 <= 1e-6:
                    continue
                mid = 0.5 * (a0 + a1)
                vw = self._compute_view_at(qx, qy, mid)
                nid = self._view_to_node.get(vw)
                nid_int = int(nid) if nid is not None else -1
                letter = self._graph.node_letter(nid) if nid is not None else ("∅" if not vw.visible else "?")
                lbl = "∅" if not vw.visible else ",".join(o.replace("OBJ_", "") for o in sorted(vw.visible))
                s0 = math.degrees(a0)
                s1 = math.degrees(a1)
                if raw_sectors and raw_sectors[-1]["node_id"] == nid_int:
                    raw_sectors[-1]["end_deg"] = s1
                else:
                    raw_sectors.append(
                        {
                            "node_id": nid_int,
                            "letter": letter,
                            "level": len(vw.visible),
                            "start_deg": s0,
                            "end_deg": s1,
                            "visible": sorted(vw.visible),
                            "label": lbl,
                        }
                    )

        # Merge wrap-around sector across ±180° when identical node_id
        if len(raw_sectors) > 1 and raw_sectors[0]["node_id"] == raw_sectors[-1]["node_id"]:
            last = raw_sectors.pop()
            raw_sectors[0]["start_deg"] = last["start_deg"] - 360.0

        node_ids_set: set[int] = set()
        out_sectors: list[dict[str, Any]] = []
        for s in raw_sectors:
            span = s["end_deg"] - s["start_deg"]
            mid = s["start_deg"] + 0.5 * span
            # Wrap mid into [-180, 180)
            mid_w = ((mid + 180.0) % 360.0) - 180.0
            if s["node_id"] >= 0:
                node_ids_set.add(int(s["node_id"]))
            out_sectors.append(
                {
                    "node_id": int(s["node_id"]),
                    "letter": s["letter"],
                    "level": int(s["level"]),
                    "start_deg": round(float(s["start_deg"]), 2),
                    "end_deg": round(float(s["end_deg"]), 2),
                    "mid_deg": round(float(mid_w), 2),
                    "span_deg": round(float(span), 2),
                    "visible": s["visible"],
                    "label": s["label"],
                }
            )
        return out_sectors, sorted(node_ids_set)

    def _get_theta_partition(self, theta_deg: float) -> dict[str, Any]:
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        th_key = round(float(theta_deg), 1)
        ckey = (th_key, self._occlusion_3d, False)
        cached = self._partition_cache.get(ckey)
        if cached is not None:
            return cached
        sc = self._env.get_sensor_config()
        bounds = self._env.get_room_bounds()
        objects = self._active_object_positions()
        obstacles = tuple(self._env.get_obstacles())
        occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
        part = compute_theta_slice_partition(
            graph=self._graph,
            object_positions=objects,
            sensor_config=sc,
            obstacles=obstacles,
            room_bounds=bounds,
            theta_deg=th_key,
            nx=320,
            ny=320,
            robot_radius=float(self._env.robot_radius),
            square_box_clearance=self._sq_box,
            occlusion_fn=occ_fn,
        )
        if len(self._partition_cache) > 24:
            self._partition_cache.clear()
        self._partition_cache[ckey] = part
        return part

    def _build_state_payload(self, last_events: list[dict[str, Any]], *, delta: bool = False) -> dict[str, Any]:
        if self._env is None:
            raise RuntimeError("Sandbox environment is not initialized.")
        sc = self._env.get_sensor_config()
        bounds = self._env.get_room_bounds()
        pose = self._env.get_pose()
        th_deg = math.degrees(pose.theta)
        th_key = round(th_deg, 1)
        part_key = (th_key, False)
        objects = self._active_object_positions()
        obstacles = tuple(self._env.get_obstacles())
        occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
        wcfg = load_v3_config().web

        area = compute_node_area(
            view=self._current_view,
            object_positions=objects,
            sensor_config=sc,
            obstacles=obstacles,
            room_bounds=bounds,
            theta_deg=th_deg,
            mode="slice",
            nx=wcfg.node_area_nx,
            ny=wcfg.node_area_ny,
            n_theta=36,
            robot_radius=float(self._env.robot_radius),
            square_box_clearance=self._sq_box,
            occlusion_fn=occ_fn,
        )
        part_unchanged = bool(delta and self._last_sent_theta_key is not None and self._last_sent_theta_key == part_key)
        if part_unchanged:
            theta_partition = None
        else:
            theta_partition = self._get_theta_partition(th_deg)
            self._last_sent_theta_key = part_key
        fibre_s1 = self._compute_fibre_s1(pose, n_bins=72)
        fibre_sectors, fibre_node_ids = self._compute_fibre_sectors(pose)

        cur_nid = int(self._current_node) if self._current_node is not None else -1
        cur_letter = self._graph.node_letter(self._current_node) if self._current_node is not None else "?"
        payload: dict[str, Any] = {
            "source_mode": self._source_mode,
            "source_label": self._source_label,
            "source_run_id": self._source_run_id,
            "compare_gt": bool(self._compare_gt),
            "empirical_walls": dict(self._empirical_walls),
            "gt_diff": self._build_gt_diff(),
            "backend": self._backend,
            "scenario": self._scenario,
            "n_objects": self._n_objects,
            "layout": self._layout,
            "seed": self._seed,
            "occlusion_3d": self._occlusion_3d,
            "gt_method": self._gt_method,
            "world": serialize_world(self._env),
            "pose": [round(pose.x, 4), round(pose.y, 4), round(pose.theta, 4)],
            "current_node": cur_nid,
            "current_letter": cur_letter,
            "unmapped_view": self._current_node is None,
            "current_view": {
                "visible": sorted(self._current_view.visible),
                "relations": sorted([r.kind, r.a, r.b] for r in self._current_view.relations),
                "view_key": serialize_view_key(self._current_view),
            },
            "collided": bool(self._last_collided),
            "node_meta": {str(k): dict(v) for k, v in self._node_meta.items()},
            "edge_crossings": {str(k): list(v) for k, v in self._edge_crossings.items()},
            "last_events": last_events,
            "recent_events": list(self._recent_events),
            "wall_proximities": self._compute_wall_proximities(pose),
            "fibre_s1": fibre_s1,
            "fibre_sectors": fibre_sectors,
            "fibre_node_ids": fibre_node_ids,
            "theta_partition": theta_partition,
            "theta_partition_unchanged": part_unchanged,
            "cell_area": area,
        }
        if not delta:
            payload["graph"] = serialize_graph(self._graph)
        return payload

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            return self._build_state_payload([])

    def get_node_area(self, node_id: int, theta_deg: Optional[float] = None) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None):
                raise RuntimeError("Sandbox is not initialized.")
            nid = NodeID(int(node_id))
            if nid not in self._graph.node_ids():
                raise ValueError(f"Nodo sandbox {node_id} invalido.")
            th = float(theta_deg) if theta_deg is not None else math.degrees(self._env.get_pose().theta)
            occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
            res = compute_node_area(
                view=self._graph.view_of(nid),
                object_positions=self._active_object_positions(),
                sensor_config=self._env.get_sensor_config(),
                obstacles=tuple(self._env.get_obstacles()),
                room_bounds=self._env.get_room_bounds(),
                theta_deg=th,
                mode="slice",
                nx=160,
                ny=160,
                n_theta=36,
                robot_radius=float(self._env.robot_radius),
                square_box_clearance=self._sq_box,
                occlusion_fn=occ_fn,
            )
            res["node_id"] = int(nid)
            res["letter"] = self._graph.node_letter(nid)
            return res

    def get_edge_wall(self, u: int, v: int) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None):
                raise RuntimeError("Sandbox is not initialized.")
            un, vn = NodeID(int(u)), NodeID(int(v))
            if un not in self._graph.node_ids() or vn not in self._graph.node_ids():
                raise ValueError(f"Arco sandbox ({u}, {v}) invalido.")
            zu = self._graph.view_of(un)
            zv = self._graph.view_of(vn)
            info = self._graph.edge(un, vn)
            res = compute_edge_boundary(
                u=int(un),
                v=int(vn),
                zu=zu,
                zv=zv,
                edge_info=info,
                object_positions=self._active_object_positions(),
                sensor_config=self._env.get_sensor_config(),
                room_bounds=self._env.get_room_bounds(),
                crossings=list(self._edge_crossings.get(self._edge_key(int(un), int(vn)), ())),
            )
            res["u_letter"] = self._graph.node_letter(un)
            res["v_letter"] = self._graph.node_letter(vn)
            return res

    def _pose_hint_for_node(self, nid: NodeID) -> Pose2D:
        if not (self._env is not None):
            raise RuntimeError("Sandbox is not initialized.")
        if self._current_node == nid:
            return self._env.get_pose()
        meta = self._node_meta.get(int(nid))
        if meta and meta.get("discovery_pose"):
            dp = meta["discovery_pose"]
            return Pose2D(float(dp[0]), float(dp[1]), float(dp[2]))
        return self._env.get_pose()

    def _shortest_path(self, src: NodeID, dst: NodeID) -> list[NodeID]:
        if src == dst:
            return [src]
        if self._graph.has_edge(src, dst):
            return [src, dst]
        planner = DijkstraPlanner(self._graph)
        path = planner.plan(src, lambda nid, _v: nid == dst)
        return path if path else []

    def get_gradient_field(
        self,
        src_node: Optional[int] = None,
        dst_node: Optional[int] = None,
        stage: str = "auto",
        theta_deg: Optional[float] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None):
                raise RuntimeError("Sandbox is not initialized.")
            pose = self._env.get_pose()
            th_deg = float(theta_deg) if theta_deg is not None else math.degrees(pose.theta)
            un = NodeID(int(src_node)) if src_node is not None else self._current_node
            if un is None or un not in self._graph.node_ids():
                raise ValueError(f"Nodo sorgente sandbox {src_node} invalido.")
            zu = self._graph.view_of(un)
            occ_fn = make_point_occlusion_fn(self._env, self._occlusion_3d)
            objects = self._active_object_positions()
            active_geo = self._active_geometry()
            sc = self._env.get_sensor_config()
            obstacles = tuple(self._env.get_obstacles())
            bounds = self._env.get_room_bounds()
            robot_r = float(self._env.robot_radius)

            src_area = compute_node_area(
                view=zu,
                object_positions=objects,
                sensor_config=sc,
                obstacles=obstacles,
                room_bounds=bounds,
                theta_deg=th_deg,
                mode="slice",
                nx=160,
                ny=160,
                n_theta=36,
                robot_radius=robot_r,
                square_box_clearance=self._sq_box,
                occlusion_fn=occ_fn,
            )

            if dst_node is None:
                res = compute_gradient_field(
                    geometry=active_geo,
                    src_view=zu,
                    dst_view=None,
                    edge_walls=(),
                    pose_hint=self._pose_hint_for_node(un),
                    theta_deg=th_deg,
                    stage="centre",
                    grid_n=31,
                    robot_radius=robot_r,
                )
                res.update(
                    {
                        "src_node": int(un),
                        "src_letter": self._graph.node_letter(un),
                        "dst_node": None,
                        "dst_letter": None,
                        "eff_dst_node": None,
                        "eff_dst_letter": None,
                        "is_adjacent": False,
                        "path": [int(un)],
                        "path_letters": [self._graph.node_letter(un)],
                        "src_area": src_area,
                        "dst_area": None,
                        "edge_boundary": None,
                    }
                )
                return res

            vn = NodeID(int(dst_node))
            if vn not in self._graph.node_ids():
                raise ValueError(f"Nodo destinazione sandbox {dst_node} invalido.")
            is_adj = self._graph.has_edge(un, vn)
            path = self._shortest_path(un, vn)
            eff_vn = vn if is_adj else (path[1] if len(path) >= 2 else vn)
            zv = self._graph.view_of(eff_vn)
            info = self._graph.edge(un, eff_vn)
            if info is not None and info.walls:
                edge_walls = tuple(sorted(info.walls))
            else:
                edge_walls = tuple(deduce_walls(zu, zv, "trans", sign=0).walls)

            use_stage = stage if stage in ("centre", "open_gate") else "open_gate"
            res = compute_gradient_field(
                geometry=active_geo,
                src_view=zu,
                dst_view=zv,
                edge_walls=edge_walls,
                pose_hint=self._pose_hint_for_node(un),
                theta_deg=th_deg,
                stage=use_stage,
                grid_n=31,
                robot_radius=robot_r,
            )
            dst_area = compute_node_area(
                view=self._graph.view_of(vn),
                object_positions=objects,
                sensor_config=sc,
                obstacles=obstacles,
                room_bounds=bounds,
                theta_deg=th_deg,
                mode="slice",
                nx=160,
                ny=160,
                n_theta=36,
                robot_radius=robot_r,
                square_box_clearance=self._sq_box,
                occlusion_fn=occ_fn,
            )
            edge_boundary = compute_edge_boundary(
                u=int(un),
                v=int(eff_vn),
                zu=zu,
                zv=zv,
                edge_info=info,
                object_positions=objects,
                sensor_config=sc,
                room_bounds=bounds,
                crossings=list(self._edge_crossings.get(self._edge_key(int(un), int(eff_vn)), ())),
            )
            edge_boundary["u_letter"] = self._graph.node_letter(un)
            edge_boundary["v_letter"] = self._graph.node_letter(eff_vn)

            res.update(
                {
                    "src_node": int(un),
                    "src_letter": self._graph.node_letter(un),
                    "dst_node": int(vn),
                    "dst_letter": self._graph.node_letter(vn),
                    "eff_dst_node": int(eff_vn),
                    "eff_dst_letter": self._graph.node_letter(eff_vn),
                    "is_adjacent": bool(is_adj),
                    "path": [int(n) for n in path],
                    "path_letters": [self._graph.node_letter(n) for n in path],
                    "src_area": src_area,
                    "dst_area": dst_area,
                    "edge_boundary": edge_boundary,
                }
            )
            return res

    def _make_controller(self, name: str, kinematics: str):
        if not (self._env is not None and self._cell_model is not None):
            raise RuntimeError("Sandbox is not initialized.")
        rr = float(self._env.robot_radius)
        if name == "funnel":
            return FaceTargetedFunnel(self._cell_model, robot_radius=rr)
        kin = "diff_drive" if kinematics == "diff_drive" else "holonomic"
        return CLFCBFCellController(self._cell_model, kinematics=kin, robot_radius=rr)

    def run_transition(
        self,
        src_node: int,
        dst_node: int,
        controller: str = "clf_cbf",
        kinematics: str = "holonomic",
    ) -> dict[str, Any]:
        """Execute the real gradient-following controller from current pose through src -> dst."""
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None and self._sensor is not None and self._cell_model is not None):
                raise RuntimeError("Sandbox is not initialized.")
            un, vn = NodeID(int(src_node)), NodeID(int(dst_node))
            if un not in self._graph.node_ids() or vn not in self._graph.node_ids():
                raise ValueError(f"Transizione sandbox ({src_node} -> {dst_node}) non valida.")

            edges_to_run: list[tuple[NodeID, NodeID, str]] = []
            if self._current_node is not None and self._current_node != un:
                prefix = self._shortest_path(self._current_node, un)
                for i in range(len(prefix) - 1):
                    edges_to_run.append((prefix[i], prefix[i + 1], "to_src"))
            main_path = self._shortest_path(un, vn)
            for i in range(len(main_path) - 1):
                edges_to_run.append((main_path[i], main_path[i + 1], "transition"))

            self._move_events = []
            frames: list[dict[str, Any]] = []
            total_col = 0
            fallback_used = False
            dt = 0.05
            max_steps_per_edge = 300

            for eu, ev, seg_tag in edges_to_run:
                if self._current_node == ev:
                    continue
                zu = self._graph.view_of(eu)
                zv = self._graph.view_of(ev)
                info = self._graph.edge(eu, ev)
                if info is not None and info.walls:
                    edge_walls = tuple(sorted(info.walls))
                else:
                    edge_walls = tuple(deduce_walls(zu, zv, "trans", sign=0).walls)

                ctrl = self._make_controller(controller, kinematics)
                ctrl.reset_edge(zu, zv, edge_walls, self._env.get_pose(), self._env)
                switched_fallback = False

                for step_i in range(max_steps_per_edge):
                    pose = self._env.get_pose()
                    cmd = ctrl.compute_velocity(pose, zu, zv, edge_walls, self._env, dt)
                    new_p, col = self._env.step_velocity(cmd, dt)
                    col = bool(col)
                    if col:
                        total_col += 1
                    self._observe_and_log(pose, new_p)
                    phase_lbl = "to_src" if seg_tag == "to_src" else str(ctrl.last_phase)
                    frames.append(
                        {
                            "pose": [round(new_p.x, 4), round(new_p.y, 4), round(new_p.theta, 4)],
                            "node": int(self._current_node) if self._current_node is not None else -1,
                            "letter": self._graph.node_letter(self._current_node) if self._current_node is not None else "?",
                            "phase": phase_lbl,
                            "potential": round(float(ctrl.last_potential), 4),
                            "collided": col,
                            "edge": [int(eu), int(ev)],
                        }
                    )
                    if self._current_node == ev:
                        # Short settling inside target cell while staying strictly in ev
                        for _ in range(4):
                            p_cur = self._env.get_pose()
                            c_settle = ctrl.compute_velocity(p_cur, zu, zv, edge_walls, self._env, dt)
                            settle_p, settle_col = self._env.step_velocity(c_settle, dt)
                            v_try = self._sensor.observe(self._env)
                            if self._view_to_node.get(v_try) != ev or settle_col:
                                # Undo settling step that exited target or touched obstacle
                                self._env.set_pose(p_cur)
                                break
                            self._current_view = v_try
                            frames.append(
                                {
                                    "pose": [round(settle_p.x, 4), round(settle_p.y, 4), round(settle_p.theta, 4)],
                                    "node": int(self._current_node),
                                    "letter": self._graph.node_letter(self._current_node),
                                    "phase": "cross",
                                    "potential": round(float(ctrl.last_potential), 4),
                                    "collided": False,
                                    "edge": [int(eu), int(ev)],
                                }
                            )
                        break

                    if not switched_fallback and (
                        ctrl.is_stalled or (step_i == 180 and controller == "clf_cbf")
                    ):
                        ctrl = FaceTargetedFunnel(self._cell_model, robot_radius=float(self._env.robot_radius))
                        ctrl.reset_edge(zu, zv, edge_walls, self._env.get_pose(), self._env)
                        switched_fallback = True
                        fallback_used = True

            self._last_collided = total_col > 0
            final_state = self._build_state_payload(list(self._move_events))
            return {
                "ok": True,
                "reached": bool(self._current_node == vn),
                "collisions": int(total_col),
                "steps": len(frames),
                "src_node": int(un),
                "dst_node": int(vn),
                "controller": controller,
                "kinematics": kinematics,
                "fallback_used": fallback_used,
                "path": [int(n) for n in main_path],
                "frames": frames,
                "final_state": final_state,
            }

    def get_walls_overlay(self) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            if not (self._env is not None):
                raise RuntimeError("Sandbox is not initialized.")
            return compute_all_walls_overlay(
                self._active_object_positions(),
                self._env.get_sensor_config(),
                self._env.get_room_bounds(),
                self._env.get_pose(),
            )

    def close(self) -> None:
        with self._lock:
            env = self._env
            self._env = None
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
