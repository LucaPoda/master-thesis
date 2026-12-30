"""Unified runtime factories, GT caching, serialization, and natural-language formatters for v3."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import V3Config, load_v3_config
from v3.controllers import CLFCBFCellController, FaceTargetedFunnel
from v3.explorer import ActiveFrontierExplorer, SweepAndProbe, star_vertices
from v3.explorers_advanced import (
    LandmarkOrbitExplorer,
    TopometricNBVExplorer,
    UnexploredPortExplorer,
)
from v3.explorers_egocentric import EgocentricFrontierExplorer
from v3.filtering import BayesianStateResolver, FilteredQualitativeSensor
from v3.graph import ExactViewResolver, StateGraph
from v3.gt_graph import GTStateGraph, build_reachable_gt_graph
from v3.image_controller import EgocentricImageController
from v3.scenarios import generate_2d_scenario
from v3.se2_cells import SE2CellModel
from v3.sensors.noisy import NoisyQualitativeSensor
from v3.sensors.oracle import OracleQualitativeSensor, segment_intersects_aabb_3d
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    KinematicsMode,
    NodeID,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RoomBounds,
    View,
)


@dataclass
class RunSpec:
    """Unified specification for headless CLI runs, benchmark suites, and Web UI sessions."""

    backend: str = "2d"
    n_objects: int = 2
    layout: str = "default"
    seed: int = 0
    attempt: int = 0
    explorer: str = "active_frontier"
    controller: str = "clf_cbf"
    kinematics: str = "holonomic"
    occlusion_3d: bool = False
    pose_source: str = "oracle"
    geometry_source: str = "oracle"
    odom_profile: str = "zero"
    noise_profile: str = "none"
    filter_mode: str = "none"
    max_visible_objects: Optional[int] = None
    nav_mode: str = "chained"
    nav_k: int = 4
    nav_pairs: list[tuple[str, str]] = field(default_factory=list)
    label: Optional[str] = None
    suite_id: Optional[str] = None

    def normalized(self) -> "RunSpec":
        backend = self.backend if self.backend in ("2d", "panda3d") else "2d"
        n_obj = max(2, min(10, int(self.n_objects)))
        if backend == "panda3d" and n_obj > 3:
            n_obj = 3
        layout = self.layout if self.layout in ("default", "random", "touching_cluster") else "default"
        kin = "diff_drive" if self.kinematics == "diff_drive" else "holonomic"
        pose_src = "odom" if self.pose_source == "odom" else "oracle"
        geo_src = "egocentric_image" if self.geometry_source == "egocentric_image" else "oracle"
        odom_prof = self.odom_profile if self.odom_profile in ("zero", "realistic", "stress") else "zero"
        noise_prof = self.noise_profile if self.noise_profile in ("none", "layer1_cv", "layer2_vlm") else "none"
        filt_mode = self.filter_mode if self.filter_mode in ("none", "hysteresis", "full_hmm") else "none"
        k_raw = self.max_visible_objects
        k_max = max(2, int(k_raw)) if (k_raw is not None and int(k_raw) > 0) else None
        nav_mode = self.nav_mode if self.nav_mode in ("chained", "explicit", "all_pairs", "none") else "chained"
        return RunSpec(
            backend=backend,
            n_objects=n_obj,
            layout=layout,
            seed=int(self.seed),
            attempt=int(self.attempt),
            explorer=str(self.explorer),
            controller=str(self.controller),
            kinematics=kin,
            occlusion_3d=bool(self.occlusion_3d and backend == "panda3d"),
            pose_source=pose_src,
            geometry_source=geo_src,
            odom_profile=odom_prof,
            noise_profile=noise_prof,
            filter_mode=filt_mode,
            max_visible_objects=k_max,
            nav_mode=nav_mode,
            nav_k=max(0, int(self.nav_k)),
            nav_pairs=list(self.nav_pairs),
            label=self.label,
            suite_id=self.suite_id,
        )

    def to_dict(self) -> dict[str, Any]:
        ns = self.normalized()
        return {
            "backend": ns.backend,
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
            "nav_mode": ns.nav_mode,
            "nav_k": ns.nav_k,
            "nav_pairs": [[a, b] for a, b in ns.nav_pairs],
            "label": ns.label,
            "suite_id": ns.suite_id,
        }


# ------------------------------------------------------------------ Natural-language Italian formatters


def format_relation_it(kind: str, a: str, b: str, compact: bool = False) -> str:
    sa = a.replace("OBJ_", "")
    sb = b.replace("OBJ_", "")
    if kind == LEFT_OF:
        return f"{sa} a sin. di {sb} ({sa}<L {sb})" if compact else f"{sa} è a sinistra di {sb} ({sa}<L {sb})"
    if kind == IN_FRONT_OF:
        return f"{sa} davanti a {sb} ({sa}<F {sb})" if compact else f"{sa} è davanti a {sb} ({sa}<F {sb})"
    return f"{sa} {kind} {sb}"


def format_wall_it(kind: str, a: str, b: str = "") -> str:
    sa = a.replace("OBJ_", "")
    sb = b.replace("OBJ_", "")
    if kind == LEFT_OF:
        return f"sinistra/destra {sa}–{sb} (h_L)"
    if kind == IN_FRONT_OF:
        return f"davanti/dietro {sa}–{sb} (h_F)"
    if kind == "visibility":
        return f"visibilità {sa} (g)"
    if kind == "rmax":
        return f"distanza max {sa} (g_max)"
    if kind == "rmin":
        return f"distanza min {sa} (g_min)"
    if kind == "cone_plus":
        return f"bordo sin. cono {sa} (g_+)"
    if kind == "cone_minus":
        return f"bordo des. cono {sa} (g_-)"
    return f"{kind}({sa},{sb})" if sb else f"{kind}({sa})"


# ------------------------------------------------------------------ Serializers (single source of truth)


def serialize_view_key(view: View) -> str:
    vis, rels = view.canonical_key()
    vis_s = ",".join(vis)
    rel_s = ",".join(f"{k}:{a}:{b}" for k, a, b in rels)
    return f"{vis_s}|{rel_s}"


def serialize_obstacles(obstacles: Sequence[ObstacleCircle | ObstacleBox]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for obs in obstacles:
        if isinstance(obs, ObstacleCircle):
            out.append(
                {
                    "kind": "circle",
                    "name": obs.name,
                    "x": float(obs.x),
                    "y": float(obs.y),
                    "radius": float(obs.radius),
                }
            )
        elif isinstance(obs, ObstacleBox):
            out.append(
                {
                    "kind": "box",
                    "name": obs.name,
                    "min_x": float(obs.min_x),
                    "max_x": float(obs.max_x),
                    "min_y": float(obs.min_y),
                    "max_y": float(obs.max_y),
                }
            )
    return out


def deserialize_obstacles(obs_list: Sequence[Mapping[str, Any]]) -> list[ObstacleCircle | ObstacleBox]:
    out: list[ObstacleCircle | ObstacleBox] = []
    for o in obs_list:
        if o.get("kind") == "box":
            out.append(
                ObstacleBox(
                    name=str(o.get("name", "")),
                    min_x=float(o["min_x"]),
                    max_x=float(o["max_x"]),
                    min_y=float(o["min_y"]),
                    max_y=float(o["max_y"]),
                )
            )
        else:
            out.append(
                ObstacleCircle(
                    name=str(o.get("name", "")),
                    x=float(o["x"]),
                    y=float(o["y"]),
                    radius=float(o["radius"]),
                )
            )
    return out


def serialize_node(graph: StateGraph, nid: NodeID) -> dict[str, Any]:
    """Serialize a single StateGraph node matching ``serialize_graph`` schema."""
    nid_i = int(nid)
    v = graph.view_of(nid_i)
    return {
        "id": nid_i,
        "letter": graph.node_letter(nid_i),
        "view": v.to_dict(),
        "view_key": serialize_view_key(v),
        "level": len(v.visible),
    }


def serialize_edge(graph: StateGraph, u: NodeID, v: NodeID) -> Optional[dict[str, Any]]:
    """Serialize a single undirected StateGraph edge matching ``serialize_graph`` schema."""
    info = graph.edge(u, v)
    if info is None:
        return None
    lo, hi = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
    return {
        "u": lo,
        "v": hi,
        "u_letter": graph.node_letter(lo),
        "v_letter": graph.node_letter(hi),
        "u_key": serialize_view_key(graph.view_of(lo)),
        "v_key": serialize_view_key(graph.view_of(hi)),
        **info.to_dict(),
    }


def serialize_graph(graph: StateGraph) -> dict[str, Any]:
    raw = graph.to_dict()
    id_to_key: dict[int, str] = {}
    for nd in raw["nodes"]:
        nid = int(nd["id"])
        v = graph.view_of(nid)
        vk = serialize_view_key(v)
        id_to_key[nid] = vk
        nd["view_key"] = vk
        nd["level"] = len(v.visible)
    for e in raw["edges"]:
        e["u_letter"] = graph.node_letter(int(e["u"]))
        e["v_letter"] = graph.node_letter(int(e["v"]))
        e["u_key"] = id_to_key[int(e["u"])]
        e["v_key"] = id_to_key[int(e["v"])]
    return raw


def serialize_gt_ghost(
    gt: GTStateGraph,
    max_ghost_nodes: int = 450,
    max_ghost_edges: int = 1800,
) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    seen_views: set[str] = set()
    kept_keys: set[str] = set()
    truncated = False
    for nid in gt.graph.node_ids():
        view = gt.graph.view_of(nid)
        vk = serialize_view_key(view)
        if vk in seen_views:
            continue
        seen_views.add(vk)
        if len(nodes) >= max_ghost_nodes:
            truncated = True
            continue
        kept_keys.add(vk)
        nodes.append(
            {
                "id": int(nid),
                "letter": gt.graph.node_letter(nid),
                "view_key": vk,
                "visible": sorted(view.visible),
                "relations": sorted([r.kind, r.a, r.b] for r in view.relations),
            }
        )
    edges: list[dict[str, Any]] = []
    seen_edges: set[frozenset[str]] = set()
    for u, v, info in sorted(gt.graph.iter_edges(), key=lambda x: (x[0], x[1])):
        uk = serialize_view_key(gt.graph.view_of(u))
        vk = serialize_view_key(gt.graph.view_of(v))
        if uk not in kept_keys or vk not in kept_keys:
            truncated = True
            continue
        ek = frozenset((uk, vk))
        if ek in seen_edges:
            continue
        seen_edges.add(ek)
        if len(edges) >= max_ghost_edges:
            truncated = True
            break
        edges.append(
            {
                "u_key": uk,
                "v_key": vk,
                "category": info.category,
                "walls": [[w.kind, w.a, w.b] for w in sorted(info.walls)],
            }
        )
    return {
        "nodes": nodes,
        "edges": edges,
        "truncated": truncated,
        "gt_method": gt.method,
        "theoretical_nodes": gt.theoretical_view_count,
        "unreachable_nodes": gt.unreachable_view_count,
    }


def serialize_world(
    env: Any,
    gt_ghost: Optional[Mapping[str, Any]] = None,
    start_pose: Optional[Pose2D] = None,
) -> dict[str, Any]:
    bounds = env.get_room_bounds()
    sc = env.get_sensor_config()
    objects = dict(env.get_object_positions())
    obstacles = tuple(env.get_obstacles())
    sp = start_pose if start_pose is not None else (env.get_pose() if hasattr(env, "get_pose") else None)
    out: dict[str, Any] = {
        "room_bounds": (
            None
            if bounds is None
            else {
                "min_x": float(bounds.min_x),
                "max_x": float(bounds.max_x),
                "min_y": float(bounds.min_y),
                "max_y": float(bounds.max_y),
            }
        ),
        "obstacles": serialize_obstacles(obstacles),
        "objects": {k: [float(v[0]), float(v[1])] for k, v in objects.items()},
        "sensor_config": {"r_min": float(sc.r_min), "r_max": float(sc.r_max), "alpha": float(sc.alpha)},
        "robot_radius": float(env.robot_radius),
        "start_world_pose": None if sp is None else [round(float(sp.x), 4), round(float(sp.y), 4), round(float(sp.theta), 4)],
    }
    if gt_ghost is not None:
        out["gt_ghost"] = dict(gt_ghost)
    return out


# ------------------------------------------------------------------ Free-space & occlusion helpers (unified)


def make_free_space_mask_fn(
    obstacles: Sequence[ObstacleCircle | ObstacleBox],
    room_bounds: Optional[RoomBounds],
    robot_radius: float,
    square_box_clearance: bool = False,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return vectorized boolean mask fn(X, Y) -> True in collision-free space."""

    def free_fn(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        mask = np.ones(X.shape, dtype=bool)
        if room_bounds is not None:
            mask &= (X >= room_bounds.min_x + robot_radius) & (X <= room_bounds.max_x - robot_radius)
            mask &= (Y >= room_bounds.min_y + robot_radius) & (Y <= room_bounds.max_y - robot_radius)
        for obs in obstacles:
            if isinstance(obs, ObstacleCircle):
                mask &= ((X - obs.x) ** 2 + (Y - obs.y) ** 2) >= (obs.radius + robot_radius) ** 2
            elif isinstance(obs, ObstacleBox):
                if square_box_clearance or robot_radius <= 1e-9:
                    mask &= ~(
                        (X > obs.min_x - robot_radius)
                        & (X < obs.max_x + robot_radius)
                        & (Y > obs.min_y - robot_radius)
                        & (Y < obs.max_y + robot_radius)
                    )
                else:
                    cx = np.clip(X, obs.min_x, obs.max_x)
                    cy = np.clip(Y, obs.min_y, obs.max_y)
                    mask &= ((X - cx) ** 2 + (Y - cy) ** 2) >= robot_radius**2
        return mask

    return free_fn


def make_point_occlusion_fn(env: Any, occlusion_3d: bool) -> Optional[Callable[[float, float, str], bool]]:
    if not occlusion_3d:
        return None
    occluders = tuple(env.get_occluder_aabbs_3d())
    if not occluders:
        return None
    cam_z = float(env.get_camera_z())
    objects = dict(env.get_object_positions())
    target_z_map: dict[str, float] = {oid: cam_z for oid in objects}
    for occ_id, mn, mx in occluders:
        if occ_id in target_z_map:
            target_z_map[occ_id] = 0.5 * (mn[2] + mx[2])

    def is_occluded(qx: float, qy: float, obj_id: str) -> bool:
        p0 = (qx, qy, cam_z)
        ox, oy = objects[obj_id]
        p1 = (ox, oy, target_z_map[obj_id])
        for occ_id, mn, mx in occluders:
            if occ_id == obj_id:
                continue
            if segment_intersects_aabb_3d(p0, p1, mn, mx):
                return True
        return False

    return is_occluded


def make_grid_occlusion_fn(env: Any, occlusion_3d: bool) -> Optional[Callable[[np.ndarray, np.ndarray, str], np.ndarray]]:
    point_occ = make_point_occlusion_fn(env, occlusion_3d)
    if point_occ is None:
        return None

    def occ_fn(X: np.ndarray, Y: np.ndarray, obj_id: str) -> np.ndarray:
        out = np.ones(X.shape, dtype=bool)
        for iy in range(X.shape[0]):
            for ix in range(X.shape[1]):
                if point_occ(float(X[iy, ix]), float(Y[iy, ix]), obj_id):
                    out[iy, ix] = False
        return out

    return occ_fn


# ------------------------------------------------------------------ Shared thread-safe LRU GT Cache


GTKey = tuple[str, int, str, int, bool, Optional[int]]


class SharedGTCache:
    """Thread-safe bounded LRU cache sharing GT StateGraphs across Tab 1, Tab 2, and Replay."""

    def __init__(self, maxsize: int = 16) -> None:
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._store: OrderedDict[GTKey, tuple[GTStateGraph, dict[str, Any]]] = OrderedDict()

    def get(self, key: GTKey) -> Optional[tuple[GTStateGraph, dict[str, Any]]]:
        with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                self._store.move_to_end(key)
            return hit

    def put(self, key: GTKey, value: tuple[GTStateGraph, dict[str, Any]]) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_GLOBAL_GT_CACHE = SharedGTCache(maxsize=load_v3_config().web.gt_cache_max)


def get_shared_gt_cache() -> SharedGTCache:
    return _GLOBAL_GT_CACHE


# ------------------------------------------------------------------ Unified env / explorer / controller factories


def build_env(
    spec: RunSpec,
    cfg: Optional[V3Config] = None,
    *,
    headless: bool = True,
    use_graphics: bool = False,
) -> tuple[Any, Pose2D, bool]:
    """Instantiate Sim2DEnv or Panda3DEnv from a normalized RunSpec."""
    c = load_v3_config() if cfg is None else cfg
    ns = spec.normalized()
    kin: KinematicsMode = "diff_drive" if ns.kinematics == "diff_drive" else "holonomic"

    if ns.backend == "panda3d":
        from v3.adapters.panda3d_env import Panda3DEnv

        preset_key = "2obj" if ns.n_objects <= 2 else "3obj"
        rel_map = c.scenarios.panda3d_maps.get(preset_key, f"config/v3_room_{preset_key}.yaml")
        map_path = c.root_dir / rel_map
        env = Panda3DEnv(
            map_path=map_path,
            kinematics=kin,
            headless=headless,
            use_graphics=use_graphics,
        )
        return env, env.start_pose, True

    sc_data = generate_2d_scenario(
        n_objects=ns.n_objects,
        layout=ns.layout,
        seed=ns.seed,
        robot_radius=c.sensor.robot_radius,
    )
    env2d = Sim2DEnv(
        world=sc_data["world"],
        sensor_config=sc_data["sensor_config"],
        start_pose=sc_data["start_pose"],
        kinematics=kin,
        obstacles=sc_data["obstacles"],
        room_bounds=sc_data["room_bounds"],
    )
    return env2d, sc_data["start_pose"], False


def build_explorer(
    explorer_name: str,
    sensor_config: ConeSensorConfig,
    env: Any,
    *,
    n_objects: int = 2,
    kinematics: str = "holonomic",
    dt: Optional[float] = None,
    range_sensor: Optional[Any] = None,
    on_reasoning: Optional[Callable[[dict[str, Any]], None]] = None,
) -> Any:
    """Instantiate any registered v3 explorer strategy."""
    r_min, r_max, alpha = sensor_config.r_min, sensor_config.r_max, sensor_config.alpha
    if explorer_name == "egocentric_frontier":
        cfg = load_v3_config()
        return EgocentricFrontierExplorer(
            sensor_config=sensor_config,
            kinematics=("diff_drive" if kinematics == "diff_drive" else "holonomic"),
            dt=float(cfg.sensor.dt if dt is None else dt),
            range_sensor=range_sensor,
            v_max=cfg.controllers.v_max,
            omega_max=cfg.controllers.omega_max,
            robot_radius=float(getattr(env, "robot_radius", cfg.sensor.robot_radius)),
            safety_margin=cfg.controllers.safety_margin,
            on_reasoning=on_reasoning,
        )
    if explorer_name == "sweep_probe":
        objs = env.get_object_positions()
        cx = sum(p[0] for p in objs.values()) / max(len(objs), 1)
        cy = sum(p[1] for p in objs.values()) / max(len(objs), 1)
        if n_objects <= 2:
            wps = star_vertices((cx, cy), 2.4, 17, 6)[1:]
        else:
            wps = star_vertices((cx, cy), 3.0, 19, 8)[1:]
        return SweepAndProbe(wps, on_reasoning=on_reasoning)
    if explorer_name == "orbit_port":
        return LandmarkOrbitExplorer(
            r_min_est=r_min, r_max_est=r_max, alpha_est=alpha, on_reasoning=on_reasoning
        )
    if explorer_name == "unexplored_port":
        return UnexploredPortExplorer(
            r_min_est=r_min, r_max_est=r_max, alpha_est=alpha, on_reasoning=on_reasoning
        )
    if explorer_name == "nbv_set_cover":
        return TopometricNBVExplorer(
            r_min_est=r_min, r_max_est=r_max, alpha_est=alpha, on_reasoning=on_reasoning
        )
    if explorer_name == "oracle_upper_bound":
        from v3.oracle_explorer import OracleUpperBoundExplorer

        return OracleUpperBoundExplorer(geometry=env, on_reasoning=on_reasoning)
    return ActiveFrontierExplorer(
        r_min_est=r_min,
        r_max_est=r_max,
        probe_reach=3.0 if n_objects <= 2 else 3.2,
        max_stations=24 if n_objects <= 3 else 36,
        on_reasoning=on_reasoning,
    )


def build_controller(
    controller_name: str,
    kinematics: str,
    sensor_config: ConeSensorConfig,
    robot_radius: Optional[float] = None,
    cfg: Optional[V3Config] = None,
    *,
    range_sensor: Optional[Any] = None,
    geometry_source: str = "oracle",
    sensor: Optional[Any] = None,
) -> Any:
    """Instantiate EgocentricImageController, CLFCBFCellController, or FaceTargetedFunnel."""
    c = load_v3_config() if cfg is None else cfg
    cc = c.controllers
    rr = float(c.sensor.robot_radius if robot_radius is None else robot_radius)
    kin: KinematicsMode = "diff_drive" if kinematics == "diff_drive" else "holonomic"
    if geometry_source == "egocentric_image":
        return EgocentricImageController(
            sensor_config,
            kinematics=kin,
            range_sensor=range_sensor,
            sensor=sensor,
            v_max=cc.v_max,
            omega_max=cc.omega_max,
            robot_radius=rr,
            safety_margin=cc.safety_margin,
            clf_rate=cc.clf_rate,
            cbf_obs_gamma=cc.cbf_rate,
        )
    cm = SE2CellModel(
        sensor_config,
        beta=cc.beta,
        beta_excl=cc.beta_excl,
        characteristic_length=cc.se2_L,
    )
    if controller_name == "funnel":
        return FaceTargetedFunnel(
            cm,
            v_max=cc.v_max,
            omega_max=cc.omega_max,
            align_tol=cc.align_tol,
            max_align_steps=cc.max_align_steps,
            vortex_gain=cc.vortex_gain,
            robot_radius=rr,
            safety_margin=cc.safety_margin,
            range_sensor=range_sensor,
        )
    return CLFCBFCellController(
        cm,
        kinematics=kin,
        v_max=cc.v_max,
        omega_max=cc.omega_max,
        max_align_steps=cc.max_align_steps,
        robot_radius=rr,
        safety_margin=cc.safety_margin,
        clf_rate=cc.clf_rate,
        cbf_obs_gamma=cc.cbf_rate,
        range_sensor=range_sensor,
    )


def build_perception_stack(
    env: Any,
    spec: RunSpec,
    cfg: Optional[V3Config] = None,
) -> tuple[Any, Any]:
    """Build (QualitativeSensor, StateResolver) according to spec.noise_profile & spec.filter_mode."""
    vcfg = load_v3_config() if cfg is None else cfg
    ns = spec.normalized()
    occ_3d = bool(ns.occlusion_3d and ns.backend == "panda3d")
    if ns.noise_profile != "none":
        prof = vcfg.perception.get_profile(ns.noise_profile)
        sensor: Any = NoisyQualitativeSensor(
            env,
            prof,
            occlusion_3d=occ_3d,
            seed=ns.seed,
            max_visible_objects=ns.max_visible_objects,
        )
    else:
        sensor = OracleQualitativeSensor(
            env,
            occlusion_3d=occ_3d,
            max_visible_objects=ns.max_visible_objects,
        )

    if ns.filter_mode in ("hysteresis", "full_hmm"):
        sensor = FilteredQualitativeSensor(
            sensor,
            cfg=vcfg.perception.filtering,
            filter_mode=ns.filter_mode,
        )

    if ns.filter_mode == "full_hmm":
        resolver: Any = BayesianStateResolver(
            cfg=vcfg.perception.filtering.hmm,
            enable_r1_r3_gating=vcfg.perception.filtering.r1_r3_motion_gating,
        )
    else:
        resolver = ExactViewResolver()

    return sensor, resolver


def build_gt_for_env(
    env: Any,
    start_pose: Pose2D,
    spec: RunSpec,
    square_box_clearance: bool = False,
    gt_cache: Optional[SharedGTCache] = None,
) -> tuple[GTStateGraph, dict[str, Any]]:
    """Compute or fetch cached GTStateGraph + serialized ghost overlay for any environment."""
    ns = spec.normalized()
    key: GTKey = (ns.backend, ns.n_objects, ns.layout, ns.seed, ns.occlusion_3d, ns.max_visible_objects)
    cache = get_shared_gt_cache() if gt_cache is None else gt_cache
    hit = cache.get(key)
    if hit is not None:
        return hit

    objects = dict(env.get_object_positions())
    sc = env.get_sensor_config()
    obstacles = tuple(env.get_obstacles())
    bounds_obj = env.get_room_bounds()
    gt_bounds = (
        None
        if bounds_obj is None
        else (bounds_obj.min_x, bounds_obj.max_x, bounds_obj.min_y, bounds_obj.max_y)
    )
    robot_r = float(env.robot_radius)

    if ns.occlusion_3d:
        free_fn = make_free_space_mask_fn(obstacles, bounds_obj, robot_r, square_box_clearance)
        occ_fn = make_grid_occlusion_fn(env, True)
        n_xy = 56 if ns.n_objects <= 2 else 64
        n_theta = 36 if ns.n_objects <= 2 else 40
        gt = build_reachable_gt_graph(
            objects,
            sc,
            start_pose,
            bounds=gt_bounds,
            free_space_fn=free_fn,
            occlusion_fn=occ_fn,
            n_xy=n_xy,
            n_theta=n_theta,
            min_component_voxels=2 if ns.n_objects >= 4 else 25,
            min_face_voxels=1 if ns.n_objects >= 4 else 8,
            method="grid",
            max_visible_objects=ns.max_visible_objects,
        )
    else:
        gt = build_reachable_gt_graph(
            objects,
            sc,
            start_pose,
            bounds=gt_bounds,
            obstacles=obstacles,
            robot_radius=robot_r,
            square_box_clearance=square_box_clearance,
            method="exact",
            max_visible_objects=ns.max_visible_objects,
        )
    ghost = serialize_gt_ghost(gt)
    cache.put(key, (gt, ghost))
    return (gt, ghost)
