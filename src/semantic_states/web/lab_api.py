"""Thin stateless cached REST API router powering interactive laboratory Tabs 1-2."""

from __future__ import annotations

import base64
import math
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, HTTPException

from semantic_states.adapters.sim2d import Sim2DBackend
from semantic_states.control import CLFCBFCellController, EgocentricImageController, FaceTargetedFunnel, SE2CellModel
from semantic_states.core.config import load_config
from semantic_states.core.scenarios import list_scenario_presets
from semantic_states.core.types import ConeSensorConfig, ObstacleCircle, Pose2D, RoomBounds, View, Wall
from semantic_states.core.walls import infer_edge_walls
from semantic_states.math.cone import (
    build_scene_state_catalog, compute_analytic_walls_overlay, compute_s1_fiber,
    compute_theta_slice, default_scene_bounds, observe_at_pose,
)
from semantic_states.math.fields import (
    compute_barrier_grids, compute_pose_signed_margins, compute_s1_union_grid,
    eval_barrier_field_np, eval_barrier_field_s1_opt_np, find_witness_pose,
)
from semantic_states.perception import BackendRangeSensor, OracleQualitativeSensor
from semantic_states.planning import DijkstraPlanner, build_state_graph_from_catalog, plan_catalog_path, run_multi_hop, view_from_dict
from semantic_states.web.cache import barrier_grid_cache_key, lab_caches, s1_union_cache_key, scene_cache_key, slice_cache_key
from semantic_states.web.schemas import (
    BarrierCellRequest, FiberRequest, GradientFieldRequest,
    SceneRequest, SliceRequest, TestHopRequest, parse_landmarks,
)

router = APIRouter(prefix="/api/lab", tags=["lab"])


def _get_scene_cached(
    objects: dict[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    bounds: tuple[float, float, float, float],
) -> dict[str, Any]:
    key = scene_cache_key(objects, cfg, bounds)
    return lab_caches.scene.get_or_compute(key, lambda: build_scene_state_catalog(objects, cfg, bounds=bounds))


def _encode_sdf_u8(arr: np.ndarray, span: float = 0.6) -> str:
    norm = np.clip(0.5 + 0.5 * (arr / max(span, 1e-6)), 0.0, 1.0)
    return base64.b64encode(np.round(norm * 255.0).astype(np.uint8).tobytes()).decode("ascii")


def _encode_barrier_payload(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "bounds": raw["bounds"],
        "nx": raw["nx"],
        "ny": raw["ny"],
        "y_order": raw["y_order"],
        "slice_b64": base64.b64encode(raw["slice_u8"].tobytes()).decode("ascii"),
        "sdf_slice_b64": _encode_sdf_u8(raw["exact_sdf"], span=0.6),
        "sdf_beta_b64": _encode_sdf_u8(raw["phi_beta"], span=0.6),
        "sdf_s1_b64": _encode_sdf_u8(raw["s1_sdf"], span=0.6),
        "s1_b64": base64.b64encode(raw["s1_u8"].tobytes()).decode("ascii"),
        "slice_area_m2": raw["slice_area_m2"],
        "s1_area_m2": raw["s1_area_m2"],
        "analytic_center": raw["analytic_center"],
        "max_phi_beta": raw["max_phi_beta"],
    }


def _get_barrier_area_cached(
    objects: dict[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    view: View,
    theta_deg: float,
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    beta: float,
    beta_excl: float,
) -> dict[str, Any]:
    n_theta = load_config().web.node_area_n_theta
    bkey = barrier_grid_cache_key(objects, cfg, view, theta_deg, bounds, nx, ny, beta, beta_excl)

    def _compute() -> dict[str, Any]:
        skey = s1_union_cache_key(objects, cfg, view, bounds, nx, ny, n_theta=n_theta)
        s1_raw = lab_caches.s1_union.get_or_compute(
            skey,
            lambda: compute_s1_union_grid(objects, cfg, view, bounds, nx, ny, n_theta=n_theta),
        )
        raw = compute_barrier_grids(
            objects, cfg, view, math.radians(float(theta_deg)), bounds, nx, ny, beta, beta_excl,
            s1_grid=s1_raw, n_theta=n_theta,
        )
        return _encode_barrier_payload(raw)

    return lab_caches.barrier_grid.get_or_compute(bkey, _compute)


def _resolve_bounds(req_bounds: Optional[list[float]], objects: dict[str, tuple[float, float]], cfg: ConeSensorConfig) -> tuple[float, float, float, float]:
    if req_bounds and len(req_bounds) == 4 and float(req_bounds[1]) > float(req_bounds[0]) and float(req_bounds[3]) > float(req_bounds[2]):
        return (float(req_bounds[0]), float(req_bounds[1]), float(req_bounds[2]), float(req_bounds[3]))
    return default_scene_bounds(objects, cfg)


def _format_wall_label(w: Wall) -> str:
    return f"{w.kind}({w.a}{',' + w.b if w.b else ''})"


@router.get("/scenarios")
def get_scenarios() -> dict[str, Any]:
    return {"scenarios": list_scenario_presets()}


@router.post("/cone/scene")
def post_cone_scene(req: SceneRequest) -> dict[str, Any]:
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    b = _resolve_bounds(req.bounds, objects, cfg)
    cat = _get_scene_cached(objects, cfg, b)
    pose = Pose2D(float(req.qx), float(req.qy), math.radians(float(req.theta_deg)))
    return {
        "bounds": cat["bounds"],
        "graph": {"nodes": cat["nodes"], "edges": cat["edges"]},
        "view_key_to_node": cat["view_key_to_node"],
        "walls_overlay": compute_analytic_walls_overlay(objects, cfg, pose, bounds=b),
    }


@router.post("/cone/slice")
def post_cone_slice(req: SliceRequest) -> dict[str, Any]:
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    theta_deg_r = round(float(req.theta_deg), 1)
    theta_rad = math.radians(theta_deg_r)
    b = _resolve_bounds(req.bounds, objects, cfg)
    cat = _get_scene_cached(objects, cfg, b)
    sk = slice_cache_key(objects, cfg, b, theta_deg_r, req.nx, req.ny)

    def _compute_slice() -> dict[str, Any]:
        raw = compute_theta_slice(objects, cfg, theta_rad, bounds=b, nx=int(req.nx), ny=int(req.ny), catalog=cat)
        grid_u16 = raw.pop("label_grid_u16")
        raw["label_grid_b64"] = base64.b64encode(grid_u16.astype("<u2").tobytes()).decode("ascii")
        return raw

    out = dict(lab_caches.slice.get_or_compute(sk, _compute_slice))
    if req.qx is not None and req.qy is not None:
        out["probe"] = compute_pose_signed_margins(objects, Pose2D(req.qx, req.qy, theta_rad), cfg, catalog=cat)
    return out


@router.post("/cone/fiber")
def post_cone_fiber(req: FiberRequest) -> dict[str, Any]:
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    cat = _get_scene_cached(objects, cfg, default_scene_bounds(objects, cfg))
    fiber = compute_s1_fiber(objects, float(req.qx), float(req.qy), cfg)
    v2n, nodes = cat["view_key_to_node"], cat["nodes"]
    for sec in fiber["sectors"]:
        nid = v2n.get(sec["view_key"])
        if nid is not None:
            sec["node_id"], sec["letter"], sec["level"] = nid, nodes[nid]["letter"], nodes[nid]["level"]
        else:
            sec["node_id"], sec["letter"] = -1, ("∅" if not sec["visible"] else "?")
    fiber["probe"] = compute_pose_signed_margins(objects, Pose2D(req.qx, req.qy, math.radians(float(req.theta_deg))), cfg, catalog=cat)
    return fiber


@router.post("/barriers/cell")
def post_barriers_cell(req: BarrierCellRequest) -> dict[str, Any]:
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    b = _resolve_bounds(req.bounds, objects, cfg)
    cat = _get_scene_cached(objects, cfg, b)
    if req.node_id < 0 or req.node_id >= len(cat["nodes"]):
        raise HTTPException(status_code=404, detail=f"Unknown node_id {req.node_id}")
    nd = cat["nodes"][req.node_id]
    res = dict(_get_barrier_area_cached(objects, cfg, view_from_dict(nd["view"]), req.theta_deg, b, req.nx, req.ny, req.beta, req.beta_excl))
    res["node_id"], res["letter"] = req.node_id, nd["letter"]
    return res


@router.post("/barriers/gradient")
def post_barriers_gradient(req: GradientFieldRequest) -> dict[str, Any]:
    app_cfg = load_config()
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    scene_b = default_scene_bounds(objects, cfg)
    req_b = _resolve_bounds(req.bounds, objects, cfg)
    cat = _get_scene_cached(objects, cfg, scene_b)
    if req.src_node < 0 or req.src_node >= len(cat["nodes"]):
        raise HTTPException(status_code=404, detail=f"Unknown src_node {req.src_node}")

    src_view = view_from_dict(cat["nodes"][req.src_node]["view"])
    theta_rad = math.radians(float(req.theta_deg))
    grad_theta_mode = "s1_opt" if req.grad_theta_mode == "s1_opt" else "fixed"
    cm = SE2CellModel(cfg, beta=req.beta, beta_excl=req.beta_excl)
    stage = ("open_gate" if (req.dst_node is not None and req.dst_node != req.src_node) else "centre") if req.stage == "auto" else req.stage

    obs_r = app_cfg.scenarios.default_obstacle_radius
    clearance = app_cfg.obstacle_clearance
    room = RoomBounds(*scene_b)
    obs = [ObstacleCircle(oid, xy[0], xy[1], obs_r) for oid, xy in objects.items()]
    sim_geom = Sim2DBackend(world=objects, sensor_config=cfg, start_pose=Pose2D(0.0, 0.0, theta_rad), obstacles=obs, room_bounds=room, robot_radius=app_cfg.sensor.robot_radius, range_num_beams=app_cfg.range_sensor.num_beams, range_max_range=app_cfg.range_sensor.max_range)

    gate_label, pre_pose_ser, face_pose_ser, post_pose_ser = "", None, None, None
    dst_area, hop_dst_view, gate_wall, gate_case, gate_sign_u = None, None, None, "", 1
    planned_path = [req.src_node]
    bnx, bny = app_cfg.web.barrier_grid_nx, app_cfg.web.barrier_grid_ny

    if stage == "open_gate" and req.dst_node is not None and 0 <= req.dst_node < len(cat["nodes"]) and req.dst_node != req.src_node:
        if req.include_areas:
            dst_view = view_from_dict(cat["nodes"][req.dst_node]["view"])
            dst_area = _get_barrier_area_cached(objects, cfg, dst_view, req.theta_deg, scene_b, bnx, bny, req.beta, req.beta_excl)
        path_opt = plan_catalog_path(cat, req.src_node, req.dst_node, rot_cost=app_cfg.controllers.rot_cost, trans_cost=app_cfg.controllers.trans_cost)
        if path_opt is None or len(path_opt) < 2:
            stage, gate_label = "centre", "nessun percorso"
        else:
            planned_path = path_opt
            hop_dst_view = view_from_dict(cat["nodes"][planned_path[1]]["view"])
            ref_pose = find_witness_pose(objects, cfg, scene_b, src_view, theta_rad, cat)
            prob = cm.build_face_problem(sim_geom, src_view, hop_dst_view, infer_edge_walls(src_view, hop_dst_view), ref_pose)
            if prob.case == "fallback":
                stage, gate_label = "centre", "nessun muro diretto"
            else:
                gate_wall, gate_case, gate_sign_u = prob.gate_wall, prob.case, prob.gate_term.sign
                g_txt = _format_wall_label(prob.gate_wall)
                gate_label = f"hop 1/{len(planned_path) - 1}: {g_txt}" if len(planned_path) > 2 else g_txt
                pre_pose_ser = [round(prob.pre_pose.x, 3), round(prob.pre_pose.y, 3), round(prob.pre_pose.theta, 3)]
                face_pose_ser = [round(prob.face_pose.x, 3), round(prob.face_pose.y, 3), round(prob.face_pose.theta, 3)]
                post_pose_ser = [round(prob.post_pose.x, 3), round(prob.post_pose.y, 3), round(prob.post_pose.theta, 3)]
    else:
        stage = "centre"

    src_area = _get_barrier_area_cached(objects, cfg, src_view, req.theta_deg, scene_b, bnx, bny, req.beta, req.beta_excl) if req.include_areas else None
    gn = int(req.grid_n)
    pad_x = min(0.25, 0.04 * max(req_b[1] - req_b[0], 1e-6))
    pad_y = min(0.25, 0.04 * max(req_b[3] - req_b[2], 1e-6))
    xs = np.linspace(req_b[0] + pad_x, req_b[1] - pad_x, gn, dtype=np.float64)
    ys = np.linspace(req_b[2] + pad_y, req_b[3] - pad_y, gn, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    field_kw = dict(stage=stage, dst_view=hop_dst_view, gate_wall=gate_wall, gate_case=gate_case, gate_sign_u=gate_sign_u, room_bounds=scene_b, clearance=clearance, obstacle_radius=obs_r)

    if grad_theta_mode == "s1_opt":
        phi_arr, gx_arr, gy_arr, gt_arr, th_opt_arr = eval_barrier_field_s1_opt_np(
            objects, cfg, src_view, X, Y, req.beta, req.beta_excl, n_theta=app_cfg.web.s1_opt_n_theta, **field_kw
        )
    else:
        phi_arr, gx_arr, gy_arr, gt_arr = eval_barrier_field_np(objects, cfg, src_view, X, Y, theta_rad, req.beta, req.beta_excl, **field_kw)
        th_opt_arr = None

    arrows = []
    for iy in range(gn):
        for ix in range(gn):
            phi_v = float(phi_arr[iy, ix])
            item = {"x": round(float(xs[ix]), 3), "y": round(float(ys[iy]), 3), "gx": round(float(gx_arr[iy, ix]), 4), "gy": round(float(gy_arr[iy, ix]), 4), "gth": round(float(gt_arr[iy, ix]), 4), "phi": round(phi_v, 3), "inside": bool(phi_v >= -0.02)}
            if th_opt_arr is not None:
                item["theta_opt_deg"] = round(math.degrees(float(th_opt_arr[iy, ix])), 1)
            arrows.append(item)

    return {
        "stage": stage, "grad_theta_mode": grad_theta_mode, "src_node": req.src_node, "dst_node": req.dst_node,
        "planned_path": planned_path, "planned_letters": [cat["nodes"][i]["letter"] for i in planned_path],
        "theta_deg": round(float(req.theta_deg), 1), "gate_label": gate_label,
        "pre_pose": pre_pose_ser, "face_pose": face_pose_ser, "post_pose": post_pose_ser,
        "bounds": list(req_b), "scene_bounds": list(scene_b), "grid_n": gn, "arrows": arrows,
        "src_area": src_area, "dst_area": dst_area,
    }


@router.post("/control/test_hop")
def post_control_test_hop(req: TestHopRequest) -> dict[str, Any]:
    app_cfg = load_config()
    objects = parse_landmarks(req.landmarks)
    cfg = req.cone.to_config()
    b = default_scene_bounds(objects, cfg)
    cat = _get_scene_cached(objects, cfg, b)
    if not (0 <= req.src_node < len(cat["nodes"]) and 0 <= req.dst_node < len(cat["nodes"])):
        raise HTTPException(status_code=404, detail="Invalid src_node or dst_node")

    src_nd, dst_nd = cat["nodes"][req.src_node], cat["nodes"][req.dst_node]
    src_view = view_from_dict(src_nd["view"])
    theta_rad = math.radians(float(req.theta_deg))
    kin = "diff_drive" if req.kinematics == "diff_drive" else "holonomic"

    g, id_map = build_state_graph_from_catalog(cat)
    rev_map = {v: k for k, v in id_map.items()}
    planner = DijkstraPlanner(g, rot_cost=app_cfg.controllers.rot_cost, trans_cost=app_cfg.controllers.trans_cost)
    g_start, g_goal = id_map[req.src_node], id_map[req.dst_node]

    if planner.plan(g_start, lambda nid, _v: nid == g_goal) is None:
        return {
            "ok": False, "reached_target": False, "controller": req.controller, "kinematics": kin,
            "src_node": req.src_node, "dst_node": req.dst_node, "src_letter": src_nd["letter"], "dst_letter": dst_nd["letter"],
            "planned_path": [], "planned_letters": [], "visited_letters": [src_nd["letter"]], "hops_executed": 0,
            "gate_label": "nessun percorso", "steps": 0, "collisions": 0, "min_clearance": None, "stalled": True, "frames": [],
        }

    start_pose: Optional[Pose2D] = None
    if req.start_pose and len(req.start_pose) >= 3:
        cand = Pose2D(float(req.start_pose[0]), float(req.start_pose[1]), float(req.start_pose[2]))
        if observe_at_pose(objects, cand, cfg)[0] == src_view:
            start_pose = cand
    if start_pose is None:
        start_pose = find_witness_pose(objects, cfg, b, src_view, theta_rad, cat)

    obs_r, robot_r = app_cfg.scenarios.default_obstacle_radius, app_cfg.sensor.robot_radius
    obs = [ObstacleCircle(oid, xy[0], xy[1], obs_r) for oid, xy in objects.items()]
    backend = Sim2DBackend(world=objects, sensor_config=cfg, start_pose=start_pose, kinematics=kin, obstacles=obs, room_bounds=RoomBounds(*b), robot_radius=robot_r, range_num_beams=app_cfg.range_sensor.num_beams, range_max_range=app_cfg.range_sensor.max_range)
    sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
    rng_ad = BackendRangeSensor(backend, default_max_range=app_cfg.range_sensor.max_range)
    cm = SE2CellModel(cfg, beta=req.beta, beta_excl=app_cfg.controllers.beta_excl)

    if req.controller == "funnel":
        ctrl, geom = FaceTargetedFunnel(cm, robot_radius=robot_r, range_sensor=rng_ad), backend
    elif req.controller == "egocentric":
        ctrl, geom = EgocentricImageController(cfg, kinematics=kin, robot_radius=robot_r, range_sensor=rng_ad, sensor=sensor), None
    else:
        ctrl, geom = CLFCBFCellController(cm, kinematics=kin, robot_radius=robot_r, range_sensor=rng_ad), backend

    res = run_multi_hop(g, planner, g_start, g_goal, backend, sensor, ctrl, geometry=geom, dt=app_cfg.sensor.dt, max_steps=int(req.max_steps), center_at_goal=bool(req.center_at_goal), record_frames=True)
    planned_path = [rev_map[nid] for nid in res.planned_nodes]
    planned_letters = [cat["nodes"][i]["letter"] for i in planned_path]
    visited_letters = [cat["nodes"][rev_map[nid]]["letter"] for nid in res.visited_nodes]
    ref_walls = res.first_walls if len(planned_path) == 2 else res.last_walls
    gate_lbl = ", ".join(_format_wall_label(w) for w in ref_walls if w.a) or "—"
    if len(planned_path) > 2:
        gate_lbl = f"{' → '.join(planned_letters)} ({len(planned_path) - 1} hop)"

    return {
        "ok": res.ok, "reached_target": res.reached_target, "controller": req.controller, "kinematics": kin,
        "src_node": req.src_node, "dst_node": req.dst_node, "src_letter": src_nd["letter"], "dst_letter": dst_nd["letter"],
        "planned_path": planned_path, "planned_letters": planned_letters, "visited_letters": visited_letters,
        "hops_executed": res.hops_executed, "gate_label": gate_lbl, "steps": res.steps, "collisions": res.collisions,
        "min_clearance": res.min_clearance, "stalled": res.stalled, "frames": res.frames,
    }
