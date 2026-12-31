"""Unified CLI entrypoint for Semantic States v4 (Fase 0 subcommands)."""

from __future__ import annotations

import argparse
import json
import math
from typing import Optional, Sequence

from semantic_states import __version__
from semantic_states.adapters import create_backend
from semantic_states.control import (
    CLFCBFCellController,
    EgocentricImageController,
    FaceTargetedFunnel,
    SE2CellModel,
    run_single_hop,
)
from semantic_states.core.config import load_config
from semantic_states.core.scenarios import generate_2d_scenario, load_scenario_preset
from semantic_states.core.types import ConeSensorConfig, Pose2D, VelocityCmd
from semantic_states.evaluation import build_exact_arrangement_plan
from semantic_states.math.barriers import cell_potential_with_grad
from semantic_states.math.combinatorics import analyze_qsr_geometry
from semantic_states.math.cone import (
    compute_s1_fiber,
    g_max_with_grad,
    g_min_with_grad,
    g_minus_with_grad,
    g_plus_with_grad,
    observe_at_pose,
)
from semantic_states.perception import BackendRangeSensor, OracleQualitativeSensor, raycast_scan_cfg


def _cmd_inspect_cone(args: argparse.Namespace) -> int:
    cfg = ConeSensorConfig(
        r_min=float(args.r_min),
        r_max=float(args.r_max),
        alpha=math.radians(float(args.alpha_deg)),
    )
    pose = Pose2D(float(args.qx), float(args.qy), math.radians(float(args.theta_deg)))
    test_pts = [
        ("front_mid", (pose.x + 0.5 * (cfg.r_min + cfg.r_max) * math.cos(pose.theta), pose.y + 0.5 * (cfg.r_min + cfg.r_max) * math.sin(pose.theta))),
        ("near_edge", (pose.x + cfg.r_min * math.cos(pose.theta), pose.y + cfg.r_min * math.sin(pose.theta))),
        ("far_edge", (pose.x + cfg.r_max * math.cos(pose.theta), pose.y + cfg.r_max * math.sin(pose.theta))),
        ("left_ray", (pose.x + 2.0 * math.cos(pose.theta + cfg.alpha), pose.y + 2.0 * math.sin(pose.theta + cfg.alpha))),
        ("right_ray", (pose.x + 2.0 * math.cos(pose.theta - cfg.alpha), pose.y + 2.0 * math.sin(pose.theta - cfg.alpha))),
    ]
    samples = []
    for label, pt in test_pts:
        samples.append(
            {
                "label": label,
                "point": [round(pt[0], 4), round(pt[1], 4)],
                "g_max": round(g_max_with_grad(pt, pose, cfg)[0], 4),
                "g_min": round(g_min_with_grad(pt, pose, cfg)[0], 4),
                "g_plus": round(g_plus_with_grad(pt, pose, cfg)[0], 4),
                "g_minus": round(g_minus_with_grad(pt, pose, cfg)[0], 4),
            }
        )
    payload = {
        "command": "inspect-cone",
        "sensor": {"r_min": cfg.r_min, "r_max": cfg.r_max, "alpha_deg": float(args.alpha_deg)},
        "pose": {"x": pose.x, "y": pose.y, "theta_deg": float(args.theta_deg)},
        "samples": samples,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_inspect_fiber(args: argparse.Namespace) -> int:
    sc = load_scenario_preset(args.preset)
    cfg = sc["sensor_config"]
    if args.r_min is not None or args.r_max is not None or args.alpha_deg is not None:
        cfg = ConeSensorConfig(
            r_min=float(args.r_min if args.r_min is not None else cfg.r_min),
            r_max=float(args.r_max if args.r_max is not None else cfg.r_max),
            alpha=math.radians(float(args.alpha_deg if args.alpha_deg is not None else math.degrees(cfg.alpha))),
        )
    qx = float(args.qx if args.qx is not None else sc["start_pose"].x)
    qy = float(args.qy if args.qy is not None else sc["start_pose"].y)
    fiber = compute_s1_fiber(sc["world"], qx, qy, cfg)
    fiber["preset"] = args.preset
    print(json.dumps(fiber, indent=2))
    return 0


def _cmd_sim_smoke(args: argparse.Namespace) -> int:
    backend = create_backend(
        backend=args.backend,
        preset=args.preset,
        kinematics=args.kinematics,
        headless=True,
        use_graphics=False,
        occlusion_3d=bool(args.occlusion_3d),
    )
    try:
        steps = int(args.steps)
        dt = float(args.dt)
        st = backend.step_velocity(VelocityCmd(0.25, 0.0, 0.2), dt)
        for _ in range(max(0, steps - 1)):
            st = backend.step_velocity(VelocityCmd(0.25, 0.0, 0.2), dt)
        estop_st = backend.emergency_stop()
        payload = {
            "command": "sim-smoke",
            "backend": args.backend,
            "preset": args.preset,
            "capabilities": {
                "backend_kind": backend.capabilities.backend_kind,
                "kinematics": backend.capabilities.kinematics,
                "supports_gt_pose": backend.capabilities.supports_gt_pose,
                "supports_occlusion_3d": backend.capabilities.supports_occlusion_3d,
            },
            "steps": steps,
            "odom_pose": [round(st.odom_pose.x, 4), round(st.odom_pose.y, 4), round(st.odom_pose.theta, 4)],
            "gt_pose": [round(st.gt_pose.x, 4), round(st.gt_pose.y, 4), round(st.gt_pose.theta, 4)] if st.gt_pose else None,
            "num_detections": len(st.visual_obs.detections) if st.visual_obs else 0,
            "has_range_scan": st.range_scan is not None,
            "estop_active": estop_st.estop_active,
        }
        print(json.dumps(payload, indent=2))
    finally:
        backend.close()
    return 0


def _cmd_inspect_barriers(args: argparse.Namespace) -> int:
    sc = load_scenario_preset(args.preset)
    objects = sc["world"]
    cfg = sc["sensor_config"]
    qx = float(args.qx if args.qx is not None else sc["start_pose"].x)
    qy = float(args.qy if args.qy is not None else sc["start_pose"].y)
    theta_rad = math.radians(float(args.theta_deg if args.theta_deg is not None else math.degrees(sc["start_pose"].theta)))
    pose = Pose2D(qx, qy, theta_rad)
    view, _dets = observe_at_pose(objects, pose, cfg)
    beta = float(args.beta)
    beta_excl = float(args.beta_excl)

    phi, grad = cell_potential_with_grad(objects, view, pose, cfg, beta=beta, beta_excl=beta_excl)
    eps = 1e-6
    gx_fd = (
        cell_potential_with_grad(objects, view, Pose2D(pose.x + eps, pose.y, pose.theta), cfg, beta=beta, beta_excl=beta_excl)[0]
        - cell_potential_with_grad(objects, view, Pose2D(pose.x - eps, pose.y, pose.theta), cfg, beta=beta, beta_excl=beta_excl)[0]
    ) / (2.0 * eps)
    gy_fd = (
        cell_potential_with_grad(objects, view, Pose2D(pose.x, pose.y + eps, pose.theta), cfg, beta=beta, beta_excl=beta_excl)[0]
        - cell_potential_with_grad(objects, view, Pose2D(pose.x, pose.y - eps, pose.theta), cfg, beta=beta, beta_excl=beta_excl)[0]
    ) / (2.0 * eps)
    gt_fd = (
        cell_potential_with_grad(objects, view, Pose2D(pose.x, pose.y, pose.theta + eps), cfg, beta=beta, beta_excl=beta_excl)[0]
        - cell_potential_with_grad(objects, view, Pose2D(pose.x, pose.y, pose.theta - eps), cfg, beta=beta, beta_excl=beta_excl)[0]
    ) / (2.0 * eps)
    max_err = max(abs(grad[0] - gx_fd), abs(grad[1] - gy_fd), abs(grad[2] - gt_fd))

    payload = {
        "command": "inspect-barriers",
        "preset": args.preset,
        "pose": [round(pose.x, 4), round(pose.y, 4), round(math.degrees(pose.theta), 2)],
        "beta": beta,
        "beta_excl": beta_excl,
        "visible": sorted(view.visible),
        "phi_beta": round(phi, 6),
        "grad_analytic": [round(c, 6) for c in grad],
        "grad_finite_diff": [round(gx_fd, 6), round(gy_fd, 6), round(gt_fd, 6)],
        "max_grad_error": float(f"{max_err:.3e}"),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_test_hop(args: argparse.Namespace) -> int:
    backend = create_backend(
        backend=args.backend,
        preset=args.preset,
        kinematics=args.kinematics,
        headless=True,
        use_graphics=False,
        occlusion_3d=bool(args.occlusion_3d),
    )
    try:
        cfg = backend.get_sensor_config()
        objects = backend.get_object_positions()
        bounds_obj = backend.get_room_bounds()
        b_tup = None if bounds_obj is None else (bounds_obj.min_x, bounds_obj.max_x, bounds_obj.min_y, bounds_obj.max_y)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=bool(args.occlusion_3d))
        plan = build_exact_arrangement_plan(
            objects=objects,
            sensor_config=cfg,
            start_pose=backend.start_pose,
            bounds=b_tup,
            obstacles=tuple(backend.get_obstacles()),
            robot_radius=backend.robot_radius,
        )
        gt = plan.gt.graph

        # Pick a clean non-empty state u and adjacent relation/visibility neighbor v
        src_nid = None
        dst_nid = None
        edge_walls = ()
        for u, v, info in sorted(gt.iter_edges(), key=lambda x: (-len(gt.view_of(x[0]).visible), x[0], x[1])):
            zu = gt.view_of(u)
            zv = gt.view_of(v)
            if len(zu.visible) >= 2 and len(zv.visible) >= 2:
                src_nid, dst_nid, edge_walls = u, v, tuple(sorted(info.walls))
                break
        if src_nid is None:
            for u, v, info in gt.iter_edges():
                src_nid, dst_nid, edge_walls = u, v, tuple(sorted(info.walls))
                break
        assert src_nid is not None and dst_nid is not None
        src_view = gt.view_of(src_nid)
        dst_view = gt.view_of(dst_nid)

        # Find interior witness pose for src_view
        witness = backend.start_pose
        best_area = -1.0
        for pt, f_area, _rv, views in plan.face_stations:
            if src_view in views and f_area > best_area:
                qx, qy = float(pt[0]), float(pt[1])
                fib = compute_s1_fiber(objects, qx, qy, cfg)
                for sec in fib["sectors"]:
                    if set(sec["visible"]) == set(src_view.visible):
                        v_chk, _ = observe_at_pose(objects, Pose2D(qx, qy, math.radians(sec["mid_deg"])), cfg)
                        if v_chk == src_view:
                            witness = Pose2D(qx, qy, math.radians(sec["mid_deg"]))
                            best_area = f_area
                            break
        backend.set_gt_pose(witness)

        cm = SE2CellModel(cfg, beta=8.0, beta_excl=14.0)
        rng_adapter = BackendRangeSensor(backend, default_max_range=load_config().range_sensor.max_range)
        if args.controller == "funnel":
            ctrl = FaceTargetedFunnel(cm, robot_radius=backend.robot_radius, range_sensor=rng_adapter)
            geom = backend
        elif args.controller == "clf_cbf":
            ctrl = CLFCBFCellController(cm, kinematics=args.kinematics, robot_radius=backend.robot_radius, range_sensor=rng_adapter)
            geom = backend
        else:
            ctrl = EgocentricImageController(cfg, kinematics=args.kinematics, robot_radius=backend.robot_radius, range_sensor=rng_adapter, sensor=sensor)
            geom = None

        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=edge_walls,
            geometry=geom,
            dt=0.05,
            max_steps=int(args.max_steps),
        )
        payload = {
            "command": "test-hop",
            "ok": res["success"],
            "reached_target": res["reached_target"],
            "controller": args.controller,
            "kinematics": args.kinematics,
            "backend": args.backend,
            "preset": args.preset,
            "src_letter": gt.node_letter(src_nid),
            "dst_letter": gt.node_letter(dst_nid),
            "wall": [[w.kind, w.a, w.b] for w in edge_walls],
            "steps": res["steps"],
            "collisions": res["collisions"],
            "min_clearance": res["min_clearance"],
            "stalled": res["stalled"],
        }
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        backend.close()


def _cmd_qsr_geometry(args: argparse.Namespace) -> int:
    cfg = load_config()
    preset = str(args.preset)
    if preset.startswith("random_"):
        n_str = preset.split("_", 1)[1]
        n_obj = int(n_str)
        sc = generate_2d_scenario(n_objects=n_obj, layout="random", seed=int(args.seed))
    else:
        sc = load_scenario_preset(preset)

    r_nyq = float(args.r_nyquist if args.r_nyquist is not None else cfg.qsr.r_nyquist)
    deg_tol = float(args.degeneracy_tol if args.degeneracy_tol is not None else cfg.qsr.degeneracy_tol)
    res = analyze_qsr_geometry(
        sc["world"],
        r_nyquist=r_nyq,
        degeneracy_tol=deg_tol,
        collinear_tol=cfg.qsr.collinear_tol,
        cocircular_tol_m=cfg.qsr.cocircular_tol_m,
        cocircular_angle_tol_deg=cfg.qsr.cocircular_angle_tol_deg,
    )
    actual = res["actual"]
    theo = res["theoretical"]
    payload = {
        "command": "qsr-geometry",
        "preset": preset,
        "n_objects": res["n_objects"],
        "r_nyquist": r_nyq,
        "degeneracy_tol": deg_tol,
        "bounds": [round(float(v), 4) for v in res["bounds"]],
        "F_L": actual["F_L"],
        "F_F": actual["F_F"],
        "F_LF": actual["F_LF"],
        "syntactic_pairs": theo["syntactic_pairs"],
        "realizable_fraction": round(actual["realizable_fraction"], 6),
        "fiber_bound_o_n5": actual["fiber_bound_o_n5"],
        "theoretical": theo,
        "actual": actual,
        "nyquist": res["nyquist"],
        "degeneracies": res["degeneracies"],
        "n4_diagnostics": res["n4_diagnostics"],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    import uvicorn

    from semantic_states.web.server import create_app

    cfg = load_config()
    host = args.host or cfg.web.host
    port = int(args.port or cfg.web.port)
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semantic-states",
        description=f"Semantic States v{__version__} — QSR Active Exploration CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cone = sub.add_parser("inspect-cone", help="Inspect analytical truncated-cone wall margins.")
    p_cone.add_argument("--r-min", type=float, default=1.0)
    p_cone.add_argument("--r-max", type=float, default=4.2)
    p_cone.add_argument("--alpha-deg", type=float, default=45.0)
    p_cone.add_argument("--qx", type=float, default=0.0)
    p_cone.add_argument("--qy", type=float, default=0.0)
    p_cone.add_argument("--theta-deg", type=float, default=0.0)
    p_cone.set_defaults(func=_cmd_inspect_cone)

    p_fib = sub.add_parser("inspect-fiber", help="Compute analytical S^1 visibility fiber above q*.")
    p_fib.add_argument("--preset", type=str, default="2obj")
    p_fib.add_argument("--qx", type=float, default=None)
    p_fib.add_argument("--qy", type=float, default=None)
    p_fib.add_argument("--r-min", type=float, default=None)
    p_fib.add_argument("--r-max", type=float, default=None)
    p_fib.add_argument("--alpha-deg", type=float, default=None)
    p_fib.set_defaults(func=_cmd_inspect_fiber)

    p_smk = sub.add_parser("sim-smoke", help="Run a short smoke test on a RobotBackend adapter.")
    p_smk.add_argument("--backend", choices=["sim2d", "panda3d", "ros2_mock"], default="sim2d")
    p_smk.add_argument("--preset", type=str, default="2obj")
    p_smk.add_argument("--kinematics", choices=["holonomic", "diff_drive"], default="holonomic")
    p_smk.add_argument("--occlusion-3d", action="store_true")
    p_smk.add_argument("--steps", type=int, default=5)
    p_smk.add_argument("--dt", type=float, default=0.05)
    p_smk.set_defaults(func=_cmd_sim_smoke)

    p_bar = sub.add_parser("inspect-barriers", help="Evaluate smooth soft-min Phi_beta and verify analytic gradient.")
    p_bar.add_argument("--preset", type=str, default="2obj")
    p_bar.add_argument("--beta", type=float, default=8.0)
    p_bar.add_argument("--beta-excl", type=float, default=14.0)
    p_bar.add_argument("--qx", type=float, default=None)
    p_bar.add_argument("--qy", type=float, default=None)
    p_bar.add_argument("--theta-deg", type=float, default=None)
    p_bar.set_defaults(func=_cmd_inspect_barriers)

    p_hop = sub.add_parser("test-hop", help="Run a controlled single-hop wall crossing test.")
    p_hop.add_argument("--controller", choices=["funnel", "clf_cbf", "egocentric"], default="egocentric")
    p_hop.add_argument("--kinematics", choices=["holonomic", "diff_drive"], default="holonomic")
    p_hop.add_argument("--backend", choices=["sim2d", "panda3d"], default="sim2d")
    p_hop.add_argument("--preset", type=str, default="2obj")
    p_hop.add_argument("--occlusion-3d", action="store_true")
    p_hop.add_argument("--max-steps", type=int, default=260)
    p_hop.set_defaults(func=_cmd_test_hop)

    p_qgeo = sub.add_parser("qsr-geometry", help="Analyze QSR combinatorial arrangements, Nyquist r_in, and n=4 diagnostics.")
    p_qgeo.add_argument(
        "--preset",
        type=str,
        default="worked_n3",
        help="Scenario preset (e.g. worked_n3, obtuse_3, equilateral_3, convex_4, interior_4, cocircular_4, random_5).",
    )
    p_qgeo.add_argument("--r-nyquist", type=float, default=None)
    p_qgeo.add_argument("--degeneracy-tol", type=float, default=None)
    p_qgeo.add_argument("--seed", type=int, default=0)
    p_qgeo.set_defaults(func=_cmd_qsr_geometry)

    p_web = sub.add_parser("web", help="Launch the FastAPI Web UI (Tabs 1-7).")
    p_web.add_argument("--host", type=str, default=None)
    p_web.add_argument("--port", type=int, default=None)
    p_web.set_defaults(func=_cmd_web)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = ["build_parser", "main"]
