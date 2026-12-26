"""Level 3 — Panda3D headless E2E, occlusion paradox diagnostic, Vis.js bridge & CLI tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from v3.adapters.panda3d_env import (
    Panda3DEnv,
    panda_to_rep103_pose,
    rep103_to_panda_yaw_deg,
    rep103_vel_to_panda_cmd,
)
from v3.agent import SemanticAgent
from v3.controllers import CLFCBFCellController
from v3.demo_runner import main as demo_main
from v3.explorer import ActiveFrontierExplorer
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.planner import SymbolicNavigator
from v3.se2_cells import SE2CellModel
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import LEFT_OF, Pose2D, VelocityCmd, View
from v3.visualizer_bridge import V3VisualizerBridge

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MAP_2OBJ = ROOT_DIR / "config" / "v3_room_2obj.yaml"
MAP_3OBJ = ROOT_DIR / "config" / "v3_room_3obj.yaml"


def test_rep103_panda3d_coordinate_conversion_exact():
    # Panda3D yaw=0 looks along +Y (REP-103 theta = +pi/2)
    p = panda_to_rep103_pose([1.0, 2.0, 0.9], 0.0)
    assert math.isclose(p.theta, math.pi / 2.0, abs_tol=1e-9)
    assert math.isclose(rep103_to_panda_yaw_deg(0.0), -90.0, abs_tol=1e-9)
    assert math.isclose(rep103_to_panda_yaw_deg(math.pi / 2.0), 0.0, abs_tol=1e-9)

    # Pure forward (+vx=1) maps to Panda3D body surge (+y=1)
    cmd_fwd = rep103_vel_to_panda_cmd(VelocityCmd(1.0, 0.0, 0.0), dt=0.1)
    assert np.allclose(cmd_fwd.velocity, [0.0, 1.0, 0.0])
    assert cmd_fwd.body_frame is True

    # Pure left (+vy=1) maps to Panda3D body sway (-x=-1)
    cmd_left = rep103_vel_to_panda_cmd(VelocityCmd(0.0, 1.0, 0.5), dt=0.1)
    assert np.allclose(cmd_left.velocity, [-1.0, 0.0, 0.0])
    assert math.isclose(cmd_left.yaw_delta, math.degrees(0.05), abs_tol=1e-9)


def test_panda3d_2obj_headless_holonomic_and_diff_drive():
    for kin in ("holonomic", "diff_drive"):
        with Panda3DEnv(MAP_2OBJ, kinematics=kin, headless=True, use_graphics=True) as env:
            sensor = OracleQualitativeSensor(env, occlusion_3d=False)
            agent = SemanticAgent(env, sensor)
            cfg = env.get_sensor_config()
            ActiveFrontierExplorer(r_min_est=cfg.r_min, r_max_est=cfg.r_max, probe_reach=3.0).explore(agent)

            bounds = env.get_room_bounds()
            assert bounds is not None
            gt = build_reachable_gt_graph(
                env.get_object_positions(),
                cfg,
                env.start_pose,
                bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
                n_xy=90,
                n_theta=72,
            )
            rep = compare_state_graphs(gt.graph, agent.graph)
            assert rep.node_f1 == 1.0, f"{kin}: Node F1 {rep.node_f1} != 1.0"
            assert rep.edge_f1 == 1.0, f"{kin}: Edge F1 {rep.edge_f1} != 1.0"

            ctrl = CLFCBFCellController(SE2CellModel(cfg), kinematics=kin)
            nav = SymbolicNavigator(agent, ctrl, env, dt=0.05, max_edge_steps=400)
            ids = agent.graph.node_ids()
            for tgt in ids[:3]:
                res = nav.go(lambda nid, _v, t=tgt: nid == t)
                assert res.success, f"{kin}: navigation to {tgt} failed"
                assert res.collisions == 0
            assert env.collision_count == 0, f"{kin}: expected 0 collisions across exploration + navigation"
            # Verify zero physical penetrations inside WorldState across entire trace
            for entry in agent.trace:
                assert not env.world_state.collides_2d(entry.pose.x, entry.pose.y, radius=0.25)


def test_panda3d_3obj_headless_active_exploration_and_navigation():
    with Panda3DEnv(MAP_3OBJ, kinematics="holonomic", headless=True, use_graphics=True) as env:
        sensor = OracleQualitativeSensor(env, occlusion_3d=False)
        agent = SemanticAgent(env, sensor)
        cfg = env.get_sensor_config()
        ActiveFrontierExplorer(
            r_min_est=cfg.r_min,
            r_max_est=cfg.r_max,
            probe_reach=3.2,
            max_stations=24,
            alpha_est=cfg.alpha,
        ).explore(agent)

        bounds = env.get_room_bounds()
        assert bounds is not None
        ws = env.world_state

        def free_fn(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
            mask = np.ones(X.shape, dtype=bool)
            for iy in range(X.shape[0]):
                for ix in range(X.shape[1]):
                    mask[iy, ix] = not ws.collides_2d(float(X[iy, ix]), float(Y[iy, ix]), radius=0.30)
            return mask

        gt = build_reachable_gt_graph(
            env.get_object_positions(),
            cfg,
            env.start_pose,
            bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
            free_space_fn=free_fn,
            n_xy=140,
            n_theta=72,
        )
        rep = compare_state_graphs(gt.graph, agent.graph)
        assert rep.node_f1 == 1.0, f"Panda3D 3-obj Node F1 {rep.node_f1:.3f} != 1.0"
        assert rep.edge_f1 == 1.0, f"Panda3D 3-obj Edge F1 {rep.edge_f1:.3f} != 1.0"
        assert env.collision_count == 0, f"Panda3D 3-obj exploration collisions={env.collision_count} != 0"

        ctrl = CLFCBFCellController(SE2CellModel(cfg), kinematics="holonomic")
        nav = SymbolicNavigator(agent, ctrl, env, dt=0.05, max_edge_steps=350)
        for tgt in agent.graph.node_ids()[:4]:
            res = nav.go(lambda nid, _v, t=tgt: nid == t)
            assert res.success
            assert res.collisions == 0
        assert env.collision_count == 0, f"Panda3D 3-obj total collisions={env.collision_count} != 0"


def test_panda3d_occlusion_3d_paradox_diagnostic():
    """Crossing the line OBJ_A-OBJ_B: occlusion_3d=False gives direct R2 flip; True drops rear object."""
    results = {}
    for occ in (False, True):
        with Panda3DEnv(MAP_2OBJ, kinematics="holonomic", headless=True, use_graphics=False) as env:
            objs = env.get_object_positions()
            pa = np.array(objs["OBJ_A"], dtype=float)
            pb = np.array(objs["OBJ_B"], dtype=float)
            d = pb - pa
            d = d / np.linalg.norm(d)
            n = np.array([-d[1], d[0]])
            mid = pa - 2.2 * d
            start_xy = mid - 0.8 * n
            heading = math.atan2(float(d[1]), float(d[0]))
            env.set_pose(Pose2D(float(start_xy[0]), float(start_xy[1]), heading))
            sensor = OracleQualitativeSensor(env, occlusion_3d=occ)
            agent = SemanticAgent(env, sensor)
            # Translate sideways across collinearity line OBJ_A-OBJ_B while keeping heading pointed at both
            for _ in range(80):
                env_step_cmd = VelocityCmd(0.0, 0.02 / 0.05 * (1.0 if n[1] >= 0 else -1.0), 0.0)
                # Compute body-frame left direction corresponding to world +n
                nx_b = float(n[0] * math.cos(heading) + n[1] * math.sin(heading))
                ny_b = float(-n[0] * math.sin(heading) + n[1] * math.cos(heading))
                agent.step_control(VelocityCmd(0.4 * nx_b, 0.4 * ny_b, 0.0), dt=0.05)
            results[occ] = (agent.graph, agent.events)

    g_no_occ, _ = results[False]
    g_occ, _ = results[True]
    has_r2_no_occ = any(
        w.kind == LEFT_OF for _u, _v, info in g_no_occ.iter_edges() for w in info.walls
    )
    has_r2_occ = any(
        w.kind == LEFT_OF for _u, _v, info in g_occ.iter_edges() for w in info.walls
    )
    assert has_r2_no_occ, "Expected direct R2 left_of edge with occlusion_3d=False"
    assert not has_r2_occ, "Expected rear object dropout to replace direct R2 edge with occlusion_3d=True"


def test_visualizer_bridge_and_demo_runner_cli(tmp_path: Path):
    out_2d = tmp_path / "run_2d"
    rc_2d = demo_main(
        [
            "--backend", "2d",
            "--scenario", "2obj",
            "--explorer", "active_frontier",
            "--controller", "clf_cbf",
            "--output-dir", str(out_2d),
        ]
    )
    assert rc_2d == 0
    for fname in ("state_graph.json", "gt_comparison.json", "telemetry.jsonl", "summary.json"):
        assert (out_2d / fname).exists(), f"Missing {fname} from 2D CLI run"

    out_p3d = tmp_path / "run_p3d"
    rc_p3d = demo_main(
        [
            "--backend", "panda3d",
            "--scenario", "2obj",
            "--explorer", "active_frontier",
            "--controller", "clf_cbf",
            "--headless",
            "--output-dir", str(out_p3d),
        ]
    )
    assert rc_p3d == 0
    summary = json.loads((out_p3d / "summary.json").read_text(encoding="utf-8"))
    assert summary["collisions"] == 0

    # Verify Vis.js bridge serialization styling
    with Panda3DEnv(MAP_2OBJ, headless=True, use_graphics=False) as env:
        agent = SemanticAgent(env, OracleQualitativeSensor(env))
        ActiveFrontierExplorer(r_min_est=1.0, r_max_est=4.2, probe_reach=3.0).explore(agent)
        bridge = V3VisualizerBridge(agent.graph, agent=agent, start_server=False)
        payload = json.loads(bridge.serialize_graph())
        assert len(payload["nodes"]) == 7
        edge_colors = {e["color"] for e in payload["edges"]}
        assert "#C8102E" in edge_colors
        assert "#333333" in edge_colors
        assert "telemetry" in payload
