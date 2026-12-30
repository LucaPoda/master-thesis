"""Benchmarks & correctness tests for the 3 new 100% metric-free explorers (v3.1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from v3.adapters.sim2d_env import Sim2DEnv
from v3.agent import SemanticAgent
from v3.explorer import ActiveFrontierExplorer, SweepAndProbe, star_vertices
from v3.explorers_advanced import (
    LandmarkOrbitExplorer,
    TopometricNBVExplorer,
    UnexploredPortExplorer,
)
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.se2_cells import obstacle_signed_distance, room_bound_signed_distances
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import ConeSensorConfig, ObstacleBox, ObstacleCircle, Pose2D, RoomBounds

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _make_2d_env(scenario: str):
    if scenario == "2obj":
        world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
        cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
        start = Pose2D(0.0, -1.8, 0.0)
        obs = [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
        bounds = RoomBounds(-5.5, 5.5, -5.0, 5.5)
    else:
        world = {"A": (-1.2, 0.2), "B": (1.0, 1.1), "C": (0.1, -0.6)}
        cfg = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
        start = Pose2D(0.0, -2.5, 0.0)
        obs = [
            ObstacleCircle("A", -1.2, 0.2, 0.22),
            ObstacleCircle("B", 1.0, 1.1, 0.22),
            ObstacleCircle("C", 0.1, -0.6, 0.22),
        ]
        bounds = RoomBounds(-6.0, 6.0, -5.5, 6.0)
    env = Sim2DEnv(world=world, sensor_config=cfg, start_pose=start, obstacles=obs, room_bounds=bounds)
    return env, cfg, start, obs, bounds


def _make_free_fn(obs, bounds, robot_r=0.30, sq_box=False):
    def free_fn(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        mask = (
            (X >= bounds.min_x + robot_r)
            & (X <= bounds.max_x - robot_r)
            & (Y >= bounds.min_y + robot_r)
            & (Y <= bounds.max_y - robot_r)
        )
        for o in obs:
            if isinstance(o, ObstacleCircle):
                mask &= ((X - o.x) ** 2 + (Y - o.y) ** 2) >= (o.radius + robot_r) ** 2
            elif isinstance(o, ObstacleBox):
                if sq_box:
                    inside = (
                        (X > o.min_x - robot_r)
                        & (X < o.max_x + robot_r)
                        & (Y > o.min_y - robot_r)
                        & (Y < o.max_y + robot_r)
                    )
                    mask &= ~inside
                else:
                    cx = np.clip(X, o.min_x, o.max_x)
                    cy = np.clip(Y, o.min_y, o.max_y)
                    mask &= ((X - cx) ** 2 + (Y - cy) ** 2) >= robot_r**2
        return mask

    return free_fn


@pytest.mark.parametrize(
    "cls",
    [LandmarkOrbitExplorer, UnexploredPortExplorer, TopometricNBVExplorer],
)
@pytest.mark.parametrize("scenario", ["2obj", "3obj"])
def test_advanced_metric_free_explorers_2d_100pct_zero_col(cls, scenario):
    env, cfg, start, obs, bounds = _make_2d_env(scenario)
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)
    agent = SemanticAgent(env, sensor)
    exp = cls(
        r_min_est=cfg.r_min,
        r_max_est=cfg.r_max,
        alpha_est=cfg.alpha,
        min_obstacle_clearance=0.65,
    )
    rep = exp.explore(agent)

    n_xy = 100 if scenario == "2obj" else 120
    gt = build_reachable_gt_graph(
        env.get_object_positions(),
        cfg,
        start,
        bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
        free_space_fn=_make_free_fn(obs, bounds),
        n_xy=n_xy,
        n_theta=72,
    )
    cmp = compare_state_graphs(gt.graph, agent.graph)

    print(
        f"[{cls.__name__} | 2D {scenario}] steps={rep.steps}, col={rep.collisions}, "
        f"N={cmp.recon_nodes}/{cmp.gt_nodes}, E={cmp.recon_edges}/{cmp.gt_edges}, "
        f"F1={cmp.edge_f1:.3f}"
    )
    assert rep.invariance_violations == 0
    assert rep.collisions == 0
    assert cmp.node_f1 == pytest.approx(1.0)
    assert cmp.edge_f1 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "cls",
    [LandmarkOrbitExplorer, UnexploredPortExplorer, TopometricNBVExplorer],
)
def test_advanced_metric_free_explorers_panda3d_2obj(cls):
    from v3.adapters.panda3d_env import Panda3DEnv

    env = Panda3DEnv(
        map_path=ROOT_DIR / "config" / "v3_room_2obj.yaml",
        kinematics="holonomic",
        headless=True,
        use_graphics=False,
    )
    try:
        cfg = env.get_sensor_config()
        sensor = OracleQualitativeSensor(env, occlusion_3d=False)
        agent = SemanticAgent(env, sensor)
        exp = cls(
            r_min_est=cfg.r_min,
            r_max_est=cfg.r_max,
            alpha_est=cfg.alpha,
            min_obstacle_clearance=0.74,
        )
        rep = exp.explore(agent)
        bounds = env.get_room_bounds()
        assert bounds is not None
        gt = build_reachable_gt_graph(
            env.get_object_positions(),
            cfg,
            env.start_pose,
            bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
            free_space_fn=_make_free_fn(env.get_obstacles(), bounds, sq_box=True),
            n_xy=100,
            n_theta=72,
        )
        cmp = compare_state_graphs(gt.graph, agent.graph)
        print(
            f"[{cls.__name__} | Panda3D 2obj] steps={rep.steps}, col={rep.collisions}, "
            f"N={cmp.recon_nodes}/{cmp.gt_nodes}, E={cmp.recon_edges}/{cmp.gt_edges}, "
            f"F1={cmp.edge_f1:.3f}"
        )
        assert rep.invariance_violations == 0
        assert rep.collisions == 0
        assert cmp.node_f1 == pytest.approx(1.0)
        assert cmp.edge_f1 == pytest.approx(1.0)
    finally:
        env.close()


def test_advanced_explorers_faster_than_sweep_and_active_frontier_2obj():
    def run_one(builder):
        env, cfg, _start, _obs, _bounds = _make_2d_env("2obj")
        sensor = OracleQualitativeSensor(env, occlusion_3d=False)
        agent = SemanticAgent(env, sensor)
        rep = builder(cfg, env).explore(agent)
        return rep.steps

    s_sweep = run_one(
        lambda cfg, env: SweepAndProbe(star_vertices((0.0, 0.6), 2.4, 17, 6)[1:])
    )
    s_af = run_one(
        lambda cfg, env: ActiveFrontierExplorer(
            r_min_est=cfg.r_min, r_max_est=cfg.r_max, alpha_est=cfg.alpha, min_obstacle_clearance=0.65
        )
    )
    s_orb = run_one(
        lambda cfg, env: LandmarkOrbitExplorer(
            r_min_est=cfg.r_min, r_max_est=cfg.r_max, alpha_est=cfg.alpha, min_obstacle_clearance=0.65
        )
    )
    s_nbv = run_one(
        lambda cfg, env: TopometricNBVExplorer(
            r_min_est=cfg.r_min, r_max_est=cfg.r_max, alpha_est=cfg.alpha, min_obstacle_clearance=0.65
        )
    )
    print(f"[2obj steps] Sweep={s_sweep}, ActiveFrontier={s_af}, Orbit={s_orb}, NBV={s_nbv}")
    assert s_orb < s_sweep
    assert s_nbv < s_sweep
    assert s_nbv < s_af


def _wide_room_bounds(world: dict[str, tuple[float, float]], start_pose: Pose2D, sc: ConeSensorConfig, rr: float = 0.30) -> RoomBounds:
    """Legacy v3.0 wide room margin (r_max + robot_radius + 0.50) for non-shielded TopometricNBV tests."""
    wall_margin = sc.r_max + rr + 0.50
    start_margin = rr + 0.80
    xs = [p[0] for p in world.values()]
    ys = [p[1] for p in world.values()]
    return RoomBounds(
        min_x=math.floor(min([px - wall_margin for px in xs] + [start_pose.x - start_margin]) * 2.0) / 2.0,
        max_x=math.ceil(max([px + wall_margin for px in xs] + [start_pose.x + start_margin]) * 2.0) / 2.0,
        min_y=math.floor(min([py - wall_margin for py in ys] + [start_pose.y - start_margin]) * 2.0) / 2.0,
        max_y=math.ceil(max([py + wall_margin for py in ys] + [start_pose.y + start_margin]) * 2.0) / 2.0,
    )


def test_far_start_empty_space_recovery_2obj_and_4obj():
    from v3.web.scenarios import generate_2d_scenario

    # 2obj random seed=0 starts outside sensor range of both objects (0 seen initially)
    sc2 = generate_2d_scenario(n_objects=2, layout="random", seed=0)
    cfg2 = ConeSensorConfig(r_min=0.85, r_max=4.5, alpha=math.radians(45.0))
    start2 = Pose2D(0.0, -3.2, 0.0)
    b2 = _wide_room_bounds(sc2["world"], start2, cfg2)
    gt2 = build_reachable_gt_graph(
        sc2["world"],
        cfg2,
        start2,
        bounds=(b2.min_x, b2.max_x, b2.min_y, b2.max_y),
        obstacles=sc2["obstacles"],
        robot_radius=0.30,
        method="exact",
    )
    for cls in (TopometricNBVExplorer, LandmarkOrbitExplorer):
        env2 = Sim2DEnv(
            world=sc2["world"],
            sensor_config=cfg2,
            start_pose=start2,
            obstacles=sc2["obstacles"],
            room_bounds=b2,
        )
        agent2 = SemanticAgent(env2, OracleQualitativeSensor(env2, occlusion_3d=False))
        exp2 = cls(
            r_min_est=cfg2.r_min,
            r_max_est=cfg2.r_max,
            alpha_est=cfg2.alpha,
            min_obstacle_clearance=0.65,
        )
        rep2 = exp2.explore(agent2)
        cmp2 = compare_state_graphs(gt2.graph, agent2.graph)
        print(
            f"[far 2obj | {cls.__name__}] est={len(rep2.estimated_landmarks)}/2 "
            f"steps={rep2.steps} col={rep2.collisions} N={cmp2.recon_nodes}/{cmp2.gt_nodes} F1={cmp2.edge_f1:.3f}"
        )
        assert len(rep2.estimated_landmarks) == 2
        assert cmp2.node_f1 == pytest.approx(1.0)
        assert cmp2.edge_f1 == pytest.approx(1.0)

    # 4obj random seed=0 starts far away (sees at most 1 object initially)
    sc4 = generate_2d_scenario(n_objects=4, layout="random", seed=0)
    cfg4 = sc4["sensor_config"]
    b4 = _wide_room_bounds(sc4["world"], sc4["start_pose"], cfg4)
    gt4 = build_reachable_gt_graph(
        sc4["world"],
        cfg4,
        sc4["start_pose"],
        bounds=(b4.min_x, b4.max_x, b4.min_y, b4.max_y),
        obstacles=sc4["obstacles"],
        robot_radius=0.30,
        method="exact",
    )
    env4 = Sim2DEnv(
        world=sc4["world"],
        sensor_config=cfg4,
        start_pose=sc4["start_pose"],
        obstacles=sc4["obstacles"],
        room_bounds=b4,
    )
    agent4 = SemanticAgent(env4, OracleQualitativeSensor(env4, occlusion_3d=False))
    exp4 = TopometricNBVExplorer(
        r_min_est=cfg4.r_min,
        r_max_est=cfg4.r_max,
        alpha_est=cfg4.alpha,
        min_obstacle_clearance=0.65,
    )
    rep4 = exp4.explore(agent4)
    cmp4 = compare_state_graphs(gt4.graph, agent4.graph)
    print(
        f"[far 4obj | TopometricNBV] est={len(rep4.estimated_landmarks)}/4 "
        f"steps={rep4.steps} col={rep4.collisions} N={cmp4.recon_nodes}/{cmp4.gt_nodes} "
        f"nRec={cmp4.node_recall:.3f} F1={cmp4.edge_f1:.3f}"
    )
    assert len(rep4.estimated_landmarks) == 4
    assert cmp4.node_recall >= 0.90
    assert cmp4.edge_f1 >= 0.85


def test_topometric_nbv_5obj_high_completeness_low_collisions():
    from v3.web.scenarios import generate_2d_scenario

    sc5 = generate_2d_scenario(n_objects=5, layout="default", seed=0)
    cfg5 = sc5["sensor_config"]
    b5 = _wide_room_bounds(sc5["world"], sc5["start_pose"], cfg5)
    gt5 = build_reachable_gt_graph(
        sc5["world"],
        cfg5,
        sc5["start_pose"],
        bounds=(b5.min_x, b5.max_x, b5.min_y, b5.max_y),
        obstacles=sc5["obstacles"],
        robot_radius=0.30,
        method="exact",
    )
    env5 = Sim2DEnv(
        world=sc5["world"],
        sensor_config=cfg5,
        start_pose=sc5["start_pose"],
        obstacles=sc5["obstacles"],
        room_bounds=b5,
    )
    agent5 = SemanticAgent(env5, OracleQualitativeSensor(env5, occlusion_3d=False))
    exp5 = TopometricNBVExplorer(
        r_min_est=cfg5.r_min,
        r_max_est=cfg5.r_max,
        alpha_est=cfg5.alpha,
        min_obstacle_clearance=0.65,
    )
    rep5 = exp5.explore(agent5)
    cmp5 = compare_state_graphs(gt5.graph, agent5.graph, gt_meta=gt5)
    print(
        f"[5obj default | TopometricNBV] est={len(rep5.estimated_landmarks)}/5 "
        f"steps={rep5.steps} col={rep5.collisions} N={cmp5.recon_nodes}/{cmp5.gt_nodes} "
        f"nRec={cmp5.node_recall:.3f} F1={cmp5.edge_f1:.3f} "
        f"wVol={cmp5.weighted_node_volume_recall:.4f} wArea={cmp5.weighted_node_area_recall:.4f} "
        f"wEdge={cmp5.weighted_edge_recall:.4f}"
    )
    assert cmp5.node_recall >= 0.92
    assert cmp5.edge_f1 >= 0.88
    assert cmp5.weighted_node_volume_recall >= 0.99
    assert cmp5.weighted_node_area_recall >= 0.98
    assert cmp5.weighted_edge_recall >= 0.98
    assert rep5.collisions <= 2
