"""Level 2 — 2D benchmark suite comparing v3.0 against sstates NFR thresholds."""

from __future__ import annotations

import math
import random
import statistics

from v3.adapters.sim2d_env import Sim2DEnv
from v3.agent import SemanticAgent
from v3.controllers import CLFCBFCellController, FaceTargetedFunnel
from v3.explorer import ActiveFrontierExplorer, SweepAndProbe, star_vertices
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.oracle_explorer import OracleUpperBoundExplorer
from v3.planner import SymbolicNavigator
from v3.se2_cells import SE2CellModel
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import ConeSensorConfig, ObstacleCircle, Pose2D, RoomBounds

WORLD_2 = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
SENSOR_2 = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
START_2 = Pose2D(0.0, -1.8, 0.0)

WORLD_3 = {"A": (-1.2, 0.2), "B": (1.0, 1.1), "C": (0.1, -0.6)}
SENSOR_3 = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
START_3 = Pose2D(0.0, -2.5, 0.0)


def _gt_2():
    return build_reachable_gt_graph(WORLD_2, SENSOR_2, START_2, bounds=(-5.5, 5.5, -5.0, 5.5), n_xy=120, n_theta=72)


def _gt_3():
    return build_reachable_gt_graph(WORLD_3, SENSOR_3, START_3, bounds=(-6.0, 6.0, -5.5, 6.0), n_xy=140, n_theta=72)


def test_2obj_exploration_sweep_and_active_frontier():
    gt = _gt_2()

    # Baseline SweepAndProbe
    env_b = Sim2DEnv(WORLD_2, SENSOR_2, START_2)
    agent_b = SemanticAgent(env_b, OracleQualitativeSensor(env_b))
    wps = star_vertices((0.0, 0.6), 2.4, 17, 6)[1:]
    SweepAndProbe(wps).explore(agent_b)
    rep_b = compare_state_graphs(gt.graph, agent_b.graph)
    assert rep_b.node_f1 == 1.0 and rep_b.edge_f1 == 1.0

    # Autonomous ActiveFrontierExplorer (NO star_vertices, NO OracleGeometryProvider)
    env_a = Sim2DEnv(WORLD_2, SENSOR_2, START_2)
    agent_a = SemanticAgent(env_a, OracleQualitativeSensor(env_a))
    ActiveFrontierExplorer(r_min_est=1.0, r_max_est=4.2, probe_reach=3.0).explore(agent_a)
    rep_a = compare_state_graphs(gt.graph, agent_a.graph)
    assert agent_a.graph.num_nodes == 7
    assert agent_a.graph.num_edges == 14
    assert rep_a.node_f1 == 1.0 and rep_a.edge_f1 == 1.0


def test_2obj_navigation_funnel_and_clf_cbf_42_pairs():
    # FaceTargetedFunnel on all 42 pairs
    env_f = Sim2DEnv(WORLD_2, SENSOR_2, START_2)
    agent_f = SemanticAgent(env_f, OracleQualitativeSensor(env_f))
    SweepAndProbe(star_vertices((0.0, 0.6), 2.4, 17, 6)[1:]).explore(agent_f)
    nav_f = SymbolicNavigator(agent_f, FaceTargetedFunnel(SE2CellModel(SENSOR_2)), env_f, dt=0.05)

    ids = agent_f.graph.node_ids()
    pairs = [(s, g) for s in ids for g in ids if s != g]
    assert len(pairs) == 42

    ok = direct = 0
    steps = []
    for s, g in pairs:
        nav_f.go(lambda nid, _v, tgt=s: nid == tgt)
        r = nav_f.go(lambda nid, _v, tgt=g: nid == tgt)
        ok += int(r.success)
        direct += int(r.exactly_planned)
        steps.append(r.steps)
    assert ok == 42
    assert direct / 42.0 > 0.80, f"FaceTargetedFunnel 2-obj exactly planned {direct}/42 <= 80%"
    assert statistics.median(steps) < 300, f"Median steps {statistics.median(steps)} >= 300"

    # CLFCBFCellController (holonomic with obstacles) on all 42 pairs
    obs_2 = [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
    env_c = Sim2DEnv(WORLD_2, SENSOR_2, START_2, obstacles=obs_2, room_bounds=RoomBounds(-5.5, 5.5, -5.0, 5.5))
    agent_c = SemanticAgent(env_c, OracleQualitativeSensor(env_c))
    ActiveFrontierExplorer(r_min_est=1.0, r_max_est=4.2, probe_reach=3.0).explore(agent_c)
    nav_c = SymbolicNavigator(agent_c, CLFCBFCellController(SE2CellModel(SENSOR_2)), env_c, dt=0.05)
    ids_c = agent_c.graph.node_ids()
    pairs_c = [(s, g) for s in ids_c for g in ids_c if s != g]
    ok_c = direct_c = col_c = 0
    steps_c = []
    for s, g in pairs_c:
        r0 = nav_c.go(lambda nid, _v, tgt=s: nid == tgt)
        r = nav_c.go(lambda nid, _v, tgt=g: nid == tgt)
        ok_c += int(r.success)
        direct_c += int(r.exactly_planned)
        col_c += r0.collisions + r.collisions
        steps_c.append(r.steps)
    assert ok_c == 42
    assert col_c == 0
    assert direct_c / 42.0 > 0.80, f"CLF-CBF 2-obj exactly planned {direct_c}/42 <= 80%"
    assert statistics.median(steps_c) < 300, f"Median steps {statistics.median(steps_c)} >= 300"


def test_2obj_clf_cbf_diff_drive_12_pairs():
    obs_2 = [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
    env = Sim2DEnv(
        WORLD_2,
        SENSOR_2,
        START_2,
        kinematics="diff_drive",
        obstacles=obs_2,
        room_bounds=RoomBounds(-5.5, 5.5, -5.0, 5.5),
    )
    agent = SemanticAgent(env, OracleQualitativeSensor(env))
    SweepAndProbe(star_vertices((0.0, 0.6), 2.4, 17, 6)[1:]).explore(agent)
    ctrl = CLFCBFCellController(SE2CellModel(SENSOR_2), kinematics="diff_drive")
    nav = SymbolicNavigator(agent, ctrl, env, dt=0.05, max_edge_steps=400)
    ids = agent.graph.node_ids()
    rng = random.Random(7)
    pairs = rng.sample([(s, g) for s in ids for g in ids if s != g], 12)
    for s, g in pairs:
        r0 = nav.go(lambda nid, _v, tgt=s: nid == tgt)
        r = nav.go(lambda nid, _v, tgt=g: nid == tgt)
        assert r0.success and r.success, f"diff_drive failed pair {s}->{g}"
        assert r0.collisions == 0 and r.collisions == 0
    assert env.vy_nonzero_violations == 0


def test_3obj_active_exploration_and_navigation_benchmarks():
    gt = _gt_3()
    env_e = Sim2DEnv(WORLD_3, SENSOR_3, START_3)
    agent_e = SemanticAgent(env_e, OracleQualitativeSensor(env_e))
    rep_exp = ActiveFrontierExplorer(
        r_min_est=0.8,
        r_max_est=4.5,
        probe_reach=3.2,
        max_stations=24,
        alpha_est=SENSOR_3.alpha,
        min_obstacle_clearance=0.65,
    ).explore(agent_e)
    rep = compare_state_graphs(gt.graph, agent_e.graph)
    assert rep.node_f1 == 1.0, f"3-obj ActiveFrontier Node F1 {rep.node_f1:.3f} != 1.0"
    assert rep.edge_f1 == 1.0, f"3-obj ActiveFrontier Edge F1 {rep.edge_f1:.3f} != 1.0"
    assert rep_exp.collisions == 0

    # FaceTargetedFunnel on 60 random pairs (seed 1)
    env_f = Sim2DEnv(WORLD_3, SENSOR_3, START_3)
    agent_f = SemanticAgent(env_f, OracleQualitativeSensor(env_f))
    SweepAndProbe(star_vertices((0.0, 0.5), 3.0, 19, 8)[1:]).explore(agent_f)
    nav_f = SymbolicNavigator(agent_f, FaceTargetedFunnel(SE2CellModel(SENSOR_3)), env_f, dt=0.05)
    ids = sorted(agent_f.graph.node_ids())
    rng = random.Random(1)
    pairs_60 = [tuple(rng.sample(ids, 2)) for _ in range(60)]
    ok = direct = 0
    steps = []
    for s, g in pairs_60:
        nav_f.go(lambda nid, _v, tgt=s: nid == tgt)
        r = nav_f.go(lambda nid, _v, tgt=g: nid == tgt)
        ok += int(r.success)
        direct += int(r.exactly_planned)
        steps.append(r.steps)
    assert ok == 60
    assert direct / 60.0 > 0.80, f"FaceTargetedFunnel 3-obj exactly planned {direct}/60 <= 80%"
    assert statistics.median(steps) < 300, f"Median steps {statistics.median(steps)} >= 300"

    # CLFCBFCellController (holonomic + obstacles) on 30 random pairs (seed 1)
    obs_3 = [
        ObstacleCircle("A", -1.2, 0.2, 0.22),
        ObstacleCircle("B", 1.0, 1.1, 0.22),
        ObstacleCircle("C", 0.1, -0.6, 0.22),
    ]
    env_c = Sim2DEnv(WORLD_3, SENSOR_3, START_3, obstacles=obs_3, room_bounds=RoomBounds(-6.0, 6.0, -5.5, 6.0))
    agent_c = SemanticAgent(env_c, OracleQualitativeSensor(env_c))
    SweepAndProbe(star_vertices((0.0, 0.5), 3.0, 19, 8)[1:]).explore(agent_c)
    nav_c = SymbolicNavigator(agent_c, CLFCBFCellController(SE2CellModel(SENSOR_3)), env_c, dt=0.05)
    ids_c = sorted(agent_c.graph.node_ids())
    rng_c = random.Random(1)
    pairs_30 = [tuple(rng_c.sample(ids_c, 2)) for _ in range(30)]
    ok_c = direct_c = col_c = 0
    steps_c = []
    for s, g in pairs_30:
        r0 = nav_c.go(lambda nid, _v, tgt=s: nid == tgt)
        r = nav_c.go(lambda nid, _v, tgt=g: nid == tgt)
        ok_c += int(r.success)
        direct_c += int(r.exactly_planned)
        col_c += r0.collisions + r.collisions
        steps_c.append(r.steps)
    assert ok_c == 30
    assert col_c == 0
    assert direct_c / 30.0 > 0.80, f"CLF-CBF 3-obj exactly planned {direct_c}/30 <= 80%"
    assert statistics.median(steps_c) < 300, f"Median steps {statistics.median(steps_c)} >= 300"


def test_oracle_upper_bound_explorer_vs_active_frontier_3obj():
    gt = _gt_3()
    env_a = Sim2DEnv(WORLD_3, SENSOR_3, START_3)
    agent_a = SemanticAgent(env_a, OracleQualitativeSensor(env_a))
    rep_a = ActiveFrontierExplorer(
        r_min_est=0.8,
        r_max_est=4.5,
        probe_reach=3.2,
        max_stations=24,
        alpha_est=SENSOR_3.alpha,
        min_obstacle_clearance=0.65,
    ).explore(agent_a)

    env_o = Sim2DEnv(WORLD_3, SENSOR_3, START_3)
    agent_o = SemanticAgent(env_o, OracleQualitativeSensor(env_o))
    rep_o = OracleUpperBoundExplorer(env_o, n_xy=140, n_theta=72).explore(agent_o)

    cmp_a = compare_state_graphs(gt.graph, agent_a.graph)
    cmp_o = compare_state_graphs(gt.graph, agent_o.graph)
    assert cmp_a.node_f1 == 1.0 and cmp_a.edge_f1 == 1.0 and rep_a.collisions == 0
    assert cmp_o.node_f1 == 1.0 and cmp_o.edge_f1 == 1.0 and rep_o.collisions == 0
    assert rep_o.steps < rep_a.steps, "Oracle upper bound should use strictly fewer steps than metric-free explorer"
