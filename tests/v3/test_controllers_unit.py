"""Level 1 — Unit tests for FaceTargetedFunnel and CLFCBFCellController (holonomic & diff-drive)."""

from __future__ import annotations

import math

from v3.adapters.sim2d_env import Sim2DEnv
from v3.agent import SemanticAgent
from v3.controllers import CLFCBFCellController, FaceTargetedFunnel
from v3.explorer import SweepAndProbe, star_vertices
from v3.planner import SymbolicNavigator
from v3.se2_cells import SE2CellModel
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ObstacleCircle,
    Pose2D,
    Relation,
    RoomBounds,
    View,
)


def _two_obj_setup(kinematics: str = "holonomic", with_obstacles: bool = False):
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    obstacles = (
        [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
        if with_obstacles
        else []
    )
    bounds = RoomBounds(-5.0, 5.0, -5.0, 5.0) if with_obstacles else None
    env = Sim2DEnv(
        world=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        kinematics=kinematics,  # type: ignore[arg-type]
        obstacles=obstacles,
        room_bounds=bounds,
        robot_radius=0.30,
    )
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)
    agent = SemanticAgent(env, sensor)
    wps = star_vertices((0.0, 0.6), 2.4, 17, 6)[1:]
    SweepAndProbe(wps).explore(agent)
    return env, sensor, agent, SE2CellModel(sensor_cfg)


def test_face_targeted_funnel_lands_directly_on_specific_sibling_state():
    env, _sensor, agent, cell_model = _two_obj_setup()
    # State a = only A visible; state f = {A, B, A left of B, B in front of A}
    target_view = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "A")}),
    )
    src_view = View(frozenset({"A"}), frozenset())
    n_src = agent.graph.nodes_for_view(src_view)[0]
    n_dst = agent.graph.nodes_for_view(target_view)[0]

    # Place robot at a pose seeing only A far from the gate to f (distance to A in [1,4.2], B excluded by cone)
    env.set_pose(Pose2D(-2.2, 2.2, math.radians(-90.0)))
    agent.sync_observation()
    assert agent.current_node == n_src

    ctrl = FaceTargetedFunnel(cell_model)
    nav = SymbolicNavigator(agent, ctrl, env, dt=0.05, max_edge_steps=300)
    res = nav.go(lambda nid, _v: nid == n_dst)
    assert res.success
    assert res.visited == [n_src, n_dst], f"Expected direct transition to f, got {res.visited}"
    assert res.exactly_planned


def test_clf_cbf_holonomic_avoids_out_of_fov_obstacle_and_walls():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    # Place obstacle directly behind robot (outside FOV!) plus room walls close by
    obstacles = [
        ObstacleCircle("A", -0.9, 0.3, 0.25),
        ObstacleCircle("B", 0.9, 0.9, 0.25),
        ObstacleCircle("BACK_OBS", 0.0, -2.1, 0.30),
    ]
    bounds = RoomBounds(-4.5, 4.5, -3.0, 4.5)
    env = Sim2DEnv(
        world=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.2, math.radians(90.0)),
        kinematics="holonomic",
        obstacles=obstacles,
        room_bounds=bounds,
        robot_radius=0.30,
    )
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)
    agent = SemanticAgent(env, sensor)
    cell_model = SE2CellModel(sensor_cfg)
    ctrl = CLFCBFCellController(cell_model, kinematics="holonomic", robot_radius=0.30, safety_margin=0.10)

    src_view = sensor.observe(env)
    dst_view = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "A")}),
    )
    edge_walls = []
    ctrl.reset_edge(src_view, dst_view, edge_walls, env.get_pose(), env)

    # Run closed-loop steps directly toward dst_view while obstacle sits behind robot
    for _ in range(120):
        cmd = ctrl.compute_velocity(env.get_pose(), src_view, dst_view, edge_walls, env, dt=0.05)
        _pose, collided = env.step_velocity(cmd, 0.05)
        assert not collided, "CLF-CBF-QP hit obstacle/wall!"
        assert ctrl.last_min_clearance >= -1e-6


def test_clf_cbf_diff_drive_emits_zero_vy_and_crosses_relation_and_visibility_walls():
    env, _sensor, agent, cell_model = _two_obj_setup(kinematics="diff_drive", with_obstacles=True)
    ctrl = CLFCBFCellController(cell_model, kinematics="diff_drive", robot_radius=0.30, safety_margin=0.10)

    # Pick a pair of opposite relation views to force both visibility and R2/R3 relation crossing
    v_c = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    v_f = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "A")}),
    )
    n_c = agent.graph.nodes_for_view(v_c)[0]
    n_f = agent.graph.nodes_for_view(v_f)[0]

    nav = SymbolicNavigator(agent, ctrl, env, dt=0.05, max_edge_steps=400)
    res_to_c = nav.go(lambda nid, _v: nid == n_c)
    assert res_to_c.success
    res_to_f = nav.go(lambda nid, _v: nid == n_f)
    assert res_to_f.success
    assert res_to_c.collisions == 0 and res_to_f.collisions == 0
    assert env.vy_nonzero_violations == 0, "diff_drive controller must strictly emit cmd.vy == 0.0"
