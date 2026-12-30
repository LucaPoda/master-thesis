"""E2E tests verifying complete world-frame detachment for v3.1-A (2D + Panda3D headless)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from v3.adapters.panda3d_env import Panda3DEnv
from v3.adapters.sim2d_env import Sim2DEnv
from v3.agent import SemanticAgent
from v3.config import load_v3_config
from v3.experiment import ExperimentRunner, select_nav_tasks
from v3.explorer import ActiveFrontierExplorer
from v3.explorers_egocentric import EgocentricFrontierExplorer
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.odometry import LocalOdometry, transform_point_odom_to_world
from v3.planner import SymbolicNavigator
from v3.runtime import RunSpec, build_controller
from v3.scenarios import generate_2d_scenario
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import KinematicsMode, Pose2D, VelocityCmd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class StrictNoGlobalPoseEnv:
    """Proxy forbidding any access to global pose, oracle objects, obstacles, or room bounds."""

    def __init__(self, real_env):
        self._real = real_env

    @property
    def kinematics(self) -> KinematicsMode:
        return self._real.kinematics

    @property
    def robot_radius(self) -> float:
        return self._real.robot_radius

    def step_velocity(self, cmd: VelocityCmd, dt: float) -> tuple[Pose2D, bool]:
        _p, col = self._real.step_velocity(cmd, dt)
        # Never leak true world pose back to callers
        return (Pose2D(float("nan"), float("nan"), float("nan")), col)

    def last_collision(self) -> bool:
        return self._real.last_collision()

    def close(self) -> None:
        self._real.close()

    def get_pose(self) -> Pose2D:
        raise AssertionError("World-frame violation: get_pose() called on StrictNoGlobalPoseEnv!")

    def set_pose(self, _pose: Pose2D) -> None:
        raise AssertionError("World-frame violation: set_pose() called on StrictNoGlobalPoseEnv!")

    def get_object_positions(self):
        raise AssertionError("World-frame violation: get_object_positions() called!")

    def get_obstacles(self):
        raise AssertionError("World-frame violation: get_obstacles() called!")

    def get_room_bounds(self):
        raise AssertionError("World-frame violation: get_room_bounds() called!")


class _BoundOracleSensor:
    """Test helper binding OracleQualitativeSensor to real_env so StrictNoGlobalPoseEnv stays sealed."""

    def __init__(self, inner: OracleQualitativeSensor, real_env) -> None:
        self._inner = inner
        self._real_env = real_env

    @property
    def sensor_config(self):
        return self._inner.sensor_config

    @property
    def last_visual(self):
        return self._inner.last_visual

    def observe(self, _env):
        return self._inner.observe(self._real_env)

    def observe_visual(self, _env):
        return self._inner.observe_visual(self._real_env)


def _run_strict_local_e2e(real_env, start_pose: Pose2D, explorer_cls, odom_profile: str, kinematics: str, sq_box: bool):
    cfg = load_v3_config()
    sc = real_env.get_sensor_config()
    prof = cfg.odometry.get_profile(odom_profile)
    odom = LocalOdometry(prof, seed=7)
    rs = real_env.make_range_sensor(cfg.odometry.range_sensor)
    sensor = _BoundOracleSensor(OracleQualitativeSensor(real_env, occlusion_3d=False), real_env)
    strict_env = StrictNoGlobalPoseEnv(real_env)

    agent = SemanticAgent(
        strict_env,
        sensor,
        pose_provider=odom,
        range_sensor=rs,
    )
    explorer = explorer_cls(
        sensor_config=sc,
        kinematics=kinematics,
        dt=cfg.sensor.dt,
        range_sensor=rs,
    ) if explorer_cls.__name__ == "EgocentricFrontierExplorer" else explorer_cls(r_min_est=sc.r_min, r_max_est=sc.r_max, alpha_est=sc.alpha)
    explorer.explore(agent)
    assert agent.collision_count == 0
    assert real_env.collision_count == 0

    bounds = real_env.get_room_bounds()
    gt_bounds = (bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y) if bounds else None
    gt = build_reachable_gt_graph(
        real_env.get_object_positions(),
        sc,
        start_pose,
        bounds=gt_bounds,
        obstacles=real_env.get_obstacles(),
        robot_radius=real_env.robot_radius,
        square_box_clearance=sq_box,
        method="exact",
    )
    cmp = compare_state_graphs(gt.graph, agent.graph, gt_meta=gt)

    # Execute chained navigation strictly using EgocentricImageController + LocalRangeSensor (zero centroids!)
    tasks = select_nav_tasks(agent.graph, agent.current_node, mode="chained", k=3, seed=0)
    ctrl = build_controller(
        "clf_cbf",
        kinematics,
        sc,
        real_env.robot_radius,
        cfg,
        range_sensor=rs,
        geometry_source="egocentric_image",
        sensor=sensor,
    )
    nav = SymbolicNavigator(agent, ctrl, None, dt=cfg.sensor.dt, max_edge_steps=cfg.controllers.max_edge_steps)
    succ = 0
    for _u, v, _title in tasks:
        res = nav.go(lambda cand, _v, tgt=v: cand == tgt)
        assert res.collisions == 0
        if res.success:
            succ += 1
    assert agent.collision_count == 0
    assert real_env.collision_count == 0
    return cmp, succ, len(tasks), 0.0


@pytest.mark.parametrize(
    "n_obj,explorer_cls,odom_profile,kinematics",
    [
        (2, ActiveFrontierExplorer, "zero", "holonomic"),
        (2, EgocentricFrontierExplorer, "zero", "holonomic"),
        (2, EgocentricFrontierExplorer, "realistic", "holonomic"),
        (2, EgocentricFrontierExplorer, "zero", "diff_drive"),
        (3, EgocentricFrontierExplorer, "zero", "holonomic"),
        (3, EgocentricFrontierExplorer, "realistic", "holonomic"),
    ],
)
def test_strict_local_2d_e2e(n_obj, explorer_cls, odom_profile, kinematics):
    sc_data = generate_2d_scenario(n_objects=n_obj, layout="default", seed=0)
    env = Sim2DEnv(
        world=sc_data["world"],
        sensor_config=sc_data["sensor_config"],
        start_pose=sc_data["start_pose"],
        kinematics=kinematics,
        obstacles=sc_data["obstacles"],
        room_bounds=sc_data["room_bounds"],
    )
    cmp, succ, n_tasks, _rmse = _run_strict_local_e2e(
        env, sc_data["start_pose"], explorer_cls, odom_profile, kinematics, sq_box=False
    )
    assert cmp.weighted_node_volume_recall >= 0.85
    assert n_tasks >= 1
    assert succ >= (max(1, n_tasks - 1) if kinematics == "holonomic" else 1)


@pytest.mark.parametrize(
    "map_file,odom_profile",
    [
        ("v3_room_2obj.yaml", "zero"),
        ("v3_room_2obj.yaml", "realistic"),
        ("v3_room_3obj.yaml", "zero"),
        ("v3_room_3obj.yaml", "realistic"),
    ],
)
def test_strict_local_panda3d_headless_e2e(map_file, odom_profile):
    map_path = ROOT_DIR / "config" / map_file
    with Panda3DEnv(map_path=map_path, headless=True, use_graphics=False) as env:
        cmp, succ, n_tasks, _rmse = _run_strict_local_e2e(
            env, env.start_pose, EgocentricFrontierExplorer, odom_profile, "holonomic", sq_box=True
        )
        assert cmp.weighted_node_volume_recall >= 0.85
        assert n_tasks >= 1
        assert succ >= max(1, n_tasks - 1)


def test_experiment_runner_local_mode_summary(tmp_path):
    runner = ExperimentRunner(runs_dir=tmp_path)
    sp = RunSpec(
        backend="2d",
        n_objects=2,
        explorer="egocentric_frontier",
        controller="clf_cbf",
        kinematics="holonomic",
        pose_source="odom",
        geometry_source="egocentric_image",
        odom_profile="realistic",
        nav_k=2,
    )
    summary = runner.run_single(sp, save_replay=False)
    assert summary["pose_source"] == "odom"
    assert summary["geometry_source"] == "egocentric_image"
    assert summary["odom_profile"] == "realistic"
    assert summary["total_collisions"] == 0
    assert summary["odom_drift_m"] > 0.0
    assert "landmark_body_rmse_m" not in summary
    assert summary["semantic_wall_err_mean_m"] is not None
    assert summary["nav_success_rate"] == 1.0
