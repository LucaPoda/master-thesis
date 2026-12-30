"""TDD unit tests for LocalOdometry, ExternalOdometry, RangeScan, and LocalRangeSensor CBFs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from v3.adapters.panda3d_env import Panda3DEnv
from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import RangeSensorCfg, load_v3_config
from v3.controllers import CLFCBFCellController, FaceTargetedFunnel
from v3.odometry import (
    ExternalOdometry,
    LocalOdometry,
    transform_odom_to_world,
)
from v3.range_sensor import (
    ExternalRangeSensor,
    filter_scan_hit_points,
    scan_direction_safe_distance,
    scan_min_clearance,
    scan_step_is_safe,
)
from v3.se2_cells import SE2CellModel
from v3.types import (
    ConeSensorConfig,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    RangeScan,
    RoomBounds,
    VelocityCmd,
    View,
    make_wall,
    wrap_angle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def test_local_odometry_zero_drift_exact_parity():
    cfg = load_v3_config()
    sc = ConeSensorConfig(1.0, 4.2, math.radians(45.0))
    start = Pose2D(3.0, -2.0, math.radians(37.0))
    env = Sim2DEnv(
        {"A": (5.0, 0.0)},
        sc,
        start,
        obstacles=[ObstacleCircle("OBS", 6.0, -2.0, 0.4)],
    )
    odom = LocalOdometry(cfg.odometry.get_profile("zero"), seed=0)
    assert odom.get_pose() == Pose2D(0.0, 0.0, 0.0)

    cmds = [
        VelocityCmd(0.8, 0.0, 0.0),
        VelocityCmd(0.0, 0.0, 1.2),
        VelocityCmd(0.5, -0.3, 0.4),
        VelocityCmd(0.0, 0.0, -2.5),
        VelocityCmd(0.9, 0.2, 0.0),
    ]
    for _ in range(10):
        for cmd in cmds:
            w_pose, col = env.step_velocity(cmd, 0.05)
            o_pose = odom.update(cmd, 0.05, collided=col)
            pred_w = transform_odom_to_world(start, o_pose)
            assert math.hypot(pred_w.x - w_pose.x, pred_w.y - w_pose.y) < 1e-9
            assert abs(wrap_angle(pred_w.theta - w_pose.theta)) < 1e-9


def test_local_odometry_collided_does_not_integrate_linear():
    cfg = load_v3_config()
    odom = LocalOdometry(cfg.odometry.get_profile("zero"), seed=0)
    p0 = odom.get_pose()
    p1 = odom.update(VelocityCmd(1.0, 0.5, 0.2), 0.1, collided=True)
    assert p1.x == pytest.approx(p0.x)
    assert p1.y == pytest.approx(p0.y)
    assert abs(wrap_angle(p1.theta - (p0.theta + 0.02))) < 1e-12


def test_local_odometry_drift_profiles_deterministic_and_scaled():
    cfg = load_v3_config()
    p_real = cfg.odometry.get_profile("realistic")
    p_stress = cfg.odometry.get_profile("stress")

    def run_err(prof, seed):
        odom = LocalOdometry(prof, seed=seed)
        truth = LocalOdometry(cfg.odometry.get_profile("zero"), seed=seed)
        cmd_fwd = VelocityCmd(1.0, 0.0, 0.0)
        cmd_rot = VelocityCmd(0.0, 0.0, 0.8)
        for _ in range(40):
            odom.update(cmd_fwd, 0.1)
            truth.update(cmd_fwd, 0.1)
        for _ in range(20):
            odom.update(cmd_rot, 0.1)
            truth.update(cmd_rot, 0.1)
        for _ in range(40):
            odom.update(cmd_fwd, 0.1)
            truth.update(cmd_fwd, 0.1)
        op, tp = odom.get_pose(), truth.get_pose()
        return math.hypot(op.x - tp.x, op.y - tp.y)

    # Determinism
    assert run_err(p_real, 42) == pytest.approx(run_err(p_real, 42))
    assert run_err(p_real, 42) > 0.0

    # Stress drift > realistic drift in expectation
    real_mean = sum(run_err(p_real, s) for s in range(20)) / 20.0
    stress_mean = sum(run_err(p_stress, s) for s in range(20)) / 20.0
    assert stress_mean > real_mean * 1.5


def test_external_odometry_ros_wrapper_contract():
    ext = ExternalOdometry()
    assert ext.get_pose() == Pose2D(0.0, 0.0, 0.0)
    target = Pose2D(1.5, -0.7, wrap_angle(2.1))
    ext.ingest_pose(target)
    assert ext.get_pose() == target
    assert ext.update(VelocityCmd(1.0, 0.0, 0.5), 0.1) == target
    ext.reset()
    assert ext.get_pose() == Pose2D(0.0, 0.0, 0.0)


def test_rangescan_from_laser_scan_and_body_points():
    rs = RangeScan.from_laser_scan(
        angle_min=-math.pi / 2.0,
        angle_increment=math.pi / 2.0,
        range_min=0.1,
        range_max=3.0,
        ranges=[1.0, 2.0, 5.0, float("inf")],
    )
    assert rs.hit_mask == (True, True, False, False)
    assert rs.min_hit_range() == pytest.approx(1.0)
    pts = rs.body_hit_points()
    assert len(pts) == 2
    assert pts[0][0] == pytest.approx(0.0, abs=1e-9)
    assert pts[0][1] == pytest.approx(-1.0, abs=1e-9)
    assert pts[1][0] == pytest.approx(2.0, abs=1e-9)
    assert pts[1][1] == pytest.approx(0.0, abs=1e-9)

    ext = ExternalRangeSensor(max_range=3.0)
    ext.ingest_scan(rs)
    assert ext.scan() == rs
    assert ext.max_range == pytest.approx(3.0)


def test_sim2d_range_sensor_body_frame_geometry():
    sc = ConeSensorConfig(1.0, 4.2, math.radians(45.0))
    obs = [
        ObstacleCircle("C1", 2.0, 0.0, 0.5),
        ObstacleBox("B1", -0.5, 0.5, 1.5, 2.5),
    ]
    bounds = RoomBounds(-5.0, 5.0, -5.0, 5.0)
    env = Sim2DEnv({}, sc, Pose2D(0.0, 0.0, math.pi / 2.0), obstacles=obs, room_bounds=bounds)
    rs = env.make_range_sensor(RangeSensorCfg(num_beams=72, max_range=4.0, min_range=0.05))
    scan = rs.scan()
    # Robot faces +Y (theta = pi/2): box B1 at y=1.5 is straight ahead (body angle 0)
    idx_fwd = min(range(len(scan.angles)), key=lambda i: abs(scan.angles[i]))
    assert scan.ranges[idx_fwd] == pytest.approx(1.5, abs=0.02)
    # Circle C1 at (2, 0) radius 0.5 is at robot right (body angle -pi/2), dist = 1.5
    idx_right = min(range(len(scan.angles)), key=lambda i: abs(wrap_angle(scan.angles[i] + math.pi / 2.0)))
    assert scan.ranges[idx_right] == pytest.approx(1.5, abs=0.02)
    assert scan_min_clearance(scan, 0.30) == pytest.approx(1.2, abs=0.03)
    assert scan_step_is_safe(scan, 0.1, 0.0, 0.36)
    assert scan_direction_safe_distance(scan, 1.0, 2.0, corridor_half_width=0.38, stop_clearance=0.45) < 1.15
    assert len(filter_scan_hit_points(scan, max_dist=2.0, sector_deg=15.0)) >= 2


def test_panda3d_headless_range_sensor_matches_world_objects():
    map_path = ROOT_DIR / "config" / "v3_room_2obj.yaml"
    with Panda3DEnv(map_path=map_path, headless=True, use_graphics=False) as env:
        # Place robot 2.0 m south of OBJ_A center (6.1, 6.7), facing +Y (REP-103 theta = pi/2)
        env.set_pose(Pose2D(6.1, 4.7, math.pi / 2.0))
        rs = env.make_range_sensor(RangeSensorCfg(num_beams=72, max_range=3.0, min_range=0.05))
        scan = rs.scan()
        idx_fwd = min(range(len(scan.angles)), key=lambda i: abs(scan.angles[i]))
        # OBJ_A has half-extent 0.25 -> front face at y = 6.45 -> distance = 1.75 m
        assert scan.ranges[idx_fwd] == pytest.approx(1.75, abs=0.05)


class _NoObsLocalGeo:
    def __init__(self, objects, sc):
        self._objects = dict(objects)
        self._sc = sc

    def get_object_positions(self):
        return dict(self._objects)

    def get_sensor_config(self):
        return self._sc

    def get_obstacles(self):
        return ()

    def get_room_bounds(self):
        return None


@pytest.mark.parametrize("kinematics", ["holonomic", "diff_drive"])
def test_clf_cbf_zero_collisions_with_range_sensor_only(kinematics):
    sc = ConeSensorConfig(0.8, 4.5, math.radians(45.0))
    objs = {"A": (0.0, 2.0), "B": (1.8, 2.0)}
    # Obstacle placed directly between start and target side
    obs = [
        ObstacleCircle("A", 0.0, 2.0, 0.30),
        ObstacleCircle("B", 1.8, 2.0, 0.30),
        ObstacleCircle("MID", 0.8, 0.3, 0.28),
    ]
    bounds = RoomBounds(-2.0, 4.0, -2.0, 5.0)
    env = Sim2DEnv(objs, sc, Pose2D(0.0, 0.0, math.pi / 2.0), kinematics=kinematics, obstacles=obs, room_bounds=bounds)
    rs = env.make_range_sensor(RangeSensorCfg(num_beams=72, max_range=2.5, min_range=0.05))
    geo = _NoObsLocalGeo(objs, sc)
    cm = SE2CellModel(sc)
    ctrl = CLFCBFCellController(cm, kinematics=kinematics, range_sensor=rs)

    z_a = View(frozenset({"A"}), frozenset())
    z_b = View(frozenset({"A", "B"}), frozenset())
    ctrl.reset_edge(z_a, z_b, (make_wall("cone_minus", "B"),), env.get_pose(), geo)
    for _ in range(120):
        cmd = ctrl.compute_velocity(env.get_pose(), z_a, z_b, (make_wall("cone_minus", "B"),), geo, 0.05)
        if kinematics == "diff_drive":
            assert abs(cmd.vy) < 1e-12
        _p, col = env.step_velocity(cmd, 0.05)
        assert not col
    assert env.collision_count == 0


def test_funnel_zero_collisions_with_range_sensor_only():
    sc = ConeSensorConfig(0.8, 4.5, math.radians(45.0))
    objs = {"A": (0.0, 2.0), "B": (1.8, 2.0)}
    obs = [ObstacleCircle("A", 0.0, 2.0, 0.30), ObstacleCircle("B", 1.8, 2.0, 0.30)]
    bounds = RoomBounds(-1.2, 3.0, -1.0, 4.0)
    env = Sim2DEnv(objs, sc, Pose2D(0.0, 0.0, math.pi / 2.0), obstacles=obs, room_bounds=bounds)
    rs = env.make_range_sensor(RangeSensorCfg(num_beams=72, max_range=2.5, min_range=0.05))
    geo = _NoObsLocalGeo(objs, sc)
    ctrl = FaceTargetedFunnel(SE2CellModel(sc), range_sensor=rs)
    z_a = View(frozenset({"A"}), frozenset())
    z_b = View(frozenset({"A", "B"}), frozenset())
    ctrl.reset_edge(z_a, z_b, (make_wall("cone_minus", "B"),), env.get_pose(), geo)
    for _ in range(80):
        cmd = ctrl.compute_velocity(env.get_pose(), z_a, z_b, (make_wall("cone_minus", "B"),), geo, 0.05)
        _p, col = env.step_velocity(cmd, 0.05)
        assert not col
    assert env.collision_count == 0
