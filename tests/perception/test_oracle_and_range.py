"""Unit tests for OracleQualitativeSensor, LocalOdometry, ExternalOdometry, and ExternalRangeSensor."""

from __future__ import annotations

import math

import pytest

from semantic_states.adapters import Sim2DBackend, create_backend
from semantic_states.core.config import OdomProfileCfg, RangeSensorCfg
from semantic_states.core.types import IN_FRONT_OF, LEFT_OF, ConeSensorConfig, ObstacleBox, Pose2D, VelocityCmd
from semantic_states.perception import (
    ExternalOdometry,
    ExternalRangeSensor,
    LocalOdometry,
    OracleQualitativeSensor,
    filter_scan_hit_points,
    raycast_scan_cfg,
    scan_direction_safe_distance,
    scan_min_clearance,
    scan_step_is_safe,
    serialize_range_scan,
    transform_odom_to_world,
    transform_point_odom_to_world,
)


def test_oracle_sensor_sim2d_and_panda3d_match_on_2obj():
    b2 = create_backend(backend="sim2d", preset="2obj", headless=True, use_graphics=False)
    b3 = create_backend(backend="panda3d", preset="2obj", headless=True, use_graphics=False)
    try:
        s2 = OracleQualitativeSensor(b2, occlusion_3d=False)
        s3 = OracleQualitativeSensor(b3, occlusion_3d=False)
        assert s2.is_noisy is False
        v2 = s2.observe(b2)
        v3 = s3.observe(b3)
        # Note: sim2d uses {'A','B'} while panda3d room_2obj.yaml uses {'OBJ_A','OBJ_B'}
        assert len(v2.visible) == len(v3.visible)
        assert len(v2.relations) == len(v3.relations)
        vis2 = s2.observe_visual(b2)
        vis3 = s3.observe_visual(b3)
        assert len(vis2.detections) == len(vis3.detections)
        assert sorted(d.obj_id for d in vis2.detections) == sorted(v2.visible)
        s2.reset()
        assert s2.last_visual is None
    finally:
        b2.close()
        b3.close()


def test_oracle_sensor_3d_occlusion_collinear_dropout():
    cfg = ConeSensorConfig(r_min=0.8, r_max=6.0, alpha=math.radians(45.0))
    b = Sim2DBackend(
        world={"A": (2.0, 0.0), "B": (4.0, 0.0)},
        sensor_config=cfg,
        start_pose=Pose2D(0.0, 0.0, 0.0),
        obstacles=[ObstacleBox("box_A", 1.75, 2.25, -0.25, 0.25)],
    )
    try:
        # Provide an explicit 3D occluder matching A so ray to B is blocked.
        class _OccGeom:
            def get_object_positions(self):
                return b.get_object_positions()

            def get_sensor_config(self):
                return b.get_sensor_config()

            def get_camera_z(self):
                return 0.5

            def get_occluder_aabbs_3d(self):
                return [("A", (1.8, -0.2, 0.0), (2.2, 0.2, 1.2))]

        s_no_occ = OracleQualitativeSensor(_OccGeom(), occlusion_3d=False)
        s_occ = OracleQualitativeSensor(_OccGeom(), occlusion_3d=True)
        assert s_no_occ.observe(b).visible == frozenset({"A", "B"})
        assert s_occ.observe(b).visible == frozenset({"A"})
    finally:
        b.close()


def test_local_and_external_odometry_and_transforms():
    zero_odom = LocalOdometry(profile=OdomProfileCfg(name="zero"), seed=0)
    zero_odom.update(VelocityCmd(1.0, 0.0, 0.0), dt=0.5, collided=False)
    assert math.isclose(zero_odom.get_pose().x, 0.5, abs_tol=1e-9)
    assert math.isclose(zero_odom.total_distance_m, 0.5, abs_tol=1e-9)

    snap = zero_odom.snapshot()
    zero_odom.update(VelocityCmd(0.0, 0.0, 1.0), dt=0.2, collided=True)
    # Collided blocks translation, keeps rotation
    assert math.isclose(zero_odom.get_pose().x, 0.5, abs_tol=1e-9)
    assert math.isclose(zero_odom.get_pose().theta, 0.2, abs_tol=1e-9)
    zero_odom.restore(snap)
    assert math.isclose(zero_odom.get_pose().theta, 0.0, abs_tol=1e-9)

    noisy_prof = OdomProfileCfg(
        name="realistic",
        lin_std_per_sqrt_m=0.05,
        ang_std_per_sqrt_rad=0.04,
        lin_bias_scale=0.03,
        ang_bias_scale=0.03,
    )
    noisy_odom = LocalOdometry(profile=noisy_prof, seed=42)
    for _ in range(20):
        noisy_odom.update(VelocityCmd(0.5, 0.0, 0.2), dt=0.1)
    assert noisy_odom.get_pose().x != pytest.approx(1.0, abs=1e-4)
    noisy_odom.reset()
    assert noisy_odom.get_pose() == Pose2D(0.0, 0.0, 0.0)

    ext = ExternalOdometry()
    ext.ingest_pose(Pose2D(1.0, -2.0, 0.5))
    assert ext.get_pose() == Pose2D(1.0, -2.0, 0.5)
    # update is a no-op for ExternalOdometry
    ext.update(VelocityCmd(1.0, 0.0, 0.0), dt=0.1)
    assert ext.get_pose() == Pose2D(1.0, -2.0, 0.5)

    start_w = Pose2D(2.0, 1.0, math.pi / 2.0)
    pw = transform_odom_to_world(start_w, Pose2D(1.0, 0.0, 0.25))
    assert math.isclose(pw.x, 2.0, abs_tol=1e-9)
    assert math.isclose(pw.y, 2.0, abs_tol=1e-9)
    assert math.isclose(pw.theta, math.pi / 2.0 + 0.25, abs_tol=1e-9)
    ptw = transform_point_odom_to_world(start_w, (1.0, 0.0))
    assert math.isclose(ptw[0], 2.0, abs_tol=1e-9)
    assert math.isclose(ptw[1], 2.0, abs_tol=1e-9)


def test_external_range_sensor_and_clearance_helpers():
    b = create_backend(backend="sim2d", preset="2obj", headless=True, use_graphics=False)
    try:
        cfg = RangeSensorCfg(num_beams=72, min_range=0.05, max_range=3.5, noise_std=0.0)
        scan = raycast_scan_cfg(b.get_gt_pose(), b.get_obstacles(), b.get_room_bounds(), cfg)
        sink = ExternalRangeSensor(max_range=2.0)
        assert sink.scan().ranges == ()
        sink.ingest_scan(scan)
        assert sink.max_range == pytest.approx(3.5)
        got = sink.scan()
        assert len(got.ranges) == 72

        hits = filter_scan_hit_points(got, max_dist=3.5, sector_deg=20.0)
        assert isinstance(hits, list)
        clr = scan_min_clearance(got, robot_radius=0.30)
        assert clr > 0.0
        assert scan_step_is_safe(got, 0.0, 0.0, safe_radius=0.30) is True
        safe_d = scan_direction_safe_distance(got, sign_x=1.0, max_dist=2.0, corridor_half_width=0.35, stop_clearance=0.32)
        assert 0.0 <= safe_d <= 2.0

        ser = serialize_range_scan(got, robot_radius=0.30, cbf_activation_margin=0.14)
        assert len(ser["ranges"]) == 72
        assert ser["cbf_thresh"] == pytest.approx(0.44, abs=1e-3)
    finally:
        b.close()


def test_oracle_relation_signs_match_rep103():
    cfg = ConeSensorConfig(r_min=0.5, r_max=5.0, alpha=math.radians(60.0))
    b = Sim2DBackend(
        world={"A": (2.0, 1.0), "B": (3.0, -1.0)},
        sensor_config=cfg,
        start_pose=Pose2D(0.0, 0.0, 0.0),
    )
    try:
        s = OracleQualitativeSensor(b)
        v = s.observe(b)
        assert v.has_relation(LEFT_OF, "A", "B")
        assert v.has_relation(IN_FRONT_OF, "A", "B")
    finally:
        b.close()
