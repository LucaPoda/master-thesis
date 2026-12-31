"""Unit tests for Sim2DBackend and Panda3DBackend (incl. occlusion_3d & E-Stop)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from semantic_states.adapters import (
    Panda3DBackend,
    Sim2DBackend,
    create_backend,
    panda_to_rep103_pose,
    rep103_to_panda_yaw_deg,
    rep103_vel_to_panda_cmd,
)
from semantic_states.core.ports import RobotBackend
from semantic_states.core.types import Pose2D, VelocityCmd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MAP_2OBJ = ROOT_DIR / "config" / "maps" / "room_2obj.yaml"


def test_sim2d_protocol_motion_and_estop():
    backend = create_backend("sim2d", preset="2obj", kinematics="holonomic")
    assert isinstance(backend, RobotBackend)
    assert isinstance(backend, Sim2DBackend)
    assert backend.capabilities.supports_gt_pose is True

    p0 = backend.get_gt_pose()
    assert p0 is not None
    st = backend.step_velocity(VelocityCmd(0.4, 0.2, 0.3), dt=0.1)
    assert st.connected is True
    assert st.range_scan is not None
    assert st.visual_obs is not None
    assert st.odom_pose != Pose2D(0.0, 0.0, 0.0)

    # E-Stop freezes pose
    frozen_pose = backend.get_gt_pose()
    es = backend.emergency_stop()
    assert es.estop_active is True
    st_after = backend.step_velocity(VelocityCmd(1.0, 0.0, 1.0), dt=0.2)
    assert st_after.gt_pose == frozen_pose
    backend.close()


def test_rep103_panda3d_conversion_exact():
    p = panda_to_rep103_pose([1.0, 2.0, 0.9], 0.0)
    assert math.isclose(p.theta, math.pi / 2.0, abs_tol=1e-9)
    assert math.isclose(rep103_to_panda_yaw_deg(0.0), -90.0, abs_tol=1e-9)
    cmd = rep103_vel_to_panda_cmd(VelocityCmd(1.0, 0.5, 0.2), dt=0.1)
    assert np.allclose(cmd.velocity, [-0.5, 1.0, 0.0])
    assert cmd.body_frame is True


def test_panda3d_backend_protocol_and_occlusion_3d():
    with Panda3DBackend(MAP_2OBJ, kinematics="holonomic", headless=True, use_graphics=False, occlusion_3d=False) as b_no_occ:
        assert isinstance(b_no_occ, RobotBackend)
        objs = b_no_occ.get_object_positions()
        pa = np.array(objs["OBJ_A"], dtype=float)
        pb = np.array(objs["OBJ_B"], dtype=float)
        d = pb - pa
        d = d / np.linalg.norm(d)
        # Stand directly behind OBJ_A looking along the collinearity ray through OBJ_B
        q_col = pa - 1.8 * d
        heading = math.atan2(float(d[1]), float(d[0]))
        b_no_occ.set_gt_pose(Pose2D(float(q_col[0]), float(q_col[1]), heading))
        vis_no_occ = b_no_occ.observe_visual()
        assert vis_no_occ is not None
        ids_no_occ = {det.obj_id for det in vis_no_occ.detections}
        assert ids_no_occ == {"OBJ_A", "OBJ_B"}

    with Panda3DBackend(MAP_2OBJ, kinematics="holonomic", headless=True, use_graphics=False, occlusion_3d=True) as b_occ:
        objs = b_occ.get_object_positions()
        pa = np.array(objs["OBJ_A"], dtype=float)
        pb = np.array(objs["OBJ_B"], dtype=float)
        d = pb - pa
        d = d / np.linalg.norm(d)
        q_col = pa - 1.8 * d
        heading = math.atan2(float(d[1]), float(d[0]))
        b_occ.set_gt_pose(Pose2D(float(q_col[0]), float(q_col[1]), heading))
        vis_occ = b_occ.observe_visual()
        assert vis_occ is not None
        ids_occ = {det.obj_id for det in vis_occ.detections}
        assert ids_occ == {"OBJ_A"}, f"Expected OBJ_B occluded behind OBJ_A, got {ids_occ}"


def test_panda3d_headless_graphics_smoke():
    with Panda3DBackend(MAP_2OBJ, kinematics="diff_drive", headless=True, use_graphics=True, occlusion_3d=False) as b:
        st = b.step_velocity(VelocityCmd(0.2, 0.5, 0.1), dt=0.05)
        assert b.vy_nonzero_violations == 1
        assert st.range_scan is not None
        assert b.emergency_stop().estop_active is True
