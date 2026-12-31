"""Unit tests for EgocentricImageController: body-frame Jacobians and single-hop crossings."""

from __future__ import annotations

import math

import pytest

from semantic_states.adapters import create_backend
from semantic_states.control import EgocentricImageController, image_wall_value_and_grad, run_single_hop
from semantic_states.core.types import IN_FRONT_OF, LEFT_OF, ConeSensorConfig, ImageDetection, Pose2D, VisualObservation
from semantic_states.evaluation import build_exact_arrangement_plan
from semantic_states.math.cone import compute_s1_fiber, make_image_detection, observe_at_pose
from semantic_states.perception import OracleQualitativeSensor


class _RangeAdapter:
    def __init__(self, backend) -> None:
        self._b = backend

    @property
    def max_range(self) -> float:
        sc = self._b.get_range_scan()
        return float(sc.range_max) if sc is not None else 2.5

    def scan(self):
        sc = self._b.get_range_scan()
        assert sc is not None
        return sc


def _shifted_obs(
    pts_body: dict[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    dx_b: float,
    dy_b: float,
    dth: float,
) -> VisualObservation:
    c, s = math.cos(dth), math.sin(dth)
    dets: list[ImageDetection] = []
    for oid, (xb, yb) in pts_body.items():
        rx, ry = xb - dx_b, yb - dy_b
        nx = c * rx + s * ry
        ny = -s * rx + c * ry
        rho = math.hypot(nx, ny)
        bearing = math.atan2(ny, nx)
        dets.append(make_image_detection(oid, bearing, rho, cfg))
    return VisualObservation(detections=tuple(dets), alpha=cfg.alpha, r_min=cfg.r_min, r_max=cfg.r_max, seq=1)


@pytest.mark.parametrize(
    "wall_kind,a,b,sign",
    [
        ("g_max", "A", "", 1),
        ("g_min", "A", "", 1),
        ("g_left", "A", "", 1),
        ("g_right", "A", "", 1),
        (LEFT_OF, "A", "B", 1),
        (LEFT_OF, "A", "B", -1),
        (IN_FRONT_OF, "A", "B", 1),
        (IN_FRONT_OF, "A", "B", -1),
    ],
)
def test_image_wall_value_and_grad_matches_body_frame_finite_diff(wall_kind, a, b, sign):
    cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    pts = {"A": (2.3, 0.55), "B": (3.1, -0.45)}
    obs0 = _shifted_obs(pts, cfg, 0.0, 0.0, 0.0)
    res = image_wall_value_and_grad(obs0, wall_kind, a, b, sign=sign)
    assert res is not None
    _val, (gvx, gvy, gw) = res

    eps = 1e-6
    for idx, (dx, dy, dth) in enumerate(((eps, 0.0, 0.0), (0.0, eps, 0.0), (0.0, 0.0, eps))):
        vp = image_wall_value_and_grad(_shifted_obs(pts, cfg, dx, dy, dth), wall_kind, a, b, sign=sign)[0]
        vm = image_wall_value_and_grad(_shifted_obs(pts, cfg, -dx, -dy, -dth), wall_kind, a, b, sign=sign)[0]
        fd = (vp - vm) / (2.0 * eps)
        an = (gvx, gvy, gw)[idx]
        assert abs(an - fd) < 1e-5, f"{wall_kind}(sign={sign}) axis {idx}: analytic={an} fd={fd}"


def _pick_edge_and_witness(backend, cfg):
    objects = backend.get_object_positions()
    rb = backend.get_room_bounds()
    b_tup = None if rb is None else (rb.min_x, rb.max_x, rb.min_y, rb.max_y)
    plan = build_exact_arrangement_plan(
        objects=objects,
        sensor_config=cfg,
        start_pose=backend.start_pose,
        bounds=b_tup,
        obstacles=tuple(backend.get_obstacles()),
        robot_radius=backend.robot_radius,
    )
    gt = plan.gt.graph
    pair = None
    for u, v, info in sorted(gt.iter_edges(), key=lambda x: (-len(gt.view_of(x[0]).visible), x[0], x[1])):
        if len(gt.view_of(u).visible) >= 2 and len(gt.view_of(v).visible) >= 2:
            pair = (u, v, tuple(sorted(info.walls)), gt.view_of(u), gt.view_of(v))
            break
    assert pair is not None
    _u, _v, walls, src_view, dst_view = pair
    witness = backend.start_pose
    best_area = -1.0
    for pt, f_area, _rv, views in plan.face_stations:
        if src_view in views and f_area > best_area:
            qx, qy = float(pt[0]), float(pt[1])
            fib = compute_s1_fiber(objects, qx, qy, cfg)
            for sec in fib["sectors"]:
                if set(sec["visible"]) == set(src_view.visible):
                    cand = Pose2D(qx, qy, math.radians(sec["mid_deg"]))
                    if observe_at_pose(objects, cand, cfg)[0] == src_view:
                        witness = cand
                        best_area = f_area
                        break
    return src_view, dst_view, walls, witness


@pytest.mark.parametrize("backend_kind", ["sim2d", "panda3d"])
@pytest.mark.parametrize("kinematics", ["holonomic", "diff_drive"])
def test_egocentric_single_hop_zero_collisions(backend_kind, kinematics):
    backend = create_backend(
        backend=backend_kind,
        preset="2obj",
        kinematics=kinematics,
        headless=True,
        use_graphics=False,
        occlusion_3d=False,
    )
    try:
        cfg = backend.get_sensor_config()
        src_view, dst_view, walls, witness = _pick_edge_and_witness(backend, cfg)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        ctrl = EgocentricImageController(
            cfg,
            kinematics=kinematics,
            range_sensor=_RangeAdapter(backend),
            sensor=sensor,
            robot_radius=backend.robot_radius,
        )
        # Verify diff_drive strictly outputs vy == 0.0
        cur_view = sensor.observe(backend)
        ctrl.reset_edge(src_view, dst_view, walls, witness, None)
        cmd0 = ctrl.compute_velocity(witness, src_view, dst_view, walls, None, 0.05)
        if kinematics == "diff_drive":
            assert cmd0.vy == 0.0
        assert cur_view == src_view

        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=walls,
            geometry=None,
            dt=0.05,
            max_steps=480,
        )
        assert res["collisions"] == 0
        assert res["success"] is True, f"{backend_kind}/{kinematics} failed: {res}"
    finally:
        backend.close()


@pytest.mark.parametrize("kinematics", ["holonomic", "diff_drive"])
def test_egocentric_center_at_goal_settle_phase(kinematics):
    backend = create_backend(backend="sim2d", preset="2obj", kinematics=kinematics, headless=True, use_graphics=False)
    try:
        cfg = backend.get_sensor_config()
        src_view, dst_view, walls, witness = _pick_edge_and_witness(backend, cfg)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        ctrl = EgocentricImageController(
            cfg,
            kinematics=kinematics,
            range_sensor=_RangeAdapter(backend),
            sensor=sensor,
            robot_radius=backend.robot_radius,
        )
        # Verify compute_center_velocity respects diff_drive vy == 0.0
        obs = sensor.observe(backend)
        c_cmd = ctrl.compute_center_velocity(sensor.last_visual, obs, 0.05)
        if kinematics == "diff_drive":
            assert c_cmd.vy == 0.0

        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=walls,
            geometry=None,
            dt=0.05,
            max_steps=480,
            record_frames=True,
            center_at_goal=True,
            settle_steps=60,
        )
        assert res["collisions"] == 0
        assert res["success"] is True, f"egocentric/{kinematics} center_at_goal failed: {res}"
        assert any(f["phase"] == "settle" for f in res["frames"])
    finally:
        backend.close()
