"""Level 1 — Unit & Hypothesis property tests for smooth SE(2) walls, soft-max exclusion, and metric."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from v3.se2_cells import SE2CellModel
from v3.types import ConeSensorConfig, Pose2D


def _fd_grad(func, pose: Pose2D, eps: float = 1e-6) -> tuple[float, float, float]:
    gx = (func(Pose2D(pose.x + eps, pose.y, pose.theta)) - func(Pose2D(pose.x - eps, pose.y, pose.theta))) / (2 * eps)
    gy = (func(Pose2D(pose.x, pose.y + eps, pose.theta)) - func(Pose2D(pose.x, pose.y - eps, pose.theta))) / (2 * eps)
    gt = (func(Pose2D(pose.x, pose.y, pose.theta + eps)) - func(Pose2D(pose.x, pose.y, pose.theta - eps))) / (2 * eps)
    return (gx, gy, gt)


def test_analytical_wall_gradients_match_finite_differences():
    sensor = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    model = SE2CellModel(sensor, beta=8.0, beta_excl=14.0, cap=1.0)
    pa = (-0.9, 0.3)
    pb = (0.9, 0.9)

    poses = [
        Pose2D(0.0, -1.8, math.radians(75.0)),
        Pose2D(1.5, -0.7, math.radians(130.0)),
        Pose2D(-2.2, 1.4, math.radians(-20.0)),
        Pose2D(2.8, 2.3, math.radians(-145.0)),
        Pose2D(-0.9, -2.5, math.radians(90.0)),  # dead-ahead alignment with pa
    ]

    for pose in poses:
        checks = [
            ("g_max", lambda p: model.g_max(pa, p)),
            ("g_min", lambda p: model.g_min(pa, p)),
            ("g_plus", lambda p: model.g_plus(pa, p)),
            ("g_minus", lambda p: model.g_minus(pa, p)),
            ("h_left", lambda p: model.h_left(pa, pb, p)),
            ("h_front", lambda p: model.h_front(pa, pb, p)),
            ("excl_a", lambda p: model.exclusion_with_grad(pa, p)),
        ]
        for name, fn in checks:
            val, grad = fn(pose)
            assert math.isfinite(val)
            fd = _fd_grad(lambda p, f=fn: f(p)[0], pose)
            for a, b in zip(grad, fd):
                assert abs(a - b) < 1e-5, f"{name} grad mismatch at {pose}: analytic={grad}, fd={fd}"


def test_no_acos_cusp_dead_ahead_and_no_atan2_branch_cut_behind():
    sensor = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    model = SE2CellModel(sensor, beta=8.0, beta_excl=14.0)
    p = (2.5, 0.0)

    # Dead ahead (bearing == 0.0): g_plus and g_minus must be strictly smooth and finite
    pose_ahead = Pose2D(0.0, 0.0, 0.0)
    gp_v, gp_g = model.g_plus(p, pose_ahead)
    gm_v, gm_g = model.g_minus(p, pose_ahead)
    assert gp_v > 0.0 and gm_v > 0.0
    assert abs(gp_v - gm_v) < 1e-12
    for delta in (-1e-5, 1e-5):
        _, g_p = model.g_plus(p, Pose2D(0.0, 0.0, delta))
        for a, b in zip(gp_g, g_p):
            assert abs(a - b) < 1e-4

    # Behind robot (bearing crossing +pi / -pi): g_plus, g_minus, h_left, exclusion must stay continuous
    p_behind = (-2.5, 0.0)
    pose_pos = Pose2D(0.0, 0.0, 1e-5)
    pose_neg = Pose2D(0.0, 0.0, -1e-5)
    for fn in (
        lambda po: model.g_plus(p_behind, po),
        lambda po: model.g_minus(p_behind, po),
        lambda po: model.exclusion_with_grad(p_behind, po),
        lambda po: model.h_left(p_behind, (0.5, 1.0), po),
    ):
        v1, g1 = fn(pose_pos)
        v2, g2 = fn(pose_neg)
        assert abs(v1 - v2) < 1e-4
        for a, b in zip(g1, g2):
            assert abs(a - b) < 1e-3


def test_softmax_exclusion_smooth_across_ridge_not_frozen_argmax():
    """On the ridge where rmax and cone_plus tie, soft-max exclusion blends gradients smoothly."""
    sensor = ConeSensorConfig(r_min=1.0, r_max=4.0, alpha=math.radians(45.0))
    model = SE2CellModel(sensor, beta=8.0, beta_excl=12.0)
    obj = (0.0, 0.0)
    # Pose placed right on the corner where rho = r_max = 4.0 and bearing = +alpha
    theta_corner = math.radians(180.0 - 45.0)
    pose_ridge = Pose2D(4.0, 0.0, theta_corner)
    gmax_v, _ = model.g_max(obj, pose_ridge)
    gplus_v, _ = model.g_plus(obj, pose_ridge)
    assert abs(gmax_v) < 1e-9 and abs(gplus_v) < 1e-9

    # Sweep heading across ridge: gradient must vary smoothly without discontinuous jumps
    prev_g = None
    for ddeg in (-0.2, -0.1, 0.0, 0.1, 0.2):
        _, g = model.exclusion_with_grad(obj, Pose2D(4.0, 0.0, theta_corner + math.radians(ddeg)))
        if prev_g is not None:
            diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(g, prev_g)))
            assert diff < 0.35, f"Discontinuous exclusion gradient across ridge: {prev_g} -> {g}"
        prev_g = g


@given(
    x=st.floats(min_value=-5.5, max_value=5.5, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-5.5, max_value=5.5, allow_nan=False, allow_infinity=False),
    theta=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200, deadline=None)
def test_exclusion_inner_approximation_property(x: float, y: float, theta: float):
    """e_j(pose) >= 0 must guarantee object j is truly outside the truncated cone."""
    sensor = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    model = SE2CellModel(sensor, beta=8.0, beta_excl=14.0)
    obj = (0.0, 0.0)
    pose = Pose2D(x, y, theta)
    e_val, _ = model.exclusion_with_grad(obj, pose)
    xb, yb = pose.to_body(obj)
    rho = math.hypot(xb, yb)
    bearing = math.atan2(yb, xb)
    is_visible = (sensor.r_min <= rho <= sensor.r_max) and (abs(bearing) <= sensor.alpha)
    if e_val >= 0.0:
        assert not is_visible, f"Inner approximation violated at {pose}: e={e_val}, rho={rho}, b={bearing}"


def test_se2_riemannian_metric_consistency():
    sensor = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    for L in (0.5, 1.0, 2.5):
        model = SE2CellModel(sensor, characteristic_length=L)
        grad_w = (0.6, -0.8, 1.2)
        rg = model.riemannian_grad(grad_w)
        assert rg == pytest.approx((0.6, -0.8, 1.2 / (L * L)))
        rn = model.riemannian_norm(grad_w)
        assert rn == pytest.approx(math.sqrt(0.6**2 + (-0.8)**2 + (1.2 / L) ** 2))
        h = 0.05
        step = tuple(h * c / rn for c in rg)
        metric_len_sq = step[0] ** 2 + step[1] ** 2 + (L**2) * (step[2] ** 2)
        assert metric_len_sq == pytest.approx(h**2, rel=1e-9)

        p1 = Pose2D(0.0, 0.0, 0.1)
        p2 = Pose2D(1.0, 2.0, 0.1 + math.pi / 2.0)
        d2, g_d2 = model.se2_dist_sq_with_grad(p1, p2)
        assert d2 == pytest.approx(1.0 + 4.0 + 2.0 * L**2)
        fd = _fd_grad(lambda p: model.se2_dist_sq_with_grad(p, p2)[0], p1)
        for a, b in zip(g_d2, fd):
            assert abs(a - b) < 1e-5
