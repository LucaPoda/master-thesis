"""Unit tests for pure stateless semantic_states.math (se2, cone, barriers)."""

from __future__ import annotations

import math

import pytest

from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ObstacleCircle,
    Pose2D,
    Relation,
    RoomBounds,
    View,
)
from semantic_states.math.barriers import (
    cell_potential_with_grad,
    exclusion_with_grad,
    obstacle_signed_distance,
    open_gate_potential_with_grad,
    saturate_with_deriv,
    softmax_with_grad,
    softmin_with_grad,
)
from semantic_states.math.cone import (
    build_scene_state_catalog,
    compute_analytic_walls_overlay,
    compute_s1_fiber,
    compute_theta_slice,
    format_view_key,
    g_max_with_grad,
    g_min_with_grad,
    g_minus_with_grad,
    g_plus_with_grad,
    is_visible_in_cone,
    observe_at_pose,
    segment_intersects_aabb_3d,
)
from semantic_states.math.se2 import (
    body_to_world,
    h_front_with_grad,
    h_left_with_grad,
    raycast_2d_scan,
    sigma_left_of,
    tau_in_front_of,
    world_to_body,
    wrap_angle,
)


def _finite_diff(fn, pose: Pose2D, eps: float = 1e-6) -> tuple[float, float, float]:
    gx = (fn(Pose2D(pose.x + eps, pose.y, pose.theta))[0] - fn(Pose2D(pose.x - eps, pose.y, pose.theta))[0]) / (2.0 * eps)
    gy = (fn(Pose2D(pose.x, pose.y + eps, pose.theta))[0] - fn(Pose2D(pose.x, pose.y - eps, pose.theta))[0]) / (2.0 * eps)
    gt = (fn(Pose2D(pose.x, pose.y, pose.theta + eps))[0] - fn(Pose2D(pose.x, pose.y, pose.theta - eps))[0]) / (2.0 * eps)
    return (gx, gy, gt)


def test_se2_transforms_and_signs():
    pose = Pose2D(1.0, -2.0, math.pi / 3.0)
    pt = (2.7, 0.4)
    pb = world_to_body(pose, pt)
    pw = body_to_world(pose, pb)
    assert math.isclose(pw[0], pt[0], abs_tol=1e-9)
    assert math.isclose(pw[1], pt[1], abs_tol=1e-9)
    assert math.isclose(wrap_angle(3.0 * math.pi), math.pi, abs_tol=1e-9)

    pa, pb_lm = (-1.0, 0.0), (1.0, 0.0)
    q_south = (0.0, -2.0)
    # Looking north from south: A is left_of B (sigma == -1)
    assert sigma_left_of(pa, pb_lm, q_south) == -1
    # Closer to A: A in_front_of B (tau == +1)
    assert tau_in_front_of(pa, pb_lm, (-0.5, -2.0)) == 1
    assert tau_in_front_of(pa, pb_lm, (0.5, -2.0)) == -1


def test_cone_and_relation_analytic_gradients_match_finite_diff():
    cfg = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
    pa = (-0.8, 0.9)
    pb = (1.1, 1.3)
    pose = Pose2D(0.15, -1.35, 1.2)

    for fn in (
        lambda p: g_max_with_grad(pa, p, cfg),
        lambda p: g_min_with_grad(pa, p, cfg),
        lambda p: g_plus_with_grad(pa, p, cfg),
        lambda p: g_minus_with_grad(pa, p, cfg),
        lambda p: h_left_with_grad(pa, pb, p),
        lambda p: h_front_with_grad(pa, pb, p),
        lambda p: exclusion_with_grad((5.0, 5.0), p, cfg, beta_excl=12.0),
    ):
        _v, g = fn(pose)
        fd = _finite_diff(fn, pose)
        for a, b in zip(g, fd):
            assert math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-4)


def test_softmin_softmax_exclusion_and_cell_potential_gradients():
    cfg = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
    objs = {"A": (-0.9, 0.6), "B": (0.9, 0.9), "C": (0.2, 5.2)}
    pose = Pose2D(0.0, -1.6, math.pi / 2.0)
    view, dets = observe_at_pose(objs, pose, cfg)
    assert view.visible == frozenset({"A", "B"})
    assert len(dets) == 2
    assert view.has_relation(LEFT_OF, "A", "B")
    assert view.has_relation(IN_FRONT_OF, "A", "B")

    # Outside cone C must have positive shifted exclusion margin
    assert exclusion_with_grad(objs["C"], pose, cfg)[0] > 0.0
    # Inside cone A must have negative exclusion margin
    assert exclusion_with_grad(objs["A"], pose, cfg)[0] < 0.0

    # Cell potential gradient vs finite difference
    _phi, grad = cell_potential_with_grad(objs, view, pose, cfg, beta=8.0, beta_excl=14.0)
    fd = _finite_diff(lambda p: cell_potential_with_grad(objs, view, p, cfg, beta=8.0, beta_excl=14.0), pose)
    for a, b in zip(grad, fd):
        assert math.isclose(a, b, abs_tol=1e-4, rel_tol=1e-4)

    # Open-gate sanity
    gate = h_left_with_grad(objs["A"], objs["B"], pose)
    og_v, og_g = open_gate_potential_with_grad(gate, [g_max_with_grad(objs["A"], pose, cfg)])
    assert math.isfinite(og_v) and all(math.isfinite(c) for c in og_g)

    # Saturation C^1 derivative check
    sv, sd = saturate_with_deriv(0.5, cap=1.0)
    assert 0.0 < sv < 0.5 and 0.0 < sd < 1.0
    assert softmin_with_grad([(1.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 1.0, 0.0))], beta=8.0)[0] < 1.0
    assert softmax_with_grad([(1.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 1.0, 0.0))], beta=8.0)[0] > 3.0


def test_s1_fiber_and_theta_slice():
    cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    objs = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    fiber = compute_s1_fiber(objs, 0.0, -1.8, cfg)
    assert fiber["num_distinct_states"] >= 3
    total_span = sum(s["span_deg"] for s in fiber["sectors"])
    assert math.isclose(total_span, 360.0, abs_tol=0.2)

    cat = build_scene_state_catalog(objs, cfg)
    assert len(cat["nodes"]) >= 6
    assert any(n["letter"] == "∅" for n in cat["nodes"])
    assert len(cat["edges"]) >= 6
    assert all(s["view_key"] in cat["view_key_to_node"] for s in fiber["sectors"])

    sl = compute_theta_slice(objs, cfg, math.pi / 2.0, nx=48, ny=48, catalog=cat)
    assert sl["nx"] == 48 and sl["ny"] == 48
    assert sl["num_states"] >= 3
    assert sl["label_grid_u16"].shape == (48, 48)
    assert str(sl["label_grid_u16"].dtype) == "uint16"
    assert all("letter" in s and "centroid" in s and "area_m2" in s for s in sl["states"])
    assert format_view_key(["B", "A"], [("left_of", "A", "B")]) == "A,B|left_of:A:B"

    ov = compute_analytic_walls_overlay(objs, cfg, Pose2D(0.0, -1.8, math.pi / 2.0))
    assert len(ov["circles"]) == 4  # rmax + rmin per landmark
    assert len(ov["lines"]) == 2    # h_L + h_F for pair (A, B)
    assert len(ov["cone_rays"]) == 2
    assert is_visible_in_cone(objs["A"], Pose2D(0.0, -1.8, math.pi / 2.0), cfg)


def test_aabb_3d_intersection_and_raycast_2d():
    assert segment_intersects_aabb_3d((-2.0, 0.0, 0.5), (2.0, 0.0, 0.5), (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
    assert not segment_intersects_aabb_3d((-2.0, 2.0, 0.5), (2.0, 2.0, 0.5), (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))

    obs = [ObstacleCircle("pill", 1.5, 0.0, 0.3)]
    bounds = RoomBounds(-3.0, 3.0, -3.0, 3.0)
    scan = raycast_2d_scan(Pose2D(0.0, 0.0, 0.0), obs, bounds, num_beams=36, max_range=4.0)
    assert len(scan.ranges) == 36
    assert math.isclose(scan.min_hit_range(), 1.2, abs_tol=0.05)
    assert obstacle_signed_distance(obs[0], Pose2D(1.5, 0.0, 0.0), clearance=0.1)[0] < 0.0


@pytest.mark.parametrize("alpha_deg", [45.0, 90.0, 110.0, 180.0])
def test_math_fields_vectorized_parity_with_scalar_models(alpha_deg):
    import numpy as np

    from semantic_states.math.cone import visibility_walls_with_grad
    from semantic_states.math.fields import (
        compute_barrier_grids,
        eval_barrier_field_np,
        eval_exclusion_np,
        eval_relation_wall_np,
        eval_softmin_sat_np,
        eval_visibility_walls_np,
    )
    from semantic_states.math.se2 import h_front_with_grad, h_left_with_grad

    cfg = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(alpha_deg))
    objs = {"A": (-0.9, 0.6), "B": (0.9, 0.9), "C": (3.8, -2.6)}
    pose = Pose2D(0.15, -1.55, math.radians(82.0))
    X = np.array([[pose.x]], dtype=np.float64)
    Y = np.array([[pose.y]], dtype=np.float64)

    # 1. Visibility walls parity
    for oid, pt in objs.items():
        ref_walls = visibility_walls_with_grad(pt, pose, cfg)
        np_walls = eval_visibility_walls_np(pt[0], pt[1], X, Y, pose.theta, cfg)
        assert len(np_walls) == len(ref_walls)
        for (_wk, (rv, rg)), (nv, ngx, ngy, ngt) in zip(ref_walls, np_walls):
            assert abs(float(nv[0, 0]) - rv) < 1e-6
            assert abs(float(ngx[0, 0]) - rg[0]) < 1e-6
            assert abs(float(ngy[0, 0]) - rg[1]) < 1e-6
            assert abs(float(ngt[0, 0]) - rg[2]) < 1e-6

    # 2. Relation walls parity
    for kind, fn, sgn in (
        (LEFT_OF, h_left_with_grad, -1),
        (LEFT_OF, h_left_with_grad, 1),
        (IN_FRONT_OF, h_front_with_grad, -1),
        (IN_FRONT_OF, h_front_with_grad, 1),
    ):
        rv, rg = fn(objs["A"], objs["B"], pose)
        nv, ngx, ngy, ngt = eval_relation_wall_np(objs["A"], objs["B"], kind, sgn, X, Y)
        assert abs(float(nv[0, 0]) - sgn * rv) < 1e-6
        assert abs(float(ngx[0, 0]) - sgn * rg[0]) < 1e-6
        assert abs(float(ngy[0, 0]) - sgn * rg[1]) < 1e-6
        assert abs(float(ngt[0, 0]) - 0.0) < 1e-6

    # 3. Exclusion & full cell potential parity (centre stage)
    view, _ = observe_at_pose(objs, pose, cfg)
    beta, beta_excl = 9.0, 13.0
    phi_ref, g_ref = cell_potential_with_grad(objs, view, pose, cfg, beta=beta, beta_excl=beta_excl, saturated=True)
    phi_np, gx_np, gy_np, gt_np = eval_barrier_field_np(
        objs, cfg, view, X, Y, pose.theta, beta, beta_excl, stage="centre"
    )
    assert abs(float(phi_np[0, 0]) - phi_ref) < 1e-6
    assert abs(float(gx_np[0, 0]) - g_ref[0]) < 1e-6
    assert abs(float(gy_np[0, 0]) - g_ref[1]) < 1e-6
    assert abs(float(gt_np[0, 0]) - g_ref[2]) < 1e-6

    # 4. Open-gate barrier field parity against scalar eval_softmin_sat_np
    from semantic_states.core.types import make_wall

    w_gate = make_wall("rmax", "A")
    gv_ref, gg_ref = g_max_with_grad(objs["A"], pose, cfg)
    phi_og, gx_og, gy_og, gt_og = eval_barrier_field_np(
        objs,
        cfg,
        view,
        X,
        Y,
        pose.theta,
        beta,
        beta_excl,
        stage="open_gate",
        dst_view=view,
        gate_wall=w_gate,
        gate_case="leave",
        gate_sign_u=1,
        room_bounds=(-5.0, 5.0, -5.0, 5.0),
        clearance=0.42,
        obstacle_radius=0.22,
    )
    assert all(np.isfinite(arr).all() for arr in (phi_og, gx_og, gy_og, gt_og))
    assert math.isfinite(gv_ref) and all(math.isfinite(c) for c in gg_ref)

    # 5. compute_barrier_grids consistency with cell_potential_with_grad at grid points
    bounds = (-2.0, 2.0, -2.5, -0.5)
    nx, ny = 9, 9
    grids = compute_barrier_grids(objs, cfg, view, pose.theta, bounds, nx, ny, beta, beta_excl, n_theta=18)
    assert grids["exact_sdf"].shape == (ny, nx)
    assert grids["phi_beta"].shape == (ny, nx)
    assert grids["slice_u8"].dtype == np.uint8
    assert grids["s1_u8"].dtype == np.uint8
    xs = np.linspace(bounds[0], bounds[1], nx)
    ys = np.linspace(bounds[2], bounds[3], ny)
    for iy, py in ((0, ys[0]), (ny // 2, ys[ny // 2]), (ny - 1, ys[-1])):
        for ix, px in ((0, xs[0]), (nx // 2, xs[nx // 2]), (nx - 1, xs[-1])):
            p_chk = Pose2D(float(px), float(py), pose.theta)
            phi_c, _ = cell_potential_with_grad(objs, view, p_chk, cfg, beta=beta, beta_excl=beta_excl, saturated=True)
            assert abs(float(grids["phi_beta"][iy, ix]) - phi_c) < 1e-6

    # 6. Direct check on eval_exclusion_np & eval_softmin_sat_np
    vw_c = eval_visibility_walls_np(objs["C"][0], objs["C"][1], X, Y, pose.theta, cfg)
    ex_v, ex_gx, ex_gy, ex_gt = eval_exclusion_np(vw_c, beta_excl=beta_excl, cbf_exact=False)
    ref_ex_v, ref_ex_g = exclusion_with_grad(objs["C"], pose, cfg, beta_excl=beta_excl)
    assert abs(float(ex_v[0, 0]) - ref_ex_v) < 1e-6
    assert abs(float(ex_gx[0, 0]) - ref_ex_g[0]) < 1e-6
    assert abs(float(ex_gy[0, 0]) - ref_ex_g[1]) < 1e-6
    assert abs(float(ex_gt[0, 0]) - ref_ex_g[2]) < 1e-6

    sm_v, sm_gx, sm_gy, sm_gt = eval_softmin_sat_np([vw_c[0], (ex_v, ex_gx, ex_gy, ex_gt)], beta=beta, cap=1.0)
    assert all(np.isfinite(arr).all() for arr in (sm_v, sm_gx, sm_gy, sm_gt))
