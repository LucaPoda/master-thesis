"""Unit tests for SE2CellModel gradients, FaceTargetedFunnel, CLFCBFCellController, and DijkstraPlanner."""

from __future__ import annotations

import math

import pytest

from semantic_states.adapters import create_backend
from semantic_states.control import CLFCBFCellController, FaceTargetedFunnel, SE2CellModel, run_single_hop
from semantic_states.core.graph import StateGraph
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Pose2D,
    Relation,
    StateClass,
    View,
    make_wall,
)
from semantic_states.evaluation import build_exact_arrangement_plan
from semantic_states.math.cone import compute_s1_fiber, observe_at_pose
from semantic_states.perception import OracleQualitativeSensor
from semantic_states.planning import DijkstraPlanner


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


def test_se2_cell_model_softmin_and_softmax_gradients():
    cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    objects = {"A": (-0.9, 0.3), "B": (0.9, 0.9), "C": (2.8, -2.5)}
    pose = Pose2D(0.0, -1.6, math.pi / 2.0)
    view, _ = observe_at_pose(objects, pose, cfg)
    assert view.visible == frozenset({"A", "B"})

    cm = SE2CellModel(cfg, beta=10.0, beta_excl=14.0)
    eps = 1e-6

    # soft-min cell potential (includes visibility, relations, and soft-max exclusion for C)
    _phi, (gx, gy, gt) = cm.cell_potential_with_grad(objects, view, pose, saturated=True)
    for idx, (dx, dy, dth) in enumerate(((eps, 0.0, 0.0), (0.0, eps, 0.0), (0.0, 0.0, eps))):
        vp = cm.cell_potential_with_grad(objects, view, Pose2D(pose.x + dx, pose.y + dy, pose.theta + dth), saturated=True)[0]
        vm = cm.cell_potential_with_grad(objects, view, Pose2D(pose.x - dx, pose.y - dy, pose.theta - dth), saturated=True)[0]
        fd = (vp - vm) / (2.0 * eps)
        an = (gx, gy, gt)[idx]
        assert abs(an - fd) < 1e-5, f"soft-min axis {idx}: analytic={an} fd={fd}"

    # shifted soft-max exclusion gradient on hidden object C
    _ev, (ex, ey, et) = cm.exclusion_with_grad(objects["C"], pose)
    for idx, (dx, dy, dth) in enumerate(((eps, 0.0, 0.0), (0.0, eps, 0.0), (0.0, 0.0, eps))):
        vp = cm.exclusion_with_grad(objects["C"], Pose2D(pose.x + dx, pose.y + dy, pose.theta + dth))[0]
        vm = cm.exclusion_with_grad(objects["C"], Pose2D(pose.x - dx, pose.y - dy, pose.theta - dth))[0]
        fd = (vp - vm) / (2.0 * eps)
        an = (ex, ey, et)[idx]
        assert abs(an - fd) < 1e-5, f"soft-max excl axis {idx}: analytic={an} fd={fd}"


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
            pair = (tuple(sorted(info.walls)), gt.view_of(u), gt.view_of(v))
            break
    assert pair is not None
    walls, src_view, dst_view = pair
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
def test_funnel_single_hop_zero_collisions(backend_kind):
    backend = create_backend(backend=backend_kind, preset="2obj", kinematics="holonomic", headless=True, use_graphics=False)
    try:
        cfg = backend.get_sensor_config()
        src_view, dst_view, walls, witness = _pick_edge_and_witness(backend, cfg)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        cm = SE2CellModel(cfg, beta=8.0, beta_excl=14.0)
        ctrl = FaceTargetedFunnel(cm, robot_radius=backend.robot_radius, range_sensor=_RangeAdapter(backend))
        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=walls,
            geometry=backend,
            dt=0.05,
            max_steps=300,
        )
        assert res["collisions"] == 0
        assert res["success"] is True, f"funnel/{backend_kind} failed: {res}"
    finally:
        backend.close()


@pytest.mark.parametrize("backend_kind", ["sim2d", "panda3d"])
@pytest.mark.parametrize("kinematics", ["holonomic", "diff_drive"])
def test_clf_cbf_single_hop_zero_collisions(backend_kind, kinematics):
    backend = create_backend(backend=backend_kind, preset="2obj", kinematics=kinematics, headless=True, use_graphics=False)
    try:
        cfg = backend.get_sensor_config()
        src_view, dst_view, walls, witness = _pick_edge_and_witness(backend, cfg)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        cm = SE2CellModel(cfg, beta=8.0, beta_excl=14.0)
        ctrl = CLFCBFCellController(
            cm,
            kinematics=kinematics,
            robot_radius=backend.robot_radius,
            range_sensor=_RangeAdapter(backend),
        )
        ctrl.reset_edge(src_view, dst_view, walls, witness, backend)
        cmd0 = ctrl.compute_velocity(witness, src_view, dst_view, walls, backend, 0.05)
        if kinematics == "diff_drive":
            assert cmd0.vy == 0.0

        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=walls,
            geometry=backend,
            dt=0.05,
            max_steps=480,
        )
        assert res["collisions"] == 0
        assert res["success"] is True, f"clf_cbf/{backend_kind}/{kinematics} failed: {res}"
    finally:
        backend.close()


@pytest.mark.parametrize("ctrl_kind,kinematics", [("funnel", "holonomic"), ("clf_cbf", "holonomic"), ("clf_cbf", "diff_drive")])
def test_center_at_goal_settle_phase_funnel_and_clf_cbf(ctrl_kind, kinematics):
    backend = create_backend(backend="sim2d", preset="2obj", kinematics=kinematics, headless=True, use_graphics=False)
    try:
        cfg = backend.get_sensor_config()
        src_view, dst_view, walls, witness = _pick_edge_and_witness(backend, cfg)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        cm = SE2CellModel(cfg, beta=8.0, beta_excl=14.0)
        if ctrl_kind == "funnel":
            ctrl = FaceTargetedFunnel(cm, robot_radius=backend.robot_radius, range_sensor=_RangeAdapter(backend))
        else:
            ctrl = CLFCBFCellController(cm, kinematics=kinematics, robot_radius=backend.robot_radius, range_sensor=_RangeAdapter(backend))
        res = run_single_hop(
            backend=backend,
            sensor=sensor,
            controller=ctrl,
            src_view=src_view,
            dst_view=dst_view,
            edge_walls=walls,
            geometry=backend,
            dt=0.05,
            max_steps=480,
            record_frames=True,
            center_at_goal=True,
            settle_steps=60,
        )
        assert res["collisions"] == 0
        assert res["success"] is True, f"{ctrl_kind}/{kinematics} center_at_goal failed: {res}"
        assert any(f["phase"] == "settle" for f in res["frames"])
    finally:
        backend.close()


def test_dijkstra_planner_5class_mask_rho_cert_and_blocked_edges():
    g = StateGraph()
    v0 = View(frozenset({"A"}), frozenset())
    v1 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B")}))
    v2 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A")}))
    v3 = View(frozenset({"A", "B"}), frozenset({Relation(IN_FRONT_OF, "A", "B")}))
    v4 = View(frozenset({"B"}), frozenset())

    n0 = g.add_node(v0, state_class=StateClass.CONF)
    n1 = g.add_node(v1, state_class=StateClass.CERT)
    n2 = g.add_node(v2, state_class=StateClass.HYP)
    n3 = g.add_node(v3, state_class=StateClass.CONF)
    n4 = g.add_node(v4, state_class=StateClass.CONF)

    w_a = make_wall("visibility", "B")
    w_l = make_wall(LEFT_OF, "A", "B")
    w_f = make_wall(IN_FRONT_OF, "A", "B")
    w_b = make_wall("visibility", "A")
    g.link(n0, n1, w_a, kind="trans")
    g.link(n1, n4, w_b, kind="trans")
    g.link(n0, n2, w_l, kind="trans")
    g.link(n2, n4, w_b, kind="trans")
    g.link(n0, n3, w_f, kind="trans")
    g.link(n3, n4, w_b, kind="trans")

    goal = lambda nid, _v: nid == n4
    # CONF + CERT mask excludes HYP (n2) and prefers n3 (CONF) over n1 (CERT with rho_cert=1.5)
    p = DijkstraPlanner(g, allowed_classes={StateClass.CONF, StateClass.CERT}, rho_cert=1.5)
    plan = p.plan_nav(n0, goal)
    assert plan is not None
    assert plan.nodes == (n0, n3, n4)
    assert plan.uses_cert_edges == 0

    # Block n0 -- n3 wall; planner must route through CERT node n1 (never HYP node n2)
    g.mark_edge_blocked(n0, w_f)
    assert g.is_edge_blocked(n0, w_f)
    plan2 = p.plan_nav(n0, goal)
    assert plan2 is not None
    assert plan2.nodes == (n0, n1, n4)
    assert plan2.uses_cert_edges == 1

    # Also block n0 -- n1; now no path exists under CONF U CERT
    g.mark_edge_blocked(n0, w_a)
    assert p.plan_nav(n0, goal) is None

    # Re-opening allows routing again
    g.unmark_edge_blocked(n0, w_f)
    plan3 = p.plan_nav(n0, goal)
    assert plan3 is not None and plan3.nodes == (n0, n3, n4)


def test_optional_wall_link_infer_edge_walls_and_multi_hop_helpers():
    from semantic_states.core.walls import deduce_walls, infer_edge_walls
    from semantic_states.math.cone import build_scene_state_catalog, default_scene_bounds
    from semantic_states.math.fields import find_witness_pose
    from semantic_states.planning import build_state_graph_from_catalog, plan_multi_hop, run_multi_hop

    # 1. StateGraph.link with wall=None avoids empty sentinel Wall("visibility", "", "")
    g_empty = StateGraph()
    va = View(frozenset({"A"}), frozenset())
    vb = View(frozenset({"B"}), frozenset())
    na = g_empty.add_node(va)
    nb = g_empty.add_node(vb)
    g_empty.link(na, nb, None, kind="trans", category="none")
    plan = plan_multi_hop(g_empty, na, lambda nid, _v: nid == nb)
    assert plan is not None
    assert plan.nodes == (na, nb)
    assert plan.walls == (None,)

    # 2. infer_edge_walls matches deduce_walls(..., "trans", 0).walls
    v_ab_l = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B")}))
    v_ab_r = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A")}))
    assert infer_edge_walls(va, v_ab_l) == deduce_walls(va, v_ab_l, "trans", 0).walls
    assert infer_edge_walls(v_ab_l, v_ab_r) == deduce_walls(v_ab_l, v_ab_r, "trans", 0).walls

    # 3. build_state_graph_from_catalog + run_multi_hop on a non-adjacent pair
    backend = create_backend(backend="sim2d", preset="2obj", kinematics="holonomic", headless=True, use_graphics=False)
    try:
        cfg = backend.get_sensor_config()
        objs = backend.get_object_positions()
        bounds = default_scene_bounds(objs, cfg)
        cat = build_scene_state_catalog(objs, cfg, bounds=bounds)
        g_cat, id_map = build_state_graph_from_catalog(cat)
        for _u, _v, info in g_cat.iter_edges():
            assert all(w.a != "" for w in info.walls)

        edge_pairs = {(int(e["u"]), int(e["v"])) for e in cat["edges"]} | {
            (int(e["v"]), int(e["u"])) for e in cat["edges"]
        }
        non_adj = None
        for n1 in cat["nodes"]:
            for n2 in cat["nodes"]:
                i1, i2 = int(n1["id"]), int(n2["id"])
                if i1 != i2 and (i1, i2) not in edge_pairs and n1["level"] >= 1 and n2["level"] >= 1:
                    non_adj = (i1, i2)
                    break
            if non_adj is not None:
                break
        assert non_adj is not None
        s_cid, d_cid = non_adj
        s_nid, d_nid = id_map[s_cid], id_map[d_cid]
        witness = find_witness_pose(objs, cfg, bounds, g_cat.view_of(s_nid), math.pi / 2.0, cat)
        backend.set_gt_pose(witness)
        sensor = OracleQualitativeSensor(backend, occlusion_3d=False)
        cm = SE2CellModel(cfg, beta=8.0, beta_excl=14.0)
        ctrl = CLFCBFCellController(cm, kinematics="holonomic", robot_radius=backend.robot_radius, range_sensor=_RangeAdapter(backend))
        planner = DijkstraPlanner(g_cat)
        mh = run_multi_hop(g_cat, planner, s_nid, d_nid, backend, sensor, ctrl, geometry=backend, dt=0.05, center_at_goal=True)
        assert mh.hops_executed >= 2
        assert mh.collisions == 0
        assert mh.reached_target is True
        assert any(f["phase"] == "settle" for f in mh.frames)
    finally:
        backend.close()
