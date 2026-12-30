"""TDD tests for the 100% egocentric image-space pipeline (zero centroids, zero drift)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import NoiseProfileCfg, load_v3_config
from v3.experiment import ExperimentRunner
from v3.image_controller import EgocentricImageController, image_wall_value_and_grad
from v3.runtime import RunSpec
from v3.sensors.noisy import NoisyQualitativeSensor
from v3.sensors.oracle import OracleQualitativeSensor, make_image_detection
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Pose2D,
    Relation,
    VelocityCmd,
    View,
    VisualObservation,
    Wall,
)


def _eval_wall_at_pose(world: dict[str, tuple[float, float]], sc: ConeSensorConfig, pose: Pose2D, kind: str, a: str, b: str, sign: int) -> float:
    pa = pose.to_body(world[a])
    ba = math.atan2(pa[1], pa[0])
    ra = math.hypot(pa[0], pa[1])
    s = 1.0 if sign >= 0 else -1.0
    if kind == "g_max":
        return sc.r_max - ra
    if kind == "g_min":
        return ra - sc.r_min
    if kind == "g_left":
        return sc.alpha - ba
    if kind == "g_right":
        return sc.alpha + ba
    pb = pose.to_body(world[b])
    bb = math.atan2(pb[1], pb[0])
    rb = math.hypot(pb[0], pb[1])
    if kind == LEFT_OF:
        return s * math.atan2(math.sin(ba - bb), math.cos(ba - bb))
    return s * (rb - ra)


def test_image_wall_jacobians_match_finite_differences():
    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(50.0))
    world = {"A": (2.2, 0.55), "B": (2.9, -0.45)}
    pose0 = Pose2D(0.3, -0.2, 0.15)
    dets = []
    for oid, pt in world.items():
        xb, yb = pose0.to_body(pt)
        dets.append(make_image_detection(oid, math.atan2(yb, xb), math.hypot(xb, yb), sc))
    vis_obs = VisualObservation(tuple(dets), sc.alpha, sc.r_min, sc.r_max, seq=1)

    eps = 1e-5
    cases = [
        ("g_max", "A", "", 1),
        ("g_min", "A", "", 1),
        ("g_left", "A", "", 1),
        ("g_right", "A", "", 1),
        (LEFT_OF, "A", "B", 1),
        (LEFT_OF, "A", "B", -1),
        (IN_FRONT_OF, "A", "B", 1),
        (IN_FRONT_OF, "A", "B", -1),
    ]
    c, s = math.cos(pose0.theta), math.sin(pose0.theta)
    for kind, a, b, sign in cases:
        res = image_wall_value_and_grad(vis_obs, kind, a, b, sign=sign)
        assert res is not None
        val, (gvx, gvy, gw) = res
        val_pose = _eval_wall_at_pose(world, sc, pose0, kind, a, b, sign)
        assert val == pytest.approx(val_pose, abs=1e-9)

        # Finite differences along body +X, +Y, +omega
        p_xp = Pose2D(pose0.x + eps * c, pose0.y + eps * s, pose0.theta)
        p_xm = Pose2D(pose0.x - eps * c, pose0.y - eps * s, pose0.theta)
        fd_vx = (_eval_wall_at_pose(world, sc, p_xp, kind, a, b, sign) - _eval_wall_at_pose(world, sc, p_xm, kind, a, b, sign)) / (2 * eps)

        p_yp = Pose2D(pose0.x - eps * s, pose0.y + eps * c, pose0.theta)
        p_ym = Pose2D(pose0.x + eps * s, pose0.y - eps * c, pose0.theta)
        fd_vy = (_eval_wall_at_pose(world, sc, p_yp, kind, a, b, sign) - _eval_wall_at_pose(world, sc, p_ym, kind, a, b, sign)) / (2 * eps)

        p_wp = Pose2D(pose0.x, pose0.y, pose0.theta + eps)
        p_wm = Pose2D(pose0.x, pose0.y, pose0.theta - eps)
        fd_w = (_eval_wall_at_pose(world, sc, p_wp, kind, a, b, sign) - _eval_wall_at_pose(world, sc, p_wm, kind, a, b, sign)) / (2 * eps)

        assert gvx == pytest.approx(fd_vx, abs=1e-5), f"{kind} gvx mismatch"
        assert gvy == pytest.approx(fd_vy, abs=1e-5), f"{kind} gvy mismatch"
        assert gw == pytest.approx(fd_w, abs=1e-5), f"{kind} gw mismatch"
        if kind in (LEFT_OF, IN_FRONT_OF):
            # Exact Freksa Rules R2 & R3: omega cancels identically!
            assert gw == 0.0


@pytest.mark.parametrize("kinematics", ["holonomic", "diff_drive"])
def test_egocentric_image_controller_crosses_walls_with_depth_bias(kinematics: str):
    cfg = load_v3_config()
    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(50.0))
    # Two objects separated cleanly so robot can cross both left_of and in_front_of without collision
    world = {"A": (2.2, 0.25), "B": (2.5, -0.25)}
    prof = NoiseProfileCfg(
        name="depth_bias_test",
        bearing_noise_std_rad=0.01,
        depth_rel_noise_std=0.05,
        depth_scale_bias_std=0.15,
    )
    dt = 0.05
    # Test crossing: left_of, in_front_of, vis_exit
    wall_cases = [
        Wall(LEFT_OF, "A", "B"),
        Wall(IN_FRONT_OF, "A", "B"),
        Wall("visibility", "A", ""),
    ]
    for wall in wall_cases:
        env = Sim2DEnv(world=world, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0), kinematics=kinematics)
        try:
            rs = env.make_range_sensor(cfg.odometry.range_sensor, seed=0)
            sensor = NoisyQualitativeSensor(env, prof, seed=1)
            ctrl = EgocentricImageController(
                sc,
                kinematics=kinematics,
                range_sensor=rs,
                sensor=sensor,
                v_max=1.2,
                omega_max=2.4,
                robot_radius=env.robot_radius,
            )
            z0 = sensor.observe(env)
            crossed = False
            for _ in range(180):
                cmd = ctrl.compute_wall_push(sensor.last_visual, z0, wall, dt)
                if kinematics == "diff_drive":
                    assert cmd.vy == 0.0
                _p, col = env.step_velocity(cmd, dt)
                assert not col
                z1 = sensor.observe(env)
                if wall.is_relation:
                    if {r for r in z1.relations if r.kind == wall.kind} != {r for r in z0.relations if r.kind == wall.kind}:
                        crossed = True
                        break
                else:
                    if wall.a not in z1.visible:
                        crossed = True
                        break
            assert crossed, f"Failed to cross {wall} in kinematics={kinematics}"
        finally:
            env.close()


def test_egocentric_pipeline_immune_to_stress_odom_drift(tmp_path: Path):
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=2,
            seed=0,
            explorer="egocentric_frontier",
            controller="clf_cbf",
            kinematics="holonomic",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="stress",
            noise_profile="layer1_cv",
            filter_mode="full_hmm",
            nav_k=4,
            label="ego_stress_2obj",
        ),
        save_replay=False,
    )
    assert res["geometry_source"] == "egocentric_image"
    assert "landmark_body_rmse_m" not in res
    assert res["semantic_wall_err_mean_m"] is not None
    assert res["total_collisions"] == 0
    assert res["max_odom_drift_m"] > 0.10  # Significant odometry drift present...
    assert res["weighted_node_volume_recall"] >= 0.90  # ...yet image-space pipeline stays rock solid!
    assert res["node_f1"] >= 0.90
    assert res["nav_success_rate"] >= 0.75


@pytest.mark.parametrize(
    "backend,kinematics",
    [
        ("2d", "holonomic"),
        ("2d", "diff_drive"),
        ("panda3d", "holonomic"),
    ],
)
def test_egocentric_pipeline_3obj_2d_and_panda3d_headless(tmp_path: Path, backend: str, kinematics: str):
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend=backend,
            n_objects=3,
            seed=0,
            explorer="egocentric_frontier",
            controller="clf_cbf",
            kinematics=kinematics,
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="realistic",
            noise_profile="none",
            filter_mode="none",
            nav_k=3,
            label=f"ego_3obj_{backend}_{kinematics}",
        ),
        save_replay=False,
    )
    assert res["total_collisions"] == 0
    assert "landmark_body_rmse_m" not in res
    assert res["semantic_wall_err_mean_m"] is not None
    assert res["weighted_node_volume_recall"] >= 0.85
    min_nav = 0.65 if kinematics == "holonomic" else 0.30
    assert res["nav_success_rate"] >= min_nav


def test_bayesian_resolver_uses_explicit_delta_fallback_and_start_reset():
    from v3.config import HMMResolverCfg
    from v3.filtering import BayesianStateResolver
    from v3.graph import StateGraph
    from v3.types import Pose2D, Relation, View

    g = StateGraph()
    res = BayesianStateResolver(HMMResolverCfg())
    v1 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}))
    v_flip = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "B")}))
    n0 = res.resolve(v1, g, current_node=None, pose_hint=Pose2D(0.0, 0.0, 0.0), motion_kind="start", obs_seq=1)

    # Pure rotation via explicit delta_theta with R2-R3 flip must trigger tempering violation
    res.resolve(v_flip, g, current_node=n0, pose_hint=Pose2D(0.0, 0.0, 0.2), motion_kind="holonomic", delta_s=0.0, delta_theta=0.2, obs_seq=2)
    assert res.last_belief_summary()["violation"] >= 2.0

    # Reset on motion_kind == "start" must clear _last_pose_hint so no spurious ds is computed
    res.resolve(v1, g, current_node=n0, pose_hint=Pose2D(10.0, 10.0, 0.0), motion_kind="start", obs_seq=3)
    assert res._last_pose_hint == Pose2D(10.0, 10.0, 0.0)
    # Fallback delta from pose_hint alone (delta_s=None, delta_theta=None)
    res.resolve(v_flip, g, current_node=n0, pose_hint=Pose2D(10.0, 10.0, 0.15), motion_kind="holonomic", obs_seq=4)
    assert res.last_belief_summary()["violation"] >= 2.0


def test_adjacent_pairs_for_order_and_open_ports():
    from v3.explorers_egocentric import EgocentricFrontierExplorer, adjacent_pairs_for_order
    from v3.graph import StateGraph
    from v3.types import Relation, View

    vis = frozenset({"A", "B", "C"})
    rels = frozenset({
        Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "A", "C"),
        Relation(IN_FRONT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "C"), Relation(IN_FRONT_OF, "B", "C"),
    })
    assert adjacent_pairs_for_order(vis, rels, LEFT_OF) == [("A", "B"), ("B", "C")]
    assert adjacent_pairs_for_order(vis, rels, IN_FRONT_OF) == [("B", "A"), ("A", "C")]

    g = StateGraph()
    n0 = g.add_node(View(vis, rels))
    ports = EgocentricFrontierExplorer.adjacent_open_ports(g, n0, set())
    rel_walls = {(w.kind, w.a, w.b) for _t, _s, _n, w in ports if w.is_relation}
    # Strictly O(k) adjacent pairs (4 relation walls total, NOT 6!)
    assert len(rel_walls) == 4
    vis_walls = {w.a for _t, _s, _n, w in ports if w.is_visibility}
    # ALL visible objects (including central object B/A) get visibility-exit ports
    assert vis_walls == {"A", "B", "C"}


def test_controller_qp_smoothness_and_lookahead_and_rot_fusion():
    from v3.image_controller import EgocentricImageController
    from v3.sensors.oracle import make_image_detection
    from v3.types import ConeSensorConfig, VelocityCmd, View, VisualObservation, Wall

    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(50.0))
    ctrl = EgocentricImageController(sc, kinematics="holonomic", smooth_weight=0.5)
    vis = VisualObservation(
        detections=(make_image_detection("A", 0.25, 2.2, sc), make_image_detection("B", -0.25, 2.6, sc)),
        alpha=sc.alpha, r_min=sc.r_min, r_max=sc.r_max, seq=1,
    )
    ctrl.reset_navigation()
    c1 = ctrl._solve_image_qp((1.0, 0.0, 0.0), guards=[], gate=None)
    assert c1.vx == pytest.approx(1.0, abs=1e-4)
    ctrl._prev_cmd = VelocityCmd(1.0, 0.0, 0.0)
    c2 = ctrl._solve_image_qp((0.0, 0.0, 0.0), guards=[], gate=None)
    # Continuity term pulls c2 smoothly toward previous command instead of jumping abruptly to 0
    assert c2.vx > 0.25

    # Lookahead produces small non-zero nudge when next-edge objects are visible
    vw = View(frozenset({"A", "B"}), frozenset())
    ctrl.set_lookahead_context(vw, (Wall(LEFT_OF, "A", "B"),))
    nx, ny, _nw = ctrl._lookahead_nudge(vis, vw)
    assert math.hypot(nx, ny) > 0.01


def test_scenarios_guarantee_360_visibility_from_start_and_corners():
    from v3.scenarios import _max_dist_to_nearest_object, generate_2d_scenario

    for n in (2, 3, 4, 5):
        for layout in ("default", "random"):
            sc = generate_2d_scenario(n_objects=n, layout=layout, seed=0)
            rb = sc["room_bounds"]
            cfg = sc["sensor_config"]
            sp = sc["start_pose"]
            objs = sc["world"]
            d_start = min(math.hypot(sp.x - ox, sp.y - oy) for ox, oy in objs.values())
            max_d = _max_dist_to_nearest_object(objs, rb, 0.30)
            assert d_start < cfg.r_max, f"{n}obj {layout} start too far: {d_start:.2f} >= {cfg.r_max}"
            assert max_d < cfg.r_max, f"{n}obj {layout} blind corner: {max_d:.2f} >= {cfg.r_max}"


def test_compare_state_graphs_macro_state_metrics_and_fp_penalty():
    from v3.graph import StateGraph
    from v3.gt_graph import GTStateGraph, compare_state_graphs

    gt_g = StateGraph()
    v_empty = View(frozenset(), frozenset())
    v_a = View(frozenset({"A"}), frozenset())
    v_b = View(frozenset({"B"}), frozenset())
    v_tiny = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}))
    v_fp = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "B", "A")}))

    n0 = gt_g.add_node(v_empty)
    na = gt_g.add_node(v_a)
    nb = gt_g.add_node(v_b)
    nt = gt_g.add_node(v_tiny)
    gt_g.link(n0, na, Wall("visibility", "A", ""), "rot", sign=0, category="visibility")
    gt_g.link(n0, nb, Wall("visibility", "B", ""), "rot", sign=0, category="visibility")
    gt_g.link(na, nt, Wall("visibility", "B", ""), "trans", sign=0, category="visibility")

    gt_meta = GTStateGraph(
        graph=gt_g,
        cell_areas={n0: 5.0, na: 2.0, nb: 2.0, nt: 0.04},
        cell_volumes={n0: 10.0, na: 3.0, nb: 3.0, nt: 0.01},
        edge_measures={
            (min(n0, na), max(n0, na)): 1.0,
            (min(n0, nb), max(n0, nb)): 1.0,
            (min(na, nt), max(na, nt)): 0.01,
        },
    )

    # Reconstructed graph finds all macro nodes/edges, misses tiny sliver -> Macro Recall/F1 == 1.0!
    rec_ok = StateGraph()
    rn0 = rec_ok.add_node(v_empty)
    rna = rec_ok.add_node(v_a)
    rnb = rec_ok.add_node(v_b)
    rec_ok.link(rn0, rna, Wall("visibility", "A", ""), "rot", sign=0, category="visibility")
    rec_ok.link(rn0, rnb, Wall("visibility", "B", ""), "rot", sign=0, category="visibility")
    c_ok = compare_state_graphs(gt_g, rec_ok, gt_meta=gt_meta, min_cell_area_m2=0.15, min_cell_volume_m2rad=0.05)
    assert c_ok.sig_gt_nodes == 3
    assert c_ok.sig_node_recall == pytest.approx(1.0)
    assert c_ok.sig_node_f1 == pytest.approx(1.0)
    assert c_ok.sig_edge_recall == pytest.approx(1.0)
    assert c_ok.sig_edge_f1 == pytest.approx(1.0)
    assert c_ok.node_recall < 1.0  # Absolute GT still reports the missing micro-cell

    # Valid micro-cell discovered is NEVER penalized as an FP
    rnt = rec_ok.add_node(v_tiny)
    rec_ok.link(rna, rnt, Wall("visibility", "B", ""), "trans", sign=0, category="visibility")
    c_micro = compare_state_graphs(gt_g, rec_ok, gt_meta=gt_meta, min_cell_area_m2=0.15, min_cell_volume_m2rad=0.05)
    assert c_micro.node_precision == pytest.approx(1.0)
    assert c_micro.sig_node_f1 == pytest.approx(1.0)

    # Real false positive STILL penalizes macro F1 via precision
    rec_ok.add_node(v_fp)
    c_fp = compare_state_graphs(gt_g, rec_ok, gt_meta=gt_meta, min_cell_area_m2=0.15, min_cell_volume_m2rad=0.05)
    assert c_fp.node_precision < 1.0
    assert c_fp.sig_node_f1 < 1.0


def test_hildreth_dual_qp_fast_and_satisfies_guards():
    import time
    from v3.image_controller import EgocentricImageController

    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
    ctrl = EgocentricImageController(sc, kinematics="holonomic")
    guards = [
        (0.08, (1.0, 0.0, 0.0)),
        (0.10, (0.0, 1.0, 0.0)),
        (0.12, (-0.5, 0.5, 0.8)),
        (0.09, (0.2, -0.8, -0.5)),
    ]
    t0 = time.perf_counter()
    cmd = VelocityCmd(0.0, 0.0, 0.0)
    for _ in range(200):
        cmd = ctrl._solve_image_qp((-1.0, -0.8, 0.5), guards=guards, gate=(0.3, (0.0, 1.0, 0.0)))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert dt_ms < 1.2, f"Dual QP too slow: {dt_ms:.3f} ms/call"
    assert abs(cmd.vx) <= ctrl.v_max + 1e-6
    assert abs(cmd.vy) <= ctrl.v_max + 1e-6
    assert abs(cmd.omega) <= ctrl.omega_max + 1e-6
    # Guard 0 (-vx wants to push vx >= 0) should be strongly respected
    assert cmd.vx > -0.2


def test_egocentric_2obj_random_zero_noise_100pct(tmp_path: Path):
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=2,
            layout="random",
            seed=0,
            explorer="egocentric_frontier",
            controller="clf_cbf",
            kinematics="holonomic",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="zero",
            noise_profile="none",
            filter_mode="none",
            nav_k=0,
        ),
        save_replay=False,
    )
    assert res["total_collisions"] == 0
    assert res["nodes_discovered"] == 7
    assert res["edges_discovered"] == 14
    assert res["node_f1"] == pytest.approx(1.0)
    assert res["edge_f1"] == pytest.approx(1.0)


def test_entry_centering_and_outer_first_3obj_budget(tmp_path: Path):
    from v3.image_controller import EgocentricImageController
    from v3.sensors.oracle import make_image_detection
    from v3.types import ConeSensorConfig, Relation, View, VisualObservation, Wall

    # Entry centering triggers when an object sits near the angular FOV margin
    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(50.0))
    ctrl = EgocentricImageController(sc, kinematics="holonomic")
    edge_b = float(sc.alpha) - 0.04  # ~2.3 deg inside +alpha margin
    vis = VisualObservation(
        detections=(
            make_image_detection("A", edge_b, 2.2, sc),
            make_image_detection("B", 0.15, 2.8, sc),
        ),
        alpha=sc.alpha,
        r_min=sc.r_min,
        r_max=sc.r_max,
        seq=1,
    )
    vw = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    ctrl.compute_wall_push(vis, vw, Wall(LEFT_OF, "A", "B"), dt=0.05)
    assert ctrl.last_phase == "align"
    assert ctrl._entry_center_steps == 1

    # Outer-first topological explorer cuts 3obj default steps substantially (< 35k steps)
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=3,
            layout="default",
            seed=0,
            explorer="egocentric_frontier",
            controller="clf_cbf",
            kinematics="holonomic",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="zero",
            noise_profile="none",
            filter_mode="none",
            nav_k=3,
        ),
        save_replay=False,
    )
    assert res["total_collisions"] == 0
    assert res["edge_f1"] >= 0.93
    assert res["explore_steps"] < 35000, f"Expected outer-first <35k steps, got {res['explore_steps']}"


def test_top_k_sensor_walls_exact_gt_and_e2e_5obj(tmp_path: Path):
    from v3.adapters.sim2d_env import Sim2DEnv
    from v3.gt_graph import build_reachable_gt_graph
    from v3.scenarios import generate_2d_scenario
    from v3.sensors.oracle import OracleQualitativeSensor
    from v3.types import Pose2D, Relation, View
    from v3.walls import deduce_walls

    # 1. Sensor trims to Top-3 nearest objects in FOV
    world = {
        "A": (1.5, 0.0),
        "B": (2.2, 0.2),
        "C": (2.9, -0.2),
        "D": (3.5, 0.1),
        "E": (4.0, -0.1),
    }
    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(55.0))
    env = Sim2DEnv(world=world, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))
    s_top3 = OracleQualitativeSensor(env, max_visible_objects=3)
    v_top3 = s_top3.observe(env)
    assert v_top3.visible == frozenset({"A", "B", "C"})
    assert len(s_top3.last_visual.detections) == 3

    # 2. deduce_walls recognizes 1-for-1 Top-3 swap as a single visibility wall without E2_multi_wall
    v_swap = View(
        frozenset({"A", "B", "D"}),
        frozenset({
            Relation(LEFT_OF, "B", "A"), Relation(LEFT_OF, "D", "A"), Relation(LEFT_OF, "B", "D"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "D"), Relation(IN_FRONT_OF, "B", "D"),
        }),
    )
    ded = deduce_walls(v_top3, v_swap, "trans", sign=0, max_visible_objects=3)
    assert len(ded.walls) == 1
    assert ded.edge_category == "visibility"
    assert not ded.violations

    # 3. Exact GT graph: Top-3 equals Full on 3obj, shrinks cleanly on 5obj
    sc3 = generate_2d_scenario(n_objects=3, layout="default", seed=0)
    b3 = sc3["room_bounds"]
    gt3_full = build_reachable_gt_graph(
        sc3["world"], sc3["sensor_config"], sc3["start_pose"],
        bounds=(b3.min_x, b3.max_x, b3.min_y, b3.max_y), obstacles=sc3["obstacles"], robot_radius=0.30, method="exact",
    )
    gt3_k3 = build_reachable_gt_graph(
        sc3["world"], sc3["sensor_config"], sc3["start_pose"],
        bounds=(b3.min_x, b3.max_x, b3.min_y, b3.max_y), obstacles=sc3["obstacles"], robot_radius=0.30, method="exact",
        max_visible_objects=3,
    )
    assert gt3_k3.graph.num_nodes == gt3_full.graph.num_nodes

    sc5 = generate_2d_scenario(n_objects=5, layout="default", seed=0)
    b5 = sc5["room_bounds"]
    gt5_full = build_reachable_gt_graph(
        sc5["world"], sc5["sensor_config"], sc5["start_pose"],
        bounds=(b5.min_x, b5.max_x, b5.min_y, b5.max_y), obstacles=sc5["obstacles"], robot_radius=0.30, method="exact",
    )
    gt5_k3 = build_reachable_gt_graph(
        sc5["world"], sc5["sensor_config"], sc5["start_pose"],
        bounds=(b5.min_x, b5.max_x, b5.min_y, b5.max_y), obstacles=sc5["obstacles"], robot_radius=0.30, method="exact",
        max_visible_objects=3,
    )
    assert gt5_k3.graph.num_nodes < gt5_full.graph.num_nodes

    # 4. E2E 5obj with max_visible_objects=3 finishes fast (< 25s, 0 collisions, high Macro NRec)
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=5,
            layout="default",
            seed=0,
            explorer="egocentric_frontier",
            controller="clf_cbf",
            kinematics="holonomic",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="zero",
            noise_profile="none",
            filter_mode="none",
            max_visible_objects=3,
            nav_k=2,
        ),
        save_replay=False,
    )
    assert res["max_visible_objects"] == 3
    assert res["total_collisions"] == 0
    assert res["elapsed_s"] < 25.0, f"5obj Top-3 took too long: {res['elapsed_s']}s"
    assert res["sig_node_recall"] >= 0.85, f"5obj Top-3 Macro NRec too low: {res['sig_node_recall']}"


def test_qp_adjacent_active_set_speed_5obj():
    import time
    from v3.image_controller import EgocentricImageController
    from v3.sensors.oracle import make_image_detection
    from v3.types import Relation, View, VisualObservation

    sc = ConeSensorConfig(r_min=0.8, r_max=5.0, alpha=math.radians(55.0))
    ctrl = EgocentricImageController(sc, kinematics="holonomic")
    ids = ["A", "B", "C", "D", "E"]
    dets = tuple(make_image_detection(oid, -0.5 + 0.25 * i, 1.5 + 0.55 * i, sc) for i, oid in enumerate(ids))
    vis_obs = VisualObservation(detections=dets, alpha=sc.alpha, r_min=sc.r_min, r_max=sc.r_max, seq=1)
    rels = set()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            rels.add(Relation(LEFT_OF, ids[j], ids[i]))
            rels.add(Relation(IN_FRONT_OF, ids[i], ids[j]))
    vw = View(frozenset(ids), frozenset(rels))

    # Adjacent guards reduce 20 relation guards down to 8!
    rel_g = ctrl._collect_rel_guards(vis_obs, vw, set(ids))
    assert len(rel_g) == 8
    guards = ctrl._collect_fov_guards(vis_obs, ids) + rel_g
    t0 = time.perf_counter()
    for _ in range(300):
        ctrl._solve_image_qp((0.6, 0.2, -0.1), guards=guards, guard_margin=0.06)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 300.0
    assert dt_ms < 0.5, f"5obj adjacent/active-set QP too slow: {dt_ms:.3f} ms/call"
