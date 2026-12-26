"""Level 1 — Unit tests for Reachable Free-Space GT State Graph and comparison metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.graph import StateGraph
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.types import ConeSensorConfig, Pose2D, make_wall


def test_gt_graph_two_object_palopoli_exact_7_nodes_14_edges():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    gt = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        n_xy=100,
        n_theta=72,
    )
    assert gt.graph.num_nodes == 7
    assert gt.graph.num_edges == 14
    vis_edges = [e for e in gt.graph.iter_edges() if e[2].category == "visibility"]
    rel_edges = [e for e in gt.graph.iter_edges() if e[2].category == "relation"]
    assert len(vis_edges) == 10
    assert len(rel_edges) == 4


def test_gt_graph_filters_unreachable_region_behind_wall():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))

    # Solid wall along y = 0.0 blocking robot started at y = -1.8 from entering y >= 0.0
    def free_space_fn(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return ys < -0.1

    gt_full = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        n_xy=80,
        n_theta=72,
    )
    gt_blocked = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        free_space_fn=free_space_fn,
        n_xy=80,
        n_theta=72,
    )
    assert gt_blocked.graph.num_nodes < gt_full.graph.num_nodes
    assert gt_blocked.graph.num_edges < gt_full.graph.num_edges


def test_compare_state_graphs_exact_prf1_and_breakdown():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    gt = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        n_xy=80,
        n_theta=72,
    )
    # Identical graph -> all P/R/F1 == 1.0
    rep_perfect = compare_state_graphs(gt.graph, gt.graph)
    assert rep_perfect.node_f1 == 1.0
    assert rep_perfect.edge_f1 == 1.0
    assert rep_perfect.vis_edge_f1 == 1.0
    assert rep_perfect.rel_edge_f1 == 1.0
    assert rep_perfect.missing_vis_edges == []
    assert rep_perfect.missing_rel_edges == []

    # Drop one relation edge and add one spurious visibility edge
    recon = StateGraph()
    id_map = {}
    for nid in gt.graph.node_ids():
        id_map[nid] = recon.add_node(gt.graph.view_of(nid))
    dropped_rel = False
    for u, v, info in gt.graph.iter_edges():
        if not dropped_rel and info.category == "relation":
            dropped_rel = True
            continue
        for w in info.walls:
            for k in info.kinds:
                recon.link(id_map[u], id_map[v], w, k)
    # Spurious edge between two unconnected nodes
    all_nodes = list(id_map.values())
    empty_id = next(n for n in all_nodes if len(recon.view_of(n).visible) == 0)
    both_id = next(n for n in all_nodes if len(recon.view_of(n).visible) == 2)
    recon.link(empty_id, both_id, make_wall("visibility", "A"), "trans")

    rep = compare_state_graphs(gt.graph, recon)
    assert rep.node_f1 == 1.0
    assert len(rep.missing_rel_edges) == 1
    assert len(rep.spurious_vis_edges) == 1
    assert rep.rel_edge_recall < 1.0 and rep.rel_edge_precision == 1.0
    assert rep.vis_edge_recall == 1.0 and rep.vis_edge_precision < 1.0


def test_gt_graph_supports_8_and_10_objects_no_overflow_and_reports_unreachable():
    from v3.web.scenarios import generate_2d_scenario

    for n in (8, 10):
        sc = generate_2d_scenario(n_objects=n, layout="touching_cluster", seed=1)
        obs = sc["obstacles"]
        bounds = sc["room_bounds"]

        def free_fn(X: np.ndarray, Y: np.ndarray, obs_list=obs, b=bounds) -> np.ndarray:
            mask = (
                (X >= b.min_x + 0.30)
                & (X <= b.max_x - 0.30)
                & (Y >= b.min_y + 0.30)
                & (Y <= b.max_y - 0.30)
            )
            for o in obs_list:
                mask &= ((X - o.x) ** 2 + (Y - o.y) ** 2) >= (o.radius + 0.30) ** 2
            return mask

        gt = build_reachable_gt_graph(
            objects=sc["world"],
            sensor_config=sc["sensor_config"],
            start_pose=sc["start_pose"],
            bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
            free_space_fn=free_fn,
            n_xy=32,
            n_theta=16,
            min_component_voxels=2,
            min_face_voxels=1,
        )
        reachable_views = {gt.graph.view_of(nid).canonical_key() for nid in gt.graph.node_ids()}
        assert gt.method == "grid"
        assert gt.graph.num_nodes > 0
        assert gt.theoretical_view_count >= len(reachable_views)
        assert 0 <= gt.unreachable_view_count <= gt.theoretical_view_count - len(reachable_views)


def test_exact_gt_two_object_palopoli_and_volumes():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    gt = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        method="exact",
    )
    assert gt.method == "exact"
    assert gt.graph.num_nodes == 7
    assert gt.graph.num_edges == 14
    vis_edges = [e for e in gt.graph.iter_edges() if e[2].category == "visibility"]
    rel_edges = [e for e in gt.graph.iter_edges() if e[2].category == "relation"]
    assert len(vis_edges) == 10
    assert len(rel_edges) == 4
    assert gt.unreachable_view_count == 0
    assert gt.theoretical_view_count == 7
    for nid in gt.graph.node_ids():
        assert gt.cell_volumes[nid] > 0.0


def test_exact_gt_three_object_matches_fine_grid_100pct():
    world = {"A": (-1.2, 0.2), "B": (1.0, 1.1), "C": (0.1, -0.6)}
    sensor_cfg = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
    start = Pose2D(0.0, -2.5, 0.0)
    bounds = (-6.0, 6.0, -5.5, 6.0)

    gt_exact = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=start,
        bounds=bounds,
        method="exact",
    )
    gt_grid = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=start,
        bounds=bounds,
        n_xy=140,
        n_theta=72,
        method="grid",
    )
    assert gt_exact.method == "exact"
    assert gt_grid.method == "grid"
    cmp = compare_state_graphs(gt_grid.graph, gt_exact.graph)
    assert cmp.node_f1 == 1.0
    assert cmp.edge_f1 == 1.0
    assert cmp.vis_edge_f1 == 1.0
    assert cmp.rel_edge_f1 == 1.0


def test_exact_gt_non_45deg_cones_match_fine_grid():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    start = Pose2D(0.0, -1.8, 0.0)
    bounds = (-5.5, 5.5, -5.0, 5.5)

    for alpha_deg in (30.0, 60.0):
        sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(alpha_deg))
        gt_exact = build_reachable_gt_graph(
            objects=world,
            sensor_config=sensor_cfg,
            start_pose=start,
            bounds=bounds,
            method="exact",
        )
        gt_grid = build_reachable_gt_graph(
            objects=world,
            sensor_config=sensor_cfg,
            start_pose=start,
            bounds=bounds,
            n_xy=120,
            n_theta=96,
            method="grid",
        )
        cmp = compare_state_graphs(gt_grid.graph, gt_exact.graph)
        assert cmp.node_f1 == 1.0, f"alpha={alpha_deg}: node F1={cmp.node_f1}, missing={cmp.missing_nodes}, spurious={cmp.spurious_nodes}"
        assert cmp.edge_f1 == 1.0, f"alpha={alpha_deg}: edge F1={cmp.edge_f1}, missing_v={cmp.missing_vis_edges}, spurious_v={cmp.spurious_vis_edges}, missing_r={cmp.missing_rel_edges}, spurious_r={cmp.spurious_rel_edges}"


def test_exact_gt_obstacles_circle_and_box_unreachable_pocket():
    from v3.types import ObstacleBox, ObstacleCircle

    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sensor_cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    bounds = (-5.5, 5.5, -5.0, 5.5)

    # Box wall completely sealing off the upper half of the room (y >= 0.0)
    wall = [ObstacleBox("wall", -5.5, 5.5, -0.1, 0.2)]
    for sq in (False, True):
        gt_box = build_reachable_gt_graph(
            objects=world,
            sensor_config=sensor_cfg,
            start_pose=Pose2D(0.0, -1.8, 0.0),
            bounds=bounds,
            obstacles=wall,
            robot_radius=0.30,
            square_box_clearance=sq,
            method="exact",
        )
        reach_views = {gt_box.graph.view_of(nid).canonical_key() for nid in gt_box.graph.node_ids()}
        assert gt_box.method == "exact"
        assert gt_box.unreachable_view_count > 0
        assert len(reach_views) + gt_box.unreachable_view_count == gt_box.theoretical_view_count

    # Circular obstacle ring enclosing a small pocket around (0, 0.6)
    ring_obs = [
        ObstacleCircle(f"o{i}", 0.55 * math.cos(2.0 * math.pi * i / 6), 0.6 + 0.55 * math.sin(2.0 * math.pi * i / 6), 0.25)
        for i in range(6)
    ]
    gt_ring = build_reachable_gt_graph(
        objects=world,
        sensor_config=sensor_cfg,
        start_pose=Pose2D(0.0, -2.2, 0.0),
        bounds=bounds,
        obstacles=ring_obs,
        robot_radius=0.30,
        method="exact",
    )
    reach_ring = {gt_ring.graph.view_of(nid).canonical_key() for nid in gt_ring.graph.node_ids()}
    assert gt_ring.method == "exact"
    assert len(reach_ring) + gt_ring.unreachable_view_count == gt_ring.theoretical_view_count


def test_exact_gt_10_objects_default_and_touching_cluster_fast_and_exact():
    import time
    from v3.web.scenarios import generate_2d_scenario

    s_def = generate_2d_scenario(n_objects=10, layout="default", seed=0)
    b_def = s_def["room_bounds"]
    t0 = time.perf_counter()
    gt_def = build_reachable_gt_graph(
        objects=s_def["world"],
        sensor_config=s_def["sensor_config"],
        start_pose=s_def["start_pose"],
        bounds=(b_def.min_x, b_def.max_x, b_def.min_y, b_def.max_y),
        obstacles=s_def["obstacles"],
        robot_radius=0.30,
        method="exact",
    )
    dt_def = time.perf_counter() - t0
    reach_def = {gt_def.graph.view_of(nid).canonical_key() for nid in gt_def.graph.node_ids()}
    assert gt_def.method == "exact"
    assert len(reach_def) >= 800
    assert len(reach_def) + gt_def.unreachable_view_count == gt_def.theoretical_view_count
    assert dt_def < 15.0

    s_tc = generate_2d_scenario(n_objects=10, layout="touching_cluster", seed=0)
    b_tc = s_tc["room_bounds"]
    t1 = time.perf_counter()
    gt_tc = build_reachable_gt_graph(
        objects=s_tc["world"],
        sensor_config=s_tc["sensor_config"],
        start_pose=s_tc["start_pose"],
        bounds=(b_tc.min_x, b_tc.max_x, b_tc.min_y, b_tc.max_y),
        obstacles=s_tc["obstacles"],
        robot_radius=0.30,
        method="exact",
    )
    dt_tc = time.perf_counter() - t1
    reach_tc = {gt_tc.graph.view_of(nid).canonical_key() for nid in gt_tc.graph.node_ids()}
    assert gt_tc.method == "exact"
    assert gt_tc.unreachable_view_count > 0
    assert len(reach_tc) + gt_tc.unreachable_view_count == gt_tc.theoretical_view_count
    assert dt_tc < 15.0


def test_grid_fallback_unreachable_count_not_inflated_by_min_component():
    from v3.web.scenarios import generate_2d_scenario

    sc = generate_2d_scenario(n_objects=10, layout="default", seed=0)
    b = sc["room_bounds"]
    gt_filtered = build_reachable_gt_graph(
        objects=sc["world"],
        sensor_config=sc["sensor_config"],
        start_pose=sc["start_pose"],
        bounds=(b.min_x, b.max_x, b.min_y, b.max_y),
        n_xy=40,
        n_theta=20,
        min_component_voxels=25,
        min_face_voxels=8,
        method="grid",
    )
    assert gt_filtered.method == "grid"
    # No obstacles / full free space -> 0 truly unreachable views even when min_component_voxels drops small cells
    assert gt_filtered.unreachable_view_count == 0
    filtered_views = {gt_filtered.graph.view_of(nid).canonical_key() for nid in gt_filtered.graph.node_ids()}
    assert len(filtered_views) < gt_filtered.theoretical_view_count


def test_weighted_gt_metrics_exact_and_room_size_invariant():
    world = {"A": (-1.2, 0.2), "B": (1.0, 1.1), "C": (0.1, -0.6)}
    sc = ConeSensorConfig(r_min=0.8, r_max=4.5, alpha=math.radians(45.0))
    start = Pose2D(0.0, -2.5, 0.0)

    gt_small = build_reachable_gt_graph(
        objects=world,
        sensor_config=sc,
        start_pose=start,
        bounds=(-6.0, 6.0, -5.5, 6.0),
        tighten_bounds=False,
        method="exact",
    )
    gt_large = build_reachable_gt_graph(
        objects=world,
        sensor_config=sc,
        start_pose=start,
        bounds=(-15.0, 15.0, -15.0, 15.0),
        tighten_bounds=False,
        method="exact",
    )

    for nid in gt_small.graph.node_ids():
        assert gt_small.cell_areas[nid] > 0.0
        assert gt_small.cell_volumes[nid] > 0.0
    for u, v, _info in gt_small.graph.iter_edges():
        assert gt_small.edge_measures[(min(u, v), max(u, v))] > 0.0

    # Aggregate non-empty views by volume to pick the smallest and largest semantic views
    vol_by_vk: dict[tuple, float] = {}
    for nid in gt_small.graph.node_ids():
        vw = gt_small.graph.view_of(nid)
        if not vw.visible:
            continue
        vk = vw.canonical_key()
        vol_by_vk[vk] = vol_by_vk.get(vk, 0.0) + gt_small.cell_volumes[nid]
    smallest_vk = min(vol_by_vk, key=lambda k: vol_by_vk[k])
    largest_vk = max(vol_by_vk, key=lambda k: vol_by_vk[k])

    def _drop_view(g_src: StateGraph, drop_vk: tuple) -> StateGraph:
        g_out = StateGraph()
        imap = {}
        for nid in g_src.node_ids():
            vw = g_src.view_of(nid)
            if vw.canonical_key() == drop_vk:
                continue
            imap[nid] = g_out.add_node(vw)
        for u, v, info in g_src.iter_edges():
            if u in imap and v in imap:
                for w in info.walls:
                    for k in info.kinds:
                        g_out.link(imap[u], imap[v], w, k)
        return g_out

    rec_drop_small = _drop_view(gt_small.graph, smallest_vk)
    rec_drop_large = _drop_view(gt_small.graph, largest_vk)

    rep_small_s = compare_state_graphs(gt_small, rec_drop_small)
    rep_small_l = compare_state_graphs(gt_small, rec_drop_large)
    rep_large_s = compare_state_graphs(gt_large, rec_drop_small)

    # Unweighted recall drops identically, while weighted recall penalizes tiny slivers far less
    assert rep_small_s.node_recall == pytest.approx(rep_small_l.node_recall)
    assert rep_small_s.weighted_node_volume_recall > rep_small_l.weighted_node_volume_recall
    assert rep_small_s.weighted_node_area_recall > rep_small_l.weighted_node_area_recall
    assert rep_small_s.missing_nodes[0]["volume_se2"] >= 0.0

    # Strict room-size invariance: excluding empty view Ø yields identical node volume/area recall
    assert rep_small_s.weighted_node_volume_recall == pytest.approx(rep_large_s.weighted_node_volume_recall, abs=1e-4)
    assert rep_small_s.weighted_node_area_recall == pytest.approx(rep_large_s.weighted_node_area_recall, abs=1e-4)


def test_weighted_gt_metrics_grid_fallback():
    world = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sc = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    gt = build_reachable_gt_graph(
        objects=world,
        sensor_config=sc,
        start_pose=Pose2D(0.0, -1.8, 0.0),
        bounds=(-5.5, 5.5, -5.0, 5.5),
        n_xy=60,
        n_theta=48,
        method="grid",
    )
    assert gt.method == "grid"
    for nid in gt.graph.node_ids():
        assert gt.cell_areas[nid] > 0.0
        assert gt.cell_volumes[nid] > 0.0
    for u, v, _info in gt.graph.iter_edges():
        assert gt.edge_measures[(min(u, v), max(u, v))] > 0.0
    rep = compare_state_graphs(gt, gt.graph)
    assert rep.weighted_node_area_recall == pytest.approx(1.0)
    assert rep.weighted_node_volume_recall == pytest.approx(1.0)
    assert rep.weighted_edge_recall == pytest.approx(1.0)
