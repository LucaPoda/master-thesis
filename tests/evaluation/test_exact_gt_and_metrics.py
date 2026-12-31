"""Unit tests for exact mathematical GT arrangement vs SE(2) grid GT and comparison metrics."""

from __future__ import annotations

import numpy as np

from semantic_states.core.scenarios import load_scenario_preset
from semantic_states.evaluation import (
    build_exact_gt_graph,
    build_reachable_gt_graph,
    compare_state_graphs,
)


def test_exact_gt_vs_grid_gt_on_2obj():
    sc = load_scenario_preset("2obj")
    objects = sc["world"]
    cfg = sc["sensor_config"]
    start = sc["start_pose"]
    rb = sc["room_bounds"]
    bounds = (rb.min_x, rb.max_x, rb.min_y, rb.max_y)
    obstacles = tuple(sc.get("obstacles", ()))

    gt_exact = build_exact_gt_graph(
        objects=objects,
        sensor_config=cfg,
        start_pose=start,
        bounds=bounds,
        obstacles=obstacles,
        robot_radius=0.30,
    )
    assert gt_exact.method == "exact"
    assert gt_exact.graph.num_nodes >= 6
    assert gt_exact.graph.num_edges >= 6
    assert all(a > 0.0 for a in gt_exact.cell_areas.values())
    assert all(v > 0.0 for v in gt_exact.cell_volumes.values())

    def free_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        mask = (x >= rb.min_x + 0.30) & (x <= rb.max_x - 0.30) & (y >= rb.min_y + 0.30) & (y <= rb.max_y - 0.30)
        for obs in obstacles:
            if hasattr(obs, "radius"):
                mask &= ((x - obs.x) ** 2 + (y - obs.y) ** 2) >= (obs.radius + 0.30) ** 2
        return mask

    gt_grid = build_reachable_gt_graph(
        objects=objects,
        sensor_config=cfg,
        bounds=bounds,
        start_pose=start,
        free_space_fn=free_fn,
        n_xy=36,
        n_theta=48,
        method="grid",
    )
    assert gt_grid.graph.num_nodes >= 6
    rep = compare_state_graphs(gt_exact, gt_grid.graph)
    assert rep.node_recall >= 0.90
    assert rep.node_precision >= 0.90
    assert rep.node_f1 >= 0.90
    assert rep.weighted_node_area_recall >= 0.95
    assert rep.weighted_node_volume_recall >= 0.95
