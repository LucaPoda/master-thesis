"""Unit tests for stratified 3-tier salience (zero hard Top-K object dropping)."""

from __future__ import annotations

import math

import pytest

from semantic_states.core.config import SaliencePolicyCfg, load_config
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Pose2D,
    SalienceConfig,
    VisualObservation,
)
from semantic_states.math.cone import observe_at_pose
from semantic_states.qsr import apply_stratified_salience, score_visual_salience


def _make_five_object_scene() -> tuple[Pose2D, ConeSensorConfig, dict[str, tuple[float, float]]]:
    cfg = ConeSensorConfig(r_min=0.8, r_max=8.0, alpha=math.radians(45.0))
    pose = Pose2D(0.0, 0.0, math.radians(90.0))
    world = {
        "A": (-0.2, 1.5),
        "B": (0.3, 2.3),
        "C": (-0.6, 3.4),
        "D": (1.1, 4.6),
        "E": (-1.5, 6.0),
    }
    return pose, cfg, world


def test_qsr_yaml_config_loading():
    cfg = load_config()
    assert cfg.qsr.r_nyquist == pytest.approx(0.30)
    assert cfg.qsr.degeneracy_tol == pytest.approx(1.0e-4)
    assert cfg.qsr.arrangement_cache_max >= 16
    assert cfg.qsr.salience.keep_all_presence is True
    assert cfg.qsr.salience.k_left == 6
    assert cfg.qsr.salience.k_front == 4
    assert cfg.qsr.salience.min_depth_margin_m == pytest.approx(0.15)


def test_tier0_preserves_all_visible_objects_under_aggressive_pruning():
    pose, cfg, world = _make_five_object_scene()
    view, dets = observe_at_pose(world, pose, cfg)
    assert len(view.visible) == 5
    vis_obs = VisualObservation(detections=dets, alpha=cfg.alpha, r_min=cfg.r_min, r_max=cfg.r_max)

    configs = [
        SalienceConfig(keep_all_presence=True, k_left=1, k_front=0, min_depth_margin_m=0.15),
        SalienceConfig(keep_all_presence=True, k_left=0, k_front=0, min_depth_margin_m=10.0),
        SalienceConfig(keep_all_presence=True, k_left=2, k_front=5, min_depth_margin_m=0.0),
        SaliencePolicyCfg(
            keep_all_presence=True,
            k_left=5,
            k_front=5,
            tier1_score_threshold=0.99,
            tier2_score_threshold=0.99,
        ),
    ]
    for sal_cfg in configs:
        res = apply_stratified_salience(view, visual_obs=vis_obs, config=sal_cfg)
        # Tier 0 ALWAYS keeps 100% of visible objects
        assert res.filtered_view.visible == view.visible
        assert set(res.tier0_objects) == set(view.visible)
        assert len(res.tier0_objects) == 5
        # Tier hierarchy invariant: tier2 <= tier1 <= tier0
        assert set(res.tier2_objects) <= set(res.tier1_objects) <= set(res.tier0_objects)


def test_in_front_degraded_before_left_of_and_depth_margin_filter():
    pose, cfg, world = _make_five_object_scene()
    view, dets = observe_at_pose(world, pose, cfg)
    vis_obs = VisualObservation(detections=dets, alpha=cfg.alpha, r_min=cfg.r_min, r_max=cfg.r_max)

    scores = score_visual_salience(vis_obs)
    assert len(scores) == 5
    assert all(0.0 <= s.score <= 1.0 for s in scores)
    assert [s.score for s in scores] == sorted((s.score for s in scores), reverse=True)
    score_by_id = {s.obj_id: s.score for s in scores}
    assert score_by_id["A"] > score_by_id["E"]
    assert score_by_id["C"] > score_by_id["E"]

    # k_front requested > k_left must still clamp k_front <= k_left
    res = apply_stratified_salience(
        view,
        visual_obs=vis_obs,
        config=SalienceConfig(keep_all_presence=True, k_left=3, k_front=2, min_depth_margin_m=0.0),
    )
    assert len(res.tier1_objects) == 3
    assert len(res.tier2_objects) == 2
    assert set(res.tier2_objects) <= set(res.tier1_objects)
    kept_left = [r for r in res.filtered_view.relations if r.kind == LEFT_OF]
    kept_front = [r for r in res.filtered_view.relations if r.kind == IN_FRONT_OF]
    assert len(kept_left) == 3   # C(3,2)
    assert len(kept_front) == 1  # C(2,2)

    # Large min_depth_margin_m suppresses in_front_of pairs while keeping left_of intact
    res_m = apply_stratified_salience(
        view,
        visual_obs=vis_obs,
        config=SalienceConfig(keep_all_presence=True, k_left=4, k_front=4, min_depth_margin_m=10.0),
    )
    assert res_m.kept_front_count == 0
    assert res_m.kept_left_count > 0
    assert res_m.filtered_view.visible == view.visible


def test_view_only_fallback_and_forbid_hard_topk():
    pose, cfg, world = _make_five_object_scene()
    view, _dets = observe_at_pose(world, pose, cfg)

    res = apply_stratified_salience(
        view,
        visual_obs=None,
        config=SalienceConfig(keep_all_presence=True, k_left=3, k_front=1, min_depth_margin_m=0.15),
    )
    assert res.filtered_view.visible == view.visible
    assert len(res.tier1_objects) == 3
    assert len(res.tier2_objects) == 1
    assert set(res.tier2_objects) <= set(res.tier1_objects)

    with pytest.raises(ValueError, match="keep_all_presence"):
        apply_stratified_salience(
            view,
            visual_obs=None,
            config=SalienceConfig(keep_all_presence=False),
        )
