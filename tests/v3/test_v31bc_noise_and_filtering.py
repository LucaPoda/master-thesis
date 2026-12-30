"""Tests for v3.1-B (NoisyQualitativeSensor) and v3.1-C (filtering pipeline & BayesianStateResolver)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from v3.adapters.sim2d_env import Sim2DEnv
from v3.analytics import classify_version_tag
from v3.config import FilteringCfg, HMMResolverCfg, NoiseProfileCfg, load_v3_config
from v3.experiment import ExperimentRunner
from v3.filtering import (
    BayesianStateResolver,
    FilteredQualitativeSensor,
    QSRSanitizerV3,
    TemporalHysteresisFilterV3,
    TransitiveClosureV3,
)
from v3.graph import StateGraph
from v3.runtime import RunSpec
from v3.sensors.noisy import NoisyQualitativeSensor
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import IN_FRONT_OF, LEFT_OF, ConeSensorConfig, Pose2D, Relation, View, make_wall
from v3.web.session import SimConfig


def test_noise_config_loading_and_ui_payload():
    cfg = load_v3_config()
    assert "none" in cfg.perception.profiles
    assert "layer1_cv" in cfg.perception.profiles
    assert "layer2_vlm" in cfg.perception.profiles
    assert cfg.perception.get_profile("none").is_exact is True
    assert cfg.perception.get_profile("layer1_cv").is_exact is False
    assert cfg.perception.get_profile("layer2_vlm").latency_steps >= 1
    ui = cfg.ui_payload()
    assert "perception" in ui
    assert "layer1_cv" in ui["perception"]["noise_profiles"]
    assert "full_hmm" in ui["perception"]["filter_modes"]


def test_noisy_sensor_exact_determinism_wall_dependence_and_latency():
    world = {"A": (2.0, 0.05), "B": (2.0, -0.05)}
    sc = ConeSensorConfig(r_min=0.5, r_max=4.0, alpha=math.radians(55.0))
    env = Sim2DEnv(world=world, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))

    # 1. Exact profile matches Oracle identically
    s_none = NoisyQualitativeSensor(env, NoiseProfileCfg(name="none"), seed=0)
    s_oracle = OracleQualitativeSensor(env)
    assert s_none.observe(env) == s_oracle.observe(env)
    assert s_none.is_noisy is False

    # 2. Determinism from seed
    prof = load_v3_config().perception.get_profile("layer2_vlm")
    s1 = NoisyQualitativeSensor(env, prof, seed=42)
    s2 = NoisyQualitativeSensor(env, prof, seed=42)
    seq1 = [s1.observe(env) for _ in range(15)]
    seq2 = [s2.observe(env) for _ in range(15)]
    assert seq1 == seq2

    # 3. Wall-distance-dependent flip rate: near h_F=0 flips much more often than far from h_F=0
    p_front = NoiseProfileCfg(name="f_test", front_flip_band_m=0.15, p_front_flip_max=0.45)
    # Near bisector (A & B equidistant at x=2.0 -> h_F ≈ 0)
    env_near = Sim2DEnv(world={"A": (2.0, 0.6), "B": (2.01, -0.6)}, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))
    sn = NoisyQualitativeSensor(env_near, p_front, seed=7)
    for _ in range(120):
        sn.observe(env_near)

    # Far from bisector (A at 1.2m, B at 3.2m -> |h_F| = 2.0m)
    env_far = Sim2DEnv(world={"A": (1.2, 0.2), "B": (3.2, -0.2)}, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))
    sf = NoisyQualitativeSensor(env_far, p_front, seed=7)
    for _ in range(120):
        sf.observe(env_far)
    assert sn.n_flips_front > sf.n_flips_front * 3

    # 4. FIFO latency buffer & sample-and-hold
    p_lat = NoiseProfileCfg(name="lat", latency_steps=2, obs_period_steps=3, p_miss_base=0.0)
    sl = NoisyQualitativeSensor(env, p_lat, seed=1)
    env.set_pose(Pose2D(0.0, 0.0, 0.0))
    v0 = sl.observe(env)  # holds visible {A, B}
    env.set_pose(Pose2D(0.0, 0.0, math.pi))  # facing away -> empty GT
    v1 = sl.observe(env)  # still buffered from step 0
    assert v1 == v0


def test_qsr_sanitizer_and_transitive_closure_v3():
    san = QSRSanitizerV3()
    cls = TransitiveClosureV3()

    # Self-loop + out-of-FOV + antipodal + 3-node cycle
    dirty = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "A"),  # self-loop
            Relation(LEFT_OF, "A", "Z"),  # out of FOV
            Relation(IN_FRONT_OF, "A", "B"),
            Relation(IN_FRONT_OF, "B", "A"),  # antipodal conflict
            Relation(LEFT_OF, "A", "B"),
            Relation(LEFT_OF, "B", "C"),
            Relation(LEFT_OF, "C", "A"),  # 3-cycle
        }),
    )
    clean, stats = san.sanitize(dirty)
    assert stats["dropped_self"] == 2
    assert stats["dropped_antipodal"] == 1
    assert stats["broken_cycles"] == 1
    assert not any(r.a == r.b or r.b == "Z" for r in clean.relations)
    assert not any(r.kind == IN_FRONT_OF for r in clean.relations)

    # Transitive closure strictly over visible objects
    partial = View(
        frozenset({"A", "B", "C"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C")}),
    )
    closed = cls.complete(partial)
    assert Relation(LEFT_OF, "A", "C") in closed.relations
    assert closed.visible == frozenset({"A", "B", "C"})


def test_temporal_hysteresis_and_r2r3_rotation_gating():
    cfg = FilteringCfg(confirm_frames=2, coast_frames=2, egomotion_decay_rot=1, rel_window=5, rel_confirm_ratio=0.6, r1_r3_motion_gating=True)
    flt = TemporalHysteresisFilterV3(cfg)

    v_ab = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    v_flip = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "B", "A")}),
    )
    v_drop = View(frozenset({"A"}), frozenset())

    # Warm start
    assert flt.update(v_ab, motion_kind="trans") == v_ab
    # Single-frame object dropout absorbed by coasting
    assert flt.update(v_drop, motion_kind="trans").visible == frozenset({"A", "B"})
    # During pure rotation, relation flips between confirmed co-visible objects are REJECTED (R2-R3)
    for _ in range(5):
        out = flt.update(v_flip, motion_kind="rot")
        assert Relation(LEFT_OF, "A", "B") in out.relations
        assert Relation(IN_FRONT_OF, "A", "B") in out.relations
    assert flt.rejected_r2r3_flips >= 5

    # During translation, sustained flip eventually gets accepted by sliding window
    last = v_ab
    for _ in range(6):
        last = flt.update(v_flip, motion_kind="trans")
    assert Relation(LEFT_OF, "B", "A") in last.relations


def test_bayesian_state_resolver_anti_split_and_relation_discrimination():
    g = StateGraph()
    res = BayesianStateResolver(HMMResolverCfg(new_node_confirm_steps=3))

    v1 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}))
    v2 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "B")}))
    v_glitch = View(frozenset({"A", "B", "C"}), frozenset({Relation(LEFT_OF, "A", "B")}))

    n0 = res.resolve(v1, g, current_node=None)
    assert g.num_nodes == 1

    # 1-2 frame glitch does NOT spawn a phantom node!
    assert res.resolve(v_glitch, g, current_node=n0, motion_kind="trans") == n0
    assert res.resolve(v_glitch, g, current_node=n0, motion_kind="trans") == n0
    assert g.num_nodes == 1
    assert res.suppressed_splits >= 2

    # Back to v1 resets streak
    assert res.resolve(v1, g, current_node=n0, motion_kind="trans") == n0

    # Sustained genuine adjacent view differing by 1 relation (v2) creates a distinct new node!
    res.resolve(v2, g, current_node=n0, motion_kind="trans")
    res.resolve(v2, g, current_node=n0, motion_kind="trans")
    n1 = res.resolve(v2, g, current_node=n0, motion_kind="trans")
    assert n1 != n0
    assert g.num_nodes == 2
    assert g.view_of(n1) == v2


def test_state_graph_prune_spurious_edges():
    g = StateGraph()
    v0 = View(frozenset({"A"}), frozenset())
    v1 = View(frozenset({"B"}), frozenset())
    v2 = View(frozenset({"C"}), frozenset())
    n0, n1, n2 = g.add_node(v0), g.add_node(v1), g.add_node(v2)
    w = make_wall("visibility", "A")
    g.link(n0, n1, w, "trans")
    g.link(n0, n1, w, "trans")
    g.link(n1, n2, w, "trans")
    g.link(n1, n2, w, "trans")
    g.link(n0, n2, w, "trans")  # single-traversal chord
    assert g.edge(n0, n1).confidence > g.edge(n0, n2).confidence
    removed = g.prune_spurious_edges(min_traversals=2)
    assert removed == 1
    assert not g.has_edge(n0, n2)
    assert g.has_edge(n0, n1) and g.has_edge(n1, n2)


def test_e2e_v31bc_sim2d_and_version_classification(tmp_path: Path):
    tag, _ = classify_version_tag({"noise_profile": "layer1_cv", "filter_mode": "full_hmm"})
    assert tag == "v3.1bc_uncertainty"

    sc = SimConfig.from_dict({
        "backend": "2d", "n_objects": 2, "explorer": "egocentric_frontier",
        "pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "realistic",
        "noise_profile": "layer1_cv", "filter_mode": "full_hmm",
    })
    assert sc.noise_profile == "layer1_cv" and sc.filter_mode == "full_hmm"

    runner = ExperimentRunner(runs_dir=tmp_path)
    raw = runner.run_single(
        RunSpec(
            backend="2d", n_objects=2, seed=0, explorer="egocentric_frontier",
            pose_source="odom", geometry_source="egocentric_image", odom_profile="realistic",
            noise_profile="layer1_cv", filter_mode="none", nav_k=2, label="raw_2obj",
        ),
        save_replay=False,
    )
    hmm = runner.run_single(
        RunSpec(
            backend="2d", n_objects=2, seed=0, explorer="egocentric_frontier",
            pose_source="odom", geometry_source="egocentric_image", odom_profile="realistic",
            noise_profile="layer1_cv", filter_mode="full_hmm", nav_k=2, label="hmm_2obj",
        ),
        save_replay=True,
    )
    assert raw["version_tag"] == "v3.1bc_uncertainty"
    assert hmm["version_tag"] == "v3.1bc_uncertainty"
    assert hmm["total_collisions"] == 0
    # Full HMM filtering must sharply suppress spurious nodes/edges relative to raw noisy stream
    assert hmm["nodes_discovered"] <= raw["nodes_discovered"]
    assert hmm["edges_discovered"] <= raw["edges_discovered"]
    assert hmm["weighted_node_volume_recall"] >= 0.85


def test_post_hysteresis_blocks_transitivity_cycles():
    from v3.filtering import FilteredQualitativeSensor, has_relation_cycle
    from v3.config import FilteringCfg

    f = FilteredQualitativeSensor(
        inner=None,  # type: ignore[arg-type]
        cfg=FilteringCfg(confirm_frames=1, coast_frames=2, rel_window=3, rel_confirm_ratio=0.6),
        filter_mode="hysteresis",
    )
    # Seed valid total order A < B < C on both predicates
    v_init = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "A", "C"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "C"), Relation(IN_FRONT_OF, "A", "C"),
        }),
    )
    out0 = f.filter_view(v_init, motion_kind="trans")
    assert not has_relation_cycle(out0)

    # Repeatedly flip ONLY (A, C) -> (C, A) while keeping (A, B) and (B, C) unchanged:
    # without post-hysteresis sanitization, per-pair voting creates 3-cycle A < B < C < A!
    v_flip = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "C", "A"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "C"), Relation(IN_FRONT_OF, "A", "C"),
        }),
    )
    for _ in range(5):
        out = f.filter_view(v_flip, motion_kind="trans")
        assert not has_relation_cycle(out)


def test_hmm_rejects_cyclic_new_node_and_ignores_sample_and_hold_repeats():
    from v3.filtering import has_relation_cycle

    g = StateGraph()
    v0 = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "A", "C"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "C"), Relation(IN_FRONT_OF, "A", "C"),
        }),
    )
    res = BayesianStateResolver(HMMResolverCfg(new_node_confirm_steps=3))
    n0 = res.resolve(v0, g, current_node=None, motion_kind="start", obs_seq=1)

    # Hard acyclic guard: even 10 fresh frames of a cyclic view MUST NOT create a NEW_NODE
    v_cyc = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "B"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "C", "A"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "C"), Relation(IN_FRONT_OF, "A", "C"),
        }),
    )
    assert has_relation_cycle(v_cyc)
    for seq in range(2, 12):
        assert res.resolve(v_cyc, g, current_node=n0, motion_kind="trans", obs_seq=seq) == n0
    assert g.num_nodes == 1

    # Distinct-sample counting: 1 novel valid observation held across 6 repeated obs_seq=20
    # MUST NOT confirm a new 3-object node until req_k=5 distinct obs_seq arrive!
    v_new = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "B", "A"), Relation(LEFT_OF, "B", "C"), Relation(LEFT_OF, "A", "C"),
            Relation(IN_FRONT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "C"), Relation(IN_FRONT_OF, "A", "C"),
        }),
    )
    for _ in range(6):
        assert res.resolve(v_new, g, current_node=n0, motion_kind="trans", obs_seq=20) == n0
    assert g.num_nodes == 1
    for seq in (21, 22, 23):
        assert res.resolve(v_new, g, current_node=n0, motion_kind="trans", obs_seq=seq) == n0
    assert g.num_nodes == 1
    n1 = res.resolve(v_new, g, current_node=n0, motion_kind="trans", obs_seq=24)
    assert n1 != n0 and g.num_nodes == 2


def test_noisy_sensor_obs_seq_only_increments_on_fresh_sample():
    world = {"A": (2.0, 0.2), "B": (2.0, -0.2)}
    sc = ConeSensorConfig(r_min=0.8, r_max=4.0, alpha=1.2)
    env = Sim2DEnv(world=world, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))
    try:
        prof = NoiseProfileCfg(name="vlm_test", obs_period_steps=3, latency_steps=0, p_miss_base=0.05)
        ns = NoisyQualitativeSensor(env, prof, seed=0)
        seqs = []
        for _ in range(7):
            ns.observe(env)
            seqs.append(ns.observation_seq)
        # Fresh samples at steps 0, 3, 6 -> seqs == [1, 1, 1, 2, 2, 2, 3]
        assert seqs == [1, 1, 1, 2, 2, 2, 3]
    finally:
        env.close()


def test_chained_nav_never_teleports_out_of_sync_with_zero_odom(tmp_path: Path):
    runner = ExperimentRunner(runs_dir=tmp_path)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=3,
            seed=0,
            explorer="egocentric_frontier",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="zero",
            noise_profile="layer1_cv",
            filter_mode="full_hmm",
            nav_mode="chained",
            nav_k=4,
            label="no_teleport_zero_odom",
        ),
        save_replay=False,
    )
    assert res["total_collisions"] == 0
    assert res["max_odom_drift_m"] == pytest.approx(0.0, abs=1e-4)


def test_temporal_hysteresis_clears_stale_relations_after_object_deleted():
    flt = TemporalHysteresisFilterV3(
        FilteringCfg(confirm_frames=2, coast_frames=2, egomotion_decay_rot=1, rel_window=5, rel_confirm_ratio=0.6)
    )
    v_ac = View(
        frozenset({"A", "C"}),
        frozenset({Relation(LEFT_OF, "A", "C"), Relation(IN_FRONT_OF, "A", "C")}),
    )
    out0 = flt.update(v_ac, motion_kind="trans")
    assert out0.has_relation(LEFT_OF, "A", "C")

    # C leaves FOV long enough to transition to DELETED
    v_empty = View(frozenset({"A"}), frozenset())
    for _ in range(4):
        flt.update(v_empty, motion_kind="trans")

    # Robot is now on the opposite side of the room and sweeps 360° (motion_kind="rot"):
    # C re-enters with flipped true relation left_of(C, A); stale sign MUST NOT lock in!
    v_ca = View(
        frozenset({"A", "C"}),
        frozenset({Relation(LEFT_OF, "C", "A"), Relation(IN_FRONT_OF, "C", "A")}),
    )
    out_final = v_empty
    for _ in range(4):
        out_final = flt.update(v_ca, motion_kind="rot")
    assert out_final.has_relation(LEFT_OF, "C", "A")
    assert out_final.has_relation(IN_FRONT_OF, "C", "A")
    assert flt.rejected_r2r3_flips == 0


def test_incomplete_view_never_creates_new_node_and_marginalizes_to_complete_node():
    from v3.filtering import is_complete_view

    g = StateGraph()
    v_a = View(frozenset({"A"}), frozenset())
    v_ab = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    v_ab_incomplete = View(frozenset({"A", "B"}), frozenset({Relation(IN_FRONT_OF, "A", "B")}))
    assert is_complete_view(v_a) is True
    assert is_complete_view(v_ab) is True
    assert is_complete_view(v_ab_incomplete) is False

    res = BayesianStateResolver(HMMResolverCfg(new_node_confirm_steps=2))
    n_a = res.resolve(v_a, g, current_node=None, motion_kind="start", obs_seq=1)
    n_ab = g.add_node(v_ab)
    g.link(n_a, n_ab, make_wall("visibility", "B"), "rot")

    # Even 10 fresh frames of incomplete view MUST NOT create a NEW_NODE;
    # marginalized likelihood matches the existing complete node v_ab cleanly.
    last_node = n_a
    for seq in range(2, 12):
        last_node = res.resolve(v_ab_incomplete, g, current_node=last_node, motion_kind="trans", obs_seq=seq)
    assert g.num_nodes == 2
    assert last_node == n_ab
    assert res.last_belief_summary()["p_new_node"] == 0.0

    # Also verify hysteresis-only mode with require_complete never emits an incomplete view
    class _DummyAsyncSensor:
        profile = NoiseProfileCfg(name="dummy_vlm", obs_period_steps=3)
        is_noisy = True
        observation_seq = 1

    flt = FilteredQualitativeSensor(
        inner=_DummyAsyncSensor(),  # type: ignore[arg-type]
        cfg=FilteringCfg(confirm_frames=1, coast_frames=4, rel_window=5, rel_confirm_ratio=0.6),
        filter_mode="hysteresis",
    )
    assert flt.filter_view(v_ab, motion_kind="trans") == v_ab
    assert flt.filter_view(v_ab_incomplete, motion_kind="trans") == v_ab
    # Even when a brand-new pair arrives incomplete on frame 1, hold last complete view
    v_ac_incomplete = View(frozenset({"A", "C"}), frozenset({Relation(IN_FRONT_OF, "A", "C")}))
    assert is_complete_view(flt.filter_view(v_ac_incomplete, motion_kind="trans")) is True


def test_vlm_rate_aware_coasting_suppresses_fov_edge_pingpong():
    class _DummyVLMSensor:
        profile = NoiseProfileCfg(name="vlm_async", obs_period_steps=3)
        is_noisy = True
        observation_seq = 1

    flt = FilteredQualitativeSensor(
        inner=_DummyVLMSensor(),  # type: ignore[arg-type]
        cfg=FilteringCfg(confirm_frames=2, coast_frames=4, egomotion_decay_rot=1, rel_window=5, rel_confirm_ratio=0.6),
        filter_mode="full_hmm",
    )
    assert flt._temporal._eff_coast == 5  # max(4, obs_period_steps + 2)

    v_ab = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    v_a = View(frozenset({"A"}), frozenset())

    # Warm start seeing both A and B
    assert flt.filter_view(v_ab, motion_kind="rot") == v_ab

    # Two consecutive missed frames of B during pure rotation (decay = 2 each -> coast_left 5->3->1 > 0)
    # must keep B coasting with BOTH relations intact (zero v <-> e ping-pong!)
    out1 = flt.filter_view(v_a, motion_kind="rot")
    out2 = flt.filter_view(v_a, motion_kind="rot")
    assert out1 == v_ab
    assert out2 == v_ab

    # When B bounces back on frame 3, relations are preserved seamlessly
    out3 = flt.filter_view(v_ab, motion_kind="rot")
    assert out3 == v_ab

    # Even if B drops out past coasting during pure rotation, motion-aware purge keeps relations intact
    for _ in range(4):
        flt.filter_view(v_a, motion_kind="rot")
    # Re-enter with dropped left_of -> preserved from rotation memory!
    v_ab_drop_left = View(frozenset({"A", "B"}), frozenset({Relation(IN_FRONT_OF, "A", "B")}))
    flt.filter_view(v_ab_drop_left, motion_kind="rot")
    out_re = flt.filter_view(v_ab_drop_left, motion_kind="rot")
    assert out_re.has_relation(LEFT_OF, "A", "B")
    assert out_re.has_relation(IN_FRONT_OF, "A", "B")


def test_recursive_bayes_kinematic_tempering_and_gradual_belief():
    g = StateGraph()
    v_ab = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    v_ba = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    res = BayesianStateResolver(
        HMMResolverCfg(
            new_node_confirm_steps=3,
            switch_threshold=0.55,
            tempering_penalty_rate=0.35,
            tempering_min_kappa=0.15,
        )
    )
    n0 = res.resolve(v_ab, g, current_node=None, motion_kind="start", obs_seq=1)

    # Pure rotation with flipped LEFT_OF violates R2-R3 -> kappa < 0.65 tempers likelihood & blocks NEW_NODE
    for seq in range(2, 7):
        out = res.resolve(v_ba, g, current_node=n0, motion_kind="rot", sign=1, delta_s=0.0, delta_theta=0.05, obs_seq=seq)
        assert out == n0
    summary = res.last_belief_summary()
    assert summary["kappa"] < 0.65
    assert summary["violation"] >= 2.0
    assert g.num_nodes == 1

    # Add genuine node n1 linked via translation; switching via exact observation works smoothly with kappa = 1.0
    n1 = g.add_node(v_ba)
    g.link(n0, n1, make_wall("relation", "A", "B"), "trans", sign=1)
    # Feed n1 repeatedly during translation: kappa resets to 1.0 and belief concentrates cleanly on n1
    res_node = n0
    for seq in range(10, 14):
        res_node = res.resolve(v_ba, g, current_node=res_node, motion_kind="trans", sign=1, delta_s=0.05, delta_theta=0.0, obs_seq=seq)
    assert res_node == n1
    assert res.last_belief_summary()["kappa"] == pytest.approx(1.0, abs=1e-6)
    assert res.last_belief_summary()["confidence"] > 0.70

    # Stale sample-and-hold repeat: exact same (view, obs_seq) must NOT double-count likelihood
    belief_before = dict(res._belief)
    p_new_before = res._p_new
    res_rep1 = res.resolve(v_ab, g, current_node=res_node, motion_kind="trans", sign=1, delta_s=0.05, delta_theta=0.0, obs_seq=50)
    b_after_fresh = dict(res._belief)
    p_new_after_fresh = res._p_new
    assert b_after_fresh != belief_before
    res_rep2 = res.resolve(v_ab, g, current_node=res_rep1, motion_kind="trans", sign=1, delta_s=0.05, delta_theta=0.0, obs_seq=50)
    res_rep3 = res.resolve(v_ab, g, current_node=res_rep2, motion_kind="trans", sign=1, delta_s=0.05, delta_theta=0.0, obs_seq=50)
    assert res_rep2 == res_rep1 and res_rep3 == res_rep1
    assert res._belief == b_after_fresh
    assert res._p_new == p_new_after_fresh
    _ = p_new_before

    # Freksa conceptual-neighbor prior weighting for unlinked loop-closure candidates:
    # From {A, B}, unlinked 1-hop neighbor {A} must get strictly higher prior than distant {C}.
    g2 = StateGraph()
    v_a = View(frozenset({"A"}), frozenset())
    v_c = View(frozenset({"C"}), frozenset())
    m_ab = res.resolve(v_ab, g2, current_node=None, motion_kind="start", obs_seq=100)
    m_a = g2.add_node(v_a)   # unlinked 1-hop Freksa neighbor of {A, B}
    m_c = g2.add_node(v_c)   # distant (vis_diff=3) node
    prior_rot, _ = res._predict(g2, m_ab, motion_kind="rot")
    assert prior_rot[int(m_a)] > prior_rot[int(m_c)] * 10.0


def test_state_graph_remove_node_and_asymmetric_vlm_fp_suppression(tmp_path: Path):
    from v3.filtering import TemporalHysteresisFilterV3
    from v3.config import FilteringCfg

    # 1. StateGraph.remove_node removes node, view bucket, letter cache, and incident edges cleanly
    g = StateGraph()
    v_a = View(frozenset({"A"}), frozenset())
    v_b = View(frozenset({"B"}), frozenset())
    v_c = View(frozenset({"C"}), frozenset())
    na, nb, nc = g.add_node(v_a), g.add_node(v_b), g.add_node(v_c)
    g.link(na, nb, make_wall("visibility", "A"), "trans")
    g.link(nb, nc, make_wall("visibility", "C"), "trans")
    assert g.remove_node(nc) is True
    assert g.remove_node(nc) is False
    assert g.num_nodes == 2
    assert g.num_edges == 1
    assert g.nodes_for_view(v_c) == []
    assert nc not in g.neighbors(nb)

    # 2. TemporalHysteresisFilterV3 with require_in_front_min_votes blocks 1-frame in_front_of
    tf = TemporalHysteresisFilterV3(
        FilteringCfg(confirm_frames=1, coast_frames=2, rel_window=3, rel_confirm_ratio=0.65),
        require_in_front_min_votes=True,
    )
    v_only_a = View(frozenset({"A"}), frozenset())
    v_ab_f1 = View(
        frozenset({"A", "B"}),
        frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}),
    )
    tf.update(v_only_a, motion_kind="rot")
    out1 = tf.update(v_ab_f1, motion_kind="rot")
    # Single frame must NOT confirm in_front_of yet
    assert all(r.kind != IN_FRONT_OF for r in out1.relations)
    out2 = tf.update(v_ab_f1, motion_kind="rot")
    # Second agreeing frame confirms in_front_of
    assert Relation(IN_FRONT_OF, "A", "B") in out2.relations

    # 3. 3obj VLM + Full HMM drastically suppresses false positives (FP <= 2)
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
            noise_profile="layer2_vlm",
            filter_mode="full_hmm",
            nav_k=2,
            label="p2_vlm_hmm_3obj",
        ),
        save_replay=True,
    )
    assert res["total_collisions"] == 0
    import json
    mp = tmp_path / res["run_id"] / "manifest.json"
    gt_c = json.loads(mp.read_text(encoding="utf-8")).get("gt_comparison") or {}
    fp = len(gt_c.get("spurious_nodes") or [])
    assert fp <= 2, f"Expected <= 2 VLM+HMM FP nodes on 3obj default, got {fp}"


def test_noisy_sensor_no_behind_camera_fp_and_realistic_profiles():
    cfg = load_v3_config()
    p_cv = cfg.perception.get_profile("layer1_cv")
    p_vlm = cfg.perception.get_profile("layer2_vlm")
    assert p_cv.depth_rel_noise_std < p_vlm.depth_rel_noise_std
    assert p_cv.bearing_noise_std_rad < p_vlm.bearing_noise_std_rad
    assert p_cv.p_fp_object < p_vlm.p_fp_object
    assert p_cv.p_left_flip_max < p_vlm.p_left_flip_max
    assert p_cv.p_front_flip_max < p_vlm.p_front_flip_max

    # B is strictly behind camera (xb = -2.0), A is just outside FOV fringe (bearing ~47.7 deg > 45 deg)
    sc = ConeSensorConfig(r_min=0.5, r_max=4.5, alpha=math.radians(45.0))
    env = Sim2DEnv(world={"A": (2.0, 2.2), "B": (-2.0, 0.0)}, sensor_config=sc, start_pose=Pose2D(0.0, 0.0, 0.0))
    sn = NoisyQualitativeSensor(env, p_vlm, seed=123)
    b_hallucinations = 0
    for _ in range(300):
        v = sn.observe(env)
        if "B" in v.visible:
            b_hallucinations += 1
    assert b_hallucinations == 0


def test_filtered_visual_ema_skips_held_frames_and_clamps_depth_spikes():
    from v3.types import ImageDetection, VisualObservation

    class _StubNoisySensor:
        is_noisy = True
        max_visible_objects = None

        def __init__(self) -> None:
            self.seq = 1
            self.depth = 2.0
            self.bearing = 0.05
            self.last_visual = None

        @property
        def observation_seq(self) -> int:
            return self.seq

        def observe(self, _env):
            det = ImageDetection(
                obj_id="A",
                bearing=self.bearing,
                u_x=0.05,
                depth=self.depth,
                margin_left=0.7,
                margin_right=0.8,
                margin_near=self.depth - 0.5,
                margin_far=4.5 - self.depth,
            )
            self.last_visual = VisualObservation(detections=(det,), alpha=0.8, r_min=0.5, r_max=4.5, seq=self.seq)
            return View(frozenset({"A"}), frozenset())

    stub = _StubNoisySensor()
    flt = FilteredQualitativeSensor(stub, filter_mode="full_hmm")  # type: ignore[arg-type]

    flt.observe(None)  # type: ignore[arg-type]
    d0 = flt.last_visual.get("A").depth
    assert abs(d0 - 2.0) < 1e-9

    # Held frame (same seq=1) with altered depth must NOT drift the EMA
    stub.depth = 4.0
    flt.observe(None)  # type: ignore[arg-type]
    flt.observe(None)  # type: ignore[arg-type]
    assert abs(flt.last_visual.get("A").depth - d0) < 1e-9

    # Fresh frame (seq=2) with +3.0 m spike must be clamped to delta <= 0.65 and blended with alpha=0.16
    stub.seq = 2
    stub.depth = 5.0
    flt.observe(None)  # type: ignore[arg-type]
    d_after = flt.last_visual.get("A").depth
    assert d_after > d0
    assert (d_after - d0) <= 0.16 * 0.65 + 1e-6


def test_noisy_oracle_pose_still_skips_multiwall_fp_edges(tmp_path: Path):
    import json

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
            pose_source="oracle",
            geometry_source="oracle",
            odom_profile="zero",
            noise_profile="layer1_cv",
            filter_mode="full_hmm",
            nav_k=0,
            label="noisy_oracle_no_multiwall_fp",
        ),
        save_replay=True,
    )
    m = json.loads((tmp_path / res["run_id"] / "manifest.json").read_text(encoding="utf-8"))
    gt_c = m["gt_comparison"]
    assert gt_c["edge_precision"] >= 0.94, f"Expected edge_precision >= 0.94, got {gt_c['edge_precision']:.3f}"


def test_multihop_transit_skips_centering_and_applies_corner_cutting():
    from v3.image_controller import EgocentricImageController
    from v3.types import ImageDetection, VisualObservation

    sc = ConeSensorConfig(r_min=0.5, r_max=5.0, alpha=math.radians(45.0))
    ctrl = EgocentricImageController(sensor_config=sc, kinematics="holonomic")

    # Objects A, B, C with A very close to left FOV edge (margin_left=0.03 < 0.08)
    dets = (
        ImageDetection("A", bearing=0.75, u_x=0.95, depth=2.0, margin_left=0.03, margin_right=1.53, margin_near=1.5, margin_far=3.0),
        ImageDetection("B", bearing=0.10, u_x=0.10, depth=2.8, margin_left=0.68, margin_right=0.88, margin_near=2.3, margin_far=2.2),
        ImageDetection("C", bearing=-0.20, u_x=-0.20, depth=2.4, margin_left=0.98, margin_right=0.58, margin_near=1.9, margin_far=2.6),
    )
    vis = VisualObservation(detections=dets, alpha=sc.alpha, r_min=sc.r_min, r_max=sc.r_max, seq=1)
    view = View(
        frozenset({"A", "B", "C"}),
        frozenset({
            Relation(LEFT_OF, "A", "B"),
            Relation(LEFT_OF, "B", "C"),
            Relation(LEFT_OF, "A", "C"),
            Relation(IN_FRONT_OF, "A", "B"),
            Relation(IN_FRONT_OF, "A", "C"),
            Relation(IN_FRONT_OF, "C", "B"),
        }),
    )
    w1 = make_wall(LEFT_OF, "A", "B")
    w2 = make_wall(IN_FRONT_OF, "B", "C")
    ctrl.set_lookahead_context(None, (w2,), in_transit=True)
    _cmd = ctrl.compute_wall_push(vis, view, w1, dt=0.05)
    assert ctrl.last_phase == "cross"
    assert ctrl._entry_center_steps == 0

    # Corner-cut shift along a tangent with non-zero gradient component must move away from neutral target
    t_shifted = ctrl._corner_cut_shift(vis, view, tx=0.0, ty=1.0, val_lo=0.5, val_hi=4.0, val_cur=2.0)
    assert t_shifted != 2.0
    assert 0.5 <= t_shifted <= 4.0


def test_web_default_ui_is_egocentric():
    html = (Path(__file__).resolve().parent.parent.parent / "src/v3/web/static/index.html").read_text(encoding="utf-8")
    assert 'value="odom" selected' in html
    assert 'value="egocentric_image" selected' in html
