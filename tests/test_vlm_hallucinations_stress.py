"""
Level 3 — Adversarial & Stress VLM Tests:
  - Heteroscedastic geometric dropout & collinear Gaussian swap monotonicity
  - Markovian Co-Occurrence FP Bursts (POPE/LURE)
  - Variable VLM Frame Rate (2, 5, 10 Hz) & Async Delivery Latency (200 ms)
  - Twin Rooms Perceptual Aliasing
  - Dynamic Relocated Objects & Kidnapped Robot Global Relocalization
"""

import random
import numpy as np
import pytest

from core_types import AgentState, PerceptionInput, SemanticState, SpatialRelation
from perception_system import VLMPerceptionSystem
from qsr_sanitizer import IntraFrameQSRSanitizer
from temporal_filter import SemanticTemporalFilter
from topological_filter import TopologicalBayesFilter
from agent_state import GraphTracker
from world_state import WorldState
from nfr_registry import LAYER_NFR_SPECS, evaluate_nfr


class TestHeteroscedasticVLMNoiseModel:
    def test_dropout_increases_with_distance_edge_and_blur(self):
        vlm = VLMPerceptionSystem({
            "fov_horizontal": 90.0,
            "vlm_simulation": {
                "preset": "nominal",
                "presets": {
                    "nominal": {
                        "object_drop_base": 0.08,
                        "fov_edge_drop_gain": 0.35,
                        "angular_area_decay": 0.04,
                        "motion_blur_gain": 0.004,
                    }
                },
            },
        })
        p_center_close = vlm.compute_object_drop_prob(dist=2.0, area=4.0, abs_angle_deg=2.0, visibility_frac=1.0, ang_speed_deg_s=0.0)
        p_edge_far_blur = vlm.compute_object_drop_prob(dist=12.0, area=0.5, abs_angle_deg=43.0, visibility_frac=0.5, ang_speed_deg_s=90.0)
        delta = p_edge_far_blur - p_center_close
        assert evaluate_nfr(LAYER_NFR_SPECS["vlm_heteroscedastic_drop_monotonicity"], delta)

    def test_collinear_swap_peaks_near_zero_angle(self):
        vlm = VLMPerceptionSystem({
            "vlm_simulation": {
                "preset": "nominal",
                "presets": {"nominal": {"relation_swap_base": 0.03, "collinear_sigma_deg": 4.0}},
            }
        })
        p_aligned = vlm.compute_collinear_swap_prob(delta_angle_deg=0.5)
        p_wide = vlm.compute_collinear_swap_prob(delta_angle_deg=35.0)
        assert p_aligned > 0.40
        assert p_wide < 0.05
        assert p_aligned > p_wide * 8.0


class TestTemporalFilterRateInvarianceAndFPRejection:
    @pytest.mark.parametrize("vlm_rate_hz", [2.0, 5.0, 10.0])
    def test_time_based_permanence_invariant_across_vlm_rates(self, vlm_rate_hz):
        """
        Phase 7.1 Level 1 & 3:
        With persistence_seconds=0.50 s, a confirmed landmark must survive ALL dropouts
        within <= 0.50 s and expire cleanly beyond 0.50 s regardless of VLM rate (2, 5, 10 Hz).
        """
        dt = 1.0 / vlm_rate_hz
        stf = SemanticTemporalFilter(persistence_seconds=0.50, confirmation_threshold=2)

        # Confirm landmark
        stf.update(SemanticState({"TABLE_1"}), dt=dt)
        res_conf = stf.update(SemanticState({"TABLE_1"}), dt=dt)
        assert "TABLE_1" in res_conf.visible_objects

        # Dropouts strictly within 0.50s -> 100% survival
        steps_within = int(round(0.50 / dt))
        survived = 0
        for _ in range(steps_within):
            out = stf.update(SemanticState(set()), dt=dt)
            if "TABLE_1" in out.visible_objects:
                survived += 1
        survival_pct = survived / steps_within * 100.0
        assert evaluate_nfr(LAYER_NFR_SPECS["temporal_filter_permanence_step"], survival_pct)

        # Next dropout exceeds 0.50s -> cleanly deleted (no ghost landmarks!)
        expired = stf.update(SemanticState(set()), dt=dt)
        assert "TABLE_1" not in expired.visible_objects

    def test_single_frame_spurious_object_and_relation_fp_suppression(self):
        """Both transient object FPs and 1-frame spurious relations between confirmed objects are blocked."""
        stf = SemanticTemporalFilter(persistence_seconds=0.50, confirmation_threshold=2, relation_confirmation_threshold=2)
        # Confirm A and B
        stf.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))
        res = stf.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))
        assert {"A", "B"} == res.visible_objects
        assert SpatialRelation("A", "near", "B") in res.relations

        # Inject 20 independent 1-frame spurious object FPs and 1-frame spurious relation FPs
        fp_leaked = 0
        total_injected = 0
        for i in range(20):
            ghost = f"GHOST_IID_{i}"
            spurious_rel = SpatialRelation("A", "on-top", "B")
            out = stf.update(SemanticState(
                visible_objects={"A", "B", ghost},
                relations={SpatialRelation("A", "near", "B"), spurious_rel},
                object_confidences={"A": 0.9, "B": 0.9, ghost: 0.45},
                relation_confidences={SpatialRelation("A", "near", "B"): 0.9, spurious_rel: 0.40},
            ))
            total_injected += 2
            if ghost in out.visible_objects:
                fp_leaked += 1
            if spurious_rel in out.relations:
                fp_leaked += 1
            # Next tick without the transient ghost/relation
            stf.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))

        suppression_pct = (1.0 - fp_leaked / total_injected) * 100.0
        assert evaluate_nfr(LAYER_NFR_SPECS["temporal_filter_fp_suppression"], suppression_pct)

    def test_asymmetric_hysteresis_blocks_low_conf_bursts_while_retaining_confirmed(self):
        """Strict admission blocks persistent low-conf co-occurrence ghosts while confirmed tracks survive 0.85s."""
        stf = SemanticTemporalFilter(
            persistence_seconds=0.85,
            confirmation_threshold=2,
            confidence_temperature=1.8,
            min_confirm_confidence=0.56,
        )
        # Admit TABLE_1 with high confidence, inject GHOST_CUP with low overconfident score
        # raw=0.35 -> calibrated(T=1.8) ~ 0.415 < 0.45 -> rejected cleanly even over 4 ticks!
        for _ in range(4):
            out = stf.update(SemanticState(
                visible_objects={"TABLE_1", "GHOST_CUP"},
                object_confidences={"TABLE_1": 0.90, "GHOST_CUP": 0.35},
            ), dt=0.1)
        assert "TABLE_1" in out.visible_objects
        assert "GHOST_CUP" not in out.visible_objects

        # TABLE_1 survives 8 consecutive dropouts (0.80s <= 0.85s) cleanly!
        for _ in range(8):
            out = stf.update(SemanticState(set()), dt=0.1)
            assert "TABLE_1" in out.visible_objects
        # And expires at 0.90s (> 0.85s)
        out_exp = stf.update(SemanticState(set()), dt=0.1)
        assert "TABLE_1" not in out_exp.visible_objects

    def test_asynchronous_latency_queue_delays_delivery_accurately(self):
        """Verifies VLMPerceptionSystem buffers frames accurately when latency_ms=200 ms."""
        class _DummyQueue:
            def __init__(self, ids):
                self._ids = ids
            def getNumEntries(self):
                return len(self._ids)
            def getEntry(self, i):
                oid = self._ids[i]
                class _NP:
                    def hasTag(self, t): return t == "obj_id"
                    def getTag(self, t): return oid
                class _E:
                    def getIntoNodePath(self): return _NP()
                return _E()

        world_objs = {
            "TABLE_1": {
                "center": [0.0, 5.0, 1.0],
                "extensions": [1.0, 1.0, 0.5],
                "vertices": [np.array([dx, 5.0 + dy, 1.0 + dz]) for dx in (-1, 1) for dy in (-1, 1) for dz in (-0.5, 0.5)],
            }
        }
        vlm = VLMPerceptionSystem(
            {"fov_horizontal": 90.0, "vlm_simulation": {"preset": "ideal", "presets": {"ideal": {}}, "vlm_rate_hz": 10.0, "latency_ms": 200.0}}
        )
        agent = AgentState(position=np.array([0.0, 0.0, 1.0]), yaw=0.0, pitch=0.0)
        q = _DummyQueue(["TABLE_1"])

        # t=0.0s & t=0.1s -> observation not yet delivered due to 200ms latency
        s0 = vlm.scan_environment(PerceptionInput(agent_state=agent, world_objects=world_objs, collision_queue=q, sim_time=0.0, dt=0.1))
        s1 = vlm.scan_environment(PerceptionInput(agent_state=agent, world_objects=world_objs, collision_queue=q, sim_time=0.1, dt=0.1))
        assert len(s0.visible_objects) == 0
        assert len(s1.visible_objects) == 0

        # t=0.2s -> first captured frame (capture_timestamp=0.0) arrives!
        s2 = vlm.scan_environment(PerceptionInput(agent_state=agent, world_objects=world_objs, collision_queue=q, sim_time=0.2, dt=0.1))
        assert "TABLE_1" in s2.visible_objects
        assert s2.capture_timestamp == pytest.approx(0.0)


class TestTwinRoomsDynamicAndKidnappedRobot:
    def test_twin_rooms_action_and_idf_prevent_false_loop_closure(self):
        """Two perceptually aliased Twin Rooms with distinct topology & one rare cue do not falsely merge."""
        bf = TopologicalBayesFilter(enable_gating=True, use_idf_weighting=True, relocalization_mix=0.03)
        tracker = GraphTracker(consensus_threshold=0.30, consolidate_turns=False)

        room1_a = SemanticState({"TABLE_STD", "CHAIR_STD", "LAMP_ROOM1"}, {SpatialRelation("TABLE_STD", "left", "CHAIR_STD")})
        hallway = SemanticState({"CORRIDOR_PLANT", "BENCH_HALL"}, {SpatialRelation("CORRIDOR_PLANT", "near", "BENCH_HALL")})
        room2_twin = SemanticState({"TABLE_STD", "CHAIR_STD", "CLOCK_ROOM2"}, {SpatialRelation("TABLE_STD", "left", "CHAIR_STD")})

        # Discover Room 1 -> Hallway -> Twin Room 2
        for st, act in [(room1_a, "STAY"), (hallway, "FORWARD"), (room2_twin, "FORWARD")]:
            for _ in range(3):
                bf.predict(list(tracker.edges), executed_action=act)
                bel = bf.update(st, tracker.node_states, executed_action=act)
                tracker.update_state(bel, st, action=act)
                bf.sync_nodes(tracker.node_states)

        # Room 1 and Twin Room 2 must occupy distinct nodes (no false merge!)
        assert len(tracker.node_states) >= 3
        assert tracker.current_node_id != 1

    def test_kidnapped_robot_recovers_via_uniform_relocalization_mix(self):
        """Teleporting the robot from Node 3 back to Node 1 recovers belief on Node 1 within <= 3 ticks."""
        bf = TopologicalBayesFilter(enable_gating=True, relocalization_mix=0.05, use_idf_weighting=True)
        stored = {
            1: SemanticState({"DESK_1", "CHAIR_1", "MONITOR_1"}, {SpatialRelation("DESK_1", "left", "CHAIR_1")}),
            2: SemanticState({"SOFA_2", "TV_2", "RUG_2"}, {SpatialRelation("SOFA_2", "front", "TV_2")}),
            3: SemanticState({"BED_3", "WARDROBE_3", "LAMP_3"}, {SpatialRelation("BED_3", "near", "LAMP_3")}),
        }
        # Robot believes with 99% certainty it is at Node 3
        bf.belief = {1: 0.0, 2: 0.0, 3: 0.99, bf.NEW_NODE: 0.01}

        # Kidnapped! Suddenly perceives Node 1's scene (even with 1 dynamic object missing!)
        kidnapped_obs = SemanticState({"DESK_1", "CHAIR_1"}, {SpatialRelation("DESK_1", "left", "CHAIR_1")})
        for _ in range(3):
            bf.predict([(1, 2, "FORWARD"), (2, 3, "FORWARD")], executed_action="STAY")
            bf.update(kidnapped_obs, stored, executed_action="STAY")

        assert max(bf.belief, key=bf.belief.get) == 1
        assert bf.belief[1] >= 0.70

    def test_world_state_dynamic_relocation_and_teleport(self):
        map_cfg = {
            "world_size": [40, 40, 1],
            "agent_start_pos": [0.0, 0.0, 1.5],
            "agent_start_yaw": 0.0,
            "objects": {"CHAIR_1": {"center": [2.0, 4.0, 1.0], "extensions": [0.5, 0.5, 0.5]}},
        }
        ws = WorldState(map_cfg)
        assert ws.relocate_object("CHAIR_1", [5.0, 6.0, 1.0]) is True
        assert ws.get_objects()["CHAIR_1"]["center"] == [5.0, 6.0, 1.0]
        ws.teleport_agent([10.0, -5.0, 1.5], 90.0)
        assert ws.get_agent_state().yaw == 90.0
        assert np.allclose(ws.get_agent_state().position, [10.0, -5.0, 1.5])
