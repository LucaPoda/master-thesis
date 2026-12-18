"""
Level 1 & 2 — Mathematical Verification:
  - Tempered Likelihood Gating KL-Divergence Attenuation
  - NEW_NODE Mass Conservation in predict()
  - Closed-Loop 360-deg 6-DOF Kinematics (0.0 GT False Violations)
  - Weighted IDF-Jaccard Perceptual Aliasing Margin
  - Strict Zero Metric Leakage Architectural Audit (MaskedPerceptionInput)
"""

import math
import numpy as np
import pytest

from core_types import AgentState, MovementCommand, PerceptionInput, SemanticState, SpatialRelation
from action_model import Action, discretize_command, discretize_multi_axis
from world_state import WorldState
from spatial_reasoner import GroundTruthSpatialReasoner
from spatial_consistency import SpatialConsistencyValidator
from topological_filter import TopologicalBayesFilter, GraphSimilarityMetric
from agent_state import GraphTracker
from controllers import ActiveExplorationController
from nfr_registry import LAYER_NFR_SPECS, evaluate_nfr


def _kl_divergence(p: dict, q: dict) -> float:
    kl = 0.0
    for k, pk in p.items():
        if pk > 1e-12:
            qk = max(q.get(k, 1e-12), 1e-12)
            kl += pk * math.log(pk / qk)
    return float(kl)


class _MaskedPerceptionInput(PerceptionInput):
    """Raises PermissionError if ANY Cartesian coordinate / map topic is queried by the agent."""
    FORBIDDEN = {"agent_state", "world_objects", "map_config", "doors", "position", "yaw"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.forbidden_access_count = 0

    def get(self, key: str):
        if key in self.FORBIDDEN:
            self.forbidden_access_count += 1
            raise PermissionError(f"Metric-free isolation violated: accessed '{key}'")
        return super().get(key)

    def has(self, key: str) -> bool:
        if key in self.FORBIDDEN:
            return False
        return super().has(key)


class TestTemperedGatingAndMarkovMass:
    def test_tempered_gating_reduces_kl_divergence_toward_prior(self):
        """Proves Tempered Likelihood L^kappa is mathematically active and pulls corrupted updates toward prior."""
        stored = {
            1: SemanticState({"A", "B"}, {SpatialRelation("A", "left", "B")}),
            2: SemanticState({"A", "B", "C"}, {SpatialRelation("A", "right", "B"), SpatialRelation("B", "near", "C")}),
        }
        prev = SemanticState({"A", "B"}, {SpatialRelation("A", "left", "B")})
        # Corrupted swap during STAY (1 Freksa violation -> kappa = 0.70; 2 violations -> kappa = 0.40)
        corrupted = SemanticState(
            {"A", "B", "C"},
            {SpatialRelation("A", "right", "B"), SpatialRelation("B", "near", "C")},
        )
        prior = {1: 0.70, 2: 0.15, -1: 0.15}

        bf_gated = TopologicalBayesFilter(enable_gating=True, relocalization_mix=0.0, use_idf_weighting=False)
        bf_ungated = TopologicalBayesFilter(enable_gating=False, relocalization_mix=0.0, use_idf_weighting=False)
        bf_gated.belief = dict(prior)
        bf_ungated.belief = dict(prior)

        bel_gated = bf_gated.update(corrupted, stored, previous_observation=prev, executed_action="STAY")
        bel_ungated = bf_ungated.update(corrupted, stored, previous_observation=prev, executed_action="STAY")

        assert bf_gated.last_inconsistencies >= 1
        assert bf_gated.last_kappa < 1.0
        assert sum(bel_gated.values()) == pytest.approx(1.0)

        kl_gated = _kl_divergence(bel_gated, prior)
        kl_ungated = _kl_divergence(bel_ungated, prior)
        assert kl_ungated > 1e-4
        ratio = kl_gated / kl_ungated
        assert ratio < 1.0
        assert evaluate_nfr(LAYER_NFR_SPECS["tempered_gating_kl_attenuation"], ratio)

    def test_predict_conserves_new_node_probability_mass(self):
        """NEW_NODE probability below creation threshold (e.g. 0.34) must not be discarded on next predict()."""
        bf = TopologicalBayesFilter(new_node_prior=0.10, stay_prob=0.60, move_prob=0.40)
        bf.belief = {1: 0.66, bf.NEW_NODE: 0.34}
        bf.predict([(1, 2, "FORWARD")], executed_action="STAY")

        # Compared to starting with NEW_NODE=0.0, NEW_NODE posterior must be strictly higher
        bf_zero = TopologicalBayesFilter(new_node_prior=0.10, stay_prob=0.60, move_prob=0.40)
        bf_zero.belief = {1: 1.0, bf.NEW_NODE: 0.0}
        bf_zero.predict([(1, 2, "FORWARD")], executed_action="STAY")

        assert bf.belief[bf.NEW_NODE] > bf_zero.belief[bf.NEW_NODE]
        assert sum(bf.belief.values()) == pytest.approx(1.0)

    def test_active_scanning_suppresses_spurious_new_node_spawn(self):
        """During an in-place Entropy-Triggered Turn Scan, NEW_NODE creation probability is attenuated."""
        stored = {
            1: SemanticState({"TABLE_1", "CHAIR_1"}, {SpatialRelation("TABLE_1", "left", "CHAIR_1")}),
            2: SemanticState({"DESK_2", "LAMP_2"}, {SpatialRelation("DESK_2", "near", "LAMP_2")}),
        }
        partial_obs = SemanticState({"TABLE_1", "WALL_OBJ_NEW"})

        bf_normal = TopologicalBayesFilter(new_node_prior=0.10, stay_prob=0.60, move_prob=0.40)
        bf_scan = TopologicalBayesFilter(new_node_prior=0.10, stay_prob=0.60, move_prob=0.40)
        bf_normal.belief = {1: 0.55, 2: 0.35, -1: 0.10}
        bf_scan.belief = {1: 0.55, 2: 0.35, -1: 0.10}

        bf_normal.predict([(1, 2, "TURN_LEFT")], executed_action="TURN_LEFT", active_scanning=False)
        b_norm = bf_normal.update(partial_obs, stored, executed_action="TURN_LEFT", active_scanning=False)

        bf_scan.predict([(1, 2, "TURN_LEFT")], executed_action="TURN_LEFT", active_scanning=True)
        b_scan = bf_scan.update(partial_obs, stored, executed_action="TURN_LEFT", active_scanning=True)

        assert b_scan[bf_scan.NEW_NODE] < b_norm[bf_normal.NEW_NODE]
        assert b_scan[1] > b_norm[1]


class TestClosedLoop6DOFKinematicConsistency:
    def test_full_360_gt_turns_produce_zero_false_violations(self):
        """
        Closed-loop kinematic audit (Phase 7.1 Level 1):
        Command -> ActionModel -> WorldState.step_motion -> GroundTruthSpatialReasoner -> SpatialConsistencyValidator
        Pure noiseless GT rotations (360 deg LEFT and 360 deg RIGHT) must trigger strictly 0.0 violations!
        """
        map_cfg = {
            "world_size": [100, 100, 1],
            "agent_start_pos": [0.0, 0.0, 1.5],
            "agent_start_yaw": 0.0,
            "objects": {
                "OBJ_1": {"center": [-2.0, 5.0, 1.0], "extensions": [0.4, 0.4, 0.5]},
                "OBJ_2": {"center": [2.0, 5.0, 1.0], "extensions": [0.4, 0.4, 0.5]},
                "OBJ_3": {"center": [0.0, 7.5, 1.0], "extensions": [0.4, 0.4, 0.5]},
            },
        }
        reasoner = GroundTruthSpatialReasoner(deadzone_deg=2.5, deadzone_dist=0.15)
        validator = SpatialConsistencyValidator()

        for yaw_step, expected_action in ((+10.0, Action.TURN_LEFT.value), (-10.0, Action.TURN_RIGHT.value)):
            ws = WorldState(map_cfg, sensor_config=None)
            prev_state = None
            total_disc_viol = 0
            total_cont_viol = 0.0
            for _ in range(36):
                cmd = MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_step, pitch_delta=0.0, body_frame=True)
                act = discretize_command(cmd)
                assert act == expected_action
                true_m, _ = ws.step_motion(cmd, dt=0.1)
                st = reasoner.compute_relations(
                    ["OBJ_1", "OBJ_2", "OBJ_3"],
                    PerceptionInput(world_objects=ws.get_objects(), agent_state=ws.get_agent_state()),
                )
                if prev_state is not None:
                    total_disc_viol += validator.count_inconsistencies(prev_state, st, action=act)
                    total_cont_viol += validator.count_inconsistencies(prev_state, st, continuous_motion=true_m)
                prev_state = st

            fp_rate = 0.0 if (total_disc_viol == 0 and total_cont_viol == 0.0) else 100.0
            assert evaluate_nfr(LAYER_NFR_SPECS["consistency_gt_false_positive_rate"], fp_rate)


class TestWeightedIDFJaccard:
    def test_rare_landmark_discrimination_margin_beats_unweighted_jaccard(self):
        """Rare distinguishing landmarks widen similarity separation in perceptually aliased Twin Rooms."""
        common_objs = {"TABLE_COMMON", "CHAIR_COMMON", "FLOOR_COMMON"}
        # Build a 6-node corpus where common_objs appear everywhere, while PIANO_RARE & FRIDGE_RARE appear once
        stored = {
            1: SemanticState(common_objs | {"PIANO_RARE"}),
            2: SemanticState(common_objs | {"FRIDGE_RARE"}),
            3: SemanticState(common_objs | {"DESK_3"}),
            4: SemanticState(common_objs | {"SOFA_4"}),
            5: SemanticState(common_objs | {"BED_5"}),
            6: SemanticState(common_objs | {"SHELF_6"}),
        }
        num_docs, doc_freqs = TopologicalBayesFilter._build_doc_freqs(stored)
        obs = SemanticState(common_objs | {"PIANO_RARE"})

        idf_true = GraphSimilarityMetric.weighted_idf_jaccard(obs, stored[1], doc_freqs, num_docs)
        idf_alias = GraphSimilarityMetric.weighted_idf_jaccard(obs, stored[2], doc_freqs, num_docs)
        unw_true = GraphSimilarityMetric.jaccard(obs, stored[1])
        unw_alias = GraphSimilarityMetric.jaccard(obs, stored[2])

        assert 0.0 <= idf_alias <= idf_true <= 1.0
        idf_margin = idf_true - idf_alias
        unw_margin = unw_true - unw_alias
        assert idf_margin > unw_margin
        assert evaluate_nfr(LAYER_NFR_SPECS["idf_jaccard_aliasing_margin"], idf_margin)

    def test_idf_jaccard_exact_match_scores_one_against_consensus_without_confidences(self):
        """Observation with calibrated confidences matching a confidence-less consensus signature must score 1.0."""
        rel = SpatialRelation("TABLE_1", "left", "CHAIR_1")
        obs = SemanticState(
            visible_objects={"TABLE_1", "CHAIR_1"},
            relations={rel},
            object_confidences={"TABLE_1": 0.72, "CHAIR_1": 0.78},
            relation_confidences={rel: 0.74},
        )
        consensus = SemanticState(visible_objects={"TABLE_1", "CHAIR_1"}, relations={rel})
        bf = TopologicalBayesFilter(use_idf_weighting=True)
        k_docs, dfs = TopologicalBayesFilter._build_doc_freqs({1: consensus})
        sim = bf._compute_node_similarity(obs, consensus, doc_freqs=dfs, num_docs=k_docs)
        assert sim == pytest.approx(1.0)
        assert GraphSimilarityMetric.weighted_idf_jaccard(obs, consensus, dfs, k_docs, use_confidences=True) == pytest.approx(1.0)


class TestZeroMetricLeakageIsolation:
    def test_active_controller_operates_with_zero_cartesian_accesses(self):
        """
        Strict Architectural Isolation Audit (ADR 010):
        ActiveExplorationController must operate across entropy spikes, frontier expansions,
        and obstacle bumper hits with ZERO queries to Cartesian position/yaw/map_config.
        """
        bf = TopologicalBayesFilter()
        tracker = GraphTracker()
        tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, SemanticState({"TABLE_1"}))
        ctrl = ActiveExplorationController(bayes_filter=bf, tracker=tracker, entropy_threshold=1.2)

        masked = _MaskedPerceptionInput(
            local_proximity={"bumper_hit": False, "front_blocked": False, "left_blocked": False, "right_blocked": False},
            belief_distribution={1: 0.9, -1: 0.1},
        )

        # 1. Confident exploration -> body-frame FORWARD
        cmd1 = ctrl.get_command(masked, dt=0.1, belief={1: 0.9, -1: 0.1})
        assert cmd1.body_frame is True
        assert discretize_command(cmd1) == Action.FORWARD

        # 2. High entropy -> in-place scan turn
        cmd2 = ctrl.get_command(masked, dt=0.1, belief={1: 0.25, 2: 0.25, 3: 0.25, -1: 0.25})
        assert cmd2.body_frame is True
        assert discretize_command(cmd2) in (Action.TURN_LEFT, Action.TURN_RIGHT)

        # 3. Bumper hit -> marks (1, FORWARD) as BLOCKED and triggers Local Bouncer deflection
        masked_hit = _MaskedPerceptionInput(
            local_proximity={"bumper_hit": True, "front_blocked": True, "left_blocked": True, "right_blocked": False},
            belief_distribution={1: 0.95, -1: 0.05},
        )
        cmd3 = ctrl.get_command(masked_hit, dt=0.1, belief={1: 0.95, -1: 0.05})
        assert tracker.is_action_blocked(1, "FORWARD") is True
        assert discretize_command(cmd3) == Action.TURN_RIGHT  # Left blocked -> deflect RIGHT (-yaw)
        assert cmd3.yaw_delta < 0.0

        total_leaks = masked.forbidden_access_count + masked_hit.forbidden_access_count
        assert evaluate_nfr(LAYER_NFR_SPECS["active_controller_zero_leakage"], total_leaks)
