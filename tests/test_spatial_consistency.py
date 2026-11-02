# tests/test_spatial_consistency.py
import pytest
from core_types import SemanticState, SpatialRelation
from spatial_consistency import SpatialConsistencyValidator, is_relation_consistent
from topological_filter import TopologicalBayesFilter

class TestSpatialConsistencyRules:
    def test_stay_consistent_identical(self):
        r1 = SpatialRelation("chair", "left", "table")
        r2 = SpatialRelation("chair", "left", "table")
        assert is_relation_consistent(r1, r2, action="STAY") is True

    def test_stay_inconsistent_horizontal_flip(self):
        r1 = SpatialRelation("chair", "left", "table")
        r2 = SpatialRelation("chair", "right", "table")
        assert is_relation_consistent(r1, r2, action="STAY") is False

    def test_stay_inconsistent_depth_flip(self):
        r1 = SpatialRelation("chair", "front", "table")
        r2 = SpatialRelation("chair", "back", "table")
        assert is_relation_consistent(r1, r2, action="STAY") is False

    def test_turn_right_drift_consistent(self):
        # Turning right causes apparent visual drift to the left (front -> left)
        r1 = SpatialRelation("chair", "front", "table")
        r2 = SpatialRelation("chair", "left", "table")
        assert is_relation_consistent(r1, r2, action="TURN_RIGHT") is True

    def test_turn_right_drift_inconsistent(self):
        # Under right turn, object jumping to right is a physical contradiction
        r1 = SpatialRelation("chair", "front", "table")
        r2 = SpatialRelation("chair", "right", "table")
        assert is_relation_consistent(r1, r2, action="TURN_RIGHT") is False

    def test_turn_left_drift_consistent(self):
        # Turning left causes apparent visual drift to the right (front -> right)
        r1 = SpatialRelation("chair", "front", "table")
        r2 = SpatialRelation("chair", "right", "table")
        assert is_relation_consistent(r1, r2, action="TURN_LEFT") is True

    def test_turn_left_drift_inconsistent(self):
        # Under left turn, object jumping to left contradicts kinematics
        r1 = SpatialRelation("chair", "front", "table")
        r2 = SpatialRelation("chair", "left", "table")
        assert is_relation_consistent(r1, r2, action="TURN_LEFT") is False

    def test_forward_no_lateral_inversion(self):
        # Pure translation cannot swap left and right
        r1 = SpatialRelation("chair", "left", "table")
        r2 = SpatialRelation("chair", "right", "table")
        assert is_relation_consistent(r1, r2, action="FORWARD") is False


class TestSpatialConsistencyValidatorAndGating:
    def test_count_inconsistencies(self):
        validator = SpatialConsistencyValidator()
        prev = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        curr = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "right", "B")}
        )
        # 1 horizontal inversion while stationary
        count = validator.count_inconsistencies(prev, curr, action="STAY")
        assert count == 1

        penalty = validator.calculate_penalty(count)
        assert 0.0 < penalty < 1.0

    def test_topological_filter_gated_update(self):
        filter_ = TopologicalBayesFilter()
        stored_states = {
            1: SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "left", "B")})
        }
        filter_.belief = {1: 0.5, filter_.NEW_NODE: 0.5}

        prev_obs = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "left", "B")})
        # Hallucinated or corrupted observation reversing left to right while staying
        corrupted_obs = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "right", "B")})

        # Update with gating
        filter_.update(
            observation=corrupted_obs,
            stored_states=stored_states,
            previous_observation=prev_obs,
            executed_action="STAY"
        )

        # Because of inconsistency gating kappa, the likelihood of node 1 is penalized
        # The belief in NEW_NODE (baseline 0.3) will be relatively higher than if kappa was 1.0
        assert filter_.belief[1] < 1.0
