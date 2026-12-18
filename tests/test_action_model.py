# tests/test_action_model.py
import pytest
import numpy as np
from core_types import MovementCommand, AgentState, SemanticState, SpatialRelation
from action_model import Action, QualitativeActionModel, discretize_command
from topological_filter import TopologicalBayesFilter
from spatial_consistency import SpatialConsistencyValidator, is_relation_consistent

class TestQualitativeActionModelDiscretization:
    def test_action_enum_values(self):
        assert Action.STAY == "STAY"
        assert Action.FORWARD == "FORWARD"
        assert Action.BACKWARD == "BACKWARD"
        assert Action.TURN_LEFT == "TURN_LEFT"
        assert Action.TURN_RIGHT == "TURN_RIGHT"

    def test_stay_zero_command(self):
        cmd = MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0)
        assert discretize_command(cmd) == Action.STAY

    def test_stay_sub_threshold(self):
        cmd = MovementCommand(velocity=np.array([0.02, 0.05, 0.0]), yaw_delta=1.5, pitch_delta=0.0)
        # norm(vel) approx 0.0538 < 0.1, |yaw_delta| = 1.5 < 2.0
        assert discretize_command(cmd, lin_threshold=0.1, ang_threshold=2.0) == Action.STAY

    def test_turn_left(self):
        # Panda3D Z-up right-handed: +yaw = CCW = TURN_LEFT
        cmd = MovementCommand(velocity=np.zeros(3), yaw_delta=5.0, pitch_delta=0.0)
        assert discretize_command(cmd, ang_threshold=2.0) == Action.TURN_LEFT

    def test_turn_right(self):
        # Panda3D Z-up right-handed: -yaw = CW = TURN_RIGHT
        cmd = MovementCommand(velocity=np.zeros(3), yaw_delta=-5.0, pitch_delta=0.0)
        assert discretize_command(cmd, ang_threshold=2.0) == Action.TURN_RIGHT

    def test_forward_local_axis(self):
        cmd = MovementCommand(velocity=np.array([0.0, 1.5, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        assert discretize_command(cmd, lin_threshold=0.1) == Action.FORWARD

    def test_backward_local_axis(self):
        cmd = MovementCommand(velocity=np.array([0.0, -1.5, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        assert discretize_command(cmd, lin_threshold=0.1) == Action.BACKWARD

    def test_angular_priority_over_linear(self):
        # When both angular and linear exceed threshold, rotation takes precedence
        cmd = MovementCommand(velocity=np.array([0.0, 2.0, 0.0]), yaw_delta=-3.5, pitch_delta=0.0)
        assert discretize_command(cmd, lin_threshold=0.1, ang_threshold=2.0) == Action.TURN_RIGHT

    def test_forward_with_agent_state_orientation(self):
        # Agent facing West (yaw=90 deg, forward=[-1, 0, 0])
        agent = AgentState(position=np.array([0.0, 0.0, 0.0]), yaw=90.0, pitch=0.0)
        
        # Moving along forward direction
        cmd_fwd = MovementCommand(velocity=np.array([-1.0, 0.0, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        assert discretize_command(cmd_fwd, agent_state=agent) == Action.FORWARD
        
        # Moving opposite to forward direction
        cmd_bwd = MovementCommand(velocity=np.array([1.0, 0.0, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        assert discretize_command(cmd_bwd, agent_state=agent) == Action.BACKWARD

    def test_class_interface(self):
        model = QualitativeActionModel(lin_threshold=0.2, ang_threshold=3.0)
        cmd_turn = MovementCommand(velocity=np.zeros(3), yaw_delta=4.0, pitch_delta=0.0)
        assert model.discretize_command(cmd_turn) == Action.TURN_LEFT
        
        cmd_fwd = MovementCommand(velocity=np.array([0.0, 0.5, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        assert QualitativeActionModel.discretize(cmd_fwd) == Action.FORWARD


class TestActionConditionedPredictionInBayesFilter:
    def test_congruent_action_flow_preference(self):
        """Verifies belief flows preferentially (80%) along congruent action edge vs non-congruent (20%)."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        
        # Node 1 connects to Node 2 via FORWARD and Node 3 via TURN_LEFT
        edges = [(1, 2, "FORWARD"), (1, 3, "TURN_LEFT")]
        filter_.predict(edges, executed_action="FORWARD")
        
        # Node 2 (congruent) should receive 4x higher transfer probability than Node 3 (non-congruent)
        assert filter_.belief[2] > filter_.belief[3]
        assert filter_.belief[2] == pytest.approx(4.0 * filter_.belief[3])

    def test_stay_action_preserves_node_belief(self):
        """Verifies STAY retains quasi-total belief (95%) at the current node without neighbor diffusion."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = [(1, 2, "FORWARD")]
        
        filter_.predict(edges, executed_action="STAY")
        assert filter_.belief.get(2, 0.0) == 0.0
        assert filter_.belief[1] > 0.85


class TestQualitativeRelationalInconsistencyDetection:
    def test_freksa_inconsistency_detection(self):
        """Tests pure relational consistency checking under different qualitative actions."""
        r_front = SpatialRelation("objA", "front", "objB")
        r_left = SpatialRelation("objA", "left", "objB")
        r_right = SpatialRelation("objA", "right", "objB")
        
        # Under TURN_RIGHT: front -> left is consistent, front -> right is inconsistent
        assert is_relation_consistent(r_front, r_left, action="TURN_RIGHT") is True
        assert is_relation_consistent(r_front, r_right, action="TURN_RIGHT") is False
        
        # Under STAY: left -> right inversion is inconsistent
        assert is_relation_consistent(r_left, r_right, action="STAY") is False

    def test_validator_penalty_scaling(self):
        """Tests that detected inconsistencies generate an appropriate penalty kappa in (0, 1.0]."""
        validator = SpatialConsistencyValidator(penalty_rate=0.25, min_penalty=0.1)
        prev_state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        corrupted_state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "right", "B")}
        )
        
        inconsistencies = validator.count_inconsistencies(prev_state, corrupted_state, action="STAY")
        assert inconsistencies == 1
        kappa = validator.calculate_penalty(inconsistencies)
        assert kappa == pytest.approx(0.75)
