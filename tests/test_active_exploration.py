# tests/test_active_exploration.py
import pytest
import math
import numpy as np
from core_types import AgentState, PerceptionInput, MovementCommand
from action_model import Action, discretize_command
from controllers import ActiveExplorationController
from topological_filter import TopologicalBayesFilter

class TestShannonEntropyComputation:
    """Verifies Shannon entropy calculation across varied belief distributions."""

    def test_single_deterministic_state(self):
        # Certainty: H = 0
        belief = {1: 1.0}
        h = ActiveExplorationController.compute_shannon_entropy(belief)
        assert pytest.approx(h, abs=1e-5) == 0.0

    def test_two_uniform_states(self):
        # 2 states with p=0.5: H = 1.0 bit
        belief = {1: 0.5, 2: 0.5}
        h = ActiveExplorationController.compute_shannon_entropy(belief)
        assert pytest.approx(h, abs=1e-5) == 1.0

    def test_four_uniform_states(self):
        # 4 states with p=0.25: H = 2.0 bits
        belief = {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
        h = ActiveExplorationController.compute_shannon_entropy(belief)
        assert pytest.approx(h, abs=1e-5) == 2.0

    def test_unnormalized_belief(self):
        # Should auto-normalize sum(p) = 2.0 -> p_i = 0.5
        belief = {1: 1.0, 2: 1.0}
        h = ActiveExplorationController.compute_shannon_entropy(belief)
        assert pytest.approx(h, abs=1e-5) == 1.0

    def test_zero_and_empty_belief(self):
        assert ActiveExplorationController.compute_shannon_entropy({}) == 0.0
        assert ActiveExplorationController.compute_shannon_entropy(None) == 0.0
        # Zero probability components
        belief = {1: 1.0, 2: 0.0, 3: 0.0}
        assert pytest.approx(ActiveExplorationController.compute_shannon_entropy(belief), abs=1e-5) == 0.0


class TestActiveExplorationModalTransitions:
    """Verifies modal switching between Active Localization (TURN) and Active Mapping (FORWARD)."""

    def setup_method(self):
        self.controller = ActiveExplorationController(entropy_threshold=1.2)
        self.agent_state = AgentState(position=np.array([0.0, 0.0, 0.0]), yaw=0.0, pitch=0.0)
        self.inputs = PerceptionInput(agent_state=self.agent_state)

    def test_low_entropy_triggers_forward(self):
        # Confident localization: H = 0.469 < 1.2 bit
        belief = {1: 0.9, 2: 0.1}
        cmd = self.controller.get_command(self.inputs, dt=0.1, belief=belief)
        action = discretize_command(cmd, agent_state=self.agent_state)
        
        assert action == Action.FORWARD
        assert np.linalg.norm(cmd.velocity) > 0.1
        assert cmd.yaw_delta == 0.0
        assert self.controller.current_mode == "ACTIVE_MAPPING"

    def test_high_entropy_triggers_turn_scan(self):
        # High uncertainty: 4 uniform nodes -> H = 2.0 > 1.2 bit
        belief = {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
        cmd = self.controller.get_command(self.inputs, dt=0.1, belief=belief)
        action = discretize_command(cmd, agent_state=self.agent_state)

        assert action in (Action.TURN_LEFT, Action.TURN_RIGHT)
        assert np.linalg.norm(cmd.velocity) == 0.0
        assert abs(cmd.yaw_delta) > 2.0
        assert self.controller.current_mode == "ACTIVE_LOCALIZATION"

    def test_transition_from_disambiguation_to_advance_when_entropy_collapses(self):
        # Step 1: Uncertain -> TURN
        high_entropy_belief = {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
        cmd1 = self.controller.get_command(self.inputs, dt=0.1, belief=high_entropy_belief)
        assert discretize_command(cmd1, agent_state=self.agent_state) in (Action.TURN_LEFT, Action.TURN_RIGHT)

        # Step 2: New observations arrive, belief collapses -> FORWARD
        low_entropy_belief = {1: 0.95, 2: 0.05}
        cmd2 = self.controller.get_command(self.inputs, dt=0.1, belief=low_entropy_belief)
        assert discretize_command(cmd2, agent_state=self.agent_state) == Action.FORWARD


class TestObstacleHandlingAndKinematicBlocking:
    """Verifies obstacle avoidance when forward advancement is blocked."""

    def test_kinematic_blocking_triggers_turn_right(self):
        controller = ActiveExplorationController(
            entropy_threshold=1.2,
            stuck_timeout=0.5,
            stuck_dist_threshold=0.05
        )
        # Low entropy -> desires FORWARD
        belief = {1: 0.95, 2: 0.05}
        stuck_state = AgentState(position=np.array([10.0, 10.0, 0.0]), yaw=0.0, pitch=0.0)
        inputs = PerceptionInput(agent_state=stuck_state)

        # Tick 1: Normal forward advance
        cmd1 = controller.get_command(inputs, dt=0.2, belief=belief)
        assert discretize_command(cmd1, agent_state=stuck_state) == Action.FORWARD

        # Tick 2: Position hasn't changed (kinematic block), dt=0.2 (accumulated stuck = 0.2)
        cmd2 = controller.get_command(inputs, dt=0.2, belief=belief)
        assert discretize_command(cmd2, agent_state=stuck_state) == Action.FORWARD

        # Tick 3: Still stuck, dt=0.2 (accumulated stuck = 0.4)
        cmd3 = controller.get_command(inputs, dt=0.2, belief=belief)

        # Tick 4: Accumulated stuck = 0.6 >= stuck_timeout (0.5) -> Triggers obstacle recovery
        cmd4 = controller.get_command(inputs, dt=0.2, belief=belief)
        action4 = discretize_command(cmd4, agent_state=stuck_state)
        
        assert action4 == Action.TURN_RIGHT
        assert cmd4.yaw_delta > 0.0
        assert controller.current_mode == "OBSTACLE_RECOVERY"


class TestBayesFilterActiveExplorationIntegration:
    """Verifies end-to-end integration with TopologicalBayesFilter."""

    def test_bayes_filter_direct_coupling(self):
        filter_ = TopologicalBayesFilter()
        # Initial belief: NEW_NODE: 1.0 -> H = 0.0 -> FORWARD
        controller = ActiveExplorationController(bayes_filter=filter_, entropy_threshold=1.2)
        agent_state = AgentState(position=np.array([0.0, 0.0, 0.0]), yaw=0.0, pitch=0.0)
        inputs = PerceptionInput(agent_state=agent_state)

        cmd = controller.get_command(inputs, dt=0.1)
        assert discretize_command(cmd, agent_state=agent_state) == Action.FORWARD

        # Set dispersed belief on filter
        filter_.belief = {1: 0.33, 2: 0.33, 3: 0.34}  # H ~ 1.58 bit > 1.2
        cmd_scan = controller.get_command(inputs, dt=0.1)
        assert discretize_command(cmd_scan, agent_state=agent_state) in (Action.TURN_LEFT, Action.TURN_RIGHT)
