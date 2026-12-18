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
    """Verifies purely local bumper obstacle avoidance (ADR 010: zero Cartesian position access)."""

    def test_kinematic_blocking_triggers_turn_right(self):
        controller = ActiveExplorationController(entropy_threshold=1.2)
        belief = {1: 0.95, 2: 0.05}
        clear_inputs = PerceptionInput(
            local_proximity={"bumper_hit": False, "front_blocked": False, "left_blocked": False, "right_blocked": False}
        )
        cmd1 = controller.get_command(clear_inputs, dt=0.1, belief=belief)
        assert discretize_command(cmd1) == Action.FORWARD

        # Local bumper hit with left blocked -> deflect RIGHT (-yaw_delta in Panda3D Z-up)
        hit_inputs = PerceptionInput(
            local_proximity={"bumper_hit": True, "front_blocked": True, "left_blocked": True, "right_blocked": False}
        )
        cmd_rec = controller.get_command(hit_inputs, dt=0.1, belief=belief)
        assert discretize_command(cmd_rec) == Action.TURN_RIGHT
        assert cmd_rec.yaw_delta < 0.0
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


class TestSchmittHysteresisAndAntiBouncer:
    """Verifies Schmitt-trigger hysteresis around H_th and Visit-Count anti-bouncer frontier selection."""

    def test_schmitt_trigger_prevents_micro_oscillation(self):
        ctrl = ActiveExplorationController(entropy_high_threshold=1.35, entropy_low_threshold=0.90, min_scan_cooldown=2.5)
        inp = PerceptionInput()

        # Oscillating mid-band entropy (1.14 - 1.29 bit) must NOT enter scan while not scanning
        for p in (0.72, 0.65, 0.68):
            bel = {1: p, 2: (1.0 - p) * 0.5, 3: (1.0 - p) * 0.5}  # 1.14 - 1.29 bit < 1.35
            cmd = ctrl.get_command(inp, dt=0.1, belief=bel)
            assert discretize_command(cmd) == Action.FORWARD
            assert not ctrl.is_active_scanning

        # Spike above 1.35 bit -> enters ACTIVE_LOCALIZATION
        high_bel = {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}  # 2.0 bits
        cmd_hi = ctrl.get_command(inp, dt=0.1, belief=high_bel)
        assert discretize_command(cmd_hi) in (Action.TURN_LEFT, Action.TURN_RIGHT)
        assert ctrl.is_active_scanning

        # Drop into hysteresis deadband (H = 1.0 bit between 0.90 and 1.35) -> stays scanning cleanly!
        mid_bel = {1: 0.50, 2: 0.50}  # 1.0 bit
        cmd_hold = ctrl.get_command(inp, dt=0.1, belief=mid_bel)
        assert discretize_command(cmd_hold) in (Action.TURN_LEFT, Action.TURN_RIGHT)
        assert ctrl.is_active_scanning

        # Collapse below H_low (0.90 bit) -> exits scan cleanly and commits to FORWARD
        low_bel = {1: 0.92, 2: 0.08}  # 0.402 bit
        cmd_exit = ctrl.get_command(inp, dt=0.1, belief=low_bel)
        assert discretize_command(cmd_exit) == Action.FORWARD
        assert not ctrl.is_active_scanning

    def test_visit_count_penalty_breaks_corridor_bouncer_loop(self):
        from agent_state import GraphTracker
        from core_types import SemanticState

        tracker = GraphTracker()
        tracker.update_state({-1: 1.0}, SemanticState({"N1_A"}))  # Node 1
        tracker.update_state({-1: 1.0}, SemanticState({"N2_B"}), action="FORWARD")  # Node 2
        tracker.update_state({1: 0.95, -1: 0.05}, SemanticState({"N1_A"}), action="BACKWARD")  # Back to Node 1
        # Repeatedly traverse (1, FORWARD) -> Node 2 (simulating corridor bouncing)
        for _ in range(3):
            tracker.edge_visit_counts[(1, "FORWARD")] += 1

        ctrl = ActiveExplorationController(tracker=tracker)
        inp = PerceptionInput(local_proximity={"bumper_hit": False, "front_blocked": False, "left_blocked": False, "right_blocked": False})
        cmd = ctrl.get_command(inp, dt=0.1, belief={1: 0.95, 2: 0.05})
        # High visit count on FORWARD must pivot the robot toward an unexplored turn frontier!
        assert discretize_command(cmd) in (Action.TURN_LEFT, Action.TURN_RIGHT)
