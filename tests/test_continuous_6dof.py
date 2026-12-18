"""Tests for complete 6-DOF discrete actions, continuous 6-DOF kinematics, motion noise, and drift calibration."""

import numpy as np
import pytest

from core_types import AgentState, MovementCommand, SemanticState, SpatialRelation, ContinuousMotion
from action_model import (
    Action,
    QualitativeActionModel,
    discretize_command,
    discretize_multi_axis,
    command_to_continuous_motion,
)
from spatial_consistency import SpatialConsistencyValidator, is_relation_consistent
from world_state import WorldState
from topological_filter import TopologicalBayesFilter


class TestDiscrete6DOFActionsAndFreksa:
    def test_discrete_6dof_single_primitives(self):
        cmd_tilt_up = MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=5.0)
        cmd_climb = MovementCommand(velocity=np.array([0.0, 0.0, 1.0]), yaw_delta=0.0, pitch_delta=0.0)
        cmd_strafe_l = MovementCommand(velocity=np.array([-1.0, 0.0, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        cmd_roll = MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0, roll_delta=6.0)

        assert discretize_command(cmd_tilt_up) == Action.TILT_UP
        assert discretize_command(cmd_climb) == Action.CLIMB
        assert discretize_command(cmd_strafe_l) == Action.STRAFE_LEFT
        assert discretize_command(cmd_roll) == Action.ROLL_CW

    def test_discrete_multi_axis_mixed_motion(self):
        # Ackermann-like right turn (-yaw) + climb + camera pitch while moving forward
        cmd = MovementCommand(velocity=np.array([0.0, 3.0, 0.8]), yaw_delta=-4.0, pitch_delta=-3.0)
        axes = discretize_multi_axis(cmd)
        assert set(axes) == {Action.FORWARD.value, Action.CLIMB.value, Action.TURN_RIGHT.value, Action.TILT_DOWN.value}

    def test_discrete_6dof_freksa_rules(self):
        # TILT_UP makes objects drift downward: front -> under is valid, front -> over is impossible
        assert is_relation_consistent(SpatialRelation("A", "front", "B"), SpatialRelation("A", "under", "B"), Action.TILT_UP.value) is True
        assert is_relation_consistent(SpatialRelation("A", "front", "B"), SpatialRelation("A", "over", "B"), Action.TILT_UP.value) is False

        # Mixed motion ('FORWARD', 'TURN_RIGHT') permits horizontal TURN_RIGHT drift, forbids vertical flip
        assert is_relation_consistent(
            SpatialRelation("A", "front", "B"),
            SpatialRelation("A", "left", "B"),
            ("FORWARD", "TURN_RIGHT"),
        ) is True
        assert is_relation_consistent(
            SpatialRelation("A", "on-top", "B"),
            SpatialRelation("A", "on-bottom", "B"),
            ("FORWARD", "TURN_RIGHT"),
        ) is False


class TestContinuous6DOFFreksaAndNoise:
    def test_continuous_aligned_vs_contradictory_turn(self):
        validator = SpatialConsistencyValidator()
        prev = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "front", "B")})
        curr_left = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "left", "B")})
        curr_right = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "right", "B")})

        # Smooth right turn in Panda3D Z-up (dyaw = -9 deg CW -> phi_horiz = -9 deg leftward optical drift)
        right_turn = ContinuousMotion(dx=0.1, dyaw=-9.0, std=(0.01, 0.01, 0.0, 0.0, 0.0, 0.5))
        assert validator.count_inconsistencies(prev, curr_left, continuous_motion=right_turn) == 0.0
        assert validator.count_inconsistencies(prev, curr_right, continuous_motion=right_turn) > 0.5

    def test_uncertainty_attenuates_penalty(self):
        validator = SpatialConsistencyValidator()
        prev = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "left", "B")})
        curr = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "right", "B")})

        low_unc = ContinuousMotion(dx=0.0, dyaw=0.0, std=(0.0, 0.0, 0.0, 0.0, 0.0, 0.2))
        high_unc = ContinuousMotion(dx=0.0, dyaw=0.0, std=(0.0, 0.0, 0.0, 0.0, 0.0, 8.0))
        assert validator.count_inconsistencies(prev, curr, continuous_motion=low_unc) > validator.count_inconsistencies(prev, curr, continuous_motion=high_unc)

    def test_world_state_actuator_and_odom_noise(self):
        np.random.seed(42)
        map_cfg = {"agent_start_pos": [5.0, 5.0, 1.5], "agent_start_yaw": 0.0, "objects": {}, "world_size": [40, 40, 1]}
        sensor_cfg = {
            "motion_noise": {
                "enabled": True,
                "actuator_scale_std": 0.05,
                "actuator_lin_noise_std": 0.02,
                "actuator_ang_noise_std": 0.3,
                "actuator_bias_lin": [0.05, 0.0, 0.0],
                "actuator_bias_yaw": 0.2,
                "odom_lin_noise_std": 0.01,
                "odom_ang_noise_std": 0.5,
                "odom_bias_dx": 0.02,
                "odom_bias_dyaw": 0.3,
            }
        }
        world = WorldState(map_cfg, sensor_config=sensor_cfg)
        cmd = MovementCommand(velocity=np.array([0.0, 4.0, 0.0]), yaw_delta=0.0, pitch_delta=0.0)
        true_m, meas_m = world.step_motion(cmd, dt=0.1)

        # Actuator bias + odom bias induce realistic discrepancy between true and measured motion
        assert not np.allclose(true_m.as_vector(), meas_m.as_vector())
        assert meas_m.std[0] > 0.0 and meas_m.std[5] > 0.0


class TestContinuousBayesPredictionAndDriftCalibration:
    def test_continuous_predict_modulates_stay_and_directional_edges(self):
        bf = TopologicalBayesFilter(new_node_prior=0.1)
        bf.belief = {1: 1.0, 2: 0.0, 3: 0.0, bf.NEW_NODE: 0.0}
        bf.record_edge_transition(1, 2, ContinuousMotion(dx=0.45, dyaw=0.0))
        bf.record_edge_transition(1, 3, ContinuousMotion(dx=0.0, dyaw=9.0))

        # Moving predominantly forward favors edge (1 -> 2) over (1 -> 3)
        bf.predict([(1, 2, "FORWARD"), (1, 3, "TURN_RIGHT")], continuous_motion=ContinuousMotion(dx=0.45, dyaw=1.0))
        assert bf.belief[2] > bf.belief[3]
        assert sum(bf.belief.values()) == pytest.approx(1.0)

    def test_drift_bias_calibration_on_loop_closure(self):
        bf = TopologicalBayesFilter()
        bf.record_edge_transition(1, 2, ContinuousMotion(dx=0.45, dyaw=0.0))
        # Simulated systematic sensor bias: +0.02 m surge and +0.4 deg yaw per step
        biased_meas = ContinuousMotion(dx=0.47, dyaw=0.4)
        bias_norm = bf.calibrate_drift(1, 2, biased_meas, lr=0.5)
        assert bias_norm > 0.0
        assert bf.estimated_drift_bias[0] == pytest.approx(0.01)
        assert bf.estimated_drift_bias[5] == pytest.approx(0.2)
