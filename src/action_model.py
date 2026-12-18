# src/action_model.py
import numpy as np
from enum import Enum
from typing import Optional, Tuple
from core_types import MovementCommand, AgentState, ContinuousMotion


class Action(str, Enum):
    """
    Qualitative symbolic 6-DOF actions representing the agent's motor decisions.
    Compatible with string comparisons (Action.FORWARD == "FORWARD").

    Panda3D Z-Up Right-Handed Convention:
      - +yaw_delta  -> Counter-Clockwise rotation around +Z -> TURN_LEFT
      - -yaw_delta  -> Clockwise rotation around +Z         -> TURN_RIGHT
      - +pitch_delta -> Camera looks upward                 -> TILT_UP
      - -pitch_delta -> Camera looks downward               -> TILT_DOWN
      - +roll_delta  -> Clockwise roll                      -> ROLL_CW
      - -roll_delta  -> Counter-clockwise roll              -> ROLL_CCW
    """
    STAY = "STAY"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    # 6-DOF Extended Primitives
    TILT_UP = "TILT_UP"
    TILT_DOWN = "TILT_DOWN"
    STRAFE_LEFT = "STRAFE_LEFT"
    STRAFE_RIGHT = "STRAFE_RIGHT"
    CLIMB = "CLIMB"
    DESCEND = "DESCEND"
    ROLL_CW = "ROLL_CW"
    ROLL_CCW = "ROLL_CCW"


def _extract_body_frame_velocities(cmd: MovementCommand, agent_state: Optional[AgentState]) -> Tuple[float, float, float]:
    """Extracts (v_surge_fwd, v_sway_right, v_heave_up) in robot body frame."""
    vx = float(cmd.velocity[0]) if len(cmd.velocity) > 0 else 0.0
    vy = float(cmd.velocity[1]) if len(cmd.velocity) > 1 else 0.0
    vz = float(cmd.velocity[2]) if len(cmd.velocity) > 2 else 0.0
    if getattr(cmd, "body_frame", False) or agent_state is None:
        # Local Panda3D body frame convention: +Y is forward (surge), +X is right (sway), +Z is up (heave)
        return vy, vx, vz
    fwd = agent_state.get_forward_vector()
    right = np.array([fwd[1], -fwd[0], 0.0], dtype=float)
    v_surge = float(np.dot(cmd.velocity[:2], fwd[:2]))
    v_sway = float(np.dot(cmd.velocity[:2], right[:2]))
    return v_surge, v_sway, vz


def command_to_continuous_motion(
    cmd: MovementCommand,
    dt: float = 0.1,
    agent_state: Optional[AgentState] = None,
    std: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> ContinuousMotion:
    """Converts a MovementCommand over interval dt into a body-frame 6-DOF ContinuousMotion."""
    v_surge, v_sway, v_heave = _extract_body_frame_velocities(cmd, agent_state)
    return ContinuousMotion(
        dx=v_surge * dt,
        dy=v_sway * dt,
        dz=v_heave * dt,
        droll=float(getattr(cmd, "roll_delta", 0.0)),
        dpitch=float(cmd.pitch_delta),
        dyaw=float(cmd.yaw_delta),
        std=std,
    )


def discretize_multi_axis(
    cmd: MovementCommand,
    lin_threshold: float = 0.1,
    ang_threshold: float = 2.0,
    agent_state: Optional[AgentState] = None,
) -> Tuple[str, ...]:
    """
    Complete 6-DOF discrete decomposition returning ALL active orthogonal primitives
    simultaneously for mixed motions (e.g. ('FORWARD', 'TURN_LEFT', 'CLIMB')).
    Returns ('STAY',) when all channels are below threshold.
    """
    active = []
    v_surge, v_sway, v_heave = _extract_body_frame_velocities(cmd, agent_state)
    roll_d = float(getattr(cmd, "roll_delta", 0.0))

    if abs(v_surge) > lin_threshold:
        active.append(Action.FORWARD.value if v_surge > 0 else Action.BACKWARD.value)
    if abs(v_sway) > lin_threshold:
        active.append(Action.STRAFE_RIGHT.value if v_sway > 0 else Action.STRAFE_LEFT.value)
    if abs(v_heave) > lin_threshold:
        active.append(Action.CLIMB.value if v_heave > 0 else Action.DESCEND.value)
    if abs(cmd.yaw_delta) > ang_threshold:
        # Panda3D Z-up right-handed: +yaw = CCW = TURN_LEFT, -yaw = CW = TURN_RIGHT
        active.append(Action.TURN_LEFT.value if cmd.yaw_delta > 0 else Action.TURN_RIGHT.value)
    if abs(cmd.pitch_delta) > ang_threshold:
        active.append(Action.TILT_UP.value if cmd.pitch_delta > 0 else Action.TILT_DOWN.value)
    if abs(roll_d) > ang_threshold:
        active.append(Action.ROLL_CW.value if roll_d > 0 else Action.ROLL_CCW.value)

    return tuple(active) if active else (Action.STAY.value,)


def discretize_command(
    cmd: MovementCommand,
    lin_threshold: float = 0.1,
    ang_threshold: float = 2.0,
    agent_state: Optional[AgentState] = None,
) -> str:
    """
    Converts a continuous MovementCommand(velocity, yaw_delta, pitch_delta, roll_delta)
    into the dominant qualitative 6-DOF symbolic action string.
    """
    roll_d = float(getattr(cmd, "roll_delta", 0.0))
    if abs(cmd.yaw_delta) > ang_threshold:
        # Panda3D Z-up right-handed: +yaw = CCW = TURN_LEFT, -yaw = CW = TURN_RIGHT
        return Action.TURN_LEFT.value if cmd.yaw_delta > 0 else Action.TURN_RIGHT.value
    if abs(cmd.pitch_delta) > ang_threshold:
        return Action.TILT_UP.value if cmd.pitch_delta > 0 else Action.TILT_DOWN.value
    if abs(roll_d) > ang_threshold:
        return Action.ROLL_CW.value if roll_d > 0 else Action.ROLL_CCW.value

    v_surge, v_sway, v_heave = _extract_body_frame_velocities(cmd, agent_state)
    lin_speed = float(np.linalg.norm(cmd.velocity))
    if lin_speed > lin_threshold:
        if abs(v_heave) > max(abs(v_surge), abs(v_sway)) and abs(v_heave) > lin_threshold:
            return Action.CLIMB.value if v_heave > 0 else Action.DESCEND.value
        if abs(v_sway) > abs(v_surge) and abs(v_sway) > lin_threshold:
            return Action.STRAFE_RIGHT.value if v_sway > 0 else Action.STRAFE_LEFT.value
        return Action.FORWARD.value if v_surge > 0 else Action.BACKWARD.value

    return Action.STAY.value


class QualitativeActionModel:
    """
    Qualitative Action Model for mapping continuous control signals to discrete actions
    and conditioning state transitions.
    """
    STAY = Action.STAY.value
    FORWARD = Action.FORWARD.value
    BACKWARD = Action.BACKWARD.value
    TURN_LEFT = Action.TURN_LEFT.value
    TURN_RIGHT = Action.TURN_RIGHT.value

    def __init__(self, lin_threshold: float = 0.1, ang_threshold: float = 2.0):
        self.lin_threshold = lin_threshold
        self.ang_threshold = ang_threshold

    def discretize_command(
        self,
        cmd: MovementCommand,
        lin_threshold: Optional[float] = None,
        ang_threshold: Optional[float] = None,
        agent_state: Optional[AgentState] = None,
    ) -> str:
        lin_th = self.lin_threshold if lin_threshold is None else lin_threshold
        ang_th = self.ang_threshold if ang_threshold is None else ang_threshold
        return discretize_command(cmd, lin_threshold=lin_th, ang_threshold=ang_th, agent_state=agent_state)

    @staticmethod
    def discretize(
        cmd: MovementCommand,
        lin_threshold: float = 0.1,
        ang_threshold: float = 2.0,
        agent_state: Optional[AgentState] = None,
    ) -> str:
        return discretize_command(cmd, lin_threshold=lin_threshold, ang_threshold=ang_threshold, agent_state=agent_state)

    def discretize_multi_axis(
        self,
        cmd: MovementCommand,
        lin_threshold: Optional[float] = None,
        ang_threshold: Optional[float] = None,
        agent_state: Optional[AgentState] = None,
    ) -> Tuple[str, ...]:
        lin_th = self.lin_threshold if lin_threshold is None else lin_threshold
        ang_th = self.ang_threshold if ang_threshold is None else ang_threshold
        return discretize_multi_axis(cmd, lin_threshold=lin_th, ang_threshold=ang_th, agent_state=agent_state)

    @staticmethod
    def to_continuous_motion(
        cmd: MovementCommand,
        dt: float = 0.1,
        agent_state: Optional[AgentState] = None,
        std: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> ContinuousMotion:
        return command_to_continuous_motion(cmd, dt=dt, agent_state=agent_state, std=std)
