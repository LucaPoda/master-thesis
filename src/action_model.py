# src/action_model.py
import numpy as np
from enum import Enum
from typing import Optional
from core_types import MovementCommand, AgentState

class Action(str, Enum):
    """
    Qualitative symbolic actions representing the agent's motor decisions.
    Compatible with string comparisons (Action.FORWARD == "FORWARD").

    Theoretical Framework:
      Represents discrete equivalence classes of motor commands, freeing the agent
      from continuous metric odometry integration (wheel encoders, IMU integration drift).
      
      6-DOF Generalization:
        While the current simulation focuses on planar navigation (Surge & Yaw),
        the theoretical model generalises to full 6-DOF robotic platforms:
        - Pitch: TILT_UP, TILT_DOWN (camera optical center vertical migration)
        - Roll: ROLL_CLOCKWISE, ROLL_COUNTERCW (orthogonal axis cycling)
        - Strafe / Sway: STRAFE_LEFT, STRAFE_RIGHT (pure lateral parallax without yaw)
        - Heave: CLIMB, DESCEND (zenith perspective expansion / floor dilation)
      See complete formalization in:
        `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Section 4).
    """
    STAY = "STAY"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    # 6-DOF Extended Primitives (Theoretical Schema)
    TILT_UP = "TILT_UP"
    TILT_DOWN = "TILT_DOWN"
    STRAFE_LEFT = "STRAFE_LEFT"
    STRAFE_RIGHT = "STRAFE_RIGHT"
    CLIMB = "CLIMB"
    DESCEND = "DESCEND"

def discretize_command(
    cmd: MovementCommand,
    lin_threshold: float = 0.1,
    ang_threshold: float = 2.0,
    agent_state: Optional[AgentState] = None
) -> str:
    """
    Converts a continuous MovementCommand(velocity, yaw_delta, pitch_delta)
    into a qualitative symbolic action (Action enum string value).

    Rules:
    - If |yaw_delta| > ang_threshold:
        - TURN_LEFT if yaw_delta < 0 (clockwise compass convention where negative is left)
        - TURN_RIGHT if yaw_delta > 0
    - Else if norm(velocity) > lin_threshold:
        - Evaluates motion direction:
            - If agent_state is provided, projects velocity onto agent's forward vector.
            - Otherwise checks velocity[1] > 0 (Panda3D local forward on Y axis).
        - FORWARD if moving forward, else BACKWARD.
    - Else:
        - STAY.
    """
    if abs(cmd.yaw_delta) > ang_threshold:
        if cmd.yaw_delta < 0:
            return Action.TURN_LEFT.value
        else:
            return Action.TURN_RIGHT.value

    lin_speed = float(np.linalg.norm(cmd.velocity))
    if lin_speed > lin_threshold:
        if agent_state is not None:
            fwd = agent_state.get_forward_vector()
            # Dot product with forward vector in horizontal plane
            proj = float(np.dot(cmd.velocity[:2], fwd[:2]))
            return Action.FORWARD.value if proj > 0 else Action.BACKWARD.value
        else:
            # Fallback to local frame convention: Y > 0 is forward
            vy = cmd.velocity[1] if len(cmd.velocity) > 1 else cmd.velocity[0]
            return Action.FORWARD.value if vy > 0 else Action.BACKWARD.value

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
        agent_state: Optional[AgentState] = None
    ) -> str:
        lin_th = self.lin_threshold if lin_threshold is None else lin_threshold
        ang_th = self.ang_threshold if ang_threshold is None else ang_threshold
        return discretize_command(cmd, lin_threshold=lin_th, ang_threshold=ang_th, agent_state=agent_state)

    @staticmethod
    def discretize(
        cmd: MovementCommand,
        lin_threshold: float = 0.1,
        ang_threshold: float = 2.0,
        agent_state: Optional[AgentState] = None
    ) -> str:
        return discretize_command(cmd, lin_threshold=lin_threshold, ang_threshold=ang_threshold, agent_state=agent_state)
