# src/spatial_consistency.py
from typing import Optional, Set, Tuple
from core_types import SemanticState, SpatialRelation
from action_model import Action

def is_relation_consistent(prev_rel: SpatialRelation, curr_rel: SpatialRelation, action: str) -> bool:
    """
    Pure qualitative algebraic function based on Freksa (1992) egocentric orientation calculus.
    Determines whether a change from prev_rel to curr_rel for the same ordered pair
    (subject, target) is kinematically consistent with the executed qualitative action.

    Theoretical Justification:
      Replaces continuous geometric residual gating (e.g. Mahalanobis distance in EKF)
      with discrete symbolic constraint propagation over Freksa's conceptual neighborhood.
      Transitions violating egomotion constraints are flagged and penalized exponentially
      in the observation likelihood: kappa = exp(-lambda * xi).
      
      See detailed derivation and 6-DOF extension tables in:
        `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Sections 4 & 5).
    """
    # If the relation has not changed, it is inherently consistent
    if prev_rel.relation == curr_rel.relation:
        return True

    p_rel = prev_rel.relation
    c_rel = curr_rel.relation

    # Case 1: Agent did not move (STAY)
    if action == Action.STAY.value or action == "STAY":
        # Static objects cannot invert horizontal, depth, or vertical relations at rest
        if (p_rel == "left" and c_rel == "right") or (p_rel == "right" and c_rel == "left"):
            return False
        if (p_rel == "front" and c_rel == "back") or (p_rel == "back" and c_rel == "front"):
            return False
        if (p_rel in ("on-top", "over") and c_rel in ("on-bottom", "under")) or \
           (p_rel in ("on-bottom", "under") and c_rel in ("on-top", "over")):
            return False
        return True

    # Case 2: Agent rotated right (TURN_RIGHT)
    # The optical field drifts leftward. Objects in front move to the left egocentrically.
    if action == Action.TURN_RIGHT.value or action == "TURN_RIGHT":
        # Consistent: front -> left
        if p_rel == "front" and c_rel == "left":
            return True
        # Inconsistent: an object jumping to the right contrary to visual drift
        if (p_rel in ("front", "left") and c_rel == "right") or (p_rel == "left" and c_rel == "front"):
            return False
        # Direct inversion left -> right is inconsistent under right turn
        if p_rel == "left" and c_rel == "right":
            return False
        return True

    # Case 3: Agent rotated left (TURN_LEFT)
    # The optical field drifts rightward. Objects in front move to the right egocentrically.
    if action == Action.TURN_LEFT.value or action == "TURN_LEFT":
        # Consistent: front -> right
        if p_rel == "front" and c_rel == "right":
            return True
        # Inconsistent: an object jumping to the left contrary to visual drift
        if (p_rel in ("front", "right") and c_rel == "left") or (p_rel == "right" and c_rel == "front"):
            return False
        # Direct inversion right -> left is inconsistent under left turn
        if p_rel == "right" and c_rel == "left":
            return False
        return True

    # Case 4: Linear translation (FORWARD / BACKWARD)
    # Pure linear motions without angular change cannot suddenly swap lateral left/right orientation
    if action in (Action.FORWARD.value, Action.BACKWARD.value, "FORWARD", "BACKWARD"):
        if (p_rel == "left" and c_rel == "right") or (p_rel == "right" and c_rel == "left"):
            return False
        return True

    return True

class SpatialConsistencyValidator:
    """
    Validates qualitative egocentric spatial transitions across frames
    based on Freksa's qualitative spatial reasoning (Freksa 1992).
    """
    def __init__(self, penalty_rate: float = 0.3, min_penalty: float = 0.1):
        self.penalty_rate = penalty_rate
        self.min_penalty = min_penalty

    def is_consistent(self, prev_rel: SpatialRelation, curr_rel: SpatialRelation, action: str) -> bool:
        return is_relation_consistent(prev_rel, curr_rel, action)

    def count_inconsistencies(
        self,
        prev_state: Optional[SemanticState],
        curr_state: SemanticState,
        action: Optional[str]
    ) -> int:
        """
        Counts the number of relational inconsistencies between prev_state and curr_state
        given the executed qualitative action.
        Evaluates one canonical relation pair per object pair to avoid double-counting symmetric inversions.
        """
        if prev_state is None or action is None:
            return 0

        # Index previous relations by (subject, target)
        prev_map = {(r.subject, r.target): r for r in prev_state.relations}
        inconsistency_count = 0
        evaluated_pairs = set()

        for curr_rel in curr_state.relations:
            pair_key = (curr_rel.subject, curr_rel.target)
            canonical_pair = frozenset([curr_rel.subject, curr_rel.target])

            if canonical_pair in evaluated_pairs:
                continue

            if pair_key in prev_map:
                prev_rel = prev_map[pair_key]
                if not is_relation_consistent(prev_rel, curr_rel, action):
                    inconsistency_count += 1
                    evaluated_pairs.add(canonical_pair)

        return inconsistency_count

    def calculate_penalty(self, inconsistencies: int) -> float:
        """
        Computes kappa in (0, 1.0]: penalty scaling factor for emission likelihood.
        kappa = max(min_penalty, 1.0 - penalty_rate * inconsistencies)
        """
        if inconsistencies <= 0:
            return 1.0
        return max(self.min_penalty, 1.0 - (self.penalty_rate * inconsistencies))
