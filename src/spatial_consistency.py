# src/spatial_consistency.py
from typing import Iterable, Optional, Set, Tuple, Union
from core_types import SemanticState, SpatialRelation, ContinuousMotion
from action_model import Action
from qsr_ontology import EXTENDED_RELATION_DOMAINS as _DOMAIN_MAP


_VERTICAL_TOP = {"on-top", "over"}
_VERTICAL_BOT = {"on-bottom", "under"}


def _is_single_action_consistent(p_rel: str, c_rel: str, action: str) -> bool:
    """Discrete Freksa consistency rule for a single atomic 6-DOF primitive."""
    if p_rel == c_rel:
        return True

    v_flip = (p_rel in _VERTICAL_TOP and c_rel in _VERTICAL_BOT) or (
        p_rel in _VERTICAL_BOT and c_rel in _VERTICAL_TOP
    )
    h_flip = (p_rel == "left" and c_rel == "right") or (p_rel == "right" and c_rel == "left")
    d_flip = (p_rel == "front" and c_rel == "back") or (p_rel == "back" and c_rel == "front")

    if action in (Action.STAY.value, "STAY"):
        return not (h_flip or d_flip or v_flip)

    if action in (Action.TURN_RIGHT.value, Action.STRAFE_RIGHT.value, "TURN_RIGHT", "STRAFE_RIGHT"):
        # Camera turns right (-yaw CW) or sways right (+dy): stationary field drifts LEFT
        if p_rel == "front" and c_rel == "left":
            return True
        if (p_rel in ("front", "left") and c_rel == "right") or (p_rel == "left" and c_rel == "front"):
            return False
        return not (h_flip or v_flip)

    if action in (Action.TURN_LEFT.value, Action.STRAFE_LEFT.value, "TURN_LEFT", "STRAFE_LEFT"):
        # Camera turns left (+yaw CCW) or sways left (-dy): stationary field drifts RIGHT
        if p_rel == "front" and c_rel == "right":
            return True
        if (p_rel in ("front", "right") and c_rel == "left") or (p_rel == "right" and c_rel == "front"):
            return False
        return not (h_flip or v_flip)

    if action in (Action.FORWARD.value, Action.BACKWARD.value, "FORWARD", "BACKWARD"):
        return not (h_flip or v_flip)

    if action in (Action.TILT_UP.value, Action.CLIMB.value, "TILT_UP", "CLIMB"):
        if p_rel in _VERTICAL_BOT and c_rel in _VERTICAL_TOP:
            return False
        if p_rel == "front" and c_rel in _VERTICAL_TOP:
            return False
        return not h_flip

    if action in (Action.TILT_DOWN.value, Action.DESCEND.value, "TILT_DOWN", "DESCEND"):
        if p_rel in _VERTICAL_TOP and c_rel in _VERTICAL_BOT:
            return False
        if p_rel == "front" and c_rel in _VERTICAL_BOT:
            return False
        return not h_flip

    if action in (Action.ROLL_CW.value, Action.ROLL_CCW.value, "ROLL_CW", "ROLL_CCW"):
        return not d_flip

    return True


def is_relation_consistent(
    prev_rel: SpatialRelation,
    curr_rel: SpatialRelation,
    action: Union[str, Iterable[str]],
) -> bool:
    """
    Pure qualitative algebraic function based on Freksa (1992) egocentric orientation calculus.
    Supports either a single symbolic action string OR a collection of active 6-DOF primitives.
    """
    if prev_rel.relation == curr_rel.relation:
        return True

    if isinstance(action, str):
        return _is_single_action_consistent(prev_rel.relation, curr_rel.relation, action)

    actions_list = list(action)
    if not actions_list:
        return _is_single_action_consistent(prev_rel.relation, curr_rel.relation, Action.STAY.value)

    p_rel, c_rel = prev_rel.relation, curr_rel.relation
    horiz_set = {"left", "right", "front", "back"}
    vert_set = _VERTICAL_TOP | _VERTICAL_BOT

    if p_rel in horiz_set and c_rel in horiz_set and (
        p_rel in ("left", "right") or c_rel in ("left", "right")
    ):
        horiz_acts = [a for a in actions_list if a in (
            "TURN_LEFT", "TURN_RIGHT", "STRAFE_LEFT", "STRAFE_RIGHT", "ROLL_CW", "ROLL_CCW"
        )]
        target_acts = horiz_acts if horiz_acts else actions_list
        return any(_is_single_action_consistent(p_rel, c_rel, a) for a in target_acts)

    if p_rel in vert_set or c_rel in vert_set:
        vert_acts = [a for a in actions_list if a in (
            "TILT_UP", "TILT_DOWN", "CLIMB", "DESCEND", "ROLL_CW", "ROLL_CCW"
        )]
        target_acts = vert_acts if vert_acts else actions_list
        return any(_is_single_action_consistent(p_rel, c_rel, a) for a in target_acts)

    return any(_is_single_action_consistent(p_rel, c_rel, a) for a in actions_list)


def _continuous_transition_violation(
    p_rel: str,
    c_rel: str,
    phi_h: float,
    phi_v: float,
    phi_d: float,
    sig_h: float,
    sig_v: float,
    sig_d: float,
) -> float:
    """
    Computes continuous violation intensity in [0.0, 1.0] for (p_rel -> c_rel)
    given continuous 6-DOF spherical visual flows and proprioceptive uncertainty.
    Convention: phi_h > 0 means objects drift RIGHT (from +dyaw TURN_LEFT or -dy STRAFE_LEFT).
    """
    if p_rel == c_rel:
        return 0.0

    # 1. Horizontal optical flow check (left = -1, front/back = 0, right = +1)
    h_map = {"left": -1, "front": 0, "back": 0, "right": 1}
    if p_rel in h_map and c_rel in h_map and (p_rel in ("left", "right") or c_rel in ("left", "right")):
        delta_obs = h_map[c_rel] - h_map[p_rel]
        if delta_obs != 0:
            unc_weight = 1.0 / (1.0 + sig_h / 6.0)
            if abs(delta_obs) == 2:
                # Direct left <-> right inversion requires significant rotation (> 15 deg) or crossing
                # Note: for two objects at different depths, rotating camera by > 15 deg can legitimately swap relative projection!
                aligned = abs(phi_h) > 15.0 or abs(phi_d) > 0.35
                return 0.0 if aligned else 1.0 * unc_weight

            eff_threshold = 1.5 + sig_h
            if abs(phi_h) <= eff_threshold:
                if abs(phi_d) > (0.08 + sig_d):
                    return 0.0
                return 0.85 * unc_weight
            if (delta_obs * phi_h) < 0.0:
                snr = min(1.0, (abs(phi_h) - 1.5) / (4.0 + sig_h))
                return max(0.2, snr) * unc_weight
            return 0.0

    # 2. Vertical optical flow check (bottom = -1, neutral = 0, top = +1)
    v_map = {"on-bottom": -1, "under": -1, "front": 0, "back": 0, "over": 1, "on-top": 1}
    if (p_rel in _VERTICAL_TOP | _VERTICAL_BOT) or (c_rel in _VERTICAL_TOP | _VERTICAL_BOT):
        if p_rel in v_map and c_rel in v_map:
            delta_v = v_map[c_rel] - v_map[p_rel]
            if delta_v != 0:
                unc_weight_v = 1.0 / (1.0 + sig_v / 6.0)
                if abs(delta_v) == 2:
                    aligned = (delta_v * phi_v) > 0.0 and abs(phi_v) > 25.0
                    return 0.0 if aligned else 1.0 * unc_weight_v
                eff_v = 1.5 + sig_v
                if abs(phi_v) <= eff_v:
                    return 0.85 * unc_weight_v
                if (delta_v * phi_v) < 0.0:
                    snr = min(1.0, (abs(phi_v) - 1.5) / (4.0 + sig_v))
                    return max(0.2, snr) * unc_weight_v
                return 0.0

    # 3. Depth reversal check (front <-> back without forward/backward displacement or rotation)
    if (p_rel == "front" and c_rel == "back") or (p_rel == "back" and c_rel == "front"):
        # During rotation around Z, relative projection along fwd (local_y) can swap smoothly whenever objects are laterally offset
        depth_justified = abs(phi_d) >= (0.25 + sig_d) or abs(phi_h) >= (8.0 + sig_h)
        if depth_justified:
            return 0.0
        unc_weight_d = 1.0 / (1.0 + max(sig_d / 0.25, sig_h / 10.0))
        return 0.9 * unc_weight_d

    return 0.0


class SpatialConsistencyValidator:
    """
    Validates qualitative egocentric spatial transitions across frames per orthogonal domain
    based on Freksa's qualitative spatial reasoning (Freksa 1992).
    """

    def __init__(self, penalty_rate: float = 0.3, min_penalty: float = 0.1):
        self.penalty_rate = penalty_rate
        self.min_penalty = min_penalty

    def is_consistent(
        self,
        prev_rel: SpatialRelation,
        curr_rel: SpatialRelation,
        action: Union[str, Iterable[str]],
    ) -> bool:
        return is_relation_consistent(prev_rel, curr_rel, action)

    def count_inconsistencies(
        self,
        prev_state: Optional[SemanticState],
        curr_state: SemanticState,
        action: Optional[Union[str, Iterable[str]]] = None,
        continuous_motion: Optional[ContinuousMotion] = None,
    ) -> float:
        """
        Evaluates kinematic inconsistency score between prev_state and curr_state independently
        within each orthogonal domain (horizontal, depth, vertical), avoiding cross-domain masking.
        """
        if prev_state is None or (action is None and continuous_motion is None):
            return 0

        prev_by_pair: dict = {}
        for r in prev_state.relations:
            pair_key = (r.subject, r.target)
            entry = prev_by_pair.setdefault(pair_key, {"rels": set(), "by_dom": {}})
            entry["rels"].add(r.relation)
            dom = _DOMAIN_MAP.get(r.relation, "other")
            entry["by_dom"][dom] = r

        inconsistency_score = 0.0
        evaluated_pair_domains: Set[Tuple[frozenset, str]] = set()

        if continuous_motion is not None:
            phi_h, phi_v, phi_d = continuous_motion.spherical_visual_flows()
            sig_h, sig_v, sig_d = continuous_motion.flow_uncertainties()

        for curr_rel in curr_state.relations:
            pair_key = (curr_rel.subject, curr_rel.target)
            curr_dom = _DOMAIN_MAP.get(curr_rel.relation, "other")
            if curr_dom in ("proximity", "other"):
                continue

            canonical_key = (frozenset([curr_rel.subject, curr_rel.target]), curr_dom)
            if canonical_key in evaluated_pair_domains or pair_key not in prev_by_pair:
                continue

            prev_entry = prev_by_pair[pair_key]
            if curr_rel.relation in prev_entry["rels"]:
                continue

            if curr_dom in prev_entry["by_dom"]:
                prev_rel = prev_entry["by_dom"][curr_dom]
            elif len(prev_entry["by_dom"]) == 1:
                only_dom, only_rel = next(iter(prev_entry["by_dom"].items()))
                # Allow synthetic single-relation quadrant transitions ONLY across compatible directional domains
                compatible_quadrant = (
                    (only_dom == "depth" and curr_dom == "horizontal")
                    or (only_dom == "depth" and curr_dom == "vertical")
                )
                if compatible_quadrant and only_rel.relation not in {r.relation for r in curr_state.relations if (r.subject, r.target) == pair_key}:
                    prev_rel = only_rel
                else:
                    continue
            else:
                continue

            if continuous_motion is not None:
                viol = _continuous_transition_violation(
                    prev_rel.relation,
                    curr_rel.relation,
                    phi_h, phi_v, phi_d,
                    sig_h, sig_v, sig_d,
                )
                if viol > 0.0:
                    inconsistency_score += viol
                    evaluated_pair_domains.add(canonical_key)
            elif action is not None:
                if not is_relation_consistent(prev_rel, curr_rel, action):
                    inconsistency_score += 1.0
                    evaluated_pair_domains.add(canonical_key)

        return int(inconsistency_score) if continuous_motion is None else float(inconsistency_score)

    def calculate_penalty(self, inconsistencies: float) -> float:
        """
        Computes kappa in [min_penalty, 1.0]: tempering exponent for Bayesian likelihood gating.
        kappa = max(min_penalty, 1.0 - penalty_rate * inconsistencies)
        """
        if inconsistencies <= 0:
            return 1.0
        return max(self.min_penalty, 1.0 - (self.penalty_rate * float(inconsistencies)))
