"""Post-hoc Ground Truth Oracle replay and perception/topology accuracy evaluation."""

from typing import Any, Dict, List, Optional, Set, Tuple
import math

from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter, GraphSimilarityMetric
from agent_state import GraphTracker
from controllers import ActiveExplorationController


_KNOWN_PREDICATES: Tuple[str, ...] = (
    "on-bottom",
    "on-top",
    "front",
    "back",
    "left",
    "right",
    "near",
    "far",
    "over",
    "under",
)


def parse_relation_string(rel_str: str) -> Optional[SpatialRelation]:
    """Parses serialized 'SUBJECT_predicate_TARGET' handling underscores in object IDs."""
    for pred in _KNOWN_PREDICATES:
        token = f"_{pred}_"
        idx = rel_str.find(token)
        if idx > 0:
            subj = rel_str[:idx]
            tgt = rel_str[idx + len(token):]
            if subj and tgt:
                return SpatialRelation(subj, pred, tgt)
    return None


def state_from_telemetry_dict(payload: Optional[Dict[str, Any]]) -> SemanticState:
    """Reconstructs a SemanticState from a serialized telemetry sub-dictionary."""
    if not payload:
        return SemanticState(visible_objects=set(), relations=set())
    objs = set(payload.get("visible_objects", []))
    rels: Set[SpatialRelation] = set()
    for r_str in payload.get("relations", []):
        parsed = parse_relation_string(r_str)
        if parsed is not None:
            rels.add(parsed)
    return SemanticState(visible_objects=objs, relations=rels)


def _compute_prf(pred_set: Set[Any], gt_set: Set[Any]) -> Tuple[float, float, float]:
    """Returns (precision, recall, f1) between two sets."""
    if not pred_set and not gt_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gt_set:
        return 0.0, 0.0, 0.0
    inter = len(pred_set.intersection(gt_set))
    prec = inter / len(pred_set)
    rec = inter / len(gt_set)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_perception_vs_gt(
    telemetry: List[Dict[str, Any]],
    stages: Tuple[str, ...] = ("raw_vlm", "filtered_vlm", "inferred_vlm"),
) -> Dict[str, Dict[str, Any]]:
    """Evaluates each perception stage against `gt_semantic` across all telemetry ticks."""
    results: Dict[str, Dict[str, Any]] = {}

    for stage in stages:
        jaccard_series: List[float] = []
        obj_p, obj_r, obj_f1 = [], [], []
        rel_p, rel_r, rel_f1 = [], [], []

        for tick in telemetry:
            gt_state = state_from_telemetry_dict(tick.get("gt_semantic"))
            pred_state = state_from_telemetry_dict(tick.get(stage))
            jaccard_series.append(GraphSimilarityMetric.jaccard(pred_state, gt_state))

            op, or_, of = _compute_prf(pred_state.visible_objects, gt_state.visible_objects)
            rp, rr, rf = _compute_prf(pred_state.relations, gt_state.relations)
            obj_p.append(op)
            obj_r.append(or_)
            obj_f1.append(of)
            rel_p.append(rp)
            rel_r.append(rr)
            rel_f1.append(rf)

        n = max(len(telemetry), 1)
        results[stage] = {
            "mean_jaccard_vs_gt": sum(jaccard_series) / n,
            "jaccard_series_vs_gt": jaccard_series,
            "object_precision": sum(obj_p) / n,
            "object_recall": sum(obj_r) / n,
            "object_f1": sum(obj_f1) / n,
            "relation_precision": sum(rel_p) / n,
            "relation_recall": sum(rel_r) / n,
            "relation_f1": sum(rel_f1) / n,
        }

    return results


def _wrap_angle_deg(a: float, b: float) -> float:
    """Returns smallest unsigned angular difference in degrees [0, 180]."""
    diff = abs(a - b) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def _max_known_belief(belief: Dict[Any, float]) -> float:
    known_probs = [float(v) for k, v in belief.items() if str(k) != "-1" and k != -1]
    return max(known_probs) if known_probs else 0.0


def run_gt_oracle_replay(
    telemetry: List[Dict[str, Any]],
    new_node_prior: float = 0.1,
    stay_prob: float = 0.6,
    move_prob: float = 0.4,
    loop_closure_threshold: float = 0.70,
    enable_gating: bool = True,
) -> Dict[str, Any]:
    """Replays gt_semantic and actions along the exact recorded path through the Bayes/Graph pipeline."""
    oracle_filter = TopologicalBayesFilter(
        new_node_prior=new_node_prior,
        stay_prob=stay_prob,
        move_prob=move_prob,
        enable_gating=enable_gating,
    )
    oracle_tracker = GraphTracker(consensus_threshold=0.30, consolidate_turns=False)
    oracle_tracker.loop_closure_threshold = loop_closure_threshold

    prev_gt: Optional[SemanticState] = None
    oracle_entropy: List[float] = []
    oracle_max_conf: List[float] = []
    oracle_curr_nodes: List[Optional[int]] = []
    oracle_node_counts: List[int] = []

    actual_entropy: List[float] = []
    actual_max_conf: List[float] = []
    actual_curr_nodes: List[Optional[int]] = []

    # Physical GT poses stored at node spawn time for both Oracle and Actual runs
    actual_spawn_poses: Dict[int, Tuple[float, float, float]] = {}
    oracle_spawn_poses: Dict[int, Tuple[float, float, float]] = {}
    actual_loop_closures: List[Dict[str, Any]] = []
    oracle_loop_closures: List[Dict[str, Any]] = []

    prev_actual_seen: Set[int] = set()
    prev_oracle_seen: Set[int] = set()
    prev_actual_curr: Optional[int] = None
    prev_oracle_curr: Optional[int] = None

    for idx, tick in enumerate(telemetry):
        gt_pose = tick.get("ground_truth", {})
        pos = gt_pose.get("position", [0.0, 0.0, 0.0])
        yaw = float(gt_pose.get("yaw", 0.0))
        px, py = float(pos[0]), float(pos[1])

        action = tick.get("action", "STAY")
        gt_state = state_from_telemetry_dict(tick.get("gt_semantic"))

        if gt_state.visible_objects:
            oracle_filter.predict(list(oracle_tracker.edges), executed_action=action)
            prob = oracle_filter.update(
                gt_state,
                oracle_tracker.node_states,
                previous_observation=prev_gt,
                executed_action=action,
            )
            prev_gt = gt_state
            oracle_tracker.update_state(prob, gt_state, action=action)
            oracle_filter.sync_nodes(oracle_tracker.node_states)
            o_bel = dict(oracle_filter.belief)
        else:
            o_bel = dict(oracle_filter.belief)

        o_ent = ActiveExplorationController.compute_shannon_entropy(o_bel)
        o_conf = _max_known_belief(o_bel)
        o_curr = oracle_tracker.current_node_id

        oracle_entropy.append(o_ent)
        oracle_max_conf.append(o_conf)
        oracle_curr_nodes.append(o_curr)
        oracle_node_counts.append(len(oracle_tracker.node_states))

        # Record Oracle spawn poses and confirmed loop-closure re-entries
        for nid in oracle_tracker.node_states:
            if nid not in prev_oracle_seen:
                oracle_spawn_poses[nid] = (px, py, yaw)
                prev_oracle_seen.add(nid)
        if o_curr is not None and o_curr in prev_oracle_seen and prev_oracle_curr is not None and o_curr != prev_oracle_curr:
            if o_curr < max(prev_oracle_seen) and o_bel.get(o_curr, 0.0) >= loop_closure_threshold:
                sx, sy, syaw = oracle_spawn_poses[o_curr]
                oracle_loop_closures.append({
                    "tick": idx,
                    "node_id": o_curr,
                    "belief": round(float(o_bel.get(o_curr, 0.0)), 4),
                    "dist_m": round(math.hypot(px - sx, py - sy), 3),
                    "yaw_diff_deg": round(_wrap_angle_deg(yaw, syaw), 2),
                })
        prev_oracle_curr = o_curr

        # Extract Actual run telemetry & geometric LC audit
        a_bel = tick.get("belief_distribution", {})
        a_ent = float(tick.get("belief_entropy", 0.0))
        a_conf = _max_known_belief(a_bel)
        a_curr = tick.get("current_node_id")

        actual_entropy.append(a_ent)
        actual_max_conf.append(a_conf)
        actual_curr_nodes.append(a_curr)

        a_known = {int(k) for k in a_bel if str(k) != "-1"}
        newly_spawned = a_known - prev_actual_seen
        for nid in newly_spawned:
            actual_spawn_poses[nid] = (px, py, yaw)
        if (
            a_curr is not None
            and int(a_curr) in prev_actual_seen
            and int(a_curr) not in newly_spawned
            and prev_actual_curr is not None
            and int(a_curr) != int(prev_actual_curr)
        ):
            a_prob = float(a_bel.get(str(a_curr), a_bel.get(a_curr, 0.0)))
            if a_prob >= loop_closure_threshold and int(a_curr) in actual_spawn_poses:
                sx, sy, syaw = actual_spawn_poses[int(a_curr)]
                actual_loop_closures.append({
                    "tick": idx,
                    "node_id": int(a_curr),
                    "belief": round(a_prob, 4),
                    "dist_m": round(math.hypot(px - sx, py - sy), 3),
                    "yaw_diff_deg": round(_wrap_angle_deg(yaw, syaw), 2),
                })
        prev_actual_seen.update(newly_spawned)
        prev_actual_curr = a_curr

    oracle_graph = oracle_tracker.get_graph_data()
    return {
        "oracle_graph": oracle_graph,
        "oracle_num_nodes": len(oracle_graph.get("nodes", [])),
        "oracle_num_edges": len(oracle_graph.get("edges", [])),
        "oracle_entropy_series": oracle_entropy,
        "oracle_confidence_series": oracle_max_conf,
        "oracle_curr_nodes": oracle_curr_nodes,
        "oracle_node_counts": oracle_node_counts,
        "oracle_loop_closures": oracle_loop_closures,
        "actual_entropy_series": actual_entropy,
        "actual_confidence_series": actual_max_conf,
        "actual_curr_nodes": actual_curr_nodes,
        "actual_loop_closures": actual_loop_closures,
    }
