"""Post-hoc Ground Truth Oracle replay, CHAIR_i FP rate, Loop Closure Precision/Recall, and SPL evaluation."""

from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple
import math

from core_types import SemanticState, SpatialRelation, ContinuousMotion
from qsr_ontology import KNOWN_PREDICATES as _KNOWN_PREDICATES
from topological_filter import TopologicalBayesFilter, GraphSimilarityMetric
from agent_state import GraphTracker
from controllers import ActiveExplorationController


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
    recalled = set(payload.get("recalled_objects", []))
    rels: Set[SpatialRelation] = set()
    for r_str in payload.get("relations", []):
        parsed = parse_relation_string(r_str)
        if parsed is not None:
            rels.add(parsed)
    return SemanticState(visible_objects=objs, relations=rels, recalled_objects=recalled)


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
    stages: Tuple[str, ...] = ("raw_vlm", "sanitized_vlm", "filtered_vlm", "inferred_vlm"),
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates each perception stage against `gt_semantic` across all telemetry ticks,
    including CHAIR_i instance-level hallucination FP rate (Rohrbach et al., EMNLP 2018).
    """
    results: Dict[str, Dict[str, Any]] = {}

    for stage in stages:
        jaccard_series: List[float] = []
        obj_p, obj_r, obj_f1 = [], [], []
        rel_p, rel_r, rel_f1 = [], [], []
        total_pred_objs = 0
        total_fp_objs = 0

        for tick in telemetry:
            if stage not in tick:
                continue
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

            total_pred_objs += len(pred_state.visible_objects)
            total_fp_objs += len(pred_state.visible_objects - gt_state.visible_objects)

        n = max(len(jaccard_series), 1)
        chair_i = (total_fp_objs / total_pred_objs * 100.0) if total_pred_objs > 0 else 0.0
        results[stage] = {
            "mean_jaccard_vs_gt": sum(jaccard_series) / n,
            "jaccard_series_vs_gt": jaccard_series,
            "object_precision": sum(obj_p) / n,
            "object_recall": sum(obj_r) / n,
            "object_f1": sum(obj_f1) / n,
            "relation_precision": sum(rel_p) / n,
            "relation_recall": sum(rel_r) / n,
            "relation_f1": sum(rel_f1) / n,
            "chair_i_fp_rate_pct": float(chair_i),
        }

    return results


def _wrap_angle_deg(a: float, b: float) -> float:
    """Returns smallest unsigned angular difference in degrees [0, 180]."""
    diff = abs(a - b) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def _max_known_belief(belief: Dict[Any, float]) -> float:
    known_probs = [float(v) for k, v in belief.items() if str(k) != "-1" and k != -1]
    return max(known_probs) if known_probs else 0.0


def evaluate_symbolic_navigation_spl(
    graph_data: Dict[str, Any],
    max_queries: int = 60,
) -> Dict[str, float]:
    """
    Computes downstream symbolic navigation Success Rate (SR) and SPL (Anderson et al., 2018)
    over the reconstructed directed View-Graph: samples (start_node, target_object) queries
    uniformly across ALL nodes (testing both forward exploration and backward return paths),
    running BFS on directed action-typed edges vs undirected shortest path.
    A 1-way fragmented chain without loop closures cannot return to earlier objects (SR/SPL ~ 50%).
    """
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    if len(nodes) < 2:
        return {"sr": 0.0, "spl": 0.0, "num_queries": 0}

    dir_adj: Dict[int, Set[int]] = {int(n["id"]): set() for n in nodes}
    undir_adj: Dict[int, Set[int]] = {int(n["id"]): set() for n in nodes}
    obj_to_nodes: Dict[str, Set[int]] = {}
    for n in nodes:
        nid = int(n["id"])
        for o in n.get("objects", []):
            obj_to_nodes.setdefault(o, set()).add(nid)
    for e in edges:
        u, v = int(e["from"]), int(e["to"])
        if u in dir_adj and v in dir_adj and u != v:
            dir_adj[u].add(v)
            undir_adj[u].add(v)
            undir_adj[v].add(u)

    def _bfs_dist(adj: Dict[int, Set[int]], start: int, goals: Set[int]) -> Optional[int]:
        if start in goals:
            return 0
        q = deque([(start, 0)])
        vis = {start}
        while q:
            u, d = q.popleft()
            for nxt in adj.get(u, ()):
                if nxt in goals:
                    return d + 1
                if nxt not in vis:
                    vis.add(nxt)
                    q.append((nxt, d + 1))
        return None

    node_ids = sorted(dir_adj.keys())
    objects = sorted(obj_to_nodes.keys())
    if not objects:
        return {"sr": 0.0, "spl": 0.0, "num_queries": 0}

    # Build balanced candidate pool across ALL start nodes (early, middle, late)
    all_candidates: List[Tuple[int, str, int]] = []
    for start in node_ids:
        for obj in objects:
            goals = obj_to_nodes[obj]
            if start in goals:
                continue
            opt = _bfs_dist(undir_adj, start, goals)
            if opt is not None and opt > 0:
                all_candidates.append((start, obj, opt))

    if not all_candidates:
        return {"sr": 0.0, "spl": 0.0, "num_queries": 0}

    if len(all_candidates) > max_queries:
        step = len(all_candidates) / float(max_queries)
        selected = [all_candidates[int(i * step)] for i in range(max_queries)]
    else:
        selected = all_candidates

    successes = 0
    spl_sum = 0.0
    for start, obj, opt in selected:
        actual = _bfs_dist(dir_adj, start, obj_to_nodes[obj])
        if actual is not None and actual > 0:
            successes += 1
            spl_sum += float(opt) / float(max(opt, actual))

    queries = len(selected)
    return {
        "sr": float(successes / queries),
        "spl": float(spl_sum / queries),
        "num_queries": queries,
    }


def run_gt_oracle_replay(
    telemetry: List[Dict[str, Any]],
    new_node_prior: float = 0.1,
    stay_prob: float = 0.6,
    move_prob: float = 0.4,
    loop_closure_threshold: float = 0.70,
    enable_gating: bool = True,
    lc_dist_tol_m: float = 3.5,
    lc_yaw_tol_deg: float = 55.0,
    revisit_min_gap_ticks: int = 25,
) -> Dict[str, Any]:
    """
    Replays gt_semantic and actions along the exact recorded path through the Bayes/Graph pipeline,
    and audits actual loop closures geometrically (Precision, Recall, Viewpoint Granularity Ratio).
    """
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

    actual_spawn_poses: Dict[int, Tuple[float, float, float]] = {}
    actual_spawn_ticks: Dict[int, int] = {}
    oracle_spawn_poses: Dict[int, Tuple[float, float, float]] = {}
    actual_loop_closures: List[Dict[str, Any]] = []
    oracle_loop_closures: List[Dict[str, Any]] = []

    revisit_opportunity_ticks = 0
    revisit_recalled_ticks = 0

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
        mm_raw = tick.get("measured_motion")
        cont_m = None
        if mm_raw and tick.get("motion_mode", "discrete") == "continuous":
            cont_m = ContinuousMotion(
                dx=float(mm_raw.get("dx", 0.0)),
                dy=float(mm_raw.get("dy", 0.0)),
                dz=float(mm_raw.get("dz", 0.0)),
                droll=float(mm_raw.get("droll", 0.0)),
                dpitch=float(mm_raw.get("dpitch", 0.0)),
                dyaw=float(mm_raw.get("dyaw", 0.0)),
                std=tuple(float(x) for x in mm_raw.get("std", (0.0,) * 6)),
            )
        gt_state = state_from_telemetry_dict(tick.get("gt_semantic"))

        if gt_state.visible_objects:
            oracle_prev_node = oracle_tracker.current_node_id
            oracle_prev_cnt = len(oracle_tracker.node_states)
            oracle_filter.predict(list(oracle_tracker.edges), executed_action=action, continuous_motion=cont_m)
            prob = oracle_filter.update(
                gt_state,
                oracle_tracker.node_states,
                previous_observation=prev_gt,
                executed_action=action,
                continuous_motion=cont_m,
            )
            prev_gt = gt_state
            oracle_tracker.update_state(prob, gt_state, action=action)
            oracle_new_node = oracle_tracker.current_node_id
            if cont_m is not None and oracle_prev_node is not None and oracle_new_node is not None and oracle_prev_node != oracle_new_node:
                if len(oracle_tracker.node_states) > oracle_prev_cnt:
                    oracle_filter.record_edge_transition(oracle_prev_node, oracle_new_node, cont_m)
                elif prob.get(oracle_new_node, 0.0) >= loop_closure_threshold:
                    oracle_filter.calibrate_drift(oracle_prev_node, oracle_new_node, cont_m)
                    oracle_filter.record_edge_transition(oracle_prev_node, oracle_new_node, cont_m)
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

        for nid in oracle_tracker.node_states:
            if nid not in prev_oracle_seen:
                oracle_spawn_poses[nid] = (px, py, yaw)
                prev_oracle_seen.add(nid)
        if o_curr is not None and o_curr in prev_oracle_seen and prev_oracle_curr is not None and o_curr != prev_oracle_curr:
            if o_curr < max(prev_oracle_seen) and o_bel.get(o_curr, 0.0) >= loop_closure_threshold:
                sx, sy, syaw = oracle_spawn_poses[o_curr]
                dist_m = math.hypot(px - sx, py - sy)
                yaw_d = _wrap_angle_deg(yaw, syaw)
                oracle_loop_closures.append({
                    "tick": idx,
                    "node_id": o_curr,
                    "belief": round(float(o_bel.get(o_curr, 0.0)), 4),
                    "dist_m": round(dist_m, 3),
                    "yaw_diff_deg": round(yaw_d, 2),
                    "is_geometrically_valid": bool(dist_m <= lc_dist_tol_m and yaw_d <= lc_yaw_tol_deg),
                })
        prev_oracle_curr = o_curr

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
            actual_spawn_ticks[nid] = idx

        # Geometric Loop Closure Recall audit:
        # Check if the robot physically returned near any historical viewpoint spawned >= revisit_min_gap_ticks ago.
        matching_historical = [
            nid for nid, (sx, sy, syaw) in actual_spawn_poses.items()
            if (idx - actual_spawn_ticks.get(nid, idx)) >= revisit_min_gap_ticks
            and math.hypot(px - sx, py - sy) <= lc_dist_tol_m
            and _wrap_angle_deg(yaw, syaw) <= lc_yaw_tol_deg
        ]
        if matching_historical:
            revisit_opportunity_ticks += 1
            if a_curr is not None and int(a_curr) in matching_historical:
                revisit_recalled_ticks += 1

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
                dist_m = math.hypot(px - sx, py - sy)
                yaw_d = _wrap_angle_deg(yaw, syaw)
                actual_loop_closures.append({
                    "tick": idx,
                    "node_id": int(a_curr),
                    "belief": round(a_prob, 4),
                    "dist_m": round(dist_m, 3),
                    "yaw_diff_deg": round(yaw_d, 2),
                    "is_geometrically_valid": bool(dist_m <= lc_dist_tol_m and yaw_d <= lc_yaw_tol_deg),
                })
        prev_actual_seen.update(newly_spawned)
        prev_actual_curr = a_curr

    oracle_graph = oracle_tracker.get_graph_data()
    valid_actual_lcs = [lc for lc in actual_loop_closures if lc["is_geometrically_valid"]]
    lc_precision_pct = (len(valid_actual_lcs) / len(actual_loop_closures) * 100.0) if actual_loop_closures else 100.0
    lc_recall_pct = (revisit_recalled_ticks / revisit_opportunity_ticks * 100.0) if revisit_opportunity_ticks > 0 else 0.0
    actual_final_nodes = len(prev_actual_seen)
    oracle_final_nodes = len(oracle_graph.get("nodes", []))
    viewpoint_granularity_ratio = (actual_final_nodes / oracle_final_nodes) if oracle_final_nodes > 0 else 1.0

    return {
        "oracle_graph": oracle_graph,
        "oracle_num_nodes": oracle_final_nodes,
        "oracle_num_edges": len(oracle_graph.get("edges", [])),
        "viewpoint_granularity_ratio": round(float(viewpoint_granularity_ratio), 3),
        "loop_closure_precision_pct": round(float(lc_precision_pct), 2),
        "loop_closure_recall_pct": round(float(lc_recall_pct), 2),
        "revisit_opportunity_ticks": revisit_opportunity_ticks,
        "valid_loop_closures_count": len(valid_actual_lcs),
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
