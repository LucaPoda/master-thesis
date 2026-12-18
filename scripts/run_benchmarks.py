# scripts/run_benchmarks.py
"""
Phase 7 Comparative Benchmark & Level-1 Unit Isolation Runner.

Supports:
  --quick : 3 seeds (fast validation)
  --full  : 30 Monte Carlo seeds + Wilcoxon signed-rank statistical tests

Exports two structured JSON reports:
  - log/benchmarks/unit_isolation_results.json
  - log/benchmarks/pipeline_benchmark_results.json
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from core_types import AgentState, MovementCommand, PerceptionInput, SemanticState, SpatialRelation
from action_model import Action, discretize_command
from world_state import WorldState
from perception_system import VLMPerceptionSystem
from spatial_reasoner import GroundTruthSpatialReasoner
from qsr_sanitizer import IntraFrameQSRSanitizer
from temporal_filter import SemanticTemporalFilter
from relational_inference import RelationalInferenceEngine
from spatial_consistency import SpatialConsistencyValidator
from topological_filter import TopologicalBayesFilter, GraphSimilarityMetric
from agent_state import GraphTracker
from controllers import ActiveExplorationController
from gt_evaluation import evaluate_perception_vs_gt, evaluate_symbolic_navigation_spl, run_gt_oracle_replay
from nfr_registry import LAYER_NFR_SPECS, PIPELINE_NFR_SPECS, evaluate_nfr


# ==============================================================================
# Reusable Metric Computation Functions (verified by tests/test_benchmarks.py)
# ==============================================================================
def compute_semantic_jaccard(item_a: Dict[str, Any], item_b: Dict[str, Any]) -> float:
    """Computes Jaccard Similarity between two serialized semantic states."""
    objs_a = set(item_a.get("visible_objects", []))
    rels_a = set(item_a.get("relations", []))
    objs_b = set(item_b.get("visible_objects", []))
    rels_b = set(item_b.get("relations", []))

    set_a = objs_a.union(rels_a)
    set_b = objs_b.union(rels_b)

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))


def calculate_flickering_metrics(
    telemetry: List[Dict[str, Any]],
    state_key: str = "filtered_vlm",
) -> Tuple[List[float], float, float]:
    """Computes consecutive frame-to-frame Jaccard similarities and Flickering Rate (1 - mean J)."""
    if len(telemetry) < 2:
        return [], 1.0, 0.0
    jaccards = []
    for t in range(1, len(telemetry)):
        prev_state = telemetry[t - 1].get(state_key, {})
        curr_state = telemetry[t].get(state_key, {})
        jaccards.append(compute_semantic_jaccard(prev_state, curr_state))
    mean_jaccard = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0
    return jaccards, mean_jaccard, 1.0 - mean_jaccard


def calculate_permanence_recall(
    telemetry: List[Dict[str, Any]],
    believed_key: str = "filtered_vlm",
) -> Tuple[int, int, float]:
    """Calculates strictly in-flight Object Permanence Recall (% of VLM dropouts recovered)."""
    total_dropouts = 0
    recovered_dropouts = 0
    for step in telemetry:
        gt_objs = set(step.get("gt_semantic", {}).get("visible_objects", []))
        raw_objs = set(step.get("raw_vlm", {}).get("visible_objects", []))
        bel_objs = set(step.get(believed_key, {}).get("visible_objects", []))
        dropouts = gt_objs - raw_objs
        total_dropouts += len(dropouts)
        recovered_dropouts += len(dropouts.intersection(bel_objs))
    recall_pct = (recovered_dropouts / total_dropouts * 100.0) if total_dropouts > 0 else 100.0
    return total_dropouts, recovered_dropouts, float(recall_pct)


def calculate_dropout_survival_curve(
    telemetry: List[Dict[str, Any]],
    believed_key: str = "filtered_vlm",
    max_dropout_len: int = 6,
) -> Dict[int, float]:
    """Measures empirical in-flight survival rate S(k) for consecutive VLM dropouts k in [1..max_dropout_len]."""
    all_gt_objs = set()
    for s in telemetry:
        all_gt_objs.update(s.get("gt_semantic", {}).get("visible_objects", []))

    streak_reached: Dict[int, int] = {k: 0 for k in range(1, max_dropout_len + 1)}
    streak_survived: Dict[int, int] = {k: 0 for k in range(1, max_dropout_len + 1)}

    for obj in all_gt_objs:
        consecutive_drops = 0
        for step in telemetry:
            in_gt = obj in step.get("gt_semantic", {}).get("visible_objects", [])
            in_raw = obj in step.get("raw_vlm", {}).get("visible_objects", [])
            in_bel = obj in step.get(believed_key, {}).get("visible_objects", [])

            if in_gt and not in_raw:
                consecutive_drops += 1
                k = consecutive_drops
                if k <= max_dropout_len:
                    streak_reached[k] += 1
                    if in_bel:
                        streak_survived[k] += 1
            else:
                consecutive_drops = 0

    return {
        k: (float(streak_survived[k] / streak_reached[k] * 100.0) if streak_reached[k] > 0 else 0.0)
        for k in range(1, max_dropout_len + 1)
    }


def calculate_gating_metrics(telemetry: List[Dict[str, Any]]) -> Tuple[float, int, float]:
    total_steps = len(telemetry)
    inconsistencies = sum(float(s.get("inconsistencies_detected", 0.0)) for s in telemetry)
    gated_steps = sum(1 for s in telemetry if s.get("gated", False))
    gating_rate_pct = (gated_steps / total_steps * 100.0) if total_steps > 0 else 0.0
    return inconsistencies, gated_steps, float(gating_rate_pct)


def calculate_entropy_metrics(
    telemetry: List[Dict[str, Any]],
    threshold: float = 1.2,
) -> Tuple[List[float], float, Optional[int]]:
    entropies = [float(s.get("belief_entropy", 0.0)) for s in telemetry]
    mean_entropy = float(sum(entropies) / len(entropies)) if entropies else 0.0
    convergence_step = None
    for i in range(len(entropies)):
        window = entropies[i: i + 5]
        if window and all(h <= threshold for h in window):
            convergence_step = i
            break
    return entropies, mean_entropy, convergence_step


def calculate_over_segmentation(num_nodes: int, num_rooms: int) -> float:
    if num_rooms <= 0:
        return float(num_nodes)
    return float(num_nodes / num_rooms)


def extract_graph_topology(telemetry: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not telemetry:
        return {"num_nodes": 0, "num_edges": 0}
    last_frame = telemetry[-1]
    return {"num_nodes": last_frame.get("num_nodes", 0), "num_edges": last_frame.get("num_edges", 0)}


def _wilcoxon_p_value(x: List[float], y: List[float]) -> Optional[float]:
    """Computes paired two-sided Wilcoxon signed-rank p-value between two seed vectors."""
    if len(x) < 3 or len(x) != len(y):
        return None
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        _, p = wilcoxon(x, y, zero_method="wilcox")
        return round(float(p), 5)
    except Exception:
        return None


def _summarize_vector(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=float)
    q25, q75 = np.percentile(arr, [25, 75]) if len(arr) > 0 else (0.0, 0.0)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "iqr": round(float(q75 - q25), 4),
        "values": [round(float(v), 4) for v in vals],
    }


# ==============================================================================
# Level 1 — Unit Isolation Benchmarks (Exported to unit_isolation_results.json)
# ==============================================================================
def run_unit_isolation_benchmarks() -> Dict[str, Any]:
    """Executes analytical synthetic isolation benchmarks for every single layer & checks NFRs."""
    results: Dict[str, float] = {}

    # 1. VLM Heteroscedastic Dropout Monotonicity
    vlm = VLMPerceptionSystem({
        "fov_horizontal": 90.0,
        "vlm_simulation": {
            "preset": "nominal",
            "presets": {"nominal": {"object_drop_base": 0.06, "fov_edge_drop_gain": 0.18, "angular_area_decay": 0.008, "motion_blur_gain": 0.0012}},
        },
    })
    p_close = vlm.compute_object_drop_prob(dist=2.0, area=4.0, abs_angle_deg=2.0, visibility_frac=1.0, ang_speed_deg_s=0.0)
    p_far = vlm.compute_object_drop_prob(dist=12.0, area=0.5, abs_angle_deg=43.0, visibility_frac=0.5, ang_speed_deg_s=90.0)
    results["vlm_heteroscedastic_drop_monotonicity"] = round(p_far - p_close, 4)

    # 2 & 3. IntraFrameQSRSanitizer DAG & Opt-In Ontology Rejection
    san = IntraFrameQSRSanitizer(enforce_ontology=True)
    engine = RelationalInferenceEngine(enforce_ontology=True)
    illegal = {
        SpatialRelation("TABLE_1", "on-top", "ONTOP_2"),
        SpatialRelation("FLOOR_3", "over", "TABLE_1"),
        SpatialRelation("P1", "on-top", "B1"),
        SpatialRelation("O1", "over", "A1"),
    }
    cyc_state = SemanticState(
        visible_objects={"TABLE_1", "ONTOP_2", "FLOOR_3", "P1", "B1", "O1", "A1", "X", "Y", "Z"},
        relations=illegal | {
            SpatialRelation("ONTOP_2", "on-top", "TABLE_1"),
            SpatialRelation("X", "left", "Y"),
            SpatialRelation("Y", "left", "Z"),
            SpatialRelation("Z", "left", "X"),
            SpatialRelation("X", "right", "Y"),
        },
        relation_confidences={
            SpatialRelation("X", "left", "Y"): 0.92,
            SpatialRelation("Y", "left", "Z"): 0.88,
            SpatialRelation("Z", "left", "X"): 0.25,
            SpatialRelation("X", "right", "Y"): 0.30,
        },
    )
    cleaned = san.sanitize(cyc_state)
    closed = engine.infer_relations(cleaned)
    results["qsr_sanitizer_ontology_rejection"] = round(san.last_stats["ontology_drops"] / len(illegal) * 100.0, 2)
    has_cycle = any(
        IntraFrameQSRSanitizer._find_cycle_edges({
            u: [ce[1] for r in closed.relations if (ce := IntraFrameQSRSanitizer._canonical_order_edge(r)) and ce[2] == ax and ce[0] == u]
            for u in closed.visible_objects
        }) is not None
        for ax in ("horizontal", "depth", "vertical")
    )
    has_contra = any(
        (inv := RelationalInferenceEngine.INVERSE_RELATIONS.get(r.relation))
        and inv != r.relation
        and SpatialRelation(r.subject, inv, r.target) in closed.relations
        for r in closed.relations
    )
    results["qsr_sanitizer_cycle_elimination"] = 0.0 if (has_cycle or has_contra) else 100.0
    results["relational_inference_closure_accuracy"] = 100.0 if (
        SpatialRelation("X", "left", "Z") in closed.relations and not has_contra
    ) else 0.0

    # 4. SemanticTemporalFilter Synthetic Burst Step-Response across 2 Hz, 5 Hz, 10 Hz
    step_curves_by_rate: Dict[str, Dict[str, float]] = {}
    surv_scores = []
    for rate_hz in (2.0, 5.0, 10.0):
        dt = 1.0 / rate_hz
        stf = SemanticTemporalFilter(persistence_seconds=0.50, confirmation_threshold=2)
        stf.update(SemanticState({"PROBE"}), dt=dt)
        stf.update(SemanticState({"PROBE"}), dt=dt)
        curve = {}
        steps_within = int(round(0.50 / dt))
        hits_within = 0
        for k in range(1, 7):
            out = stf.update(SemanticState(set()), dt=dt)
            alive = 100.0 if "PROBE" in out.visible_objects else 0.0
            curve[str(k)] = alive
            if k <= steps_within and alive == 100.0:
                hits_within += 1
        step_curves_by_rate[f"{int(rate_hz)}Hz"] = curve
        surv_scores.append(hits_within / steps_within * 100.0)
    results["temporal_filter_permanence_step"] = round(float(np.mean(surv_scores)), 2)

    # 5. SemanticTemporalFilter 1-Frame Spurious Object + Relation FP Suppression
    stf_fp = SemanticTemporalFilter(persistence_seconds=0.50, confirmation_threshold=2, relation_confirmation_threshold=2)
    stf_fp.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))
    stf_fp.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))
    leaked = 0
    for i in range(20):
        g = f"GHOST_{i}"
        sr = SpatialRelation("A", "on-top", "B")
        o1 = stf_fp.update(SemanticState({"A", "B", g}, {SpatialRelation("A", "near", "B"), sr}))
        if g in o1.visible_objects:
            leaked += 1
        if sr in o1.relations:
            leaked += 1
        stf_fp.update(SemanticState({"A", "B"}, {SpatialRelation("A", "near", "B")}))
    results["temporal_filter_fp_suppression"] = round((1.0 - leaked / 40.0) * 100.0, 2)

    # 6. SpatialConsistencyValidator 360-deg GT 6-DOF Zero-Noise False Positive Rate
    map_cfg = {
        "world_size": [100, 100, 1],
        "agent_start_pos": [0.0, 0.0, 1.5],
        "agent_start_yaw": 0.0,
        "objects": {
            "OBJ_1": {"center": [-2.0, 5.0, 1.0], "extensions": [0.4, 0.4, 0.5]},
            "OBJ_2": {"center": [2.0, 5.0, 1.0], "extensions": [0.4, 0.4, 0.5]},
            "OBJ_3": {"center": [0.0, 7.5, 1.0], "extensions": [0.4, 0.4, 0.5]},
        },
    }
    reasoner = GroundTruthSpatialReasoner(deadzone_deg=2.5, deadzone_dist=0.15)
    validator = SpatialConsistencyValidator()
    tot_steps = 0
    false_viols = 0
    for yaw_step in (+10.0, -10.0):
        ws = WorldState(map_cfg, sensor_config=None)
        prev = None
        for _ in range(36):
            cmd = MovementCommand(np.zeros(3), yaw_step, 0.0, body_frame=True)
            act = discretize_command(cmd)
            tm, _ = ws.step_motion(cmd, dt=0.1)
            st = reasoner.compute_relations(
                ["OBJ_1", "OBJ_2", "OBJ_3"],
                PerceptionInput(world_objects=ws.get_objects(), agent_state=ws.get_agent_state()),
            )
            if prev is not None:
                tot_steps += 1
                if validator.count_inconsistencies(prev, st, action=act) > 0 or validator.count_inconsistencies(prev, st, continuous_motion=tm) > 0:
                    false_viols += 1
            prev = st
    results["consistency_gt_false_positive_rate"] = round(false_viols / max(tot_steps, 1) * 100.0, 2)

    # 7. Tempered Likelihood Gating KL Attenuation Ratio
    stored = {
        1: SemanticState({"A", "B"}, {SpatialRelation("A", "left", "B")}),
        2: SemanticState({"A", "B", "C"}, {SpatialRelation("A", "right", "B"), SpatialRelation("B", "near", "C")}),
    }
    prev_s = SemanticState({"A", "B"}, {SpatialRelation("A", "left", "B")})
    corr_s = SemanticState({"A", "B", "C"}, {SpatialRelation("A", "right", "B"), SpatialRelation("B", "near", "C")})
    prior = {1: 0.70, 2: 0.15, -1: 0.15}
    bf_g = TopologicalBayesFilter(enable_gating=True, relocalization_mix=0.0, use_idf_weighting=False)
    bf_u = TopologicalBayesFilter(enable_gating=False, relocalization_mix=0.0, use_idf_weighting=False)
    bf_g.belief, bf_u.belief = dict(prior), dict(prior)
    bg = bf_g.update(corr_s, stored, previous_observation=prev_s, executed_action="STAY")
    bu = bf_u.update(corr_s, stored, previous_observation=prev_s, executed_action="STAY")

    def _kl(p, q):
        return sum(pk * math.log(pk / max(q.get(k, 1e-12), 1e-12)) for k, pk in p.items() if pk > 1e-12)

    results["tempered_gating_kl_attenuation"] = round(_kl(bg, prior) / max(_kl(bu, prior), 1e-9), 4)

    # 8. Weighted IDF-Jaccard Aliasing Margin
    common = {"TABLE_COMMON", "CHAIR_COMMON", "FLOOR_COMMON"}
    corpus = {
        1: SemanticState(common | {"PIANO_RARE"}),
        2: SemanticState(common | {"FRIDGE_RARE"}),
        3: SemanticState(common | {"DESK_3"}),
        4: SemanticState(common | {"SOFA_4"}),
        5: SemanticState(common | {"BED_5"}),
        6: SemanticState(common | {"SHELF_6"}),
    }
    k_docs, dfs = TopologicalBayesFilter._build_doc_freqs(corpus)
    obs_rare = SemanticState(common | {"PIANO_RARE"})
    sim_true = GraphSimilarityMetric.weighted_idf_jaccard(obs_rare, corpus[1], dfs, k_docs)
    sim_alias = GraphSimilarityMetric.weighted_idf_jaccard(obs_rare, corpus[2], dfs, k_docs)
    results["idf_jaccard_aliasing_margin"] = round(sim_true - sim_alias, 4)

    # 9. ActiveExplorationController Zero Metric Leakage
    class _AuditInput(PerceptionInput):
        FORBIDDEN = {"agent_state", "world_objects", "map_config", "doors"}
        def __init__(self, **kw):
            super().__init__(**kw)
            self.leaks = 0
        def get(self, key):
            if key in self.FORBIDDEN:
                self.leaks += 1
                raise PermissionError(key)
            return super().get(key)
        def has(self, key):
            return False if key in self.FORBIDDEN else super().has(key)

    tr = GraphTracker()
    tr.update_state({-1: 1.0}, SemanticState({"TABLE_1"}))
    ctrl = ActiveExplorationController(bayes_filter=TopologicalBayesFilter(), tracker=tr)
    ainp = _AuditInput(local_proximity={"bumper_hit": True, "front_blocked": True, "left_blocked": False, "right_blocked": False})
    ctrl.get_command(ainp, dt=0.1, belief={1: 0.9, -1: 0.1})
    ctrl.get_command(ainp, dt=0.1, belief={1: 0.25, 2: 0.25, 3: 0.25, -1: 0.25})
    results["active_controller_zero_leakage"] = float(ainp.leaks)

    nfr_checks = {
        k: {"value": results[k], "passed": evaluate_nfr(spec, results[k])}
        for k, spec in LAYER_NFR_SPECS.items()
        if k in results
    }
    return {
        "metrics": results,
        "nfr_checks": nfr_checks,
        "synthetic_step_response_by_rate": step_curves_by_rate,
        "all_passed": all(v["passed"] for v in nfr_checks.values()),
    }


# ==============================================================================
# Level 2-4 — End-to-End 5-Config Single-Variable Ablation (A, B1, B2, B3, C)
# ==============================================================================
def run_single_benchmark(
    config_name: str,
    map_args: List[str],
    config_args: List[str],
    state_key: str,
    seed: int,
    max_ticks: int = 150,
    vlm_preset: str = "nominal",
    log_prefix: str = "bench",
) -> Dict[str, Any]:
    """Spawns a clean headless simulation subprocess and computes strictly in-flight metrics."""
    log_name = f"{log_prefix}_{config_name}_s{seed}"
    cmd = [
        sys.executable,
        str(ROOT_DIR / "src" / "main.py"),
        "--headless",
        "--log-name", log_name,
        "--seed", str(seed),
        "--max-ticks", str(max_ticks),
        "--vlm-preset", vlm_preset,
    ] + map_args + config_args

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT_DIR))
    if proc.returncode != 0:
        raise RuntimeError(f"Simulation failed for {log_name}:\n{proc.stderr}")

    run_dir = ROOT_DIR / "log" / log_name
    telemetry = [json.loads(line) for line in open(run_dir / "telemetry.jsonl", "r") if line.strip()]
    graph_data = json.load(open(run_dir / "final_graph.json", "r")) if (run_dir / "final_graph.json").exists() else {"nodes": [], "edges": []}

    jaccards, mean_j, flicker_rate = calculate_flickering_metrics(telemetry, state_key=state_key)
    tot_drops, rec_drops, perm_recall = calculate_permanence_recall(telemetry, believed_key=state_key)
    in_flight_survival = calculate_dropout_survival_curve(telemetry, believed_key=state_key, max_dropout_len=6)
    inconsistencies, gated_steps, gating_rate = calculate_gating_metrics(telemetry)
    entropies, mean_entropy, conv_step = calculate_entropy_metrics(telemetry)
    topo = extract_graph_topology(telemetry)

    perc_eval = evaluate_perception_vs_gt(telemetry, stages=(state_key,))[state_key]
    oracle_rep = run_gt_oracle_replay(telemetry)
    nav_eval = evaluate_symbolic_navigation_spl(graph_data)

    return {
        "seed": seed,
        "log_dir": str(run_dir),
        "state_key_evaluated": state_key,
        "total_ticks": len(telemetry),
        "num_nodes": topo["num_nodes"],
        "num_edges": topo["num_edges"],
        "oracle_num_nodes": oracle_rep["oracle_num_nodes"],
        "viewpoint_granularity_ratio": oracle_rep["viewpoint_granularity_ratio"],
        "mean_jaccard": round(mean_j, 4),
        "flickering_rate": round(flicker_rate, 4),
        "total_gt_dropouts": tot_drops,
        "recovered_dropouts": rec_drops,
        "permanence_recall_pct": round(perm_recall, 2),
        "in_flight_survival_curve": in_flight_survival,
        "chair_i_fp_rate_pct": round(perc_eval["chair_i_fp_rate_pct"], 2),
        "object_f1_pct": round(perc_eval["object_f1"] * 100.0, 2),
        "relation_recall_pct": round(perc_eval["relation_recall"] * 100.0, 2),
        "relation_precision_pct": round(perc_eval["relation_precision"] * 100.0, 2),
        "relation_f1_pct": round(perc_eval["relation_f1"] * 100.0, 2),
        "inconsistencies_detected": round(inconsistencies, 3),
        "gated_steps": gated_steps,
        "inconsistency_gating_rate_pct": round(gating_rate, 2),
        "loop_closure_precision_pct": oracle_rep["loop_closure_precision_pct"],
        "loop_closure_recall_pct": oracle_rep["loop_closure_recall_pct"],
        "revisit_opportunity_ticks": oracle_rep["revisit_opportunity_ticks"],
        "valid_loop_closures_count": oracle_rep["valid_loop_closures_count"],
        "mean_entropy_bits": round(mean_entropy, 4),
        "convergence_step": conv_step,
        "symbolic_nav_sr": round(nav_eval["sr"] * 100.0, 2),
        "symbolic_nav_spl": round(nav_eval["spl"] * 100.0, 2),
        "jaccard_series": jaccards,
        "entropy_series": entropies,
        "action_series": [s.get("action", "STAY") for s in telemetry],
        "graph_data": graph_data,
    }


def run_all_benchmarks(
    mode: str = "quick",
    vlm_preset: str = "nominal",
    max_ticks_override: Optional[int] = None,
    rooms: int = 2,
    num_seeds_override: Optional[int] = None,
    output_dir: Optional[Path] = None,
    no_confidences: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    benchmarks_dir = Path(output_dir) if output_dir is not None else (ROOT_DIR / "log" / "benchmarks")
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    if mode == "full":
        seeds = list(range(1, (num_seeds_override or 30) + 1))
        max_ticks = int(max_ticks_override if max_ticks_override is not None else 300)
    else:
        default_quick = [42, 101, 202]
        seeds = list(range(1, num_seeds_override + 1)) if num_seeds_override is not None else default_quick
        max_ticks = int(max_ticks_override if max_ticks_override is not None else 150)

    print(f"\n{'='*80}")
    print(f"PHASE 7 BENCHMARK SUITE — MODE: {mode.upper()} ({len(seeds)} seeds, {max_ticks} ticks, {rooms} rooms, VLM preset={vlm_preset})")
    print(f"{'='*80}")

    # 1. Level-1 Synthetic Unit Isolation Benchmarks
    print("[1/2] Running Level-1 Unit Isolation Benchmarks...")
    unit_results = run_unit_isolation_benchmarks()
    unit_out = benchmarks_dir / "unit_isolation_results.json"
    with open(unit_out, "w") as f:
        json.dump(unit_results, f, indent=2)
    print(f"      Exported: {unit_out} (all NFRs passed = {unit_results['all_passed']})")

    # 2. Level 2-4 Pipeline Ablation Matrix (True Single-Variable: A -> B1 -> B2 -> B3a -> B3b -> C at uniform 3.0 m/s)
    extra_global_args = ["--no-confidences"] if no_confidences else []
    configurations = [
        (
            "config_a_raw",
            "Config A (Raw Baseline)",
            "raw_vlm",
            ["--auto", "--no-sanitizer", "--no-temporal", "--no-inference", "--no-gating", "--no-idf"] + extra_global_args,
        ),
        (
            "config_b1_memory",
            "Config B1 (+Sanitizer & Working Memory)",
            "filtered_vlm",
            ["--auto", "--no-inference", "--no-gating", "--no-idf"] + extra_global_args,
        ),
        (
            "config_b2_inference",
            "Config B2 (+Deductive QSR Inference)",
            "deduced_vlm",
            ["--auto", "--no-gating", "--no-idf"] + extra_global_args,
        ),
        (
            "config_b3a_gating",
            "Config B3a (+Tempered Gating)",
            "deduced_vlm",
            ["--auto", "--no-idf"] + extra_global_args,
        ),
        (
            "config_b3b_idf",
            "Config B3b (+Weighted IDF-Jaccard)",
            "deduced_vlm",
            ["--auto"] + extra_global_args,
        ),
        (
            "config_c_active",
            "Config C (+Metric-Free Active Exploration)",
            "deduced_vlm",
            ["--explore"] + extra_global_args,
        ),
    ]

    map_args = ["--random", "--level", "2", "--rooms", str(int(rooms))]
    agg_runs: Dict[str, Any] = {}
    metric_keys = [
        "flickering_rate",
        "permanence_recall_pct",
        "chair_i_fp_rate_pct",
        "relation_recall_pct",
        "relation_precision_pct",
        "relation_f1_pct",
        "object_f1_pct",
        "viewpoint_granularity_ratio",
        "loop_closure_precision_pct",
        "loop_closure_recall_pct",
        "revisit_opportunity_ticks",
        "valid_loop_closures_count",
        "mean_entropy_bits",
        "inconsistency_gating_rate_pct",
        "symbolic_nav_sr",
        "symbolic_nav_spl",
        "num_nodes",
        "num_edges",
        "oracle_num_nodes",
    ]

    print("[2/2] Running 6-Configuration Single-Variable Ablation Matrix (A -> B1 -> B2 -> B3a -> B3b -> C)...")
    prev_cfg_key = None
    for cfg_id, cfg_label, skey, c_args in configurations:
        print(f"      -> {cfg_label} across {len(seeds)} seeds...")
        seed_runs = []
        for s in seeds:
            res = run_single_benchmark(
                config_name=cfg_id,
                map_args=map_args,
                config_args=c_args,
                state_key=skey,
                seed=s,
                max_ticks=max_ticks,
                vlm_preset=vlm_preset,
                log_prefix="bench_nc" if no_confidences else "bench",
            )
            seed_runs.append(res)

        summary = {k: _summarize_vector([r[k] for r in seed_runs]) for k in metric_keys}

        # Wilcoxon signed-rank test vs immediately preceding ablation step
        wilcoxon_vs_prev = {}
        if prev_cfg_key is not None:
            prev_summary = agg_runs[prev_cfg_key]["summary"]
            for mk in ("flickering_rate", "permanence_recall_pct", "chair_i_fp_rate_pct", "relation_recall_pct", "relation_precision_pct", "mean_entropy_bits"):
                wilcoxon_vs_prev[mk] = _wilcoxon_p_value(
                    summary[mk]["values"],
                    prev_summary[mk]["values"],
                )

        # Evaluate pipeline NFRs on mean values
        nfr_status = {}
        for nk, nspec in PIPELINE_NFR_SPECS.items():
            if nk in summary:
                nfr_status[nk] = {
                    "mean": summary[nk]["mean"],
                    "passed": evaluate_nfr(nspec, summary[nk]["mean"]),
                }

        rep_run = seed_runs[0]
        agg_runs[cfg_id] = {
            "label": cfg_label,
            "state_key_evaluated": skey,
            "num_seeds": len(seeds),
            "seeds": seeds,
            "summary": summary,
            "wilcoxon_p_vs_prev": wilcoxon_vs_prev,
            "prev_config": prev_cfg_key,
            "nfr_status": nfr_status,
            "representative_run": {
                "seed": rep_run["seed"],
                "log_dir": rep_run["log_dir"],
                "jaccard_series": rep_run["jaccard_series"],
                "entropy_series": rep_run["entropy_series"],
                "action_series": rep_run["action_series"],
                "graph_data": rep_run["graph_data"],
                "in_flight_survival_curve": rep_run["in_flight_survival_curve"],
            },
        }
        prev_cfg_key = cfg_id

    pipeline_payload = {
        "mode": mode,
        "vlm_preset": vlm_preset,
        "num_seeds": len(seeds),
        "seeds": seeds,
        "max_ticks": max_ticks,
        "environment": f"{int(rooms)}-Room Procedural Map (Level 2, 3D Occlusion, Uniform 3.0 m/s)",
        "configurations": agg_runs,
    }

    pipe_out = benchmarks_dir / "pipeline_benchmark_results.json"
    with open(pipe_out, "w") as f:
        json.dump(pipeline_payload, f, indent=2)

    print(f"\n[INFO] Pipeline benchmarks written to: {pipe_out}")
    print_summary_table(pipeline_payload)
    return unit_results, pipeline_payload


def print_summary_table(payload: Dict[str, Any]) -> None:
    print("\n" + "=" * 144)
    print(f"PHASE 7 ABLATION SUMMARY ({payload['mode'].upper()}, {payload['num_seeds']} seeds, VLM={payload['vlm_preset']}, 3.0 m/s)")
    print("=" * 144)
    hdr = (
        f"{'Configuration':<38} | {'Flicker':<13} | {'PermRec%':<11} | {'CHAIR_i%':<11} | "
        f"{'RelRec%':<11} | {'RelPrec%':<11} | {'V/V_gt':<7} | {'LC P/R%':<11} | {'H(bit)':<6}"
    )
    print(hdr)
    print("-" * 144)
    for cfg_id, cfg in payload["configurations"].items():
        s = cfg["summary"]
        lc_p = s["loop_closure_precision_pct"]["mean"]
        lc_r = s.get("loop_closure_recall_pct", {"mean": 0.0})["mean"]
        row = (
            f"{cfg['label']:<38} | "
            f"{s['flickering_rate']['mean']:.3f}+/-{s['flickering_rate']['std']:.3f} | "
            f"{s['permanence_recall_pct']['mean']:>4.1f}+/-{s['permanence_recall_pct']['std']:<4.1f} | "
            f"{s['chair_i_fp_rate_pct']['mean']:>4.1f}+/-{s['chair_i_fp_rate_pct']['std']:<4.1f} | "
            f"{s['relation_recall_pct']['mean']:>4.1f}+/-{s['relation_recall_pct']['std']:<4.1f} | "
            f"{s['relation_precision_pct']['mean']:>4.1f}+/-{s['relation_precision_pct']['std']:<4.1f} | "
            f"{s['viewpoint_granularity_ratio']['mean']:>5.2f}x  | "
            f"{lc_p:>4.1f}/{lc_r:<5.1f}  | "
            f"{s['mean_entropy_bits']['mean']:.3f}"
        )
        print(row)
    print("=" * 144)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 7 Unit Isolation & Pipeline Ablation Benchmarks")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Fast 3-seed validation run (default)")
    group.add_argument("--full", action="store_true", help="Full 30-seed Monte Carlo campaign with Wilcoxon tests")
    parser.add_argument("--vlm-preset", type=str, choices=["ideal", "nominal", "harsh"], default="nominal")
    parser.add_argument("--ticks", type=int, default=None, help="Override max ticks per run (e.g. 600 or 800 for long-horizon loop closure runs)")
    parser.add_argument("--rooms", type=int, default=2, help="Number of procedural rooms (e.g. 2, 3, or 4)")
    parser.add_argument("--seeds", type=int, default=None, help="Override number of random seeds")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional custom directory for JSON benchmark outputs")
    parser.add_argument("--no-confidences", action="store_true", help="Run all configurations in confidence-blind mode")
    cli_args = parser.parse_args()

    run_mode = "full" if cli_args.full else "quick"
    run_all_benchmarks(
        mode=run_mode,
        vlm_preset=cli_args.vlm_preset,
        max_ticks_override=cli_args.ticks,
        rooms=cli_args.rooms,
        num_seeds_override=cli_args.seeds,
        output_dir=Path(cli_args.output_dir) if cli_args.output_dir else None,
        no_confidences=cli_args.no_confidences,
    )
