"""Centralized NFR & Scientific SOTA Registry for Phase 7 Verification & Validation."""

from typing import Any, Dict, List


# ==============================================================================
# Layer-Level Synthetic Isolation NFRs & Literature SOTA References (Table 1)
# ==============================================================================
LAYER_NFR_SPECS: Dict[str, Dict[str, Any]] = {
    "vlm_heteroscedastic_drop_monotonicity": {
        "layer": "VLMPerceptionSystem",
        "metric_label": "Edge/Distance Dropout Monotonicity (Delta P_drop)",
        "direction": "higher_is_better",
        "threshold": 0.15,
        "unit": "",
        "sota_value": "AP_S=24.1% vs AP_L=58.2% (Delta=0.34)",
        "sota_ref": "Lin et al. (ECCV 2014, COCO) / Liu et al. (TACL 2023, VSR)",
        "note": "In real VLMs/detectors small distant/edge objects drop far more than centered close ones; our heteroscedastic model replicates this geometric gradient.",
    },
    "qsr_sanitizer_cycle_elimination": {
        "layer": "IntraFrameQSRSanitizer",
        "metric_label": "Post-Sanitizer DAG & Conflict Free Rate (%)",
        "direction": "higher_is_better",
        "threshold": 100.0,
        "unit": "%",
        "sota_value": "100% MaxSAT Consistency (Offline QCN)",
        "sota_ref": "Condotta et al. (AIJ 2016) / Cohn & Hazarika (2001)",
        "note": "Matches exact offline QCN consistency at O(|E|+|V|) online speed via weighted Minimum Feedback Arc Set + support-rank ontology.",
    },
    "qsr_sanitizer_ontology_rejection": {
        "layer": "IntraFrameQSRSanitizer",
        "metric_label": "Illegal Role-Swap / Affordance Rejection (%)",
        "direction": "higher_is_better",
        "threshold": 95.0,
        "unit": "%",
        "sota_value": "ARO Relation Acc ~58–72% (Raw VLMs)",
        "sota_ref": "Yuksekgonul et al. (ICLR 2023, ARO) / Thrush et al. (CVPR 2022)",
        "note": "Raw VLMs invert subject/object roles frequently; deterministic support-rank filtering blocks physically impossible inversions prior to memory.",
    },
    "temporal_filter_permanence_step": {
        "layer": "SemanticTemporalFilter",
        "metric_label": "Synthetic Burst Survival within tau_p=0.5s (%)",
        "direction": "higher_is_better",
        "threshold": 100.0,
        "unit": "%",
        "sota_value": "IDF1=77–81% / max_age=3-10f",
        "sota_ref": "Wojke et al. (ICIP 2017, DeepSORT) / Baddeley (1992)",
        "note": "Time-based persistence tau_p=0.5s guarantees 100% survival within 500ms and clean expiration beyond 500ms across 2 Hz, 5 Hz, and 10 Hz VLM rates.",
    },
    "temporal_filter_fp_suppression": {
        "layer": "SemanticTemporalFilter",
        "metric_label": "Single-Frame Spurious Object & Relation FP Suppression (%)",
        "direction": "higher_is_better",
        "threshold": 95.0,
        "unit": "%",
        "sota_value": "CHAIR_i reduced 28% -> 14% (VCD/LURE)",
        "sota_ref": "Rohrbach et al. (EMNLP 2018) / Zhou et al. (ICLR 2024, LURE)",
        "note": "Dual confirmation hysteresis (N_c=2 on both objects and new relations) + Temperature Scaling suppresses transient single-frame hallucinations completely.",
    },
    "relational_inference_closure_accuracy": {
        "layer": "RelationalInferenceEngine",
        "metric_label": "Deductive Closure Exactness & 0-Contradiction Rate (%)",
        "direction": "higher_is_better",
        "threshold": 100.0,
        "unit": "%",
        "sota_value": "Sound & Complete on Consistent RCC-8/Freksa",
        "sota_ref": "Randell, Cui & Cohn (KR 1992) / Freksa (1992)",
        "note": "Executes iterative fixpoint closure over sanitized DAGs with strict separation of recalled_objects from visible_objects.",
    },
    "consistency_gt_false_positive_rate": {
        "layer": "SpatialConsistencyValidator",
        "metric_label": "GT 6-DOF Zero-Noise False Violation Rate (%)",
        "direction": "lower_is_better",
        "threshold": 0.0,
        "unit": "%",
        "sota_value": "0% Ideal Kinematic Invariant",
        "sota_ref": "Freksa (1992) / Mor & Indelman (IROS 2023)",
        "note": "After aligning Panda3D +yaw=CCW=TURN_LEFT and per-domain evaluation, true 360-deg rotations trigger strictly 0 false Freksa violations.",
    },
    "tempered_gating_kl_attenuation": {
        "layer": "TopologicalBayesFilter (Tempered Gating)",
        "metric_label": "KL Divergence Attenuation Ratio (D_KL_gated / D_KL_ungated)",
        "direction": "lower_is_better",
        "threshold": 0.70,
        "unit": "",
        "sota_value": "Tempered SafeBayes (eta in [0.1, 1.0])",
        "sota_ref": "Grunwald & Van Ommen (2017) / Miller & Dunson (JASA 2019)",
        "note": "Replaces algebraically cancelled scalar multiplication with power likelihood L^kappa, measurably pulling corrupted updates toward the motion prior.",
    },
    "idf_jaccard_aliasing_margin": {
        "layer": "TopologicalBayesFilter (Weighted IDF-Jaccard)",
        "metric_label": "Rare vs Common Landmark Discrimination Margin",
        "direction": "higher_is_better",
        "threshold": 0.15,
        "unit": "",
        "sota_value": "FAB-MAP Chow-Liu / TF-IDF Place Discrimination",
        "sota_ref": "Cummins & Newman (IJRR 2008, FAB-MAP)",
        "note": "Weights distinctive room landmarks higher than ubiquitous furniture, widening similarity separation in perceptually aliased Twin Rooms.",
    },
    "active_controller_zero_leakage": {
        "layer": "ActiveExplorationController",
        "metric_label": "Cartesian Coordinate Access Count (Zero Leakage)",
        "direction": "lower_is_better",
        "threshold": 0.0,
        "unit": "calls",
        "sota_value": "0 Metric Global Queries (Pure Topological SSH)",
        "sota_ref": "Kuipers (AIJ 2000, SSH) / Dudek et al. (IEEE T-RA 1991)",
        "note": "Enforced via MaskedPerceptionInput; relies exclusively on Shannon entropy H(Bel), GraphTracker action-frontiers/BLOCKED slots, and local bumper.",
    },
}


# ==============================================================================
# End-to-End Pipeline NFRs & Literature SOTA References (Table 2: A, B1, B2, B3, C)
# ==============================================================================
PIPELINE_NFR_SPECS: Dict[str, Dict[str, Any]] = {
    "flickering_rate": {
        "metric_label": "Flickering Rate (1 - mean J_consec)",
        "direction": "lower_is_better",
        "threshold": 0.25,
        "unit": "",
        "sota_value": "0.18–0.28 (Open-Vocab Video Scene Graphs)",
        "sota_ref": "Gu et al. (ICRA 2024, ConceptGraphs) / Wojke et al. (2017)",
        "note": "Lower values denote smoother frame-to-frame semantic stability under harsh VLM dropout/swap noise.",
    },
    "permanence_recall_pct": {
        "metric_label": "Object Permanence Recall (%)",
        "direction": "higher_is_better",
        "threshold": 75.0,
        "unit": "%",
        "sota_value": "78–92% (MOT / DeepSORT short-term occlusion)",
        "sota_ref": "Wojke et al. (ICIP 2017, DeepSORT) / Cowan (2001)",
        "note": "Measured strictly in-flight without synthetic PROBE_LM injection; reflects real stochastic VLM dropout recovery.",
    },
    "chair_i_fp_rate_pct": {
        "metric_label": "CHAIR_i Object Hallucination FP Rate (%)",
        "direction": "lower_is_better",
        "threshold": 15.0,
        "unit": "%",
        "sota_value": "12–28% raw LVLMs -> 6–14% post-mitigation",
        "sota_ref": "Rohrbach et al. (EMNLP 2018) / Li et al. (EMNLP 2023, POPE) / Leng et al. (CVPR 2024, VCD)",
        "note": "Includes both i.i.d. and Markovian co-occurrence hallucinations; filtered via confirmation hysteresis and consensus. In Active Exploration (Config C), higher coverage and frequent turns introduce a natural exit-latency trade-off attenuated via egomotion decay (2.8x).",
    },
    "relation_recall_pct": {
        "metric_label": "Relation Recall vs GT (%)",
        "direction": "higher_is_better",
        "threshold": 65.0,
        "unit": "%",
        "sota_value": "62–72% (VSR / SpatialVLM / R-Bench)",
        "sota_ref": "Liu et al. (TACL 2023, VSR) / Chen et al. (CVPR 2024, SpatialVLM)",
        "note": "Boosted cleanly by deductive QSR closure (B2/B3/C) over sanitized acyclic relational graphs.",
    },
    "relation_precision_pct": {
        "metric_label": "Relation Precision vs GT (%)",
        "direction": "higher_is_better",
        "threshold": 75.0,
        "unit": "%",
        "sota_value": "65–78% (R-Bench / VSR)",
        "sota_ref": "Wu et al. (ICML 2024, R-Bench) / Yuksekgonul et al. (ICLR 2023, ARO)",
        "note": "Protected by IntraFrameQSRSanitizer (ontology + DAG) and N_c=2 relational hysteresis.",
    },
    "viewpoint_granularity_ratio": {
        "metric_label": "Viewpoint Granularity Ratio (|V_actual| / |V_oracle|)",
        "direction": "close_to_one",
        "threshold_min": 0.60,
        "threshold_max": 1.60,
        "threshold": 1.60,
        "unit": "x",
        "sota_value": "0.85x–1.35x vs GT View-Graph (ADR 009)",
        "sota_ref": "Franz et al. (Autonomous Robots 1998) / Cummins & Newman (IJRR 2008)",
        "note": "Replaces misleading num_nodes/num_rooms; evaluates structural fidelity directly against GT Oracle viewpoint nodes.",
    },
    "loop_closure_precision_pct": {
        "metric_label": "Verified Loop Closure Precision (%)",
        "direction": "higher_is_better",
        "threshold": 80.0,
        "unit": "%",
        "sota_value": "90–100% (FAB-MAP / Hydra Precision-Recall)",
        "sota_ref": "Cummins & Newman (IJRR 2008) / Lowry et al. (IEEE T-RO 2016)",
        "note": "Geometrically audited post-hoc against spawn poses; Weighted IDF-Jaccard + Tempered Gating reject false merges.",
    },
    "mean_entropy_bits": {
        "metric_label": "Mean Belief Shannon Entropy H(Bel_t) (bits)",
        "direction": "lower_is_better",
        "threshold": 1.20,
        "unit": "bit",
        "sota_value": "<1.20 bit Active Localization Regime",
        "sota_ref": "Thrun, Burgard & Fox (2005, Ch. 17) / Mor & Indelman (IROS 2023)",
        "note": "Maintained below the 1.2-bit disambiguation boundary through action-conditioned transitions and active scanning.",
    },
}


def evaluate_nfr(spec: Dict[str, Any], value: float) -> bool:
    """Evaluates whether a measured metric satisfies its Non-Functional Requirement."""
    direction = spec["direction"]
    if direction == "higher_is_better":
        return float(value) >= float(spec["threshold"])
    if direction == "lower_is_better":
        return float(value) <= float(spec["threshold"])
    if direction == "close_to_one":
        return float(spec["threshold_min"]) <= float(value) <= float(spec["threshold_max"])
    raise ValueError(f"Unknown NFR direction: {direction}")


def format_nfr_threshold(spec: Dict[str, Any]) -> str:
    """Formats the NFR threshold string for reports and notebook tables."""
    u = spec.get("unit", "")
    suffix = f" {u}".rstrip() if u else ""
    d = spec["direction"]
    if d == "higher_is_better":
        return f">= {spec['threshold']}{suffix}"
    if d == "lower_is_better":
        return f"<= {spec['threshold']}{suffix}"
    if d == "close_to_one":
        return f"[{spec['threshold_min']}, {spec['threshold_max']}]{suffix}"
    return str(spec["threshold"])


def build_layer_comparison_rows(unit_results: Dict[str, float]) -> List[Dict[str, Any]]:
    """Builds the 5-column Table 1 rows (Layer & Metric | Result | NFR + PASS/FAIL | SOTA | Note)."""
    rows: List[Dict[str, Any]] = []
    for key, spec in LAYER_NFR_SPECS.items():
        val = unit_results.get(key)
        if val is None:
            status = "N/A"
            val_str = "N/A"
        else:
            passed = evaluate_nfr(spec, val)
            status = "PASS" if passed else "FAIL"
            u = spec.get("unit", "")
            val_str = f"{val:.3f} {u}".strip() if abs(val) < 10 and u != "%" else f"{val:.1f}{u}"
        rows.append({
            "Layer & Metrica": f"{spec['layer']} — {spec['metric_label']}",
            "Risultato Ottenuto": val_str,
            "Soglia NFR (Esito)": f"{format_nfr_threshold(spec)} ({status})",
            "SOTA Letteratura (Paper + Condizione)": f"{spec['sota_value']} [{spec['sota_ref']}]",
            "Nota Interpretativa & Differenze": spec["note"],
        })
    return rows
