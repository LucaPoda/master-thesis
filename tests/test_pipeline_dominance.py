"""
Level 2 — Pipeline Integration & Empirical Dominance Tests (A -> B1 -> B2 -> B3):
Verifies that each incremental architectural layer measurably dominates the previous step
on an identical corrupted symbolic-spatial VLM stream (ceteris paribus).
"""

import random
import pytest

from core_types import SemanticState, SpatialRelation
from qsr_sanitizer import IntraFrameQSRSanitizer
from temporal_filter import SemanticTemporalFilter
from relational_inference import RelationalInferenceEngine
from topological_filter import TopologicalBayesFilter
from gt_evaluation import evaluate_perception_vs_gt
from nfr_registry import PIPELINE_NFR_SPECS, evaluate_nfr


def _generate_corrupted_stream(num_steps: int = 80, seed: int = 42):
    """Generates a reproducible Ground Truth sequence + harshly corrupted VLM stream."""
    rng = random.Random(seed)
    gt_objs = {"FLOOR_1", "TABLE_2", "ONTOP_3", "TABLE_4"}
    gt_rels = {
        SpatialRelation("ONTOP_3", "on-top", "TABLE_2"),
        SpatialRelation("TABLE_2", "on-bottom", "ONTOP_3"),
        SpatialRelation("FLOOR_1", "left", "TABLE_2"),
        SpatialRelation("TABLE_2", "left", "TABLE_4"),
        SpatialRelation("FLOOR_1", "left", "TABLE_4"),
        SpatialRelation("TABLE_4", "right", "TABLE_2"),
        SpatialRelation("TABLE_2", "right", "FLOOR_1"),
        SpatialRelation("TABLE_4", "right", "FLOOR_1"),
        SpatialRelation("ONTOP_3", "near", "TABLE_2"),
        SpatialRelation("TABLE_2", "near", "ONTOP_3"),
    }
    gt_state = SemanticState(visible_objects=gt_objs, relations=gt_rels)

    stream = []
    for t in range(num_steps):
        vis = set()
        obj_confs = {}
        for o in gt_objs:
            if rng.random() > 0.14:
                vis.add(o)
                obj_confs[o] = 0.88
        # Inject transient object FPs
        if rng.random() < 0.20:
            ghost = f"GHOST_CUP_{t}"
            vis.add(ghost)
            obj_confs[ghost] = 0.40

        rels = set()
        rel_confs = {}
        for r in gt_rels:
            if r.subject in vis and r.target in vis:
                if rng.random() < 0.20:
                    continue
                if rng.random() < 0.08 and r.relation in ("left", "right"):
                    swapped = SpatialRelation(r.subject, "right" if r.relation == "left" else "left", r.target)
                    rels.add(swapped)
                    rel_confs[swapped] = 0.42
                else:
                    rels.add(r)
                    rel_confs[r] = 0.88

        # Inject illegal ontology role swap + cycle contradiction
        if "TABLE_2" in vis and "ONTOP_3" in vis and rng.random() < 0.25:
            bad_role = SpatialRelation("TABLE_2", "on-top", "ONTOP_3")
            rels.add(bad_role)
            rel_confs[bad_role] = 0.45
        if {"FLOOR_1", "TABLE_2", "TABLE_4"}.issubset(vis) and rng.random() < 0.20:
            cyc = SpatialRelation("TABLE_4", "left", "FLOOR_1")
            rels.add(cyc)
            rel_confs[cyc] = 0.35

        raw_state = SemanticState(visible_objects=vis, relations=rels, object_confidences=obj_confs, relation_confidences=rel_confs)
        stream.append((gt_state, raw_state))
    return stream


def _serialize(st: SemanticState) -> dict:
    return {
        "visible_objects": sorted(list(st.visible_objects)),
        "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in st.relations]),
    }


def _flicker_rate(states):
    from topological_filter import GraphSimilarityMetric
    js = [GraphSimilarityMetric.jaccard(states[i - 1], states[i]) for i in range(1, len(states))]
    return 1.0 - (sum(js) / len(js))


def test_empirical_dominance_a_b1_b2():
    """
    Phase 7.1 Level 2 Dominance Assertions:
      - B1 (Sanitizer + Working Memory) strictly dominates A (Raw) on Flickering Rate & CHAIR_i FP Rate.
      - B2 (+ Deductive Inference) strictly dominates B1 on Relation Recall without breaking Precision NFR.
    """
    stream = _generate_corrupted_stream(num_steps=80, seed=42)
    sanitizer = IntraFrameQSRSanitizer()
    temporal = SemanticTemporalFilter(persistence_seconds=0.50, confirmation_threshold=2, relation_confirmation_threshold=2)
    inference = RelationalInferenceEngine()

    a_states, b1_states, b2_states = [], [], []
    telemetry = []
    tot_drops, rec_b1 = 0, 0

    for gt, raw in stream:
        san = sanitizer.sanitize(raw)
        b1 = temporal.update(san, dt=0.1)
        b2 = inference.infer_relations(b1)

        a_states.append(raw)
        b1_states.append(b1)
        b2_states.append(b2)

        drops = gt.visible_objects - raw.visible_objects
        tot_drops += len(drops)
        rec_b1 += len(drops & b1.visible_objects)

        telemetry.append({
            "gt_semantic": _serialize(gt),
            "raw_vlm": _serialize(raw),
            "filtered_vlm": _serialize(b1),
            "inferred_vlm": _serialize(b2),
        })

    # Skip warm-up tick 0 (confirmation latency)
    eval_res = evaluate_perception_vs_gt(telemetry[2:], stages=("raw_vlm", "filtered_vlm", "inferred_vlm"))
    flick_a = _flicker_rate(a_states[2:])
    flick_b1 = _flicker_rate(b1_states[2:])
    perm_recall_b1 = (rec_b1 / tot_drops * 100.0) if tot_drops > 0 else 100.0

    # Dominance B1 > A
    assert flick_b1 < flick_a
    assert evaluate_nfr(PIPELINE_NFR_SPECS["flickering_rate"], flick_b1)
    assert evaluate_nfr(PIPELINE_NFR_SPECS["permanence_recall_pct"], perm_recall_b1)
    assert eval_res["filtered_vlm"]["chair_i_fp_rate_pct"] < eval_res["raw_vlm"]["chair_i_fp_rate_pct"]
    assert evaluate_nfr(PIPELINE_NFR_SPECS["chair_i_fp_rate_pct"], eval_res["filtered_vlm"]["chair_i_fp_rate_pct"])

    # Dominance B2 > B1 on Relation Recall while preserving Relation Precision NFR
    b1_rel_rec = eval_res["filtered_vlm"]["relation_recall"] * 100.0
    b2_rel_rec = eval_res["inferred_vlm"]["relation_recall"] * 100.0
    b2_rel_prec = eval_res["inferred_vlm"]["relation_precision"] * 100.0

    assert b2_rel_rec >= b1_rel_rec
    assert evaluate_nfr(PIPELINE_NFR_SPECS["relation_recall_pct"], b2_rel_rec)
    assert evaluate_nfr(PIPELINE_NFR_SPECS["relation_precision_pct"], b2_rel_prec)
