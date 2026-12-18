"""Level 1 — Unit & Property-Based Verification (Hypothesis) for IntraFrameQSRSanitizer & RelationalInferenceEngine."""

import pytest
from hypothesis import given, settings, strategies as st

from core_types import SemanticState, SpatialRelation
from qsr_sanitizer import IntraFrameQSRSanitizer, get_support_rank
from relational_inference import RelationalInferenceEngine
from nfr_registry import LAYER_NFR_SPECS, evaluate_nfr


_ALL_PREDS = ["left", "right", "front", "back", "on-top", "on-bottom", "over", "under", "near"]
_INV = RelationalInferenceEngine.INVERSE_RELATIONS


def _has_antipodal_contradiction(relations):
    for r in relations:
        inv = _INV.get(r.relation)
        if inv and inv != r.relation:
            if SpatialRelation(r.subject, inv, r.target) in relations:
                return True
            if SpatialRelation(r.target, r.relation, r.subject) in relations:
                return True
    return False


def _has_order_cycle(relations):
    for axis in ("horizontal", "depth", "vertical"):
        adj = {}
        for r in relations:
            ce = IntraFrameQSRSanitizer._canonical_order_edge(r)
            if ce is not None and ce[2] == axis:
                adj.setdefault(ce[0], []).append(ce[1])
        if IntraFrameQSRSanitizer._find_cycle_edges(adj) is not None:
            return True
    return False


class TestQSRSanitizerDeterministic:
    def test_default_sanitizer_is_domain_agnostic_no_hardcoded_ontology(self):
        """Chapter 1 default: IntraFrameQSRSanitizer does NOT reject arbitrary class hierarchies."""
        sanitizer = IntraFrameQSRSanitizer()
        assert sanitizer.enforce_ontology is False
        rel = SpatialRelation("TABLE_1", "on-top", "CUP_2")
        cleaned = sanitizer.sanitize(SemanticState(visible_objects={"TABLE_1", "CUP_2"}, relations={rel}))
        assert rel in cleaned.relations
        assert sanitizer.last_stats["ontology_drops"] == 0

    def test_ontology_rejects_illegal_role_swaps(self):
        sanitizer = IntraFrameQSRSanitizer(enforce_ontology=True)
        illegal_rels = {
            SpatialRelation("TABLE_1", "on-top", "ONTOP_2"),
            SpatialRelation("FLOOR_3", "over", "TABLE_1"),
            SpatialRelation("ONTOP_2", "on-bottom", "TABLE_1"),
            SpatialRelation("P1", "on-top", "B1"),
            SpatialRelation("O1", "over", "A1"),
        }
        valid_rels = {
            SpatialRelation("ONTOP_2", "on-top", "TABLE_1"),
            SpatialRelation("B1", "on-top", "P1"),
            SpatialRelation("A1", "over", "O1"),
        }
        state = SemanticState(
            visible_objects={"TABLE_1", "ONTOP_2", "FLOOR_3", "P1", "B1", "O1", "A1"},
            relations=illegal_rels | valid_rels,
        )
        cleaned = sanitizer.sanitize(state)
        for bad in illegal_rels:
            assert bad not in cleaned.relations
        for good in valid_rels:
            assert good in cleaned.relations
        rejection_rate = sanitizer.last_stats["ontology_drops"] / len(illegal_rels) * 100.0
        assert evaluate_nfr(LAYER_NFR_SPECS["qsr_sanitizer_ontology_rejection"], rejection_rate)

    def test_weighted_mfas_breaks_3_cycle_by_lowest_confidence(self):
        sanitizer = IntraFrameQSRSanitizer()
        r1 = SpatialRelation("X", "left", "Y")
        r2 = SpatialRelation("Y", "left", "Z")
        r3_weak = SpatialRelation("Z", "left", "X")  # hallucinated cycle-closing edge
        state = SemanticState(
            visible_objects={"X", "Y", "Z"},
            relations={r1, r2, r3_weak},
            relation_confidences={r1: 0.92, r2: 0.88, r3_weak: 0.25},
        )
        cleaned = sanitizer.sanitize(state)
        assert r1 in cleaned.relations
        assert r2 in cleaned.relations
        assert r3_weak not in cleaned.relations
        assert not _has_order_cycle(cleaned.relations)
        assert sanitizer.last_stats["cycle_breaks"] == 1

        # Running deductive closure must NOT produce any antipodal contradiction
        engine = RelationalInferenceEngine()
        closed = engine.infer_relations(cleaned)
        assert SpatialRelation("X", "left", "Z") in closed.relations
        assert SpatialRelation("Z", "right", "X") in closed.relations
        assert not _has_antipodal_contradiction(closed.relations)

    def test_intra_domain_conflict_keeps_higher_confidence(self):
        sanitizer = IntraFrameQSRSanitizer()
        r_true = SpatialRelation("A", "left", "B")
        r_false = SpatialRelation("A", "right", "B")
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={r_true, r_false},
            relation_confidences={r_true: 0.90, r_false: 0.35},
        )
        cleaned = sanitizer.sanitize(state)
        assert r_true in cleaned.relations
        assert r_false not in cleaned.relations


@settings(max_examples=80, deadline=None)
@given(
    rels=st.lists(
        st.tuples(
            st.sampled_from(["FLOOR_1", "TABLE_2", "ONTOP_3", "WALL_OBJ_4", "A", "B", "C"]),
            st.sampled_from(_ALL_PREDS),
            st.sampled_from(["FLOOR_1", "TABLE_2", "ONTOP_3", "WALL_OBJ_4", "A", "B", "C"]),
            st.floats(min_value=0.05, max_value=0.99),
        ),
        min_size=0,
        max_size=22,
    )
)
def test_property_based_sanitizer_and_inference_invariants(rels):
    """
    Hypothesis Property-Based Test (Phase 7.1 Level 1):
    For any arbitrary corrupted relation graph (cycles, role swaps, self-loops, contradictions),
    IntraFrameQSRSanitizer + RelationalInferenceEngine guarantees:
      1. Zero irreflexive self-loops (A, r, A).
      2. Zero antipodal contradictions.
      3. Zero directed strict-order cycles (DAG).
      4. Zero physical support-rank violations.
      5. Strict idempotence of infer_relations().
    """
    rel_set = set()
    confs = {}
    objs = set()
    for s, p, t, c in rels:
        objs.add(s)
        objs.add(t)
        sr = SpatialRelation(s, p, t)
        rel_set.add(sr)
        confs[sr] = c

    raw = SemanticState(visible_objects=objs, relations=rel_set, relation_confidences=confs)
    sanitizer = IntraFrameQSRSanitizer()
    engine = RelationalInferenceEngine()

    clean = sanitizer.sanitize(raw)
    closed = engine.infer_relations(clean)
    closed_twice = engine.infer_relations(closed)

    # 1. Irreflexivity
    assert all(r.subject != r.target for r in closed.relations)
    # 2. Zero antipodal contradictions
    assert not _has_antipodal_contradiction(closed.relations)
    # 3. Acyclic DAG on horizontal, depth, vertical
    assert not _has_order_cycle(closed.relations)
    # 4. Idempotence
    assert closed.relations == closed_twice.relations

    # 5. Opt-in ontology mode additionally guarantees zero support-rank violations
    ont_clean = IntraFrameQSRSanitizer(enforce_ontology=True).sanitize(raw)
    ont_closed = RelationalInferenceEngine(enforce_ontology=True).infer_relations(ont_clean)
    for r in ont_closed.relations:
        rs, rt = get_support_rank(r.subject), get_support_rank(r.target)
        if rs is not None and rt is not None:
            if r.relation in ("on-top", "over"):
                assert rs >= rt
            elif r.relation in ("on-bottom", "under"):
                assert rs <= rt
