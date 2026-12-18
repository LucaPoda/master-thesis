# src/relational_inference.py
from collections import defaultdict
from typing import Set, Dict, Tuple, Optional
from core_types import SemanticState, SpatialRelation
from qsr_ontology import INVERSE_RELATIONS as _ONTOLOGY_INVERSES
from qsr_sanitizer import IntraFrameQSRSanitizer


class RelationalInferenceEngine:
    """
    Qualitative Spatial Reasoning (QSR) deductive inference engine based on
    composition tables (RCC-8, Freksa 1992, Randell et al. 1992).

    Provides:
    1. Safety Guard via IntraFrameQSRSanitizer before closure (prevents Ex Falso Quodlibet cycles).
    2. Symmetric Inversion Rules (left <-> right, front <-> back, on-top <-> on-bottom, over <-> under, near <-> near).
    3. Directional Transitive Composition until fixpoint.
    4. Out-of-Sight Spatial Memory strictly isolated in `recalled_objects` (never polluting `visible_objects`).
    """

    INVERSE_RELATIONS: Dict[str, str] = _ONTOLOGY_INVERSES

    TRANSITIVE_COMPOSITIONS: Dict[Tuple[str, str], str] = {
        ("left", "left"): "left",
        ("right", "right"): "right",
        ("front", "front"): "front",
        ("back", "back"): "back",
        ("on-top", "on-top"): "over",
        ("on-top", "over"): "over",
        ("over", "on-top"): "over",
        ("over", "over"): "over",
        ("on-bottom", "on-bottom"): "under",
        ("on-bottom", "under"): "under",
        ("under", "on-bottom"): "under",
        ("under", "under"): "under",
    }

    DIRECTIONAL_TRANSITIVE_PREDS: Set[str] = {"left", "right", "front", "back"}

    def __init__(
        self,
        enforce_ontology: bool = False,
        require_near_for_directional: bool = True,
        use_confidences: bool = True,
    ):
        self.enforce_ontology = bool(enforce_ontology)
        self.require_near_for_directional = bool(require_near_for_directional)
        self._guard_sanitizer = IntraFrameQSRSanitizer(
            enforce_ontology=self.enforce_ontology,
            resolve_conflicts=True,
            break_cycles=True,
            use_confidences=use_confidences,
        )

    def infer_relations(self, state: SemanticState) -> SemanticState:
        """
        Computes the sound deductive closure of spatial relations over a sanitized DAG.
        Guarantees zero antipodal contradictions and zero self-loops.
        """
        if state is None or not state.relations:
            objs = set(state.visible_objects) if state else set()
            rec = set(state.recalled_objects) if state else set()
            return SemanticState(
                visible_objects=objs,
                relations=set(),
                recalled_objects=rec,
                object_confidences=dict(state.object_confidences) if state else {},
                capture_timestamp=state.capture_timestamp if state else None,
            )

        clean_state = self._guard_sanitizer.sanitize(state)
        known_relations: Set[SpatialRelation] = set(clean_state.relations)
        rel_confs: Dict[SpatialRelation, float] = dict(clean_state.relation_confidences)

        # Enforce local proximity gate (A near C) for directional transitivity whenever
        # proximity predicates are present in the observation (prevents long-chain explosions).
        has_near_context = any(r.relation == "near" for r in known_relations)

        while True:
            initial_count = len(known_relations)

            # 1. Symmetric Inversion
            inverses = set()
            for rel in known_relations:
                inv_rel = self.INVERSE_RELATIONS.get(rel.relation)
                if inv_rel is not None and rel.subject != rel.target:
                    sr_inv = SpatialRelation(subject=rel.target, relation=inv_rel, target=rel.subject)
                    inverses.add(sr_inv)
                    if sr_inv not in rel_confs:
                        rel_confs[sr_inv] = rel_confs.get(rel, 0.8)
            known_relations.update(inverses)

            # 2. Transitive Directional Composition
            by_subject = defaultdict(list)
            for r in known_relations:
                by_subject[r.subject].append(r)

            deductions = set()
            for r1 in list(known_relations):
                b = r1.target
                for r2 in by_subject.get(b, []):
                    c = r2.target
                    if r1.subject != c:
                        composed_rel = self.TRANSITIVE_COMPOSITIONS.get((r1.relation, r2.relation))
                        if composed_rel is not None:
                            if (
                                self.require_near_for_directional
                                and has_near_context
                                and composed_rel in self.DIRECTIONAL_TRANSITIVE_PREDS
                                and SpatialRelation(r1.subject, "near", c) not in known_relations
                            ):
                                continue
                            sr_new = SpatialRelation(subject=r1.subject, relation=composed_rel, target=c)
                            # Guard against introducing opposite relation, contact/suspension duplicate, or ontology violation
                            inv_comp = self.INVERSE_RELATIONS.get(composed_rel)
                            opp_same = SpatialRelation(subject=r1.subject, relation=inv_comp, target=c) if inv_comp else None
                            stronger_contact = (
                                SpatialRelation(subject=r1.subject, relation="on-top", target=c) if composed_rel == "over"
                                else (SpatialRelation(subject=r1.subject, relation="on-bottom", target=c) if composed_rel == "under" else None)
                            )
                            ontology_ok = (not self.enforce_ontology) or (not IntraFrameQSRSanitizer._violates_ontology(sr_new))
                            if (
                                opp_same not in known_relations
                                and (stronger_contact is None or stronger_contact not in known_relations)
                                and ontology_ok
                            ):
                                deductions.add(sr_new)
                                if sr_new not in rel_confs:
                                    rel_confs[sr_new] = min(rel_confs.get(r1, 0.8), rel_confs.get(r2, 0.8))

            known_relations.update(deductions)

            if len(known_relations) == initial_count:
                break

        return SemanticState(
            visible_objects=set(clean_state.visible_objects),
            relations=known_relations,
            recalled_objects=set(clean_state.recalled_objects),
            object_confidences=dict(clean_state.object_confidences),
            relation_confidences={r: rel_confs.get(r, 0.8) for r in known_relations},
            capture_timestamp=clean_state.capture_timestamp,
        )

    def enrich_with_node_memory(
        self,
        current_observation: SemanticState,
        node_consensus: Optional[SemanticState],
    ) -> SemanticState:
        """
        Enriches a localized observation with persistent relations from a known node's consensus signature.
        Crucially keeps out-of-sight recalled objects in `recalled_objects` without polluting `visible_objects`.
        """
        if current_observation is None:
            return SemanticState()
        if node_consensus is None or not node_consensus.visible_objects:
            return self.infer_relations(current_observation)

        current_objs = set(current_observation.visible_objects)
        node_objs = set(node_consensus.visible_objects)

        shared_objs = current_objs & node_objs
        out_of_sight = node_objs - current_objs

        if not shared_objs or not out_of_sight:
            return self.infer_relations(current_observation)

        imported_relations: Set[SpatialRelation] = set()
        recalled_objs: Set[str] = set(current_observation.recalled_objects)

        for rel in node_consensus.relations:
            connects_shared_to_oos = (rel.subject in shared_objs and rel.target in out_of_sight)
            connects_oos_to_shared = (rel.subject in out_of_sight and rel.target in shared_objs)
            if connects_shared_to_oos or connects_oos_to_shared:
                imported_relations.add(rel)
                if rel.subject in out_of_sight:
                    recalled_objs.add(rel.subject)
                if rel.target in out_of_sight:
                    recalled_objs.add(rel.target)

        combined_relations = set(current_observation.relations) | imported_relations
        combined_state = SemanticState(
            visible_objects=current_objs,
            relations=combined_relations,
            recalled_objects=recalled_objs,
            object_confidences=dict(current_observation.object_confidences),
            relation_confidences=dict(current_observation.relation_confidences),
            capture_timestamp=current_observation.capture_timestamp,
        )

        return self.infer_relations(combined_state)
