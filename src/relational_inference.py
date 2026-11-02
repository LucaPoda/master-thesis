# src/relational_inference.py
from collections import defaultdict
from typing import Set, Dict, Tuple, Optional
from core_types import SemanticState, SpatialRelation

class RelationalInferenceEngine:
    """
    Qualitative Spatial Reasoning (QSR) deductive inference engine based on 
    composition tables (RCC-8, Freksa 1992, Randell et al. 1992).
    
    Provides:
    1. Symmetric Inversion Rules:
       - left <-> right
       - front <-> back
       - on-top <-> on-bottom
       - over <-> under
       - near <-> near
    2. Directional Transitive Composition:
       - (A left B) and (B left C) => (A left C)
       - (A front B) and (B front C) => (A front C)
       - (A on-top B) and (B on-top C) => (A over C)
       - (A over/under/right/back compositions)
    3. Out-of-Sight Spatial Memory:
       - Enriches partial observations with topological node consensus memory.
    """

    INVERSE_RELATIONS: Dict[str, str] = {
        "left": "right",
        "right": "left",
        "front": "back",
        "back": "front",
        "on-top": "on-bottom",
        "on-bottom": "on-top",
        "over": "under",
        "under": "over",
        "near": "near",
    }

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

    def infer_relations(self, state: SemanticState) -> SemanticState:
        """
        Computes the full deductive closure of spatial relations.
        Returns a new SemanticState containing the observed relations unified with all
        transitive deductions and symmetric inversions.
        """
        if state is None or not state.relations:
            objs = set(state.visible_objects) if state else set()
            return SemanticState(visible_objects=objs, relations=set())

        known_relations: Set[SpatialRelation] = set(state.relations)

        while True:
            initial_count = len(known_relations)

            # 1. Symmetric Inversion
            inverses = set()
            for rel in known_relations:
                inv_rel = self.INVERSE_RELATIONS.get(rel.relation)
                if inv_rel is not None:
                    inverses.add(SpatialRelation(subject=rel.target, relation=inv_rel, target=rel.subject))
            known_relations.update(inverses)

            # 2. Transitive Directional Composition
            by_subject = defaultdict(list)
            for r in known_relations:
                by_subject[r.subject].append(r)

            deductions = set()
            for r1 in list(known_relations):
                # r1 is (A, rel1, B)
                b = r1.target
                for r2 in by_subject.get(b, []):
                    # r2 is (B, rel2, C)
                    c = r2.target
                    if r1.subject != c:  # Irreflexivity for directional/topological relations
                        composed_rel = self.TRANSITIVE_COMPOSITIONS.get((r1.relation, r2.relation))
                        if composed_rel is not None:
                            deductions.add(SpatialRelation(subject=r1.subject, relation=composed_rel, target=c))

            known_relations.update(deductions)

            # Fixpoint reached
            if len(known_relations) == initial_count:
                break

        return SemanticState(
            visible_objects=set(state.visible_objects),
            relations=known_relations
        )

    def enrich_with_node_memory(
        self,
        current_observation: SemanticState,
        node_consensus: Optional[SemanticState]
    ) -> SemanticState:
        """
        Enriches a partial observation with persistent relations from a known node's consensus signature.
        If object B is visible now and belongs to node N's signature, while object A is not currently
        visible but known to be related to B in node N, infers topological persistence relations.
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
            # No bridging objects or no out-of-sight objects to persist
            return self.infer_relations(current_observation)

        imported_relations: Set[SpatialRelation] = set()
        imported_objects: Set[str] = set()

        for rel in node_consensus.relations:
            # Transfer relations connecting currently visible shared objects to out-of-sight objects
            connects_shared_to_oos = (rel.subject in shared_objs and rel.target in out_of_sight)
            connects_oos_to_shared = (rel.subject in out_of_sight and rel.target in shared_objs)
            if connects_shared_to_oos or connects_oos_to_shared:
                imported_relations.add(rel)
                imported_objects.add(rel.subject)
                imported_objects.add(rel.target)

        combined_objects = current_objs | imported_objects
        combined_relations = set(current_observation.relations) | imported_relations

        combined_state = SemanticState(
            visible_objects=combined_objects,
            relations=combined_relations
        )

        return self.infer_relations(combined_state)
