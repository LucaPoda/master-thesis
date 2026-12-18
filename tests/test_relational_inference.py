# tests/test_relational_inference.py
import pytest
from core_types import SemanticState, SpatialRelation
from relational_inference import RelationalInferenceEngine

class TestSymmetricInversion:
    """Verifies symmetric directional and topological inversions."""
    
    def setup_method(self):
        self.engine = RelationalInferenceEngine()

    def test_horizontal_inversion_left_right(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "left", "B") in inferred.relations
        assert SpatialRelation("B", "right", "A") in inferred.relations

    def test_horizontal_inversion_right_left(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "right", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "right", "B") in inferred.relations
        assert SpatialRelation("B", "left", "A") in inferred.relations

    def test_depth_inversion_front_back(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "front", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "front", "B") in inferred.relations
        assert SpatialRelation("B", "back", "A") in inferred.relations

    def test_vertical_inversion_on_top_on_bottom(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "on-top", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "on-top", "B") in inferred.relations
        assert SpatialRelation("B", "on-bottom", "A") in inferred.relations

    def test_vertical_inversion_over_under(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "over", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "over", "B") in inferred.relations
        assert SpatialRelation("B", "under", "A") in inferred.relations

    def test_proximity_inversion_near_near(self):
        state = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "near", "B")}
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "near", "B") in inferred.relations
        assert SpatialRelation("B", "near", "A") in inferred.relations


class TestTransitiveClosure:
    """Verifies directional composition tables and deductive closure."""

    def setup_method(self):
        self.engine = RelationalInferenceEngine()

    def test_horizontal_transitive_left(self):
        # A left B, B left C => A left C
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "left", "B"),
                SpatialRelation("B", "left", "C")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "left", "C") in inferred.relations
        # Inverses should also be generated transitively
        assert SpatialRelation("C", "right", "A") in inferred.relations

    def test_horizontal_transitive_right(self):
        # A right B, B right C => A right C
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "right", "B"),
                SpatialRelation("B", "right", "C")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "right", "C") in inferred.relations
        assert SpatialRelation("C", "left", "A") in inferred.relations

    def test_depth_transitive_front(self):
        # A front B, B front C => A front C
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "front", "B"),
                SpatialRelation("B", "front", "C")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "front", "C") in inferred.relations
        assert SpatialRelation("C", "back", "A") in inferred.relations

    def test_vertical_transitive_on_top_composition(self):
        # A on-top B, B on-top C => A over C
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "on-top", "B"),
                SpatialRelation("B", "on-top", "C")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "over", "C") in inferred.relations
        assert SpatialRelation("C", "under", "A") in inferred.relations

    def test_vertical_transitive_over_composition(self):
        # A on-top B, B over C => A over C
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "on-top", "B"),
                SpatialRelation("B", "over", "C")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "over", "C") in inferred.relations
        assert SpatialRelation("C", "under", "A") in inferred.relations

    def test_multi_step_chain_transitivity(self):
        # Chain: A left B, B left C, C left D => A left D, B left D, etc.
        state = SemanticState(
            visible_objects={"A", "B", "C", "D"},
            relations={
                SpatialRelation("A", "left", "B"),
                SpatialRelation("B", "left", "C"),
                SpatialRelation("C", "left", "D")
            }
        )
        inferred = self.engine.infer_relations(state)
        assert SpatialRelation("A", "left", "D") in inferred.relations
        assert SpatialRelation("B", "left", "D") in inferred.relations
        assert SpatialRelation("A", "left", "C") in inferred.relations
        assert SpatialRelation("D", "right", "A") in inferred.relations


class TestIdempotenceAndEdgeCases:
    """Verifies that deduction is idempotent and robust to edge cases."""

    def setup_method(self):
        self.engine = RelationalInferenceEngine()

    def test_idempotence(self):
        state = SemanticState(
            visible_objects={"A", "B", "C"},
            relations={
                SpatialRelation("A", "left", "B"),
                SpatialRelation("B", "left", "C")
            }
        )
        first_pass = self.engine.infer_relations(state)
        second_pass = self.engine.infer_relations(first_pass)
        
        assert first_pass.relations == second_pass.relations
        assert first_pass.visible_objects == second_pass.visible_objects
        assert len(first_pass.relations) == len(second_pass.relations)

    def test_empty_semantic_state(self):
        empty = SemanticState()
        inferred = self.engine.infer_relations(empty)
        assert len(inferred.visible_objects) == 0
        assert len(inferred.relations) == 0

    def test_single_object_no_relations(self):
        state = SemanticState(visible_objects={"A"}, relations=set())
        inferred = self.engine.infer_relations(state)
        assert inferred.visible_objects == {"A"}
        assert len(inferred.relations) == 0


class TestOutOfSightNodeMemory:
    """Verifies spatial memory enrichment with out-of-sight objects."""

    def setup_method(self):
        self.engine = RelationalInferenceEngine()

    def test_enrich_with_node_memory_brings_out_of_sight_object(self):
        # Currently visible: only B
        curr = SemanticState(visible_objects={"B"}, relations=set())
        # Node consensus has A and B, where A was left of B
        consensus = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        enriched = self.engine.enrich_with_node_memory(curr, consensus)

        assert "B" in enriched.visible_objects
        assert "A" not in enriched.visible_objects
        assert "A" in enriched.recalled_objects
        assert SpatialRelation("A", "left", "B") in enriched.relations
        assert SpatialRelation("B", "right", "A") in enriched.relations

    def test_enrich_with_node_memory_transitive_bridge(self):
        # Current observation sees B and C (B left C)
        curr = SemanticState(
            visible_objects={"B", "C"},
            relations={SpatialRelation("B", "left", "C")}
        )
        # Node memory knows A was left of B
        consensus = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        enriched = self.engine.enrich_with_node_memory(curr, consensus)

        # A should be brought into recalled_objects (not polluting visible_objects), and A left C deduced!
        assert "A" in enriched.recalled_objects
        assert "A" not in enriched.visible_objects
        assert SpatialRelation("A", "left", "B") in enriched.relations
        assert SpatialRelation("B", "left", "C") in enriched.relations
        assert SpatialRelation("A", "left", "C") in enriched.relations
        assert SpatialRelation("C", "right", "A") in enriched.relations

    def test_enrich_with_disjoint_node_memory_noop(self):
        # Current observation sees X, Y (no overlap with node consensus A, B)
        curr = SemanticState(
            visible_objects={"X", "Y"},
            relations={SpatialRelation("X", "near", "Y")}
        )
        consensus = SemanticState(
            visible_objects={"A", "B"},
            relations={SpatialRelation("A", "left", "B")}
        )
        enriched = self.engine.enrich_with_node_memory(curr, consensus)

        # No bridging object -> only X and Y relations inferred
        assert enriched.visible_objects == {"X", "Y"}
        assert SpatialRelation("X", "near", "Y") in enriched.relations
        assert SpatialRelation("Y", "near", "X") in enriched.relations
        assert "A" not in enriched.visible_objects
