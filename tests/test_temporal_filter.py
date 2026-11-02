import pytest
import numpy as np
from core_types import SemanticState, SpatialRelation, PerceptionInput, AgentState
from temporal_filter import SemanticTemporalFilter, ObjectTrack
from topological_filter import TopologicalBayesFilter
from spatial_reasoner import GroundTruthSpatialReasoner

class TestObjectPermanence:
    def test_object_permanence_drop_tolerance(self):
        """
        1. Object Permanence: An object seen for M frames is confirmed.
        If it vanishes for 1, 2, or 3 consecutive frames (< persistence_frames),
        it must remain visible in filtered_state.visible_objects.
        """
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=2)
        
        # Frame 1: Tentative detection
        obs_1 = SemanticState(visible_objects={"chair"})
        res_1 = filter_.update(obs_1)
        assert "chair" not in res_1.visible_objects
        assert filter_.tracks["chair"].hits == 1
        assert not filter_.tracks["chair"].confirmed

        # Frame 2: Confirmed detection
        obs_2 = SemanticState(visible_objects={"chair"})
        res_2 = filter_.update(obs_2)
        assert "chair" in res_2.visible_objects
        assert filter_.tracks["chair"].hits == 2
        assert filter_.tracks["chair"].confirmed

        # Frame 3: Disappears for 1 frame (VLM drop)
        res_3 = filter_.update(SemanticState(visible_objects=set()))
        assert "chair" in res_3.visible_objects  # Coasting / Object Permanence active
        assert filter_.tracks["chair"].misses == 1

        # Frame 4: Disappears for 2nd frame
        res_4 = filter_.update(SemanticState(visible_objects=set()))
        assert "chair" in res_4.visible_objects
        assert filter_.tracks["chair"].misses == 2

        # Frame 5: Disappears for 3rd frame
        res_5 = filter_.update(SemanticState(visible_objects=set()))
        assert "chair" in res_5.visible_objects
        assert filter_.tracks["chair"].misses == 3

    def test_object_expiration_after_coasting(self):
        """
        2. Object Expiration: If not detected for > persistence_frames consecutive frames,
        the object track must expire and be deleted from filtered_state.
        """
        filter_ = SemanticTemporalFilter(persistence_frames=3, confirmation_threshold=2)
        
        # Confirm object
        filter_.update(SemanticState(visible_objects={"table"}))
        filter_.update(SemanticState(visible_objects={"table"}))
        assert "table" in filter_.tracks
        assert filter_.tracks["table"].confirmed

        # Miss frame 1, 2, 3 (misses <= 3, still retained)
        assert "table" in filter_.update(SemanticState(visible_objects=set())).visible_objects
        assert "table" in filter_.update(SemanticState(visible_objects=set())).visible_objects
        assert "table" in filter_.update(SemanticState(visible_objects=set())).visible_objects

        # Miss frame 4: misses = 4 > persistence_frames (3) -> Deleted
        res_expired = filter_.update(SemanticState(visible_objects=set()))
        assert "table" not in res_expired.visible_objects
        assert "table" not in filter_.tracks

    def test_resistance_to_instantaneous_hallucinations(self):
        """
        3. Resistance to False Positives: An object seen for only 1 frame
        (with confirmation_threshold = 2) must not enter confirmed state.
        """
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=2)
        
        # Frame 1: Spurious single-frame hallucination
        res_1 = filter_.update(SemanticState(visible_objects={"ghost_object"}))
        assert "ghost_object" not in res_1.visible_objects
        assert filter_.tracks["ghost_object"].hits == 1
        assert not filter_.tracks["ghost_object"].confirmed

        # Frame 2: Object disappears
        res_2 = filter_.update(SemanticState(visible_objects=set()))
        assert "ghost_object" not in res_2.visible_objects
        # Track should be completely purged since it was unconfirmed
        assert "ghost_object" not in filter_.tracks

    def test_redetection_resets_misses(self):
        """Re-detection of a confirmed object during coasting resets misses to 0."""
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=2)
        filter_.update(SemanticState(visible_objects={"lamp"}))
        filter_.update(SemanticState(visible_objects={"lamp"}))
        
        # 2 misses
        filter_.update(SemanticState(visible_objects=set()))
        filter_.update(SemanticState(visible_objects=set()))
        assert filter_.tracks["lamp"].misses == 2

        # Re-detected
        res = filter_.update(SemanticState(visible_objects={"lamp"}))
        assert "lamp" in res.visible_objects
        assert filter_.tracks["lamp"].misses == 0
        assert filter_.tracks["lamp"].hits == 1


class TestRelationMajorityVoting:
    def test_majority_voting_suppresses_spurious_swap(self):
        """
        4. Majority Voting: 4 observations 'left' and 1 spurious swap 'right'
        between A and B must maintain the relation 'left'.
        """
        filter_ = SemanticTemporalFilter(
            persistence_frames=5,
            confirmation_threshold=1,  # Instantly confirm to isolate relation logic
            relation_window_size=5
        )

        rel_left = SpatialRelation("A", "left", "B")
        rel_right = SpatialRelation("A", "right", "B")

        # 4 frames with 'left'
        for _ in range(4):
            res = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_left}))
            assert rel_left in res.relations

        # 5th frame: spurious swap to 'right' (e.g. relation_swap_prob)
        res_5 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_right}))
        
        # Majority vote: 4 'left' vs 1 'right' -> 'left' wins
        assert rel_left in res_5.relations
        assert rel_right not in res_5.relations

    def test_relations_require_active_objects(self):
        """Relations are only output between objects currently active/confirmed."""
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=2)
        rel = SpatialRelation("A", "near", "B")

        # Frame 1: A and B are tentative (hits=1 < 2)
        res_1 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel}))
        assert len(res_1.visible_objects) == 0
        assert len(res_1.relations) == 0

        # Frame 2: A and B are confirmed
        res_2 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel}))
        assert res_2.visible_objects == {"A", "B"}
        assert rel in res_2.relations

    def test_multi_domain_relations_coexist(self):
        """Relations in different domains (horizontal 'left' and proximity 'near') coexist peacefully."""
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=1, relation_window_size=5)
        rel_left = SpatialRelation("A", "left", "B")
        rel_near = SpatialRelation("A", "near", "B")

        res = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_left, rel_near}))
        assert rel_left in res.relations
        assert rel_near in res.relations

    def test_relation_window_transition(self):
        """When relations change permanently, the majority shifts after surpassing window threshold."""
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=1, relation_window_size=5)
        rel_left = SpatialRelation("A", "left", "B")
        rel_right = SpatialRelation("A", "right", "B")

        # 5 frames of left
        for _ in range(5):
            filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_left}))

        # 1 frame right -> left still wins (4 vs 1)
        r1 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_right}))
        assert rel_left in r1.relations

        # 2 frames right -> left still wins (3 vs 2)
        r2 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_right}))
        assert rel_left in r2.relations

        # 3 frames right -> right wins majority (3 vs 2)!
        r3 = filter_.update(SemanticState(visible_objects={"A", "B"}, relations={rel_right}))
        assert rel_right in r3.relations
        assert rel_left not in r3.relations


class TestIntegrationAndReset:
    def test_reset_clears_memory(self):
        """reset() clears all internal tracks and relation buffers."""
        filter_ = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=1)
        filter_.update(SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "near", "B")}))
        assert len(filter_.tracks) == 2
        assert len(filter_.relation_buffers) > 0

        filter_.reset()
        assert len(filter_.tracks) == 0
        assert len(filter_.relation_buffers) == 0

    def test_headless_pipeline_integration(self):
        """
        5. Headless Integration Test:
        Connects GroundTruthSpatialReasoner -> SemanticTemporalFilter -> TopologicalBayesFilter.
        """
        reasoner = GroundTruthSpatialReasoner()
        temporal_filter = SemanticTemporalFilter(persistence_frames=5, confirmation_threshold=2)
        bayes_filter = TopologicalBayesFilter()

        mock_world = {
            "Desk": {"center": [0, 5, 1], "extensions": [1, 1, 1]},
            "Chair": {"center": [2, 5, 1], "extensions": [0.5, 0.5, 0.5]},
        }
        agent = AgentState(position=np.array([0.0, 0.0, 0.0]), yaw=0.0, pitch=0.0)
        inputs = PerceptionInput(world_objects=mock_world, agent_state=agent)

        # Frame 1: Raw reasoning output
        gt_state_1 = reasoner.compute_relations(["Desk", "Chair"], inputs)
        filtered_1 = temporal_filter.update(gt_state_1)
        # Tentative: nothing confirmed yet
        assert len(filtered_1.visible_objects) == 0

        # Frame 2: Confirmed
        gt_state_2 = reasoner.compute_relations(["Desk", "Chair"], inputs)
        filtered_2 = temporal_filter.update(gt_state_2)
        assert filtered_2.visible_objects == {"Desk", "Chair"}

        # Feed to Bayes filter
        stored_states = {1: filtered_2}
        belief = bayes_filter.update(filtered_2, stored_states)
        assert 1 in belief
        assert belief[1] > 0.5
