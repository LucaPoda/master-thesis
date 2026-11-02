# tests/test_topological_filter.py
import pytest
from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter, GraphSimilarityMetric

class TestGraphSimilarityMetric:
    def test_empty_states(self):
        s1 = SemanticState(visible_objects=set(), relations=set())
        s2 = SemanticState(visible_objects=set(), relations=set())
        assert GraphSimilarityMetric.jaccard(s1, s2) == 1.0

    def test_one_empty_state(self):
        s1 = SemanticState(visible_objects={"chair"})
        s2 = SemanticState(visible_objects=set())
        assert GraphSimilarityMetric.jaccard(s1, s2) == 0.0
        assert GraphSimilarityMetric.jaccard(s2, s1) == 0.0

    def test_identical_states_with_relations(self):
        rel = SpatialRelation("chair", "near", "desk")
        s1 = SemanticState(visible_objects={"chair", "desk"}, relations={rel})
        s2 = SemanticState(visible_objects={"chair", "desk"}, relations={rel})
        assert GraphSimilarityMetric.jaccard(s1, s2) == 1.0

    def test_partial_overlap(self):
        # A has {"A", "B"}, B has {"B", "C"} -> intersection={"B"} (1), union={"A", "B", "C"} (3)
        s1 = SemanticState(visible_objects={"A", "B"})
        s2 = SemanticState(visible_objects={"B", "C"})
        assert GraphSimilarityMetric.jaccard(s1, s2) == pytest.approx(1.0 / 3.0)

    def test_relation_divergence(self):
        # Same objects, different relations
        r1 = SpatialRelation("A", "left", "B")
        r2 = SpatialRelation("A", "right", "B")
        s1 = SemanticState(visible_objects={"A", "B"}, relations={r1})
        s2 = SemanticState(visible_objects={"A", "B"}, relations={r2})
        # intersection = {"A", "B"} (2)
        # union = {"A", "B", r1, r2} (4)
        assert GraphSimilarityMetric.jaccard(s1, s2) == pytest.approx(2.0 / 4.0)


class TestTopologicalBayesFilter:
    def test_initialization(self):
        """Initial belief must assign 1.0 to NEW_NODE (-1)."""
        filter_ = TopologicalBayesFilter()
        assert filter_.NEW_NODE == -1
        assert filter_.belief == {TopologicalBayesFilter.NEW_NODE: 1.0}
        assert filter_.new_node_prior == 0.1
        assert filter_.stay_prob == 0.6
        assert filter_.move_prob == 0.4

    def test_custom_parameters(self):
        filter_ = TopologicalBayesFilter(new_node_prior=0.2, stay_prob=0.5, move_prob=0.3)
        assert filter_.new_node_prior == 0.2
        assert filter_.stay_prob == 0.5
        assert filter_.move_prob == 0.3

    def test_predict_conservation_of_probability(self):
        """Probability sum must remain 1.0 after predict step."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        filter_.belief = {1: 0.5, 2: 0.4, filter_.NEW_NODE: 0.1}
        edges = [(1, 2)]
        
        filter_.predict(edges)
        
        assert sum(filter_.belief.values()) == pytest.approx(1.0)
        for p in filter_.belief.values():
            assert 0.0 <= p <= 1.0

    def test_predict_spreads_to_neighbors(self):
        """Predict step diffuses probability along topological edges."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        # Agent is 100% on node 1
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = [(1, 2), (1, 3)]
        
        filter_.predict(edges)
        
        # Expected unnormalized:
        # NEW_NODE: 0.1 (prior)
        # Node 1: 1.0 * 0.6 = 0.6
        # Node 2: 1.0 * (0.4 / 2) = 0.2
        # Node 3: 1.0 * (0.4 / 2) = 0.2
        # Total = 1.1 -> normalized by 1.1
        assert sum(filter_.belief.values()) == pytest.approx(1.0)
        assert filter_.belief[1] == pytest.approx(0.6 / 1.1)
        assert filter_.belief[2] == pytest.approx(0.2 / 1.1)
        assert filter_.belief[3] == pytest.approx(0.2 / 1.1)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.1 / 1.1)

    def test_predict_isolated_node_flows_to_new_node(self):
        """When a node has no neighbors, movement probability flows to NEW_NODE."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = []  # No edges
        
        filter_.predict(edges)
        
        # Expected unnormalized:
        # Node 1: 0.6
        # NEW_NODE: 0.1 (prior) + 0.4 (move without neighbors) = 0.5
        # Total = 1.1
        assert sum(filter_.belief.values()) == pytest.approx(1.0)
        assert filter_.belief[1] == pytest.approx(0.6 / 1.1)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.5 / 1.1)

    def test_dynamic_sync_transfer_probability(self):
        """When a new node appears in stored_states, NEW_NODE probability is transferred to it."""
        filter_ = TopologicalBayesFilter()
        assert filter_.belief == {filter_.NEW_NODE: 1.0}
        
        # GraphTracker newly added Node 1
        stored_states = {1: SemanticState(visible_objects={"A"})}
        obs = SemanticState(visible_objects={"A"})
        
        result = filter_.update(obs, stored_states)
        
        # Node 1 has likelihood = 1.0, NEW_NODE had 0.0 prob before emission
        # After emission & normalization, belief is concentrated on Node 1
        assert 1 in filter_.belief
        assert filter_.belief[1] == pytest.approx(1.0)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.0)
        assert sum(result.values()) == pytest.approx(1.0)

    def test_update_emission_jaccard_filtering(self):
        """Update step updates belief based on Jaccard similarity between observation and nodes."""
        filter_ = TopologicalBayesFilter()
        state_1 = SemanticState(visible_objects={"desk", "chair"})
        state_2 = SemanticState(visible_objects={"bed", "nightstand"})
        stored_states = {1: state_1, 2: state_2}
        
        # Prior belief: agent equally likely at Node 1 or Node 2
        filter_.belief = {1: 0.5, 2: 0.5, filter_.NEW_NODE: 0.0}
        
        # Observation perfectly matching Node 1
        obs = SemanticState(visible_objects={"desk", "chair"})
        filter_.update(obs, stored_states)
        
        # Jaccard(obs, Node 1) = 1.0, Jaccard(obs, Node 2) = 0.0
        assert filter_.belief[1] == pytest.approx(1.0)
        assert filter_.belief[2] == pytest.approx(0.0)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.0)
        assert sum(filter_.belief.values()) == pytest.approx(1.0)

    def test_update_empty_observation_noop(self):
        """Empty observation should return belief without changes."""
        filter_ = TopologicalBayesFilter()
        filter_.belief = {1: 0.8, 2: 0.2}
        
        empty_obs = SemanticState(visible_objects=set())
        result = filter_.update(empty_obs, {1: SemanticState(visible_objects={"A"})})
        
        assert result == {1: 0.8, 2: 0.2}
        assert filter_.belief == {1: 0.8, 2: 0.2}

    def test_normalize_fallback_on_zero_sum(self):
        """If total belief becomes zero, fallback to uniform distribution."""
        filter_ = TopologicalBayesFilter()
        belief_dict = {1: 0.0, 2: 0.0, -1: 0.0}
        filter_._normalize(belief_dict)
        
        assert sum(belief_dict.values()) == pytest.approx(1.0)
        assert belief_dict[1] == pytest.approx(1.0 / 3.0)
        assert belief_dict[2] == pytest.approx(1.0 / 3.0)
        assert belief_dict[-1] == pytest.approx(1.0 / 3.0)

    def test_predict_action_stay(self):
        """When executed_action is STAY, probability mostly remains at current node (stay_prob=0.95)."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = [(1, 2, "FORWARD")]
        
        filter_.predict(edges, executed_action="STAY")
        
        # Unnormalized: Node 1 = 0.95, NEW_NODE = 0.1 + 0.05 = 0.15. Total = 1.1
        assert 2 not in filter_.belief or filter_.belief.get(2, 0.0) == 0.0
        assert filter_.belief[1] == pytest.approx(0.95 / 1.1)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.15 / 1.1)

    def test_predict_action_congruent_routing(self):
        """When moving, congruent action edge receives 80% of move_prob and non-congruent receives 20%."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = [(1, 2, "FORWARD"), (1, 3, "TURN_RIGHT")]
        
        filter_.predict(edges, executed_action="FORWARD")
        
        # Unnormalized:
        # Node 1 (stay): 1.0 * 0.6 = 0.6
        # Node 2 (congruent FORWARD): 0.4 * 0.8 = 0.32
        # Node 3 (non-congruent): 0.4 * 0.2 = 0.08
        # NEW_NODE: 0.1 (prior)
        # Total = 0.6 + 0.32 + 0.08 + 0.1 = 1.1
        assert filter_.belief[2] == pytest.approx(0.32 / 1.1)
        assert filter_.belief[3] == pytest.approx(0.08 / 1.1)
        assert filter_.belief[1] == pytest.approx(0.6 / 1.1)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.1 / 1.1)

    def test_predict_action_unmatched_flows_to_new_node(self):
        """When action has no matching outgoing edges, transition flows mostly into NEW_NODE."""
        filter_ = TopologicalBayesFilter(new_node_prior=0.1, stay_prob=0.6, move_prob=0.4)
        filter_.belief = {1: 1.0, filter_.NEW_NODE: 0.0}
        edges = [(1, 2, "TURN_LEFT")]
        
        # Executing FORWARD, but only TURN_LEFT exists
        filter_.predict(edges, executed_action="FORWARD")
        
        # Unnormalized:
        # Node 1: 0.6
        # Node 2 (other): 0.4 * 0.2 = 0.08
        # NEW_NODE: 0.1 (prior) + 0.4 * 0.8 (unmatched action flow) = 0.42
        # Total = 1.1
        assert filter_.belief[2] == pytest.approx(0.08 / 1.1)
        assert filter_.belief[filter_.NEW_NODE] == pytest.approx(0.42 / 1.1)
        assert filter_.belief[1] == pytest.approx(0.6 / 1.1)
