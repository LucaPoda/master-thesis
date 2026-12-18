# tests/test_agent_state.py
import pytest
import json
from agent_state import GraphTracker
from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter

@pytest.fixture
def tracker():
    return GraphTracker()

def test_initial_state(tracker):
    assert tracker.current_node_id is None
    assert len(tracker.node_states) == 0
    assert len(tracker.edges) == 0

def test_node_creation(tracker):
    state = SemanticState(visible_objects={"A", "B"})
    changed = tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state)
    
    assert changed is True
    assert tracker.current_node_id == 1
    assert len(tracker.node_states) == 1

def test_state_idempotency(tracker):
    # First state: discovery of Node 1
    state = SemanticState(visible_objects={"A"})
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state)
    
    # Identical consecutive state update: agent stays at Node 1 with high confidence
    changed = tracker.update_state({1: 1.0, TopologicalBayesFilter.NEW_NODE: 0.0}, SemanticState(visible_objects={"A"}))
    
    assert changed is False
    assert tracker.current_node_id == 1
    assert len(tracker.node_states) == 1
    assert len(tracker.edges) == 0

def test_transition_and_loops(tracker):
    state_A = SemanticState(visible_objects={"A"})
    state_B = SemanticState(visible_objects={"A", "B"})
    
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_A) # Enters Node 1
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_B) # Transitions to Node 2
    
    assert tracker.current_node_id == 2
    assert len(tracker.node_states) == 2
    assert len(tracker.edges) == 1
    assert (1, 2) in tracker.edges or (2, 1) in tracker.edges
    
    # Loop back to State A with high confidence in Node 1
    tracker.update_state({1: 0.9, TopologicalBayesFilter.NEW_NODE: 0.1}, SemanticState(visible_objects={"A"}))
    
    assert tracker.current_node_id == 1 # Re-visits Node 1
    assert len(tracker.node_states) == 2      # No new node created
    assert len(tracker.edges) == 2      # Directed edges (1 -> 2) and (2 -> 1)
    assert (1, 2) in tracker.edges and (2, 1) in tracker.edges

def test_observer_callbacks(tracker):
    callback_calls = []
    def dummy_callback():
        callback_calls.append("called")
        
    tracker.add_callback(dummy_callback)
    
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, SemanticState(visible_objects={"A"}))
    assert len(callback_calls) == 1
    
    tracker.update_state({1: 1.0}, SemanticState(visible_objects={"A"})) # Idempotent update
    assert len(callback_calls) == 1 # Should not fire callback
    
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, SemanticState(visible_objects={"B"})) # Transition
    assert len(callback_calls) == 2

def test_serialization(tracker):
    rel = SpatialRelation("A", "near", "B")
    state = SemanticState(visible_objects={"A", "B"}, relations={rel})
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state)
    
    data = tracker.get_graph_data()
    
    # Validate structure
    assert "nodes" in data
    assert "edges" in data
    assert len(data["nodes"]) == 1
    
    node = data["nodes"][0]
    assert node["id"] == 1
    assert set(node["objects"]) == {"A", "B"}
    assert "A_near_B" in node["relations"]
    
    # Ensure it is purely JSON serializable
    json_str = json.dumps(data)
    assert "A_near_B" in json_str

def test_different_relations_create_different_nodes(tracker):
    """Verify nodes diverge if relations change but objects remain identical."""
    state_1 = SemanticState(
        visible_objects={"A", "B"},
        relations={SpatialRelation("A", "left", "B")}
    )
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_1)
    
    state_2 = SemanticState(
        visible_objects={"A", "B"},
        relations={SpatialRelation("A", "right", "B")}
    )
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_2)
    
    # Assert they created two distinct nodes because the relations mutated the frozen key
    assert tracker.current_node_id == 2
    assert len(tracker.node_states) == 2
    assert len(tracker.edges) == 1
    assert (1, 2) in tracker.edges  # Verify directed/undirected edge

def test_relation_driven_loops(tracker):
    """Verify that alternating between two relational states loops correctly with undirected edges."""
    state_left = SemanticState(
        visible_objects={"A", "B"},
        relations={SpatialRelation("A", "left", "B")}
    )
    state_right = SemanticState(
        visible_objects={"A", "B"},
        relations={SpatialRelation("A", "right", "B")}
    )
    
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_left)  # Creates Node 1
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_right) # Creates Node 2 (Edge (1, 2))
    tracker.update_state({1: 0.9, TopologicalBayesFilter.NEW_NODE: 0.1}, state_left)  # Re-visits Node 1 (Reuses Edge (1, 2))
    
    assert tracker.current_node_id == 1
    assert len(tracker.node_states) == 2
    assert len(tracker.edges) == 2
    
    # Verify both directed edges (1 -> 2) and (2 -> 1) exist
    assert (1, 2) in tracker.edges and (2, 1) in tracker.edges

def test_action_typed_edges(tracker):
    """Verify edges record the action associated with the transition."""
    state_1 = SemanticState(visible_objects={"A"})
    state_2 = SemanticState(visible_objects={"B"})
    
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_1)
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_2, action="FORWARD")
    
    assert tracker.current_node_id == 2
    assert (1, 2, "FORWARD") in tracker.edges
    assert (1, 2) in tracker.edges
    
    graph_data = tracker.get_graph_data()
    assert len(graph_data["edges"]) == 1
    edge_entry = graph_data["edges"][0]
    assert edge_entry["from"] == 1
    assert edge_entry["to"] == 2
    assert edge_entry["action"] == "FORWARD"

def test_dynamic_consensus_signature(tracker):
    """Verify that transient noise is filtered out from the consensus state."""
    # First visit to Node 1: sees object A and a noisy transient artifact
    state_init = SemanticState(
        visible_objects={"desk", "ghost_artifact"},
        relations={SpatialRelation("desk", "near", "ghost_artifact")}
    )
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_init)
    assert tracker.current_node_id == 1
    
    # Subsequent 3 observations at Node 1: only "desk" is persistent
    for _ in range(3):
        tracker.update_state({1: 1.0}, SemanticState(visible_objects={"desk"}))
        
    consensus = tracker.get_consensus_state(1, threshold=0.3)
    # Total visits = 4. "desk" count = 4 (100%), "ghost_artifact" count = 1 (25% < 30%)
    assert "desk" in consensus.visible_objects
    assert "ghost_artifact" not in consensus.visible_objects
    assert len(consensus.relations) == 0
    
    # Synchronized node_states should also reflect consensus
    assert "ghost_artifact" not in tracker.node_states[1].visible_objects
