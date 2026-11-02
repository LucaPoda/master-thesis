# tests/test_visualizer_server.py
import pytest
import json
from agent_state import GraphTracker
from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter
from visualizer_server import GraphVisualizerBridge

class TestVisualizerServer:
    def setup_method(self):
        self.tracker = GraphTracker()
        self.bayes_filter = TopologicalBayesFilter()
        self.colors = {"A": "#ff0000", "B": "#00ff00"}
        
        # Add nodes and edge
        state_1 = SemanticState(visible_objects={"A", "B"}, relations={SpatialRelation("A", "left", "B")})
        state_2 = SemanticState(visible_objects={"B", "C"}, relations={SpatialRelation("B", "near", "C")})
        self.tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_1)
        self.tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, state_2, action="FORWARD")
        
        # Configure belief in filter
        self.bayes_filter.belief = {1: 0.2, 2: 0.8}
        
        self.bridge = GraphVisualizerBridge(
            tracker=self.tracker,
            config_colors=self.colors,
            bayes_filter=self.bayes_filter
        )

    def test_serialize_graph_format(self):
        serialized = self.bridge._serialize_graph()
        data = json.loads(serialized)
        
        assert "nodes" in data
        assert "edges" in data
        assert "colors" in data
        assert "telemetry" in data
        
        # Check node serialization with belief_prob and MAP detection
        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        assert 1 in nodes_by_id
        assert 2 in nodes_by_id
        assert nodes_by_id[2]["belief_prob"] == 0.8
        assert nodes_by_id[2]["is_current"] is True  # Node 2 is MAP estimate
        assert nodes_by_id[1]["is_current"] is False

        # Check edge serialization with action label and arrows
        assert len(data["edges"]) >= 1
        edge = data["edges"][0]
        assert edge["from"] == 1
        assert edge["to"] == 2
        assert edge["label"] == "FORWARD"
        assert edge["arrows"] == "to"
        assert edge["font"]["align"] == "middle"

    def test_update_telemetry(self):
        self.bridge.update_telemetry(
            current_action="TURN_LEFT",
            belief_entropy=1.58,
            permanence_objects=["A", "B"]
        )
        assert self.bridge.telemetry["current_action"] == "TURN_LEFT"
        assert pytest.approx(self.bridge.telemetry["belief_entropy"], abs=1e-2) == 1.58
        assert self.bridge.telemetry["permanence_objects"] == ["A", "B"]

        data = json.loads(self.bridge._serialize_graph())
        assert data["telemetry"]["current_action"] == "TURN_LEFT"
        assert pytest.approx(data["telemetry"]["belief_entropy"], abs=1e-2) == 1.58
        assert data["telemetry"]["permanence_objects"] == ["A", "B"]

    @pytest.mark.anyio
    async def test_get_root_route_serves_html(self):
        # Directly invoke the route handler
        route = next(r for r in self.bridge.app.routes if getattr(r, "path", None) == "/")
        response = await route.endpoint()
        html = response.body.decode("utf-8")
        assert "Semantic Graph Visualizer" in html
        assert "Live Telemetry" in html
        assert "network-container" in html
