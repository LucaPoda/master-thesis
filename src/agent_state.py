# src/agent_state.py
from typing import Callable, Dict, Tuple, Any, Optional, Set, List
from collections import defaultdict
from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter

class EdgeSet(set):
    """
    A specialized set for topological edges supporting both action-typed directed
    edges (from_node, to_node, action) and backward-compatible lookups for (u, v).
    """
    def add(self, item: Tuple[Any, ...]) -> None:
        if isinstance(item, tuple) and len(item) == 2:
            item = (item[0], item[1], None)
        super().add(item)

    def __contains__(self, item: Any) -> bool:
        if super().__contains__(item):
            return True
        if isinstance(item, tuple):
            if len(item) == 2:
                u, v = item
                for e in self:
                    if len(e) >= 2 and ((e[0] == u and e[1] == v) or (e[0] == v and e[1] == u)):
                        return True
            elif len(item) == 3:
                u, v, act = item
                for e in self:
                    if len(e) >= 3 and e[0] == u and e[1] == v:
                        if act is None or e[2] is None or e[2] == act:
                            return True
        return False

class GraphTracker:
    """
    Topological Scene Graph Tracker for Pure Metric-Free SLAM.
    Maintains:
      - Topological Nodes (discrete invariant places with dynamic consensus semantic signatures).
      - Action-Typed Directed Edges: (from_node, to_node, action) capturing causal transitions.
      - Discrete Loop Closure Detection: Triggered when posterior belief Bel(N_k) >= 0.70.
      
    Theoretical Justification:
      Replaces continuous metric pose-graphs with a topological cognitive map.
      The threshold 0.70 guarantees >= 82.4% semantic overlap under Jaccard set theory,
      preventing perceptual aliasing and false topological merges.
      See `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Sections 5 & 6).
    """
    def __init__(self, consensus_threshold: float = 0.3, consolidate_turns: bool = True):
        # Maps unique node IDs to their consensus SemanticState
        self.node_states: Dict[int, SemanticState] = {}
        self.edges: EdgeSet = EdgeSet()
        
        self.current_node_id: Optional[int] = None
        self.node_counter: int = 0
        self.callbacks: List[Callable[[], None]] = []
        
        # Loop Closure and Consensus thresholds
        self.loop_closure_threshold = 0.70
        self.consensus_threshold = consensus_threshold
        self.consolidate_turns = consolidate_turns

        # Evidence accumulators for dynamic node consensus signature
        self.node_visit_counts: Dict[int, int] = defaultdict(int)
        self.node_object_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.node_relation_counts: Dict[int, Dict[SpatialRelation, int]] = defaultdict(lambda: defaultdict(int))

    def add_callback(self, callback: Callable[[], None]) -> None:
        self.callbacks.append(callback)

    def _notify(self) -> None:
        for cb in self.callbacks:
            cb()

    def _record_evidence(self, node_id: int, observation: SemanticState) -> None:
        """Accumulates observed objects and relations for dynamic consensus filtering."""
        self.node_visit_counts[node_id] += 1
        for obj in observation.visible_objects:
            self.node_object_counts[node_id][obj] += 1
        for rel in observation.relations:
            self.node_relation_counts[node_id][rel] += 1

    def get_consensus_state(self, node_id: int, threshold: Optional[float] = None) -> SemanticState:
        """
        Returns the consensus SemanticState of a node, keeping only objects and relations
        whose co-visibility frequency meets or exceeds the threshold.
        """
        if node_id not in self.node_visit_counts or self.node_visit_counts[node_id] == 0:
            return self.node_states.get(node_id, SemanticState(set(), set()))

        min_th = self.consensus_threshold if threshold is None else threshold
        total_visits = self.node_visit_counts[node_id]

        consensus_objects = {
            obj for obj, count in self.node_object_counts[node_id].items()
            if (count / total_visits) >= min_th
        }
        consensus_relations = {
            rel for rel, count in self.node_relation_counts[node_id].items()
            if (count / total_visits) >= min_th
        }
        return SemanticState(visible_objects=consensus_objects, relations=consensus_relations)

    def update_state(
        self,
        prob_distribution: Dict[int, float],
        current_observation: SemanticState,
        action: Optional[str] = None
    ) -> bool:
        """
        Updates the graph based on the output of the TopologicalBayesFilter.
        Handles node expansion and loop closures autonomously, recording action-typed edges
        and updating the consensus signature of visited nodes.
        Returns True if the structural graph/state has changed.
        """
        if not prob_distribution:
            return False

        # Find the Most Probable Node (MAP estimate)
        best_node = max(prob_distribution, key=prob_distribution.get)
        highest_prob = prob_distribution[best_node]
        
        has_changed = False
        target_id = None

        if best_node == TopologicalBayesFilter.NEW_NODE:
            if (
                self.consolidate_turns
                and self.current_node_id is not None
                and action in ("TURN_LEFT", "TURN_RIGHT", "STAY")
            ):
                # In-place rotation or stationary scan: consolidate omnidirectional view into current place node
                target_id = self.current_node_id
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)
            elif self.current_node_id is None or highest_prob >= 0.35:
                # Expansion: Create a new semantic node upon translational frontier discovery
                self.node_counter += 1
                target_id = self.node_counter
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)
                has_changed = True
            else:
                # Ambiguous state: remain at current node
                target_id = self.current_node_id
                if target_id is not None:
                    self._record_evidence(target_id, current_observation)
                    self.node_states[target_id] = self.get_consensus_state(target_id)
        else:
            # Loop Closure / Localization
            if highest_prob >= self.loop_closure_threshold:
                target_id = best_node
                if target_id != self.current_node_id:
                    has_changed = True
            else:
                # Ambiguous state; remain at current node until confident
                target_id = self.current_node_id

            if target_id is not None:
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)
                
        # Handle Edges creation if we transitioned
        if target_id is not None and self.current_node_id is not None and self.current_node_id != target_id:
            if action is None:
                # Backward-compatible undirected connection
                if (self.current_node_id, target_id) not in self.edges:
                    self.edges.add((self.current_node_id, target_id, None))
                    has_changed = True
            else:
                # Directed action-typed edge
                edge = (self.current_node_id, target_id, action)
                if edge not in self.edges:
                    self.edges.add(edge)
                    has_changed = True
            
        if self.current_node_id != target_id:
            self.current_node_id = target_id
            has_changed = True
            
        if has_changed:
            self._notify()

        return has_changed

    def get_graph_data(self) -> dict:
        return {
            "nodes": [
                {
                    "id": nid,
                    "label": f"Node {nid}",
                    "objects": list(self.node_states[nid].visible_objects),
                    "relations": [f"{r.subject}_{r.relation}_{r.target}" for r in self.node_states[nid].relations],
                    "is_current": (nid == self.current_node_id),
                    "visit_count": self.node_visit_counts.get(nid, 1)
                }
                for nid in self.node_states.keys()
            ],
            "edges": [
                {
                    "from": e[0],
                    "to": e[1],
                    "action": e[2] if len(e) > 2 else None,
                    "id": f"{e[0]}-{e[1]}"
                } 
                for e in self.edges
            ]
        }
