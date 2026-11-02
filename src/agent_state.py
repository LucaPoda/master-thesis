from typing import Callable, Dict, Tuple, Any
from core_types import SemanticState
from topological_filter import TopologicalBayesFilter

class GraphTracker:
    def __init__(self):
        # Maps unique node IDs to their raw SemanticState
        self.node_states: Dict[int, SemanticState] = {}
        self.edges: set[Tuple[int, int]] = set()
        
        self.current_node_id: int | None = None
        self.node_counter: int = 0
        self.callbacks: list[Callable[[], None]] = []
        
        # Loop Closure thresholds
        self.loop_closure_threshold = 0.70

    def add_callback(self, callback: Callable[[], None]) -> None:
        self.callbacks.append(callback)

    def _notify(self) -> None:
        for cb in self.callbacks:
            cb()

    def update_state(self, prob_distribution: Dict[int, float], current_observation: SemanticState) -> bool:
        """
        Updates the graph based on the output of the TopologicalBayesFilter.
        Handles node expansion and loop closures autonomously.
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
            # Expansion: Create a new semantic node
            self.node_counter += 1
            target_id = self.node_counter
            self.node_states[target_id] = current_observation
            has_changed = True
        else:
            # Loop Closure / Localization
            if highest_prob >= self.loop_closure_threshold:
                target_id = best_node
                if target_id != self.current_node_id:
                    has_changed = True
            else:
                # Ambiguous state; remain at current node until confident
                target_id = self.current_node_id
                
        # Handle Edges creation if we transitioned
        if target_id is not None and self.current_node_id is not None and self.current_node_id != target_id:
            edge = tuple(sorted((self.current_node_id, target_id)))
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
                    "is_current": (nid == self.current_node_id)
                }
                for nid in self.node_states.keys()
            ],
            "edges": [
                {"from": e[0], "to": e[1], "id": f"{e[0]}-{e[1]}"} 
                for e in self.edges
            ]
        }