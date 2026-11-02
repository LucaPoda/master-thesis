from typing import Dict, List, Tuple
from core_types import SemanticState

class GraphSimilarityMetric:
    @staticmethod
    def jaccard(state_a: SemanticState, state_b: SemanticState) -> float:
        """
        Computes the Jaccard Similarity Index between two SemanticStates.
        Intersection of objects and relations over the union.
        """
        obj_a = state_a.visible_objects
        obj_b = state_b.visible_objects
        
        # Convert to tuple for stable hashing
        rel_a = {(r.subject, r.relation, r.target) for r in state_a.relations}
        rel_b = {(r.subject, r.relation, r.target) for r in state_b.relations}
        
        set_a = obj_a.union(rel_a)
        set_b = obj_b.union(rel_b)
        
        if not set_a and not set_b:
            return 1.0  # Both empty scenes are identical
        if not set_a or not set_b:
            return 0.0
            
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        
        return intersection / union

class TopologicalBayesFilter:
    """
    A Discrete Bayesian Filter (HMM) maintaining a belief distribution 
    over the known topological nodes and a hypothetical NEW_NODE.
    """
    NEW_NODE = -1

    def __init__(self, new_node_prior=0.1, stay_prob=0.6, move_prob=0.4):
        self.belief: Dict[int, float] = {self.NEW_NODE: 1.0}
        self.new_node_prior = new_node_prior
        self.stay_prob = stay_prob
        self.move_prob = move_prob

    def predict(self, edges: List[Tuple[int, int]]):
        """
        Prediction Step: Diffuses probability based on movement likelihoods.
        Spreads belief to adjacent nodes and maintains a base probability for discovering a new node.
        """
        new_belief = {self.NEW_NODE: self.new_node_prior}
        
        # Build adjacency map
        adjacency = {}
        for edge in edges:
            u, v = edge
            adjacency.setdefault(u, []).append(v)
            adjacency.setdefault(v, []).append(u)

        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                continue

            # Probability of staying in the current topological node
            new_belief[node] = new_belief.get(node, 0.0) + (prob * self.stay_prob)

            # Probability of transitioning to adjacent nodes
            neighbors = adjacency.get(node, [])
            if neighbors:
                p_spread = (prob * self.move_prob) / len(neighbors)
                for neighbor in neighbors:
                    new_belief[neighbor] = new_belief.get(neighbor, 0.0) + p_spread
            else:
                # If no neighbors, the move probability flows to the NEW_NODE hypothesis
                new_belief[self.NEW_NODE] += (prob * self.move_prob)

        self._normalize(new_belief)
        self.belief = new_belief

    def update(self, observation: SemanticState, stored_states: Dict[int, SemanticState]) -> Dict[int, float]:
        """
        Emission Step: Updates probabilities based on how well the current VLM 
        observation matches the stored semantic signatures using Jaccard Similarity.
        """
        if not observation.visible_objects:
            return self.belief

        # =====================================================================
        # FIX: Sincronizzazione dinamica dello spazio delle probabilità.
        # Se il GraphTracker ha espanso il grafo creando un nuovo nodo,
        # lo integriamo nella Belief Distribution travasandogli la probabilità
        # che prima avevamo assegnato al "NEW_NODE".
        # =====================================================================
        for node_id in stored_states:
            if node_id not in self.belief:
                self.belief[node_id] = self.belief.get(self.NEW_NODE, 1.0)
                self.belief[self.NEW_NODE] = 0.0
                
        new_belief = {}
        
        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                # Baseline emission probability for a new, unseen area
                likelihood = 0.3 
            else:
                # Emission likelihood based on Graph Similarity
                likelihood = GraphSimilarityMetric.jaccard(observation, stored_states[node])
                
            new_belief[node] = prob * likelihood
            
        self._normalize(new_belief)
        self.belief = new_belief
        return self.belief

    def _normalize(self, belief_dict: Dict[int, float]):
        total = sum(belief_dict.values())
        if total > 0:
            for k in belief_dict.keys():
                belief_dict[k] /= total
        else:
            # Fallback to absolute uncertainty
            for k in belief_dict.keys():
                belief_dict[k] = 1.0 / len(belief_dict)