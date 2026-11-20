# src/topological_filter.py
from typing import Dict, List, Tuple, Optional, Any
from core_types import SemanticState
from action_model import Action, QualitativeActionModel, discretize_command
from spatial_consistency import SpatialConsistencyValidator, is_relation_consistent

class GraphSimilarityMetric:
    @staticmethod
    def jaccard(state_a: SemanticState, state_b: SemanticState) -> float:
        """
        Computes the Jaccard Similarity Index between two SemanticStates:
        J(A, B) = |A cap B| / |A cup B|
        Intersection of unique semantic elements (objects + typed spatial relations) over union.

        Theoretical Justification:
          - Formal Distance Metric: d_J(A, B) = 1 - J(A, B) satisfies the triangle inequality.
          - Scale Invariance: Normalizes symmetrically across rooms with different numbers of landmarks.
          - High-Rate Efficiency: O(|A| + |B|) evaluation via hash sets, avoiding NP-complete Graph Edit Distance.
          - Mathematical Proof & Analysis:
            See `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Section 6.1).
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
    over the known topological nodes and a hypothetical NEW_NODE:
      Bel_t = [P(N_1), ..., P(N_K), P(N_new)]^T, where sum(P) = 1.0.

    Supports action-conditioned motion models (Mor & Indelman 2023; Thrun et al. 2005)
    and egocentric consistency gating (Freksa 1992).

    Threshold Justifications:
      - P(Z | N_new) = 0.30: Background likelihood (FAB-MAP Cummins & Newman 2008),
        preventing topological over-segmentation while enabling prompt frontier discovery.
      - Loop Closure Threshold (Bel(N_k) >= 0.70): Mathematically demands >82.4% set overlap
        under Jaccard algebra, setting an exceptionally stringent verification barrier under
        stochastic VLM noise (P_drop=15%, P_swap=8%).
      
    See complete mathematical derivations in:
      `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Sections 5 & 6).
    """
    NEW_NODE = -1

    def __init__(self, new_node_prior=0.1, stay_prob=0.6, move_prob=0.4, enable_gating: bool = True):
        self.belief: Dict[int, float] = {self.NEW_NODE: 1.0}
        self.new_node_prior = new_node_prior
        self.stay_prob = stay_prob
        self.move_prob = move_prob
        self.enable_gating = enable_gating
        self.last_inconsistencies: int = 0
        self.validator = SpatialConsistencyValidator()
        self.node_age: Dict[int, int] = {}

    def sync_nodes(self, stored_states: Dict[int, SemanticState]) -> None:
        """
        Synchronizes the discrete probability space with newly discovered nodes in GraphTracker,
        transferring the probability mass from NEW_NODE to the newly instantiated node ID.
        """
        for node_id in stored_states:
            if node_id not in self.belief:
                self.belief[node_id] = self.belief.get(self.NEW_NODE, 1.0)
                self.belief[self.NEW_NODE] = 0.0
                self.node_age[node_id] = 0

    def _compute_node_similarity(self, observation: SemanticState, node_state: SemanticState) -> float:
        """
        Computes the semantic similarity between the current camera frustum observation
        and a stored topological node signature using exact set Jaccard Similarity.
        """
        return GraphSimilarityMetric.jaccard(observation, node_state)

    def predict(
        self,
        edges_with_actions: List[Tuple[Any, ...]],
        executed_action: Optional[str] = None
    ):
        """
        Prediction Step: Diffuses probability based on qualitative movement actions.
        - If executed_action == 'STAY': stay probability is quasi-total (stay_prob = 0.95), no diffusion to neighbors.
        - If executed_action != 'STAY':
            - Outgoing edges matching executed_action receive the aligned share (0.8 of move_prob).
            - Non-matching outgoing edges receive residual diffusion (0.2 of move_prob / len(other_neighbors)).
            - If no matching edges exist in the action direction, transition flows naturally into NEW_NODE.
        - If executed_action is None: falls back to uniform diffusion over all neighbors (backward compatibility).
        """
        new_belief = {self.NEW_NODE: self.new_node_prior}
        
        if executed_action == Action.STAY.value or executed_action == "STAY":
            stay_prob = 0.95
            for node, prob in self.belief.items():
                if node == self.NEW_NODE:
                    continue
                new_belief[node] = new_belief.get(node, 0.0) + (prob * stay_prob)
                new_belief[self.NEW_NODE] += prob * (1.0 - stay_prob)
            self._normalize(new_belief)
            self.belief = new_belief
            return

        # Build adjacency maps: node -> list of (target_node, action)
        adjacency: Dict[int, List[Tuple[int, Optional[str]]]] = {}
        for edge in edges_with_actions:
            if len(edge) >= 3:
                u, v, act = edge[0], edge[1], edge[2]
                adjacency.setdefault(u, []).append((v, act))
            elif len(edge) == 2:
                u, v = edge[0], edge[1]
                adjacency.setdefault(u, []).append((v, None))
                adjacency.setdefault(v, []).append((u, None))

        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                continue

            # Base probability of staying in current node during movement
            new_belief[node] = new_belief.get(node, 0.0) + (prob * self.stay_prob)
            p_move = prob * self.move_prob

            outgoing = adjacency.get(node, [])
            if not outgoing:
                # Isolated node: movement transitions entirely into hypothesis NEW_NODE
                new_belief[self.NEW_NODE] += p_move
                continue

            if executed_action is None:
                # Legacy unconditioned diffusion across all neighbors
                p_spread = p_move / len(outgoing)
                for neighbor, _ in outgoing:
                    new_belief[neighbor] = new_belief.get(neighbor, 0.0) + p_spread
            else:
                congruent_neighbors = [target for target, act in outgoing if act == executed_action]
                other_neighbors = [target for target, act in outgoing if act != executed_action]

                if congruent_neighbors:
                    p_congruent = 0.8 * p_move
                    share = p_congruent / len(congruent_neighbors)
                    for target in congruent_neighbors:
                        new_belief[target] = new_belief.get(target, 0.0) + share

                    p_other = 0.2 * p_move
                    if other_neighbors:
                        share_other = p_other / len(other_neighbors)
                        for target in other_neighbors:
                            new_belief[target] = new_belief.get(target, 0.0) + share_other
                    else:
                        new_belief[self.NEW_NODE] += p_other
                else:
                    # No congruent edges along action: major portion flows into NEW_NODE discovery
                    if other_neighbors:
                        p_other = 0.2 * p_move
                        share_other = p_other / len(other_neighbors)
                        for target in other_neighbors:
                            new_belief[target] = new_belief.get(target, 0.0) + share_other
                        new_belief[self.NEW_NODE] += 0.8 * p_move
                    else:
                        new_belief[self.NEW_NODE] += p_move

        self._normalize(new_belief)
        self.belief = new_belief

    def update(
        self,
        observation: SemanticState,
        stored_states: Dict[int, SemanticState],
        previous_observation: Optional[SemanticState] = None,
        executed_action: Optional[str] = None
    ) -> Dict[int, float]:
        """
        Emission Step: Updates probabilities based on how well the current VLM 
        observation matches the stored semantic signatures using Jaccard Similarity,
        gated by qualitative spatial consistency penalty kappa in (0, 1.0].
        """
        if not observation.visible_objects:
            return self.belief

        # Synchronize any newly created nodes from GraphTracker
        self.sync_nodes(stored_states)
                
        # Calculate consistency penalty factor kappa based on Freksa (1992)
        inconsistencies = self.validator.count_inconsistencies(
            previous_observation,
            observation,
            executed_action
        )
        self.last_inconsistencies = inconsistencies
        kappa = self.validator.calculate_penalty(inconsistencies) if self.enable_gating else 1.0

        node_sims: Dict[int, float] = {}
        for node in self.belief:
            if node != self.NEW_NODE and node in stored_states:
                node_sims[node] = self._compute_node_similarity(observation, stored_states[node])
            elif node != self.NEW_NODE:
                node_sims[node] = 0.0

        new_belief = {}
        
        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                # Baseline emission probability for a new, unseen area, gated by consistency
                likelihood = 0.3 * (kappa if self.enable_gating else 1.0)
                new_belief[node] = prob * likelihood
            else:
                # Emission likelihood based on Graph Similarity and consistency gating
                raw_sim = node_sims.get(node, 0.0)
                likelihood = raw_sim * kappa
                # Relocalization / Loop Closure prior recovery when current view strongly matches a known place
                shared_cnt = len(observation.visible_objects.intersection(stored_states[node].visible_objects)) if node in stored_states else 0
                eff_prob = max(prob, 0.15) if (self.enable_gating and raw_sim >= 0.55 and shared_cnt >= 2) else prob
                new_belief[node] = eff_prob * likelihood
            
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
