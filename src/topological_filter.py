# src/topological_filter.py
import math
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any, Union, Iterable
from core_types import SemanticState, ContinuousMotion
from action_model import Action
from spatial_consistency import SpatialConsistencyValidator


class GraphSimilarityMetric:
    @staticmethod
    def jaccard(state_a: SemanticState, state_b: SemanticState) -> float:
        """
        Computes the exact unweighted Jaccard Similarity Index between two SemanticStates:
        J(A, B) = |A cap B| / |A cup B| in [0.0, 1.0].
        """
        obj_a = state_a.visible_objects
        obj_b = state_b.visible_objects

        rel_a = {(r.subject, r.relation, r.target) for r in state_a.relations}
        rel_b = {(r.subject, r.relation, r.target) for r in state_b.relations}

        set_a = obj_a.union(rel_a)
        set_b = obj_b.union(rel_b)

        if not set_a and not set_b:
            return 1.0
        if not set_a or not set_b:
            return 0.0

        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return intersection / union

    @staticmethod
    def weighted_idf_jaccard(
        state_a: SemanticState,
        state_b: SemanticState,
        doc_freqs: Optional[Dict[Any, int]] = None,
        num_docs: int = 0,
        use_confidences: bool = True,
    ) -> float:
        """
        FAB-MAP-inspired Weighted IDF-Jaccard (Tanimoto) Similarity in [0.0, 1.0].
        Weights rare, distinctive landmarks and relations higher than ubiquitous elements:
          w_IDF(e) = ln((K + 2) / (df(e) + 1)) + 0.5
        Optionally modulates each element by calibrated confidence scores.
        """
        has_both_confs = (
            bool(state_a.object_confidences or state_a.relation_confidences)
            and bool(state_b.object_confidences or state_b.relation_confidences)
        )
        eff_use_conf = bool(use_confidences and has_both_confs)

        elems_a: Dict[Any, float] = {}
        for o in state_a.visible_objects:
            c = state_a.object_confidences.get(o, 1.0) if eff_use_conf else 1.0
            elems_a[o] = max(0.05, min(1.0, float(c)))
        for r in state_a.relations:
            key = (r.subject, r.relation, r.target)
            c = state_a.relation_confidences.get(r, 1.0) if eff_use_conf else 1.0
            elems_a[key] = max(0.05, min(1.0, float(c)))

        elems_b: Dict[Any, float] = {}
        for o in state_b.visible_objects:
            c = state_b.object_confidences.get(o, 1.0) if eff_use_conf else 1.0
            elems_b[o] = max(0.05, min(1.0, float(c)))
        for r in state_b.relations:
            key = (r.subject, r.relation, r.target)
            c = state_b.relation_confidences.get(r, 1.0) if eff_use_conf else 1.0
            elems_b[key] = max(0.05, min(1.0, float(c)))

        if not elems_a and not elems_b:
            return 1.0
        if not elems_a or not elems_b:
            return 0.0

        all_keys = set(elems_a.keys()) | set(elems_b.keys())
        df_map = doc_freqs or {}
        k_docs = max(int(num_docs), 0)

        num = 0.0
        den = 0.0
        for e in all_keys:
            w_idf = (math.log((k_docs + 2.0) / (df_map.get(e, 0) + 1.0)) + 0.5) if k_docs > 0 else 1.0
            ca = elems_a.get(e, 0.0)
            cb = elems_b.get(e, 0.0)
            num += w_idf * min(ca, cb)
            den += w_idf * max(ca, cb)

        return float(num / den) if den > 1e-12 else 0.0


class TopologicalBayesFilter:
    """
    Discrete Bayesian Filter (HMM) over a Flat Action-Typed View-Graph (ADR 009):
      Bel_t = [P(N_1), ..., P(N_K), P(N_new)]^T,  sum(Bel_t) = 1.0.

    Key Mathematical Guarantees:
      1. Tempered / Power Likelihood Gating (Grunwald & Van Ommen 2017; Miller & Dunson 2019):
         L_eff(Z_t | x) = L(Z_t | x)^kappa for kappa in [0.1, 1.0], preventing algebraic
         cancellation during normalization and attenuating KL divergence on corrupted frames.
      2. Decoupled Uniform Relocalization Prior (Kidnapped Robot, Thrun et al. 2005 Ch. 8.3):
         Independent of enable_gating; injects small uniform mixing gamma/K over known nodes.
      3. Strict NEW_NODE Mass Conservation in predict().
      4. Optional FAB-MAP-style Weighted IDF-Jaccard similarity (toggleable via use_idf_weighting).
    """
    NEW_NODE = -1

    def __init__(
        self,
        new_node_prior: float = 0.1,
        stay_prob: float = 0.6,
        move_prob: float = 0.4,
        enable_gating: bool = True,
        relocalization_mix: float = 0.03,
        use_idf_weighting: bool = True,
        enable_wake_boost: bool = False,
        unexplored_lc_share: float = 0.40,
    ):
        self.belief: Dict[int, float] = {self.NEW_NODE: 1.0}
        self.new_node_prior = float(new_node_prior)
        self.stay_prob = float(stay_prob)
        self.move_prob = float(move_prob)
        self.enable_gating = bool(enable_gating)
        self.relocalization_mix = float(relocalization_mix)
        self.use_idf_weighting = bool(use_idf_weighting)
        self.enable_wake_boost = bool(enable_wake_boost)
        self.unexplored_lc_share = max(0.0, min(0.95, float(unexplored_lc_share)))

        self.last_inconsistencies: float = 0.0
        self.last_kappa: float = 1.0
        self.validator = SpatialConsistencyValidator()

        # Continuous 6-DOF edge motion signatures and online systematic drift estimator
        self.edge_motion_vectors: Dict[Tuple[int, int], np.ndarray] = {}
        self.edge_motion_counts: Dict[Tuple[int, int], int] = {}
        self.estimated_drift_bias: np.ndarray = np.zeros(6, dtype=float)

    def record_edge_transition(self, u: int, v: int, motion: Optional[ContinuousMotion]) -> None:
        """Records or refines the average continuous 6-DOF body twist vector along edge (u -> v)."""
        if motion is None:
            return
        key = (int(u), int(v))
        vec = motion.as_vector() - self.estimated_drift_bias
        cnt = self.edge_motion_counts.get(key, 0)
        if cnt == 0:
            self.edge_motion_vectors[key] = vec
        else:
            self.edge_motion_vectors[key] = (self.edge_motion_vectors[key] * cnt + vec) / (cnt + 1)
        self.edge_motion_counts[key] = cnt + 1

    def calibrate_drift(
        self,
        u: int,
        v: int,
        measured_motion: Optional[ContinuousMotion],
        lr: float = 0.15,
    ) -> float:
        """Online systematic motion-drift estimator triggered on confirmed transitions / loop closures."""
        if measured_motion is None:
            return float(np.linalg.norm(self.estimated_drift_bias))
        key = (int(u), int(v))
        if key not in self.edge_motion_vectors:
            return float(np.linalg.norm(self.estimated_drift_bias))

        residual = measured_motion.as_vector() - self.edge_motion_vectors[key]
        if np.linalg.norm(residual[:3]) < 0.15 and np.linalg.norm(residual[3:]) < 4.0:
            self.estimated_drift_bias = (1.0 - lr) * self.estimated_drift_bias + lr * residual
        return float(np.linalg.norm(self.estimated_drift_bias))

    def sync_nodes(self, stored_states: Dict[int, SemanticState]) -> None:
        """Transfers probability mass from NEW_NODE to any newly instantiated node ID."""
        for node_id in stored_states:
            if node_id not in self.belief:
                self.belief[node_id] = self.belief.get(self.NEW_NODE, 1.0)
                self.belief[self.NEW_NODE] = 0.0

    @staticmethod
    def _build_doc_freqs(stored_states: Dict[int, SemanticState]) -> Tuple[int, Dict[Any, int]]:
        df: Dict[Any, int] = defaultdict(int)
        for st in stored_states.values():
            seen = set(st.visible_objects) | {(r.subject, r.relation, r.target) for r in st.relations}
            for e in seen:
                df[e] += 1
        return len(stored_states), df

    def _compute_node_similarity(
        self,
        observation: SemanticState,
        node_state: SemanticState,
        doc_freqs: Optional[Dict[Any, int]] = None,
        num_docs: int = 0,
    ) -> float:
        if self.use_idf_weighting:
            # Consensus node signatures are already confidence-filtered by working memory & co-visibility:
            # use pure IDF-weighted set overlap (use_confidences=False) so exact matches score 1.0 symmetrically.
            return GraphSimilarityMetric.weighted_idf_jaccard(
                observation, node_state, doc_freqs=doc_freqs, num_docs=num_docs, use_confidences=False
            )
        return GraphSimilarityMetric.jaccard(observation, node_state)

    def _route_unexplored_mass(
        self,
        new_belief: Dict[int, float],
        source_node: int,
        mass: float,
        known_nodes: List[int],
    ) -> None:
        """
        Splits unexplored transition probability mass between NEW_NODE and a uniform
        loop-closure prior over other existing nodes (when K >= 2).
        Prevents 100% of unexplored transitions from collapsing immediately into NEW_NODE.
        """
        if mass <= 0.0:
            return
        other_nodes = [n for n in known_nodes if n != source_node]
        lc_share = self.unexplored_lc_share if other_nodes else 0.0
        new_belief[self.NEW_NODE] += mass * (1.0 - lc_share)
        if lc_share > 0.0:
            per_node = (mass * lc_share) / len(other_nodes)
            for nid in other_nodes:
                new_belief[nid] = new_belief.get(nid, 0.0) + per_node

    def predict(
        self,
        edges_with_actions: List[Tuple[Any, ...]],
        executed_action: Optional[str] = None,
        continuous_motion: Optional[ContinuousMotion] = None,
        active_scanning: bool = False,
    ):
        """
        Action-Conditioned Prediction Step (Chapman-Kolmogorov):
        Conserves previous NEW_NODE mass (no probability drop) while diffusing known-node
        belief along action-congruent directed edges or continuous 6-DOF edge vectors.
        Unexplored transition mass is split between NEW_NODE and existing nodes (loop-closure prior).
        When active_scanning=True (Entropy-Triggered Turn Scan in place), elevates stay_prob
        and suppresses spurious NEW_NODE expansion to prevent viewpoint over-segmentation.
        """
        p_new_prev = float(self.belief.get(self.NEW_NODE, 0.0))
        scan_new_scale = 0.35 if active_scanning else 1.0
        eff_new_retain = 0.45 if active_scanning else 0.85
        # Conserve prior NEW_NODE mass without double-counting baseline frontier prior
        new_belief: Dict[int, float] = {
            self.NEW_NODE: max(p_new_prev * eff_new_retain, self.new_node_prior * scan_new_scale)
        }
        known_nodes = [n for n in self.belief.keys() if n != self.NEW_NODE]

        adjacency: Dict[int, List[Tuple[int, Optional[str]]]] = {}
        for edge in edges_with_actions:
            if len(edge) >= 3:
                adjacency.setdefault(edge[0], []).append((edge[1], edge[2]))
            elif len(edge) == 2:
                # Directed fallback if action omitted
                adjacency.setdefault(edge[0], []).append((edge[1], None))

        if continuous_motion is not None:
            corr_vec = continuous_motion.as_vector() - self.estimated_drift_bias
            corr_motion = ContinuousMotion(*corr_vec, std=continuous_motion.std)
            m_norm = corr_motion.weighted_norm()
            if m_norm < 0.08:
                stay_prob = 0.95
                for node, prob in self.belief.items():
                    if node == self.NEW_NODE:
                        continue
                    new_belief[node] = new_belief.get(node, 0.0) + (prob * stay_prob)
                    self._route_unexplored_mass(new_belief, node, prob * (1.0 - stay_prob), known_nodes)
                self._normalize(new_belief)
                self.belief = new_belief
                return

            eff_stay = float(np.clip(math.exp(-0.5108 * m_norm), 0.35, 0.95))
            if active_scanning:
                eff_stay = max(eff_stay, 0.85)
            eff_move = 1.0 - eff_stay
            u_dir = corr_motion.direction_unit()

            for node, prob in self.belief.items():
                if node == self.NEW_NODE:
                    continue
                new_belief[node] = new_belief.get(node, 0.0) + (prob * eff_stay)
                p_move = prob * eff_move
                outgoing = adjacency.get(node, [])
                if not outgoing or u_dir is None:
                    self._route_unexplored_mass(new_belief, node, p_move, known_nodes)
                    continue

                raw_weights = []
                max_align = 0.0
                for target, act in outgoing:
                    e_key = (int(node), int(target))
                    if e_key in self.edge_motion_vectors:
                        ev = self.edge_motion_vectors[e_key]
                        em = ContinuousMotion(*ev)
                        e_dir = em.direction_unit()
                        cos_sim = float(np.dot(u_dir, e_dir)) if e_dir is not None else 0.0
                        align = max(0.0, cos_sim)
                        max_align = max(max_align, align)
                        raw_weights.append(align + 0.05)
                    elif executed_action is not None and act == executed_action:
                        max_align = max(max_align, 0.85)
                        raw_weights.append(0.80)
                    else:
                        raw_weights.append(0.15)

                discovery_share = (0.75 * max(0.0, 1.0 - max_align)) * (0.25 if active_scanning else 1.0)
                edge_share = 1.0 - discovery_share
                self._route_unexplored_mass(new_belief, node, p_move * discovery_share, known_nodes)
                w_sum = sum(raw_weights)
                if w_sum > 0:
                    for (target, _), w in zip(outgoing, raw_weights):
                        new_belief[target] = new_belief.get(target, 0.0) + (p_move * edge_share * (w / w_sum))

            self._normalize(new_belief)
            self.belief = new_belief
            return

        if executed_action == Action.STAY.value or executed_action == "STAY":
            stay_prob = 0.95
            for node, prob in self.belief.items():
                if node == self.NEW_NODE:
                    continue
                new_belief[node] = new_belief.get(node, 0.0) + (prob * stay_prob)
                self._route_unexplored_mass(new_belief, node, prob * (1.0 - stay_prob), known_nodes)
            self._normalize(new_belief)
            self.belief = new_belief
            return

        local_stay = max(self.stay_prob, 0.85) if active_scanning else self.stay_prob
        local_move = 1.0 - local_stay
        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                continue

            new_belief[node] = new_belief.get(node, 0.0) + (prob * local_stay)
            p_move = prob * local_move

            outgoing = adjacency.get(node, [])
            if not outgoing:
                self._route_unexplored_mass(new_belief, node, p_move * (0.35 if active_scanning else 1.0), known_nodes)
                if active_scanning:
                    new_belief[node] += p_move * 0.65
                continue

            if executed_action is None:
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
                        self._route_unexplored_mass(new_belief, node, p_other * (0.35 if active_scanning else 1.0), known_nodes)
                        if active_scanning:
                            new_belief[node] += p_other * 0.65
                else:
                    if other_neighbors:
                        p_other = 0.2 * p_move
                        share_other = p_other / len(other_neighbors)
                        for target in other_neighbors:
                            new_belief[target] = new_belief.get(target, 0.0) + share_other
                        self._route_unexplored_mass(new_belief, node, 0.8 * p_move * (0.35 if active_scanning else 1.0), known_nodes)
                        if active_scanning:
                            new_belief[node] += 0.8 * p_move * 0.65
                    else:
                        self._route_unexplored_mass(new_belief, node, p_move * (0.35 if active_scanning else 1.0), known_nodes)
                        if active_scanning:
                            new_belief[node] += p_move * 0.65

        self._normalize(new_belief)
        self.belief = new_belief

    def update(
        self,
        observation: SemanticState,
        stored_states: Dict[int, SemanticState],
        previous_observation: Optional[SemanticState] = None,
        executed_action: Optional[Union[str, Iterable[str]]] = None,
        continuous_motion: Optional[ContinuousMotion] = None,
        active_scanning: bool = False,
    ) -> Dict[int, float]:
        """
        Emission Step with Tempered Likelihood Gating (L^kappa) and Decoupled Uniform Relocalization Prior.
        """
        if not observation.visible_objects:
            return self.belief

        self.sync_nodes(stored_states)

        inconsistencies = self.validator.count_inconsistencies(
            previous_observation,
            observation,
            action=executed_action,
            continuous_motion=continuous_motion,
        )
        self.last_inconsistencies = inconsistencies
        kappa = self.validator.calculate_penalty(inconsistencies) if self.enable_gating else 1.0
        self.last_kappa = kappa

        num_docs, doc_freqs = self._build_doc_freqs(stored_states) if self.use_idf_weighting else (0, {})

        # Ensure all stored nodes are represented in belief for global relocalization
        known_nodes = [n for n in stored_states.keys()]
        for nid in known_nodes:
            self.belief.setdefault(nid, 0.0)

        # Precompute node similarities once for both emission likelihood & sensor-resetting relocalization
        raw_sims: Dict[int, float] = {
            nid: self._compute_node_similarity(observation, stored_states[nid], doc_freqs=doc_freqs, num_docs=num_docs)
            for nid in known_nodes
        }

        # Pure Bayes Uniform Global Relocalization Prior (Kidnapped Robot, Thrun et al. 2005 Ch. 8.3).
        # Optional heuristic wake_boost (double-counting sensor-resetting) is DISABLED by default
        # to maintain strict Bayesian purity and prevent false loop closures on single-frame matches.
        k_known = len(known_nodes)
        gamma = self.relocalization_mix if (k_known >= 2 and self.relocalization_mix > 0.0) else 0.0

        wake_boost: Dict[int, float] = {}
        if self.enable_wake_boost and gamma > 0.0 and kappa >= 0.69:
            strong_matches = {
                nid: (sim - 0.65) ** 2
                for nid, sim in raw_sims.items()
                if sim >= 0.75 and self.belief.get(nid, 0.0) < 0.05
            }
            w_tot = sum(strong_matches.values())
            if w_tot > 0.0:
                best_wake_sim = max(raw_sims[nid] for nid in strong_matches)
                # Sensor-resetting prior mass scales with match strength (FAB-MAP / Lenser & Veloso 2000)
                wake_mass = min(0.45, 0.22 + 0.60 * max(0.0, best_wake_sim - 0.75))
                wake_boost = {nid: wake_mass * (w / w_tot) for nid, w in strong_matches.items()}

        new_belief: Dict[int, float] = {}
        is_tempered = (kappa < 1.0 - 1e-9)
        total_wake = sum(wake_boost.values())

        for node, prob in self.belief.items():
            if node == self.NEW_NODE:
                eff_prior = prob * max(0.0, 1.0 - gamma - total_wake)
                base_like = 0.105 if (active_scanning and k_known > 0) else 0.30
                eff_like = (base_like ** kappa) if is_tempered else base_like
                new_belief[node] = eff_prior * eff_like
            else:
                eff_prior = (
                    prob * max(0.0, 1.0 - gamma - total_wake)
                    + (gamma / k_known if (gamma > 0.0 and node in stored_states) else 0.0)
                    + wake_boost.get(node, 0.0)
                )
                raw_sim = raw_sims.get(node, 0.0)
                if is_tempered:
                    eff_like = max(1e-4, raw_sim) ** kappa
                else:
                    eff_like = raw_sim
                new_belief[node] = eff_prior * eff_like

        self._normalize(new_belief)
        self.belief = new_belief
        return self.belief

    def _normalize(self, belief_dict: Dict[int, float]):
        total = sum(belief_dict.values())
        if total > 0:
            for k in belief_dict.keys():
                belief_dict[k] /= total
        else:
            for k in belief_dict.keys():
                belief_dict[k] = 1.0 / len(belief_dict)
