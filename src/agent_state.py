# src/agent_state.py
from typing import Callable, Dict, Tuple, Any, Optional, Set, List, Sequence
from collections import defaultdict
from core_types import SemanticState, SpatialRelation
from topological_filter import TopologicalBayesFilter


class EdgeSet(set):
    """
    Directed action-typed edge container storing triples (from_node, to_node, action).
    Supports directed lookups `(u, v)` and `(u, v, action)`.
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
                    if len(e) >= 2 and e[0] == u and e[1] == v:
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
    Flat Action-Typed View-Graph Tracker for Pure Metric-Free SLAM (ADR 009 & ADR 010).

    Maintains:
      - Viewpoint-dependent Topological Nodes with Dynamic Consensus Semantic Signatures.
      - Directed Action-Typed Edges: (from_node, to_node, action).
      - Terminal Blocked Action Slots: blocked_actions[node_id] for environment-agnostic
        Action-Frontier Expansion (ADR 010).
      - Discrete Loop Closure Detection: triggered when posterior belief Bel(N_k) >= 0.70.
    """

    def __init__(
        self,
        consensus_threshold: float = 0.30,
        consolidate_turns: bool = False,
        consensus_ema_alpha: Optional[float] = 0.20,
    ):
        self.node_states: Dict[int, SemanticState] = {}
        self.edges: EdgeSet = EdgeSet()

        self.current_node_id: Optional[int] = None
        self.node_counter: int = 0
        self.callbacks: List[Callable[[], None]] = []

        self.loop_closure_threshold = 0.70
        self.consensus_threshold = float(consensus_threshold)
        self.consolidate_turns = bool(consolidate_turns)
        self.consensus_ema_alpha: Optional[float] = (
            None if consensus_ema_alpha is None else float(consensus_ema_alpha)
        )

        # Evidence accumulators for dynamic node consensus signature (counts + adaptive EMA forgetting)
        self.node_visit_counts: Dict[int, int] = defaultdict(int)
        self.node_object_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.node_relation_counts: Dict[int, Dict[SpatialRelation, int]] = defaultdict(lambda: defaultdict(int))
        self.node_object_ema: Dict[int, Dict[str, float]] = defaultdict(dict)
        self.node_relation_ema: Dict[int, Dict[SpatialRelation, float]] = defaultdict(dict)

        # Terminal physical boundary slots per node (ADR 010: e.g. (node_id, "FORWARD") -> BLOCKED)
        self.blocked_actions: Dict[int, Set[str]] = defaultdict(set)
        # Topological transition visit counts for anti-bouncer frontier novelty exploration
        self.edge_visit_counts: Dict[Tuple[int, str], int] = defaultdict(int)
        self.action_targets: Dict[Tuple[int, str], int] = {}

    def add_callback(self, callback: Callable[[], None]) -> None:
        self.callbacks.append(callback)

    def _notify(self) -> None:
        for cb in self.callbacks:
            cb()

    def mark_action_blocked(self, node_id: Optional[int], action: str) -> None:
        """Marks an outgoing action from node_id as a terminal physical boundary (BLOCKED)."""
        if node_id is None:
            return
        self.blocked_actions[int(node_id)].add(str(action))

    def is_action_blocked(self, node_id: Optional[int], action: str) -> bool:
        if node_id is None:
            return False
        return str(action) in self.blocked_actions.get(int(node_id), set())

    def get_explored_actions(self, node_id: Optional[int]) -> Set[str]:
        """Returns all outgoing action labels already traversed from node_id."""
        if node_id is None:
            return set()
        nid = int(node_id)
        return {str(e[2]) for e in self.edges if len(e) >= 3 and e[0] == nid and e[2] is not None}

    def get_unexplored_actions(
        self,
        node_id: Optional[int],
        candidate_actions: Sequence[str] = ("FORWARD", "TURN_LEFT", "TURN_RIGHT"),
    ) -> List[str]:
        """
        Returns candidate actions from node_id that have neither an outgoing edge
        nor a terminal BLOCKED boundary mark (Dudek et al. 1991; Kuipers 2000).
        """
        if node_id is None:
            return list(candidate_actions)
        explored = self.get_explored_actions(node_id)
        blocked = self.blocked_actions.get(int(node_id), set())
        return [a for a in candidate_actions if a not in explored and a not in blocked]

    def get_frontier_action_scores(
        self,
        node_id: Optional[int],
        candidate_actions: Sequence[str] = ("FORWARD", "TURN_LEFT", "TURN_RIGHT"),
        blocked_local: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Metric-free Visit-Count Penalty + Target Frontier Novelty scoring (Thrun 1992; Kuipers 2000).
        Ranks viable actions from node_id so unexplored slots score highest and repeatedly traversed
        corridor edges incur a progressive visit penalty to eliminate 'Bouncer' oscillation.
        """
        if node_id is None:
            return [(a, 10.5 if a == "FORWARD" else 10.0) for a in candidate_actions if not (blocked_local and a in blocked_local)]

        nid = int(node_id)
        explored = self.get_explored_actions(nid)
        blocked = self.blocked_actions.get(nid, set()) | (blocked_local or set())
        scored: List[Tuple[str, float]] = []

        for act in candidate_actions:
            if act in blocked:
                continue
            vis_cnt = self.edge_visit_counts.get((nid, act), 0)
            if act == "FORWARD":
                if act not in explored and vis_cnt == 0:
                    # Unblocked fresh forward expansion takes priority over spinning in place
                    score = 12.0
                else:
                    tgt = self.action_targets.get((nid, act))
                    if tgt is None:
                        for e in self.edges:
                            if len(e) >= 3 and e[0] == nid and e[2] == act:
                                tgt = int(e[1])
                                break
                    target_novelty = 2.0 * len(self.get_unexplored_actions(tgt)) if tgt is not None else 0.0
                    target_visit_pen = 0.5 * self.node_visit_counts.get(tgt, 0) if tgt is not None else 0.0
                    self_loop_pen = 2.0 if tgt == nid else 0.0
                    # Penalize repeated corridor traversals (vis_cnt >= 2) below unexplored turns
                    edge_pen = 3.0 * vis_cnt
                    mom_bonus = 2.0 if vis_cnt == 1 else 0.0
                    score = 8.0 + target_novelty + mom_bonus - edge_pen - target_visit_pen - self_loop_pen
            elif act not in explored and vis_cnt == 0:
                score = 10.1
            else:
                tgt = self.action_targets.get((nid, act))
                if tgt is None:
                    for e in self.edges:
                        if len(e) >= 3 and e[0] == nid and e[2] == act:
                            tgt = int(e[1])
                            break
                target_novelty = 2.5 * len(self.get_unexplored_actions(tgt)) if tgt is not None else 0.0
                target_visit_pen = 0.45 * self.node_visit_counts.get(tgt, 0) if tgt is not None else 0.0
                edge_pen = 2.0 * vis_cnt
                score = 5.0 + target_novelty - edge_pen - target_visit_pen
            scored.append((act, float(score)))

        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored

    def get_document_frequencies(self) -> Tuple[int, Dict[Any, int]]:
        """Computes document frequencies of objects and relations across all known nodes for IDF."""
        df: Dict[Any, int] = defaultdict(int)
        for st in self.node_states.values():
            seen = set(st.visible_objects) | {(r.subject, r.relation, r.target) for r in st.relations}
            for e in seen:
                df[e] += 1
        return len(self.node_states), df

    def _record_evidence(self, node_id: int, observation: SemanticState) -> None:
        """
        Accumulates observed objects and relations for dynamic consensus filtering.
        Uses capped-step EMA forgetting (alpha_t = max(alpha_min, 1 / visits)) so:
          - Early visits compute the exact unbiased sample mean;
          - Mature nodes retain constant responsiveness to dynamically relocated/removed objects.
        """
        self.node_visit_counts[node_id] += 1
        visits = self.node_visit_counts[node_id]

        obs_objs = observation.visible_objects
        obs_rels = observation.relations
        for obj in obs_objs:
            self.node_object_counts[node_id][obj] += 1
        for rel in obs_rels:
            self.node_relation_counts[node_id][rel] += 1

        if self.consensus_ema_alpha is not None:
            alpha = max(self.consensus_ema_alpha, 1.0 / float(visits))
            obj_ema = self.node_object_ema[node_id]
            for obj in list(obj_ema.keys()):
                new_val = (1.0 - alpha) * obj_ema[obj] + (alpha if obj in obs_objs else 0.0)
                if new_val < 1e-3:
                    del obj_ema[obj]
                else:
                    obj_ema[obj] = new_val
            for obj in obs_objs:
                if obj not in obj_ema:
                    obj_ema[obj] = 1.0 if visits == 1 else alpha

            rel_ema = self.node_relation_ema[node_id]
            for rel in list(rel_ema.keys()):
                new_val = (1.0 - alpha) * rel_ema[rel] + (alpha if rel in obs_rels else 0.0)
                if new_val < 1e-3:
                    del rel_ema[rel]
                else:
                    rel_ema[rel] = new_val
            for rel in obs_rels:
                if rel not in rel_ema:
                    rel_ema[rel] = 1.0 if visits == 1 else alpha

    def get_consensus_state(self, node_id: int, threshold: Optional[float] = None) -> SemanticState:
        """
        Returns the consensus SemanticState of a node, keeping only objects and relations
        whose EMA presence score (or cumulative frequency if EMA is disabled) meets or exceeds threshold.
        """
        if node_id not in self.node_visit_counts or self.node_visit_counts[node_id] == 0:
            return self.node_states.get(node_id, SemanticState(set(), set()))

        min_th = self.consensus_threshold if threshold is None else threshold
        if self.consensus_ema_alpha is not None and (node_id in self.node_object_ema or node_id in self.node_relation_ema):
            consensus_objects = {
                obj for obj, score in self.node_object_ema[node_id].items()
                if score >= min_th
            }
            consensus_relations = {
                rel for rel, score in self.node_relation_ema[node_id].items()
                if score >= min_th
            }
            return SemanticState(visible_objects=consensus_objects, relations=consensus_relations)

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
        action: Optional[str] = None,
        active_scanning: bool = False,
    ) -> bool:
        """
        Updates the flat View-Graph based on the output of TopologicalBayesFilter.
        Handles node expansion, loop closures, action-typed directed edges, and consensus signatures.
        """
        if not prob_distribution:
            return False

        best_node = max(prob_distribution, key=prob_distribution.get)
        highest_prob = prob_distribution[best_node]
        spawn_threshold = 0.60 if (active_scanning and self.current_node_id is not None) else 0.35

        has_changed = False
        target_id = None

        if best_node == TopologicalBayesFilter.NEW_NODE:
            if (
                self.consolidate_turns
                and self.current_node_id is not None
                and action in ("TURN_LEFT", "TURN_RIGHT", "STAY")
            ):
                target_id = self.current_node_id
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)
            elif self.current_node_id is None or highest_prob >= spawn_threshold:
                self.node_counter += 1
                target_id = self.node_counter
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)
                has_changed = True
            else:
                target_id = self.current_node_id
                if target_id is not None:
                    self._record_evidence(target_id, current_observation)
                    self.node_states[target_id] = self.get_consensus_state(target_id)
        else:
            if highest_prob >= self.loop_closure_threshold:
                target_id = best_node
                if target_id != self.current_node_id:
                    has_changed = True
            else:
                target_id = self.current_node_id

            if target_id is not None:
                self._record_evidence(target_id, current_observation)
                self.node_states[target_id] = self.get_consensus_state(target_id)

        # Record visit count & directed action-typed edge on transitions
        if self.current_node_id is not None and action is not None and target_id is not None:
            if self.current_node_id != target_id:
                self.edge_visit_counts[(self.current_node_id, action)] += 1
                self.action_targets[(self.current_node_id, action)] = int(target_id)

        if target_id is not None and self.current_node_id is not None and self.current_node_id != target_id:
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
                    "objects": sorted(list(self.node_states[nid].visible_objects)),
                    "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in self.node_states[nid].relations]),
                    "is_current": (nid == self.current_node_id),
                    "visit_count": self.node_visit_counts.get(nid, 1),
                    "blocked_actions": sorted(list(self.blocked_actions.get(nid, set()))),
                }
                for nid in self.node_states.keys()
            ],
            "edges": [
                {
                    "from": e[0],
                    "to": e[1],
                    "action": e[2] if len(e) > 2 else None,
                    "id": f"{e[0]}-{e[1]}-{e[2] if (len(e) > 2 and e[2] is not None) else 'NONE'}",
                }
                for e in sorted(self.edges, key=lambda x: (x[0], x[1], str(x[2])))
            ],
        }
