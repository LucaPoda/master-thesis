# src/qsr_sanitizer.py
"""
Intra-Frame QSR Sanitizer (Ontology Support-Rank + Conflict Resolution + Weighted DAG Cycle Breaking).

Prevents ARO/Winoground role-binding swaps, HallusionBench intra-frame contradictions,
and directed order cycles from triggering Ex Falso Quodlibet explosions inside
RelationalInferenceEngine (Condotta et al., AIJ 2016; Cohn & Hazarika, 2001).
"""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
from core_types import SemanticState, SpatialRelation
from qsr_ontology import (
    RELATION_DOMAINS as _DOMAIN_OF,
    INVERSE_RELATIONS as _INVERSE_OF,
    SUPPORT_RANK_BY_PREFIX as _SUPPORT_RANK_BY_PREFIX,
    get_support_rank,
)


class IntraFrameQSRSanitizer:
    """
    Sanitizes a single frame's SemanticState before working memory and deductive inference:
      1. Irreflexivity check: drops (A, r, A).
      2. Physical support-rank ontology check: rejects physically impossible role inversions
         (e.g. TABLE on-top ONTOP, FLOOR over TABLE).
      3. Intra-domain & antipodal conflict resolution: resolves contradicting pairs
         ((A left B) ^ (A right B), (A left B) ^ (B left A), (A on-top B) ^ (A over B))
         by retaining the highest-confidence predicate.
      4. Weighted Minimum Feedback Arc Set (DAG enforcement): breaks any directed cycle
         along strict partial-order axes (horizontal, depth, vertical) by iteratively removing
         the minimum-confidence edge on each cycle.
    """

    def __init__(
        self,
        enforce_ontology: bool = False,
        resolve_conflicts: bool = True,
        break_cycles: bool = True,
        use_confidences: bool = True,
    ):
        self.enforce_ontology = bool(enforce_ontology)
        self.resolve_conflicts = bool(resolve_conflicts)
        self.break_cycles = bool(break_cycles)
        self.use_confidences = bool(use_confidences)
        self.last_stats: Dict[str, int] = {
            "ontology_drops": 0,
            "conflict_drops": 0,
            "cycle_breaks": 0,
        }

    @staticmethod
    def _violates_ontology(rel: SpatialRelation) -> bool:
        r_sub = get_support_rank(rel.subject)
        r_tgt = get_support_rank(rel.target)
        if r_sub is None or r_tgt is None:
            return False
        if rel.relation in ("on-top", "over"):
            # Subject above target cannot have strictly lower physical support rank
            return r_sub < r_tgt
        if rel.relation in ("on-bottom", "under"):
            # Subject below target cannot have strictly higher physical support rank
            return r_sub > r_tgt
        return False

    @staticmethod
    def _canonical_order_edge(rel: SpatialRelation) -> Optional[Tuple[str, str, str]]:
        """
        Maps a strict partial-order relation to a canonical directed edge (u, v, axis)
        representing u < v along that axis:
          - horizontal: A left B => A -> B; A right B => B -> A
          - depth:      A front B => A -> B; A back B => B -> A
          - vertical:   A on-top/over B => A -> B; A on-bottom/under B => B -> A
        """
        r = rel.relation
        if r == "left":
            return (rel.subject, rel.target, "horizontal")
        if r == "right":
            return (rel.target, rel.subject, "horizontal")
        if r == "front":
            return (rel.subject, rel.target, "depth")
        if r == "back":
            return (rel.target, rel.subject, "depth")
        if r in ("on-top", "over"):
            return (rel.subject, rel.target, "vertical")
        if r in ("on-bottom", "under"):
            return (rel.target, rel.subject, "vertical")
        return None

    @staticmethod
    def _find_cycle_edges(adj: Dict[str, List[str]]) -> Optional[List[Tuple[str, str]]]:
        """Finds one directed cycle via iterative/recursive DFS and returns its list of edges."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {}
        parent: Dict[str, Optional[str]] = {}

        nodes = sorted(set(adj.keys()) | {v for vs in adj.values() for v in vs})

        def dfs(u: str) -> Optional[List[Tuple[str, str]]]:
            color[u] = GRAY
            for v in sorted(adj.get(u, [])):
                st = color.get(v, WHITE)
                if st == GRAY:
                    # Reconstruct cycle v -> ... -> u -> v
                    cycle = [(u, v)]
                    cur = u
                    while cur != v and cur is not None:
                        prev = parent.get(cur)
                        if prev is None:
                            break
                        cycle.append((prev, cur))
                        cur = prev
                    return cycle
                if st == WHITE:
                    parent[v] = u
                    res = dfs(v)
                    if res is not None:
                        return res
            color[u] = BLACK
            return None

        for node in nodes:
            if color.get(node, WHITE) == WHITE:
                parent[node] = None
                cyc = dfs(node)
                if cyc is not None:
                    return cyc
        return None

    def sanitize(self, state: SemanticState) -> SemanticState:
        """Returns a sanitized copy of SemanticState guaranteed free of illegal swaps, conflicts, and cycles."""
        stats = {"ontology_drops": 0, "conflict_drops": 0, "cycle_breaks": 0}
        if state is None:
            self.last_stats = stats
            return SemanticState()

        confs = dict(state.relation_confidences) if self.use_confidences else {}
        surviving: List[SpatialRelation] = []

        # 1. Irreflexivity + Physical Support-Rank Ontology Filter
        for rel in state.relations:
            if rel.subject == rel.target:
                stats["conflict_drops"] += 1
                continue
            if self.enforce_ontology and self._violates_ontology(rel):
                stats["ontology_drops"] += 1
                continue
            surviving.append(rel)

        # 2. Intra-Domain & Antisymmetric Conflict Resolution
        if self.resolve_conflicts:
            # 2a. Same (sub, tgt, domain) competing predicates (e.g. left vs right, on-top vs over)
            by_pair_dom: Dict[Tuple[str, str, str], List[SpatialRelation]] = defaultdict(list)
            for rel in surviving:
                dom = _DOMAIN_OF.get(rel.relation, "custom")
                by_pair_dom[(rel.subject, rel.target, dom)].append(rel)

            deduped: Set[SpatialRelation] = set()
            for key, rels in by_pair_dom.items():
                if len(rels) == 1:
                    deduped.add(rels[0])
                else:
                    # Sort deterministically by confidence desc, then lexicographically
                    ranked = sorted(rels, key=lambda r: (confs.get(r, 0.5), r.relation), reverse=True)
                    top_conf = confs.get(ranked[0], 0.5)
                    second_conf = confs.get(ranked[1], 0.5)
                    stats["conflict_drops"] += len(rels) - 1
                    # If exact tie between antipodal opposites (e.g. left vs right), drop both as ambiguous
                    is_antipodal = _INVERSE_OF.get(ranked[0].relation) == ranked[1].relation
                    if is_antipodal and abs(top_conf - second_conf) < 1e-6:
                        stats["conflict_drops"] += 1
                    else:
                        deduped.add(ranked[0])

            # 2b. Antisymmetric 2-cycles & reversed-pair intra-domain conflicts (e.g. A on-bottom B vs B over A)
            resolved: Set[SpatialRelation] = set(deduped)
            for rel in list(deduped):
                if rel not in resolved or rel.relation == "near":
                    continue
                dom = _DOMAIN_OF.get(rel.relation, "custom")
                inv_expected = _INVERSE_OF.get(rel.relation)
                # Any reversed relation (tgt, r_rev, sub) in the SAME domain that is NOT the exact inverse conflicts!
                for rev_rel in [r for r in list(resolved) if r.subject == rel.target and r.target == rel.subject and _DOMAIN_OF.get(r.relation, "custom") == dom]:
                    if rev_rel.relation == inv_expected:
                        continue
                    c1 = confs.get(rel, 0.5)
                    c2 = confs.get(rev_rel, 0.5)
                    if abs(c1 - c2) < 1e-6:
                        if rev_rel.relation == rel.relation:
                            # Exact antisymmetric tie (A left B vs B left A): drop both
                            resolved.discard(rel)
                            resolved.discard(rev_rel)
                            stats["conflict_drops"] += 2
                        else:
                            # Contact vs suspension tie (on-bottom vs over): keep deterministic lexical winner
                            if rel.relation > rev_rel.relation:
                                resolved.discard(rev_rel)
                            else:
                                resolved.discard(rel)
                            stats["conflict_drops"] += 1
                    elif c1 > c2:
                        resolved.discard(rev_rel)
                        stats["conflict_drops"] += 1
                    else:
                        resolved.discard(rel)
                        stats["conflict_drops"] += 1
            surviving_set = resolved
        else:
            surviving_set = set(surviving)

        # 3. Weighted Minimum Feedback Arc Set (DAG Cycle Removal per Order Axis)
        if self.break_cycles and surviving_set:
            for axis in ("horizontal", "depth", "vertical"):
                while True:
                    edge_to_rels: Dict[Tuple[str, str], List[SpatialRelation]] = defaultdict(list)
                    adj: Dict[str, List[str]] = defaultdict(list)
                    for rel in surviving_set:
                        ce = self._canonical_order_edge(rel)
                        if ce is not None and ce[2] == axis:
                            u, v = ce[0], ce[1]
                            if (u, v) not in edge_to_rels:
                                adj[u].append(v)
                            edge_to_rels[(u, v)].append(rel)

                    cycle = self._find_cycle_edges(adj)
                    if cycle is None:
                        break

                    # Remove minimum-confidence edge along the detected cycle
                    def _edge_weight(edge_uv: Tuple[str, str]) -> Tuple[float, str, str]:
                        rels_uv = edge_to_rels[edge_uv]
                        w = max(confs.get(r, 0.5) for r in rels_uv)
                        return (w, edge_uv[0], edge_uv[1])

                    weakest_edge = min(cycle, key=_edge_weight)
                    for r_drop in edge_to_rels[weakest_edge]:
                        surviving_set.discard(r_drop)
                    stats["cycle_breaks"] += 1

        self.last_stats = stats
        cleaned_rel_confs = {r: confs.get(r, 0.8) for r in surviving_set}
        return SemanticState(
            visible_objects=set(state.visible_objects),
            relations=surviving_set,
            recalled_objects=set(state.recalled_objects),
            object_confidences=dict(state.object_confidences),
            relation_confidences=cleaned_rel_confs,
            capture_timestamp=state.capture_timestamp,
        )
