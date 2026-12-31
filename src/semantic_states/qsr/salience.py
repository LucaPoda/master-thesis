"""Metric-free 3-tier stratified salience without hard Top-K object dropping.

Tier 0 (Presence): ALWAYS retains all visible objects in V(x).
Tier 1 (left_of):  Ordered lateral relations for top k_left salient objects.
Tier 2 (in_front): Depth relations for top k_front <= k_left salient objects
                   (degraded before left_of when pruning).

Strictly obeys AST Rules 2 & 4 (zero adapters/oracle/world-pose/persistent centroids).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from semantic_states.core.config import SaliencePolicyCfg, load_config
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ImageDetection,
    Relation,
    SalienceConfig,
    View,
    VisualObservation,
)


@dataclass(frozen=True)
class ObjectSalience:
    """Instantaneous per-object salience breakdown (strictly ephemeral)."""

    obj_id: str
    score: float
    depth: Optional[float]
    abs_ux: Optional[float]
    min_margin: Optional[float]
    tier: int  # 0 = presence only, 1 = presence + left_of, 2 = presence + left_of + in_front_of
    in_presence: bool
    in_left: bool
    in_front: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "score": round(self.score, 4),
            "depth": round(self.depth, 4) if self.depth is not None else None,
            "abs_ux": round(self.abs_ux, 4) if self.abs_ux is not None else None,
            "min_margin": round(self.min_margin, 4) if self.min_margin is not None else None,
            "tier": self.tier,
            "in_presence": self.in_presence,
            "in_left": self.in_left,
            "in_front": self.in_front,
        }


@dataclass(frozen=True)
class StratifiedSalienceResult:
    """Pure output of stratified 3-tier salience filtering."""

    raw_view: View
    filtered_view: View
    tier0_objects: tuple[str, ...]
    tier1_objects: tuple[str, ...]
    tier2_objects: tuple[str, ...]
    object_scores: tuple[ObjectSalience, ...]
    raw_relation_count: int
    kept_left_count: int
    kept_front_count: int
    suppressed_left_count: int
    suppressed_front_count: int
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        kept_total = self.kept_left_count + self.kept_front_count
        return {
            "raw_visible": sorted(self.raw_view.visible),
            "filtered_visible": sorted(self.filtered_view.visible),
            "tier0_count": len(self.tier0_objects),
            "tier0_objects": list(self.tier0_objects),
            "tier1_objects": list(self.tier1_objects),
            "tier2_objects": list(self.tier2_objects),
            "object_scores": [s.to_dict() for s in self.object_scores],
            "raw_relation_count": self.raw_relation_count,
            "kept_relation_count": kept_total,
            "kept_left_count": self.kept_left_count,
            "kept_front_count": self.kept_front_count,
            "suppressed_left_count": self.suppressed_left_count,
            "suppressed_front_count": self.suppressed_front_count,
            "compression_ratio": round(self.compression_ratio, 4),
            "raw_view": self.raw_view.to_dict(),
            "filtered_view": self.filtered_view.to_dict(),
        }


def _resolve_policy(config: Optional[SalienceConfig | SaliencePolicyCfg]) -> SaliencePolicyCfg:
    base = load_config().qsr.salience
    if config is None:
        return base
    if isinstance(config, SaliencePolicyCfg):
        return config
    return SaliencePolicyCfg(
        keep_all_presence=config.keep_all_presence,
        k_left=config.k_left,
        k_front=config.k_front,
        min_depth_margin_m=config.min_depth_margin_m,
        min_bearing_margin_rad=base.min_bearing_margin_rad,
        weight_proximity=base.weight_proximity,
        weight_centrality=base.weight_centrality,
        weight_clearance=base.weight_clearance,
        tier1_score_threshold=base.tier1_score_threshold,
        tier2_score_threshold=base.tier2_score_threshold,
    )


def _score_detection(det: ImageDetection, vis_obs: VisualObservation, policy: SaliencePolicyCfg) -> ObjectSalience:
    proximity = 1.0 / (1.0 + max(0.0, float(det.depth)))
    abs_ux = min(1.0, abs(float(det.u_x)))
    centrality = max(0.0, 1.0 - abs_ux)

    alpha = max(float(vis_obs.alpha), 1.0e-6)
    range_span = max(float(vis_obs.r_max - vis_obs.r_min), 1.0e-6)
    norm_ang_margin = min(det.margin_left, det.margin_right) / alpha
    norm_rng_margin = min(det.margin_near, det.margin_far) / range_span
    min_norm_margin = max(0.0, min(norm_ang_margin, norm_rng_margin))
    clearance = min(1.0, 2.0 * min_norm_margin)

    w_sum = policy.weight_proximity + policy.weight_centrality + policy.weight_clearance
    if w_sum <= 1.0e-12:
        score = proximity
    else:
        score = (
            policy.weight_proximity * proximity
            + policy.weight_centrality * centrality
            + policy.weight_clearance * clearance
        ) / w_sum
    score = max(0.0, min(1.0, score))

    return ObjectSalience(
        obj_id=det.obj_id,
        score=score,
        depth=float(det.depth),
        abs_ux=float(abs_ux),
        min_margin=float(min_norm_margin),
        tier=0,
        in_presence=True,
        in_left=False,
        in_front=False,
    )


def score_visual_salience(
    vis_obs: VisualObservation,
    policy: Optional[SaliencePolicyCfg] = None,
) -> tuple[ObjectSalience, ...]:
    """Compute normalized instantaneous visual salience scores sorted highest-first."""
    pol = _resolve_policy(policy)
    scored = [_score_detection(d, vis_obs, pol) for d in vis_obs.detections]
    scored.sort(key=lambda s: (-s.score, s.depth if s.depth is not None else float("inf"), s.obj_id))
    return tuple(scored)


def apply_stratified_salience(
    view: View,
    visual_obs: Optional[VisualObservation] = None,
    config: Optional[SalienceConfig | SaliencePolicyCfg] = None,
) -> StratifiedSalienceResult:
    """Apply 3-tier stratified salience preserving ALL visible objects in Tier 0."""
    pol = _resolve_policy(config)
    if not pol.keep_all_presence:
        raise ValueError(
            "Stratified salience requires keep_all_presence=True (hard Top-K presence dropping is forbidden)."
        )

    tier0 = tuple(sorted(view.visible))
    det_by_id: dict[str, ImageDetection] = visual_obs.by_id() if visual_obs is not None else {}

    base_scores: list[ObjectSalience] = []
    if visual_obs is not None:
        raw_scored = {s.obj_id: s for s in score_visual_salience(visual_obs, pol)}
        for oid in tier0:
            if oid in raw_scored:
                base_scores.append(raw_scored[oid])
            else:
                base_scores.append(
                    ObjectSalience(
                        obj_id=oid,
                        score=0.0,
                        depth=None,
                        abs_ux=None,
                        min_margin=None,
                        tier=0,
                        in_presence=True,
                        in_left=False,
                        in_front=False,
                    )
                )
        base_scores.sort(key=lambda s: (-s.score, s.depth if s.depth is not None else float("inf"), s.obj_id))
    else:
        ordered = view.front_order()
        n = max(1, len(ordered))
        for rank, oid in enumerate(ordered):
            base_scores.append(
                ObjectSalience(
                    obj_id=oid,
                    score=1.0 - (rank / n),
                    depth=None,
                    abs_ux=None,
                    min_margin=None,
                    tier=0,
                    in_presence=True,
                    in_left=False,
                    in_front=False,
                )
            )

    n_vis = len(tier0)
    k_left_eff = n_vis if pol.k_left is None else max(0, min(n_vis, int(pol.k_left)))
    k_front_raw = n_vis if pol.k_front is None else max(0, min(n_vis, int(pol.k_front)))
    # Invariant: in_front_of is ALWAYS degraded before left_of (tier2 subset of tier1)
    k_front_eff = min(k_left_eff, k_front_raw)

    tier1_set: set[str] = set()
    for s in base_scores:
        if len(tier1_set) >= k_left_eff:
            break
        if s.score >= pol.tier1_score_threshold:
            tier1_set.add(s.obj_id)

    tier2_set: set[str] = set()
    for s in base_scores:
        if len(tier2_set) >= k_front_eff:
            break
        if s.obj_id in tier1_set and s.score >= pol.tier2_score_threshold:
            tier2_set.add(s.obj_id)

    kept_rels: set[Relation] = set()
    kept_left = 0
    kept_front = 0
    suppressed_left = 0
    suppressed_front = 0

    for rel in view.relations:
        if rel.kind == LEFT_OF:
            ok = rel.a in tier1_set and rel.b in tier1_set
            if ok and visual_obs is not None:
                da = det_by_id.get(rel.a)
                db = det_by_id.get(rel.b)
                if da is not None and db is not None:
                    if abs(da.bearing - db.bearing) < pol.min_bearing_margin_rad:
                        ok = False
            if ok:
                kept_rels.add(rel)
                kept_left += 1
            else:
                suppressed_left += 1
        elif rel.kind == IN_FRONT_OF:
            ok = rel.a in tier2_set and rel.b in tier2_set
            if ok and visual_obs is not None:
                da = det_by_id.get(rel.a)
                db = det_by_id.get(rel.b)
                if da is not None and db is not None:
                    if abs(da.depth - db.depth) < pol.min_depth_margin_m:
                        ok = False
            if ok:
                kept_rels.add(rel)
                kept_front += 1
            else:
                suppressed_front += 1

    final_scores = tuple(
        ObjectSalience(
            obj_id=s.obj_id,
            score=s.score,
            depth=s.depth,
            abs_ux=s.abs_ux,
            min_margin=s.min_margin,
            tier=(2 if s.obj_id in tier2_set else (1 if s.obj_id in tier1_set else 0)),
            in_presence=True,
            in_left=(s.obj_id in tier1_set),
            in_front=(s.obj_id in tier2_set),
        )
        for s in base_scores
    )
    tier1_tuple = tuple(s.obj_id for s in final_scores if s.in_left)
    tier2_tuple = tuple(s.obj_id for s in final_scores if s.in_front)

    raw_rel_cnt = len(view.relations)
    kept_rel_cnt = kept_left + kept_front
    comp_ratio = (kept_rel_cnt / raw_rel_cnt) if raw_rel_cnt > 0 else 1.0

    # Tier 0 invariant: filtered_view.visible is ALWAYS equal to view.visible
    filtered_view = View(visible=frozenset(tier0), relations=frozenset(kept_rels))

    return StratifiedSalienceResult(
        raw_view=view,
        filtered_view=filtered_view,
        tier0_objects=tier0,
        tier1_objects=tier1_tuple,
        tier2_objects=tier2_tuple,
        object_scores=final_scores,
        raw_relation_count=raw_rel_cnt,
        kept_left_count=kept_left,
        kept_front_count=kept_front,
        suppressed_left_count=suppressed_left,
        suppressed_front_count=suppressed_front,
        compression_ratio=comp_ratio,
    )


__all__ = [
    "ObjectSalience",
    "StratifiedSalienceResult",
    "apply_stratified_salience",
    "score_visual_salience",
]
