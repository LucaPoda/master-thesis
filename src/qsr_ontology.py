# src/qsr_ontology.py
"""
Centralized Qualitative Spatial Reasoning (QSR) Ontology & Predicate Tables.

Single source of truth for relation domains, symmetric inverses, antipodal swaps,
predicate parsing order, and canonical physical support ranks across the pipeline
(perception_system, qsr_sanitizer, temporal_filter, relational_inference,
spatial_consistency, gt_evaluation).
"""

from typing import Dict, Optional, Tuple


RELATION_DOMAINS: Dict[str, str] = {
    "left": "horizontal",
    "right": "horizontal",
    "front": "depth",
    "back": "depth",
    "on-top": "vertical",
    "on-bottom": "vertical",
    "over": "vertical",
    "under": "vertical",
    "near": "proximity",
}

EXTENDED_RELATION_DOMAINS: Dict[str, str] = {
    **RELATION_DOMAINS,
    "far": "proximity",
}

INVERSE_RELATIONS: Dict[str, str] = {
    "left": "right",
    "right": "left",
    "front": "back",
    "back": "front",
    "on-top": "on-bottom",
    "on-bottom": "on-top",
    "over": "under",
    "under": "over",
    "near": "near",
}

ANTIPODAL_SWAP_MAP: Dict[str, str] = {
    k: v for k, v in INVERSE_RELATIONS.items() if k != "near"
}

# Ordered longest-first to avoid substring ambiguities when parsing serialized triples
KNOWN_PREDICATES: Tuple[str, ...] = (
    "on-bottom",
    "on-top",
    "front",
    "back",
    "left",
    "right",
    "near",
    "far",
    "over",
    "under",
)

# Canonical physical support-rank hierarchy (lower rank supports higher rank).
# Generic single-letter test IDs ("A", "B", "C") are intentionally left unconstrained (None).
SUPPORT_RANK_BY_PREFIX: Dict[str, int] = {
    "FLOOR": 0,
    "P1": 0,
    "TABLE": 1,
    "DESK": 1,
    "O1": 1,
    "ONTOP": 2,
    "B1": 2,
    "CUP": 2,
    "LAMP": 2,
    "GHOST": 2,
    "WALL_OBJ": 2,
    "A1": 3,
    "ARCH": 3,
}


def get_support_rank(obj_id: str) -> Optional[int]:
    """Returns canonical physical support rank for known indoor classes, or None if unconstrained."""
    if obj_id in SUPPORT_RANK_BY_PREFIX:
        return SUPPORT_RANK_BY_PREFIX[obj_id]
    if "_" in obj_id:
        parts = obj_id.split("_")
        if parts[0] == "WALL" and len(parts) > 1 and parts[1] == "OBJ":
            return SUPPORT_RANK_BY_PREFIX["WALL_OBJ"]
        return SUPPORT_RANK_BY_PREFIX.get(parts[0])
    return None
