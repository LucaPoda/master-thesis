"""Purely symbolic wall deduction and non-destructive R1-R3 invariance checks.

Zero metric access: operates exclusively on qualitative Views (z0, z1) and the
primitive kind/sign. Never raises AssertionError on invariance violations.
"""

from __future__ import annotations

from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    InvarianceViolation,
    View,
    Wall,
    WallDeductionResult,
    make_wall,
)


def _pair_relation_sign(view: View, kind: str, a: str, b: str) -> int:
    """Return +1 if (a kind b) holds, -1 if (b kind a) holds, 0 if omitted."""
    if view.has_relation(kind, a, b):
        return 1
    if view.has_relation(kind, b, a):
        return -1
    return 0


def deduce_walls(
    z0: View,
    z1: View,
    primitive_kind: str,
    sign: int = 0,
) -> WallDeductionResult:
    """Deduce crossed wall(s) purely symbolically from z0 -> z1 and primitive metadata."""
    if z0 == z1:
        return WallDeductionResult(walls=(), violations=(), edge_category="none")

    enter = sorted(z1.visible - z0.visible)
    leave = sorted(z0.visible - z1.visible)
    keep = sorted(z0.visible & z1.visible)

    vis_walls: list[Wall] = []
    for obj in enter:
        if primitive_kind == "rot" and sign > 0:
            vis_walls.append(make_wall("cone_plus", obj))
        elif primitive_kind == "rot" and sign < 0:
            vis_walls.append(make_wall("cone_minus", obj))
        else:
            vis_walls.append(make_wall("visibility", obj))

    for obj in leave:
        if primitive_kind == "rot" and sign > 0:
            vis_walls.append(make_wall("cone_minus", obj))
        elif primitive_kind == "rot" and sign < 0:
            vis_walls.append(make_wall("cone_plus", obj))
        else:
            vis_walls.append(make_wall("visibility", obj))

    rel_walls: list[Wall] = []
    for idx, a in enumerate(keep):
        for b in keep[idx + 1 :]:
            for kind in (LEFT_OF, IN_FRONT_OF):
                s0 = _pair_relation_sign(z0, kind, a, b)
                s1 = _pair_relation_sign(z1, kind, a, b)
                if s0 != s1:
                    rel_walls.append(make_wall(kind, a, b))

    all_walls = tuple(vis_walls + rel_walls)
    violations: list[InvarianceViolation] = []

    if primitive_kind == "rot" and rel_walls:
        violations.append(
            InvarianceViolation(
                rule="R1",
                message=(
                    f"Rotation flipped relation(s) among co-visible objects: "
                    f"{[(w.kind, w.a, w.b) for w in rel_walls]}"
                ),
                z0=z0,
                z1=z1,
                primitive_kind=primitive_kind,
            )
        )

    if len(all_walls) > 1:
        violations.append(
            InvarianceViolation(
                rule="E2_multi_wall",
                message=f"Single step crossed {len(all_walls)} walls simultaneously: {list(all_walls)}",
                z0=z0,
                z1=z1,
                primitive_kind=primitive_kind,
            )
        )

    if not all_walls:
        violations.append(
            InvarianceViolation(
                rule="UNKNOWN_EVENT",
                message="Observation changed without any identifiable visibility or relation wall flip.",
                z0=z0,
                z1=z1,
                primitive_kind=primitive_kind,
            )
        )

    if vis_walls and rel_walls:
        cat = "mixed"
    elif rel_walls:
        cat = "relation"
    elif vis_walls:
        cat = "visibility"
    else:
        cat = "none"

    return WallDeductionResult(walls=all_walls, violations=tuple(violations), edge_category=cat)
