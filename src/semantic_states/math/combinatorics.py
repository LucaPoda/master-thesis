"""Pure stateless QSR combinatorial geometry, Nyquist cell analysis, and n=4 diagnostics.

Strictly imports only numerical stdlib, numpy, scipy.optimize.linprog,
semantic_states.core.types, and semantic_states.math.se2 (AST Rule 1).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linprog

from semantic_states.core.types import IN_FRONT_OF, LEFT_OF
from semantic_states.math.se2 import cross2d, dist_sq, sigma_left_of, tau_in_front_of

ArrangementMode = Literal["L", "F", "LF"]
CellClass = Literal["stable", "sliver"]

_SPLIT_EPS = 1.0e-10
_DEDUP_PT_EPS = 1.0e-9
_DEDUP_LINE_EPS = 1.0e-9
_MAX_INTERSECTION_COORD = 1.0e4


# ---------------------------------------------------------------------------
# Immutable result containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArrangementLine:
    """Normalized arrangement line n_x * x + n_y * y + c = 0 (n_x^2 + n_y^2 = 1)."""

    kind: str  # LEFT_OF | IN_FRONT_OF
    a: str
    b: str
    nx: float
    ny: float
    c: float
    p1: Optional[tuple[float, float]] = None
    p2: Optional[tuple[float, float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "a": self.a,
            "b": self.b,
            "nx": round(self.nx, 6),
            "ny": round(self.ny, 6),
            "c": round(self.c, 6),
            "p1": [round(self.p1[0], 4), round(self.p1[1], 4)] if self.p1 is not None else None,
            "p2": [round(self.p2[0], 4), round(self.p2[1], 4)] if self.p2 is not None else None,
        }


@dataclass(frozen=True)
class ArrangementCell:
    """Scene-clipped convex arrangement cell with Nyquist inscribed-radius metrics."""

    cell_id: int
    vertices: tuple[tuple[float, float], ...]
    area: float
    chebyshev_center: tuple[float, float]
    r_in: float
    classification: CellClass
    is_external: bool
    left_order: Optional[tuple[str, ...]]
    front_order: tuple[str, ...]
    sigma_signs: tuple[tuple[str, str, int], ...]
    tau_signs: tuple[tuple[str, str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.cell_id,
            "vertices": [[round(x, 4), round(y, 4)] for x, y in self.vertices],
            "area": round(self.area, 5),
            "chebyshev_center": [round(self.chebyshev_center[0], 4), round(self.chebyshev_center[1], 4)],
            "r_in": round(self.r_in, 5),
            "classification": self.classification,
            "is_external": self.is_external,
            "left_order": list(self.left_order) if self.left_order is not None else None,
            "front_order": list(self.front_order),
            "sigma_signs": [[a, b, s] for a, b, s in self.sigma_signs],
            "tau_signs": [[a, b, s] for a, b, s in self.tau_signs],
        }


@dataclass(frozen=True)
class ArrangementResult:
    """Complete free-plane count + scene-clipped geometry for A_L, A_F, or A_LF."""

    mode: ArrangementMode
    n_objects: int
    bounds: tuple[float, float, float, float]
    r_nyquist: float
    degeneracy_tol: float
    free_plane_count: int
    num_outer_orders_free: int
    lines: tuple[ArrangementLine, ...]
    cells: tuple[ArrangementCell, ...]

    @property
    def stable_count(self) -> int:
        return sum(1 for c in self.cells if c.classification == "stable")

    @property
    def sliver_count(self) -> int:
        return sum(1 for c in self.cells if c.classification == "sliver")

    def nyquist_summary(self) -> dict[str, Any]:
        total = len(self.cells)
        stable = self.stable_count
        sliver = total - stable
        stable_area = sum(c.area for c in self.cells if c.classification == "stable")
        sliver_area = sum(c.area for c in self.cells if c.classification == "sliver")
        radii = sorted(c.r_in for c in self.cells)
        if radii:
            min_r = radii[0]
            max_r = radii[-1]
            mid = len(radii) // 2
            med_r = radii[mid] if len(radii) % 2 == 1 else 0.5 * (radii[mid - 1] + radii[mid])
        else:
            min_r = med_r = max_r = 0.0
        return {
            "r_nyquist": round(self.r_nyquist, 4),
            "total_clipped_cells": total,
            "stable_count": stable,
            "sliver_count": sliver,
            "stable_ratio": round(stable / total, 4) if total else 0.0,
            "stable_area_m2": round(stable_area, 4),
            "sliver_area_m2": round(sliver_area, 4),
            "min_r_in": round(min_r, 5),
            "median_r_in": round(med_r, 5),
            "max_r_in": round(max_r, 5),
        }


# ---------------------------------------------------------------------------
# Exact closed-form counts & scaling bounds
# ---------------------------------------------------------------------------

def theoretical_F_L(n: int) -> int:
    """Exact max cells in A_L(n) (left_of lines) in strong general position."""
    n = int(n)
    if n < 2:
        return 1
    return 1 + math.comb(n, 2) + n * (n - 2) + 3 * math.comb(n, 4)


def theoretical_F_F(n: int) -> int:
    """Exact max cells in A_F(n) (in_front_of bisectors) in strong general position."""
    n = int(n)
    if n < 2:
        return 1
    return 1 + math.comb(n, 2) + 2 * math.comb(n, 3) + 3 * math.comb(n, 4)


def theoretical_F_LF(n: int) -> int:
    """Exact max cells in overlay A_LF(n) = A_L(n) U A_F(n) in strong general position."""
    n = int(n)
    if n < 2:
        return 1
    return theoretical_F_L(n) + theoretical_F_F(n) - 1 + math.comb(n, 2) ** 2


def theoretical_syntactic_pairs(n: int) -> int:
    """Size of syntactic (pi, kappa) space: (n!)^2."""
    n = max(0, int(n))
    return math.factorial(n) ** 2


def theoretical_realizable_fraction(n: int) -> float:
    """Fraction F_LF(n) / (n!)^2 of syntactically valid pairs realizable in R^2."""
    denom = theoretical_syntactic_pairs(n)
    return theoretical_F_LF(n) / denom if denom > 0 else 0.0


def theoretical_fiber_bound(n: int) -> int:
    """Upper bound O(n^5) on SE(2) states: 2n * F_LF(n)."""
    n = max(0, int(n))
    return 2 * n * theoretical_F_LF(n)


def theoretical_total_walls(n: int) -> int:
    """Total signed boundary surfaces in SE(2): n^2 + 3n."""
    n = max(0, int(n))
    return n * n + 3 * n


def theoretical_scaling_table(n_min: int = 2, n_max: int = 10) -> list[dict[str, Any]]:
    """Build exact combinatorial scaling table for n in [n_min, n_max]."""
    rows: list[dict[str, Any]] = []
    for n in range(int(n_min), int(n_max) + 1):
        fl = theoretical_F_L(n)
        ff = theoretical_F_F(n)
        flf = theoretical_F_LF(n)
        syn = theoretical_syntactic_pairs(n)
        rows.append(
            {
                "n": n,
                "F_L": fl,
                "F_F": ff,
                "F_LF": flf,
                "syntactic_pairs": syn,
                "realizable_fraction": flf / syn if syn > 0 else 0.0,
                "fiber_bound_o_n5": theoretical_fiber_bound(n),
                "total_walls": theoretical_total_walls(n),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Chirotopes, circumcircles & degeneracy classification
# ---------------------------------------------------------------------------

def chirotope(
    pa: tuple[float, float],
    pb: tuple[float, float],
    pc: tuple[float, float],
    tol: float = 1.0e-6,
) -> int:
    """Orientation predicate chi(a, b, c) = sgn((b - a) x (c - a)) in {-1, 0, +1}."""
    val = cross2d(pa, pb, pc)
    if val > tol:
        return 1
    if val < -tol:
        return -1
    return 0


def compute_chirotopes(
    objects: Mapping[str, tuple[float, float]],
    tol: float = 1.0e-6,
) -> dict[tuple[str, str, str], int]:
    """Evaluate chirotope chi(a, b, c) on all ordered triples a < b < c."""
    ids = sorted(objects.keys())
    out: dict[tuple[str, str, str], int] = {}
    for a, b, c in itertools.combinations(ids, 3):
        out[(a, b, c)] = chirotope(objects[a], objects[b], objects[c], tol=tol)
    return out


def circumcircle(
    pa: tuple[float, float],
    pb: tuple[float, float],
    pc: tuple[float, float],
    tol: float = 1.0e-9,
) -> Optional[tuple[tuple[float, float], float]]:
    """Return ((cx, cy), R) for triangle (pa, pb, pc), or None if collinear."""
    ax, ay = pa
    bx, by = pb
    cx, cy = pc
    det = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(det) <= tol:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / det
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / det
    radius = math.hypot(ax - ux, ay - uy)
    return ((ux, uy), radius)


def _angle_deg_at(
    p_left: tuple[float, float],
    vertex: tuple[float, float],
    p_right: tuple[float, float],
) -> float:
    ux, uy = p_left[0] - vertex[0], p_left[1] - vertex[1]
    vx, vy = p_right[0] - vertex[0], p_right[1] - vertex[1]
    denom = math.hypot(ux, uy) * math.hypot(vx, vy)
    if denom <= 1.0e-12:
        return 0.0
    cos_v = max(-1.0, min(1.0, (ux * vx + uy * vy) / denom))
    return math.degrees(math.acos(cos_v))


def _convex_hull_ccw(
    points: Mapping[str, tuple[float, float]],
    collinear_tol: float = 1.0e-6,
) -> list[str]:
    """Andrew monotone chain returning strictly convex hull landmark IDs in CCW order."""
    items = sorted(points.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    if len(items) <= 2:
        return [k for k, _ in items]

    def _build_half(seq: Sequence[tuple[str, tuple[float, float]]]) -> list[str]:
        half: list[tuple[str, tuple[float, float]]] = []
        for item in seq:
            while len(half) >= 2 and cross2d(half[-2][1], half[-1][1], item[1]) <= collinear_tol:
                half.pop()
            half.append(item)
        return [k for k, _ in half[:-1]]

    lower = _build_half(items)
    upper = _build_half(list(reversed(items)))
    return lower + upper


def classify_degeneracies(
    objects: Mapping[str, tuple[float, float]],
    collinear_tol: float = 1.0e-6,
    degeneracy_tol: float = 1.0e-4,
    cocircular_tol_m: float = 0.02,
    cocircular_angle_tol_deg: float = 1.0,
) -> dict[str, Any]:
    """Detect collinear, isosceles, equilateral, parallel, and (near-)cocircular degeneracies."""
    ids = sorted(objects.keys())
    collinear_triples: list[list[str]] = []
    isosceles_triples: list[list[str]] = []
    equilateral_triples: list[list[str]] = []
    bis_tol = max(2.0 * degeneracy_tol, 1.0e-4)

    for a, b, c in itertools.combinations(ids, 3):
        pa, pb, pc = objects[a], objects[b], objects[c]
        if chirotope(pa, pb, pc, tol=collinear_tol) == 0:
            collinear_triples.append([a, b, c])
            continue
        dab = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        dbc = math.hypot(pc[0] - pb[0], pc[1] - pb[1])
        dca = math.hypot(pa[0] - pc[0], pa[1] - pc[1])
        d_c_ab = abs(dist_sq(pc, pb) - dist_sq(pc, pa)) / max(2.0 * dab, 1.0e-12)
        d_a_bc = abs(dist_sq(pa, pc) - dist_sq(pa, pb)) / max(2.0 * dbc, 1.0e-12)
        d_b_ca = abs(dist_sq(pb, pa) - dist_sq(pb, pc)) / max(2.0 * dca, 1.0e-12)
        hits = int(d_c_ab <= bis_tol) + int(d_a_bc <= bis_tol) + int(d_b_ca <= bis_tol)
        if hits >= 2:
            equilateral_triples.append([a, b, c])
            isosceles_triples.append([a, b, c])
        elif hits == 1:
            isosceles_triples.append([a, b, c])

    parallel_pairs: list[dict[str, Any]] = []
    raw_lines = _build_arrangement_lines(objects, "LF")
    for i in range(len(raw_lines)):
        li = raw_lines[i]
        for j in range(i + 1, len(raw_lines)):
            lj = raw_lines[j]
            det = li.nx * lj.ny - lj.nx * li.ny
            if abs(det) <= 1.0e-4:
                parallel_pairs.append(
                    {
                        "line1": f"{li.kind}({li.a},{li.b})",
                        "line2": f"{lj.kind}({lj.a},{lj.b})",
                        "det": round(det, 6),
                    }
                )

    cocircular_quads: list[list[str]] = []
    near_cocircular_quads: list[list[str]] = []
    for quad in itertools.combinations(ids, 4):
        sub = {k: objects[k] for k in quad}
        hull = _convex_hull_ccw(sub, collinear_tol=collinear_tol)
        if len(hull) != 4:
            continue
        qA, qB, qC, qD = hull
        cc = circumcircle(sub[qA], sub[qB], sub[qC])
        if cc is None:
            continue
        (cx, cy), radius = cc
        offset = abs(math.hypot(sub[qD][0] - cx, sub[qD][1] - cy) - radius)
        a_ac = _angle_deg_at(sub[qD], sub[qA], sub[qB]) + _angle_deg_at(sub[qB], sub[qC], sub[qD])
        if abs(a_ac - 180.0) <= 1.0e-4 or offset <= degeneracy_tol:
            cocircular_quads.append(list(quad))
            near_cocircular_quads.append(list(quad))
        elif abs(a_ac - 180.0) <= cocircular_angle_tol_deg or offset <= cocircular_tol_m:
            near_cocircular_quads.append(list(quad))

    is_general = not (
        collinear_triples or isosceles_triples or equilateral_triples or parallel_pairs or cocircular_quads
    )
    return {
        "collinear_triples": collinear_triples,
        "isosceles_triples": isosceles_triples,
        "equilateral_triples": equilateral_triples,
        "parallel_line_pairs": parallel_pairs,
        "cocircular_quads": cocircular_quads,
        "near_cocircular_quads": near_cocircular_quads,
        "is_general_position": is_general,
    }


# ---------------------------------------------------------------------------
# Polygon geometry, clipping & Chebyshev inscribed circle (Nyquist r_in)
# ---------------------------------------------------------------------------

def _clean_polygon(poly: Sequence[tuple[float, float]], eps: float = _DEDUP_PT_EPS) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for pt in poly:
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > eps:
            out.append((float(pt[0]), float(pt[1])))
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _signed_area(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def polygon_area(poly: Sequence[tuple[float, float]]) -> float:
    """Unsigned Euclidean area of a simple polygon."""
    return abs(_signed_area(poly))


def chebyshev_center_and_radius(
    poly: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], float]:
    """Exact Chebyshev center and largest inscribed circle radius r_in for a convex polygon."""
    pts_list = _clean_polygon(poly)
    n = len(pts_list)
    if n < 3:
        return ((0.0, 0.0), 0.0)

    if _signed_area(pts_list) < 0.0:
        pts_list.reverse()

    if n == 3:
        (ax, ay), (bx, by), (cx, cy) = pts_list
        la = math.hypot(bx - cx, by - cy)
        lb = math.hypot(cx - ax, cy - ay)
        lc = math.hypot(ax - bx, ay - by)
        perim = la + lb + lc
        if perim <= 1.0e-12:
            return ((ax, ay), 0.0)
        area = polygon_area(pts_list)
        inc_x = (la * ax + lb * bx + lc * cx) / perim
        inc_y = (la * ay + lb * by + lc * cy) / perim
        return ((inc_x, inc_y), (2.0 * area) / perim)

    pts = np.asarray(pts_list, dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    dx = nxt[:, 0] - pts[:, 0]
    dy = nxt[:, 1] - pts[:, 1]
    lengths = np.hypot(dx, dy)
    valid = lengths > 1.0e-12
    if int(np.count_nonzero(valid)) < 3:
        mean_pt = pts.mean(axis=0)
        return ((float(mean_pt[0]), float(mean_pt[1])), 0.0)

    pts = pts[valid]
    lengths = lengths[valid]
    # Outward unit normal for CCW edge (dx, dy) is (dy / L, -dx / L)
    nx = dy[valid] / lengths
    ny = -dx[valid] / lengths
    b_ub = nx * pts[:, 0] + ny * pts[:, 1]
    a_ub = np.column_stack([nx, ny, np.ones(lengths.shape[0], dtype=np.float64)])

    res = linprog(
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=[(None, None), (None, None), (0.0, None)],
        method="highs",
    )
    if not res.success or res.x is None:
        mean_pt = pts.mean(axis=0)
        return ((float(mean_pt[0]), float(mean_pt[1])), 0.0)
    return ((float(res.x[0]), float(res.x[1])), max(0.0, float(res.x[2])))


def _clip_polygon_halfplane(
    poly: Sequence[tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
    eps: float = _SPLIT_EPS,
) -> list[tuple[float, float]]:
    """Keep the half-plane nx * x + ny * y + c >= 0 using Sutherland-Hodgman."""
    n = len(poly)
    if n < 3:
        return []
    dists = [nx * x + ny * y + c for x, y in poly]
    if min(dists) >= -eps:
        return list(poly)
    if max(dists) <= eps:
        return []
    out: list[tuple[float, float]] = []
    for i in range(n):
        p1, d1 = poly[i], dists[i]
        p2, d2 = poly[(i + 1) % n], dists[(i + 1) % n]
        in1 = d1 >= -eps
        in2 = d2 >= -eps
        if in1:
            out.append(p1)
        if (d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps):
            t = d1 / (d1 - d2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    cleaned = _clean_polygon(out)
    return cleaned if len(cleaned) >= 3 else []


def clip_polygon_to_bounds(
    poly: Sequence[tuple[float, float]],
    bounds: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Clip a convex polygon to axis-aligned bounds (min_x, max_x, min_y, max_y)."""
    min_x, max_x, min_y, max_y = (float(v) for v in bounds)
    cur = list(poly)
    for nx, ny, c in (
        (1.0, 0.0, -min_x),
        (-1.0, 0.0, max_x),
        (0.0, 1.0, -min_y),
        (0.0, -1.0, max_y),
    ):
        cur = _clip_polygon_halfplane(cur, nx, ny, c)
        if not cur:
            return []
    return cur


def _clip_line_to_bounds(
    line: ArrangementLine,
    bounds: tuple[float, float, float, float],
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Clip normalized line nx*x + ny*y + c = 0 to rectangle bounds."""
    min_x, max_x, min_y, max_y = bounds
    pts: list[tuple[float, float]] = []
    if abs(line.ny) > 1.0e-12:
        for x in (min_x, max_x):
            y = -(line.nx * x + line.c) / line.ny
            if min_y - 1.0e-9 <= y <= max_y + 1.0e-9:
                pts.append((x, min(max(y, min_y), max_y)))
    if abs(line.nx) > 1.0e-12:
        for y in (min_y, max_y):
            x = -(line.ny * y + line.c) / line.nx
            if min_x - 1.0e-9 <= x <= max_x + 1.0e-9:
                pts.append((min(max(x, min_x), max_x), y))
    uniq: list[tuple[float, float]] = []
    for pt in pts:
        if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) > 1.0e-6 for q in uniq):
            uniq.append(pt)
    if len(uniq) < 2:
        return None
    if len(uniq) == 2:
        return (uniq[0], uniq[1])
    best_pair = (uniq[0], uniq[1])
    best_d = -1.0
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            d = math.hypot(uniq[i][0] - uniq[j][0], uniq[i][1] - uniq[j][1])
            if d > best_d:
                best_d = d
                best_pair = (uniq[i], uniq[j])
    return best_pair if best_d > 1.0e-6 else None


def _split_polygon_by_line(
    poly: Sequence[tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
) -> list[list[tuple[float, float]]]:
    dists = [nx * x + ny * y + c for x, y in poly]
    if max(dists) <= _SPLIT_EPS or min(dists) >= -_SPLIT_EPS:
        return [list(poly)]
    pos: list[tuple[float, float]] = []
    neg: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1, d1 = poly[i], dists[i]
        p2, d2 = poly[(i + 1) % n], dists[(i + 1) % n]
        if d1 >= -_SPLIT_EPS:
            pos.append(p1)
        if d1 <= _SPLIT_EPS:
            neg.append(p1)
        if (d1 > _SPLIT_EPS and d2 < -_SPLIT_EPS) or (d1 < -_SPLIT_EPS and d2 > _SPLIT_EPS):
            t = d1 / (d1 - d2)
            ip = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
            pos.append(ip)
            neg.append(ip)
    out: list[list[tuple[float, float]]] = []
    for raw in (pos, neg):
        cleaned = _clean_polygon(raw)
        if len(cleaned) >= 3 and polygon_area(cleaned) > 1.0e-15:
            out.append(cleaned)
    return out


# ---------------------------------------------------------------------------
# Arrangement construction (A_L, A_F, A_LF)
# ---------------------------------------------------------------------------

def _canonical_line(nx: float, ny: float, c: float) -> tuple[float, float, float]:
    norm = math.hypot(nx, ny)
    nx, ny, c = nx / norm, ny / norm, c / norm
    if nx < -1.0e-12 or (abs(nx) <= 1.0e-12 and ny < 0.0):
        nx, ny, c = -nx, -ny, -c
    return (nx, ny, c)


def _build_arrangement_lines(
    objects: Mapping[str, tuple[float, float]],
    mode: ArrangementMode,
    allowed_relations: Optional[set[tuple[str, str, str]]] = None,
) -> list[ArrangementLine]:
    ids = sorted(objects.keys())
    norm_allowed: Optional[set[tuple[str, str, str]]] = None
    if allowed_relations is not None:
        norm_allowed = {(k, min(a, b), max(a, b)) for k, a, b in allowed_relations}
    raw: list[ArrangementLine] = []
    for i, a in enumerate(ids):
        pa = objects[a]
        for b in ids[i + 1 :]:
            pb = objects[b]
            ux, uy = pb[0] - pa[0], pb[1] - pa[1]
            d = math.hypot(ux, uy)
            if d <= 1.0e-12:
                continue
            if mode in ("L", "LF"):
                if norm_allowed is None or (LEFT_OF, a, b) in norm_allowed:
                    nx, ny, c = _canonical_line(-uy / d, ux / d, (uy * pa[0] - ux * pa[1]) / d)
                    raw.append(ArrangementLine(kind=LEFT_OF, a=a, b=b, nx=nx, ny=ny, c=c))
            if mode in ("F", "LF"):
                if norm_allowed is None or (IN_FRONT_OF, a, b) in norm_allowed:
                    mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
                    nx, ny, c = _canonical_line(ux / d, uy / d, -(ux * mx + uy * my) / d)
                    raw.append(ArrangementLine(kind=IN_FRONT_OF, a=a, b=b, nx=nx, ny=ny, c=c))

    dedup: list[ArrangementLine] = []
    for ln in raw:
        if any(
            abs(ln.nx - ex.nx) <= _DEDUP_LINE_EPS
            and abs(ln.ny - ex.ny) <= _DEDUP_LINE_EPS
            and abs(ln.c - ex.c) <= _DEDUP_LINE_EPS
            for ex in dedup
        ):
            continue
        dedup.append(ln)
    return dedup


def _default_free_bounds(
    objects: Mapping[str, tuple[float, float]],
    lines: Sequence[ArrangementLine],
) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in objects.values()]
    ys = [float(p[1]) for p in objects.values()]
    for i in range(len(lines)):
        l1 = lines[i]
        for j in range(i + 1, len(lines)):
            l2 = lines[j]
            det = l1.nx * l2.ny - l2.nx * l1.ny
            if abs(det) > 1.0e-7:
                ix = (l1.ny * l2.c - l2.ny * l1.c) / det
                iy = (l1.c * l2.nx - l2.c * l1.nx) / det
                if abs(ix) < _MAX_INTERSECTION_COORD and abs(iy) < _MAX_INTERSECTION_COORD:
                    xs.append(ix)
                    ys.append(iy)
    span = max(max(xs) - min(xs), max(ys) - min(ys), 4.0)
    pad = max(2.0, 0.25 * span)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def _default_view_bounds(objects: Mapping[str, tuple[float, float]]) -> tuple[float, float, float, float]:
    if not objects:
        return (-4.0, 4.0, -4.0, 4.0)
    xs = [float(p[0]) for p in objects.values()]
    ys = [float(p[1]) for p in objects.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 3.0)
    pad = max(2.5, 0.6 * span)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def _evaluate_cell_orders(
    objects: Mapping[str, tuple[float, float]],
    center: tuple[float, float],
    mode: ArrangementMode,
) -> tuple[bool, Optional[tuple[str, ...]], tuple[str, ...], tuple[tuple[str, str, int], ...], tuple[tuple[str, str, int], ...]]:
    ids = sorted(objects.keys())
    sigma_list: list[tuple[str, str, int]] = []
    tau_list: list[tuple[str, str, int]] = []
    left_wins = {k: 0 for k in ids}
    front_wins = {k: 0 for k in ids}

    for i, a in enumerate(ids):
        pa = objects[a]
        for b in ids[i + 1 :]:
            pb = objects[b]
            s = sigma_left_of(pa, pb, center)
            t = tau_in_front_of(pa, pb, center)
            sigma_list.append((a, b, s))
            tau_list.append((a, b, t))
            if s < 0:
                left_wins[a] += 1
            elif s > 0:
                left_wins[b] += 1
            if t > 0:
                front_wins[a] += 1
            elif t < 0:
                front_wins[b] += 1

    front_order = tuple(sorted(ids, key=lambda k: (-front_wins[k], k)))
    is_acyclic = sorted(left_wins.values()) == list(range(len(ids)))
    left_order = tuple(sorted(ids, key=lambda k: (-left_wins[k], k))) if is_acyclic else None
    is_external = True if mode == "F" else is_acyclic
    return (is_external, left_order, front_order, tuple(sigma_list), tuple(tau_list))


def build_clipped_arrangement_lines(
    objects: Mapping[str, tuple[float, float]],
    mode: ArrangementMode = "LF",
    bounds: Optional[tuple[float, float, float, float]] = None,
) -> list[ArrangementLine]:
    """Return clipped arrangement lines without running polygon splitting or LP inradii."""
    if mode not in ("L", "F", "LF"):
        raise ValueError(f"Unsupported arrangement mode {mode!r}; expected 'L', 'F', or 'LF'")
    if len(objects) < 2:
        return []
    view_bounds = (
        tuple(float(v) for v in bounds) if bounds is not None else _default_view_bounds(objects)
    )
    raw_lines = _build_arrangement_lines(objects, mode)
    out: list[ArrangementLine] = []
    for ln in raw_lines:
        seg = _clip_line_to_bounds(ln, view_bounds)  # type: ignore[arg-type]
        out.append(
            ArrangementLine(
                kind=ln.kind,
                a=ln.a,
                b=ln.b,
                nx=ln.nx,
                ny=ln.ny,
                c=ln.c,
                p1=seg[0] if seg is not None else None,
                p2=seg[1] if seg is not None else None,
            )
        )
    return out


def build_arrangement(
    objects: Mapping[str, tuple[float, float]],
    mode: ArrangementMode = "LF",
    bounds: Optional[tuple[float, float, float, float]] = None,
    r_nyquist: float = 0.30,
    degeneracy_tol: float = 1.0e-4,
    allowed_relations: Optional[set[tuple[str, str, str]]] = None,
) -> ArrangementResult:
    """Build exact free-plane arrangement A_L / A_F / A_LF and clip polygons to scene bounds.

    When `allowed_relations` is provided (canonical `(kind, a, b)` tuples), only lines
    corresponding to surviving relations are inserted, merging suppressed slivers into
    larger macro-cells.
    """
    if mode not in ("L", "F", "LF"):
        raise ValueError(f"Unsupported arrangement mode {mode!r}; expected 'L', 'F', or 'LF'")
    n = len(objects)
    view_bounds = (
        tuple(float(v) for v in bounds) if bounds is not None else _default_view_bounds(objects)
    )
    lines = _build_arrangement_lines(objects, mode, allowed_relations=allowed_relations) if n >= 2 else []
    if n < 2 or not lines:
        bx0, bx1, by0, by1 = view_bounds
        box = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]
        center, r_in = chebyshev_center_and_radius(box)
        ids = tuple(sorted(objects.keys()))
        cls: CellClass = "stable" if r_in >= r_nyquist else "sliver"
        cell = ArrangementCell(
            cell_id=0,
            vertices=tuple(box),
            area=polygon_area(box),
            chebyshev_center=center,
            r_in=r_in,
            classification=cls,
            is_external=True,
            left_order=ids,
            front_order=ids,
            sigma_signs=(),
            tau_signs=(),
        )
        return ArrangementResult(
            mode=mode,
            n_objects=n,
            bounds=view_bounds,  # type: ignore[arg-type]
            r_nyquist=float(r_nyquist),
            degeneracy_tol=float(degeneracy_tol),
            free_plane_count=1,
            num_outer_orders_free=1,
            lines=(),
            cells=(cell,),
        )

    fx0, fx1, fy0, fy1 = _default_free_bounds(objects, lines)
    polys: list[list[tuple[float, float]]] = [[(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)]]
    for ln in lines:
        nxt: list[list[tuple[float, float]]] = []
        for poly in polys:
            nxt.extend(_split_polygon_by_line(poly, ln.nx, ln.ny, ln.c))
        polys = nxt

    free_count = 0
    outer_orders_seen: set[tuple[str, ...]] = set()
    clipped_cells: list[ArrangementCell] = []
    tol = float(degeneracy_tol)
    r_nyq = float(r_nyquist)

    for poly in polys:
        f_center, f_rin = chebyshev_center_and_radius(poly)
        if f_rin <= tol:
            continue
        free_count += 1
        is_ext, l_ord, f_ord, sig_s, tau_s = _evaluate_cell_orders(objects, f_center, mode)
        if is_ext and l_ord is not None:
            outer_orders_seen.add(l_ord)

        cpoly = clip_polygon_to_bounds(poly, view_bounds)  # type: ignore[arg-type]
        if len(cpoly) < 3:
            continue
        c_center, c_rin = chebyshev_center_and_radius(cpoly)
        if c_rin <= tol:
            continue
        cls = "stable" if c_rin >= r_nyq else "sliver"
        clipped_cells.append(
            ArrangementCell(
                cell_id=len(clipped_cells),
                vertices=tuple(cpoly),
                area=polygon_area(cpoly),
                chebyshev_center=c_center,
                r_in=c_rin,
                classification=cls,
                is_external=is_ext,
                left_order=l_ord,
                front_order=f_ord,
                sigma_signs=sig_s,
                tau_signs=tau_s,
            )
        )

    clipped_lines: list[ArrangementLine] = []
    for ln in lines:
        seg = _clip_line_to_bounds(ln, view_bounds)  # type: ignore[arg-type]
        clipped_lines.append(
            ArrangementLine(
                kind=ln.kind,
                a=ln.a,
                b=ln.b,
                nx=ln.nx,
                ny=ln.ny,
                c=ln.c,
                p1=seg[0] if seg is not None else None,
                p2=seg[1] if seg is not None else None,
            )
        )

    return ArrangementResult(
        mode=mode,
        n_objects=n,
        bounds=view_bounds,  # type: ignore[arg-type]
        r_nyquist=r_nyq,
        degeneracy_tol=tol,
        free_plane_count=free_count,
        num_outer_orders_free=len(outer_orders_seen) if mode != "F" else free_count,
        lines=tuple(clipped_lines),
        cells=tuple(clipped_cells),
    )


def reclassify_arrangement_nyquist(
    result: ArrangementResult,
    r_nyquist: float,
) -> ArrangementResult:
    """Re-classify cells as 'stable' vs 'sliver' for a new r_nyquist without rebuilding geometry."""
    r_nyq = float(r_nyquist)
    cells = tuple(
        replace(c, classification=("stable" if c.r_in >= r_nyq else "sliver"))
        for c in result.cells
    )
    return replace(result, r_nyquist=r_nyq, cells=cells)


# ---------------------------------------------------------------------------
# n = 4 diagnostics: order type (14 vs 12) & Delaunay flip
# ---------------------------------------------------------------------------

def _ser_circle(cc: Optional[tuple[tuple[float, float], float]]) -> Optional[dict[str, Any]]:
    if cc is None:
        return None
    (cx, cy), r = cc
    return {"center": [round(cx, 4), round(cy, 4)], "radius": round(r, 4)}


def diagnose_n4_order_type_and_delaunay(
    objects: Mapping[str, tuple[float, float]],
    collinear_tol: float = 1.0e-6,
    degeneracy_tol: float = 1.0e-4,
    cocircular_tol_m: float = 0.02,
    cocircular_angle_tol_deg: float = 1.0,
) -> Optional[dict[str, Any]]:
    """Classify n=4 order type (convex_quad 14 vs interior_point 12) and Delaunay diagonal."""
    if len(objects) != 4:
        return None
    ids = sorted(objects.keys())
    has_collinear = any(
        chirotope(objects[a], objects[b], objects[c], tol=collinear_tol) == 0
        for a, b, c in itertools.combinations(ids, 3)
    )
    if has_collinear:
        return {
            "order_type": "collinear_degenerate",
            "expected_outer_orders": None,
            "hull": _convex_hull_ccw(objects, collinear_tol=collinear_tol),
            "interior_landmark": None,
            "forbidden_farthest_landmark": None,
            "delaunay": None,
        }

    hull = _convex_hull_ccw(objects, collinear_tol=collinear_tol)
    if len(hull) == 3:
        interior = next(k for k in ids if k not in hull)
        return {
            "order_type": "interior_point",
            "expected_outer_orders": 12,
            "hull": hull,
            "interior_landmark": interior,
            "forbidden_farthest_landmark": interior,
            "delaunay": None,
        }

    qA, qB, qC, qD = hull
    pA, pB, pC, pD = objects[qA], objects[qB], objects[qC], objects[qD]
    ang_A = _angle_deg_at(pD, pA, pB)
    ang_B = _angle_deg_at(pA, pB, pC)
    ang_C = _angle_deg_at(pB, pC, pD)
    ang_D = _angle_deg_at(pC, pD, pA)
    sum_ac = ang_A + ang_C
    sum_bd = ang_B + ang_D

    cc_abc = circumcircle(pA, pB, pC)
    cc_acd = circumcircle(pA, pC, pD)
    cc_abd = circumcircle(pA, pB, pD)
    cc_bcd = circumcircle(pB, pC, pD)
    d_offset = (
        math.hypot(pD[0] - cc_abc[0][0], pD[1] - cc_abc[0][1]) - cc_abc[1]
        if cc_abc is not None
        else 0.0
    )

    is_cocircular = abs(sum_ac - 180.0) <= 1.0e-4 or abs(d_offset) <= degeneracy_tol
    is_near_cocircular = (
        abs(sum_ac - 180.0) <= cocircular_angle_tol_deg or abs(d_offset) <= cocircular_tol_m
    )

    if is_cocircular:
        status = "cocircular"
        delaunay_diag = None
        non_delaunay_diag = None
        allowed_pair = None
        forbidden_pair = None
        empty_circles = [c for c in (_ser_circle(cc_abc),) if c is not None]
        violating = None
    elif sum_ac > 180.0:
        status = "ac_diagonal"
        delaunay_diag = [qA, qC]
        non_delaunay_diag = [qB, qD]
        allowed_pair = [qA, qC]
        forbidden_pair = [qB, qD]
        empty_circles = [c for c in (_ser_circle(cc_abc), _ser_circle(cc_acd)) if c is not None]
        violating = _ser_circle(cc_abd)
    else:
        status = "bd_diagonal"
        delaunay_diag = [qB, qD]
        non_delaunay_diag = [qA, qC]
        allowed_pair = [qB, qD]
        forbidden_pair = [qA, qC]
        empty_circles = [c for c in (_ser_circle(cc_abd), _ser_circle(cc_bcd)) if c is not None]
        violating = _ser_circle(cc_abc)

    return {
        "order_type": "convex_quad",
        "expected_outer_orders": 14,
        "hull": hull,
        "interior_landmark": None,
        "forbidden_farthest_landmark": None,
        "delaunay": {
            "status": status,
            "is_cocircular": is_cocircular,
            "is_near_cocircular": is_near_cocircular,
            "angles_deg": {
                qA: round(ang_A, 3),
                qB: round(ang_B, 3),
                qC: round(ang_C, 3),
                qD: round(ang_D, 3),
            },
            "angle_sum_ac_deg": round(sum_ac, 4),
            "angle_sum_bd_deg": round(sum_bd, 4),
            "d_offset_m": round(d_offset, 5),
            "delaunay_diagonal": delaunay_diag,
            "non_delaunay_diagonal": non_delaunay_diag,
            "allowed_closest_opposite_pair": allowed_pair,
            "forbidden_closest_opposite_pair": forbidden_pair,
            "empty_circumcircles": empty_circles,
            "violating_circumcircle": violating,
        },
    }


def analyze_qsr_geometry(
    objects: Mapping[str, tuple[float, float]],
    bounds: Optional[tuple[float, float, float, float]] = None,
    r_nyquist: float = 0.30,
    degeneracy_tol: float = 1.0e-4,
    collinear_tol: float = 1.0e-6,
    cocircular_tol_m: float = 0.02,
    cocircular_angle_tol_deg: float = 1.0,
) -> dict[str, Any]:
    """Compute full combinatorial QSR geometry analysis (A_L, A_F, A_LF, chirotopes, n=4)."""
    n = len(objects)
    arr_L = build_arrangement(objects, mode="L", bounds=bounds, r_nyquist=r_nyquist, degeneracy_tol=degeneracy_tol)
    arr_F = build_arrangement(objects, mode="F", bounds=bounds, r_nyquist=r_nyquist, degeneracy_tol=degeneracy_tol)
    arr_LF = build_arrangement(objects, mode="LF", bounds=bounds, r_nyquist=r_nyquist, degeneracy_tol=degeneracy_tol)

    chiro = compute_chirotopes(objects, tol=collinear_tol)
    degen = classify_degeneracies(
        objects,
        collinear_tol=collinear_tol,
        degeneracy_tol=degeneracy_tol,
        cocircular_tol_m=cocircular_tol_m,
        cocircular_angle_tol_deg=cocircular_angle_tol_deg,
    )
    n4 = diagnose_n4_order_type_and_delaunay(
        objects,
        collinear_tol=collinear_tol,
        degeneracy_tol=degeneracy_tol,
        cocircular_tol_m=cocircular_tol_m,
        cocircular_angle_tol_deg=cocircular_angle_tol_deg,
    )
    if n4 is not None:
        n4["actual_outer_orders"] = arr_L.num_outer_orders_free

    syn = theoretical_syntactic_pairs(n)
    theoretical = {
        "n": n,
        "F_L": theoretical_F_L(n),
        "F_F": theoretical_F_F(n),
        "F_LF": theoretical_F_LF(n),
        "syntactic_pairs": syn,
        "realizable_fraction": theoretical_realizable_fraction(n),
        "fiber_bound_o_n5": theoretical_fiber_bound(n),
        "total_walls": theoretical_total_walls(n),
    }
    actual = {
        "F_L": arr_L.free_plane_count,
        "F_F": arr_F.free_plane_count,
        "F_LF": arr_LF.free_plane_count,
        "outer_orders_L": arr_L.num_outer_orders_free,
        "realizable_fraction": arr_LF.free_plane_count / syn if syn > 0 else 0.0,
        "fiber_bound_o_n5": 2 * n * arr_LF.free_plane_count,
    }
    return {
        "n_objects": n,
        "bounds": list(arr_LF.bounds),
        "r_nyquist": float(r_nyquist),
        "degeneracy_tol": float(degeneracy_tol),
        "arrangements": {"L": arr_L, "F": arr_F, "LF": arr_LF},
        "theoretical": theoretical,
        "actual": actual,
        "nyquist": arr_LF.nyquist_summary(),
        "chirotopes": {",".join(k): v for k, v in chiro.items()},
        "degeneracies": degen,
        "n4_diagnostics": n4,
    }


__all__ = [
    "ArrangementCell",
    "ArrangementLine",
    "ArrangementMode",
    "ArrangementResult",
    "CellClass",
    "analyze_qsr_geometry",
    "build_arrangement",
    "build_clipped_arrangement_lines",
    "chebyshev_center_and_radius",
    "chirotope",
    "circumcircle",
    "classify_degeneracies",
    "clip_polygon_to_bounds",
    "compute_chirotopes",
    "diagnose_n4_order_type_and_delaunay",
    "polygon_area",
    "reclassify_arrangement_nyquist",
    "theoretical_F_F",
    "theoretical_F_L",
    "theoretical_F_LF",
    "theoretical_fiber_bound",
    "theoretical_realizable_fraction",
    "theoretical_scaling_table",
    "theoretical_syntactic_pairs",
    "theoretical_total_walls",
]
