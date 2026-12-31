"""Unit tests for pure QSR combinatorial geometry, Nyquist r_in, and n=4 diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from semantic_states.core.scenarios import load_scenario_preset
from semantic_states.math.combinatorics import (
    analyze_qsr_geometry,
    build_arrangement,
    chebyshev_center_and_radius,
    chirotope,
    circumcircle,
    classify_degeneracies,
    clip_polygon_to_bounds,
    compute_chirotopes,
    diagnose_n4_order_type_and_delaunay,
    polygon_area,
    reclassify_arrangement_nyquist,
    theoretical_F_F,
    theoretical_F_L,
    theoretical_F_LF,
    theoretical_fiber_bound,
    theoretical_realizable_fraction,
    theoretical_scaling_table,
    theoretical_syntactic_pairs,
)

EXPECTED_COUNTS = {
    2: (2, 2, 4),
    3: (7, 6, 21),
    4: (18, 18, 71),
    5: (41, 46, 186),
    6: (85, 101, 410),
}


@pytest.mark.parametrize("n,expected", sorted(EXPECTED_COUNTS.items()))
def test_theoretical_closed_form_counts_n2_to_n6(n: int, expected: tuple[int, int, int]):
    fl, ff, flf = expected
    assert theoretical_F_L(n) == fl
    assert theoretical_F_F(n) == ff
    assert theoretical_F_LF(n) == flf
    assert theoretical_syntactic_pairs(n) == math.factorial(n) ** 2
    assert theoretical_realizable_fraction(n) == pytest.approx(flf / (math.factorial(n) ** 2))
    assert theoretical_fiber_bound(n) == 2 * n * flf


def test_scaling_table_span():
    tbl = theoretical_scaling_table(2, 6)
    assert [r["n"] for r in tbl] == [2, 3, 4, 5, 6]
    assert tbl[-1]["F_LF"] == 410
    assert tbl[-1]["realizable_fraction"] < 0.001

    tbl_default = theoretical_scaling_table()
    assert [r["n"] for r in tbl_default] == list(range(2, 11))


def test_triangle_incircle_matches_exact_formula():
    # Classic 3-4-5 right triangle: area = 6, perimeter = 12, inradius = 1.0, incenter = (1, 1)
    tri = [(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)]
    (cx, cy), r_in = chebyshev_center_and_radius(tri)
    assert abs(cx - 1.0) < 1e-12
    assert abs(cy - 1.0) < 1e-12
    assert abs(r_in - 1.0) < 1e-12


def test_build_arrangement_allowed_relations_merges_cells():
    pts = {"A": (-1.5, -1.0), "B": (1.6, -1.2), "C": (1.4, 1.4), "D": (-1.2, 1.6)}
    full = build_arrangement(pts, mode="LF", bounds=(-4.0, 4.0, -4.0, 4.0))
    subset = {("left_of", "A", "B"), ("in_front_of", "A", "B")}
    filt = build_arrangement(pts, mode="LF", bounds=(-4.0, 4.0, -4.0, 4.0), allowed_relations=subset)
    assert len(filt.lines) == 2
    assert len(filt.cells) == 4
    assert len(filt.cells) < len(full.cells)

    empty = build_arrangement(pts, mode="LF", bounds=(-4.0, 4.0, -4.0, 4.0), allowed_relations=set())
    assert empty.lines == ()
    assert len(empty.cells) == 1
    assert empty.cells[0].classification == "stable"


@pytest.mark.parametrize("n,expected", sorted(EXPECTED_COUNTS.items()))
def test_empirical_arrangement_counts_general_position_n2_to_n6(n: int, expected: tuple[int, int, int]):
    rng = np.random.default_rng(42)
    pts = {chr(65 + i): (float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))) for i in range(n)}
    fl_exp, ff_exp, flf_exp = expected

    arr_L = build_arrangement(pts, mode="L", degeneracy_tol=1.0e-5)
    arr_F = build_arrangement(pts, mode="F", degeneracy_tol=1.0e-5)
    arr_LF = build_arrangement(pts, mode="LF", degeneracy_tol=1.0e-5)

    assert arr_L.free_plane_count == fl_exp
    assert arr_F.free_plane_count == ff_exp
    assert arr_LF.free_plane_count == flf_exp


def test_chirotope_and_collinearity():
    assert chirotope((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)) == 1
    assert chirotope((0.0, 0.0), (0.0, 1.0), (1.0, 0.0)) == -1
    assert chirotope((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)) == 0
    assert chirotope((0.0, 0.0), (2.0, 0.0), (1.0, 1.0e-8), tol=1.0e-6) == 0

    pts = {"A": (0.0, 0.0), "B": (2.0, 0.0), "C": (1.0, 0.0), "D": (1.0, 2.0)}
    ch = compute_chirotopes(pts, tol=1.0e-6)
    assert ch[("A", "B", "C")] == 0
    assert ch[("A", "B", "D")] == 1
    deg = classify_degeneracies(pts)
    assert ["A", "B", "C"] in deg["collinear_triples"]
    assert deg["is_general_position"] is False


def test_n3_presets_including_equilateral_exact_and_yaml():
    for name in ("worked_n3", "obtuse_3"):
        world = load_scenario_preset(name)["world"]
        res = analyze_qsr_geometry(world)
        assert res["actual"]["F_L"] == 7
        assert res["actual"]["F_F"] == 6
        assert res["actual"]["F_LF"] == 21
        assert res["actual"]["outer_orders_L"] == 6

    # YAML equilateral_3 (3-decimal rounded coordinates) with default degeneracy_tol=1e-4 -> 18 cells
    eq_yaml = load_scenario_preset("equilateral_3")["world"]
    res_eq_yaml = analyze_qsr_geometry(eq_yaml, degeneracy_tol=1.0e-4)
    assert res_eq_yaml["actual"]["F_L"] == 7
    assert res_eq_yaml["actual"]["F_F"] == 6
    assert res_eq_yaml["actual"]["F_LF"] == 18
    assert ["A", "B", "C"] in res_eq_yaml["degeneracies"]["equilateral_triples"]

    # Exact sqrt(3) equilateral triangle -> 18 cells even with tighter tol=1e-6
    s3 = math.sqrt(3.0)
    eq_exact = {"A": (-1.5, -0.5 * s3), "B": (1.5, -0.5 * s3), "C": (0.0, s3)}
    res_eq_exact = analyze_qsr_geometry(eq_exact, degeneracy_tol=1.0e-6)
    assert res_eq_exact["actual"]["F_LF"] == 18


def test_n4_presets_order_types_and_cocircular():
    cvx = load_scenario_preset("convex_4")["world"]
    res_cvx = analyze_qsr_geometry(cvx)
    assert res_cvx["actual"]["F_L"] == 18
    assert res_cvx["actual"]["F_F"] == 18
    assert res_cvx["actual"]["outer_orders_L"] == 14
    n4_cvx = res_cvx["n4_diagnostics"]
    assert n4_cvx["order_type"] == "convex_quad"
    assert n4_cvx["expected_outer_orders"] == 14
    assert n4_cvx["actual_outer_orders"] == 14
    assert n4_cvx["delaunay"]["angle_sum_ac_deg"] > 180.0
    assert n4_cvx["delaunay"]["delaunay_diagonal"] == ["A", "C"]
    assert n4_cvx["delaunay"]["forbidden_closest_opposite_pair"] == ["B", "D"]

    intr = load_scenario_preset("interior_4")["world"]
    res_int = analyze_qsr_geometry(intr)
    assert res_int["actual"]["F_L"] == 18
    assert res_int["actual"]["F_F"] == 18
    assert res_int["actual"]["outer_orders_L"] == 12
    n4_int = res_int["n4_diagnostics"]
    assert n4_int["order_type"] == "interior_point"
    assert n4_int["expected_outer_orders"] == 12
    assert n4_int["actual_outer_orders"] == 12
    assert n4_int["interior_landmark"] == "D"
    assert n4_int["forbidden_farthest_landmark"] == "D"
    assert n4_int["delaunay"] is None

    coc = load_scenario_preset("cocircular_4")["world"]
    res_coc = analyze_qsr_geometry(coc)
    assert res_coc["actual"]["F_L"] == 18
    assert res_coc["actual"]["F_F"] == 18
    assert res_coc["actual"]["F_LF"] == 71
    n4_coc = res_coc["n4_diagnostics"]
    assert n4_coc["order_type"] == "convex_quad"
    assert n4_coc["delaunay"]["is_near_cocircular"] is True
    assert n4_coc["delaunay"]["delaunay_diagonal"] == ["B", "D"]


def test_delaunay_flip_across_circumcircle():
    # Base points A, B, C on circle centered at (0, 0) with radius 2.0
    base = {
        "A": (-2.0, 0.0),
        "B": (0.0, -2.0),
        "C": (2.0, 0.0),
    }
    cc = circumcircle(base["A"], base["B"], base["C"])
    assert cc is not None
    assert cc[0][0] == pytest.approx(0.0, abs=1e-9)
    assert cc[0][1] == pytest.approx(0.0, abs=1e-9)
    assert cc[1] == pytest.approx(2.0, abs=1e-9)

    # D strictly outside circumcircle -> angle(A)+angle(C) > 180 -> AC is Delaunay
    d_out = {**base, "D": (0.0, 2.5)}
    diag_out = diagnose_n4_order_type_and_delaunay(d_out)
    assert diag_out["delaunay"]["status"] == "ac_diagonal"
    assert diag_out["delaunay"]["angle_sum_ac_deg"] > 180.0
    assert diag_out["delaunay"]["delaunay_diagonal"] == ["A", "C"]
    assert diag_out["delaunay"]["forbidden_closest_opposite_pair"] == ["B", "D"]
    assert diag_out["delaunay"]["d_offset_m"] > 0.0

    # D strictly inside circumcircle -> angle(A)+angle(C) < 180 -> BD is Delaunay
    d_in = {**base, "D": (0.0, 1.5)}
    diag_in = diagnose_n4_order_type_and_delaunay(d_in)
    assert diag_in["delaunay"]["status"] == "bd_diagonal"
    assert diag_in["delaunay"]["angle_sum_ac_deg"] < 180.0
    assert diag_in["delaunay"]["angle_sum_bd_deg"] > 180.0
    assert diag_in["delaunay"]["delaunay_diagonal"] == ["B", "D"]
    assert diag_in["delaunay"]["forbidden_closest_opposite_pair"] == ["A", "C"]
    assert diag_in["delaunay"]["d_offset_m"] < 0.0

    # D exactly on circumcircle -> cocircular
    d_on = {**base, "D": (0.0, 2.0)}
    diag_on = diagnose_n4_order_type_and_delaunay(d_on)
    assert diag_on["delaunay"]["status"] == "cocircular"
    assert diag_on["delaunay"]["is_cocircular"] is True
    assert diag_on["delaunay"]["angle_sum_ac_deg"] == pytest.approx(180.0, abs=1e-4)


def test_chebyshev_inradius_clipping_and_nyquist_monotonicity():
    sq = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    center, r_in = chebyshev_center_and_radius(sq)
    assert center == pytest.approx((1.0, 1.0), abs=1e-6)
    assert r_in == pytest.approx(1.0, abs=1e-6)
    assert polygon_area(sq) == pytest.approx(4.0, abs=1e-9)

    clipped = clip_polygon_to_bounds(sq, (0.5, 1.5, 0.0, 2.0))
    assert polygon_area(clipped) == pytest.approx(2.0, abs=1e-9)
    _, r_clip = chebyshev_center_and_radius(clipped)
    assert r_clip == pytest.approx(0.5, abs=1e-6)

    # Triangle inradius check (3-4-5 right triangle -> r_in = (3+4-5)/2 = 1.0)
    tri = [(0.0, 0.0), (3.0, 0.0), (0.0, 4.0)]
    tc, tr = chebyshev_center_and_radius(tri)
    assert tc == pytest.approx((1.0, 1.0), abs=1e-6)
    assert tr == pytest.approx(1.0, abs=1e-6)

    world = load_scenario_preset("worked_n3")["world"]
    base = build_arrangement(world, mode="LF", r_nyquist=0.05)
    s_low = base.stable_count
    mid = reclassify_arrangement_nyquist(base, r_nyquist=0.30)
    high = reclassify_arrangement_nyquist(base, r_nyquist=1.20)
    assert s_low >= mid.stable_count >= high.stable_count
    assert mid.stable_count + mid.sliver_count == len(mid.cells)
    assert all(
        (c.classification == "stable") == (c.r_in >= 0.30)
        for c in mid.cells
    )
