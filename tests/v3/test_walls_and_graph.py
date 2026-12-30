"""Level 1 — Symbolic wall deduction, O(1) StateGraph with aliasing, and Dijkstra planner tests."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

from v3.graph import (
    AliasingAwareResolver,
    ExactViewResolver,
    StateGraph,
    TelemetryJSONLWriter,
)
from v3.planner import DijkstraPlanner
from v3.types import IN_FRONT_OF, LEFT_OF, Pose2D, Relation, View, make_wall
from v3.walls import deduce_walls


def _view(vis, rels=()):
    return View(frozenset(vis), frozenset(Relation(*r) for r in rels))


def test_deduce_walls_is_purely_symbolic_signature():
    sig = inspect.signature(deduce_walls)
    params = list(sig.parameters.keys())
    assert "world" not in params
    assert "pose" not in params
    assert "p0" not in params and "p1" not in params
    assert params == ["z0", "z1", "primitive_kind", "sign", "max_visible_objects"]


def test_symbolic_visibility_and_relation_deduction():
    z_empty = _view([])
    z_a = _view(["A"])
    # Rotation CCW enters cone_plus, leaves cone_minus
    res_enter = deduce_walls(z_empty, z_a, "rot", sign=+1)
    assert res_enter.walls == (make_wall("cone_plus", "A"),)
    assert res_enter.edge_category == "visibility"
    assert res_enter.violations == ()

    res_leave = deduce_walls(z_a, z_empty, "rot", sign=+1)
    assert res_leave.walls == (make_wall("cone_minus", "A"),)
    assert res_leave.violations == ()

    # Translation visibility wall
    res_tr = deduce_walls(z_empty, z_a, "trans", sign=+1)
    assert res_tr.walls == (make_wall("visibility", "A"),)
    assert res_tr.edge_category == "visibility"

    # R2 (left_of) flip under translation
    z_ab_1 = _view(["A", "B"], [(LEFT_OF, "A", "B"), (IN_FRONT_OF, "A", "B")])
    z_ab_2 = _view(["A", "B"], [(LEFT_OF, "B", "A"), (IN_FRONT_OF, "A", "B")])
    res_r2 = deduce_walls(z_ab_1, z_ab_2, "trans", sign=+1)
    assert res_r2.walls == (make_wall(LEFT_OF, "A", "B"),)
    assert res_r2.edge_category == "relation"
    assert res_r2.violations == ()

    # R3 (in_front_of) flip under translation
    z_ab_3 = _view(["A", "B"], [(LEFT_OF, "A", "B"), (IN_FRONT_OF, "B", "A")])
    res_r3 = deduce_walls(z_ab_1, z_ab_3, "trans", sign=-1)
    assert res_r3.walls == (make_wall(IN_FRONT_OF, "A", "B"),)
    assert res_r3.edge_category == "relation"
    assert res_r3.violations == ()


def test_non_destructive_invariance_violations():
    z_ab_1 = _view(["A", "B"], [(LEFT_OF, "A", "B"), (IN_FRONT_OF, "A", "B")])
    z_ab_2 = _view(["A", "B"], [(LEFT_OF, "B", "A"), (IN_FRONT_OF, "A", "B")])
    # R1 violation: relation flips during rotation — MUST NOT raise AssertionError!
    res_r1 = deduce_walls(z_ab_1, z_ab_2, "rot", sign=+1)
    rules = {v.rule for v in res_r1.violations}
    assert "R1" in rules

    # E2 violation: both relations flip simultaneously
    z_ab_both = _view(["A", "B"], [(LEFT_OF, "B", "A"), (IN_FRONT_OF, "B", "A")])
    res_e2 = deduce_walls(z_ab_1, z_ab_both, "trans", sign=+1)
    assert "E2_multi_wall" in {v.rule for v in res_e2.violations}
    assert len(res_e2.walls) == 2


def test_state_graph_o1_aliasing_and_dijkstra():
    g = StateGraph()
    z_a = _view(["A"])
    z_b = _view(["B"])
    z_c = _view(["C"])

    # ExactViewResolver merges identical views (E3 parity)
    exact = ExactViewResolver()
    n0 = exact.resolve(z_a, g)
    n1 = exact.resolve(z_a, g)
    assert n0 == n1
    assert g.nodes_for_view(z_a) == [n0]

    # AliasingAwareResolver creates distinct NodeIDs for disconnected poses with same View
    g_alias = StateGraph()
    ar = AliasingAwareResolver(merge_distance=1.5)
    u1 = ar.resolve(z_a, g_alias, pose_hint=Pose2D(0.0, 0.0, 0.0))
    v_b = ar.resolve(z_b, g_alias, pose_hint=Pose2D(0.5, 0.0, 0.0))
    u2 = ar.resolve(z_a, g_alias, pose_hint=Pose2D(6.0, 0.0, 0.0))
    v_c = ar.resolve(z_c, g_alias, pose_hint=Pose2D(6.5, 0.0, 0.0))

    assert u1 != u2
    assert g_alias.view_of(u1) == g_alias.view_of(u2) == z_a
    assert g_alias.nodes_for_view(z_a) == [u1, u2]

    g_alias.link(u1, v_b, make_wall("cone_plus", "B"), "rot", +1)
    g_alias.link(u2, v_c, make_wall("cone_plus", "C"), "rot", +1)

    assert set(g_alias.neighbors(u1).keys()) == {v_b}
    assert set(g_alias.neighbors(u2).keys()) == {v_c}

    planner = DijkstraPlanner(g_alias, rot_cost=1.0, trans_cost=3.0)
    assert planner.plan(u1, lambda nid, _v: nid == v_b) == [u1, v_b]
    assert planner.plan(u1, lambda nid, _v: nid == v_c) is None
    assert planner.plan(u2, lambda nid, _v: nid == v_c) == [u2, v_c]


def test_traversability_weights_and_streaming_jsonl(tmp_path: Path):
    g = StateGraph()
    u = g.add_node(_view(["A"]))
    v_rot = g.add_node(_view(["A", "B"], [(LEFT_OF, "A", "B"), (IN_FRONT_OF, "A", "B")]))
    v_trans = g.add_node(_view(["A", "B"], [(LEFT_OF, "B", "A"), (IN_FRONT_OF, "A", "B")]))
    goal = g.add_node(_view(["B"]))

    g.link(u, v_rot, make_wall("cone_plus", "B"), "rot", +1)
    g.link(v_rot, goal, make_wall("cone_minus", "A"), "rot", +1)
    g.link(u, v_trans, make_wall("visibility", "B"), "trans", +1)
    g.link(v_trans, goal, make_wall("visibility", "A"), "trans", +1)

    planner = DijkstraPlanner(g, rot_cost=1.0, trans_cost=3.0)
    assert planner.plan(u, lambda nid, _v: nid == goal) == [u, v_rot, goal]
    # Heavily penalize rotation branch -> planner switches to translation branch
    planner.add_penalty(u, v_rot, 10.0)
    assert planner.plan(u, lambda nid, _v: nid == goal) == [u, v_trans, goal]

    log_file = tmp_path / "stream.jsonl"
    with TelemetryJSONLWriter(log_file) as writer:
        writer.write({"tick": 0, "node": u, "pose": [0.0, 0.0, 0.0]})
        writer.write({"tick": 1, "node": v_rot, "pose": [0.0, 0.0, math.pi / 4]})
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["node"] == u and lines[1]["node"] == v_rot
