"""Unit, integration, and pure-ASGI HTTP/WebSocket tests for src/v3/web/."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from typing import Any

import numpy as np
import pytest

from v3.adapters.sim2d_env import Sim2DEnv
from v3.graph import EdgeInfo
from v3.sensors.oracle import OracleQualitativeSensor
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ObstacleCircle,
    Pose2D,
    Relation,
    RoomBounds,
    View,
    make_wall,
)
from v3.web import SimulationSessionManager, create_app
from v3.web.geometry_inspector import compute_edge_boundary, compute_node_area


# ------------------------------------------------------------------ pure ASGI test helpers


def _asgi_http(
    app,
    method: str,
    path: str,
    query: str = "",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"host", b"testserver")]
    if body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent = False
    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
            for k, v in msg.get("headers", []):
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


def _asgi_ws_read_initial(app, path: str = "/ws") -> dict[str, Any]:
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "subprotocols": [],
        "client": ("127.0.0.1", 50001),
        "server": ("testserver", 80),
    }

    in_q: list[dict[str, Any]] = [
        {"type": "websocket.connect"},
        {"type": "websocket.disconnect", "code": 1000},
    ]
    out_texts: list[str] = []

    async def receive():
        if in_q:
            return in_q.pop(0)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(msg):
        if msg["type"] == "websocket.send" and "text" in msg:
            out_texts.append(msg["text"])

    asyncio.run(app(scope, receive, send))
    assert out_texts, "Expected WebSocket initial snapshot message"
    return json.loads(out_texts[0])


# ------------------------------------------------------------------ geometry_inspector unit tests


def test_compute_node_area_slice_and_s1_exact():
    objects = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sc = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    obs = [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
    bounds = RoomBounds(-5.5, 5.5, -5.0, 5.5)
    env = Sim2DEnv(world=objects, sensor_config=sc, start_pose=Pose2D(0.0, -1.8, math.radians(110.0)), obstacles=obs, room_bounds=bounds)
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)

    view_a = View(frozenset({"A"}), frozenset())
    res_a = compute_node_area(
        view=view_a,
        object_positions=objects,
        sensor_config=sc,
        obstacles=obs,
        room_bounds=bounds,
        theta_deg=110.0,
        mode="both",
        nx=64,
        ny=64,
        n_theta=36,
    )
    assert res_a["slice_area_m2"] > 0.5
    assert res_a["s1_area_m2"] >= res_a["slice_area_m2"]
    assert res_a["valid_thetas_deg"]
    assert res_a["sdf_s1_b64"]
    sdf_s1 = np.frombuffer(base64.b64decode(res_a["sdf_s1_b64"]), dtype=np.uint8)
    assert np.any(sdf_s1 > 128) and np.any(sdf_s1 < 128)
    s1_mask = np.frombuffer(base64.b64decode(res_a["s1_b64"]), dtype=np.uint8)
    assert np.any(s1_mask >= 150)

    # Every strictly interior pixel in the anti-aliased slice (mask >= 128 <=> sdf >= 0) must match OracleQualitativeSensor
    mask = np.frombuffer(base64.b64decode(res_a["slice_b64"]), dtype=np.uint8).reshape(64, 64)
    xs = np.linspace(res_a["bounds"]["min_x"], res_a["bounds"]["max_x"], 64)
    ys = np.linspace(res_a["bounds"]["min_y"], res_a["bounds"]["max_y"], 64)
    iy_list, ix_list = np.nonzero(mask >= 160)
    assert iy_list.size > 0
    for iy, ix in zip(iy_list[:: max(1, iy_list.size // 25)], ix_list[:: max(1, ix_list.size // 25)]):
        env.set_pose(Pose2D(float(xs[ix]), float(ys[iy]), math.radians(110.0)))
        assert sensor.observe(env) == view_a

    # Occlusion callback reduces slice area when blocking A
    res_occ = compute_node_area(
        view=view_a,
        object_positions=objects,
        sensor_config=sc,
        obstacles=obs,
        room_bounds=bounds,
        theta_deg=110.0,
        mode="slice",
        nx=64,
        ny=64,
        n_theta=36,
        occlusion_fn=lambda qx, qy, oid: (oid == "A" and qx > -0.5),
    )
    assert res_occ["slice_area_m2"] < res_a["slice_area_m2"]


def test_compute_edge_boundary_primitives():
    objects = {"A": (-1.0, 0.0), "B": (1.0, 0.0)}
    sc = ConeSensorConfig(r_min=1.0, r_max=4.0, alpha=math.radians(45.0))
    bounds = RoomBounds(-5.0, 5.0, -5.0, 5.0)

    v_l1 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}))
    v_l2 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "B", "A"), Relation(IN_FRONT_OF, "A", "B")}))
    info_l = EdgeInfo(kinds={"trans"}, walls={make_wall(LEFT_OF, "A", "B")}, category="relation", traversals=2)
    b_l = compute_edge_boundary(0, 1, v_l1, v_l2, info_l, objects, sc, bounds)
    assert len(b_l["primitives"]["lines"]) == 1
    ln_l = b_l["primitives"]["lines"][0]
    assert ln_l["color"] == "#C8102E"
    assert ln_l["dashed"] is False
    # Collinear line A-B lies on y = 0
    assert abs(ln_l["p1"][1]) < 1e-6 and abs(ln_l["p2"][1]) < 1e-6

    v_f2 = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "B", "A")}))
    info_f = EdgeInfo(kinds={"trans"}, walls={make_wall(IN_FRONT_OF, "A", "B")}, category="relation", traversals=1)
    b_f = compute_edge_boundary(0, 1, v_l1, v_f2, info_f, objects, sc, bounds)
    assert len(b_f["primitives"]["lines"]) == 1
    ln_f = b_f["primitives"]["lines"][0]
    assert ln_f["dashed"] is True
    # Perpendicular bisector of (-1,0) and (1,0) lies on x = 0
    assert abs(ln_f["p1"][0]) < 1e-6 and abs(ln_f["p2"][0]) < 1e-6

    v_a = View(frozenset({"A"}), frozenset())
    v_empty = View(frozenset(), frozenset())
    info_v = EdgeInfo(kinds={"rot"}, walls={make_wall("visibility", "A")}, category="visibility", traversals=3)
    crossings = [{"pose": [-1.0, -2.0, math.pi / 4.0], "kind": "rot", "from": 0, "to": 1}]
    b_v = compute_edge_boundary(0, 1, v_a, v_empty, info_v, objects, sc, bounds, crossings=crossings)
    assert len(b_v["primitives"]["circles"]) == 2
    assert len(b_v["primitives"]["rays"]) == 1


# ------------------------------------------------------------------ SimulationSessionManager integration


def test_session_manager_2d_explore_and_navigate():
    mgr = SimulationSessionManager()
    try:
        resp = mgr.start_exploration(
            {
                "backend": "2d",
                "scenario": "2obj",
                "explorer": "active_frontier",
                "controller": "clf_cbf",
                "kinematics": "holonomic",
                "speed": 0,
            }
        )
        assert resp["ok"] is True
        assert mgr.wait_until_idle(timeout=30.0)
        snap = mgr.get_snapshot()
        assert snap["status"] == "done"
        assert snap["collisions"] == 0
        assert snap["gt_comparison"]["node_f1"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["edge_f1"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_node_volume_recall"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_node_area_recall"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_edge_recall"] == pytest.approx(1.0)
        assert len(snap["trajectory"]) > 10
        phases = {entry["phase"] for entry in snap["reasoning_log"]}
        assert "sweep" in phases
        assert "done" in phases

        # Every node has a discovery_pose, every edge has at least one crossing
        for nd in snap["graph"]["nodes"]:
            meta = snap["node_meta"][str(nd["id"])]
            assert len(meta["discovery_pose"]) == 3
        for e in snap["graph"]["edges"]:
            lo, hi = sorted((e["u"], e["v"]))
            assert snap["edge_crossings"].get(f"{lo}-{hi}")

        # Navigate to a different discovered node
        cur_nid = snap["current_node"]
        other_nid = next(nd["id"] for nd in snap["graph"]["nodes"] if nd["id"] != cur_nid)
        nav_resp = mgr.navigate_to_node(other_nid)
        assert nav_resp["ok"] is True
        assert mgr.wait_until_idle(timeout=20.0)
        snap2 = mgr.get_snapshot()
        assert snap2["status"] == "done"
        assert snap2["collisions"] == 0
        assert any(pt["phase"] == "nav" for pt in snap2["trajectory"])
    finally:
        mgr.close()


def test_session_manager_panda3d_smoke():
    mgr = SimulationSessionManager()
    try:
        mgr.start_exploration(
            {
                "backend": "panda3d",
                "scenario": "2obj",
                "explorer": "active_frontier",
                "controller": "clf_cbf",
                "kinematics": "holonomic",
                "occlusion_3d": False,
                "speed": 0,
            }
        )
        assert mgr.wait_until_idle(timeout=35.0)
        snap = mgr.get_snapshot()
        assert snap["status"] == "done"
        assert snap["collisions"] == 0
        assert snap["gt_comparison"]["node_f1"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["edge_f1"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_node_volume_recall"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_node_area_recall"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_edge_recall"] == pytest.approx(1.0)
    finally:
        mgr.close()


# ------------------------------------------------------------------ FastAPI pure-ASGI HTTP + WS tests


def test_fastapi_http_and_websocket_endpoints():
    mgr = SimulationSessionManager()
    app = create_app(session_manager=mgr)
    try:
        code, _h, body = _asgi_http(app, "GET", "/")
        assert code == 200
        assert b"Semantic States" in body
        assert b"world-canvas" in body

        code, _h, _ = _asgi_http(app, "GET", "/static/app.js")
        assert code == 200
        code, _h, _ = _asgi_http(app, "GET", "/static/styles.css")
        assert code == 200

        code, _h, start_body = _asgi_http(
            app,
            "POST",
            "/api/start",
            body={"backend": "2d", "scenario": "2obj", "explorer": "active_frontier", "speed": 0},
        )
        assert code == 200
        assert json.loads(start_body)["ok"] is True
        assert mgr.wait_until_idle(timeout=30.0)

        code, _h, snap_body = _asgi_http(app, "GET", "/api/snapshot")
        assert code == 200
        snap = json.loads(snap_body)
        assert snap["gt_comparison"]["edge_f1"] == pytest.approx(1.0)

        nid = snap["graph"]["nodes"][0]["id"]
        code, _h, area_body = _asgi_http(app, "GET", "/api/cell_area", query=f"node_id={nid}&mode=both")
        assert code == 200
        area = json.loads(area_body)
        assert area["slice_b64"]
        assert area["s1_b64"]

        edge = snap["graph"]["edges"][0]
        code, _h, wall_body = _asgi_http(app, "GET", "/api/edge_wall", query=f"u={edge['u']}&v={edge['v']}")
        assert code == 200
        wall = json.loads(wall_body)
        assert wall["primitives"]

        for payload in ({"action": "pause"}, {"action": "resume"}, {"action": "stop"}):
            code, _h, _ = _asgi_http(app, "POST", "/api/control", body=payload)
            assert code == 200

        ws_snap = _asgi_ws_read_initial(app, "/ws")
        assert ws_snap["type"] == "snapshot"
        assert ws_snap["protocol_version"] == "v3.1-ros-ready"
        assert len(ws_snap["graph"]["nodes"]) == 7
    finally:
        mgr.close()


@pytest.mark.parametrize("explorer_key", ["orbit_port", "unexplored_port", "nbv_set_cover"])
def test_session_manager_supports_new_metric_free_explorers(explorer_key):
    mgr = SimulationSessionManager()
    try:
        resp = mgr.start_exploration(
            {
                "backend": "2d",
                "scenario": "2obj",
                "explorer": explorer_key,
                "speed": 0,
            }
        )
        assert resp["ok"] is True
        assert mgr.wait_until_idle(timeout=20.0)
        snap = mgr.get_snapshot()
        assert snap["status"] == "done"
        assert snap["collisions"] == 0
        assert snap["gt_comparison"]["node_f1"] == pytest.approx(1.0)
        if explorer_key == "nbv_set_cover":
            assert snap["gt_comparison"]["edge_f1"] == pytest.approx(1.0)
            assert snap["gt_comparison"]["weighted_edge_recall"] == pytest.approx(1.0)
        else:
            # Legacy v3.0 finite-room explorers clipped by the lab-scale room proximity shield
            assert snap["gt_comparison"]["edge_f1"] >= 0.80
        assert snap["gt_comparison"]["weighted_node_volume_recall"] == pytest.approx(1.0)
        assert snap["gt_comparison"]["weighted_node_area_recall"] == pytest.approx(1.0)
    finally:
        mgr.close()


def test_sandbox_http_endpoints_isolated_motion():
    mgr = SimulationSessionManager()
    app = create_app(session_manager=mgr)
    try:
        code, _h, body = _asgi_http(
            app, "POST", "/api/sandbox/init", body={"backend": "2d", "scenario": "2obj"}
        )
        assert code == 200
        st0 = json.loads(body)
        assert len(st0["fibre_s1"]) == 72
        assert st0["cell_area"]["slice_b64"]
        assert st0["wall_proximities"]

        # Full isolated rotation triggers real visibility events with locked (x, y)
        p0 = st0["pose"]
        code, _h, rbody = _asgi_http(
            app, "POST", "/api/sandbox/move", body={"mode": "rotate", "dtheta_deg": 360.0}
        )
        assert code == 200
        st1 = json.loads(rbody)
        assert abs(st1["pose"][0] - p0[0]) < 1e-4
        assert abs(st1["pose"][1] - p0[1]) < 1e-4
        assert len(st1["recent_events"]) > 0
        assert len(st1["graph"]["edges"]) > 0

        # Isolated translation keeps theta locked
        th_before = st1["pose"][2]
        code, _h, tbody = _asgi_http(
            app, "POST", "/api/sandbox/move", body={"mode": "translate", "dist": 0.4}
        )
        assert code == 200
        st2 = json.loads(tbody)
        assert abs(st2["pose"][2] - th_before) < 1e-3

        # Direct set_pose with theta=None keeps theta locked
        code, _h, sbody = _asgi_http(
            app, "POST", "/api/sandbox/move", body={"mode": "set_pose", "x": 1.2, "y": -1.5, "theta": None}
        )
        assert code == 200
        st3 = json.loads(sbody)
        assert abs(st3["pose"][2] - st2["pose"][2]) < 1e-3

        # Edge wall endpoint on sandbox graph
        e = st1["graph"]["edges"][0]
        code, _h, wbody = _asgi_http(
            app, "GET", "/api/sandbox/edge_wall", query=f"u={e['u']}&v={e['v']}"
        )
        assert code == 200
        assert json.loads(wbody)["primitives"]

        # Reset returns clean initial state
        code, _h, reset_body = _asgi_http(app, "POST", "/api/sandbox/reset", body={})
        assert code == 200
        assert len(json.loads(reset_body)["recent_events"]) == 0
    finally:
        mgr.close()


def test_scenarios_generator_2_to_10_and_touching_cluster():
    from v3.web.scenarios import generate_2d_scenario

    for n in range(2, 11):
        for layout in ("default", "random", "touching_cluster"):
            sc = generate_2d_scenario(n_objects=n, layout=layout, seed=3)
            obs = sc["obstacles"]
            assert len(obs) == n
            # Strict non-overlap: touching (dist == r_i + r_j) is allowed!
            for i in range(n):
                for j in range(i + 1, n):
                    d = math.hypot(obs[i].x - obs[j].x, obs[i].y - obs[j].y)
                    assert d >= obs[i].radius + obs[j].radius - 1e-4, f"Overlap in n={n}, layout={layout}"
            # Start pose must remain collision-free
            st = sc["start_pose"]
            for o in obs:
                assert math.hypot(st.x - o.x, st.y - o.y) >= o.radius + 0.30
            # Lab-scale room invariants: safe clearance around every object + guaranteed 360° visibility
            from v3.scenarios import _max_dist_to_nearest_object

            b = sc["room_bounds"]
            req_margin = sc["sensor_config"].r_min + 0.30 + 0.45
            for o in obs:
                assert o.x - b.min_x >= req_margin, f"Left wall margin violated in n={n}, layout={layout}"
                assert b.max_x - o.x >= req_margin, f"Right wall margin violated in n={n}, layout={layout}"
                assert o.y - b.min_y >= req_margin, f"Bottom wall margin violated in n={n}, layout={layout}"
                assert b.max_y - o.y >= req_margin, f"Top wall margin violated in n={n}, layout={layout}"
            assert _max_dist_to_nearest_object(sc["world"], b, 0.30) < sc["sensor_config"].r_max


def test_smooth_sdf_gradient_field_and_walls_overlay():
    from v3.web.geometry_inspector import compute_all_walls_overlay, compute_gradient_field

    objects = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    sc = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    obs = [ObstacleCircle("A", -0.9, 0.3, 0.25), ObstacleCircle("B", 0.9, 0.9, 0.25)]
    bounds = RoomBounds(-5.5, 5.5, -5.0, 5.5)
    env = Sim2DEnv(world=objects, sensor_config=sc, start_pose=Pose2D(0.0, -1.8, math.radians(110.0)), obstacles=obs, room_bounds=bounds)

    view_a = View(frozenset({"A"}), frozenset())
    view_ab = View(frozenset({"A", "B"}), frozenset({Relation(LEFT_OF, "A", "B"), Relation(IN_FRONT_OF, "A", "B")}))

    area = compute_node_area(view_a, objects, sc, obs, bounds, theta_deg=110.0, mode="slice", nx=80, ny=80)
    sdf = np.frombuffer(base64.b64decode(area["sdf_slice_b64"]), dtype=np.uint8)
    sdf_b = np.frombuffer(base64.b64decode(area["sdf_beta_b64"]), dtype=np.uint8)
    assert np.any(sdf > 128) and np.any(sdf < 128)
    assert np.any(sdf_b > 128) and np.any(sdf_b < 128)

    g_cen = compute_gradient_field(env, view_a, None, (), Pose2D(-1.0, -1.5, math.radians(110.0)), 110.0, stage="centre", grid_n=13)
    assert g_cen["stage"] == "centre"
    assert len(g_cen["arrows"]) > 20

    g_gate = compute_gradient_field(
        env,
        view_a,
        view_ab,
        (make_wall("visibility", "B"),),
        Pose2D(-0.5, -1.5, math.radians(90.0)),
        90.0,
        stage="open_gate",
        grid_n=13,
    )
    assert g_gate["stage"] == "open_gate"
    assert g_gate["face_pose"] is not None
    assert g_gate["gate_wall"] is not None
    assert len(g_gate["arrows"]) > 20

    g_default = compute_gradient_field(env, view_a, None, (), Pose2D(-1.0, -1.5, math.radians(110.0)), 110.0, stage="centre")
    assert g_default["grid_n"] >= 29
    assert len(g_default["arrows"]) > 300

    ov = compute_all_walls_overlay(objects, sc, bounds, Pose2D(0.0, -1.8, 0.0))
    assert len(ov["circles"]) == 4  # r_min/r_max for A and B
    assert len(ov["lines"]) == 2    # h_L and h_F for (A, B)
    assert len(ov["cone_rays"]) == 2
    for ln in ov["lines"]:
        assert ln["objects"] == ["A", "B"]
        assert "label_pos" in ln and len(ln["label_pos"]) == 2
        for pt in (ln["p1"], ln["p2"]):
            for oid in ("A", "B"):
                ox, oy = objects[oid]
                assert math.hypot(pt[0] - ox, pt[1] - oy) <= sc.r_max + 1e-2


def test_web_api_gradient_walls_and_4obj_touching_cluster():
    mgr = SimulationSessionManager()
    app = create_app(session_manager=mgr)
    try:
        # Start a 4-object touching-cluster simulation via API
        code, _h, body = _asgi_http(
            app,
            "POST",
            "/api/start",
            body={
                "backend": "2d",
                "n_objects": 4,
                "layout": "touching_cluster",
                "explorer": "nbv_set_cover",
                "speed": 0,
            },
        )
        assert code == 200
        assert mgr.wait_until_idle(timeout=120.0)
        snap = mgr.get_snapshot()
        assert snap["status"] == "done"
        assert snap["collisions"] == 0
        assert snap["gt_comparison"]["theoretical_nodes"] >= snap["gt_comparison"]["gt_nodes"]

        code, _h, gbody = _asgi_http(app, "GET", "/api/gradient_field", query="stage=centre")
        assert code == 200
        assert json.loads(gbody)["arrows"]

        code, _h, wbody = _asgi_http(app, "GET", "/api/walls_overlay")
        assert code == 200
        assert json.loads(wbody)["circles"]

        # Sandbox 6-object random + gradient/walls endpoints
        code, _h, sb0 = _asgi_http(app, "POST", "/api/sandbox/init", body={"backend": "2d", "n_objects": 6, "layout": "random", "seed": 2})
        assert code == 200
        assert len(json.loads(sb0)["world"]["objects"]) == 6

        code, _h, sbg = _asgi_http(app, "GET", "/api/sandbox/gradient_field", query="stage=centre")
        assert code == 200
        assert json.loads(sbg)["arrows"]

        code, _h, sbw = _asgi_http(app, "GET", "/api/sandbox/walls_overlay")
        assert code == 200
        assert len(json.loads(sbw)["circles"]) == 12
    finally:
        mgr.close()


def test_sandbox_complete_graph_partition_gradient_and_transition():
    from v3.web.scenarios import generate_2d_scenario

    mgr = SimulationSessionManager()
    app = create_app(session_manager=mgr)
    try:
        code, _h, body = _asgi_http(
            app, "POST", "/api/sandbox/init", body={"backend": "2d", "n_objects": 2, "layout": "default"}
        )
        assert code == 200
        st0 = json.loads(body)
        # Complete exact GT graph is pre-loaded immediately (zero exploration)
        assert st0["gt_method"] == "exact"
        assert len(st0["graph"]["nodes"]) == 7
        assert len(st0["graph"]["edges"]) == 14

        # Fixed-theta multi-state partition covers multiple states at hi-res (320x320) and matches OracleQualitativeSensor
        pt = st0["theta_partition"]
        assert pt["nx"] == 320 and pt["ny"] == 320
        assert len(pt["states"]) >= 2
        assert pt["label_grid_b64"]
        # Natural-language + formula labels present in wall_proximities and states
        assert any("g_max" in wp["label"] or "g_min" in wp["label"] for wp in st0["wall_proximities"])
        assert all(("sin." in s["relations_short"] or "davanti" in s["relations_short"]) for s in pt["states"] if s["relations_short"])

        # Delta move payload omits theta_partition when heading theta is unchanged
        code, _h, dbody = _asgi_http(
            app,
            "POST",
            "/api/sandbox/move",
            body={"mode": "set_pose", "x": 0.4, "y": -1.7, "theta": None, "delta": True},
        )
        assert code == 200
        d_st = json.loads(dbody)
        assert d_st["theta_partition_unchanged"] is True
        assert d_st["theta_partition"] is None
        assert "graph" not in d_st
        label_grid = np.frombuffer(base64.b64decode(pt["label_grid_b64"]), dtype="<u2").reshape(pt["ny"], pt["nx"])
        idx_to_view = {
            s["label_idx"]: (
                frozenset(
                    nd["view"]["visible"]
                ),
                frozenset(tuple(r) for r in nd["view"]["relations"]),
            )
            for s in pt["states"]
            for nd in st0["graph"]["nodes"]
            if nd["id"] == s["id"]
        }
        sc_data = generate_2d_scenario(n_objects=2, layout="default", seed=0)
        env = Sim2DEnv(
            world=sc_data["world"],
            sensor_config=sc_data["sensor_config"],
            start_pose=sc_data["start_pose"],
            obstacles=sc_data["obstacles"],
            room_bounds=sc_data["room_bounds"],
        )
        sensor = OracleQualitativeSensor(env, occlusion_3d=False)
        xs = np.linspace(pt["bounds"]["min_x"], pt["bounds"]["max_x"], pt["nx"])
        ys = np.linspace(pt["bounds"]["min_y"], pt["bounds"]["max_y"], pt["ny"])
        th_rad = math.radians(pt["theta_deg"])
        # Spot-check strictly interior pixels across multiple states
        checked = 0
        for s in pt["states"]:
            if s["area_m2"] < 0.25:
                continue
            ys_s, xs_s = np.nonzero(label_grid == s["label_idx"])
            mid = ys_s.size // 2
            iy, ix = int(ys_s[mid]), int(xs_s[mid])
            env.set_pose(Pose2D(float(xs[ix]), float(ys[iy]), th_rad))
            v = sensor.observe(env)
            exp_vis, exp_rel = idx_to_view[s["label_idx"]]
            assert v.visible == exp_vis
            assert {(r.kind, r.a, r.b) for r in v.relations} == exp_rel
            checked += 1
        assert checked >= 2

        # Exact S^1 fibre sectors cover 360 degrees and map to valid GT nodes
        sectors = st0["fibre_sectors"]
        assert sectors
        total_span = sum(s["span_deg"] for s in sectors)
        assert total_span == pytest.approx(360.0, abs=0.5)
        assert st0["current_node"] in st0["fibre_node_ids"]
        assert all(s["node_id"] >= 0 for s in sectors)

        # Pick current node u and an adjacent neighbor v
        u = st0["current_node"]
        adj_edge = next(e for e in st0["graph"]["edges"] if e["u"] == u or e["v"] == u)
        v = adj_edge["v"] if adj_edge["u"] == u else adj_edge["u"]

        # Node area endpoint for arbitrary node
        code, _h, nabody = _asgi_http(app, "GET", "/api/sandbox/node_area", query=f"node_id={v}")
        assert code == 200
        na = json.loads(nabody)
        assert na["sdf_beta_b64"] and na["node_id"] == v

        # 1-state gradient (centre Phi_u)
        code, _h, g1body = _asgi_http(
            app, "GET", "/api/sandbox/gradient_field", query=f"src_node={u}&stage=centre"
        )
        assert code == 200
        g1 = json.loads(g1body)
        assert g1["stage"] == "centre"
        assert g1["src_node"] == u and g1["dst_node"] is None
        assert len(g1["arrows"]) > 50
        assert g1["src_area"]["sdf_beta_b64"]

        # 2-state gradient (open_gate u -> v) and inverted (v -> u)
        code, _h, g2body = _asgi_http(
            app, "GET", "/api/sandbox/gradient_field", query=f"src_node={u}&dst_node={v}&stage=open_gate"
        )
        assert code == 200
        g2 = json.loads(g2body)
        assert g2["stage"] == "open_gate"
        assert g2["is_adjacent"] is True
        assert g2["gate_wall"] is not None
        assert g2["edge_boundary"]["primitives"]
        assert g2["src_area"]["sdf_beta_b64"] and g2["dst_area"]["sdf_beta_b64"]

        code, _h, ginv_body = _asgi_http(
            app, "GET", "/api/sandbox/gradient_field", query=f"src_node={v}&dst_node={u}&stage=open_gate"
        )
        assert code == 200
        ginv = json.loads(ginv_body)
        assert ginv["src_node"] == v and ginv["dst_node"] == u
        assert ginv["stage"] == "open_gate"

        # Executable gradient-following transitions: clf_cbf holonomic, clf_cbf diff_drive, funnel
        for ctrl, kin in (("clf_cbf", "holonomic"), ("clf_cbf", "diff_drive"), ("funnel", "holonomic")):
            code, _h, rbody = _asgi_http(app, "POST", "/api/sandbox/reset", body={})
            assert code == 200
            st_r = json.loads(rbody)
            su = st_r["current_node"]
            ae = next(e for e in st_r["graph"]["edges"] if e["u"] == su or e["v"] == su)
            sv = ae["v"] if ae["u"] == su else ae["u"]

            code, _h, tbody = _asgi_http(
                app,
                "POST",
                "/api/sandbox/run_transition",
                body={"src_node": su, "dst_node": sv, "controller": ctrl, "kinematics": kin},
            )
            assert code == 200
            tr = json.loads(tbody)
            assert tr["ok"] is True
            assert tr["reached"] is True, f"Failed transition {ctrl}/{kin}: {su}->{sv}"
            assert tr["collisions"] == 0
            assert len(tr["frames"]) > 0
            assert tr["final_state"]["current_node"] == sv
    finally:
        mgr.close()


def test_sim_config_v31a_validation_and_oracle_explorer_guard():
    from v3.web.session import SimConfig

    c_def = SimConfig.from_dict({})
    assert c_def.pose_source == "oracle"
    assert c_def.geometry_source == "oracle"
    assert c_def.odom_profile == "zero"

    c_loc = SimConfig.from_dict(
        {
            "pose_source": "odom",
            "geometry_source": "egocentric_image",
            "odom_profile": "realistic",
            "explorer": "egocentric_frontier",
        }
    )
    assert c_loc.pose_source == "odom"
    assert c_loc.geometry_source == "egocentric_image"
    assert c_loc.odom_profile == "realistic"

    # Legacy local_estimated alias is completely removed
    with pytest.raises(ValueError, match="geometry_source"):
        SimConfig.from_dict({"pose_source": "odom", "geometry_source": "local_estimated"})

    with pytest.raises(ValueError, match="oracle_upper_bound"):
        SimConfig.from_dict(
            {
                "pose_source": "odom",
                "geometry_source": "egocentric_image",
                "explorer": "oracle_upper_bound",
            }
        )

    mgr = SimulationSessionManager()
    app = create_app(session_manager=mgr)
    try:
        code, _h, body = _asgi_http(
            app,
            "POST",
            "/api/start",
            body={
                "pose_source": "odom",
                "geometry_source": "egocentric_image",
                "explorer": "oracle_upper_bound",
            },
        )
        assert code == 400
        assert "oracle_upper_bound" in json.loads(body)["detail"]

        code, _h, uib = _asgi_http(app, "GET", "/api/ui_config")
        assert code == 200
        ui = json.loads(uib)
        assert "odometry" in ui
        assert {"zero", "realistic", "stress"} <= set(ui["odometry"]["profiles"])
    finally:
        mgr.close()


def test_session_manager_v31a_local_explore_and_navigate(tmp_path):
    runs_dir = tmp_path / "runs"
    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        resp = mgr.start_exploration(
            {
                "backend": "2d",
                "n_objects": 2,
                "seed": 0,
                "explorer": "egocentric_frontier",
                "controller": "clf_cbf",
                "kinematics": "holonomic",
                "pose_source": "odom",
                "geometry_source": "egocentric_image",
                "odom_profile": "realistic",
                "save_replay": True,
                "replay_label": "Web Egocentric",
                "speed": 0,
            }
        )
        assert resp["ok"] is True
        assert mgr.wait_until_idle(timeout=45.0)
        snap = mgr.get_snapshot()
        assert snap["status"] == "done"
        assert snap["collisions"] == 0
        assert snap["config"]["pose_source"] == "odom"
        assert snap["config"]["geometry_source"] == "egocentric_image"
        assert snap["config"]["odom_profile"] == "realistic"

        assert snap["odom_pose"] is not None and len(snap["odom_pose"]) == 3
        assert len(snap["odom_trajectory"]) > 10
        assert snap["drift_m"] is not None and snap["drift_m"] > 0.0
        assert snap["max_drift_m"] is not None and snap["max_drift_m"] >= snap["drift_m"]
        # Zero persistent centroid estimator in runtime!
        assert "lm_brmse_m" not in snap
        assert "est_pos" not in snap
        assert snap["semantic_wall_err_m"] is not None
        assert "empirical_walls" in snap
        assert snap["visual_obs"] is not None and "detections" in snap["visual_obs"]

        # range_scan present with 72 beams
        rs = snap["range_scan"]
        assert rs is not None and len(rs["ranges"]) == 72 and "cbf_thresh" in rs

        # /api/walls_overlay returns valid GT walls
        code, _h, wbody = _asgi_http(app, "GET", "/api/walls_overlay")
        assert code == 200
        wo = json.loads(wbody)
        assert len(wo["circles"]) >= 2

        # Closed-loop navigation in local mode with 0 collisions
        cur = int(snap["current_node"])
        target = next(int(n["id"]) for n in snap["graph"]["nodes"] if int(n["id"]) != cur)
        nav_resp = mgr.navigate_to_node(target)
        assert nav_resp["ok"] is True
        assert mgr.wait_until_idle(timeout=30.0)
        snap2 = mgr.get_snapshot()
        assert snap2["status"] == "done"
        assert snap2["collisions"] == 0
        assert snap2["current_node"] == target
    finally:
        mgr.close()


