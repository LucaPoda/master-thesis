"""Pure-ASGI HTTP & WebSocket tests for Semantic States v4 Web shell & Tab 1 API."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import numpy as np

from semantic_states.core.command_bus import InProcessCommandBus
from semantic_states.core.types import RobotCommand
from semantic_states.web import create_app


def _asgi_http(
    app,
    method: str,
    path: str,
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
        "query_string": b"",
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


def _asgi_ws_exchange(app, outbound: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": "/ws",
        "raw_path": b"/ws",
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "subprotocols": [],
        "client": ("127.0.0.1", 50001),
        "server": ("testserver", 80),
    }

    in_msgs: list[dict[str, Any]] = [{"type": "websocket.connect"}]
    for payload in outbound:
        in_msgs.append({"type": "websocket.receive", "text": json.dumps(payload)})
    in_msgs.append({"type": "websocket.disconnect", "code": 1000})
    in_iter = iter(in_msgs)
    received: list[dict[str, Any]] = []

    async def receive():
        return next(in_iter, {"type": "websocket.disconnect", "code": 1000})

    async def send(msg):
        if msg["type"] == "websocket.send" and "text" in msg:
            received.append(json.loads(msg["text"]))

    asyncio.run(app(scope, receive, send))
    return received


def test_health_static_and_tab1_lab_endpoints():
    app = create_app()

    st, _h, raw = _asgi_http(app, "GET", "/api/health")
    assert st == 200
    health = json.loads(raw)
    assert health["ok"] is True
    assert health["protocol_version"] == "v4.0-ros-ready"

    st, _h, raw = _asgi_http(app, "GET", "/api/ui_config")
    assert st == 200
    assert json.loads(raw)["protocol_version"] == "v4.0-ros-ready"

    st, _h, raw = _asgi_http(app, "GET", "/")
    assert st == 200
    assert b"Semantic States v4" in raw

    st, _h, raw = _asgi_http(app, "GET", "/static/js/main.js")
    assert st == 200
    assert b"mountTab1" in raw

    for asset in (
        "/static/js/core/fiber_wheel.js",
        "/static/js/core/local_cone.js",
        "/static/js/core/layout.js",
        "/static/js/core/graph_renderer.js",
        "/static/js/core/canvas_2d.js",
        "/static/js/core/chart_utils.js",
        "/static/js/core/palette.js",
        "/static/js/tabs/tab2_walls_control.js",
        "/static/js/tabs/tab3_combinatorics.js",
    ):
        st, _h, _raw = _asgi_http(app, "GET", asset)
        assert st == 200, f"Missing static JS module {asset}"

    st, _h, raw = _asgi_http(app, "GET", "/api/lab/scenarios")
    assert st == 200
    names = {s["name"] for s in json.loads(raw)["scenarios"]}
    assert {"2obj", "3obj", "worked_n3", "equilateral_3", "convex_4", "interior_4"} <= names

    scene_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "qx": 0.0,
        "qy": -1.6,
        "theta_deg": 90.0,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/cone/scene", body=scene_body)
    assert st == 200
    scn = json.loads(raw)
    assert len(scn["graph"]["nodes"]) >= 6
    assert len(scn["graph"]["edges"]) >= 6
    assert len(scn["walls_overlay"]["lines"]) == 2

    slice_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "theta_deg": 90.0,
        "qx": 0.0,
        "qy": -1.6,
        "nx": 40,
        "ny": 40,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/cone/slice", body=slice_body)
    assert st == 200
    sl = json.loads(raw)
    assert sl["num_states"] >= 3
    assert "label_grid_b64" in sl and "grid" not in sl
    grid_arr = np.frombuffer(base64.b64decode(sl["label_grid_b64"]), dtype="<u2")
    assert grid_arr.size == 40 * 40
    assert sl["probe"]["visible"] == ["A", "B"]
    assert sl["probe"]["current_node_id"] in {n["id"] for n in scn["graph"]["nodes"]}

    fiber_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "qx": 0.0,
        "qy": -1.6,
        "theta_deg": 90.0,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/cone/fiber", body=fiber_body)
    assert st == 200
    fib = json.loads(raw)
    assert fib["num_distinct_states"] >= 3
    assert all(s["node_id"] in {n["id"] for n in scn["graph"]["nodes"]} for s in fib["sectors"])
    assert all("letter" in s and "start_deg" in s and "end_deg" in s for s in fib["sectors"])

    # Tab 2 — Barriers, gradients & single-hop control
    bar_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "node_id": 0,
        "theta_deg": 90.0,
        "beta": 10.0,
        "beta_excl": 14.0,
        "nx": 32,
        "ny": 32,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/barriers/cell", body=bar_body)
    assert st == 200
    bar = json.loads(raw)
    assert "sdf_slice_b64" in bar and "sdf_beta_b64" in bar
    assert "sdf_s1_b64" in bar and "s1_b64" in bar and "slice_b64" in bar
    assert len(base64.b64decode(bar["sdf_beta_b64"])) == 32 * 32
    assert len(base64.b64decode(bar["sdf_s1_b64"])) == 32 * 32
    assert len(base64.b64decode(bar["s1_b64"])) == 32 * 32
    assert bar["s1_area_m2"] >= bar["slice_area_m2"]
    assert len(bar["analytic_center"]) == 2

    # Pick a connected pair of nodes for gradient & hop tests
    e0 = scn["graph"]["edges"][0]
    src_id, dst_id = int(e0["u"]), int(e0["v"])
    grad_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "src_node": src_id,
        "dst_node": dst_id,
        "stage": "open_gate",
        "grad_theta_mode": "fixed",
        "theta_deg": 90.0,
        "beta": 10.0,
        "grid_n": 36,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/barriers/gradient", body=grad_body)
    assert st == 200
    grad = json.loads(raw)
    assert grad["stage"] == "open_gate"
    assert grad["grad_theta_mode"] == "fixed"
    assert grad["grid_n"] == 36
    assert len(grad["arrows"]) == 36 * 36
    assert "sdf_s1_b64" in grad["src_area"] and "s1_b64" in grad["src_area"]

    # Verify s1_opt mode (maximizing Phi over S^1 headings)
    grad_s1_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "src_node": src_id,
        "stage": "centre",
        "grad_theta_mode": "s1_opt",
        "theta_deg": 90.0,
        "beta": 8.0,
        "grid_n": 15,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/barriers/gradient", body=grad_s1_body)
    assert st == 200
    grad_s1 = json.loads(raw)
    assert grad_s1["grad_theta_mode"] == "s1_opt"
    assert len(grad_s1["arrows"]) == 15 * 15
    assert "theta_opt_deg" in grad_s1["arrows"][0]

    # Verify vectorized NumPy gradient matches SE2CellModel.cell_potential_with_grad (< 1e-6)
    from semantic_states.control import SE2CellModel
    from semantic_states.core.types import ConeSensorConfig, Pose2D, Relation, View
    from semantic_states.math.fields import eval_barrier_field_np
    from semantic_states.web.cache import lab_caches
    import math

    cfg_chk = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    objs_chk = {"A": (-0.9, 0.3), "B": (0.9, 0.9)}
    nd_src = next(n for n in scn["graph"]["nodes"] if n["id"] == src_id)
    v_chk = View(frozenset(nd_src["view"]["visible"]), frozenset(Relation(*r) for r in nd_src["view"]["relations"]))
    cm_chk = SE2CellModel(cfg_chk, beta=10.0, beta_excl=14.0)
    px_t, py_t, th_t = 0.15, -1.65, math.radians(82.0)
    phi_ref, g_ref = cm_chk.cell_potential_with_grad(objs_chk, v_chk, Pose2D(px_t, py_t, th_t), saturated=True)
    phi_v, gx_v, gy_v, gt_v = eval_barrier_field_np(
        objs_chk, cfg_chk, v_chk, np.array([[px_t]]), np.array([[py_t]]), th_t, 10.0, 14.0, stage="centre"
    )
    assert abs(float(phi_v[0, 0]) - phi_ref) < 1e-6
    assert abs(float(gx_v[0, 0]) - g_ref[0]) < 1e-6
    assert abs(float(gy_v[0, 0]) - g_ref[1]) < 1e-6
    assert abs(float(gt_v[0, 0]) - g_ref[2]) < 1e-6

    # Verify include_areas=False skips area payload and barrier_grid cache hits across zoom bounds
    st, _h, raw = _asgi_http(
        app,
        "POST",
        "/api/lab/barriers/gradient",
        body={**grad_body, "bounds": [-3.0, 3.0, -3.0, 3.0], "include_areas": False},
    )
    assert st == 200
    grad_no_area = json.loads(raw)
    assert grad_no_area["src_area"] is None
    assert grad_no_area["dst_area"] is None
    assert len(grad_no_area["arrows"]) == 36 * 36

    misses_before = lab_caches.barrier_grid.misses
    hits_before = lab_caches.barrier_grid.hits
    st, _h, raw = _asgi_http(
        app,
        "POST",
        "/api/lab/barriers/gradient",
        body={**grad_body, "bounds": [-2.5, 2.5, -2.5, 2.5], "include_areas": True},
    )
    assert st == 200
    grad_cached = json.loads(raw)
    assert grad_cached["src_area"] is not None and grad_cached["dst_area"] is not None
    assert lab_caches.barrier_grid.misses == misses_before
    assert lab_caches.barrier_grid.hits >= hits_before + 2

    hop_body = {
        "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
        "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
        "src_node": src_id,
        "dst_node": dst_id,
        "controller": "egocentric",
        "kinematics": "holonomic",
        "theta_deg": 90.0,
        "beta": 10.0,
        "max_steps": 260,
        "center_at_goal": True,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/control/test_hop", body=hop_body)
    assert st == 200
    hop = json.loads(raw)
    assert hop["controller"] == "egocentric"
    assert hop["collisions"] == 0
    assert len(hop["frames"]) >= 1
    if hop["reached_target"]:
        assert any(f["phase"] == "settle" for f in hop["frames"])

    # Non-adjacent multi-hop gradient & execution (regression for KeyError: '')
    edge_pairs = {(int(e["u"]), int(e["v"])) for e in scn["graph"]["edges"]} | {
        (int(e["v"]), int(e["u"])) for e in scn["graph"]["edges"]
    }
    non_adj_pair = None
    for na in scn["graph"]["nodes"]:
        for nb in scn["graph"]["nodes"]:
            ia, ib = int(na["id"]), int(nb["id"])
            if ia != ib and (ia, ib) not in edge_pairs and na["level"] >= 1 and nb["level"] >= 1:
                non_adj_pair = (ia, ib)
                break
        if non_adj_pair is not None:
            break
    assert non_adj_pair is not None
    na_id, nb_id = non_adj_pair

    for gmode in ("fixed", "s1_opt"):
        st, _h, raw = _asgi_http(
            app,
            "POST",
            "/api/lab/barriers/gradient",
            body={
                "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
                "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
                "src_node": na_id,
                "dst_node": nb_id,
                "stage": "open_gate",
                "grad_theta_mode": gmode,
                "theta_deg": 90.0,
                "beta": 8.0,
                "grid_n": 11,
            },
        )
        assert st == 200, f"gradient({gmode}) failed on non-adjacent {na_id}->{nb_id}"
        g_multi = json.loads(raw)
        assert len(g_multi["planned_path"]) >= 3
        assert g_multi["gate_label"] != ""

    for ctrl_k in ("clf_cbf", "egocentric"):
        st, _h, raw = _asgi_http(
            app,
            "POST",
            "/api/lab/control/test_hop",
            body={
                "landmarks": {"A": [-0.9, 0.3], "B": [0.9, 0.9]},
                "cone": {"r_min": 1.0, "r_max": 4.2, "alpha_deg": 45.0},
                "src_node": na_id,
                "dst_node": nb_id,
                "controller": ctrl_k,
                "kinematics": "holonomic",
                "theta_deg": 90.0,
                "beta": 8.0,
                "center_at_goal": True,
            },
        )
        assert st == 200
        mh = json.loads(raw)
        assert mh["hops_executed"] >= 2
        assert mh["collisions"] == 0
        assert mh["reached_target"] is True, f"multi-hop {ctrl_k} failed on {na_id}->{nb_id}: {mh}"
        assert any(f["phase"] == "settle" for f in mh["frames"])


def test_websocket_snapshot_and_command_bus_estop():
    cancelled: list[str] = []
    bus = InProcessCommandBus(on_cancel=lambda r: cancelled.append(r))
    # Pre-queue a normal command so estop preempts it
    ack0 = bus.submit(RobotCommand(cmd_id="queued-1", cmd_type="sweep_360", source="cli"))
    assert ack0.accepted is True

    app = create_app(command_bus=bus)
    msgs = _asgi_ws_exchange(
        app,
        [
            {"protocol_version": "v4.0-ros-ready", "type": "command", "cmd_id": "es-1", "cmd_type": "estop"},
        ],
    )
    assert msgs[0]["type"] == "snapshot"
    assert msgs[0]["protocol_version"] == "v4.0-ros-ready"
    assert msgs[1]["type"] == "command_ack"
    assert msgs[1]["cmd_id"] == "es-1"
    assert msgs[1]["accepted"] is True
    assert msgs[2]["type"] == "command_result"
    assert msgs[2]["ok"] is True
    assert bus.estop_active is True
    assert bus.pending_count() == 0
    assert cancelled == ["estop"]
    prev_res = bus.get_result("queued-1")
    assert prev_res is not None and prev_res.status == "estop"


def test_tab3_qsr_arrangements_cache_and_salience():
    from semantic_states.web.cache import qsr_caches

    app = create_app()
    qsr_caches.clear()

    body = {
        "landmarks": {"A": [-1.5, -1.0], "B": [1.6, -1.2], "C": [1.4, 1.4], "D": [-1.2, 1.6]},
        "cone": {"r_min": 0.8, "r_max": 6.5, "alpha_deg": 45.0},
        "mode": "LF",
        "r_nyquist": 0.30,
    }
    st, _h, raw = _asgi_http(app, "POST", "/api/lab/qsr/arrangements", body=body)
    assert st == 200
    data = json.loads(raw)
    assert data["mode"] == "LF"
    assert data["actual"]["F_L"] == 18
    assert data["actual"]["F_F"] == 18
    assert data["n4_diagnostics"]["order_type"] == "convex_quad"
    assert data["n4_diagnostics"]["actual_outer_orders"] == 14
    assert len(data["scaling_curve"]) == 9  # n = 2..10

    # Verify n=10 works for demo exploration and n=11 is rejected with 422
    import math as _math

    lms_10 = {
        chr(65 + i): [
            round(2.5 * _math.cos(2 * _math.pi * i / 10 + 0.13 * i), 3),
            round(2.5 * _math.sin(2 * _math.pi * i / 10 + 0.07 * i), 3),
        ]
        for i in range(10)
    }
    st10, _h, raw10 = _asgi_http(
        app,
        "POST",
        "/api/lab/qsr/arrangements",
        body={"landmarks": lms_10, "cone": body["cone"], "mode": "L", "r_nyquist": 0.30},
    )
    assert st10 == 200
    d10 = json.loads(raw10)
    assert d10["n_objects"] == 10
    assert d10["actual"]["F_L"] > 500

    lms_11 = {**lms_10, "K": [0.1, 0.2]}
    st11, _h, _raw11 = _asgi_http(
        app,
        "POST",
        "/api/lab/qsr/arrangements",
        body={"landmarks": lms_11, "cone": body["cone"], "mode": "L", "r_nyquist": 0.30},
    )
    assert st11 == 422

    misses_before = qsr_caches.arrangement.misses
    hits_before = qsr_caches.arrangement.hits
    st, _h, raw2 = _asgi_http(
        app,
        "POST",
        "/api/lab/qsr/arrangements",
        body={**body, "mode": "L", "r_nyquist": 0.55},
    )
    assert st == 200
    data2 = json.loads(raw2)
    assert data2["mode"] == "L"
    assert data2["r_nyquist"] == 0.55
    assert qsr_caches.arrangement.misses == misses_before
    assert qsr_caches.arrangement.hits == hits_before + 1

    sal_body = {
        "landmarks": body["landmarks"],
        "cone": body["cone"],
        "qx": 0.0,
        "qy": -3.4,
        "theta_deg": 90.0,
        "k_left": 2,
        "k_front": 1,
        "min_depth_margin_m": 0.15,
    }
    st, _h, raw_sal = _asgi_http(app, "POST", "/api/lab/qsr/salience", body=sal_body)
    assert st == 200
    sal = json.loads(raw_sal)
    assert sal["filtered_visible"] == sal["raw_visible"]
    assert len(sal["raw_visible"]) == 4
    assert len(sal["tier1_objects"]) == 2
    assert len(sal["tier2_objects"]) == 1

    # Verify apply_salience=True merges arrangement cells and returns ghost suppressed_lines
    filt_body = {
        **body,
        "apply_salience": True,
        "qx": 0.0,
        "qy": -3.4,
        "theta_deg": 90.0,
        "k_left": 2,
        "k_front": 1,
        "min_depth_margin_m": 0.50,
    }
    f_misses_before = qsr_caches.filtered_arrangement.misses
    f_hits_before = qsr_caches.filtered_arrangement.hits
    st_f, _h, raw_f = _asgi_http(app, "POST", "/api/lab/qsr/arrangements", body=filt_body)
    assert st_f == 200
    df = json.loads(raw_f)
    assert df["apply_salience"] is True
    assert df["full_nyquist"] is not None
    assert df["salience"] is not None
    assert df["salience"]["filtered_visible"] == df["salience"]["raw_visible"]
    assert len(df["cells"]) < len(data["cells"])
    assert len(df["suppressed_lines"]) > 0
    assert all(ln["reason"] in ("tier", "depth_margin", "bearing_margin") for ln in df["suppressed_lines"])
    assert qsr_caches.filtered_arrangement.misses == f_misses_before + 1

    st_f2, _h, _raw_f2 = _asgi_http(app, "POST", "/api/lab/qsr/arrangements", body={**filt_body, "r_nyquist": 0.55})
    assert st_f2 == 200
    assert qsr_caches.filtered_arrangement.hits == f_hits_before + 1

    # Fast drag path (include_full_diagnostics=False) skips full arrangement LP cascade at n=10
    full_misses_before = qsr_caches.arrangement.misses
    st_fast, _h, raw_fast = _asgi_http(
        app,
        "POST",
        "/api/lab/qsr/arrangements",
        body={
            "landmarks": lms_10,
            "cone": body["cone"],
            "mode": "LF",
            "r_nyquist": 0.30,
            "apply_salience": True,
            "include_full_diagnostics": False,
            "qx": 0.0,
            "qy": -4.0,
            "theta_deg": 90.0,
            "k_left": 2,
            "k_front": 1,
            "min_depth_margin_m": 0.50,
        },
    )
    assert st_fast == 200
    d_fast = json.loads(raw_fast)
    assert qsr_caches.arrangement.misses == full_misses_before
    assert d_fast["actual"] is None
    assert d_fast["full_nyquist"] is None
    assert d_fast["salience"] is not None
    assert len(d_fast["suppressed_lines"]) > 0

    # Verify bearing_margin reason is emitted for nearly-collinear Tier 1 landmarks
    st_bm, _h, raw_bm = _asgi_http(
        app,
        "POST",
        "/api/lab/qsr/arrangements",
        body={
            "landmarks": {"A": [0.0, 2.0], "B": [0.01, 2.5]},
            "cone": {"r_min": 0.5, "r_max": 5.0, "alpha_deg": 45.0},
            "mode": "L",
            "apply_salience": True,
            "include_full_diagnostics": False,
            "qx": 0.0,
            "qy": 0.0,
            "theta_deg": 90.0,
            "k_left": 2,
            "k_front": 0,
        },
    )
    assert st_bm == 200
    d_bm = json.loads(raw_bm)
    assert any(ln["reason"] == "bearing_margin" for ln in d_bm["suppressed_lines"])
