"""Tests for Web Dashboard v3.1: Analytics, Chronological Staging/Save/Delete, Batch Runner & Tab 2 Replay."""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from v3.analytics import (
    VERSION_SLOTS,
    aggregate_suite_analytics,
    analyze_single_run,
    classify_version_tag,
    compare_versions_across_store,
    compute_discovery_curve_from_events,
    compute_semantic_wall_metrics,
    evaluate_gt_wall_residual,
    fit_empirical_walls,
)
from v3.experiment import ExperimentRunner
from v3.replay import ReplayStore, make_run_id, validate_suffix
from v3.runtime import RunSpec
from v3.web.server import create_app
from v3.web.session import SimulationSessionManager


def _asgi_http(
    app: Any,
    method: str,
    path: str,
    body: Optional[dict[str, Any]] = None,
    query: str = "",
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = []
    if body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": headers,
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 1234),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
            for k, v in msg.get("headers", ()):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


def test_chronological_naming_and_suffix_validation(tmp_path: Path):
    with pytest.raises(ValueError):
        validate_suffix("")
    with pytest.raises(ValueError):
        validate_suffix("   ")
    with pytest.raises(ValueError):
        validate_suffix("!!!")
    assert validate_suffix(" nbv_3obj ") == "nbv_3obj"

    rid, ts = make_run_id(tmp_path, "My Test Run")
    assert rid == f"{ts}__my_test_run"
    (tmp_path / rid).mkdir()
    rid2, ts2 = make_run_id(tmp_path, "My Test Run")
    assert rid2 != rid
    assert rid2.startswith(ts2.split("_")[0])
    assert rid2.endswith("__my_test_run")


def test_semantic_wall_metrics_and_pca_dispersion_gate():
    world_objs = {"OBJ_A": (0.0, 0.0), "OBJ_B": (2.0, 0.0)}
    sc = {"r_min": 0.8, "r_max": 4.2, "alpha": math.radians(45.0)}

    # Exact LEFT_OF crossing point on y=0.05 has residual 0.05 m
    res_l = evaluate_gt_wall_residual([1.0, 0.05, 0.0], ["left_of", "OBJ_A", "OBJ_B"], world_objs, sc)
    assert res_l == pytest.approx(0.05, abs=1e-4)
    # Exact IN_FRONT_OF crossing point on x=1.08 has residual 0.08 m
    res_f = evaluate_gt_wall_residual([1.08, 1.5, 0.0], ["in_front_of", "OBJ_A", "OBJ_B"], world_objs, sc)
    assert res_f == pytest.approx(0.08, abs=1e-4)

    # Dispersion < 0.35 m -> points ONLY (has_line must be False!)
    tight_crossings = {
        "0-1": [
            {"pose": [1.0, 0.02, 0.0], "wall": ["left_of", "OBJ_A", "OBJ_B"], "step": 5},
            {"pose": [1.2, 0.02, 0.0], "wall": ["left_of", "OBJ_A", "OBJ_B"], "step": 10},
        ]
    }
    ew_tight = fit_empirical_walls(tight_crossings, world_objs, sc, min_dispersion_m=0.35)
    assert next(iter(ew_tight.values()))["has_line"] is False

    # Dispersion >= 0.35 m -> fitted PCA/TLS line enabled!
    wide_crossings = {
        "0-1": [
            {"pose": [0.5, 0.04, 0.0], "wall": ["left_of", "OBJ_A", "OBJ_B"], "step": 5},
            {"pose": [1.5, 0.04, 0.0], "wall": ["left_of", "OBJ_A", "OBJ_B"], "step": 10},
        ],
        "1-2": [
            {"pose": [1.02, 1.5, 0.0], "wall": ["in_front_of", "OBJ_A", "OBJ_B"], "step": 15},
        ],
    }
    metrics = compute_semantic_wall_metrics(
        world_objs,
        sc,
        wide_crossings,
        drift_series=[{"step": 5, "drift_m": 0.1}, {"step": 15, "drift_m": 0.8}],
    )
    assert metrics["available"] is True
    assert metrics["n_crossings"] == 3
    assert metrics["n_fitted_lines"] == 1
    assert metrics["hl_err_mean_m"] == pytest.approx(0.04, abs=1e-4)
    assert metrics["hf_err_mean_m"] == pytest.approx(0.02, abs=1e-4)
    assert metrics["rel_angle_mean_deg"] == pytest.approx(0.0, abs=1e-2)
    assert len(metrics["drift_series"]) == 2
    assert metrics["drift_series"][-1]["drift_m"] == pytest.approx(0.8, abs=1e-4)


def test_discovery_curve_and_version_classification():
    tag0, _ = classify_version_tag({"pose_source": "oracle", "geometry_source": "oracle"})
    tag1, _ = classify_version_tag({"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "realistic"})
    assert tag0 == "v3.0_oracle"
    assert tag1 == "v3.1a_odom_realistic"

    events = [
        {"type": "graph_delta", "subtask": "explore", "step": 3, "node": {"id": 1}, "edge": {"u": 0, "v": 1, "category": "visibility"}},
        {"type": "graph_delta", "subtask": "explore", "step": 10, "node": {"id": 2}, "edge": {"u": 1, "v": 2, "category": "relation"}},
        {"type": "frame", "subtask": "explore", "step": 25, "pose": [0, 0, 0]},
    ]
    curve = compute_discovery_curve_from_events(events, initial_checkpoint={"graph": {"nodes": [{"id": 0}], "edges": []}})
    assert curve[0] == {"step": 0, "nodes": 1, "vis_edges": 0, "rel_edges": 0, "total_edges": 0}
    assert curve[1]["nodes"] == 2 and curve[1]["vis_edges"] == 1
    assert curve[2]["nodes"] == 3 and curve[2]["rel_edges"] == 1
    assert curve[-1]["step"] == 25  # long-tail plateau preserved!


def test_live_auto_staging_mandatory_suffix_save_discard_and_delete(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        # Start live run WITHOUT save_replay -> auto-staged under _staging/
        code, _, body = _asgi_http(
            app, "POST", "/api/start",
            body={"backend": "2d", "n_objects": 2, "explorer": "nbv_set_cover", "speed": 0},
        )
        assert code == 200
        assert mgr.wait_until_idle(timeout=30.0)
        st = mgr.get_status()
        assert st["has_unsaved_staging"] is True

        # Staging directory must NOT appear in saved runs list
        store = ReplayStore(runs_dir=runs_dir)
        assert store.list_runs() == []

        # Live analytics must work even while still in staging
        code, _, ab = _asgi_http(app, "GET", "/api/analytics/live")
        assert code == 200
        al = json.loads(ab)
        assert len(al["discovery_curve"]["points"]) >= 2
        assert al["report_stats"]["nodes_found"] >= 2

        # Save with EMPTY suffix MUST fail with HTTP 400
        code, _, _ = _asgi_http(app, "POST", "/api/live/save", body={"suffix": "   "})
        assert code == 400

        # Save with valid suffix commits to chronological YYYYMMDD_HHMMSS__suffix
        code, _, sb = _asgi_http(app, "POST", "/api/live/save", body={"suffix": "nbv_live_ok"})
        assert code == 200
        saved = json.loads(sb)
        assert saved["run_id"].endswith("__nbv_live_ok")
        assert mgr.get_status()["has_unsaved_staging"] is False
        assert any(r["run_id"] == saved["run_id"] for r in store.list_runs())

        # Saved run analytics endpoint works
        code, _, rb = _asgi_http(app, "GET", f"/api/analytics/run/{saved['run_id']}")
        assert code == 200
        ar = json.loads(rb)
        assert ar["meta"]["run_id"] == saved["run_id"]

        # DELETE saved run removes it cleanly
        code, _, _ = _asgi_http(app, "DELETE", f"/api/replay/run/{saved['run_id']}")
        assert code == 200
        assert store.list_runs() == []

        # Test discard flow
        code, _, _ = _asgi_http(
            app, "POST", "/api/start",
            body={"backend": "2d", "n_objects": 2, "explorer": "nbv_set_cover", "speed": 0},
        )
        assert code == 200
        assert mgr.wait_until_idle(timeout=30.0)
        assert mgr.get_status()["has_unsaved_staging"] is True
        code, _, _ = _asgi_http(app, "DELETE", "/api/live/discard")
        assert code == 200
        assert mgr.get_status()["has_unsaved_staging"] is False
        assert store.list_runs() == []
    finally:
        mgr.close()


def test_batch_runner_e2e_analytics_save_and_delete(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        # Presets endpoint
        code, _, pb = _asgi_http(app, "GET", "/api/batch/presets")
        assert code == 200
        presets = json.loads(pb)
        assert len(presets["presets"]) >= 1
        assert any(m["id"] == "v3.1a_odom_zero" for m in presets["modes"])

        # Start 2-run batch (v3.0 Oracle + v3.1-A Odom zero)
        code, _, sb = _asgi_http(
            app, "POST", "/api/batch/start",
            body={
                "backends": ["2d"],
                "n_objects_list": [2],
                "layout": "default",
                "seeds": [0],
                "trials": 1,
                "explorers": ["nbv_set_cover"],
                "modes": ["v3.0_oracle", "v3.1a_odom_zero"],
                "nav_k": 1,
            },
        )
        assert code == 200
        assert json.loads(sb)["total"] == 2

        # Poll until done
        deadline = time.monotonic() + 60.0
        st: dict[str, Any] = {}
        while time.monotonic() < deadline:
            code, _, stb = _asgi_http(app, "GET", "/api/batch/status")
            assert code == 200
            st = json.loads(stb)
            if st["state"] in ("finished", "error", "stopped"):
                break
            time.sleep(0.15)
        assert st["state"] == "finished", f"Batch failed: {st}"
        assert st["completed"] == 2
        assert st["has_unsaved_staging"] is True

        # Active batch analytics (before saving!)
        code, _, bab = _asgi_http(app, "GET", "/api/analytics/suite/__active_batch__")
        assert code == 200
        ba = json.loads(bab)
        assert ba["meta"]["n_runs"] == 2
        assert len(ba["version_breakdown"]) == 2
        assert ba["wall_error"]["available"] is True
        assert ba["wall_error"]["n_crossings"]["mean"] > 0

        # Reject empty suffix
        code, _, _ = _asgi_http(app, "POST", "/api/batch/save", body={"suffix": ""})
        assert code == 400

        # Save batch with mandatory suffix
        code, _, svb = _asgi_http(app, "POST", "/api/batch/save", body={"suffix": "cmp_oracle_vs_local"})
        assert code == 200
        suite = json.loads(svb)["suite"]
        sid = suite["suite_id"]
        assert sid.endswith("__cmp_oracle_vs_local")
        assert suite["n_runs"] == 2

        # Saved suite analytics & version comparison slots
        code, _, sab = _asgi_http(app, "GET", f"/api/analytics/suite/{sid}")
        assert code == 200
        assert json.loads(sab)["meta"]["n_runs"] == 2

        code, _, vb = _asgi_http(app, "GET", "/api/analytics/versions", query="backend=2d&n_objects=2&include_live=false")
        assert code == 200
        vdata = json.loads(vb)
        tags = {v["tag"]: v for v in vdata["versions"]}
        for slot in VERSION_SLOTS:
            assert slot["tag"] in tags
        assert tags["v3.0_oracle"]["n_runs"] == 1
        assert tags["v3.1a_odom_zero"]["n_runs"] == 1
        assert tags["v3.1bc_uncertainty"]["status"] == "planned"
        assert tags["v3.2_camera"]["status"] == "planned"

        # Delete suite + its member runs
        code, _, _ = _asgi_http(app, "DELETE", f"/api/replay/suite/{sid}", query="delete_runs=true")
        assert code == 200
        assert ReplayStore(runs_dir=runs_dir).list_runs() == []
    finally:
        app.state.batch.close()
        mgr.close()


def test_tab2_load_replay_load_live_and_estimated_walls_switch(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runner = ExperimentRunner(runs_dir=runs_dir)
    res = runner.run_single(
        RunSpec(
            backend="2d",
            n_objects=2,
            layout="default",
            seed=0,
            explorer="nbv_set_cover",
            controller="clf_cbf",
            kinematics="holonomic",
            pose_source="odom",
            geometry_source="egocentric_image",
            odom_profile="zero",
            nav_k=1,
            label="local_tab2_test",
        ),
        save_replay=True,
    )
    run_id = res["run_id"]

    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        # Load local replay run into Tab 2
        code, _, lb = _asgi_http(app, "POST", "/api/sandbox/load_replay", body={"run_id": run_id})
        assert code == 200
        sb_state = json.loads(lb)
        assert sb_state["source_mode"] == "replay"
        assert sb_state["source_run_id"] == run_id
        assert sb_state["gt_diff"] is not None

        # Fetch GT walls overlay
        code, _, wgt_b = _asgi_http(app, "GET", "/api/sandbox/walls_overlay")
        assert code == 200
        wgt = json.loads(wgt_b)

        # Toggle Muri: Stimati EKF + Confronta con GT
        code, _, swb = _asgi_http(
            app, "POST", "/api/sandbox/wall_source",
            body={"use_estimated": True, "compare_gt": True},
        )
        assert code == 200
        sw = json.loads(swb)
        assert sw["compare_gt"] is True
        assert sw["theta_partition"] is not None

        # Gradient field in Tab 2 works with estimated walls
        cur_n = int(sw["current_node"])
        if cur_n >= 0:
            code, _, gb = _asgi_http(app, "GET", "/api/sandbox/gradient_field", query=f"src_node={cur_n}")
            assert code == 200

        # Moving in Tab 2 never crashes even in replay mode
        code, _, mb = _asgi_http(app, "POST", "/api/sandbox/move", body={"mode": "rotate", "dtheta_deg": 25})
        assert code == 200

        # Load Live snapshot into Tab 2
        code, _, _ = _asgi_http(
            app, "POST", "/api/start",
            body={"backend": "2d", "n_objects": 2, "explorer": "nbv_set_cover", "speed": 0},
        )
        assert code == 200
        assert mgr.wait_until_idle(timeout=30.0)
        code, _, llb = _asgi_http(app, "POST", "/api/sandbox/load_live")
        assert code == 200
        ll = json.loads(llb)
        assert ll["source_mode"] == "live_transfer"
        assert ll["gt_diff"] is not None
    finally:
        mgr.close()


def test_vectorized_raycast_matches_analytical_geometry():
    from v3.config import RangeSensorCfg
    from v3.range_sensor import raycast_2d_scan
    from v3.types import ObstacleBox, ObstacleCircle, Pose2D, RoomBounds

    cfg = RangeSensorCfg(num_beams=36, min_range=0.0, max_range=5.0, noise_std=0.0)
    obs = (
        ObstacleCircle("C1", 2.0, 0.0, 0.5),
        ObstacleBox("B1", -3.0, -2.0, -0.5, 0.5),
    )
    rb = RoomBounds(min_x=-4.0, max_x=4.0, min_y=-3.0, max_y=3.0)
    scan = raycast_2d_scan(Pose2D(0.0, 0.0, 0.0), obs, rb, cfg)

    # Beam pointing +X (0 rad) hits circle C1 at 2.0 - 0.5 = 1.5 m
    idx_px = min(range(len(scan.angles)), key=lambda i: abs(scan.angles[i] - 0.0))
    assert scan.hit_mask[idx_px] is True
    assert scan.ranges[idx_px] == pytest.approx(1.5, abs=1e-4)

    # Beam pointing -X (-pi rad) hits box B1 at 2.0 m
    idx_nx = min(range(len(scan.angles)), key=lambda i: abs(abs(scan.angles[i]) - math.pi))
    assert scan.hit_mask[idx_nx] is True
    assert scan.ranges[idx_nx] == pytest.approx(2.0, abs=1e-4)

    # Beam pointing +Y (+pi/2 rad) hits room wall at 3.0 m
    idx_py = min(range(len(scan.angles)), key=lambda i: abs(scan.angles[i] - 0.5 * math.pi))
    assert scan.hit_mask[idx_py] is True
    assert scan.ranges[idx_py] == pytest.approx(3.0, abs=1e-4)

    # Origin strictly inside circle -> distance 0.0
    scan_in = raycast_2d_scan(Pose2D(2.0, 0.0, 0.0), obs, rb, cfg)
    assert scan_in.ranges[idx_px] == pytest.approx(0.0, abs=1e-6)


def test_local_agent_never_links_multiwall_chord_edges():
    from v3.adapters.sim2d_env import Sim2DEnv
    from v3.agent import SemanticAgent
    from v3.config import OdomProfileCfg
    from v3.odometry import LocalOdometry
    from v3.sensors.oracle import OracleQualitativeSensor
    from v3.types import ConeSensorConfig, Pose2D

    # Two objects placed close enough that a large jump crosses 2 cone walls at once
    env = Sim2DEnv(
        world={"A": (2.0, 0.1), "B": (2.0, -0.1)},
        sensor_config=ConeSensorConfig(r_min=0.5, r_max=4.0, alpha=math.radians(35.0)),
        start_pose=Pose2D(0.0, 0.0, 0.0),
    )
    odom = LocalOdometry(OdomProfileCfg(name="zero"), seed=0)
    agent = SemanticAgent(
        env,
        OracleQualitativeSensor(env),
        pose_provider=odom,
        rot_resolution=math.radians(15.0),  # deliberately coarse step to force multi-wall event
    )
    agent.rotate(math.radians(90.0))
    for _u, _v, info in agent.graph.iter_edges():
        assert len(info.walls) <= 1, f"Phantom multi-wall chord edge linked: {info.walls}"


def test_stage_slots_compare_endpoint_and_full_stage_preset(tmp_path: Path):
    from v3.analytics import BENCHMARK_MODES, STAGE_SLOTS, classify_stage_tag
    from v3.config import load_v3_config

    assert "v3.1c_vlm_hyst" in BENCHMARK_MODES
    assert len(STAGE_SLOTS) >= 9
    st_tag, _ = classify_stage_tag({"noise_profile": "layer2_vlm", "filter_mode": "hysteresis"})
    assert st_tag == "v3.1c_vlm_hyst"
    cfg = load_v3_config()
    assert "full_stage_comparison" in cfg.benchmarks.suites
    assert len(cfg.benchmarks.suites["full_stage_comparison"]["modes"]) == 10

    runs_dir = tmp_path / "runs"
    runner = ExperimentRunner(runs_dir=runs_dir)
    r1 = runner.run_single(
        RunSpec(backend="2d", n_objects=2, seed=0, explorer="nbv_set_cover", nav_k=1, label="cmp_oracle"),
        save_replay=True,
    )
    r2 = runner.run_single(
        RunSpec(
            backend="2d", n_objects=2, seed=0, explorer="egocentric_frontier",
            pose_source="odom", geometry_source="egocentric_image", odom_profile="realistic",
            noise_profile="layer1_cv", filter_mode="full_hmm", nav_k=1, label="cmp_cv_hmm",
        ),
        save_replay=True,
    )

    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        code, _, pb = _asgi_http(app, "GET", "/api/batch/presets")
        assert code == 200
        pdata = json.loads(pb)
        fsc = next(p for p in pdata["presets"] if p["name"] == "full_stage_comparison")
        assert len(fsc["modes"]) == 10

        code, _, vb = _asgi_http(app, "GET", "/api/analytics/versions", query="backend=2d&n_objects=2&include_live=false")
        assert code == 200
        vd = json.loads(vb)
        assert "stages" in vd and "runs_index" in vd
        st_map = {s["tag"]: s for s in vd["stages"]}
        assert st_map["v3.0_oracle"]["n_runs"] == 1
        assert st_map["v3.1c_cv_hmm"]["n_runs"] == 1

        code, _, cb = _asgi_http(app, "POST", "/api/analytics/compare", body={"run_ids": [r1["run_id"], r2["run_id"]]})
        assert code == 200
        cd = json.loads(cb)
        assert cd["n_runs"] == 2
        assert len(cd["stages"]) == 2
        assert cd["runs"][1]["delta_edge_f1_vs_base"] is not None
    finally:
        app.state.batch.close()
        mgr.close()


def test_web_and_batch_max_visible_objects_wireup(tmp_path: Path):
    from v3.web.batch import BatchRunnerManager
    from v3.web.session import SimConfig

    sc_k3 = SimConfig.from_dict({"max_visible_objects": 3})
    assert sc_k3.max_visible_objects == 3
    sc_off = SimConfig.from_dict({"max_visible_objects": 0})
    assert sc_off.max_visible_objects is None
    sc_none = SimConfig.from_dict({"max_visible_objects": None})
    assert sc_none.max_visible_objects is None

    runs_dir = tmp_path / "runs"
    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        code, _, ub = _asgi_http(app, "GET", "/api/ui_config")
        assert code == 200
        ui_cfg = json.loads(ub)
        assert "sensor" in ui_cfg and "max_visible_objects" in ui_cfg["sensor"]

        bm = BatchRunnerManager(runs_dir=runs_dir)
        presets = bm.get_presets()["presets"]
        top3 = next(p for p in presets if p["name"] == "scalable_top3_benchmark")
        assert top3["max_visible_objects"] == 3

        specs = bm._expand_specs({
            "backends": ["2d"],
            "n_objects_list": [5],
            "explorers": ["egocentric_frontier"],
            "modes": ["v3.1_ego"],
            "max_visible_objects": 3,
            "seeds": [0],
            "nav_k": 0,
        })
        assert len(specs) == 1 and specs[0].max_visible_objects == 3
        assert "_k3_" in specs[0].label

        code, _, sb = _asgi_http(
            app,
            "POST",
            "/api/start",
            body={
                "backend": "2d",
                "n_objects": 2,
                "explorer": "egocentric_frontier",
                "pose_source": "odom",
                "geometry_source": "egocentric_image",
                "max_visible_objects": 3,
                "speed": 0,
            },
        )
        assert code == 200
        assert mgr.wait_until_idle(timeout=30.0)
        snap = mgr.get_snapshot()
        assert snap["config"]["max_visible_objects"] == 3
        assert snap["collisions"] == 0
    finally:
        app.state.batch.close()
        mgr.close()


