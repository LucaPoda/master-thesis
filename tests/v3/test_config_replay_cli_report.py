"""Tests for global YAML config loader, Replay store/rename, unified CLI, Replay API, and MD reporting."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from v3.cli import main as cli_main
from v3.config import clear_v3_config_cache, load_v3_config
from v3.experiment import ExperimentRunner
from v3.replay import ReplayStore
from v3.reporting import build_report
from v3.runtime import RunSpec
from v3.web import SimulationSessionManager, create_app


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


def test_load_v3_yaml_configs():
    clear_v3_config_cache()
    cfg = load_v3_config()
    assert cfg.sensor.r_max > cfg.sensor.r_min > 0.0
    assert cfg.web.partition_nx == 320
    assert cfg.web.protocol_version == "v3.1-ros-ready"
    assert "2obj" in cfg.scenarios.presets
    assert "2d_explorers" in cfg.benchmarks.suites
    assert "math_foundations" in cfg.report.groups
    ui = cfg.ui_payload()
    assert ui["palette"]["red"] == "#C8102E"
    assert len(ui["palette"]["state_palette"]) == 10


def test_experiment_runner_replay_subtasks_and_rename(tmp_path: Path):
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
            nav_mode="chained",
            nav_k=2,
            label="Test Baseline",
        ),
        save_replay=True,
    )
    assert res["edge_f1"] == pytest.approx(1.0)
    assert res["weighted_node_volume_recall"] == pytest.approx(1.0)
    assert res["total_collisions"] == 0
    run_id = res["run_id"]
    ts = res["timestamp"]
    assert run_id.startswith(f"{ts}__")
    assert run_id.endswith("__test_baseline")

    store = ReplayStore(runs_dir=runs_dir)
    manifest = store.load_manifest(run_id)
    assert manifest["schema_version"] == "v3.1-replay"
    subtasks = manifest["subtasks"]
    assert len(subtasks) == 3  # explore + nav_1 + nav_2
    assert subtasks[0]["id"] == "explore"
    assert subtasks[1]["id"] == "nav_1"

    # Verify compact incremental graph_delta events (zero full graph_update bloat)
    st_exp = store.load_subtask(run_id, "explore")
    ev_types = [e.get("type") for e in st_exp["events"]]
    assert "graph_delta" in ev_types
    assert "graph_update" not in ev_types
    gz_size = (runs_dir / run_id / "events.jsonl.gz").stat().st_size
    assert gz_size < 250_000

    # Load subtask slice and verify initial checkpoint
    st_nav1 = store.load_subtask(run_id, "nav_1")
    assert st_nav1["initial_checkpoint"]["graph"]["nodes"]
    assert len(st_nav1["events"]) > 0

    # Rename preserves original timestamp prefix!
    ren = store.rename_run(run_id, "Esperimento Pulito")
    assert ren["run_id"].startswith(f"{ts}__")
    assert ren["run_id"].endswith("__esperimento_pulito")
    assert ren["label"] == "Esperimento Pulito"
    assert store.load_manifest(ren["run_id"])["label"] == "Esperimento Pulito"


def test_cli_run_list_rename_and_report_group(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    rep_dir = tmp_path / "report"
    assert cli_main([
        "run", "--label", "cli_smoke", "--backend", "2d", "--n-objects", "2",
        "--explorer", "orbit_port", "--nav-k", "1", "--runs-dir", str(runs_dir),
    ]) == 0
    store = ReplayStore(runs_dir=runs_dir)
    rows = store.list_runs()
    assert len(rows) == 1
    rid = rows[0]["run_id"]
    assert cli_main(["runs", "rename", rid, "cli_renamed", "--runs-dir", str(runs_dir)]) == 0
    assert store.list_runs()[0]["label"] == "cli_renamed"

    rep = build_report(group="math_foundations", runs_dir=runs_dir, report_dir=rep_dir)
    assert "math_foundations" in rep["updated_groups"]
    assert (rep_dir / "report.md").is_file()
    assert (rep_dir / "figs" / "math_foundations" / "smoothness_diagnostics.png").is_file()
    mf = json.loads((rep_dir / "report_manifest.json").read_text(encoding="utf-8"))
    assert mf["groups"]["math_foundations"]["source_type"] == "analytical"

    # Verify custom thesis prose outside AUTO-SECTION blocks is preserved across rebuilds
    md_path = rep_dir / "report.md"
    marker = "## Nota Manuale Tesi\nTesto personalizzato da preservare.\n"
    md_path.write_text(marker + "\n" + md_path.read_text(encoding="utf-8"), encoding="utf-8")
    rep_c = build_report(group="concepts_and_geometry", runs_dir=runs_dir, report_dir=rep_dir)
    assert "concepts_and_geometry" in rep_c["updated_groups"]
    assert "Testo personalizzato da preservare." in md_path.read_text(encoding="utf-8")
    for fname in (
        "fig1_cone_and_relations.png",
        "fig2_slices_and_fibre.png",
        "fig3_state_graph_and_walls.png",
        "fig4_gradient_and_transition.png",
        "fig5_occlusion_3d_paradox.png",
    ):
        assert (rep_dir / "figs" / "concepts_and_geometry" / fname).is_file()


def test_web_ui_config_and_replay_endpoints(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    res = ExperimentRunner(runs_dir=runs_dir).run_single(
        RunSpec(
            backend="2d",
            n_objects=2,
            layout="default",
            seed=0,
            explorer="nbv_set_cover",
            controller="clf_cbf",
            kinematics="holonomic",
            nav_mode="chained",
            nav_k=1,
            label="Replay API Smoke",
        ),
        save_replay=True,
    )
    run_id = res["run_id"]
    ts = res["timestamp"]

    mgr = SimulationSessionManager(runs_dir=runs_dir)
    app = create_app(session_manager=mgr, runs_dir=runs_dir)
    try:
        code, _h, body = _asgi_http(app, "GET", "/api/ui_config")
        assert code == 200
        ui = json.loads(body)
        assert ui["grid"]["partition_nx"] == 320
        assert ui["protocol_version"] == "v3.1-ros-ready"

        code, _h, rbody = _asgi_http(app, "GET", "/api/replay/runs")
        assert code == 200
        data = json.loads(rbody)
        assert any(r["run_id"] == run_id for r in data["runs"])

        code, _h, mbody = _asgi_http(app, "GET", f"/api/replay/run/{run_id}")
        assert code == 200
        manifest = json.loads(mbody)
        st_ids = [s["id"] for s in manifest["subtasks"]]
        assert st_ids == ["explore", "nav_1"]

        code, _h, sbody = _asgi_http(app, "GET", f"/api/replay/run/{run_id}/subtask/nav_1")
        assert code == 200
        st_nav1 = json.loads(sbody)
        assert st_nav1["initial_checkpoint"]["graph"]["nodes"]
        assert len(st_nav1["events"]) > 0

        code, _h, abody = _asgi_http(app, "GET", "/api/replay/cell_area", query=f"run_id={run_id}&node_id=0")
        assert code == 200
        area_d = json.loads(abody)
        assert "slice_area_m2" in area_d and "s1_area_m2" in area_d

        code, _h, gbody = _asgi_http(app, "GET", "/api/replay/gradient_field", query=f"run_id={run_id}&node_id=0")
        assert code == 200
        grad_d = json.loads(gbody)
        assert "arrows" in grad_d and "grid_n" in grad_d

        code, _h, wbody = _asgi_http(app, "GET", "/api/replay/walls_overlay", query=f"run_id={run_id}")
        assert code == 200
        walls_d = json.loads(wbody)
        assert "circles" in walls_d and "lines" in walls_d

        code, _h, renbody = _asgi_http(
            app,
            "POST",
            "/api/replay/rename",
            body={"run_id": run_id, "new_label": "Replay Renamed"},
        )
        assert code == 200
        ren = json.loads(renbody)
        assert ren["run_id"].startswith(f"{ts}__")
        assert ren["run_id"].endswith("__replay_renamed")
        assert ren["label"] == "Replay Renamed"

        # Ensure ES module is served with JS content-type
        code, hdrs, _ = _asgi_http(app, "GET", "/static/js/config_palette.js")
        assert code == 200
        assert "javascript" in hdrs.get("content-type", "")
    finally:
        mgr.close()


def test_live_session_save_replay_roundtrip(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    mgr = SimulationSessionManager(runs_dir=runs_dir)
    try:
        start_resp = mgr.start_exploration(
            {
                "backend": "2d",
                "n_objects": 2,
                "layout": "default",
                "seed": 0,
                "explorer": "nbv_set_cover",
                "controller": "clf_cbf",
                "kinematics": "holonomic",
                "speed": 0,
                "save_replay": True,
                "replay_label": "Live Saved Smoke",
            }
        )
        run_id = start_resp["saved_replay_run_id"]
        assert run_id and run_id.endswith("__live_saved_smoke")
        assert mgr.wait_until_idle(timeout=30.0)
        st = mgr.get_status()
        assert st["status"] == "done"
        assert st["saved_replay_run_id"] == run_id

        # Reader can already load the completed explore subtask while live session stays open
        store = ReplayStore(runs_dir=runs_dir)
        m1 = store.load_manifest(run_id)
        assert [s["id"] for s in m1["subtasks"]] == ["explore"]
        assert len(store.load_subtask(run_id, "explore")["events"]) > 0

        # Chain a live navigation and verify nav_1 appends cleanly to the same replay log
        snap = mgr.get_snapshot()
        cur = int(snap["current_node"])
        target = next(int(n["id"]) for n in snap["graph"]["nodes"] if int(n["id"]) != cur)
        mgr.navigate_to_node(target)
        assert mgr.wait_until_idle(timeout=30.0)

        m2 = store.load_manifest(run_id)
        assert [s["id"] for s in m2["subtasks"]] == ["explore", "nav_1"]
        nav1 = store.load_subtask(run_id, "nav_1")
        assert nav1["initial_checkpoint"]["graph"]["nodes"]
        assert len(nav1["events"]) > 0
    finally:
        mgr.close()


def test_replay_local_mode_contains_v31a_telemetry_and_oracle_stays_clean(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runner = ExperimentRunner(runs_dir=runs_dir)
    store = ReplayStore(runs_dir=runs_dir)

    # 1. Egocentric image-space replay (zero persistent centroids)
    sp_loc = RunSpec(
        backend="2d",
        n_objects=2,
        seed=0,
        explorer="egocentric_frontier",
        controller="clf_cbf",
        kinematics="holonomic",
        pose_source="odom",
        geometry_source="egocentric_image",
        odom_profile="realistic",
        nav_k=1,
        label="Egocentric Mode Replay",
    )
    res_loc = runner.run_single(sp_loc, save_replay=True)
    rid_loc = res_loc["run_id"]
    m_loc = store.load_manifest(rid_loc)
    assert m_loc["world"]["start_world_pose"] is not None
    assert m_loc["spec"]["pose_source"] == "odom"
    assert m_loc["spec"]["geometry_source"] == "egocentric_image"
    st_exp = store.load_subtask(rid_loc, "explore")
    frames = [e for e in st_exp["events"] if e["type"] == "frame"]
    assert len(frames) > 5
    assert any("odom_pose_world" in f for f in frames)
    assert any("drift_m" in f and f["drift_m"] > 0.0 for f in frames)
    assert any("visual_obs" in f for f in frames)
    assert any("range_scan" in f and len(f["range_scan"]["ranges"]) == 72 for f in frames)

    # True robot pose in Replay stays strictly inside room bounds (world frame!)
    rb = m_loc["world"]["room_bounds"]
    for f in frames:
        px, py = f["pose"][0], f["pose"][1]
        assert rb["min_x"] <= px <= rb["max_x"]
        assert rb["min_y"] <= py <= rb["max_y"]

    # 2. Oracle v3.0 replay remains clean (no odom/cov/lidar bloat)
    sp_ora = RunSpec(
        backend="2d",
        n_objects=2,
        seed=0,
        explorer="nbv_set_cover",
        controller="clf_cbf",
        kinematics="holonomic",
        nav_k=1,
        label="Oracle Replay",
    )
    res_ora = runner.run_single(sp_ora, save_replay=True)
    st_ora = store.load_subtask(res_ora["run_id"], "explore")
    ora_frames = [e for e in st_ora["events"] if e["type"] == "frame"]
    assert ora_frames
    assert all("odom_pose_world" not in f for f in ora_frames)
    assert all("range_scan" not in f for f in ora_frames)
    assert all("est_cov" not in f for f in ora_frames)

