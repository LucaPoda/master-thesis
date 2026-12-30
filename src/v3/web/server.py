"""FastAPI + WebSocket server for the interactive Semantic States v3 control panel."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from v3.web.batch import BatchRunnerManager
from v3.web.sandbox import SandboxSession
from v3.web.session import SimulationSessionManager

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    session_manager: Optional[SimulationSessionManager] = None,
    runs_dir: Optional[str | Path] = None,
) -> FastAPI:
    """Create the ROS-ready FastAPI application serving the v3 web dashboard and WS stream."""
    session = (
        session_manager
        if session_manager is not None
        else SimulationSessionManager(runs_dir=runs_dir)
    )
    sandbox = SandboxSession()
    _replay_runs_dir = Path(runs_dir) if runs_dir is not None else None
    batch = BatchRunnerManager(runs_dir=_replay_runs_dir)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        batch.close()
        sandbox.close()
        session.close()

    app = FastAPI(
        title="Semantic States v3 — Interactive Control Panel",
        version="3.1.0",
        lifespan=_lifespan,
    )
    ws_clients: set[WebSocket] = set()
    loop_holder: dict[str, Optional[asyncio.AbstractEventLoop]] = {"loop": None}

    async def _send_all(payload: str) -> None:
        dead: list[WebSocket] = []
        for ws in list(ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            ws_clients.discard(ws)

    def _broadcast_from_thread(msg: dict[str, Any]) -> None:
        loop = loop_holder["loop"]
        if loop is None or loop.is_closed() or not ws_clients:
            return
        payload = json.dumps(msg)
        try:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(_send_all(payload)))
        except RuntimeError:
            pass

    session.set_broadcaster(_broadcast_from_thread)
    app.state.session = session
    app.state.sandbox = sandbox
    app.state.batch = batch
    app.state.ws_clients = ws_clients

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        idx = _STATIC_DIR / "index.html"
        if not idx.exists():
            return JSONResponse({"error": "Frontend non trovato"}, status_code=500)
        return FileResponse(str(idx))

    @app.get("/api/status")
    async def api_status():
        return session.get_status()

    @app.get("/api/snapshot")
    async def api_snapshot():
        return session.get_snapshot()

    @app.post("/api/start")
    async def api_start(body: dict[str, Any]):
        try:
            return session.start_exploration(body or {})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/control")
    async def api_control(body: dict[str, Any]):
        action = str((body or {}).get("action", ""))
        if action == "pause":
            return session.pause()
        if action == "resume":
            return session.resume()
        if action == "step":
            return session.step_once(int((body or {}).get("steps", 1)))
        if action == "speed":
            return session.set_speed(float((body or {}).get("speed", 6.0)))
        if action == "stop":
            return session.stop()
        raise HTTPException(status_code=400, detail=f"Azione non valida: {action}")

    @app.post("/api/navigate")
    async def api_navigate(body: dict[str, Any]):
        if "target_node" not in (body or {}):
            raise HTTPException(status_code=400, detail="Parametro 'target_node' obbligatorio")
        try:
            return session.navigate_to_node(
                target_node=int(body["target_node"]),
                controller=body.get("controller"),
                kinematics=body.get("kinematics"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/cell_area")
    async def api_cell_area(
        node_id: int = Query(...),
        theta_deg: Optional[float] = Query(default=None),
        mode: str = Query(default="both"),
    ):
        try:
            return session.get_cell_area(node_id=node_id, theta_deg=theta_deg, mode=mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/edge_wall")
    async def api_edge_wall(u: int = Query(...), v: int = Query(...)):
        try:
            return session.get_edge_wall(u=u, v=v)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/gradient_field")
    async def api_gradient_field(
        node_id: Optional[int] = Query(default=None),
        target_node_id: Optional[int] = Query(default=None),
        stage: str = Query(default="auto"),
        theta_deg: Optional[float] = Query(default=None),
    ):
        try:
            return session.get_gradient_field(
                node_id=node_id,
                target_node_id=target_node_id,
                stage=stage,
                theta_deg=theta_deg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/walls_overlay")
    async def api_walls_overlay():
        try:
            return session.get_walls_overlay()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ui_config")
    async def api_ui_config():
        from v3.config import load_v3_config

        return load_v3_config().ui_payload()

    # ------------------------------------------------------------------ Live staging save / discard

    @app.post("/api/live/save")
    async def api_live_save(body: dict[str, Any]):
        suffix = str((body or {}).get("suffix", ""))
        try:
            return session.save_staged_run(suffix)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/live/discard")
    async def api_live_discard():
        return session.discard_staged_run()

    # ------------------------------------------------------------------ Replay delete

    @app.delete("/api/replay/run/{run_id}")
    async def api_replay_delete_run(run_id: str):
        from v3.replay import ReplayStore

        try:
            return ReplayStore(runs_dir=_replay_runs_dir).delete_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/replay/suite/{suite_id}")
    async def api_replay_delete_suite(suite_id: str, delete_runs: bool = Query(default=True)):
        from v3.replay import ReplayStore

        try:
            return ReplayStore(runs_dir=_replay_runs_dir).delete_suite(suite_id, delete_runs=delete_runs)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------ Analytics

    @app.get("/api/analytics/live")
    async def api_analytics_live():
        try:
            return session.get_live_analytics()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/analytics/run/{run_id}")
    async def api_analytics_run(run_id: str):
        from v3.analytics import analyze_single_run
        from v3.replay import ReplayStore

        store = ReplayStore(runs_dir=_replay_runs_dir)
        try:
            manifest = store.load_manifest(run_id)
            events = store.load_run_events(run_id, subtask_id="explore")
            return analyze_single_run(manifest, events=events)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/analytics/suite/{suite_id}")
    async def api_analytics_suite(suite_id: str):
        from v3.analytics import aggregate_suite_analytics, analyze_single_run
        from v3.replay import ReplayStore

        if suite_id == "__active_batch__":
            return batch.get_batch_analytics()

        store = ReplayStore(runs_dir=_replay_runs_dir)
        try:
            suite = store.load_suite(suite_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        run_analytics = []
        for entry in suite.get("runs", ()):
            rid = entry.get("run_id")
            if not rid:
                continue
            try:
                m = store.load_manifest(str(rid))
                evs = store.load_run_events(str(rid), subtask_id="explore")
                run_analytics.append(analyze_single_run(m, events=evs))
            except Exception:
                continue
        return aggregate_suite_analytics(run_analytics, suite_meta=suite)

    @app.get("/api/analytics/versions")
    async def api_analytics_versions(
        backend: Optional[str] = Query(default=None),
        n_objects: Optional[int] = Query(default=None),
        explorer: Optional[str] = Query(default=None),
        odom_profile: Optional[str] = Query(default=None),
        noise_profile: Optional[str] = Query(default=None),
        include_live: bool = Query(default=True),
    ):
        from v3.analytics import compare_versions_across_store
        from v3.replay import ReplayStore

        store = ReplayStore(runs_dir=_replay_runs_dir)
        extras = []
        if include_live:
            try:
                st = session.get_status()
                if st.get("has_unsaved_staging") or st.get("status") in ("running", "paused"):
                    extras.append(session.get_live_analytics())
            except Exception:
                pass
        return compare_versions_across_store(
            store,
            backend=backend or None,
            n_objects=n_objects,
            extra_runs=extras or None,
            explorer=explorer or None,
            odom_profile=odom_profile or None,
            noise_profile=noise_profile or None,
        )

    @app.post("/api/analytics/compare")
    async def api_analytics_compare(body: dict[str, Any]):
        from v3.analytics import analyze_single_run, compare_selected_runs
        from v3.replay import ReplayStore

        run_ids = [str(x) for x in ((body or {}).get("run_ids") or ()) if str(x).strip()]
        if not run_ids:
            raise HTTPException(status_code=400, detail="Specificare almeno un run_id.")
        store = ReplayStore(runs_dir=_replay_runs_dir)
        items = []
        for rid in run_ids:
            if rid == "__live__":
                try:
                    items.append(session.get_live_analytics())
                except Exception:
                    continue
                continue
            try:
                m = store.load_manifest(rid)
                evs = store.load_run_events(rid, subtask_id="explore")
                items.append(analyze_single_run(m, events=evs))
            except FileNotFoundError:
                continue
        if not items:
            raise HTTPException(status_code=404, detail="Nessuna run valida trovata per il confronto.")
        return compare_selected_runs(items)

    # ------------------------------------------------------------------ Batch Runner

    @app.get("/api/batch/presets")
    async def api_batch_presets():
        return batch.get_presets()

    @app.post("/api/batch/start")
    async def api_batch_start(body: dict[str, Any]):
        try:
            return batch.start(body or {})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/batch/status")
    async def api_batch_status():
        return batch.get_status()

    @app.post("/api/batch/stop")
    async def api_batch_stop():
        return batch.stop()

    @app.post("/api/batch/save")
    async def api_batch_save(body: dict[str, Any]):
        suffix = str((body or {}).get("suffix", ""))
        try:
            return batch.save_batch(suffix)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/batch/discard")
    async def api_batch_discard():
        return batch.discard_batch()

    # ------------------------------------------------------------------ Replay (headless runs by subtask)

    @app.get("/api/replay/runs")
    async def api_replay_runs():
        from v3.replay import ReplayStore

        store = ReplayStore(runs_dir=_replay_runs_dir)
        return {"runs": store.list_runs(), "suites": store.list_suites()}

    @app.get("/api/replay/run/{run_id}")
    async def api_replay_run(run_id: str):
        from v3.replay import ReplayStore

        try:
            return ReplayStore(runs_dir=_replay_runs_dir).load_manifest(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/replay/run/{run_id}/subtask/{subtask_id}")
    async def api_replay_subtask(run_id: str, subtask_id: str):
        from v3.replay import ReplayStore

        try:
            return ReplayStore(runs_dir=_replay_runs_dir).load_subtask(run_id, subtask_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/replay/rename")
    async def api_replay_rename(body: dict[str, Any]):
        from v3.replay import ReplayStore

        b = body or {}
        if not b.get("run_id") or not b.get("new_label"):
            raise HTTPException(status_code=400, detail="run_id e new_label obbligatori.")
        try:
            return ReplayStore(runs_dir=_replay_runs_dir).rename_run(str(b["run_id"]), str(b["new_label"]))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/replay/cell_area")
    async def api_replay_cell_area(
        run_id: str = Query(...),
        node_id: int = Query(...),
        theta_deg: Optional[float] = Query(default=None),
        mode: str = Query(default="both"),
    ):
        from v3.replay import ReplayStore, rebuild_graph_from_dict, reconstruct_env_for_replay
        from v3.web.geometry_inspector import compute_node_area

        try:
            manifest = ReplayStore(runs_dir=_replay_runs_dir).load_manifest(run_id)
            fg = manifest.get("final_graph") or manifest["subtasks"][0]["initial_checkpoint"]["graph"]
            g = rebuild_graph_from_dict(fg)
            if node_id not in g.node_ids():
                raise ValueError(f"Nodo {node_id} non trovato nel replay.")
            env = reconstruct_env_for_replay(manifest)
            meta = (manifest.get("final_node_meta") or {}).get(str(node_id), {})
            dp = meta.get("discovery_pose")
            th = float(theta_deg) if theta_deg is not None else (float(dp[2]) * 180.0 / 3.141592653589793 if dp else 0.0)
            res = compute_node_area(
                view=g.view_of(node_id),
                object_positions=dict(env.get_object_positions()),
                sensor_config=env.get_sensor_config(),
                obstacles=tuple(env.get_obstacles()),
                room_bounds=env.get_room_bounds(),
                theta_deg=th,
                mode=mode,
                nx=160,
                ny=160,
                n_theta=72,
                robot_radius=float(manifest["world"].get("robot_radius", env.robot_radius)),
                square_box_clearance=(manifest.get("spec", {}).get("backend") == "panda3d"),
            )
            res["node_id"] = int(node_id)
            res["letter"] = g.node_letter(node_id)
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/replay/edge_wall")
    async def api_replay_edge_wall(run_id: str = Query(...), u: int = Query(...), v: int = Query(...)):
        from v3.replay import ReplayStore, rebuild_graph_from_dict, reconstruct_env_for_replay
        from v3.web.geometry_inspector import compute_edge_boundary

        try:
            manifest = ReplayStore(runs_dir=_replay_runs_dir).load_manifest(run_id)
            fg = manifest.get("final_graph") or manifest["subtasks"][0]["initial_checkpoint"]["graph"]
            g = rebuild_graph_from_dict(fg)
            if u not in g.node_ids() or v not in g.node_ids():
                raise ValueError(f"Arco ({u}, {v}) non trovato nel replay.")
            env = reconstruct_env_for_replay(manifest)
            lo, hi = (u, v) if u < v else (v, u)
            crs = list((manifest.get("final_edge_crossings") or {}).get(f"{lo}-{hi}", ()))
            res = compute_edge_boundary(
                u=u, v=v, zu=g.view_of(u), zv=g.view_of(v), edge_info=g.edge(u, v),
                object_positions=dict(env.get_object_positions()),
                sensor_config=env.get_sensor_config(),
                room_bounds=env.get_room_bounds(),
                crossings=crs,
            )
            res["u_letter"] = g.node_letter(u)
            res["v_letter"] = g.node_letter(v)
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/replay/gradient_field")
    async def api_replay_gradient_field(
        run_id: str = Query(...),
        node_id: int = Query(...),
        target_node_id: Optional[int] = Query(default=None),
        stage: str = Query(default="auto"),
        theta_deg: Optional[float] = Query(default=None),
    ):
        from v3.replay import ReplayStore, rebuild_graph_from_dict, reconstruct_env_for_replay
        from v3.types import Pose2D
        from v3.walls import deduce_walls
        from v3.web.geometry_inspector import compute_gradient_field

        try:
            manifest = ReplayStore(runs_dir=_replay_runs_dir).load_manifest(run_id)
            fg = manifest.get("final_graph") or manifest["subtasks"][0]["initial_checkpoint"]["graph"]
            g = rebuild_graph_from_dict(fg)
            if node_id not in g.node_ids():
                raise ValueError(f"Nodo {node_id} non trovato.")
            env = reconstruct_env_for_replay(manifest)
            meta = (manifest.get("final_node_meta") or {}).get(str(node_id), {})
            dp = meta.get("discovery_pose") or [0.0, 0.0, 0.0]
            ph = Pose2D(float(dp[0]), float(dp[1]), float(dp[2]))
            th = float(theta_deg) if theta_deg is not None else float(dp[2]) * 180.0 / 3.141592653589793
            zv = None
            walls: tuple = ()
            if target_node_id is not None and target_node_id in g.node_ids():
                zv = g.view_of(target_node_id)
                info = g.edge(node_id, target_node_id)
                walls = tuple(sorted(info.walls)) if info and info.walls else tuple(deduce_walls(g.view_of(node_id), zv, "trans", 0).walls)
            return compute_gradient_field(
                geometry=env, src_view=g.view_of(node_id), dst_view=zv, edge_walls=walls,
                pose_hint=ph, theta_deg=th, stage=stage, grid_n=31,
                robot_radius=float(manifest["world"].get("robot_radius", env.robot_radius)),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/replay/walls_overlay")
    async def api_replay_walls_overlay(run_id: str = Query(...)):
        from v3.replay import ReplayStore, reconstruct_env_for_replay
        from v3.web.geometry_inspector import compute_all_walls_overlay

        try:
            manifest = ReplayStore(runs_dir=_replay_runs_dir).load_manifest(run_id)
            env = reconstruct_env_for_replay(manifest)
            objects = dict(env.get_object_positions())
            return compute_all_walls_overlay(
                objects,
                env.get_sensor_config(),
                env.get_room_bounds(),
                env.get_pose(),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------ Sandbox (isolated motion lab)

    @app.post("/api/sandbox/init")
    async def api_sandbox_init(body: dict[str, Any]):
        b = body or {}
        return sandbox.init(
            backend=str(b.get("backend", "2d")),
            scenario=str(b.get("scenario", "2obj")),
            occlusion_3d=bool(b.get("occlusion_3d", False)),
            n_objects=int(b["n_objects"]) if b.get("n_objects") is not None else None,
            layout=str(b.get("layout", "default")),
            seed=int(b.get("seed", 0)),
        )

    @app.post("/api/sandbox/load_replay")
    async def api_sandbox_load_replay(body: dict[str, Any]):
        run_id = str((body or {}).get("run_id", "")).strip()
        if not run_id:
            raise HTTPException(status_code=400, detail="Parametro 'run_id' obbligatorio.")
        try:
            return sandbox.load_from_replay(run_id, runs_dir=_replay_runs_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sandbox/load_live")
    async def api_sandbox_load_live():
        try:
            exported = session.export_for_sandbox()
            return sandbox.load_from_live_snapshot(exported)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sandbox/wall_source")
    async def api_sandbox_wall_source(body: dict[str, Any]):
        b = body or {}
        try:
            return sandbox.set_wall_source(
                compare_gt=bool(b["compare_gt"]) if "compare_gt" in b and b["compare_gt"] is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sandbox/move")
    async def api_sandbox_move(body: dict[str, Any]):
        try:
            return sandbox.move(body or {})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sandbox/reset")
    async def api_sandbox_reset():
        return sandbox.reset()

    @app.get("/api/sandbox/state")
    async def api_sandbox_state():
        return sandbox.get_state()

    @app.get("/api/sandbox/edge_wall")
    async def api_sandbox_edge_wall(u: int = Query(...), v: int = Query(...)):
        try:
            return sandbox.get_edge_wall(u=u, v=v)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sandbox/node_area")
    async def api_sandbox_node_area(
        node_id: int = Query(...),
        theta_deg: Optional[float] = Query(default=None),
    ):
        try:
            return sandbox.get_node_area(node_id=node_id, theta_deg=theta_deg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sandbox/gradient_field")
    async def api_sandbox_gradient_field(
        src_node: Optional[int] = Query(default=None),
        dst_node: Optional[int] = Query(default=None),
        stage: str = Query(default="auto"),
        theta_deg: Optional[float] = Query(default=None),
    ):
        try:
            return sandbox.get_gradient_field(
                src_node=src_node,
                dst_node=dst_node,
                stage=stage,
                theta_deg=theta_deg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sandbox/run_transition")
    async def api_sandbox_run_transition(body: dict[str, Any]):
        b = body or {}
        if b.get("src_node") is None or b.get("dst_node") is None:
            raise HTTPException(status_code=400, detail="src_node e dst_node obbligatori.")
        try:
            return sandbox.run_transition(
                src_node=int(b["src_node"]),
                dst_node=int(b["dst_node"]),
                controller=str(b.get("controller", "clf_cbf")),
                kinematics=str(b.get("kinematics", "holonomic")),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sandbox/walls_overlay")
    async def api_sandbox_walls_overlay():
        return sandbox.get_walls_overlay()

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        loop_holder["loop"] = asyncio.get_running_loop()
        await websocket.accept()
        ws_clients.add(websocket)
        try:
            # Always send full current snapshot on connect (supports late joiners & ROS replay)
            await websocket.send_text(json.dumps(session.get_snapshot()))
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                cmd = msg.get("cmd")
                if cmd == "pause":
                    session.pause()
                elif cmd == "resume":
                    session.resume()
                elif cmd == "step":
                    session.step_once(int(msg.get("steps", 1)))
                elif cmd == "speed":
                    session.set_speed(float(msg.get("speed", 6.0)))
                elif cmd == "stop":
                    session.stop()
                elif cmd == "snapshot":
                    await websocket.send_text(json.dumps(session.get_snapshot()))
        except WebSocketDisconnect:
            pass
        finally:
            ws_clients.discard(websocket)

    return app
