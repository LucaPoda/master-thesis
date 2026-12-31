"""FastAPI application factory for Semantic States v4 Web UI (7-tab ES Modules SPA)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from semantic_states import PROTOCOL_VERSION, __version__
from semantic_states.core.command_bus import InProcessCommandBus
from semantic_states.core.config import load_config
from semantic_states.core.snapshot import make_idle_snapshot
from semantic_states.core.types import CommandResult, RobotCommand
from semantic_states.web.lab_api import router as lab_router
from semantic_states.web.qsr_api import router as qsr_router
from semantic_states.web.protocol import (
    make_command_ack_msg,
    make_command_result_msg,
    make_snapshot_msg,
    make_status_msg,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(command_bus: Optional[InProcessCommandBus] = None) -> FastAPI:
    """Create the FastAPI app wired to InProcessCommandBus and vanilla ES Modules UI."""
    cfg = load_config()
    bus = command_bus if command_bus is not None else InProcessCommandBus()

    app = FastAPI(title="Semantic States v4 — QSR Active Exploration", version=__version__)
    app.state.command_bus = bus
    app.state.snapshot = make_idle_snapshot(run_id="fase0-lab", backend_kind="sim2d", seq=0)

    app.include_router(lab_router)
    app.include_router(qsr_router)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "protocol_version": PROTOCOL_VERSION,
            "estop_active": bus.estop_active,
            "pending_commands": bus.pending_count(),
        }

    @app.get("/api/ui_config")
    def ui_config() -> dict[str, Any]:
        return cfg.ui_payload()

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json(make_snapshot_msg(app.state.snapshot))
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send_json(make_status_msg("error", "Invalid JSON envelope"))
                    continue

                if msg.get("type") == "ping":
                    await ws.send_json(make_status_msg("ok", "pong"))
                    continue

                if msg.get("type") == "command":
                    cmd_id = str(msg.get("cmd_id") or uuid.uuid4().hex[:10])
                    cmd_type = str(msg.get("cmd_type") or "")
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    cmd = RobotCommand(
                        cmd_id=cmd_id,
                        cmd_type=cmd_type,  # type: ignore[arg-type]
                        params=params,
                        source="web",
                        ts=time.time(),
                    )
                    ack = bus.submit(cmd)
                    await ws.send_json(make_command_ack_msg(ack))
                    if cmd_type == "estop":
                        res = bus.get_result(cmd_id)
                        if res is not None:
                            await ws.send_json(make_command_result_msg(res))
                    elif ack.accepted and cmd_type == "reset":
                        bus.complete(CommandResult(cmd_id=cmd_id, ok=True, status="done", payload={"reset": True}))
                        res = bus.get_result(cmd_id)
                        if res is not None:
                            await ws.send_json(make_command_result_msg(res))
                    continue

                await ws.send_json(make_status_msg("ignored", f"Unknown message type: {msg.get('type')!r}"))
        except WebSocketDisconnect:
            return

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))
    else:
        @app.get("/")
        def index_fallback() -> JSONResponse:
            return JSONResponse({"ok": True, "message": "Static assets not found"})

    return app


__all__ = ["create_app"]
