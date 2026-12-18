# src/visualizer_server.py
import threading
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Any
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from agent_state import GraphTracker
from interfaces import BaseGraphVisualizer

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"


class GraphVisualizerBridge(BaseGraphVisualizer):
    def __init__(
        self,
        tracker: GraphTracker,
        config_colors: dict,
        host: str = "127.0.0.1",
        port: int = 8000,
        bayes_filter: Optional[Any] = None,
    ):
        self.tracker = tracker
        self.config_colors = config_colors
        self.host = host
        self.port = port
        self.bayes_filter = bayes_filter

        self.telemetry = {
            "current_action": "STAY",
            "belief_entropy": 0.0,
            "permanence_objects": [],
            "kappa": 1.0,
            "blocked_slots": 0,
        }

        self.active_connections: list[WebSocket] = []
        self.loop: asyncio.AbstractEventLoop | None = None

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            self.loop = asyncio.get_running_loop()
            yield

        self.app = FastAPI(lifespan=lifespan)
        self._setup_routes()
        self.tracker.add_callback(self.on_graph_updated)

    def _setup_routes(self):
        @self.app.get("/")
        async def get():
            with open(_INDEX_HTML_PATH, "r", encoding="utf-8") as f:
                return HTMLResponse(f.read())

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            self.active_connections.append(websocket)
            await websocket.send_text(self._serialize_graph())
            try:
                while True:
                    await websocket.receive_text()
            except WebSocketDisconnect:
                if websocket in self.active_connections:
                    self.active_connections.remove(websocket)

    def start(self):
        """Start the web server in a daemon thread."""
        def run_server():
            uvicorn.run(self.app, host=self.host, port=self.port, log_level="error")

        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()

    def update_telemetry(
        self,
        current_action: str = "STAY",
        belief_entropy: float = 0.0,
        permanence_objects: Optional[list] = None,
        kappa: float = 1.0,
        blocked_slots: int = 0,
    ):
        """Updates live telemetry metrics and pushes new state over WebSockets."""
        self.telemetry = {
            "current_action": current_action,
            "belief_entropy": float(belief_entropy),
            "permanence_objects": list(permanence_objects) if permanence_objects else [],
            "kappa": float(kappa),
            "blocked_slots": int(blocked_slots),
        }
        self.on_graph_updated()

    def _serialize_graph(self) -> str:
        data = self.tracker.get_graph_data()
        data["colors"] = self.config_colors

        belief = self.bayes_filter.belief if self.bayes_filter is not None and hasattr(self.bayes_filter, "belief") else {}
        best_node = max(belief, key=belief.get) if belief else None

        for node in data.get("nodes", []):
            nid = node["id"]
            prob = float(belief.get(nid, 0.0))
            node["belief_prob"] = prob
            node["is_current"] = (nid == best_node)
            node["label"] = f"Node {nid} (p={prob:.2f})"

        for idx, edge in enumerate(data.get("edges", [])):
            act = edge.get("action")
            edge["label"] = str(act) if act is not None else ""
            edge["arrows"] = "to"
            edge["smooth"] = {"enabled": True, "type": "curvedCW", "roundness": 0.12 + 0.05 * (idx % 3)}
            edge["font"] = {"align": "middle", "size": 11, "color": "#00ffcc"}

        data["telemetry"] = getattr(self, "telemetry", {
            "current_action": "STAY",
            "belief_entropy": 0.0,
            "permanence_objects": [],
            "kappa": 1.0,
            "blocked_slots": 0,
        })
        return json.dumps(data)

    def publish_update(self, payload: str) -> None:
        if not self.loop or not self.active_connections:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self.loop)

    def on_graph_updated(self):
        payload = self._serialize_graph()
        self.publish_update(payload)

    async def _broadcast(self, message: str):
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                pass
