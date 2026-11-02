# src/visualizer_server.py
import threading
import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional, Any
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from agent_state import GraphTracker
from interfaces import BaseGraphVisualizer

class GraphVisualizerBridge(BaseGraphVisualizer):
    def __init__(
        self,
        tracker: GraphTracker,
        config_colors: dict,
        host: str = "127.0.0.1",
        port: int = 8000,
        bayes_filter: Optional[Any] = None
    ):
        self.tracker = tracker
        self.config_colors = config_colors
        self.host = host
        self.port = port
        self.bayes_filter = bayes_filter
        
        self.telemetry = {
            "current_action": "STAY",
            "belief_entropy": 0.0,
            "permanence_objects": []
        }
        
        self.active_connections: list[WebSocket] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            self.loop = asyncio.get_running_loop()
            yield
            
        self.app = FastAPI(lifespan=lifespan)
        self._setup_routes()
        # Subscribe to the tracker's event
        self.tracker.add_callback(self.on_graph_updated)

    def _setup_routes(self):
        @self.app.get("/")
        async def get():
            with open("src/index.html", "r", encoding="utf-8") as f:
                return HTMLResponse(f.read())

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            self.active_connections.append(websocket)
            # Send the initial state just after connecting
            await websocket.send_text(self._serialize_graph())
            try:
                while True:
                    await websocket.receive_text()  # Keep connection open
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
        permanence_objects: Optional[list] = None
    ):
        """Updates live telemetry metrics and pushes new state over WebSockets."""
        self.telemetry = {
            "current_action": current_action,
            "belief_entropy": float(belief_entropy),
            "permanence_objects": list(permanence_objects) if permanence_objects else []
        }
        self.on_graph_updated()

    def _serialize_graph(self) -> str:
        data = self.tracker.get_graph_data()
        data["colors"] = self.config_colors

        # Extract discrete belief distribution from TopologicalBayesFilter
        belief = self.bayes_filter.belief if self.bayes_filter is not None and hasattr(self.bayes_filter, 'belief') else {}
        best_node = max(belief, key=belief.get) if belief else None

        for node in data.get("nodes", []):
            nid = node["id"]
            prob = float(belief.get(nid, 0.0))
            node["belief_prob"] = prob
            node["is_current"] = (nid == best_node)
            node["label"] = f"Node {nid} (p={prob:.2f})"

        for edge in data.get("edges", []):
            act = edge.get("action")
            edge["label"] = str(act) if act is not None else ""
            edge["arrows"] = "to"
            edge["font"] = {"align": "middle", "size": 11, "color": "#00ffcc"}

        data["telemetry"] = getattr(self, "telemetry", {
            "current_action": "STAY",
            "belief_entropy": 0.0,
            "permanence_objects": []
        })
        return json.dumps(data)

    def publish_update(self, payload: str) -> None:
        """Pushes updates to all active WebSocket connections."""
        if not self.loop or not self.active_connections:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self.loop)

    def on_graph_updated(self):
        """Callback invoked from tracker or simulation loop."""
        payload = self._serialize_graph()
        self.publish_update(payload)

    async def _broadcast(self, message: str):
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                pass
