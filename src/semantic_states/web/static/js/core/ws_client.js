/**
 * Minimal auto-reconnecting WebSocket client bound to protocol v4.0-ros-ready.
 */
export class WSClient {
  constructor(onStatus, onMessage) {
    this._onStatus = onStatus;
    this._onMessage = onMessage;
    this._ws = null;
    this._closed = false;
  }

  connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${location.host}/ws`;
    this._onStatus("connecting");
    try {
      this._ws = new WebSocket(url);
    } catch {
      this._onStatus("offline");
      return;
    }
    this._ws.addEventListener("open", () => this._onStatus("connected"));
    this._ws.addEventListener("message", (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        this._onMessage(msg);
      } catch {
        // Ignore malformed frame
      }
    });
    this._ws.addEventListener("close", () => {
      this._onStatus("disconnected");
      if (!this._closed) setTimeout(() => this.connect(), 2500);
    });
    this._ws.addEventListener("error", () => this._onStatus("error"));
  }

  sendCommand(cmdType, params = {}) {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return false;
    this._ws.send(JSON.stringify({
      protocol_version: "v4.0-ros-ready",
      type: "command",
      cmd_type: cmdType,
      params,
    }));
    return true;
  }

  close() {
    this._closed = true;
    if (this._ws) this._ws.close();
  }
}
