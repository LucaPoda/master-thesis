/**
 * Lightweight reactive store shared across all 7 workspace tabs.
 */
class ReactiveStore {
  constructor(initial) {
    this._state = { ...initial };
    this._listeners = new Set();
  }

  getState() {
    return this._state;
  }

  update(patch) {
    this._state = { ...this._state, ...patch };
    for (const fn of this._listeners) fn(this._state);
  }

  subscribe(fn) {
    this._listeners.add(fn);
    return () => this._listeners.delete(fn);
  }
}

export const store = new ReactiveStore({
  activeTab: 1,
  preset: "2obj",
  landmarks: { A: [-0.9, 0.3], B: [0.9, 0.9] },
  cone: { r_min: 1.0, r_max: 4.2, alpha_deg: 45.0 },
  robot: { qx: 0.0, qy: -1.6, theta_deg: 90.0 },
  backend: "sim2d",
  latestQSR: null,
  activeRunId: null,
  protocolVersion: "v4.0-ros-ready",
});
