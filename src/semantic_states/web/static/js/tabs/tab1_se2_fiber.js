/**
 * Tab 1 — SE(2) Model, Truncated Cone, S^1 Visibility Fiber & State Graph.
 * - 3-pane layout: collapsible input sidebar (left, no fullscreen), map (center, fs),
 *   collapsible output pane (right) with interactive Fiber S^1 (fs) + Layered Graph (fs).
 * - Zero-lag split update loop: robot (qx, qy) drag & S^1 wheel rotation run at 60 FPS
 *   purely client-side via `local_cone.js`; backend slice/scene calls are single-slot gated.
 */
import { PALETTE, rgbCss, stateColor } from "../core/palette.js";
import { store } from "../core/store.js";
import { createLabShell } from "../core/layout.js";
import {
  computeLocalFiberS1,
  computeLocalObservation,
  computeLocalWallProximities,
  radToDeg,
  wrapAngle,
} from "../core/local_cone.js";
import {
  bindMapZoomPan,
  createMapCamera,
  createPartitionCache,
  drawAxes,
  drawLandmarks,
  drawPartitionLayer,
  drawRadialSectors,
  drawRobot,
  drawSensorCone,
  drawWallsOverlay,
  fitCanvas,
  makeViewport,
  pickStateAtWorld,
  updatePartitionCache,
} from "../core/canvas_2d.js";
import { bindFiberWheelEvents, drawFiberWheel } from "../core/fiber_wheel.js";
import { drawLayeredGraph, hitTestGraphNode } from "../core/graph_renderer.js";

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export async function mountTab1(container) {
  let renderAllRef = () => {};
  const { mapTitleEl, mapZoomEl } = createLabShell(container, {
    prefix: "t1",
    inputTitle: "Parametri &amp; Scena",
    inputRailLabel: "Parametri",
    inputHTML: `
      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Scenario</div>
        <div class="control-group">
          <select id="t1-preset"></select>
        </div>
        <div class="btn-row" style="margin-top:6px">
          <button id="t1-reset" class="btn btn-xs" style="flex:1">↻ Reset Scena</button>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Modalità Vista</div>
        <div class="mode-seg" id="t1-lock-seg">
          <button class="seg-btn active" data-lock="lock_theta">🔒 θ fisso</button>
          <button class="seg-btn" data-lock="lock_pos">🔒 (x,y) fisso</button>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Cono Sensore</div>
        <div class="control-group">
          <label>r_min <span class="val" id="t1-rmin-val">1.00 m</span></label>
          <input id="t1-rmin" type="range" min="0.3" max="2.5" step="0.05" value="1.0" />
        </div>
        <div class="control-group">
          <label>r_max <span class="val" id="t1-rmax-val">4.20 m</span></label>
          <input id="t1-rmax" type="range" min="2.0" max="8.5" step="0.1" value="4.2" />
        </div>
        <div class="control-group">
          <label>Semi-apertura α <span class="val" id="t1-alpha-val">45°</span></label>
          <input id="t1-alpha" type="range" min="15" max="120" step="1" value="45" />
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Orientamento θ &amp; Passi</div>
        <div class="control-group">
          <label>Heading θ <span class="val" id="t1-theta-val">90°</span></label>
          <input id="t1-theta" type="range" min="-180" max="180" step="1" value="90" />
        </div>
        <div class="btn-row" style="margin-bottom:6px">
          <button class="btn btn-xs" id="t1-rot-m15">−15°</button>
          <button class="btn btn-xs" id="t1-rot-m5">−5°</button>
          <button class="btn btn-xs" id="t1-rot-p5">+5°</button>
          <button class="btn btn-xs" id="t1-rot-p15">+15°</button>
          <button class="btn btn-xs btn-primary" id="t1-spin" style="flex:1">▶ 360°</button>
        </div>
        <div class="btn-row">
          <button class="btn btn-xs" id="t1-tr-m05" style="flex:1">↓ −0.5m</button>
          <button class="btn btn-xs" id="t1-tr-m02" style="flex:1">↓ −0.2m</button>
          <button class="btn btn-xs" id="t1-tr-p02" style="flex:1">↑ +0.2m</button>
          <button class="btn btn-xs" id="t1-tr-p05" style="flex:1">↑ +0.5m</button>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Layer Mappa</div>
        <div class="layer-toggles" style="flex-direction:column;align-items:flex-start;gap:5px">
          <label><input type="checkbox" id="t1-lyr-part" checked /> Partizione Stati</label>
          <label><input type="checkbox" id="t1-lyr-walls" checked /> Muri Analitici (g, h)</label>
          <label><input type="checkbox" id="t1-lyr-fov" checked /> Cono FOV</label>
        </div>
        <p class="hint">Trascina un <strong>landmark (A, B, …)</strong> per modificare la scena. Trascina altrove per muovere <strong>q*</strong> (<strong>Shift+drag</strong> per ruotare θ). Clicca una cella o un nodo per evidenziare lo stato.</p>
      </div>
    `,
    mapTitle: "Partizione SE(2) @ θ fisso — Drag libero per (x,y), Shift+drag per θ",
    mapActionsHTML: `<span id="t1-slice-meta" class="badge badge-navy">—</span>`,
    mapStageHTML: `
      <canvas id="t1-map-canvas"></canvas>
      <div id="t1-flash" class="sb-flash hidden"></div>
      <div id="t1-coords" class="coords-badge">x: 0.00 m, y: 0.00 m, θ: 90°</div>
      <div class="sb-mini-legend">
        <span><i class="sw sw-vis"></i>Visibilità (g)</span>
        <span><i class="sw sw-rel"></i>Left (h_L)</span>
        <span><i class="sw sw-rel-dash"></i>Front (h_F)</span>
      </div>
    `,
    outputRailLabel: "Output",
    topCards: [
      {
        key: "fiber",
        title: "Fibra S¹ @ (x, y)",
        metaId: "t1-fiber-meta",
        metaText: "R1",
        stageHTML: `
          <canvas id="t1-fiber-canvas"></canvas>
          <div id="t1-fiber-tip" class="sb-fibre-tip hidden"></div>
        `,
      },
      {
        key: "graph",
        title: "Grafo degli Stati",
        metaId: "t1-graph-meta",
        metaText: "—",
        stageHTML: `
          <canvas id="t1-graph-canvas"></canvas>
          <div class="graph-hint">Clicca un nodo per evidenziare</div>
        `,
      },
    ],
    bottomHTML: `
      <div class="sb-state-card" id="t1-state-card">
        <span class="muted">Caricamento scena…</span>
      </div>
      <div class="sb-bottom-split">
        <div class="sb-col">
          <div class="sb-subhdr">Prossimità ai muri (m)</div>
          <div id="t1-prox-list" class="sb-list"></div>
        </div>
        <div class="sb-col" style="border-left:1px solid var(--border-soft)">
          <div class="sb-subhdr">Transizioni attivate</div>
          <div id="t1-evt-list" class="sb-list"></div>
        </div>
      </div>
    `,
    onResize: () => renderAllRef(),
  });

  const selPreset = container.querySelector("#t1-preset");
  const rMinEl = container.querySelector("#t1-rmin");
  const rMaxEl = container.querySelector("#t1-rmax");
  const alphaEl = container.querySelector("#t1-alpha");
  const thetaEl = container.querySelector("#t1-theta");
  const spinBtn = container.querySelector("#t1-spin");
  const resetBtn = container.querySelector("#t1-reset");
  const lyrPart = container.querySelector("#t1-lyr-part");
  const lyrWalls = container.querySelector("#t1-lyr-walls");
  const lyrFov = container.querySelector("#t1-lyr-fov");
  const mapCanvas = container.querySelector("#t1-map-canvas");
  const fiberCanvas = container.querySelector("#t1-fiber-canvas");
  const fiberTip = container.querySelector("#t1-fiber-tip");
  const graphCanvas = container.querySelector("#t1-graph-canvas");
  const mapTitle = mapTitleEl;
  const coordsBadge = container.querySelector("#t1-coords");
  const flashEl = container.querySelector("#t1-flash");

  // Local state (isolated to Tab 1)
  let presets = [];
  let lockMode = "lock_theta";
  let bounds = [-6, 6, -6, 6];
  let sceneGraph = { nodes: [], edges: [] };
  let viewKeyToNode = {};
  let wallsOverlay = null;
  let lastSlice = null;
  const partCache = createPartitionCache();
  let mapCamera = createMapCamera();
  let lastVp = null;
  let lastGraphLayout = null;
  let lastObs = null;
  let lastFiber = { sectors: [], nodeIds: [], numDistinct: 0 };
  let selectedNodes = [];
  let hoveredLandmark = null;
  let hoveredGraphNode = null;
  let recentEvents = [];
  let flashTimer = null;
  let spinTimer = null;

  // Single-slot gating for backend requests (NEVER queues stale fetches)
  let sceneBusy = false;
  let scenePending = false;
  let sliceBusy = false;
  let slicePending = false;
  let sliceAbort = null;

  function computeLocalBounds() {
    const st = store.getState();
    const pts = Object.values(st.landmarks);
    if (!pts.length) return [-st.cone.r_max - 1, st.cone.r_max + 1, -st.cone.r_max - 1, st.cone.r_max + 1];
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const pad = Math.min(st.cone.r_max + 0.6, 5.5);
    return [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
  }

  function syncSliders() {
    const st = store.getState();
    container.querySelector("#t1-rmin-val").textContent = `${st.cone.r_min.toFixed(2)} m`;
    container.querySelector("#t1-rmax-val").textContent = `${st.cone.r_max.toFixed(2)} m`;
    container.querySelector("#t1-alpha-val").textContent = `${Math.round(st.cone.alpha_deg)}°`;
    container.querySelector("#t1-theta-val").textContent = `${Math.round(st.robot.theta_deg)}°`;
    thetaEl.value = String(Math.round(st.robot.theta_deg));
    coordsBadge.textContent = `x: ${st.robot.qx.toFixed(2)} m, y: ${st.robot.qy.toFixed(2)} m, θ: ${Math.round(st.robot.theta_deg)}°`;
  }

  function recomputeLocal(logTransition = true) {
    const st = store.getState();
    const prevObs = lastObs;
    const obs = computeLocalObservation(st.landmarks, st.cone, st.robot, viewKeyToNode, sceneGraph.nodes);
    lastObs = obs;
    lastFiber = computeLocalFiberS1(st.landmarks, st.cone, st.robot.qx, st.robot.qy, viewKeyToNode, sceneGraph.nodes);
    const prox = computeLocalWallProximities(st.landmarks, st.cone, st.robot);

    // Log state transitions when crossing a wall
    if (logTransition && prevObs && prevObs.viewKey !== obs.viewKey && prevObs.nodeId >= 0 && obs.nodeId >= 0) {
      const entered = obs.visible.filter((o) => !prevObs.visible.includes(o));
      const left = prevObs.visible.filter((o) => !obs.visible.includes(o));
      let detail = "flip rel.";
      if (entered.length) detail = `+${entered.join(",")}`;
      else if (left.length) detail = `−${left.join(",")}`;
      const ev = { from: prevObs.letter, to: obs.letter, detail };
      recentEvents.push(ev);
      if (recentEvents.length > 40) recentEvents.shift();

      flashEl.textContent = `⚡ ${ev.from} → ${ev.to} (${ev.detail})`;
      flashEl.classList.remove("hidden");
      clearTimeout(flashTimer);
      flashTimer = setTimeout(() => flashEl.classList.add("hidden"), 1400);
    }

    // Update bottom state card
    const curCol = stateColor(obs.nodeId, obs.level);
    const visStr = obs.visible.length ? `{${obs.visible.join(", ")}}` : "∅";
    const piStr = obs.leftOrder.length ? obs.leftOrder.join(" ≺ ") : "—";
    const kStr = obs.frontOrder.length ? obs.frontOrder.join(" ≺ ") : "—";
    container.querySelector("#t1-state-card").innerHTML =
      `<b>Stato <span style="padding:1px 7px;border-radius:999px;background:${rgbCss(curCol.vivid)};color:#fff;border:1.5px solid ${curCol.dark}">${escapeHtml(obs.letter)}</span></b>` +
      `<span class="mono">V=${escapeHtml(visStr)}</span>` +
      `<span class="mono">π=${escapeHtml(piStr)}</span>` +
      `<span class="mono">κ=${escapeHtml(kStr)}</span>` +
      `<span class="muted mono" style="margin-left:auto;font-size:10px">S¹: ${lastFiber.numDistinct} stati</span>`;

    // Update proximity bars (exact v3 style)
    container.querySelector("#t1-prox-list").innerHTML = prox.slice(0, 10).map((it) => {
      const pct = Math.max(4, Math.min(100, (1 - Math.abs(it.dist) / 2.5) * 100));
      const col = it.category === "relation" ? PALETTE.red : PALETTE.blue;
      const bold = Math.abs(it.dist) < 0.25 ? 700 : 400;
      return `<div class="prox-row">` +
        `<span style="flex:1">${escapeHtml(it.label)}</span>` +
        `<div class="prox-bar-wrap"><div class="prox-bar" style="width:${pct}%;background:${col}"></div></div>` +
        `<span class="mono" style="min-width:44px;text-align:right;font-weight:${bold}">${it.dist >= 0 ? "+" : ""}${it.dist.toFixed(2)}</span>` +
        `</div>`;
    }).join("");

    // Update events log
    container.querySelector("#t1-evt-list").innerHTML = recentEvents.length
      ? recentEvents.slice().reverse().map((ev) =>
          `<div class="evt-row"><b>${escapeHtml(ev.from)} → ${escapeHtml(ev.to)}</b> <span class="muted">${escapeHtml(ev.detail)}</span></div>`
        ).join("")
      : `<span class="muted">Trascina q* o la ruota S¹ per attraversare i muri.</span>`;

    container.querySelector("#t1-fiber-meta").textContent = `${lastFiber.numDistinct} stati`;
    return prox;
  }

  function renderAll(prox = null) {
    const st = store.getState();
    syncSliders();
    const obs = lastObs || computeLocalObservation(st.landmarks, st.cone, st.robot, viewKeyToNode, sceneGraph.nodes);
    const visSet = new Set(obs.visible);
    const curNode = obs.nodeId;

    // 1. Center Map Canvas
    const { w, h, dpr } = fitCanvas(mapCanvas);
    const ctx = mapCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#FCFDFE";
    ctx.fillRect(0, 0, w, h);

    const activeBounds = (lastSlice && lastSlice.bounds) || bounds;
    const vp = makeViewport(activeBounds, w, h, mapCamera);
    lastVp = vp;

    if (lyrPart.checked) {
      if (lockMode === "lock_theta" && lastSlice) {
        updatePartitionCache(partCache, lastSlice, curNode, selectedNodes);
        drawPartitionLayer(ctx, vp, lastSlice, partCache, curNode, selectedNodes);
      } else if (lockMode === "lock_pos") {
        drawRadialSectors(ctx, vp, st.robot, st.cone, lastFiber.sectors, curNode, selectedNodes);
      }
    }

    drawAxes(ctx, w, h, activeBounds, vp);

    if (lyrWalls.checked && wallsOverlay) {
      const focusSet = new Set();
      if (selectedNodes.length) {
        selectedNodes.forEach((sid) => {
          const nd = sceneGraph.nodes.find((n) => n.id === sid);
          if (nd && nd.visible) nd.visible.forEach((o) => focusSet.add(o));
        });
      } else {
        obs.visible.forEach((o) => focusSet.add(o));
      }
      drawWallsOverlay(ctx, vp, wallsOverlay, focusSet.size ? focusSet : null);
    }

    if (lyrFov.checked) {
      let nearSide = null;
      if (prox) {
        for (const wp of prox) {
          if ((wp.wall[0] === "cone_plus" || wp.wall[0] === "cone_minus") && Math.abs(wp.dist) < 0.25) {
            nearSide = wp.wall[0] === "cone_plus" ? "plus" : "minus";
            break;
          }
        }
      }
      drawSensorCone(ctx, vp, st.robot, st.cone, nearSide);
    }

    drawLandmarks(ctx, vp, st.landmarks, visSet, hoveredLandmark);
    drawRobot(ctx, vp, st.robot);

    // 2. Fiber S^1 Wheel
    drawFiberWheel(fiberCanvas, lastFiber.sectors, st.robot.theta_deg, curNode, selectedNodes);

    // 3. Layered State Graph
    let neighSet = null;
    if (selectedNodes.length === 1) {
      neighSet = new Set();
      (sceneGraph.edges || []).forEach((e) => {
        if (e.u === selectedNodes[0]) neighSet.add(e.v);
        else if (e.v === selectedNodes[0]) neighSet.add(e.u);
      });
    }
    const hlNodes = lockMode === "lock_pos" && lastFiber.nodeIds.length
      ? new Set(lastFiber.nodeIds)
      : null;

    lastGraphLayout = drawLayeredGraph(graphCanvas, sceneGraph, {
      currentNode: curNode,
      selectedNode: selectedNodes[0] ?? null,
      hoveredNode: hoveredGraphNode,
      neighborNodes: neighSet,
      highlightNodes: hlNodes,
    });
  }

  function localTick(logTransition = true) {
    const prox = recomputeLocal(logTransition);
    renderAll(prox);
  }

  async function requestScene() {
    if (sceneBusy) {
      scenePending = true;
      return;
    }
    sceneBusy = true;
    try {
      const st = store.getState();
      bounds = computeLocalBounds();
      const res = await fetch("/api/lab/cone/scene", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          landmarks: st.landmarks,
          cone: st.cone,
          qx: st.robot.qx,
          qy: st.robot.qy,
          theta_deg: st.robot.theta_deg,
          bounds,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      bounds = data.bounds || bounds;
      sceneGraph = data.graph || { nodes: [], edges: [] };
      viewKeyToNode = data.view_key_to_node || {};
      wallsOverlay = data.walls_overlay || null;
      selectedNodes = selectedNodes.filter((id) => sceneGraph.nodes.some((n) => n.id === id));
      container.querySelector("#t1-graph-meta").textContent = `${sceneGraph.nodes.length}N / ${sceneGraph.edges.length}E`;
      localTick(false);
    } catch {
      // Transient fetch abort
    } finally {
      sceneBusy = false;
      if (scenePending) {
        scenePending = false;
        requestScene();
      }
    }
  }

  async function requestSlice() {
    if (lockMode === "lock_pos") return; // Radial sectors render 100% locally at 60 FPS!
    if (sliceBusy) {
      slicePending = true;
      return;
    }
    sliceBusy = true;
    try {
      const st = store.getState();
      if (sliceAbort) sliceAbort.abort();
      sliceAbort = new AbortController();
      const res = await fetch("/api/lab/cone/slice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: sliceAbort.signal,
        body: JSON.stringify({
          landmarks: st.landmarks,
          cone: st.cone,
          theta_deg: Math.round(st.robot.theta_deg * 2) / 2,
          bounds,
          nx: 170,
          ny: 170,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      lastSlice = data;
      container.querySelector("#t1-slice-meta").textContent = `${data.num_states} celle @ ${Math.round(data.theta_deg)}°`;
      renderAll();
    } catch (err) {
      if (err && err.name !== "AbortError") {
        // Ignore network blip during drag
      }
    } finally {
      sliceBusy = false;
      if (slicePending) {
        slicePending = false;
        requestSlice();
      }
    }
  }

  function setRobotTheta(nextDeg) {
    const wrapped = (radToDeg(wrapAngle((nextDeg * Math.PI) / 180)));
    const st = store.getState();
    store.update({ robot: { ...st.robot, theta_deg: wrapped } });
    localTick(true);
    requestSlice();
  }

  function nudgeForward(dist) {
    const st = store.getState();
    const th = (st.robot.theta_deg * Math.PI) / 180;
    store.update({
      robot: {
        ...st.robot,
        qx: st.robot.qx + dist * Math.cos(th),
        qy: st.robot.qy + dist * Math.sin(th),
      },
    });
    // ZERO HTTP calls when moving (qx, qy)!
    localTick(true);
  }

  function selectState(nid) {
    if (nid === null || nid === undefined || nid < 0) return;
    if (selectedNodes.length === 1 && selectedNodes[0] === nid) {
      selectedNodes = [];
    } else {
      selectedNodes = [nid];
    }
    renderAll();
  }

  function applyPreset(p) {
    const sp = p.start_pose || [0, -1.8, 1.5708];
    const thetaDeg = Math.round(((sp[2] ?? 1.5708) * 180) / Math.PI);
    store.update({
      preset: p.name,
      landmarks: Object.fromEntries(Object.entries(p.world).map(([k, v]) => [k, [v[0], v[1]]])),
      cone: { r_min: p.sensor.r_min, r_max: p.sensor.r_max, alpha_deg: p.sensor.alpha_deg },
      robot: { qx: sp[0], qy: sp[1], theta_deg: thetaDeg },
    });
    selPreset.value = p.name;
    rMinEl.value = p.sensor.r_min;
    rMaxEl.value = p.sensor.r_max;
    alphaEl.value = p.sensor.alpha_deg;
    thetaEl.value = thetaDeg;
    recentEvents = [];
    selectedNodes = [];
    lastObs = null;
    bounds = computeLocalBounds();
    zoomCtrl.reset();
    localTick(false);
    requestScene();
    requestSlice();
  }

  // Hook renderAll into createLabShell's ResizeObserver & fullscreen toggles
  renderAllRef = () => renderAll();

  const zoomCtrl = bindMapZoomPan(mapCanvas, {
    getCamera: () => mapCamera,
    setCamera: (next) => { mapCamera = next; },
    getBaseBounds: () => (lastSlice && lastSlice.bounds) || bounds,
    onChange: () => renderAll(),
    controlsEl: mapZoomEl,
    leftDragPan: false,
  });

  // Bind Controls
  selPreset.addEventListener("change", () => {
    const p = presets.find((x) => x.name === selPreset.value);
    if (p) applyPreset(p);
  });

  resetBtn.addEventListener("click", () => {
    const p = presets.find((x) => x.name === store.getState().preset);
    if (p) applyPreset(p);
  });

  container.querySelectorAll("#t1-lock-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#t1-lock-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      lockMode = btn.dataset.lock;
      mapTitle.textContent = lockMode === "lock_theta"
        ? "Partizione SE(2) @ θ fisso — Drag libero per (x,y), Shift+drag per θ"
        : "Fibra S¹ @ (x,y) fisso — Settori radiali locali (60 FPS), trascina per nuova fibra";
      renderAll();
      if (lockMode === "lock_theta") requestSlice();
    });
  });

  function onConeChange() {
    let rMin = parseFloat(rMinEl.value);
    let rMax = parseFloat(rMaxEl.value);
    if (rMin >= rMax - 0.2) {
      rMin = Math.max(0.2, rMax - 0.25);
      rMinEl.value = rMin.toFixed(2);
    }
    store.update({ cone: { r_min: rMin, r_max: rMax, alpha_deg: parseFloat(alphaEl.value) } });
    localTick(false);
    requestScene();
    requestSlice();
  }
  rMinEl.addEventListener("input", onConeChange);
  rMaxEl.addEventListener("input", onConeChange);
  alphaEl.addEventListener("input", onConeChange);
  thetaEl.addEventListener("input", () => setRobotTheta(parseFloat(thetaEl.value)));

  container.querySelector("#t1-rot-m15").addEventListener("click", () => setRobotTheta(store.getState().robot.theta_deg - 15));
  container.querySelector("#t1-rot-m5").addEventListener("click", () => setRobotTheta(store.getState().robot.theta_deg - 5));
  container.querySelector("#t1-rot-p5").addEventListener("click", () => setRobotTheta(store.getState().robot.theta_deg + 5));
  container.querySelector("#t1-rot-p15").addEventListener("click", () => setRobotTheta(store.getState().robot.theta_deg + 15));
  container.querySelector("#t1-tr-m05").addEventListener("click", () => nudgeForward(-0.5));
  container.querySelector("#t1-tr-m02").addEventListener("click", () => nudgeForward(-0.2));
  container.querySelector("#t1-tr-p02").addEventListener("click", () => nudgeForward(0.2));
  container.querySelector("#t1-tr-p05").addEventListener("click", () => nudgeForward(0.5));

  spinBtn.addEventListener("click", () => {
    if (spinTimer) {
      clearInterval(spinTimer);
      spinTimer = null;
      spinBtn.textContent = "▶ 360°";
      return;
    }
    spinBtn.textContent = "⏹ Stop";
    spinTimer = setInterval(() => {
      setRobotTheta(store.getState().robot.theta_deg + 4);
    }, 60);
  });

  [lyrPart, lyrWalls, lyrFov].forEach((el) => el.addEventListener("change", () => renderAll()));

  // Interactive S^1 Fiber Wheel (direct click/drag rotates θ at 60 FPS!)
  bindFiberWheelEvents(fiberCanvas, fiberTip, () => lastFiber.sectors, (deg) => setRobotTheta(deg));

  // Interactive Layered State Graph (hover + click selects state across all views!)
  graphCanvas.addEventListener("pointermove", (e) => {
    const rect = graphCanvas.getBoundingClientRect();
    const nid = hitTestGraphNode(lastGraphLayout, e.clientX - rect.left, e.clientY - rect.top);
    graphCanvas.style.cursor = nid !== null ? "pointer" : "default";
    if (nid !== hoveredGraphNode) {
      hoveredGraphNode = nid;
      renderAll();
    }
  });
  graphCanvas.addEventListener("pointerleave", () => {
    if (hoveredGraphNode !== null) {
      hoveredGraphNode = null;
      renderAll();
    }
  });
  graphCanvas.addEventListener("click", (e) => {
    const rect = graphCanvas.getBoundingClientRect();
    const nid = hitTestGraphNode(lastGraphLayout, e.clientX - rect.left, e.clientY - rect.top);
    if (nid !== null) selectState(nid);
  });

  // Free drag anywhere on map (landmark drag OR robot q* drag at 60 FPS with 0 HTTP calls!)
  let dragKind = null;
  let dragLandmarkId = null;
  let downX = 0;
  let downY = 0;
  let moved = false;

  function findLandmarkAt(px, py) {
    if (!lastVp) return null;
    const st = store.getState();
    for (const [id, xy] of Object.entries(st.landmarks)) {
      const [lx, ly] = lastVp.toPx(xy[0], xy[1]);
      if (Math.hypot(px - lx, py - ly) < 16) return id;
    }
    return null;
  }

  mapCanvas.addEventListener("pointerdown", (e) => {
    if (!lastVp || e.button !== 0 || zoomCtrl.isSpaceDown() || zoomCtrl.isPanMode() || zoomCtrl.isPanning()) return;
    const rect = mapCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    downX = px;
    downY = py;
    moved = false;
    const lm = findLandmarkAt(px, py);
    if (lm) {
      dragKind = "landmark";
      dragLandmarkId = lm;
    } else {
      dragKind = "robot";
      dragLandmarkId = null;
    }
    mapCanvas.setPointerCapture(e.pointerId);
    mapCanvas.style.cursor = "grabbing";
  });

  mapCanvas.addEventListener("pointermove", (e) => {
    if (!lastVp) return;
    const rect = mapCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const [wx, wy] = lastVp.toWorld(px, py);

    if (!dragKind) {
      const lm = findLandmarkAt(px, py);
      mapCanvas.style.cursor = lm ? "grab" : "crosshair";
      if (lm !== hoveredLandmark) {
        hoveredLandmark = lm;
        renderAll();
      }
      return;
    }

    if (!moved && Math.hypot(px - downX, py - downY) < 4) return;
    moved = true;
    const st = store.getState();

    if (dragKind === "landmark" && dragLandmarkId) {
      const next = { ...st.landmarks, [dragLandmarkId]: [Math.round(wx * 50) / 50, Math.round(wy * 50) / 50] };
      store.update({ landmarks: next });
      localTick(false);
      if (Object.keys(next).length <= 4) {
        requestScene();
        requestSlice();
      }
    } else if (e.shiftKey) {
      const deg = radToDeg(Math.atan2(wy - st.robot.qy, wx - st.robot.qx));
      setRobotTheta(deg);
    } else {
      store.update({ robot: { ...st.robot, qx: wx, qy: wy } });
      // ZERO HTTP requests! Pure 60 FPS local update!
      localTick(true);
    }
  });

  function endMapDrag(e) {
    if (!dragKind) return;
    const wasClick = !moved && dragKind === "robot";
    const wasLmDrag = dragKind === "landmark" && moved;
    dragKind = null;
    dragLandmarkId = null;
    mapCanvas.style.cursor = "crosshair";
    if (wasLmDrag && Object.keys(store.getState().landmarks).length > 4) {
      requestScene();
      requestSlice();
    }
    if (wasClick && lastVp) {
      const rect = mapCanvas.getBoundingClientRect();
      const [wx, wy] = lastVp.toWorld(e.clientX - rect.left, e.clientY - rect.top);
      const nid = pickStateAtWorld(
        wx,
        wy,
        lastSlice,
        partCache.gridU16,
        lockMode,
        lastFiber.sectors,
        store.getState().robot
      );
      if (nid !== null) selectState(nid);
    }
  }
  mapCanvas.addEventListener("pointerup", endMapDrag);
  mapCanvas.addEventListener("pointercancel", endMapDrag);

  // Load presets & bootstrap
  try {
    const res = await fetch("/api/lab/scenarios");
    const data = await res.json();
    presets = data.scenarios || [];
    selPreset.innerHTML = presets
      .map((p) => `<option value="${escapeHtml(p.name)}">${escapeHtml(p.label)} (n=${p.n_objects})</option>`)
      .join("");
    const init = presets.find((p) => p.name === "2obj") || presets[0];
    if (init) applyPreset(init);
  } catch {
    localTick(false);
    requestScene();
    requestSlice();
  }
}
