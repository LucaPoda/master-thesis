/**
 * Tab 2 — Analytical Walls, Smooth Barriers (Φ_β), S¹-union + Fixed-θ Slice,
 * Vector Fields (Centre / Open the Gate, fixed θ vs max_θ over S¹),
 * and Interactive Single-Hop Control (`funnel` | `clf_cbf` | `egocentric`)
 * with final `center_at_goal` settling phase.
 * Uses the exact same shared `createLabShell` visual schema as Tab 1.
 */
import { PALETTE, rgbCss, stateColor } from "../core/palette.js";
import { store } from "../core/store.js";
import { createLabShell, createSingleFlight } from "../core/layout.js";
import {
  bindMapZoomPan,
  createMapCamera,
  createPartitionCache,
  drawAlphaMaskLayer,
  drawAxes,
  drawGradientField,
  drawLandmarks,
  drawPartitionLayer,
  drawRobot,
  drawSdfContour,
  drawSensorCone,
  drawWallsOverlay,
  fitCanvas,
  makeViewport,
  pickStateAtWorld,
  updatePartitionCache,
} from "../core/canvas_2d.js";
import { drawLayeredGraph, hitTestGraphNode } from "../core/graph_renderer.js";
import { drawHopTelemetryChart } from "../core/chart_utils.js";
import { radToDeg } from "../core/local_cone.js";

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export async function mountTab2(container) {
  let renderAllRef = () => {};
  const { mapTitleEl, mapZoomEl } = createLabShell(container, {
    prefix: "t2",
    inputTitle: "Barriere &amp; Controllo",
    inputRailLabel: "Controlli",
    inputHTML: `
      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Scenario</div>
        <div class="control-group">
          <select id="t2-preset"></select>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Geometria Barriere</div>
        <div class="control-group">
          <label>Heading θ <span class="val" id="t2-theta-val">90°</span></label>
          <input id="t2-theta" type="range" min="-180" max="180" step="1" value="90" />
        </div>
        <div class="control-group">
          <label>Soft-min β <span class="val" id="t2-beta-val">8</span></label>
          <input id="t2-beta" type="range" min="3" max="30" step="1" value="8" />
        </div>
        <div class="control-group" style="margin-top:6px">
          <div class="mode-seg" id="t2-stage-seg">
            <button class="seg-btn active" data-stage="auto">Auto</button>
            <button class="seg-btn" data-stage="centre">Centre</button>
            <button class="seg-btn" data-stage="open_gate">Gate</button>
          </div>
        </div>
        <div class="control-group" style="margin-top:6px">
          <label style="margin-bottom:4px">Orientamento campo ∇Φ</label>
          <div class="mode-seg" id="t2-gtheta-seg">
            <button class="seg-btn active" data-gtheta="fixed">∇Φ @ θ fisso</button>
            <button class="seg-btn" data-gtheta="s1_opt">∇Φ max_θ (S¹)</button>
          </div>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Singolo Hop u → v</div>
        <div class="control-group">
          <label>Controller</label>
          <select id="t2-controller">
            <option value="clf_cbf">CLF-CBF-QP</option>
            <option value="funnel">FaceTargetedFunnel</option>
            <option value="egocentric">EgocentricImage (0 centroidi)</option>
          </select>
        </div>
        <div class="control-group">
          <label>Cinematica</label>
          <select id="t2-kinematics">
            <option value="holonomic">Holonomic</option>
            <option value="diff_drive">Diff-Drive (vy = 0)</option>
          </select>
        </div>
        <div class="btn-row" style="margin-top:6px">
          <button id="t2-btn-run" class="btn btn-primary btn-xs" style="flex:1" disabled>▶ Avvia Hop u → v</button>
          <button id="t2-btn-inv" class="btn btn-xs" disabled title="Inverti u ↔ v">⇄</button>
          <button id="t2-btn-clear" class="btn btn-xs" title="Reset selezione e robot">✕</button>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Layer Mappa</div>
        <div class="layer-toggles" style="flex-direction:column;align-items:flex-start;gap:5px">
          <label><input type="checkbox" id="t2-lyr-s1" checked /> Stato Intero (S¹-union)</label>
          <label><input type="checkbox" id="t2-lyr-beta" checked /> Fetta @ θ fisso (Φ / Φβ)</label>
          <label><input type="checkbox" id="t2-lyr-part" checked /> Partizione Sfondo</label>
          <label><input type="checkbox" id="t2-lyr-grad" checked /> Campo ∇Φ</label>
          <label><input type="checkbox" id="t2-lyr-walls" checked /> Muri Analitici (g, h)</label>
          <label><input type="checkbox" id="t2-lyr-fov" checked /> Cono FOV (in hop)</label>
        </div>
        <p class="hint">Clicca <strong>1 stato</strong> per <code>Centre ∇Φ_u</code> o <strong>2 stati</strong> (anche non adiacenti, percorso multi-hop Dijkstra) per <code>u ⇝ v</code>. <strong>Trackpad:</strong> pinch zoom, 2 dita pan. <strong>Mouse:</strong> rotellina zoom, trascina / tasto dx / <code>✋</code> pan.</p>
      </div>
    `,
    mapTitle: "Barriere Φβ & Campo ∇Φ — Clicca 1 o 2 stati",
    mapActionsHTML: `<span id="t2-meta" class="badge badge-navy">—</span>`,
    mapStageHTML: `
      <canvas id="t2-map-canvas"></canvas>
      <div id="t2-coords" class="coords-badge">θ: 90° | β: 8</div>
      <div class="sb-mini-legend">
        <span><i class="sw" style="background:rgba(37,99,235,0.35);border:1px dashed #2563eb;height:6px"></i>S¹-union</span>
        <span><i class="sw" style="background:#1d4ed8"></i>Φ=0</span>
        <span><i class="sw" style="border-top:2px dashed #7c3aed;height:0"></i>Φβ=0</span>
        <span><i class="sw" style="background:#2E66B2"></i>Align</span>
        <span><i class="sw sw-rel"></i>Cross</span>
        <span><i class="sw" style="background:#16803C"></i>Settle</span>
      </div>
    `,
    outputRailLabel: "Output",
    outputLayout: "stack",
    topCards: [
      {
        key: "graph",
        title: "Grafo degli Stati",
        metaId: "t2-graph-meta",
        metaText: "—",
        stageHTML: `
          <canvas id="t2-graph-canvas"></canvas>
          <div class="graph-hint">Clicca 1 o 2 nodi</div>
        `,
      },
      {
        key: "telemetry",
        title: "Telemetria Hop",
        metaId: "t2-tel-meta",
        metaText: "—",
        stageHTML: `<canvas id="t2-tel-canvas"></canvas>`,
      },
    ],
    bottomHTML: `
      <div class="sb-state-card" id="t2-status-card">
        <span class="muted">Seleziona 1 stato per Φβ / Centre o 2 stati per Open the Gate.</span>
      </div>
      <div class="sb-bottom-split">
        <div class="sb-col">
          <div class="sb-subhdr">Esito Ultimo Hop</div>
          <div id="t2-hop-stats" class="sb-list"><span class="muted">Nessun hop eseguito.</span></div>
        </div>
        <div class="sb-col" style="border-left:1px solid var(--border-soft)">
          <div class="sb-subhdr">Gate / Aree Attive</div>
          <div id="t2-gate-info" class="sb-list"><span class="muted">—</span></div>
        </div>
      </div>
    `,
    onResize: () => renderAllRef(),
  });

  const selPreset = container.querySelector("#t2-preset");
  const thetaEl = container.querySelector("#t2-theta");
  const betaEl = container.querySelector("#t2-beta");
  const ctrlEl = container.querySelector("#t2-controller");
  const kinEl = container.querySelector("#t2-kinematics");
  const btnRun = container.querySelector("#t2-btn-run");
  const btnInv = container.querySelector("#t2-btn-inv");
  const btnClear = container.querySelector("#t2-btn-clear");
  const lyrS1 = container.querySelector("#t2-lyr-s1");
  const lyrPart = container.querySelector("#t2-lyr-part");
  const lyrBeta = container.querySelector("#t2-lyr-beta");
  const lyrGrad = container.querySelector("#t2-lyr-grad");
  const lyrWalls = container.querySelector("#t2-lyr-walls");
  const lyrFov = container.querySelector("#t2-lyr-fov");
  const mapCanvas = container.querySelector("#t2-map-canvas");
  const graphCanvas = container.querySelector("#t2-graph-canvas");
  const telCanvas = container.querySelector("#t2-tel-canvas");
  const coordsEl = container.querySelector("#t2-coords");

  let presets = [];
  let stageMode = "auto";
  let gradThetaMode = "fixed";
  let bounds = [-6, 6, -6, 6];
  let sceneGraph = { nodes: [], edges: [] };
  let wallsOverlay = null;
  let lastSlice = null;
  const partCache = createPartitionCache();
  let mapCamera = createMapCamera();
  let lastVp = null;
  let lastGraphLayout = null;
  let selectedNodes = [];
  let hoveredGraphNode = null;
  let gradData = null;
  let pendingIncludeAreas = true;
  let lastGradNodesKey = "";
  let hopResult = null;
  let hopFrames = [];
  let animIdx = -1;
  let animTimer = null;
  let lastAnimThetaDeg = null;
  let sliceAbort = null;

  function stopAnim() {
    if (animTimer) {
      clearInterval(animTimer);
      animTimer = null;
    }
  }

  function clearHopDisplay() {
    stopAnim();
    hopFrames = [];
    hopResult = null;
    animIdx = -1;
    lastAnimThetaDeg = null;
    container.querySelector("#t2-tel-meta").textContent = "—";
  }

  function updateButtons() {
    const hasEdge = selectedNodes.length === 2;
    btnRun.disabled = !hasEdge;
    btnInv.disabled = !hasEdge;
    if (!hasEdge) {
      btnRun.textContent = "▶ Avvia Hop u → v";
      return;
    }
    const pLen = gradData && Array.isArray(gradData.planned_path) ? gradData.planned_path.length : 2;
    btnRun.textContent = pLen > 2 ? `▶ Avvia Percorso (${pLen - 1} hop)` : "▶ Avvia Hop u → v";
  }

  function renderStatus() {
    const st = store.getState();
    const card = container.querySelector("#t2-status-card");
    if (!selectedNodes.length) {
      card.innerHTML = `<span class="muted">Clicca 1 stato (Centre ∇Φ_u) o 2 stati (Open the Gate / percorso multi-hop u ⇝ v).</span>`;
      return;
    }
    const n0 = sceneGraph.nodes.find((n) => n.id === selectedNodes[0]);
    const c0 = n0 ? stateColor(n0.id, n0.level) : null;
    const badge0 = n0
      ? `<span style="padding:1px 7px;border-radius:999px;background:${rgbCss(c0.vivid)};color:#fff;border:1.5px solid ${c0.dark}">${escapeHtml(n0.letter)}</span>`
      : "?";
    const gModeLabel = gradThetaMode === "s1_opt" ? "max_θ(S¹)" : `θ=${Math.round(st.robot.theta_deg)}°`;
    if (selectedNodes.length === 1) {
      card.innerHTML = `<b>Centre: ${badge0}</b> <span class="mono muted">β=${betaEl.value} · ${escapeHtml(gModeLabel)}</span>`;
    } else {
      const n1 = sceneGraph.nodes.find((n) => n.id === selectedNodes[1]);
      const c1 = n1 ? stateColor(n1.id, n1.level) : null;
      const badge1 = n1
        ? `<span style="padding:1px 7px;border-radius:999px;background:${rgbCss(c1.vivid)};color:#fff;border:1.5px solid ${c1.dark}">${escapeHtml(n1.letter)}</span>`
        : "?";
      const pl = gradData && Array.isArray(gradData.planned_letters) && gradData.planned_letters.length > 2
        ? `${gradData.planned_letters.join(" → ")} (${gradData.planned_letters.length - 1} hop)`
        : (gradData?.gate_label || "");
      card.innerHTML = `<b>Transizione: ${badge0} → ${badge1}</b> <span class="mono muted">${escapeHtml(pl)}</span>`;
    }
  }

  function renderAll() {
    const st = store.getState();
    const showHopRobot = hopFrames.length > 0 && animIdx >= 0 && hopFrames[animIdx];
    const displayThetaDeg = showHopRobot ? radToDeg(hopFrames[animIdx].pose[2]) : st.robot.theta_deg;

    container.querySelector("#t2-theta-val").textContent = `${Math.round(st.robot.theta_deg)}°`;
    container.querySelector("#t2-beta-val").textContent = betaEl.value;
    coordsEl.textContent = showHopRobot
      ? `hop θ: ${Math.round(displayThetaDeg)}° | fase: ${hopFrames[animIdx].phase} | β: ${betaEl.value}`
      : `θ: ${Math.round(st.robot.theta_deg)}° | β: ${betaEl.value}`;

    const { w, h, dpr } = fitCanvas(mapCanvas);
    const ctx = mapCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#FCFDFE";
    ctx.fillRect(0, 0, w, h);

    const activeBounds = (lastSlice && lastSlice.bounds) || bounds;
    const vp = makeViewport(activeBounds, w, h, mapCamera);
    lastVp = vp;

    const curNode = selectedNodes[0] ?? -1;
    if (lyrPart.checked && lastSlice) {
      updatePartitionCache(partCache, lastSlice, curNode, selectedNodes);
      drawPartitionLayer(ctx, vp, lastSlice, partCache, curNode, selectedNodes);
    }

    // 1. Whole-state S^1-union projection underneath fixed-theta slice
    if (lyrS1.checked && gradData) {
      if (gradData.src_area && gradData.src_area.s1_b64) {
        drawAlphaMaskLayer(ctx, vp, gradData.src_area.s1_b64, gradData.src_area.nx, gradData.src_area.ny, gradData.src_area.bounds, [37, 99, 235], 0.20);
        drawSdfContour(ctx, vp, gradData.src_area.sdf_s1_b64, gradData.src_area.nx, gradData.src_area.ny, gradData.src_area.bounds, "#2563eb", 1.5, [4, 4]);
      }
      if (gradData.dst_area && gradData.dst_area.s1_b64) {
        drawAlphaMaskLayer(ctx, vp, gradData.dst_area.s1_b64, gradData.dst_area.nx, gradData.dst_area.ny, gradData.dst_area.bounds, [200, 16, 46], 0.18);
        drawSdfContour(ctx, vp, gradData.dst_area.sdf_s1_b64, gradData.dst_area.nx, gradData.dst_area.ny, gradData.dst_area.bounds, PALETTE.red, 1.4, [4, 4]);
      }
    }

    drawAxes(ctx, w, h, activeBounds, vp);

    if (lyrWalls.checked && wallsOverlay) {
      const focus = new Set();
      selectedNodes.forEach((sid) => {
        const nd = sceneGraph.nodes.find((n) => n.id === sid);
        if (nd && nd.visible) nd.visible.forEach((o) => focus.add(o));
      });
      drawWallsOverlay(ctx, vp, wallsOverlay, focus.size ? focus : null);
    }

    // 2. Highlighted fixed-theta slice + Φ=0 / Φβ=0 contours on top of S^1-union
    if (lyrBeta.checked && gradData) {
      if (gradData.src_area) {
        if (gradData.src_area.slice_b64) {
          drawAlphaMaskLayer(ctx, vp, gradData.src_area.slice_b64, gradData.src_area.nx, gradData.src_area.ny, gradData.src_area.bounds, [29, 78, 216], 0.24);
        }
        drawSdfContour(ctx, vp, gradData.src_area.sdf_slice_b64, gradData.src_area.nx, gradData.src_area.ny, gradData.src_area.bounds, "#1d4ed8", 2.3, []);
        drawSdfContour(ctx, vp, gradData.src_area.sdf_beta_b64, gradData.src_area.nx, gradData.src_area.ny, gradData.src_area.bounds, "#7c3aed", 1.7, [5, 4]);
      }
      if (gradData.dst_area) {
        if (gradData.dst_area.slice_b64) {
          drawAlphaMaskLayer(ctx, vp, gradData.dst_area.slice_b64, gradData.dst_area.nx, gradData.dst_area.ny, gradData.dst_area.bounds, [200, 16, 46], 0.22);
        }
        drawSdfContour(ctx, vp, gradData.dst_area.sdf_slice_b64, gradData.dst_area.nx, gradData.dst_area.ny, gradData.dst_area.bounds, PALETTE.red, 2.2, []);
        drawSdfContour(ctx, vp, gradData.dst_area.sdf_beta_b64, gradData.dst_area.nx, gradData.dst_area.ny, gradData.dst_area.bounds, PALETTE.nav, 1.6, [5, 4]);
      }
    }

    if (lyrGrad.checked && gradData) {
      drawGradientField(ctx, vp, gradData);
    }

    // 3. Hop trajectory, FOV cone & robot ONLY while/after executing a hop u -> v
    if (showHopRobot) {
      const end = Math.min(animIdx, hopFrames.length - 1);
      if (end >= 1) {
        ctx.save();
        ctx.lineCap = "round";
        for (let i = 1; i <= end; i++) {
          const p0 = hopFrames[i - 1].pose;
          const p1 = hopFrames[i].pose;
          const [x0, y0] = vp.toPx(p0[0], p0[1]);
          const [x1, y1] = vp.toPx(p1[0], p1[1]);
          const ph = hopFrames[i].phase;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.strokeStyle = ph === "settle" ? PALETTE.emerald : ph === "cross" ? PALETTE.red : PALETTE.blue;
          ctx.lineWidth = ph === "cross" ? 3.0 : ph === "settle" ? 2.6 : 2.2;
          ctx.stroke();
        }
        ctx.restore();
      }
      const robotDraw = {
        qx: hopFrames[end].pose[0],
        qy: hopFrames[end].pose[1],
        theta_deg: radToDeg(hopFrames[end].pose[2]),
      };
      if (lyrFov.checked) drawSensorCone(ctx, vp, robotDraw, st.cone);
      drawLandmarks(ctx, vp, st.landmarks);
      drawRobot(ctx, vp, robotDraw);
    } else {
      drawLandmarks(ctx, vp, st.landmarks);
    }

    let neighSet = null;
    if (selectedNodes.length === 1) {
      neighSet = new Set();
      (sceneGraph.edges || []).forEach((e) => {
        if (e.u === selectedNodes[0]) neighSet.add(e.v);
        else if (e.v === selectedNodes[0]) neighSet.add(e.u);
      });
    }
    lastGraphLayout = drawLayeredGraph(graphCanvas, sceneGraph, {
      currentNode: selectedNodes[0] ?? null,
      selectedNode: selectedNodes[0] ?? null,
      selectedNode2: selectedNodes[1] ?? null,
      selectedEdge: selectedNodes.length === 2 && (!gradData?.planned_path || gradData.planned_path.length === 2)
        ? [selectedNodes[0], selectedNodes[1]]
        : null,
      pathNodes: gradData?.planned_path || null,
      hoveredNode: hoveredGraphNode,
      neighborNodes: neighSet,
    });

    drawHopTelemetryChart(telCanvas, showHopRobot ? hopFrames : []);
    renderStatus();
    updateButtons();
  }

  renderAllRef = renderAll;

  function activeGradBounds() {
    if (mapCamera.zoom > 1.02 && lastVp && lastVp.visibleBounds) {
      return lastVp.visibleBounds;
    }
    return bounds;
  }

  const scheduleSlice = createSingleFlight(async () => {
    const st = store.getState();
    try {
      if (sliceAbort) sliceAbort.abort();
      sliceAbort = new AbortController();
      const res = await fetch("/api/lab/cone/slice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: sliceAbort.signal,
        body: JSON.stringify({
          landmarks: st.landmarks,
          cone: st.cone,
          theta_deg: Math.round(st.robot.theta_deg),
          nx: 150,
          ny: 150,
        }),
      });
      if (!res.ok) return;
      lastSlice = await res.json();
      renderAll();
    } catch (err) {
      if (err && err.name !== "AbortError") {
        // Ignore transient network errors while dragging sliders
      }
    }
  });

  const scheduleGradient = createSingleFlight(async () => {
    if (!selectedNodes.length) {
      gradData = null;
      lastGradNodesKey = "";
      pendingIncludeAreas = true;
      container.querySelector("#t2-gate-info").innerHTML = `<span class="muted">—</span>`;
      container.querySelector("#t2-meta").textContent = "—";
      renderAll();
      return;
    }
    const nodesKey = selectedNodes.join(",");
    const needAreas = pendingIncludeAreas || !gradData || !gradData.src_area || nodesKey !== lastGradNodesKey;
    pendingIncludeAreas = false;
    const st = store.getState();
    try {
      const res = await fetch("/api/lab/barriers/gradient", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          landmarks: st.landmarks,
          cone: st.cone,
          src_node: selectedNodes[0],
          dst_node: selectedNodes[1] ?? null,
          stage: stageMode,
          grad_theta_mode: gradThetaMode,
          theta_deg: st.robot.theta_deg,
          beta: parseFloat(betaEl.value),
          bounds: activeGradBounds(),
          grid_n: 34,
          include_areas: needAreas,
        }),
      });
      if (!res.ok) return;
      const nextGrad = await res.json();
      if (!needAreas && gradData && nodesKey === lastGradNodesKey) {
        nextGrad.src_area = gradData.src_area;
        nextGrad.dst_area = gradData.dst_area;
      }
      gradData = nextGrad;
      lastGradNodesKey = nodesKey;
      const sa = gradData.src_area;
      const da = gradData.dst_area;
      const areaLine = sa
        ? `<div><b>Src area:</b> <span class="mono">S¹=${sa.s1_area_m2 ?? "—"} m² · θ=${sa.slice_area_m2 ?? "—"} m²</span></div>`
        : "";
      const dstLine = da
        ? `<div><b>Dst area:</b> <span class="mono">S¹=${da.s1_area_m2 ?? "—"} m² · θ=${da.slice_area_m2 ?? "—"} m²</span></div>`
        : "";
      const routeLine = Array.isArray(gradData.planned_letters) && gradData.planned_letters.length > 2
        ? `<div><b>Percorso:</b> <span class="mono">${escapeHtml(gradData.planned_letters.join(" → "))} (${gradData.planned_letters.length - 1} hop)</span></div>`
        : "";
      container.querySelector("#t2-gate-info").innerHTML =
        `<div><b>Fase:</b> ${escapeHtml(gradData.stage)} · <span class="mono">${gradThetaMode === "s1_opt" ? "max_θ(S¹)" : "θ fisso"}</span></div>` +
        `<div><b>Gate:</b> <span class="mono">${escapeHtml(gradData.gate_label || "—")}</span> · <b>β:</b> <span class="mono">${betaEl.value}</span></div>` +
        routeLine + areaLine + dstLine;
      container.querySelector("#t2-meta").textContent =
        gradData.stage === "open_gate" ? `Gate: ${gradData.gate_label}` : `Centre Φβ=${betaEl.value}`;
      renderAll();
    } catch {
      // Ignore transient error
    }
  });

  function requestGradient(includeAreas = true) {
    if (includeAreas) pendingIncludeAreas = true;
    return scheduleGradient();
  }

  const zoomCtrl = bindMapZoomPan(mapCanvas, {
    getCamera: () => mapCamera,
    setCamera: (next) => { mapCamera = next; },
    getBaseBounds: () => (lastSlice && lastSlice.bounds) || bounds,
    onChange: () => renderAll(),
    onZoomSettled: () => requestGradient(false),
    controlsEl: mapZoomEl,
    leftDragPan: true,
  });

  async function fetchSceneAndSlice() {
    const st = store.getState();
    const sRes = await fetch("/api/lab/cone/scene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        landmarks: st.landmarks,
        cone: st.cone,
        qx: st.robot.qx,
        qy: st.robot.qy,
        theta_deg: st.robot.theta_deg,
      }),
    });
    if (sRes.ok) {
      const scn = await sRes.json();
      bounds = scn.bounds || bounds;
      sceneGraph = scn.graph || { nodes: [], edges: [] };
      wallsOverlay = scn.walls_overlay || null;
      container.querySelector("#t2-graph-meta").textContent = `${sceneGraph.nodes.length}N / ${sceneGraph.edges.length}E`;
      if (!selectedNodes.length && sceneGraph.nodes.length >= 2) {
        const edge = sceneGraph.edges.find((e) => e.category === "relation") || sceneGraph.edges[0];
        if (edge) selectedNodes = [edge.u, edge.v];
        else selectedNodes = [sceneGraph.nodes[0].id];
      }
    }
    await scheduleSlice();
    await requestGradient(true);
  }

  function selectNode(nid) {
    if (nid === null || nid === undefined || nid < 0) return;
    clearHopDisplay();
    if (selectedNodes.length === 0) selectedNodes = [nid];
    else if (selectedNodes.length === 1) selectedNodes = selectedNodes[0] === nid ? [] : [selectedNodes[0], nid];
    else selectedNodes = [nid];
    mapTitleEl.textContent = selectedNodes.length === 2
      ? "Open the Gate u → v — Pronto per test singolo hop"
      : "Barriere Φβ & Campo ∇Φ — Clicca 1 o 2 stati";
    requestGradient(true);
  }

  async function runHop() {
    if (selectedNodes.length !== 2) return;
    clearHopDisplay();
    btnRun.disabled = true;
    btnRun.textContent = "⏳ Esecuzione…";
    const st = store.getState();
    try {
      const res = await fetch("/api/lab/control/test_hop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          landmarks: st.landmarks,
          cone: st.cone,
          src_node: selectedNodes[0],
          dst_node: selectedNodes[1],
          controller: ctrlEl.value,
          kinematics: kinEl.value,
          theta_deg: st.robot.theta_deg,
          beta: parseFloat(betaEl.value),
          center_at_goal: true,
        }),
      });
      if (!res.ok) return;
      hopResult = await res.json();
      hopFrames = hopResult.frames || [];
      const hasSettle = hopFrames.some((f) => f.phase === "settle");
      container.querySelector("#t2-tel-meta").textContent = `${hopResult.steps} step${hasSettle ? " (+settle)" : ""}`;
      const okBadge = hopResult.reached_target
        ? `<span class="badge badge-emerald">RAGGIUNTO</span>`
        : `<span class="badge badge-crimson">${hopResult.stalled ? "STALLO" : "FALLITO"}</span>`;
      const visitedTxt = Array.isArray(hopResult.visited_letters) && hopResult.visited_letters.length > 2
        ? `<div class="mono">rotta=${escapeHtml(hopResult.visited_letters.join(" → "))} (${hopResult.hops_executed ?? "?"} hop)</div>`
        : "";
      container.querySelector("#t2-hop-stats").innerHTML =
        `<div>${okBadge} <b>${escapeHtml(hopResult.src_letter)} → ${escapeHtml(hopResult.dst_letter)}</b></div>` +
        visitedTxt +
        `<div class="mono">step=${hopResult.steps} · col=${hopResult.collisions} · d_min=${hopResult.min_clearance ?? "—"} m</div>` +
        `<div class="mono muted">${escapeHtml(hopResult.controller)} / ${escapeHtml(hopResult.kinematics)}</div>`;

      if (!hopFrames.length) {
        renderAll();
        return;
      }

      animIdx = 0;
      lastAnimThetaDeg = radToDeg(hopFrames[0].pose[2]);
      renderAll();

      animTimer = setInterval(() => {
        if (animIdx >= hopFrames.length - 1) {
          stopAnim();
          const finalTh = Math.round(radToDeg(hopFrames[hopFrames.length - 1].pose[2]));
          const stNow = store.getState();
          store.update({ robot: { ...stNow.robot, theta_deg: finalTh } });
          thetaEl.value = String(finalTh);
          scheduleSlice();
          requestGradient(true);
          renderAll();
          return;
        }
        animIdx += 1;
        const curTh = radToDeg(hopFrames[animIdx].pose[2]);
        if (lastAnimThetaDeg === null || Math.abs(curTh - lastAnimThetaDeg) >= 10) {
          lastAnimThetaDeg = curTh;
          const stNow = store.getState();
          store.update({ robot: { ...stNow.robot, theta_deg: Math.round(curTh) } });
          thetaEl.value = String(Math.round(curTh));
          scheduleSlice();
          requestGradient(true);
        }
        renderAll();
      }, 30);
    } finally {
      btnRun.disabled = selectedNodes.length !== 2;
      updateButtons();
    }
  }

  // Bind controls
  selPreset.addEventListener("change", () => {
    const p = presets.find((x) => x.name === selPreset.value);
    if (!p) return;
    clearHopDisplay();
    selectedNodes = [];
    const sp = p.start_pose || [0, -1.8, 1.5708];
    const thDeg = Math.round(((sp[2] ?? 1.5708) * 180) / Math.PI);
    store.update({
      preset: p.name,
      landmarks: Object.fromEntries(Object.entries(p.world).map(([k, v]) => [k, [v[0], v[1]]])),
      cone: { r_min: p.sensor.r_min, r_max: p.sensor.r_max, alpha_deg: p.sensor.alpha_deg },
      robot: { qx: sp[0], qy: sp[1], theta_deg: thDeg },
    });
    thetaEl.value = String(thDeg);
    zoomCtrl.reset();
    fetchSceneAndSlice();
  });

  // Live single-flight slider updates on `input` (no queued backlog!)
  thetaEl.addEventListener("input", () => {
    const nextTh = parseFloat(thetaEl.value);
    const st = store.getState();
    store.update({ robot: { ...st.robot, theta_deg: nextTh } });
    renderAll();
    scheduleSlice();
    requestGradient(true);
  });

  betaEl.addEventListener("input", () => {
    container.querySelector("#t2-beta-val").textContent = betaEl.value;
    requestGradient(true);
  });

  container.querySelectorAll("#t2-stage-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#t2-stage-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      stageMode = btn.dataset.stage;
      requestGradient(true);
    });
  });

  container.querySelectorAll("#t2-gtheta-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#t2-gtheta-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      gradThetaMode = btn.dataset.gtheta;
      requestGradient(true);
    });
  });

  btnRun.addEventListener("click", runHop);
  btnInv.addEventListener("click", () => {
    if (selectedNodes.length === 2) {
      selectedNodes = [selectedNodes[1], selectedNodes[0]];
      clearHopDisplay();
      requestGradient(true);
    }
  });
  btnClear.addEventListener("click", () => {
    selectedNodes = [];
    gradData = null;
    clearHopDisplay();
    container.querySelector("#t2-hop-stats").innerHTML = `<span class="muted">Nessun hop eseguito.</span>`;
    container.querySelector("#t2-gate-info").innerHTML = `<span class="muted">—</span>`;
    container.querySelector("#t2-meta").textContent = "—";
    mapTitleEl.textContent = "Barriere Φβ & Campo ∇Φ — Clicca 1 o 2 stati";
    renderAll();
  });

  [lyrS1, lyrPart, lyrBeta, lyrGrad, lyrWalls, lyrFov].forEach((el) => el.addEventListener("change", renderAll));

  mapCanvas.addEventListener("click", (e) => {
    if (!lastVp || e.button !== 0 || zoomCtrl.isSpaceDown() || zoomCtrl.isPanning() || zoomCtrl.isPanMode() || zoomCtrl.wasRecentPan()) return;
    const rect = mapCanvas.getBoundingClientRect();
    const [wx, wy] = lastVp.toWorld(e.clientX - rect.left, e.clientY - rect.top);
    const nid = pickStateAtWorld(wx, wy, lastSlice, partCache.gridU16, "lock_theta", [], store.getState().robot);
    if (nid !== null) selectNode(nid);
  });

  graphCanvas.addEventListener("pointermove", (e) => {
    const rect = graphCanvas.getBoundingClientRect();
    const nid = hitTestGraphNode(lastGraphLayout, e.clientX - rect.left, e.clientY - rect.top);
    graphCanvas.style.cursor = nid !== null ? "pointer" : "default";
    if (nid !== hoveredGraphNode) {
      hoveredGraphNode = nid;
      renderAll();
    }
  });
  graphCanvas.addEventListener("click", (e) => {
    const rect = graphCanvas.getBoundingClientRect();
    const nid = hitTestGraphNode(lastGraphLayout, e.clientX - rect.left, e.clientY - rect.top);
    if (nid !== null) selectNode(nid);
  });

  try {
    const res = await fetch("/api/lab/scenarios");
    const data = await res.json();
    presets = data.scenarios || [];
    selPreset.innerHTML = presets.map((p) => `<option value="${escapeHtml(p.name)}">${escapeHtml(p.label)} (n=${p.n_objects})</option>`).join("");
    selPreset.value = store.getState().preset || "2obj";
    thetaEl.value = String(Math.round(store.getState().robot.theta_deg));
  } catch {
    // Fallback
  }
  await fetchSceneAndSlice();
}
