/* Semantic States v3.1 — Interactive Control Panel (Live + Replay + Complete Graph Lab) */
import {
  DEFAULT_EMPTY_COLOR,
  DEFAULT_PALETTE,
  DEFAULT_STATE_PALETTE,
  applyPaletteConfig,
  loadUiConfig,
} from "./js/config_palette.js";
import { createChartsModal } from "./js/charts_modal.js";
import { createBatchModal } from "./js/batch_modal.js";

(() => {
  "use strict";

  const PALETTE = { ...DEFAULT_PALETTE };

  const SPEED_STEPS = [0.5, 1, 2, 6, 15, 35, 0];
  const SPEED_LABELS = ["0.5x", "1x", "2x", "6x", "15x", "35x", "Max"];

  let SB_EMPTY_COLOR = { ...DEFAULT_EMPTY_COLOR };
  let SB_STATE_PALETTE = [...DEFAULT_STATE_PALETTE];
  function sbStateColor(nid, level = 1) {
    if (level === 0) return SB_EMPTY_COLOR;
    const idx = Math.abs((Number(nid) || 0) - 1) % SB_STATE_PALETTE.length;
    return SB_STATE_PALETTE[idx];
  }
  function sbStateRgb(nid, level = 1) {
    return sbStateColor(nid, level).soft;
  }
  function sbRgbCss(rgb, a = 1) {
    return a >= 0.999 ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
  }
  function decodeU16B64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Uint16Array(bytes.buffer);
  }

  // ------------------------------------------------------------------ global state
  const state = {
    activeView: "explore",
    exploreMode: "live", // "live" | "replay"
    replay: {
      runs: [],
      runId: null,
      manifest: null,
      subtaskId: null,
      subtaskData: null,
      events: [],
      frameIndices: [],
      cursor: 0,
      playTimer: null,
    },
    ws: null,
    runId: 0,
    status: "idle",
    mode: "explore",
    paused: false,
    world: null,
    pose: null,
    currentNode: null,
    currentLetter: "",
    visible: [],
    step: 0,
    collisions: 0,
    potential: null,
    minClearance: null,
    phase: "idle",
    poseSource: "odom",
    geometrySource: "egocentric_image",
    odomProfile: "zero",
    odomPose: null,
    odomTrajectory: [],
    driftM: null,
    driftRad: null,
    maxDriftM: null,
    semanticWallErrM: null,
    empiricalWalls: {},
    rangeScan: null,
    visualObs: null,
    graph: { nodes: [], edges: [] },
    nodeMeta: {},
    edgeCrossings: {},
    trajectory: [],
    reasoningLog: [],
    frontierCandidates: [],
    plannedPath: [],
    gtComparison: null,
    dijkstraCosts: {},
    edgeWeights: {},
    activeNavEdge: null,
    controllerPhase: "",
    potentialHistory: [],
    gradData: null,
    gradStage: "auto",
    wallsOverlay: null,
    runHistory: [],
    lastRecordedRunId: -1,

    hoveredNode: null,
    hoveredEdge: null,
    selectedNode: null,
    selectedEdge: null,
    crossingIdx: 0,
    showAllRays: false,

    areaData: null,
    areaCanvasSlice: null,
    areaCanvasS1: null,
    areaMode: "both",
    thetaDeg: 0,
    thetaTimer: null,
    edgeWallData: null,

    cam: { cx: 0, cy: 0, scale: 52, userMoved: false },
    drag: { active: false, startX: 0, startY: 0, origCx: 0, origCy: 0, moved: false },
    graphLayout: { nodes: new Map(), edges: [] },
    mapNodesPos: new Map(),

    // Sandbox (Tab 2)
    sb: {
      initialized: false,
      lockMode: "lock_theta", // "lock_theta" | "lock_pos"
      data: null,
      areaCanvas: null,
      partitionCanvas: null,
      partitionBorderSegs: null,
      partitionBorderKey: "",
      partitionGridU16: null,
      partitionCacheSig: "",
      gradData: null,
      lastGradKey: "",
      wallsOverlay: null,
      selectedNodes: [], // [], [u], or [u, v]
      graphLayout: { nodes: new Map(), edges: [] },
      cam: { cx: 0, cy: 0, scale: 50 },
      dragging: false,
      dragDownX: 0,
      dragDownY: 0,
      dragMoved: false,
      fibreDragging: false,
      spinTimer: null,
      animTimer: null,
      animTrail: [],
      animActive: false,
      busy: false,
      flashTimer: null,
      lastCrossWall: null,
      pendingMove: null,
    },
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    backend: $("cfg-backend"), nobj: $("cfg-nobj"), layout: $("cfg-layout"), seed: $("cfg-seed"),
    explorer: $("cfg-explorer"),
    controller: $("cfg-controller"), kinematics: $("cfg-kinematics"), occ3d: $("cfg-occ3d"),
    poseSource: $("cfg-pose-source"), geomSource: $("cfg-geom-source"), kMax: $("cfg-k-max"),
    noiseProfile: $("cfg-noise-profile"), filterMode: $("cfg-filter-mode"),
    speed: $("cfg-speed"), speedLabel: $("speed-label"),
    btnStart: $("btn-start"), btnPause: $("btn-pause"), btnStep1: $("btn-step1"),
    btnStep10: $("btn-step10"), btnStop: $("btn-stop"), btnExport: $("btn-export"),
    btnResetView: $("btn-reset-view"), wsBadge: $("ws-badge"),
    btnOpenCharts: $("btn-open-charts"), btnOpenBatch: $("btn-open-batch"), btnLoadTab2: $("btn-load-tab2"),
    stagingBar: $("staging-bar"), stagingSuffix: $("staging-suffix"),
    btnSaveStaged: $("btn-save-staged"), btnDiscardStaged: $("btn-discard-staged"),
    tooltip: $("map-tooltip"), coords: $("cursor-coords"), banner: $("sim-status-banner"),
    nodeActionPill: $("node-action-pill"), napLabel: $("nap-label"), napDesc: $("nap-desc"),
    napBtnNav: $("nap-btn-nav"), napBtnTab2: $("nap-btn-tab2"), napBtnClose: $("nap-btn-close"),
    phaseBadge: $("phase-badge"), phaseText: $("phase-text"), logBox: $("reasoning-log"),
    potChart: $("pot-chart"),
    inspBody: $("inspector-body"), cmpTbody: $("cmp-tbody"), cmpCount: $("cmp-count"),
    btnClearCmp: $("btn-clear-cmp"),
    mNodes: $("m-nodes"), mVis: $("m-vis"), mRel: $("m-rel"), mF1: $("m-f1"), mWcov: $("m-wcov"),
    mCol: $("m-col"), mStep: $("m-step"), mPot: $("m-pot"), mClr: $("m-clr"),
    mWallErr: $("m-wall-err"),
    lyrGraph: $("lyr-graph"), lyrTraj: $("lyr-traj"), lyrFov: $("lyr-fov"), lyrCamera: $("lyr-camera"),
    lyrEmpWalls: $("lyr-emp-walls"), lyrLidar: $("lyr-lidar"),
    lyrFrontiers: $("lyr-frontiers"), lyrWalls: $("lyr-walls"),
    lyrGrad: $("lyr-grad"), lyrGtGhost: $("lyr-gt-ghost"), lyrFpHighlight: $("lyr-fp-highlight"), graphFpBadge: $("graph-fp-badge"),
    // Sandbox
    sbSourceSeg: $("sb-source-seg"), sbProcControls: $("sb-proc-controls"), sbReplayControls: $("sb-replay-controls"),
    sbReplaySelect: $("sb-replay-select"), sbReplayRefresh: $("sb-replay-refresh"), sbReplayLoad: $("sb-replay-load"),
    sbSourceBadge: $("sb-source-badge"), sbCompareGtWrap: $("sb-compare-gt-wrap"), sbCompareGt: $("sb-compare-gt"),
    sbBackend: $("sb-backend"), sbNobj: $("sb-nobj"), sbLayout: $("sb-layout"), sbSeed: $("sb-seed"),
    sbOcc3d: $("sb-occ3d"),
    sbReset: $("sb-reset"), sbRotCtrls: $("sb-rot-ctrls"), sbTransCtrls: $("sb-trans-ctrls"),
    sbThetaSlider: $("sb-theta-slider"), sbThetaLbl: $("sb-theta-lbl"), sbSpin: $("sb-spin"),
    sbMapTitle: $("sb-map-title"), sbFibreTip: $("sb-fibre-tip"),
    sbGradBar: $("sb-grad-bar"), sbGradHint: $("sb-grad-hint"), sbGradActive: $("sb-grad-active"),
    sbGradLabel: $("sb-grad-label"), sbGradInfo: $("sb-grad-info"), sbTransCtrlsBar: $("sb-trans-ctrls-bar"),
    sbBtnInvert: $("sb-btn-invert"), sbCtrlSelect: $("sb-ctrl-select"), sbKinSelect: $("sb-kin-select"),
    sbBtnRunTrans: $("sb-btn-run-trans"), sbBtnClearSel: $("sb-btn-clear-sel"),
    sbLyrArea: $("sb-lyr-area"), sbLyrBeta: $("sb-lyr-beta"), sbLyrWalls: $("sb-lyr-walls"),
    sbLyrGrad: $("sb-lyr-grad"), sbLyrFov: $("sb-lyr-fov"),
    sbFlash: $("sb-flash"), sbCoords: $("sb-coords"), sbStateCard: $("sb-state-card"),
    sbProxList: $("sb-prox-list"), sbEvtList: $("sb-evt-list"),
    // Replay controls (Tab 1)
    liveControlsGroup: $("live-controls-group"), liveActionsGroup: $("live-actions-group"),
    replayControlsGroup: $("replay-controls-group"),
    rpRunSelect: $("rp-run-select"), rpBtnRefresh: $("rp-btn-refresh"),
    rpBtnRename: $("rp-btn-rename"), rpBtnDelete: $("rp-btn-delete"), rpSubtaskSelect: $("rp-subtask-select"),
    rpBtnReset: $("rp-btn-reset"), rpBtnBack10: $("rp-btn-back10"), rpBtnBack1: $("rp-btn-back1"),
    rpBtnPlay: $("rp-btn-play"), rpBtnFwd1: $("rp-btn-fwd1"), rpBtnFwd10: $("rp-btn-fwd10"),
    rpScrubber: $("rp-scrubber"), rpFrameLbl: $("rp-frame-lbl"),
  };

  const worldCanvas = $("world-canvas");
  const graphCanvas = $("graph-canvas");
  const sbCanvas = $("sandbox-canvas");
  const sbFibreCanvas = $("sb-fibre-canvas");
  const sbGraphCanvas = $("sb-graph-canvas");

  const wCtx = worldCanvas.getContext("2d");
  const gCtx = graphCanvas.getContext("2d");
  const sbCtx = sbCanvas.getContext("2d");
  const sfCtx = sbFibreCanvas.getContext("2d");
  const sgCtx = sbGraphCanvas.getContext("2d");

  // ------------------------------------------------------------------ shared helpers
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
  const radToDeg = (r) => (r * 180) / Math.PI;
  const edgeKey = (u, v) => (u < v ? `${u}-${v}` : `${v}-${u}`);
  const escapeHtml = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const nodeById = (id, graphObj = state.graph) => graphObj.nodes.find((n) => n.id === id) || null;

  function formatRelations(view, compact = null) {
    if (!view || !view.relations || !view.relations.length) return "nessuna";
    const useCompact = compact !== null ? compact : view.relations.length > 3;
    return view.relations
      .map((r) => {
        const a = (r[1] || "").replace("OBJ_", "");
        const b = (r[2] || "").replace("OBJ_", "");
        if (r[0] === "left_of") {
          return useCompact ? `${a} a sin. di ${b} (${a}<L ${b})` : `${a} è a sinistra di ${b} (${a}<L ${b})`;
        }
        return useCompact ? `${a} davanti a ${b} (${a}<F ${b})` : `${a} è davanti a ${b} (${a}<F ${b})`;
      })
      .join(", ");
  }
  function formatWall(w) {
    if (!w) return "";
    const kind = w[0] || "";
    const a = (w[1] || "").replace("OBJ_", "");
    const b = (w[2] || "").replace("OBJ_", "");
    if (kind === "left_of") return `sinistra/destra ${a}–${b} (h_L)`;
    if (kind === "in_front_of") return `davanti/dietro ${a}–${b} (h_F)`;
    if (kind === "visibility") return `visibilità ${a} (g)`;
    if (kind === "rmax") return `distanza max ${a} (g_max)`;
    if (kind === "rmin") return `distanza min ${a} (g_min)`;
    if (kind === "cone_plus") return `bordo sin. cono ${a} (g_+)`;
    if (kind === "cone_minus") return `bordo des. cono ${a} (g_-)`;
    return b ? `${kind}(${a},${b})` : `${kind}(${a})`;
  }
  function fitCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(10, Math.floor(rect.width * dpr));
    const h = Math.max(10, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w: Math.max(10, rect.width), h: Math.max(10, rect.height), dpr };
  }
  function worldToScreenCam(cam, wx, wy, w, h) {
    return [w / 2 + (wx - cam.cx) * cam.scale, h / 2 - (wy - cam.cy) * cam.scale];
  }
  function screenToWorldCam(cam, sx, sy, w, h) {
    return [cam.cx + (sx - w / 2) / cam.scale, cam.cy - (sy - h / 2) / cam.scale];
  }
  function autoFitCam(cam, world, canvas) {
    const b = world && world.room_bounds;
    if (!b) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const spanX = Math.max(4, b.max_x - b.min_x + 1.0);
    const spanY = Math.max(4, b.max_y - b.min_y + 1.0);
    cam.cx = 0.5 * (b.min_x + b.max_x);
    cam.cy = 0.5 * (b.min_y + b.max_y);
    cam.scale = Math.min(rect.width / spanX, rect.height / spanY) * 0.92;
  }
  function distToSegment(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const l2 = dx * dx + dy * dy;
    if (l2 < 1e-6) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }
  function setTab(name) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  }
  async function apiFetch(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || res.statusText || "Errore richiesta");
    }
    return res.json();
  }
  async function apiPost(path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      alert(err.detail || "Errore richiesta");
      return null;
    }
    return res.json();
  }

  function decodeMaskToCanvas(b64, nx, ny, colorRgb, maxAlpha) {
    if (!b64) return null;
    const raw = atob(b64);
    const off = document.createElement("canvas");
    off.width = nx; off.height = ny;
    const ctx = off.getContext("2d");
    const img = ctx.createImageData(nx, ny);
    const data = img.data;
    for (let iy = 0; iy < ny; iy++) {
      const dstRow = ny - 1 - iy;
      for (let ix = 0; ix < nx; ix++) {
        const val = raw.charCodeAt(iy * nx + ix);
        if (val === 0) continue;
        const p = (dstRow * nx + ix) * 4;
        data[p] = colorRgb[0];
        data[p + 1] = colorRgb[1];
        data[p + 2] = colorRgb[2];
        data[p + 3] = Math.round((val / 255) * maxAlpha);
      }
    }
    ctx.putImageData(img, 0, 0);
    return off;
  }

  // Smooth vector Marching-Squares iso-contour directly on continuous uint8 SDF (level=128 == 0.0m)
  function drawSdfContour(ctx, cam, w, h, b64, nx, ny, bounds, color, lineWidth = 2.0, dash = []) {
    if (!b64 || !bounds) return;
    const raw = atob(b64);
    const val = (ix, iy) => raw.charCodeAt(iy * nx + ix) - 128.0;
    const dx = (bounds.max_x - bounds.min_x) / Math.max(nx - 1, 1);
    const dy = (bounds.max_y - bounds.min_y) / Math.max(ny - 1, 1);
    const interp = (v1, v2) => {
      const d = v2 - v1;
      return Math.abs(d) < 1e-6 ? 0.5 : Math.max(0, Math.min(1, -v1 / d));
    };

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let iy = 0; iy < ny - 1; iy++) {
      const y0 = bounds.min_y + iy * dy;
      const y1 = y0 + dy;
      for (let ix = 0; ix < nx - 1; ix++) {
        const v00 = val(ix, iy);
        const v10 = val(ix + 1, iy);
        const v11 = val(ix + 1, iy + 1);
        const v01 = val(ix, iy + 1);
        let code = 0;
        if (v00 >= 0) code |= 1;
        if (v10 >= 0) code |= 2;
        if (v11 >= 0) code |= 4;
        if (v01 >= 0) code |= 8;
        if (code === 0 || code === 15) continue;

        const x0 = bounds.min_x + ix * dx;
        const x1 = x0 + dx;
        const pts = [];
        // edges: bottom(00-10), right(10-11), top(01-11), left(00-01)
        if ((code & 1) !== ((code >> 1) & 1)) pts.push([x0 + interp(v00, v10) * dx, y0]);
        if (((code >> 1) & 1) !== ((code >> 2) & 1)) pts.push([x1, y0 + interp(v10, v11) * dy]);
        if (((code >> 3) & 1) !== ((code >> 2) & 1)) pts.push([x0 + interp(v01, v11) * dx, y1]);
        if ((code & 1) !== ((code >> 3) & 1)) pts.push([x0, y0 + interp(v00, v01) * dy]);
        if (pts.length === 2) {
          const [ax, ay] = worldToScreenCam(cam, pts[0][0], pts[0][1], w, h);
          const [bx, by] = worldToScreenCam(cam, pts[1][0], pts[1][1], w, h);
          ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
        } else if (pts.length === 4) {
          const pairs = (code === 5) ? [[0,3],[1,2]] : [[0,1],[2,3]];
          pairs.forEach(([i, j]) => {
            const [ax, ay] = worldToScreenCam(cam, pts[i][0], pts[i][1], w, h);
            const [bx, by] = worldToScreenCam(cam, pts[j][0], pts[j][1], w, h);
            ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
          });
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawPillLabel(ctx, text, x, y, fgColor, borderColor, placedBoxes) {
    ctx.save();
    ctx.font = "600 9.5px ui-monospace, monospace";
    const tw = ctx.measureText(text).width;
    const bx = x - 3, by = y - 10, bw = tw + 6, bh = 13;
    const pad = 3;
    for (let i = 0; i < placedBoxes.length; i++) {
      const o = placedBoxes[i];
      if (bx - pad < o[0] + o[2] && bx + bw + pad > o[0] && by - pad < o[1] + o[3] && by + bh + pad > o[1]) {
        ctx.restore();
        return;
      }
    }
    placedBoxes.push([bx, by, bw, bh]);
    ctx.fillStyle = "rgba(255,255,255,0.88)";
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 3);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = fgColor;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function drawAllWallsOverlay(ctx, cam, w, h, overlay, focusObjs = null) {
    if (!overlay) return;
    const hasFocus = focusObjs && focusObjs.size > 0;
    const circles = overlay.circles || [];
    const lines = overlay.lines || [];

    const isCircleFocused = (c) => {
      if (!hasFocus) return true;
      const objs = c.objects || [];
      return objs.some((oid) => focusObjs.has(oid));
    };
    const isLineFocused = (ln) => {
      if (!hasFocus) return true;
      const objs = ln.objects || [];
      if (objs.length < 2) return true;
      if (focusObjs.size >= 2) return focusObjs.has(objs[0]) && focusObjs.has(objs[1]);
      return focusObjs.has(objs[0]) || focusObjs.has(objs[1]);
    };

    const drawCircle = (c, focused) => {
      const [cx, cy] = worldToScreenCam(cam, c.center[0], c.center[1], w, h);
      ctx.beginPath();
      ctx.arc(cx, cy, c.radius * cam.scale, 0, Math.PI * 2);
      if (!focused) {
        ctx.strokeStyle = "rgba(46,102,178,.13)";
        ctx.lineWidth = 0.85;
      } else {
        ctx.strokeStyle = c.dashed ? "rgba(46,102,178,.55)" : "rgba(46,102,178,.72)";
        ctx.lineWidth = c.dashed ? 1.3 : 1.6;
      }
      ctx.setLineDash(c.dashed ? [5, 4] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    const drawLine = (ln, focused) => {
      const [x1, y1] = worldToScreenCam(cam, ln.p1[0], ln.p1[1], w, h);
      const [x2, y2] = worldToScreenCam(cam, ln.p2[0], ln.p2[1], w, h);
      ctx.beginPath();
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      if (!focused) {
        ctx.strokeStyle = "rgba(200,16,46,.13)";
        ctx.lineWidth = 0.85;
      } else {
        ctx.strokeStyle = ln.dashed ? "rgba(200,16,46,.62)" : "rgba(200,16,46,.72)";
        ctx.lineWidth = 1.6;
      }
      ctx.setLineDash(ln.dashed ? [6, 5] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    ctx.save();
    // Pass 1: dimmed background walls (no labels)
    circles.forEach((c) => { if (!isCircleFocused(c)) drawCircle(c, false); });
    lines.forEach((ln) => { if (!isLineFocused(ln)) drawLine(ln, false); });

    // Pass 2: focused walls on top
    const focCircles = circles.filter(isCircleFocused);
    const focLines = lines.filter(isLineFocused);
    focCircles.forEach((c) => drawCircle(c, true));
    focLines.forEach((ln) => drawLine(ln, true));

    // Pass 3: crisp collision-free pill labels for focused walls only
    const placedBoxes = [];
    const showMinLabel = hasFocus || circles.length <= 6;
    focCircles.forEach((c) => {
      if (c.kind === "rmin" && !showMinLabel) return;
      const [cx, cy] = worldToScreenCam(cam, c.center[0], c.center[1], w, h);
      const ang = c.label_angle !== undefined ? c.label_angle : 0.78;
      const lx = cx + c.radius * cam.scale * Math.cos(ang);
      const ly = cy - c.radius * cam.scale * Math.sin(ang);
      drawPillLabel(ctx, c.label, lx, ly, "#1d4ed8", "rgba(46,102,178,.45)", placedBoxes);
    });
    focLines.forEach((ln) => {
      const lp = ln.label_pos || ln.midpoint;
      const [mx, my] = worldToScreenCam(cam, lp[0], lp[1], w, h);
      drawPillLabel(ctx, ln.label, mx + 4, my - 4, PALETTE.red, "rgba(200,16,46,.45)", placedBoxes);
    });

    (overlay.cone_rays || []).forEach((r) => {
      const [ox, oy] = worldToScreenCam(cam, r.origin[0], r.origin[1], w, h);
      const [ex, ey] = worldToScreenCam(cam, r.end[0], r.end[1], w, h);
      ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey);
      ctx.strokeStyle = "rgba(46,102,178,.85)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      drawPillLabel(ctx, r.label, (ox + ex) * 0.5 + 4, (oy + ey) * 0.5 - 3, "#1d4ed8", "rgba(46,102,178,.55)", placedBoxes);
    });
    ctx.restore();
  }

  function drawGradientField(ctx, cam, w, h, gradData) {
    if (!gradData || !gradData.arrows || !gradData.arrows.length) return;
    const isGate = gradData.stage === "open_gate";
    const mainColor = isGate ? PALETTE.red : PALETTE.blue;
    const gN = gradData.grid_n || 31;
    const bSpan = gradData.bounds ? (gradData.bounds.max_x - gradData.bounds.min_x) : 12.0;
    const cellPx = (bSpan / Math.max(gN - 1, 1)) * cam.scale;
    const maxLenPx = Math.max(9, cellPx * 0.78);
    ctx.save();
    gradData.arrows.forEach((a) => {
      const mag = Math.hypot(a.gx, a.gy);
      if (mag < 1e-4) return;
      const lenPx = Math.min(maxLenPx, Math.max(7, mag * 13));
      const ux = a.gx / mag, uy = -a.gy / mag; // canvas Y-down
      const [sx, sy] = worldToScreenCam(cam, a.x, a.y, w, h);
      const ex = sx + ux * lenPx, ey = sy + uy * lenPx;
      ctx.strokeStyle = a.inside ? mainColor : (isGate ? "rgba(200,16,46,.45)" : "rgba(46,102,178,.45)");
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = a.inside ? 1.8 : 1.15;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
      // Arrowhead
      const ang = Math.atan2(ey - sy, ex - sx);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 4.2 * Math.cos(ang - 0.55), ey - 4.2 * Math.sin(ang - 0.55));
      ctx.lineTo(ex - 4.2 * Math.cos(ang + 0.55), ey - 4.2 * Math.sin(ang + 0.55));
      ctx.closePath(); ctx.fill();
    });
    // Mark pre_pose / face_pose / post_pose if open_gate
    [["pre", gradData.pre_pose, "#475569"], ["F_uv", gradData.face_pose, PALETTE.red], ["post", gradData.post_pose, "#0f766e"]].forEach(([lbl, p, col]) => {
      if (!p) return;
      const [px, py] = worldToScreenCam(cam, p[0], p[1], w, h);
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.font = "bold 9.5px sans-serif"; ctx.fillText(lbl, px + 6, py - 4);
    });
    // Floating label pill inside top-right corner below status
    ctx.fillStyle = isGate ? "rgba(200,16,46,.9)" : "rgba(46,102,178,.9)";
    const txt = gradData.gate_label || (isGate ? "Apri porta F_uv" : "Centra Φ_u");
    ctx.font = "bold 10.5px sans-serif";
    const tw = ctx.measureText(txt).width;
    ctx.fillRect(w - tw - 22, 34, tw + 14, 20);
    ctx.fillStyle = "#fff";
    ctx.fillText(txt, w - tw - 15, 48);
    ctx.restore();
  }

  function drawPotentialChart() {
    const cv = el.potChart; if (!cv) return;
    const { w, h, dpr } = fitCanvas(cv);
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#fbfdff"; ctx.fillRect(0, 0, w, h);
    const hist = state.potentialHistory || [];
    if (hist.length < 2) {
      ctx.fillStyle = "#94a3b8"; ctx.font = "10px sans-serif";
      ctx.fillText("Φ(t) disponibile durante la navigazione (grigio=Centra, rosso=Apri porta)", 8, h / 2 + 3);
      return;
    }
    let minV = Infinity, maxV = -Infinity;
    hist.forEach((p) => { if (p.potential < minV) minV = p.potential; if (p.potential > maxV) maxV = p.potential; });
    if (maxV - minV < 0.05) { maxV += 0.1; minV -= 0.1; }
    const padX = 6, padY = 8;
    const sx = (i) => padX + (i / (hist.length - 1)) * (w - 2 * padX);
    const sy = (v) => h - padY - ((v - minV) / (maxV - minV)) * (h - 2 * padY);
    // Zero line
    if (minV < 0 && maxV > 0) {
      const y0 = sy(0);
      ctx.strokeStyle = "#cbd5e1"; ctx.setLineDash([3,3]);
      ctx.beginPath(); ctx.moveTo(padX, y0); ctx.lineTo(w - padX, y0); ctx.stroke(); ctx.setLineDash([]);
    }
    for (let i = 1; i < hist.length; i++) {
      ctx.strokeStyle = hist[i].phase === "cross" ? PALETTE.red : "#64748b";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(sx(i - 1), sy(hist[i - 1].potential));
      ctx.lineTo(sx(i), sy(hist[i].potential));
      ctx.stroke();
      if (hist[i].node !== hist[i - 1].node) {
        ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([2,2]); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(sx(i), 2); ctx.lineTo(sx(i), h - 2); ctx.stroke(); ctx.setLineDash([]);
      }
    }
    ctx.fillStyle = "#475569"; ctx.font = "9px monospace";
    ctx.fillText(`Φ(t) [${minV.toFixed(2)}, ${maxV.toFixed(2)}]`, 6, 10);
  }

  function drawRoomBase(ctx, cam, world, w, h) {
    ctx.fillStyle = "#fcfdff";
    ctx.fillRect(0, 0, w, h);
    const [xMin, yMax] = screenToWorldCam(cam, 0, 0, w, h);
    const [xMax, yMin] = screenToWorldCam(cam, w, h, w, h);
    ctx.strokeStyle = "#eef2f7";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = Math.floor(xMin); gx <= Math.ceil(xMax); gx++) {
      const [sx] = worldToScreenCam(cam, gx, 0, w, h);
      ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
    }
    for (let gy = Math.floor(yMin); gy <= Math.ceil(yMax); gy++) {
      const [, sy] = worldToScreenCam(cam, 0, gy, w, h);
      ctx.moveTo(0, sy); ctx.lineTo(w, sy);
    }
    ctx.stroke();

    if (world && world.room_bounds) {
      const b = world.room_bounds;
      const [x1, y1] = worldToScreenCam(cam, b.min_x, b.max_y, w, h);
      const [x2, y2] = worldToScreenCam(cam, b.max_x, b.min_y, w, h);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2.0;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
  }

  function drawObjectsAndObstacles(ctx, cam, world, w, h) {
    if (!world) return;
    (world.obstacles || []).forEach((o) => {
      ctx.save();
      ctx.fillStyle = "#e2e8f0";
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.6;
      if (o.kind === "circle") {
        const [ox, oy] = worldToScreenCam(cam, o.x, o.y, w, h);
        ctx.beginPath();
        ctx.arc(ox, oy, o.radius * cam.scale, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
      } else {
        const [x1, y1] = worldToScreenCam(cam, o.min_x, o.max_y, w, h);
        const [x2, y2] = worldToScreenCam(cam, o.max_x, o.min_y, w, h);
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
      ctx.restore();
    });
    Object.entries(world.objects || {}).forEach(([oid, p]) => {
      const [ox, oy] = worldToScreenCam(cam, p[0], p[1], w, h);
      ctx.save();
      ctx.fillStyle = "#1e293b";
      ctx.beginPath();
      ctx.arc(ox, oy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "bold 12px sans-serif";
      ctx.fillStyle = "#0f172a";
      ctx.fillText(oid.replace("OBJ_", ""), ox + 8, oy - 6);
      ctx.restore();
    });
  }

  function drawFovConeCam(ctx, cam, w, h, pose, sc, style, boldSide = null) {
    const [x, y, th] = pose;
    const steps = 28;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const a = th - sc.alpha + (2 * sc.alpha * i) / steps;
      const [sx, sy] = worldToScreenCam(cam, x + sc.r_max * Math.cos(a), y + sc.r_max * Math.sin(a), w, h);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    for (let i = steps; i >= 0; i--) {
      const a = th - sc.alpha + (2 * sc.alpha * i) / steps;
      const [sx, sy] = worldToScreenCam(cam, x + sc.r_min * Math.cos(a), y + sc.r_min * Math.sin(a), w, h);
      ctx.lineTo(sx, sy);
    }
    ctx.closePath();
    if (style.fill) { ctx.fillStyle = style.fill; ctx.fill(); }
    if (style.stroke) {
      ctx.strokeStyle = style.stroke;
      ctx.lineWidth = style.width || 1.4;
      ctx.setLineDash(style.dash || []);
      ctx.stroke();
    }
    if (boldSide) {
      const aEdge = boldSide === "plus" ? th + sc.alpha : th - sc.alpha;
      const [x0, y0] = worldToScreenCam(cam, x, y, w, h);
      const [x1, y1] = worldToScreenCam(cam, x + sc.r_max * Math.cos(aEdge), y + sc.r_max * Math.sin(aEdge), w, h);
      ctx.setLineDash([]);
      ctx.strokeStyle = "#d97706";
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawRobotCam(ctx, cam, w, h, pose, radius, fill = "rgba(46,102,178,.25)", stroke = PALETTE.blue) {
    const [rx, ry] = worldToScreenCam(cam, pose[0], pose[1], w, h);
    const rPx = Math.max(7, (radius || 0.3) * cam.scale);
    const th = pose[2];
    ctx.save();
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.arc(rx, ry, rPx, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(rx, ry);
    ctx.lineTo(rx + Math.cos(th) * (rPx + 7), ry - Math.sin(th) * (rPx + 7));
    ctx.strokeStyle = PALETTE.red;
    ctx.lineWidth = 2.6;
    ctx.stroke();
    ctx.restore();
  }

  function wrapAngle(a) {
    return Math.atan2(Math.sin(a), Math.cos(a));
  }

  function closestConeSide(pose, objPos, alpha) {
    const bear = Math.atan2(objPos[1] - pose[1], objPos[0] - pose[0]);
    const ep = Math.abs(wrapAngle(bear - (pose[2] + alpha)));
    const em = Math.abs(wrapAngle(bear - (pose[2] - alpha)));
    if (Math.min(ep, em) < 0.22) return ep <= em ? "plus" : "minus";
    return null;
  }

  function drawEdgeBoundaryClean(ctx, cam, world, w, h, wallData, crIdx, showAllRays) {
    if (!wallData || !wallData.primitives || !world) return;
    const prims = wallData.primitives;
    const sc = world.sensor_config;
    const crs = prims.crossings || [];
    const activeCr = crs.length ? crs[Math.max(0, Math.min(crs.length - 1, crIdx))] : null;

    // 1. Visibility circles (r_min dashed, r_max solid)
    (prims.circles || []).forEach((c) => {
      const [cx, cy] = worldToScreenCam(cam, c.center[0], c.center[1], w, h);
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, c.radius * cam.scale, 0, Math.PI * 2);
      ctx.strokeStyle = c.color || PALETTE.blue;
      ctx.lineWidth = c.dashed ? 1.8 : 2.3;
      ctx.setLineDash(c.dashed ? [6, 5] : []);
      ctx.stroke();
      ctx.restore();
    });

    // 2. Relation lines (left_of solid red, in_front_of dashed red)
    (prims.lines || []).forEach((ln) => {
      const [x1, y1] = worldToScreenCam(cam, ln.p1[0], ln.p1[1], w, h);
      const [x2, y2] = worldToScreenCam(cam, ln.p2[0], ln.p2[1], w, h);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.strokeStyle = ln.color || PALETTE.red;
      ctx.lineWidth = 3.0;
      ctx.setLineDash(ln.dashed ? [9, 6] : []);
      ctx.stroke();
      const [mx, my] = worldToScreenCam(cam, ln.midpoint[0], ln.midpoint[1], w, h);
      const [nx, ny] = worldToScreenCam(cam, ln.midpoint[0] + 0.55 * ln.normal[0], ln.midpoint[1] + 0.55 * ln.normal[1], w, h);
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(nx, ny); ctx.stroke();
      ctx.fillStyle = ln.color || PALETTE.red;
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(ln.label, nx + 6, ny - 4);
      ctx.restore();
    });

    // 3. Optional all rays (off by default!)
    if (showAllRays) {
      (prims.rays || []).forEach((r) => {
        const [ox, oy] = worldToScreenCam(cam, r.origin[0], r.origin[1], w, h);
        const [ex, ey] = worldToScreenCam(cam, r.end[0], r.end[1], w, h);
        ctx.save();
        ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey);
        ctx.strokeStyle = "rgba(46, 102, 178, 0.28)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.restore();
      });
    }

    // 4. Crossing dots (muted for others, bright for active)
    crs.forEach((cr, idx) => {
      const [cx, cy] = worldToScreenCam(cam, cr.pose[0], cr.pose[1], w, h);
      ctx.save();
      ctx.fillStyle = idx === crIdx ? "#f59e0b" : "rgba(245, 158, 11, 0.45)";
      ctx.strokeStyle = idx === crIdx ? "#78350f" : "rgba(120, 53, 15, 0.4)";
      ctx.lineWidth = idx === crIdx ? 2 : 1;
      ctx.beginPath();
      ctx.arc(cx, cy, idx === crIdx ? 5.5 : 3.2, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
      ctx.restore();
    });

    // 5. Active SINGLE crossing: full FOV cone + bold touching cone side (±α)!
    if (activeCr && activeCr.pose && sc) {
      let side = null;
      const visW = (wallData.walls || []).find((ww) => ww[0] !== "left_of" && ww[0] !== "in_front_of");
      if (visW && visW[1] && world.objects && world.objects[visW[1]]) {
        side = closestConeSide(activeCr.pose, world.objects[visW[1]], sc.alpha);
      }
      drawFovConeCam(
        ctx, cam, w, h, activeCr.pose, sc,
        { fill: "rgba(245, 158, 11, 0.14)", stroke: "#d97706", width: 1.9, dash: [6, 4] },
        side
      );
      drawRobotCam(ctx, cam, w, h, activeCr.pose, world.robot_radius, "rgba(245,158,11,.25)", "#b45309");
    }
  }

  // ------------------------------------------------------------------ TOP VIEW SWITCHING
  function switchMainView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".main-tab").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    if (viewName === "explore") {
      if (!state.cam.userMoved && state.world) autoFitCam(state.cam, state.world, worldCanvas);
      drawAllExplore();
    } else if (viewName === "sandbox") {
      if (!state.sb.initialized) sandboxInit();
      else {
        autoFitCam(state.sb.cam, state.sb.data && state.sb.data.world, sbCanvas);
        drawSandboxAll();
      }
    }
  }
  document.querySelectorAll(".main-tab").forEach((b) => (b.onclick = () => switchMainView(b.dataset.view)));

  // ------------------------------------------------------------------ TAB 1: EXPLORE
  function syncButtons() {
    const running = state.status === "running" || state.status === "paused";
    el.btnPause.disabled = !running;
    el.btnPause.textContent = state.paused ? "▶ Riprendi" : "⏸ Pausa";
    el.btnStep1.disabled = !running;
    el.btnStep10.disabled = !running;
    el.btnStop.disabled = !running;
    if (el.napBtnNav) el.napBtnNav.disabled = state.selectedNode === null || running || state.exploreMode !== "live";
    if (el.stagingBar) {
      const showStg = Boolean(state.hasUnsavedStaging && !running && state.exploreMode === "live");
      el.stagingBar.classList.toggle("hidden", !showStg);
      if (el.btnSaveStaged && el.stagingSuffix) {
        el.btnSaveStaged.disabled = !el.stagingSuffix.value.trim();
      }
    }
    if (running) {
      el.banner.classList.remove("hidden");
      el.banner.textContent = state.paused
        ? `⏸ In pausa (${state.mode})`
        : state.mode === "nav" ? "🎯 Navigazione chiusa…" : "▶ Esplorazione in corso…";
    } else if (state.status === "done") {
      el.banner.classList.remove("hidden");
      el.banner.textContent = "✓ Completato";
    } else if (state.status === "error") {
      el.banner.classList.remove("hidden");
      el.banner.textContent = "⚠ Errore simulazione";
    } else {
      el.banner.classList.add("hidden");
    }
  }

  function updateMetrics() {
    const g = state.gtComparison;
    if (g) {
      const un = g.unreachable_nodes || 0;
      el.mNodes.textContent = un > 0 ? `${g.recon_nodes}/${g.gt_nodes} (+${un})` : `${g.recon_nodes}/${g.gt_nodes}`;
      const methodLabel = g.gt_method === "exact"
        ? "GT matematico esatto (Arrangement)"
        : "GT su griglia (Occ. 3D)";
      el.mNodes.title = un > 0
        ? `${methodLabel} — ${g.theoretical_nodes} stati teorici, ${g.gt_nodes} raggiungibili, ${un} irraggiungibili`
        : `${methodLabel} — ${g.gt_nodes} stati raggiungibili`;
    } else {
      el.mNodes.textContent = `${state.graph.nodes.length}/—`;
      el.mNodes.title = "";
    }
    el.mVis.textContent = g ? `${g.recon_vis_edges}/${g.gt_vis_edges}` : "—";
    el.mRel.textContent = g ? `${g.recon_rel_edges}/${g.gt_rel_edges}` : "—";
    el.mF1.textContent = g ? fmt(g.edge_f1, 3) : "—";
    el.mF1.style.color = g && g.edge_f1 >= 0.999 ? "#166534" : g && g.edge_f1 < 0.85 ? PALETTE.red : "";
    if (el.mWcov) {
      if (g && g.weighted_node_volume_recall !== undefined) {
        const wvol = g.weighted_node_volume_recall * 100;
        const warea = (g.weighted_node_area_recall ?? g.weighted_node_volume_recall) * 100;
        const we = (g.weighted_edge_recall ?? g.edge_recall) * 100;
        const wv = (g.weighted_vis_edge_recall ?? g.vis_edge_recall ?? we / 100) * 100;
        const wr = (g.weighted_rel_edge_recall ?? g.rel_edge_recall ?? we / 100) * 100;
        const wef1 = g.weighted_edge_f1 ?? g.edge_f1;
        el.mWcov.textContent = `${wvol.toFixed(1)}%`;
        el.mWcov.style.color = wvol >= 98 ? "#166534" : wvol >= 90 ? "#b45309" : PALETTE.red;
        el.mWcov.title =
          `Copertura pesata (stato vuoto Ø escluso)\n` +
          `Nodi Vol. SE(2): ${wvol.toFixed(2)}% | Nodi Area 2D: ${warea.toFixed(2)}%\n` +
          `Archi Tot.: ${we.toFixed(2)}% (Vis: ${wv.toFixed(2)}%, Rel: ${wr.toFixed(2)}%)\n` +
          `F1 pesata archi: ${fmt(wef1, 3)}`;
      } else {
        el.mWcov.textContent = "—";
        el.mWcov.style.color = "";
        el.mWcov.title = "";
      }
    }
    el.mCol.textContent = String(state.collisions);
    el.mCol.style.color = state.collisions > 0 ? PALETTE.red : "#166534";
    el.mStep.textContent = String(state.step);
    el.mPot.textContent = state.potential === null ? "—" : fmt(state.potential, 2);
    el.mClr.textContent = state.minClearance === null ? "—" : `${fmt(state.minClearance, 2)}m`;
    if (el.mDrift) {
      if (state.driftM === null || state.driftM === undefined) {
        el.mDrift.textContent = "—"; el.mDrift.style.color = ""; el.mDrift.title = "Modalità Oracle (deriva assente)";
      } else {
        el.mDrift.textContent = `${fmt(state.driftM, 2)}m`;
        el.mDrift.style.color = state.driftM < 0.15 ? "#166534" : state.driftM < 0.45 ? "#b45309" : PALETTE.red;
        el.mDrift.title = `Deriva istantanea: ${fmt(state.driftM, 3)} m (${state.driftRad !== null ? fmt(radToDeg(state.driftRad), 1) + "°" : "—"}) • Max: ${fmt(state.maxDriftM, 3)} m`;
      }
    }
    if (el.mWallErr) {
      if (state.semanticWallErrM === null || state.semanticWallErrM === undefined) {
        el.mWallErr.textContent = "—"; el.mWallErr.style.color = ""; el.mWallErr.title = "Nessun crossing di muro registrato";
      } else {
        el.mWallErr.textContent = `${fmt(state.semanticWallErrM, 3)}m`;
        el.mWallErr.style.color = state.semanticWallErrM < 0.12 ? "#166534" : state.semanticWallErrM < 0.30 ? "#b45309" : PALETTE.red;
        el.mWallErr.title = `Errore semantico medio |h_w^GT(q_world)|: ${fmt(state.semanticWallErrM, 4)} m`;
      }
    }
  }

  function formatModeLabel(ps, gs, _prof, kMaxVal) {
    let base = "v3.0 Oracle";
    if (gs === "egocentric_image") base = ps === "odom" ? "v3.1 Egocentric" : "v3.1 Egocentric (oracle pose)";
    else if (ps === "odom") base = "odom+GT";
    const k = kMaxVal !== undefined ? kMaxVal : (el.kMax && el.kMax.value ? Number(el.kMax.value) : null);
    return k && k > 0 ? `${base} (K=${k})` : base;
  }

  function recordCompletedRun() {
    if (state.runId === state.lastRecordedRunId || state.mode !== "explore" || !state.gtComparison) return;
    state.lastRecordedRunId = state.runId;
    const g = state.gtComparison;
    state.runHistory.unshift({
      explorer: el.explorer.options[el.explorer.selectedIndex].text.split(" (")[0],
      mode: formatModeLabel(state.poseSource, state.geometrySource, state.odomProfile),
      env: `${el.backend.value}/${el.nobj.value}obj`,
      nodes: `${g.recon_nodes}/${g.gt_nodes}`,
      edges: `${g.recon_edges}/${g.gt_edges}`,
      f1: g.edge_f1,
      wcov: g.weighted_node_volume_recall !== undefined ? g.weighted_node_volume_recall : null,
      steps: state.step,
      col: state.collisions,
      maxDrift: state.maxDriftM,
      wallErr: state.semanticWallErrM,
    });
    renderCompareTable();
  }

  function renderCompareTable() {
    el.cmpCount.textContent = String(state.runHistory.length);
    el.cmpTbody.innerHTML = state.runHistory
      .map(
        (r) =>
          `<tr><td><b>${escapeHtml(r.explorer)}</b></td><td class="mono">${escapeHtml(r.mode || "v3.0 Oracle")}</td><td>${escapeHtml(r.env)}</td>` +
          `<td class="mono">${r.nodes}</td><td class="mono">${r.edges}</td>` +
          `<td class="mono" style="color:${r.f1 >= 0.999 ? "#166534" : PALETTE.red};font-weight:700">${fmt(r.f1, 3)}</td>` +
          `<td class="mono" style="color:${r.wcov !== null && r.wcov >= 0.98 ? "#166534" : ""}">${r.wcov !== null ? (r.wcov * 100).toFixed(1) + "%" : "—"}</td>` +
          `<td class="mono">${r.steps}</td><td class="mono" style="color:${r.col > 0 ? PALETTE.red : "#166534"}">${r.col}</td>` +
          `<td class="mono">${r.wallErr !== null && r.wallErr !== undefined ? fmt(r.wallErr, 3) + "m" : "—"}</td></tr>`
      )
      .join("");
  }

  function appendReasoningEntry(entry) {
    el.phaseBadge.className = `phase-badge phase-${entry.phase || "idle"}`;
    el.phaseBadge.textContent = entry.phase || "info";
    el.phaseText.textContent = entry.message || "";
    const row = document.createElement("div");
    row.className = "log-row";
    row.innerHTML = `<span class="log-step">#${entry.step ?? 0}</span><span class="phase-badge phase-${entry.phase || "idle"}">${entry.phase || "info"}</span><span>${escapeHtml(entry.message || "")}</span>`;
    el.logBox.appendChild(row);
    while (el.logBox.children.length > 180) el.logBox.removeChild(el.logBox.firstChild);
    el.logBox.scrollTop = el.logBox.scrollHeight;
  }

  function renderInspector() {
    if (state.selectedNode !== null) {
      const nd = nodeById(state.selectedNode);
      if (!nd) return;
      const meta = state.nodeMeta[String(nd.id)] || {};
      const dp = meta.discovery_pose;
      const visTxt = nd.view.visible.length ? `{${nd.view.visible.map((o) => o.replace("OBJ_","")).join(", ")}}` : "∅";
      const areaTxt = state.areaData
        ? `θ=${fmt(state.areaData.theta_deg,0)}°: <b>${fmt(state.areaData.slice_area_m2,2)} m²</b> | S¹: <b>${fmt(state.areaData.s1_area_m2,2)} m²</b>`
        : "Calcolo…";
      const gtSets = getGtComparisonSets();
      const isFpNode = Boolean(gtSets && !gtSets.nodeKeys.has(nd.view_key));
      const statusBanner = gtSets
        ? (isFpNode
            ? `<div class="insp-fp-alert"><b>⚠ FALSO POSITIVO (assente dal GT)</b><br/>${escapeHtml(describeFpDiff(nd, gtSets))}</div>`
            : `<div class="insp-gt-ok">✓ Stato GT valido</div>`)
        : "";
      el.inspBody.innerHTML = `
        <div class="insp-card">
          <h4>Nodo ${escapeHtml(nd.letter)} <span class="muted">(#${nd.id})</span></h4>
          ${statusBanner}
          <div class="insp-kv">
            <span class="insp-k">Visibili</span><span class="mono">${escapeHtml(visTxt)}</span>
            <span class="insp-k">Relazioni</span><span class="mono">${escapeHtml(formatRelations(nd.view))}</span>
            <span class="insp-k">Posa scoperta</span><span class="mono">${dp ? `x=${fmt(dp[0])}, y=${fmt(dp[1])}, θ=${fmt(radToDeg(dp[2]),1)}°` : "—"}</span>
            <span class="insp-k">Step scoperta</span><span class="mono">${meta.discovery_step ?? "—"}</span>
            <span class="insp-k">Visite</span><span class="mono">${meta.visit_count ?? 1}</span>
            <span class="insp-k">Area SE(2)</span><span>${areaTxt}</span>
          </div>
          <button id="insp-nav-btn" class="btn btn-xs btn-nav" ${state.status === "running" ? "disabled" : ""}>🎯 Naviga fino a nodo ${escapeHtml(nd.letter)}</button>
        </div>`;
      const nb = $("insp-nav-btn");
      if (nb) nb.onclick = () => triggerNavigate(nd.id);
      return;
    }

    if (state.selectedEdge !== null) {
      const e = state.edgeWallData;
      if (!e) { el.inspBody.innerHTML = `<p class="muted">Caricamento bordo…</p>`; return; }
      const crs = (e.primitives && e.primitives.crossings) || [];
      const crsHtml = crs.length
        ? crs.map((c, idx) =>
            `<div class="crossing-item ${idx === state.crossingIdx ? "active" : ""}" data-idx="${idx}">` +
            `<span>${escapeHtml(c.from_letter || c.from)} → ${escapeHtml(c.to_letter || c.to)} (${c.kind})</span>` +
            `<span>x=${fmt(c.pose[0])}, y=${fmt(c.pose[1])}, θ=${fmt(radToDeg(c.pose[2]),0)}°</span></div>`
          ).join("")
        : `<p class="muted">Nessun attraversamento registrato.</p>`;
      el.inspBody.innerHTML = `
        <div class="insp-card">
          <h4>Arco ${escapeHtml(e.u_letter)} ↔ ${escapeHtml(e.v_letter)} <span class="muted">(${escapeHtml(e.category)})</span></h4>
          <div class="insp-kv">
            <span class="insp-k">Muri dedotti</span><span class="mono">${escapeHtml(e.walls.map(formatWall).join(", "))}</span>
            <span class="insp-k">Primitive</span><span class="mono">${escapeHtml(e.kinds.join(", ") || "—")}</span>
            <span class="insp-k">Attraversamenti</span><span class="mono">${e.traversals}</span>
          </div>
          <div class="insp-k" style="margin-bottom:3px">Attraversamento mostrato sulla mappa (1 alla volta):</div>
          ${crsHtml}
        </div>`;
      el.inspBody.querySelectorAll(".crossing-item").forEach((it) => {
        it.onclick = () => {
          state.crossingIdx = Number(it.dataset.idx);
          syncEdgeStepper();
          renderInspector();
          drawWorld();
        };
      });
      return;
    }

    el.inspBody.innerHTML = `<p class="muted">Seleziona un nodo (per area cella SE(2)) o un arco (per bordo geometrico pulito).</p>`;
  }

  function syncEdgeStepper() {
    // Removed from Tab 1 bottom bars (detailed wall inspection lives in Tab 2)
  }

  async function fetchNodeArea(_nodeId, _thetaDeg) {
    // Tab 1 no longer triggers heavy /api/cell_area fetches
  }

  async function fetchExploreGradient() {
    if (!el.lyrGrad.checked || !state.world) { state.gradData = null; drawWorld(); return; }
    let nid = state.selectedNode;
    let tid = null;
    let stage = state.gradStage;
    let th = null;
    if (state.selectedEdge) {
      nid = state.selectedEdge[0];
      tid = state.selectedEdge[1];
      if (stage === "auto") stage = "open_gate";
    } else if (state.activeNavEdge) {
      nid = state.activeNavEdge[0];
      tid = state.activeNavEdge[1];
      stage = state.controllerPhase === "cross" ? "open_gate" : "centre";
    } else if (nid !== null) {
      th = state.thetaDeg;
      stage = "centre";
    } else {
      nid = state.currentNode;
      stage = "centre";
    }
    if (nid === null || nid === undefined) return;
    const qs = new URLSearchParams({ node_id: String(nid), stage });
    if (tid !== null) qs.set("target_node_id", String(tid));
    if (th !== null) qs.set("theta_deg", String(th));
    const base = (state.exploreMode === "replay" && state.replay.runId) ? "/api/replay/gradient_field" : "/api/gradient_field";
    if (state.exploreMode === "replay" && state.replay.runId) qs.set("run_id", state.replay.runId);
    const res = await fetch(`${base}?${qs.toString()}`);
    if (!res.ok) return;
    state.gradData = await res.json();
    drawWorld();
  }

  async function fetchExploreWalls() {
    if (!el.lyrWalls.checked || !state.world) { state.wallsOverlay = null; drawWorld(); return; }
    const url = (state.exploreMode === "replay" && state.replay.runId)
      ? `/api/replay/walls_overlay?run_id=${encodeURIComponent(state.replay.runId)}`
      : "/api/walls_overlay?use_estimated=false";
    const res = await fetch(url);
    if (!res.ok) return;
    state.wallsOverlay = await res.json();
    drawWorld();
  }

  async function fetchEdgeWall(u, v) {
    const url = (state.exploreMode === "replay" && state.replay.runId)
      ? `/api/replay/edge_wall?run_id=${encodeURIComponent(state.replay.runId)}&u=${encodeURIComponent(u)}&v=${encodeURIComponent(v)}`
      : `/api/edge_wall?u=${encodeURIComponent(u)}&v=${encodeURIComponent(v)}`;
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    if (!state.selectedEdge || state.selectedEdge[0] !== u || state.selectedEdge[1] !== v) return;
    state.edgeWallData = data;
    state.crossingIdx = 0;
    if (el.lyrGrad.checked) fetchExploreGradient();
    renderInspector();
    drawWorld();
  }

  function selectNode(nid) {
    stopThetaAnim();
    state.selectedNode = nid;
    state.selectedEdge = null;
    state.edgeWallData = null;
    state.areaData = null; state.areaCanvasSlice = null; state.areaCanvasS1 = null;
    if (nid === null) {
      if (el.nodeActionPill) el.nodeActionPill.classList.add("hidden");
      renderInspector(); drawAllExplore(); return;
    }
    const nd = nodeById(nid);
    const vis = (nd && nd.view && nd.view.visible) ? nd.view.visible.map((o) => o.replace("OBJ_", "")).join(", ") : "∅";
    if (el.napLabel) el.napLabel.textContent = `Stato ${nd ? nd.letter : nid}`;
    if (el.napDesc) el.napDesc.textContent = vis ? `{${vis}}` : "∅";
    if (el.napBtnNav) el.napBtnNav.textContent = `🎯 Naviga al nodo ${nd ? nd.letter : nid}`;
    if (el.nodeActionPill) el.nodeActionPill.classList.remove("hidden");
    setTab("inspector"); syncButtons(); renderInspector(); drawAllExplore();
  }

  function selectEdge(u, v) {
    stopThetaAnim();
    state.selectedNode = null; state.areaData = null; state.areaCanvasSlice = null; state.areaCanvasS1 = null;
    if (el.nodeActionPill) el.nodeActionPill.classList.add("hidden");
    state.selectedEdge = [u, v];
    setTab("inspector"); syncButtons(); renderInspector();
    fetchEdgeWall(u, v); drawAllExplore();
  }

  function stopThetaAnim() {
    if (state.thetaTimer) { clearInterval(state.thetaTimer); state.thetaTimer = null; }
  }
  async function triggerNavigate(nid) {
    await apiPost("/api/navigate", { target_node: nid, controller: el.controller.value, kinematics: el.kinematics.value });
  }

  function drawEmpiricalWallsLayer(ctx, cam, w, h, empiricalWalls, edgeCrossings) {
    ctx.save();
    const colorFor = (kind) =>
      kind === "left_of" ? "#ea580c" : kind === "in_front_of" ? "#dc2626" : "#0284c7";
    const entries = empiricalWalls && Object.keys(empiricalWalls).length ? Object.values(empiricalWalls) : null;
    if (entries) {
      for (const ew of entries) {
        const col = colorFor(ew.kind);
        if (ew.has_line && Array.isArray(ew.p1) && Array.isArray(ew.p2)) {
          const [x1, y1] = worldToScreenCam(cam, ew.p1[0], ew.p1[1], w, h);
          const [x2, y2] = worldToScreenCam(cam, ew.p2[0], ew.p2[1], w, h);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.0;
          ctx.setLineDash([6, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        for (const pt of ew.points || []) {
          const [px, py] = worldToScreenCam(cam, pt[0], pt[1], w, h);
          ctx.beginPath();
          ctx.arc(px, py, 3.0, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }
    } else if (edgeCrossings) {
      Object.values(edgeCrossings).forEach((crs) => {
        (crs || []).forEach((cr) => {
          if (!cr || !Array.isArray(cr.pose) || cr.pose.length < 2) return;
          const kind = cr.wall && cr.wall[0] ? cr.wall[0] : "visibility";
          const col = colorFor(kind);
          const [px, py] = worldToScreenCam(cam, cr.pose[0], cr.pose[1], w, h);
          ctx.beginPath();
          ctx.arc(px, py, 2.8, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
        });
      });
    }
    ctx.restore();
  }

  function drawVisualObsLayer(ctx, cam, w, h, pose, visObs) {
    if (!pose || !visObs || !Array.isArray(visObs.detections) || !visObs.detections.length) return;
    const [rx, ry, rth] = pose;
    const [rsx, rsy] = worldToScreenCam(cam, rx, ry, w, h);
    ctx.save();
    for (const d of visObs.detections) {
      const ang = rth + Number(d.bearing || 0);
      const rho = Number(d.depth || 0);
      const wx = rx + rho * Math.cos(ang);
      const wy = ry + rho * Math.sin(ang);
      const [sx, sy] = worldToScreenCam(cam, wx, wy, w, h);
      ctx.strokeStyle = "rgba(13,148,136,.78)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(rsx, rsy); ctx.lineTo(sx, sy); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(13,148,136,.92)";
      ctx.beginPath(); ctx.arc(sx, sy, 4.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1; ctx.stroke();
      ctx.font = "bold 9px ui-monospace, monospace";
      ctx.fillStyle = "#0f766e";
      const lbl = `${String(d.obj_id || "").replace("OBJ_", "")} (${rho.toFixed(1)}m)`;
      ctx.fillText(lbl, sx + 6, sy - 4);
    }
    ctx.restore();
  }

  function drawLidarLayer(ctx, cam, w, h, pose, scan) {
    if (!pose || !scan || !Array.isArray(scan.ranges) || !scan.ranges.length) return;
    const [rx, ry, th] = pose;
    const [sx0, sy0] = worldToScreenCam(cam, rx, ry, w, h);
    const a0 = Number(scan.angle_min ?? -Math.PI);
    const da = Number(scan.angle_increment ?? (2 * Math.PI) / scan.ranges.length);
    const cbfTh = Number(scan.cbf_thresh ?? 0.9);
    ctx.save();
    for (let i = 0; i < scan.ranges.length; i++) {
      const r = Number(scan.ranges[i]);
      if (!(r > 0)) continue;
      const aw = th + a0 + i * da;
      const [hx, hy] = worldToScreenCam(cam, rx + r * Math.cos(aw), ry + r * Math.sin(aw), w, h);
      const isCbf = r <= cbfTh;
      ctx.strokeStyle = isCbf ? "rgba(220,38,38,.68)" : "rgba(14,165,233,.28)";
      ctx.lineWidth = isCbf ? 1.55 : 0.85;
      ctx.beginPath(); ctx.moveTo(sx0, sy0); ctx.lineTo(hx, hy); ctx.stroke();
      ctx.fillStyle = isCbf ? "#dc2626" : "rgba(14,165,233,.65)";
      ctx.beginPath(); ctx.arc(hx, hy, isCbf ? 2.8 : 1.7, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  function drawOdomGhostLayer(ctx, cam, w, h, world, truePose, odomPose, odomTraj, driftM) {
    ctx.save();
    if (Array.isArray(odomTraj) && odomTraj.length > 1) {
      ctx.beginPath();
      const [ox0, oy0] = worldToScreenCam(cam, odomTraj[0].x, odomTraj[0].y, w, h);
      ctx.moveTo(ox0, oy0);
      for (let i = 1; i < odomTraj.length; i++) {
        const [ox, oy] = worldToScreenCam(cam, odomTraj[i].x, odomTraj[i].y, w, h);
        ctx.lineTo(ox, oy);
      }
      ctx.strokeStyle = "rgba(147,51,234,.75)";
      ctx.lineWidth = 1.9;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (odomPose && truePose) {
      const [tx, ty] = worldToScreenCam(cam, truePose[0], truePose[1], w, h);
      const [ox, oy] = worldToScreenCam(cam, odomPose[0], odomPose[1], w, h);
      const err = driftM !== null && driftM !== undefined ? driftM : Math.hypot(odomPose[0] - truePose[0], odomPose[1] - truePose[1]);
      if (err >= 0.015) {
        ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(ox, oy);
        ctx.strokeStyle = "#d97706"; ctx.lineWidth = 1.8; ctx.setLineDash([3, 3]); ctx.stroke();
        ctx.setLineDash([]);
        if (err >= 0.03) {
          ctx.fillStyle = "rgba(255,255,255,.9)";
          ctx.font = "bold 9.5px ui-monospace, monospace";
          const lbl = `Δ=${err.toFixed(2)}m`;
          const mx = 0.5 * (tx + ox) + 5, my = 0.5 * (ty + oy) - 4;
          const tw = ctx.measureText(lbl).width;
          ctx.fillRect(mx - 2, my - 9, tw + 4, 12);
          ctx.fillStyle = "#b45309";
          ctx.fillText(lbl, mx, my);
        }
      }
      const rPx = Math.max(7, ((world && world.robot_radius) || 0.3) * cam.scale);
      const th = odomPose[2];
      ctx.beginPath(); ctx.arc(ox, oy, rPx, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(147,51,234,.14)"; ctx.fill();
      ctx.strokeStyle = "#9333ea"; ctx.lineWidth = 2.0; ctx.setLineDash([5, 3]); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(ox, oy);
      ctx.lineTo(ox + Math.cos(th) * (rPx + 7), oy - Math.sin(th) * (rPx + 7));
      ctx.strokeStyle = "#9333ea"; ctx.lineWidth = 2.2; ctx.stroke();
    }
    ctx.restore();
  }

  // ------------------------------------------------------------------ drawing Tab 1
  function drawWorld() {
    const { w, h, dpr } = fitCanvas(worldCanvas);
    wCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawRoomBase(wCtx, state.cam, state.world, w, h);

    if (state.selectedNode !== null && state.areaData && state.areaData.bounds) {
      const b = state.areaData.bounds;
      const [x1, y1] = worldToScreenCam(state.cam, b.min_x, b.max_y, w, h);
      const [x2, y2] = worldToScreenCam(state.cam, b.max_x, b.min_y, w, h);
      wCtx.save();
      wCtx.imageSmoothingEnabled = true;
      wCtx.imageSmoothingQuality = "high";
      if (state.areaCanvasS1 && (state.areaMode === "s1_union" || state.areaMode === "both")) {
        wCtx.drawImage(state.areaCanvasS1, x1, y1, x2 - x1, y2 - y1);
        drawSdfContour(wCtx, state.cam, w, h, state.areaData.sdf_s1_b64, state.areaData.nx, state.areaData.ny, b, "#0f766e", 2.4, []);
      }
      if (state.areaCanvasSlice && (state.areaMode === "slice" || state.areaMode === "both")) {
        wCtx.drawImage(state.areaCanvasSlice, x1, y1, x2 - x1, y2 - y1);
        drawSdfContour(wCtx, state.cam, w, h, state.areaData.sdf_slice_b64, state.areaData.nx, state.areaData.ny, b, "#1d4ed8", 2.5, []);
        drawSdfContour(wCtx, state.cam, w, h, state.areaData.sdf_beta_b64, state.areaData.nx, state.areaData.ny, b, "#7c3aed", 1.5, [5, 4]);
      }
      wCtx.restore();
    }

    if (el.lyrWalls.checked && state.wallsOverlay) {
      let focusObjs = null;
      if (state.selectedNode !== null) {
        const nd = nodeById(state.selectedNode);
        if (nd && nd.visible && nd.visible.length) focusObjs = new Set(nd.visible);
      } else if (state.selectedEdge !== null && state.edgeWallData && state.edgeWallData.walls) {
        const fs = new Set();
        state.edgeWallData.walls.forEach((wl) => { if (wl[1]) fs.add(wl[1]); if (wl[2]) fs.add(wl[2]); });
        if (fs.size > 0) focusObjs = fs;
      }
      drawAllWallsOverlay(wCtx, state.cam, w, h, state.wallsOverlay, focusObjs);
    }

    if (el.lyrGrad.checked && state.gradData) {
      drawGradientField(wCtx, state.cam, w, h, state.gradData);
    }

    if (state.selectedEdge !== null && state.edgeWallData) {
      drawEdgeBoundaryClean(wCtx, state.cam, state.world, w, h, state.edgeWallData, state.crossingIdx, state.showAllRays);
    }

    if (el.lyrTraj.checked && state.trajectory.length > 1) {
      let curPhase = null;
      wCtx.save();
      for (let i = 1; i < state.trajectory.length; i++) {
        const p0 = state.trajectory[i - 1], p1 = state.trajectory[i];
        if (p1.phase !== curPhase) {
          if (curPhase !== null) wCtx.stroke();
          curPhase = p1.phase;
          wCtx.beginPath();
          wCtx.strokeStyle = curPhase === "nav" ? PALETTE.nav : "rgba(59,130,246,.55)";
          wCtx.lineWidth = curPhase === "nav" ? 2.6 : 1.5;
          const [sx0, sy0] = worldToScreenCam(state.cam, p0.x, p0.y, w, h);
          wCtx.moveTo(sx0, sy0);
        }
        const [sx1, sy1] = worldToScreenCam(state.cam, p1.x, p1.y, w, h);
        wCtx.lineTo(sx1, sy1);
      }
      wCtx.stroke();
      for (const p of state.trajectory) {
        if (!p.collided) continue;
        const [sx, sy] = worldToScreenCam(state.cam, p.x, p.y, w, h);
        wCtx.fillStyle = "#dc2626";
        wCtx.beginPath(); wCtx.arc(sx, sy, 3.5, 0, Math.PI * 2); wCtx.fill();
      }
      wCtx.restore();
    }

    if (el.lyrFrontiers.checked && state.frontierCandidates.length) {
      wCtx.save();
      state.frontierCandidates.forEach((fc, idx) => {
        const [sx, sy] = worldToScreenCam(state.cam, fc[0], fc[1], w, h);
        wCtx.strokeStyle = idx === 0 ? "#0891b2" : "rgba(8,145,178,.55)";
        wCtx.fillStyle = idx === 0 ? "rgba(6,182,212,.25)" : "rgba(6,182,212,.1)";
        wCtx.lineWidth = idx === 0 ? 2 : 1.2;
        wCtx.beginPath(); wCtx.arc(sx, sy, idx === 0 ? 7 : 5, 0, Math.PI * 2); wCtx.fill(); wCtx.stroke();
      });
      wCtx.restore();
    }

    if (el.lyrFov.checked && state.pose && state.world && state.world.sensor_config) {
      drawFovConeCam(wCtx, state.cam, w, h, state.pose, state.world.sensor_config, {
        fill: "rgba(46,102,178,.12)", stroke: "rgba(46,102,178,.65)", width: 1.5,
      });
    }

    if (el.lyrLidar && el.lyrLidar.checked && state.pose && state.rangeScan) {
      drawLidarLayer(wCtx, state.cam, w, h, state.pose, state.rangeScan);
    }

    if (el.lyrCamera && el.lyrCamera.checked && state.pose && state.visualObs) {
      drawVisualObsLayer(wCtx, state.cam, w, h, state.pose, state.visualObs);
    }

    drawObjectsAndObstacles(wCtx, state.cam, state.world, w, h);

    if (el.lyrEmpWalls && el.lyrEmpWalls.checked) {
      drawEmpiricalWallsLayer(wCtx, state.cam, w, h, state.empiricalWalls, state.edgeCrossings);
    }

    // State Graph overlaid on map with fanned overlapping nodes
    state.mapNodesPos.clear();
    if (el.lyrGraph.checked && state.graph.nodes.length) {
      const rawNodes = [];
      state.graph.nodes.forEach((nd) => {
        const m = state.nodeMeta[String(nd.id)];
        if (!m || !m.discovery_pose) return;
        const [sx, sy] = worldToScreenCam(state.cam, m.discovery_pose[0], m.discovery_pose[1], w, h);
        rawNodes.push({ nd, sx, sy, pose: m.discovery_pose });
      });
      const clusters = [];
      rawNodes.forEach((it) => {
        let best = null, bestD = 18;
        for (const cl of clusters) {
          const d = Math.hypot(it.sx - cl.ax, it.sy - cl.ay);
          if (d <= bestD) { bestD = d; best = cl; }
        }
        if (best) {
          best.items.push(it);
          const n = best.items.length;
          best.ax = (best.ax * (n - 1) + it.sx) / n;
          best.ay = (best.ay * (n - 1) + it.sy) / n;
        } else clusters.push({ ax: it.sx, ay: it.sy, items: [it] });
      });
      clusters.forEach((cl) => {
        if (cl.items.length === 1) {
          const it = cl.items[0];
          state.mapNodesPos.set(it.nd.id, { x: it.sx, y: it.sy, anchorX: it.sx, anchorY: it.sy, fanned: false, pose: it.pose });
          return;
        }
        cl.items.sort((a, b) => a.pose[2] - b.pose[2]);
        const k = cl.items.length, rFan = Math.min(28, 15 + 2.5 * k);
        const baseAng = cl.items[0].pose[2];
        cl.items.forEach((it, idx) => {
          const ang = baseAng + (idx * Math.PI * 2) / k;
          state.mapNodesPos.set(it.nd.id, {
            x: cl.ax + Math.cos(ang) * rFan, y: cl.ay - Math.sin(ang) * rFan,
            anchorX: cl.ax, anchorY: cl.ay, fanned: true, pose: it.pose,
          });
        });
      });

      const plannedSet = new Set();
      for (let i = 1; i < state.plannedPath.length; i++) plannedSet.add(edgeKey(state.plannedPath[i-1], state.plannedPath[i]));

      const drawnAnchors = new Set();
      state.mapNodesPos.forEach((p) => {
        if (!p.fanned) return;
        wCtx.save(); wCtx.strokeStyle = "rgba(100,116,139,.65)"; wCtx.lineWidth = 1; wCtx.setLineDash([3,2]);
        wCtx.beginPath(); wCtx.moveTo(p.anchorX, p.anchorY); wCtx.lineTo(p.x, p.y); wCtx.stroke(); wCtx.restore();
        const ak = `${Math.round(p.anchorX)},${Math.round(p.anchorY)}`;
        if (!drawnAnchors.has(ak)) {
          drawnAnchors.add(ak);
          wCtx.fillStyle = "#1e293b"; wCtx.beginPath(); wCtx.arc(p.anchorX, p.anchorY, 3, 0, Math.PI * 2); wCtx.fill();
        }
      });

      const gtSetsW = getGtComparisonSets();
      const hlFpW = Boolean(el.lyrFpHighlight && el.lyrFpHighlight.checked && gtSetsW);
      state.graph.edges.forEach((e) => {
        const p1 = state.mapNodesPos.get(e.u), p2 = state.mapNodesPos.get(e.v);
        if (!p1 || !p2) return;
        const nu = nodeById(e.u), nv = nodeById(e.v);
        const isSel = state.selectedEdge && edgeKey(state.selectedEdge[0], state.selectedEdge[1]) === edgeKey(e.u, e.v);
        const isHov = state.hoveredEdge && edgeKey(state.hoveredEdge[0], state.hoveredEdge[1]) === edgeKey(e.u, e.v);
        const isPlan = plannedSet.has(edgeKey(e.u, e.v));
        const isRel = e.category === "relation";
        const isFpE = hlFpW && nu && nv && (!gtSetsW.edgeKeys.has([nu.view_key, nv.view_key].sort().join("||")) || !gtSetsW.nodeKeys.has(nu.view_key) || !gtSetsW.nodeKeys.has(nv.view_key));
        wCtx.save(); wCtx.beginPath(); wCtx.moveTo(p1.x, p1.y); wCtx.lineTo(p2.x, p2.y);
        if (isFpE && !isSel && !isPlan) {
          wCtx.strokeStyle = isRel ? "#dc2626" : "#f97316";
          wCtx.setLineDash([4, 3]);
          wCtx.lineWidth = isHov ? 3.2 : 1.9;
        } else {
          wCtx.strokeStyle = isPlan ? PALETTE.gold : isRel ? PALETTE.red : "rgba(51,51,51,.55)";
          wCtx.lineWidth = isSel || isHov || isPlan ? 3.4 : isRel ? 2.0 : 1.3;
        }
        wCtx.stroke(); wCtx.restore();
      });

      state.graph.nodes.forEach((nd) => {
        const p = state.mapNodesPos.get(nd.id); if (!p) return;
        const isCur = nd.id === state.currentNode, isSel = nd.id === state.selectedNode, isHov = nd.id === state.hoveredNode;
        const isFpN = hlFpW && !gtSetsW.nodeKeys.has(nd.view_key);
        const lvl = Math.min(nd.view.visible.length, 4);
        const r = isSel || isHov || isCur ? 11.5 : 9.5;
        wCtx.save();
        if (isCur) {
          wCtx.fillStyle = isFpN ? "#dc2626" : PALETTE.nodeVivid[lvl];
          wCtx.globalAlpha = 0.26;
          wCtx.beginPath(); wCtx.arc(p.x, p.y, r + 4.5, 0, Math.PI * 2); wCtx.fill();
          wCtx.globalAlpha = 1.0;
        }
        if (isFpN) {
          wCtx.fillStyle = isCur ? "#dc2626" : "#fee2e2";
          wCtx.strokeStyle = isSel ? "#1d4ed8" : "#dc2626";
          wCtx.lineWidth = isSel || isHov || isCur ? 2.8 : 2.1;
          wCtx.setLineDash([3, 2]);
        } else {
          wCtx.fillStyle = isCur ? PALETTE.nodeVivid[lvl] : PALETTE.nodeFill[lvl];
          wCtx.strokeStyle = isSel ? "#1d4ed8" : isHov ? PALETTE.red : isCur ? PALETTE.nodeDark[lvl] : PALETTE.black;
          wCtx.lineWidth = isSel || isHov || isCur ? (isCur && isSel ? 3.2 : 2.8) : 1.5;
        }
        wCtx.beginPath(); wCtx.arc(p.x, p.y, r, 0, Math.PI * 2); wCtx.fill(); wCtx.stroke();
        wCtx.setLineDash([]);
        wCtx.fillStyle = isCur ? "#ffffff" : (isFpN ? "#991b1b" : "#111827");
        wCtx.font = "bold 10px sans-serif"; wCtx.textAlign = "center"; wCtx.textBaseline = "middle";
        wCtx.fillText(nd.letter, p.x, p.y + 0.5);
        if (isFpN) {
          const bx = p.x + r * 0.72, by = p.y - r * 0.72;
          wCtx.fillStyle = "#dc2626"; wCtx.beginPath(); wCtx.arc(bx, by, 4.0, 0, Math.PI * 2); wCtx.fill();
          wCtx.fillStyle = "#ffffff"; wCtx.font = "bold 7.2px sans-serif"; wCtx.fillText("!", bx, by + 0.4);
        }
        wCtx.restore();
      });
    }

    // Hover node ghost discovery pose
    if (state.hoveredNode !== null && state.nodeMeta[String(state.hoveredNode)] && state.world && state.world.sensor_config) {
      const gp = state.nodeMeta[String(state.hoveredNode)].discovery_pose;
      if (gp) {
        drawFovConeCam(wCtx, state.cam, w, h, gp, state.world.sensor_config, {
          fill: "rgba(245,158,11,.14)", stroke: "#d97706", width: 2.2, dash: [6, 4],
        });
        drawRobotCam(wCtx, state.cam, w, h, gp, state.world.robot_radius, "rgba(245,158,11,.2)", "#d97706");
      }
    }

    if (state.pose && state.world) drawRobotCam(wCtx, state.cam, w, h, state.pose, state.world.robot_radius);
  }

  function getGtComparisonSets() {
    const gg = state.world && state.world.gt_ghost;
    if (!gg || !Array.isArray(gg.nodes) || !gg.nodes.length) return null;
    const nodeKeys = new Set();
    const byVis = new Map();
    gg.nodes.forEach((gn) => {
      nodeKeys.add(gn.view_key);
      const vk = [...(gn.visible || [])].sort().join(",");
      if (!byVis.has(vk)) byVis.set(vk, []);
      byVis.get(vk).push(gn);
    });
    const edgeKeys = new Set();
    (gg.edges || []).forEach((ge) => {
      if (ge.u_key && ge.v_key) edgeKeys.add([ge.u_key, ge.v_key].sort().join("||"));
    });
    return { nodeKeys, edgeKeys, byVis };
  }

  function describeFpDiff(nd, gtSets) {
    if (!nd || !gtSets) return "Assente dal GT";
    const vis = (nd.view && nd.view.visible) || [];
    const rels = (nd.view && nd.view.relations) || [];
    const vk = [...vis].sort().join(",");
    const cands = gtSets.byVis.get(vk);
    if (!cands || !cands.length) {
      return `Combinazione visibili {${vis.map((o) => o.replace("OBJ_", "")).join(", ")}} assente dal GT`;
    }
    const relKey = (r) => `${r[0]}(${String(r[1]).replace("OBJ_", "")},${String(r[2]).replace("OBJ_", "")})`;
    const ndSet = new Set(rels.map(relKey));
    let best = cands[0], bestOverlap = -1, bestGtSet = new Set();
    cands.forEach((gn) => {
      const gs = new Set((gn.relations || []).map(relKey));
      let ov = 0;
      ndSet.forEach((k) => { if (gs.has(k)) ov += 1; });
      if (ov > bestOverlap) { bestOverlap = ov; best = gn; bestGtSet = gs; }
    });
    const extra = [...ndSet].filter((k) => !bestGtSet.has(k));
    const miss = [...bestGtSet].filter((k) => !ndSet.has(k));
    if (extra.length || miss.length) {
      return `Flip vs GT più vicino (${best.letter || "?"}): ${extra.join(", ") || "∅"} invece di ${miss.join(", ") || "∅"}`;
    }
    return `Diverso dal GT più vicino (${best.letter || "?"})`;
  }

  function drawLayeredGraph(ctx, canvas, graphObj, opts = {}) {
    const { w, h, dpr } = fitCanvas(canvas);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#fcfdff";
    ctx.fillRect(0, 0, w, h);

    const customGhost = opts.gtGhost || null;
    const ghostNodes = customGhost
      ? (customGhost.missing_nodes || []).map((mn) => ({
          view_key: mn.view_key,
          visible: (mn.view && mn.view.visible) || [],
          letter: mn.letter || "?",
        }))
      : ((opts.showGhost && state.world && state.world.gt_ghost && state.world.gt_ghost.nodes) || []);
    const reconByKey = new Map();
    graphObj.nodes.forEach((n) => reconByKey.set(n.view_key, n));

    const layers = new Map(), seen = new Set(), allItems = [];
    ghostNodes.forEach((gn) => {
      if (seen.has(gn.view_key)) return; seen.add(gn.view_key);
      allItems.push({ key: gn.view_key, level: gn.visible.length, recon: reconByKey.get(gn.view_key) || null, ghost: gn });
    });
    graphObj.nodes.forEach((rn) => {
      if (seen.has(rn.view_key)) return; seen.add(rn.view_key);
      allItems.push({ key: rn.view_key, level: rn.view.visible.length, recon: rn, ghost: null });
    });
    allItems.forEach((it) => { if (!layers.has(it.level)) layers.set(it.level, []); layers.get(it.level).push(it); });

    const gtSets = opts.gtSets || null;
    const hlFp = Boolean(opts.highlightFp && gtSets);
    const levels = Array.from(layers.keys()).sort((a, b) => a - b);
    const keyPos = new Map();
    const padX = 24, padY = 22, usableH = Math.max(30, h - padY * 2 - 12);
    const rowStep = levels.length > 1 ? usableH / (levels.length - 1) : 0;
    levels.forEach((lvl, li) => {
      const items = layers.get(lvl).sort((a, b) => {
        if (gtSets) {
          const aFp = a.recon && !gtSets.nodeKeys.has(a.key) ? 1 : 0;
          const bFp = b.recon && !gtSets.nodeKeys.has(b.key) ? 1 : 0;
          if (aFp !== bFp) return aFp - bFp;
        }
        return a.key.localeCompare(b.key);
      });
      const y = h - padY - 10 - li * rowStep;
      const usableW = Math.max(30, w - padX * 2);
      const xStep = items.length > 1 ? usableW / (items.length - 1) : 0;
      items.forEach((it, idx) => keyPos.set(it.key, { x: items.length === 1 ? w / 2 : padX + idx * xStep, y, item: it }));
    });

    const outNodes = new Map(), outEdges = [];
    const ghostEdges = customGhost
      ? (customGhost.missing_edges || []).map((me) => ({ u_key: me.u_view_key, v_key: me.v_view_key }))
      : ((opts.showGhost && state.world && state.world.gt_ghost && state.world.gt_ghost.edges) || []);
    if (ghostEdges.length) {
      const reconEdgeKeys = new Set();
      graphObj.edges.forEach((e) => {
        const nu = nodeById(e.u, graphObj), nv = nodeById(e.v, graphObj);
        if (nu && nv) reconEdgeKeys.add([nu.view_key, nv.view_key].sort().join("||"));
      });
      ghostEdges.forEach((ge) => {
        if (!ge.u_key || !ge.v_key) return;
        if (reconEdgeKeys.has([ge.u_key, ge.v_key].sort().join("||"))) return;
        const p1 = keyPos.get(ge.u_key), p2 = keyPos.get(ge.v_key);
        if (!p1 || !p2) return;
        ctx.save(); ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
        ctx.strokeStyle = customGhost ? "#d97706" : PALETTE.gtGhost;
        ctx.lineWidth = customGhost ? 1.8 : 1.5; ctx.setLineDash([4,4]); ctx.stroke(); ctx.restore();
      });
    }

    const plannedSet = new Set();
    if (opts.plannedPath) for (let i = 1; i < opts.plannedPath.length; i++) plannedSet.add(edgeKey(opts.plannedPath[i-1], opts.plannedPath[i]));

    let fpNodes = 0, fpEdges = 0;
    graphObj.edges.forEach((e) => {
      const nu = nodeById(e.u, graphObj), nv = nodeById(e.v, graphObj);
      if (!nu || !nv) return;
      const p1 = keyPos.get(nu.view_key), p2 = keyPos.get(nv.view_key);
      if (!p1 || !p2) return;
      const isRel = e.category === "relation";
      const isSel = opts.selectedEdge && edgeKey(opts.selectedEdge[0], opts.selectedEdge[1]) === edgeKey(e.u, e.v);
      const isHov = opts.hoveredEdge && edgeKey(opts.hoveredEdge[0], opts.hoveredEdge[1]) === edgeKey(e.u, e.v);
      const isPlan = plannedSet.has(edgeKey(e.u, e.v));
      const isFpEdge = Boolean(gtSets && (!gtSets.edgeKeys.has([nu.view_key, nv.view_key].sort().join("||")) || !gtSets.nodeKeys.has(nu.view_key) || !gtSets.nodeKeys.has(nv.view_key)));
      if (isFpEdge) fpEdges += 1;
      const bothHl = !opts.highlightNodes || (opts.highlightNodes.has(e.u) && opts.highlightNodes.has(e.v));
      ctx.save(); ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
      ctx.globalAlpha = (isSel || isHov || isPlan || bothHl) ? 1.0 : 0.22;
      if (hlFp && isFpEdge && !isSel && !isPlan) {
        ctx.strokeStyle = isRel ? "#dc2626" : "#f97316";
        ctx.lineWidth = isHov ? 3.2 : 2.0;
        ctx.setLineDash([5, 3]);
      } else {
        ctx.strokeStyle = isSel ? PALETTE.red : isPlan ? PALETTE.gold : isRel ? PALETTE.red : PALETTE.black;
        ctx.lineWidth = isSel || isHov || isPlan ? 3.5 : isRel ? 2.2 : 1.3;
      }
      ctx.stroke();
      if (isPlan && opts.edgeWeights) {
        const ew = opts.edgeWeights[edgeKey(e.u, e.v)];
        if (ew !== undefined) {
          ctx.fillStyle = "#92400e"; ctx.font = "bold 9.5px monospace";
          ctx.fillText(String(ew), (p1.x + p2.x) * 0.5 + 3, (p1.y + p2.y) * 0.5 - 3);
        }
      }
      ctx.restore();
      outEdges.push({ u: e.u, v: e.v, x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y });
    });

    const r = keyPos.size > 16 ? 10.5 : 13;
    keyPos.forEach(({ x, y, item }) => {
      const rn = item.recon;
      if (!rn) {
        ctx.save(); ctx.fillStyle = "#f8fafc"; ctx.strokeStyle = PALETTE.gtGhost; ctx.setLineDash([3,3]); ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#94a3b8"; ctx.font = "10px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(item.ghost ? item.ghost.letter : "?", x, y); ctx.restore(); return;
      }
      const isCur = rn.id === opts.currentNode;
      const isSel = rn.id === opts.selectedNode;
      const isSel2 = rn.id === opts.selectedNode2;
      const isHov = rn.id === opts.hoveredNode;
      const isNeigh = opts.neighborNodes && opts.neighborNodes.has(rn.id);
      const isDim = opts.highlightNodes && !opts.highlightNodes.has(rn.id) && !isCur && !isSel && !isSel2 && !isNeigh;
      const isFpNode = Boolean(gtSets && !gtSets.nodeKeys.has(rn.view_key));
      if (isFpNode) fpNodes += 1;
      const lvl = Math.min(rn.view.visible.length, 4);
      const customCol = opts.nodeColorFn ? opts.nodeColorFn(rn, isCur) : null;
      const curFill = (hlFp && isFpNode) ? "#dc2626" : (customCol && customCol.vivid ? customCol.vivid : PALETTE.nodeVivid[lvl]);
      const curDark = (hlFp && isFpNode) ? "#991b1b" : (customCol && customCol.dark ? customCol.dark : PALETTE.nodeDark[lvl]);
      const normFill = (hlFp && isFpNode) ? "#fee2e2" : (customCol ? (typeof customCol === "string" ? customCol : customCol.soft) : PALETTE.nodeFill[lvl]);
      ctx.save();
      ctx.globalAlpha = isDim ? 0.30 : 1.0;
      if (isCur) {
        ctx.fillStyle = curFill;
        ctx.globalAlpha = isDim ? 0.14 : 0.28;
        ctx.beginPath(); ctx.arc(x, y, r + 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = isDim ? 0.30 : 1.0;
      }
      ctx.fillStyle = isCur ? curFill : normFill;
      ctx.strokeStyle = isSel2 ? PALETTE.red : isSel ? "#1d4ed8" : isHov ? PALETTE.red : (hlFp && isFpNode) ? "#dc2626" : isCur ? curDark : isNeigh ? PALETTE.gold : PALETTE.black;
      ctx.lineWidth = (hlFp && isFpNode) ? (isCur || isSel || isHov ? 3.0 : 2.3) : (isSel || isSel2 || isHov || isCur ? (isCur && (isSel || isSel2) ? 3.2 : 2.8) : isNeigh ? 2.2 : 1.4);
      if ((hlFp && isFpNode) || (isNeigh && !isSel && !isSel2 && !isCur)) ctx.setLineDash([3, 2]);
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = isCur ? "#ffffff" : (hlFp && isFpNode ? "#991b1b" : "#111827");
      ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(rn.letter, x, y + 0.5);
      if (hlFp && isFpNode) {
        const bx = x + r * 0.72, by = y - r * 0.72;
        ctx.fillStyle = "#dc2626";
        ctx.beginPath(); ctx.arc(bx, by, 4.2, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 7.4px sans-serif";
        ctx.fillText("!", bx, by + 0.4);
      }
      // Dijkstra cost-to-go badge
      if (opts.dijkstraCosts && opts.dijkstraCosts[String(rn.id)] !== undefined) {
        const cVal = opts.dijkstraCosts[String(rn.id)];
        ctx.fillStyle = "#0f766e"; ctx.font = "bold 9px monospace";
        ctx.fillText(`d=${cVal}`, x, y - r - 6);
      }
      ctx.restore();
      outNodes.set(rn.id, { x, y, r });
    });
    return { nodes: outNodes, edges: outEdges, fpNodes, fpEdges };
  }

  function drawAllExplore() {
    drawWorld();
    const gtSets = getGtComparisonSets();
    state.graphLayout = drawLayeredGraph(gCtx, graphCanvas, state.graph, {
      showGhost: el.lyrGtGhost.checked,
      highlightFp: Boolean(el.lyrFpHighlight && el.lyrFpHighlight.checked),
      gtSets,
      plannedPath: state.plannedPath,
      dijkstraCosts: state.dijkstraCosts,
      edgeWeights: state.edgeWeights,
      currentNode: state.currentNode,
      selectedNode: state.selectedNode,
      hoveredNode: state.hoveredNode,
      selectedEdge: state.selectedEdge,
      hoveredEdge: state.hoveredEdge,
    });
    if (el.graphFpBadge) {
      if (gtSets && state.graph.nodes.length) {
        const fpn = state.graphLayout.fpNodes || 0;
        const fpe = state.graphLayout.fpEdges || 0;
        el.graphFpBadge.classList.remove("hidden", "fp-badge-ok", "fp-badge-alert");
        if (fpn > 0 || fpe > 0) {
          el.graphFpBadge.classList.add("fp-badge-alert");
          el.graphFpBadge.textContent = `⚠ FP: +${fpn} nodi, +${fpe} archi`;
        } else {
          el.graphFpBadge.classList.add("fp-badge-ok");
          el.graphFpBadge.textContent = "✓ FP: 0";
        }
      } else {
        el.graphFpBadge.classList.add("hidden");
      }
    }
    drawPotentialChart();
  }

  function showTooltip(nodeId, clientX, clientY) {
    const nd = nodeById(nodeId);
    if (!nd) { el.tooltip.classList.add("hidden"); return; }
    const meta = state.nodeMeta[String(nodeId)] || {};
    const dp = meta.discovery_pose;
    const visTxt = nd.view.visible.length ? `{${nd.view.visible.map((o) => o.replace("OBJ_","")).join(", ")}}` : "∅";
    const gtSets = getGtComparisonSets();
    const isFp = Boolean(gtSets && !gtSets.nodeKeys.has(nd.view_key));
    el.tooltip.innerHTML =
      (isFp ? `<div style="color:#b91c1c;font-weight:800;margin-bottom:2px">⚠ FALSO POSITIVO (assente dal GT)</div>` : "") +
      `<b>Nodo ${escapeHtml(nd.letter)} (#${nd.id})</b><br>V = ${escapeHtml(visTxt)}<br>R = ${escapeHtml(formatRelations(nd.view))}<br>` +
      (isFp ? `<span style="color:#991b1b">${escapeHtml(describeFpDiff(nd, gtSets))}</span><br>` : "") +
      (dp ? `Posa gen.: x=${fmt(dp[0])}, y=${fmt(dp[1])}, θ=${fmt(radToDeg(dp[2]),1)}°` : "Posa gen.: —") +
      ` · Step ${meta.discovery_step ?? "—"} · Visite ${meta.visit_count ?? 1}`;
    const rect = worldCanvas.parentElement.getBoundingClientRect();
    el.tooltip.style.left = `${Math.min(rect.width - 250, Math.max(8, clientX - rect.left + 12))}px`;
    el.tooltip.style.top = `${Math.min(rect.height - 90, Math.max(8, clientY - rect.top + 12))}px`;
    el.tooltip.classList.remove("hidden");
  }

  // ------------------------------------------------------------------ TAB 1: WS & Events
  function applySnapshot(snap) {
    state.runId = snap.run_id || 0; state.status = snap.status || "idle"; state.mode = snap.mode || "explore";
    state.paused = !!snap.paused; state.phase = snap.phase || "idle";
    if (snap.config) {
      state.poseSource = snap.config.pose_source || "oracle";
      state.geometrySource = snap.config.geometry_source || "oracle";
      state.odomProfile = snap.config.odom_profile || "zero";
    }
    if (snap.world) { state.world = snap.world; if (!state.cam.userMoved) autoFitCam(state.cam, state.world, worldCanvas); }
    state.pose = snap.pose || null; state.currentNode = snap.current_node ?? null; state.currentLetter = snap.current_letter || "";
    state.odomPose = snap.odom_pose || null; state.odomTrajectory = snap.odom_trajectory || [];
    state.driftM = snap.drift_m ?? null; state.driftRad = snap.drift_rad ?? null; state.maxDriftM = snap.max_drift_m ?? null;
    state.semanticWallErrM = snap.semantic_wall_err_m ?? null; state.rangeScan = snap.range_scan || null; state.visualObs = snap.visual_obs || null;
    state.empiricalWalls = snap.empirical_walls || {};
    state.visible = snap.visible || []; state.step = snap.step || 0; state.collisions = snap.collisions || 0;
    state.potential = snap.potential ?? null; state.minClearance = snap.min_clearance ?? null;
    state.graph = snap.graph || { nodes: [], edges: [] }; state.nodeMeta = snap.node_meta || {};
    state.edgeCrossings = snap.edge_crossings || {}; state.trajectory = snap.trajectory || [];
    state.frontierCandidates = snap.frontier_candidates || [];
    state.plannedPath = snap.planned_path || []; state.gtComparison = snap.gt_comparison || null;
    state.dijkstraCosts = snap.dijkstra_costs || {}; state.edgeWeights = snap.edge_weights || {};
    state.activeNavEdge = snap.active_nav_edge || null; state.controllerPhase = snap.controller_phase || "";
    state.potentialHistory = snap.potential_history || [];
    state.hasUnsavedStaging = Boolean(snap.has_unsaved_staging);
    state.savedReplayRunId = snap.saved_replay_run_id || null;
    el.logBox.innerHTML = "";
    (snap.reasoning_log || []).forEach(appendReasoningEntry);
    syncButtons(); updateMetrics(); drawAllExplore();
    if (el.lyrWalls.checked) fetchExploreWalls();
    if (el.lyrGrad.checked) fetchExploreGradient();
  }

  function handleWsMessage(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === "snapshot") return applySnapshot(msg);
    if (msg.type === "world_init") {
      state.runId = msg.run_id;
      if (msg.config) {
        state.poseSource = msg.config.pose_source || "oracle";
        state.geometrySource = msg.config.geometry_source || "oracle";
        state.odomProfile = msg.config.odom_profile || "zero";
      }
      state.world = { room_bounds: msg.room_bounds, obstacles: msg.obstacles, objects: msg.objects, sensor_config: msg.sensor_config, robot_radius: msg.robot_radius, gt_ghost: msg.gt_ghost };
      state.pose = msg.start_pose; state.trajectory = []; state.empiricalWalls = {}; state.frontierCandidates = []; state.plannedPath = [];
      state.odomPose = null; state.odomTrajectory = []; state.driftM = null; state.driftRad = null; state.maxDriftM = null; state.semanticWallErrM = null; state.rangeScan = null; state.visualObs = null;
      state.dijkstraCosts = {}; state.edgeWeights = {}; state.activeNavEdge = null; state.controllerPhase = ""; state.potentialHistory = [];
      state.gradData = null; state.wallsOverlay = null;
      state.selectedNode = null; state.selectedEdge = null; state.areaData = null; state.areaCanvasSlice = null; state.areaCanvasS1 = null; state.edgeWallData = null;
      state.hasUnsavedStaging = false;
      if (el.nodeActionPill) el.nodeActionPill.classList.add("hidden");
      el.logBox.innerHTML = "";
      autoFitCam(state.cam, state.world, worldCanvas); drawAllExplore();
      if (el.lyrWalls.checked) fetchExploreWalls();
      return;
    }
    if (msg.type === "tick") {
      state.pose = msg.pose; state.step = msg.step; state.currentNode = msg.current_node; state.currentLetter = msg.current_letter;
      state.visible = msg.visible || []; state.phase = msg.phase || state.phase;
      state.potential = msg.potential ?? null; state.minClearance = msg.min_clearance ?? null; state.collisions = msg.collisions ?? state.collisions;
      if (state.mode === "nav" && state.potential !== null) {
        state.potentialHistory.push({ step: state.step, potential: state.potential, phase: state.controllerPhase || "align", node: state.currentNode });
        if (state.potentialHistory.length > 600) state.potentialHistory.shift();
      }
      if (msg.odom_pose !== undefined) state.odomPose = msg.odom_pose;
      if (msg.odom_trajectory_delta && msg.odom_trajectory_delta.length) state.odomTrajectory.push(...msg.odom_trajectory_delta);
      if (msg.drift_m !== undefined) state.driftM = msg.drift_m;
      if (msg.drift_rad !== undefined) state.driftRad = msg.drift_rad;
      if (msg.max_drift_m !== undefined) state.maxDriftM = msg.max_drift_m;
      if (msg.semantic_wall_err_m !== undefined) state.semanticWallErrM = msg.semantic_wall_err_m;
      if (msg.range_scan !== undefined) state.rangeScan = msg.range_scan;
      if (msg.visual_obs !== undefined) state.visualObs = msg.visual_obs;
      if (msg.frontier_candidates) state.frontierCandidates = msg.frontier_candidates;
      if (msg.planned_path) state.plannedPath = msg.planned_path;
      if (msg.trajectory_delta && msg.trajectory_delta.length) state.trajectory.push(...msg.trajectory_delta);
      updateMetrics(); if (state.activeView === "explore") drawAllExplore(); return;
    }
    if (msg.type === "graph_update") {
      state.graph = msg.graph || state.graph; state.nodeMeta = msg.node_meta || state.nodeMeta;
      state.edgeCrossings = msg.edge_crossings || state.edgeCrossings;
      if (msg.empirical_walls) state.empiricalWalls = msg.empirical_walls;
      if (msg.gt_comparison) state.gtComparison = msg.gt_comparison;
      updateMetrics(); if (state.activeView === "explore") drawAllExplore(); return;
    }
    if (msg.type === "reasoning") {
      state.phase = msg.phase || state.phase;
      const d = msg.details || {};
      if (d.cost_to_go) state.dijkstraCosts = d.cost_to_go;
      if (d.edge_weights) state.edgeWeights = d.edge_weights;
      if (msg.phase === "nav_edge" && d.u !== undefined && d.v !== undefined) {
        state.activeNavEdge = [d.u, d.v];
        if (el.lyrGrad.checked) fetchExploreGradient();
      }
      if (d.controller_phase) {
        state.controllerPhase = d.controller_phase;
        if (el.lyrGrad.checked && msg.phase === "nav_phase") fetchExploreGradient();
      }
      if (msg.phase === "nav_done" || msg.phase === "done") {
        state.activeNavEdge = null; state.controllerPhase = "";
      }
      appendReasoningEntry(msg);
      return;
    }
    if (msg.type === "gt_stats") {
      state.gtComparison = msg.gt_comparison; updateMetrics();
      if (state.status === "done") recordCompletedRun();
      return;
    }
    if (msg.type === "status") {
      state.status = msg.status || state.status; state.mode = msg.mode || state.mode; state.paused = !!msg.paused;
      if (msg.has_unsaved_staging !== undefined) state.hasUnsavedStaging = Boolean(msg.has_unsaved_staging);
      if (msg.saved_replay_run_id !== undefined) state.savedReplayRunId = msg.saved_replay_run_id;
      syncButtons(); if (msg.message) el.phaseText.textContent = msg.message;
      if (state.status === "done") recordCompletedRun();
      renderInspector();
    }
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;
    ws.onopen = () => { el.wsBadge.textContent = "● WS Live"; el.wsBadge.className = "pill pill-on"; };
    ws.onmessage = (ev) => { try { handleWsMessage(JSON.parse(ev.data)); } catch (_e) {} };
    ws.onclose = () => { el.wsBadge.textContent = "● Offline"; el.wsBadge.className = "pill pill-off"; setTimeout(connectWs, 1500); };
  }

  // Tab 1 pointer interactions
  worldCanvas.addEventListener("mousedown", (e) => {
    state.drag = { active: true, startX: e.clientX, startY: e.clientY, origCx: state.cam.cx, origCy: state.cam.cy, moved: false };
  });
  window.addEventListener("mousemove", (e) => {
    if (state.drag.active) {
      const dx = e.clientX - state.drag.startX, dy = e.clientY - state.drag.startY;
      if (Math.hypot(dx, dy) > 4) state.drag.moved = true;
      state.cam.cx = state.drag.origCx - dx / state.cam.scale;
      state.cam.cy = state.drag.origCy + dy / state.cam.scale;
      state.cam.userMoved = true;
      drawWorld();
    }
  });
  window.addEventListener("mouseup", () => { state.drag.active = false; state.sb.dragging = false; });

  worldCanvas.addEventListener("mousemove", (e) => {
    const rect = worldCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [wx, wy] = screenToWorldCam(state.cam, sx, sy, rect.width, rect.height);
    el.coords.textContent = `x: ${wx.toFixed(2)} m, y: ${wy.toFixed(2)} m`;
    if (state.drag.active) return;
    let hitNode = null, hitEdge = null;
    for (const [nid, p] of state.mapNodesPos.entries()) if (Math.hypot(sx - p.x, sy - p.y) <= 13) { hitNode = nid; break; }
    if (hitNode === null && el.lyrGraph.checked) {
      for (const edge of state.graph.edges) {
        const p1 = state.mapNodesPos.get(edge.u), p2 = state.mapNodesPos.get(edge.v);
        if (p1 && p2 && distToSegment(sx, sy, p1.x, p1.y, p2.x, p2.y) <= 6) { hitEdge = [edge.u, edge.v]; break; }
      }
    }
    const ch = hitNode !== state.hoveredNode || JSON.stringify(hitEdge) !== JSON.stringify(state.hoveredEdge);
    state.hoveredNode = hitNode; state.hoveredEdge = hitEdge;
    worldCanvas.style.cursor = hitNode !== null || hitEdge !== null ? "pointer" : "grab";
    if (hitNode !== null) showTooltip(hitNode, e.clientX, e.clientY); else el.tooltip.classList.add("hidden");
    if (ch) drawAllExplore();
  });
  worldCanvas.addEventListener("mouseleave", () => { state.hoveredNode = null; state.hoveredEdge = null; el.tooltip.classList.add("hidden"); drawAllExplore(); });
  worldCanvas.addEventListener("click", () => {
    if (state.drag.moved) return;
    if (state.hoveredNode !== null) selectNode(state.hoveredNode);
    else if (state.hoveredEdge !== null) selectEdge(state.hoveredEdge[0], state.hoveredEdge[1]);
  });
  worldCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = worldCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [wx0, wy0] = screenToWorldCam(state.cam, sx, sy, rect.width, rect.height);
    state.cam.scale = Math.max(15, Math.min(260, state.cam.scale * (e.deltaY < 0 ? 1.12 : 1 / 1.12)));
    const [wx1, wy1] = screenToWorldCam(state.cam, sx, sy, rect.width, rect.height);
    state.cam.cx += wx0 - wx1; state.cam.cy += wy0 - wy1; state.cam.userMoved = true; drawWorld();
  }, { passive: false });

  graphCanvas.addEventListener("mousemove", (e) => {
    const rect = graphCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    let hitNode = null, hitEdge = null;
    for (const [nid, p] of state.graphLayout.nodes.entries()) if (Math.hypot(sx - p.x, sy - p.y) <= p.r + 3) { hitNode = nid; break; }
    if (hitNode === null) for (const edge of state.graphLayout.edges) if (distToSegment(sx, sy, edge.x1, edge.y1, edge.x2, edge.y2) <= 6) { hitEdge = [edge.u, edge.v]; break; }
    const ch = hitNode !== state.hoveredNode || JSON.stringify(hitEdge) !== JSON.stringify(state.hoveredEdge);
    state.hoveredNode = hitNode; state.hoveredEdge = hitEdge;
    graphCanvas.style.cursor = hitNode !== null || hitEdge !== null ? "pointer" : "default";
    if (hitNode !== null) {
      const mp = state.mapNodesPos.get(hitNode), wr = worldCanvas.getBoundingClientRect();
      if (mp) showTooltip(hitNode, wr.left + mp.x, wr.top + mp.y);
    } else el.tooltip.classList.add("hidden");
    if (ch) drawAllExplore();
  });
  graphCanvas.addEventListener("mouseleave", () => { state.hoveredNode = null; state.hoveredEdge = null; el.tooltip.classList.add("hidden"); drawAllExplore(); });
  graphCanvas.addEventListener("click", () => {
    if (state.hoveredNode !== null) selectNode(state.hoveredNode);
    else if (state.hoveredEdge !== null) selectEdge(state.hoveredEdge[0], state.hoveredEdge[1]);
  });

  // Tab 1 controls
  el.btnStart.onclick = () => apiPost("/api/start", {
    backend: el.backend.value,
    n_objects: Number(el.nobj.value),
    layout: el.layout.value,
    seed: Number(el.seed.value),
    explorer: el.explorer.value,
    controller: el.controller.value,
    kinematics: el.kinematics.value,
    occlusion_3d: el.occ3d.checked,
    pose_source: el.poseSource ? el.poseSource.value : "odom",
    geometry_source: el.geomSource ? el.geomSource.value : "egocentric_image",
    odom_profile: "zero",
    noise_profile: el.noiseProfile ? el.noiseProfile.value : "none",
    filter_mode: el.filterMode ? el.filterMode.value : "none",
    max_visible_objects: el.kMax && el.kMax.value ? Number(el.kMax.value) : null,
    speed: SPEED_STEPS[Number(el.speed.value)],
  });
  el.btnPause.onclick = () => apiPost("/api/control", { action: state.paused ? "resume" : "pause" });
  el.btnStep1.onclick = () => apiPost("/api/control", { action: "step", steps: 1 });
  el.btnStep10.onclick = () => apiPost("/api/control", { action: "step", steps: 10 });
  el.btnStop.onclick = () => apiPost("/api/control", { action: "stop" });
  el.btnResetView.onclick = () => { autoFitCam(state.cam, state.world, worldCanvas); state.cam.userMoved = false; drawWorld(); };
  el.btnExport.onclick = () => {
    const a = document.createElement("a"); a.href = worldCanvas.toDataURL("image/png");
    a.download = `v3_${el.explorer.value}_${el.backend.value}_${el.nobj.value}obj.png`; a.click();
  };
  el.speed.oninput = () => {
    const i = Number(el.speed.value); el.speedLabel.textContent = SPEED_LABELS[i];
    apiPost("/api/control", { action: "speed", speed: SPEED_STEPS[i] });
  };

  // Compact node action pill in Tab 1
  if (el.napBtnNav) el.napBtnNav.onclick = () => { if (state.selectedNode !== null) triggerNavigate(state.selectedNode); };
  if (el.napBtnClose) el.napBtnClose.onclick = () => selectNode(null);
  if (el.napBtnTab2) el.napBtnTab2.onclick = () => loadCurrentIntoTab2();

  // Staging Save / Discard controls
  if (el.stagingSuffix) {
    el.stagingSuffix.addEventListener("input", () => {
      if (el.btnSaveStaged) el.btnSaveStaged.disabled = !el.stagingSuffix.value.trim();
    });
  }
  if (el.btnSaveStaged) {
    el.btnSaveStaged.onclick = async () => {
      const suffix = (el.stagingSuffix?.value || "").trim();
      if (!suffix) { alert("Inserisci un suffisso obbligatorio."); return; }
      const info = await apiPost("/api/live/save", { suffix });
      if (info && info.run_id) {
        if (el.stagingSuffix) el.stagingSuffix.value = "";
        state.hasUnsavedStaging = false;
        state.savedReplayRunId = info.run_id;
        syncButtons();
        el.phaseText.textContent = `Run salvata: ${info.run_id}`;
        await refreshReplayRuns(info.run_id);
        await refreshSandboxReplayList();
      }
    };
  }
  if (el.btnDiscardStaged) {
    el.btnDiscardStaged.onclick = async () => {
      if (!confirm("Scartare definitivamente questa run non salvata?")) return;
      try {
        await apiFetch("/api/live/discard", { method: "DELETE" });
        state.hasUnsavedStaging = false;
        syncButtons();
        el.phaseText.textContent = "Run di staging scartata.";
      } catch (err) { alert(err.message); }
    };
  }

  el.lyrWalls.onchange = () => { fetchExploreWalls(); };
  el.lyrGrad.onchange = () => { fetchExploreGradient(); };
  el.btnClearCmp.onclick = () => { state.runHistory = []; renderCompareTable(); };
  document.querySelectorAll(".tab-btn").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
  [el.lyrGraph, el.lyrTraj, el.lyrFov, el.lyrCamera, el.lyrEmpWalls, el.lyrOdom, el.lyrLidar, el.lyrFrontiers, el.lyrGtGhost, el.lyrFpHighlight].forEach((cb) => { if (cb) cb.onchange = drawAllExplore; });

  // ------------------------------------------------------------------ TAB 2: SANDBOX (COMPLETE GRAPH LAB)
  function stopSandboxAnim() {
    if (state.sb.animTimer) { clearInterval(state.sb.animTimer); state.sb.animTimer = null; }
    state.sb.animActive = false;
  }
  function stopSandboxSpin() {
    if (state.sb.spinTimer) { clearInterval(state.sb.spinTimer); state.sb.spinTimer = null; el.sbSpin.textContent = "▶ Giro 360°"; }
  }

  // Vector Dual-Midpoint Marching Squares multi-label borders (smooth Retina lines, zero stair-stepping)
  function sbBuildPartitionBorderSegments(grid, nx, ny, bounds) {
    const dx = (bounds.max_x - bounds.min_x) / Math.max(nx - 1, 1);
    const dy = (bounds.max_y - bounds.min_y) / Math.max(ny - 1, 1);
    const segs = [];
    for (let iy = 0; iy < ny - 1; iy++) {
      const y0 = bounds.min_y + iy * dy;
      const row0 = iy * nx;
      const row1 = row0 + nx;
      for (let ix = 0; ix < nx - 1; ix++) {
        const l00 = grid[row0 + ix];
        const l10 = grid[row0 + ix + 1];
        const l11 = grid[row1 + ix + 1];
        const l01 = grid[row1 + ix];
        if (l00 === l10 && l10 === l11 && l11 === l01) continue;
        const x0 = bounds.min_x + ix * dx;
        const pts = [];
        if (l00 !== l10) pts.push(x0 + 0.5 * dx, y0);            // bottom edge
        if (l10 !== l11) pts.push(x0 + dx, y0 + 0.5 * dy);       // right edge
        if (l01 !== l11) pts.push(x0 + 0.5 * dx, y0 + dy);       // top edge
        if (l00 !== l01) pts.push(x0, y0 + 0.5 * dy);            // left edge
        if (pts.length === 4) {
          segs.push(pts[0], pts[1], pts[2], pts[3]);
        } else if (pts.length >= 6) {
          const cx = x0 + 0.5 * dx;
          const cy = y0 + 0.5 * dy;
          for (let k = 0; k < pts.length; k += 2) {
            segs.push(pts[k], pts[k + 1], cx, cy);
          }
        }
      }
    }
    return new Float32Array(segs);
  }

  function sbBuildPartitionCanvases(part, curNode, selectedNodes) {
    if (!part || !part.label_grid_b64 || !part.nx || !part.ny) {
      state.sb.partitionCanvas = null;
      state.sb.partitionBorderSegs = null;
      state.sb.partitionBorderKey = "";
      state.sb.partitionGridU16 = null;
      state.sb.partitionCacheSig = "";
      return;
    }
    const sig = `${part.theta_deg}|${part.states.length}|${curNode}|${selectedNodes.join(",")}`;
    if (sig === state.sb.partitionCacheSig && state.sb.partitionCanvas) return;
    state.sb.partitionCacheSig = sig;

    const nx = part.nx, ny = part.ny;
    const grid = decodeU16B64(part.label_grid_b64);
    state.sb.partitionGridU16 = grid;
    const selSet = new Set(selectedNodes);
    const hasSel = selectedNodes.length > 0;

    // Color lookup table by label_idx (1..K) using Palopoli level-based tonal palette
    const maxIdx = part.states.reduce((m, s) => Math.max(m, s.label_idx), 0);
    const rLut = new Uint8Array(maxIdx + 1);
    const gLut = new Uint8Array(maxIdx + 1);
    const bLut = new Uint8Array(maxIdx + 1);
    const aLut = new Uint8Array(maxIdx + 1);
    part.states.forEach((s) => {
      const isCur = s.id === curNode;
      const isSel = selSet.has(s.id);
      const col = sbStateColor(s.id, s.level);
      let rgb = col.soft;
      let alpha = s.level === 0 ? 40 : 95;
      if (isCur) {
        rgb = col.vivid;
        alpha = s.level === 0 ? 108 : 158;
      } else if (isSel) {
        rgb = col.vivid;
        alpha = s.level === 0 ? 85 : 140;
      } else if (hasSel) {
        alpha = s.level === 0 ? 28 : 68;
      }
      rLut[s.label_idx] = rgb[0];
      gLut[s.label_idx] = rgb[1];
      bLut[s.label_idx] = rgb[2];
      aLut[s.label_idx] = alpha;
    });

    const cv = document.createElement("canvas");
    cv.width = nx; cv.height = ny;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(nx, ny);
    const d = img.data;
    for (let y = 0; y < ny; y++) {
      // y_order="asc": row 0 in buffer is bottom (min_y)
      const srcRow = ny - 1 - y;
      for (let x = 0; x < nx; x++) {
        const li = grid[srcRow * nx + x];
        if (li === 0 || li > maxIdx) continue;
        const p = (y * nx + x) * 4;
        d[p] = rLut[li];
        d[p + 1] = gLut[li];
        d[p + 2] = bLut[li];
        d[p + 3] = aLut[li];
      }
    }
    ctx.putImageData(img, 0, 0);
    state.sb.partitionCanvas = cv;

    const borderKey = `${part.theta_deg}|${nx}x${ny}|${part.states.length}`;
    if (borderKey !== state.sb.partitionBorderKey || !state.sb.partitionBorderSegs) {
      state.sb.partitionBorderKey = borderKey;
      state.sb.partitionBorderSegs = sbBuildPartitionBorderSegments(grid, nx, ny, part.bounds);
    }
  }

  function sbUpdateGradBar() {
    const sel = state.sb.selectedNodes;
    const data = state.sb.data;
    if (!data || sel.length === 0) {
      el.sbGradBar.classList.remove("has-sel", "has-edge");
      el.sbGradHint.classList.remove("hidden");
      el.sbGradActive.classList.add("hidden");
      el.sbTransCtrlsBar.classList.add("hidden");
      return;
    }
    el.sbGradHint.classList.add("hidden");
    el.sbGradActive.classList.remove("hidden");
    const n0 = nodeById(sel[0], data.graph);
    const l0 = n0 ? n0.letter : `#${sel[0]}`;
    if (sel.length === 1) {
      el.sbGradBar.classList.add("has-sel");
      el.sbGradBar.classList.remove("has-edge");
      el.sbTransCtrlsBar.classList.add("hidden");
      const selCol = sbStateColor(sel[0], n0 ? n0.level : 1);
      el.sbGradLabel.innerHTML = `Stato <span style="padding:0 6px;border-radius:999px;background:${sbRgbCss(selCol.vivid)};color:#fff;border:1.5px solid ${selCol.dark}">${escapeHtml(l0)}</span> — ∇Φ_${escapeHtml(l0)} (Centra)`;
      const adjCount = (data.graph.edges || []).filter((e) => e.u === sel[0] || e.v === sel[0]).length;
      el.sbGradInfo.textContent = `Clicca un vicino (${adjCount} in ambra) per aprire la porta`;
    } else {
      el.sbGradBar.classList.remove("has-sel");
      el.sbGradBar.classList.add("has-edge");
      el.sbTransCtrlsBar.classList.remove("hidden");
      const n1 = nodeById(sel[1], data.graph);
      const l1 = n1 ? n1.letter : `#${sel[1]}`;
      const gd = state.sb.gradData;
      el.sbGradLabel.innerHTML = `Transizione <b>${escapeHtml(l0)} → ${escapeHtml(l1)}</b>`;
      if (gd && gd.src_node === sel[0] && gd.dst_node === sel[1]) {
        if (gd.is_adjacent) {
          const wTxt = gd.gate_wall ? formatWall(gd.gate_wall) : "porta";
          el.sbGradInfo.textContent = `Porta diretta: ${wTxt}`;
        } else {
          el.sbGradInfo.textContent = `Cammino (${(gd.path_letters || []).join("→")}) • 1° passo: ${l0}→${gd.eff_dst_letter}`;
        }
      } else {
        el.sbGradInfo.textContent = "Calcolo gradiente…";
      }
    }
  }

  function selectSandboxState(nid) {
    if (nid === null || nid === undefined || nid < 0) {
      state.sb.selectedNodes = [];
    } else {
      const sel = state.sb.selectedNodes;
      if (sel.length === 0) state.sb.selectedNodes = [nid];
      else if (sel.length === 1) state.sb.selectedNodes = (sel[0] === nid) ? [] : [sel[0], nid];
      else state.sb.selectedNodes = [nid];
    }
    state.sb.animTrail = [];
    if (state.sb.selectedNodes.length >= 1 && !el.sbLyrGrad.checked) {
      el.sbLyrGrad.checked = true;
    }
    if (state.sb.data && state.sb.data.theta_partition) {
      sbBuildPartitionCanvases(state.sb.data.theta_partition, state.sb.data.current_node, state.sb.selectedNodes);
    }
    sbUpdateGradBar();
    fetchSandboxGradient();
    drawSandboxAll();
  }

  async function sandboxInit() {
    stopSandboxAnim();
    stopSandboxSpin();
    const isP3d = el.sbBackend.value === "panda3d";
    el.sbOcc3d.disabled = !isP3d; if (!isP3d) el.sbOcc3d.checked = false;
    el.sbNobj.max = isP3d ? "3" : "10";
    if (isP3d && Number(el.sbNobj.value) > 3) el.sbNobj.value = "3";
    const data = await apiPost("/api/sandbox/init", {
      backend: el.sbBackend.value,
      n_objects: Number(el.sbNobj.value),
      layout: el.sbLayout.value,
      seed: Number(el.sbSeed.value),
      occlusion_3d: el.sbOcc3d.checked,
    });
    if (!data) return;
    state.sb.initialized = true;
    state.sb.selectedNodes = [];
    state.sb.gradData = null;
    state.sb.lastGradKey = "";
    state.sb.animTrail = [];
    state.sb.partitionCacheSig = "";
    state.sb.partitionBorderKey = "";
    applySandboxData(data);
    sbUpdateGradBar();
    autoFitCam(state.sb.cam, data.world, sbCanvas);
    drawSandboxAll();
  }

  async function fetchSandboxGradient() {
    if (!state.sb.data) return;
    if (!el.sbLyrGrad.checked && state.sb.selectedNodes.length === 0) {
      state.sb.gradData = null;
      state.sb.lastGradKey = "";
      drawSandboxCanvas();
      return;
    }
    const sel = state.sb.selectedNodes;
    const thDeg = Math.round(radToDeg(state.sb.data.pose[2]));
    const gradKey = `${thDeg}|${sel.join(",")}|${sel.length === 0 ? state.sb.data.current_node : ""}`;
    if (gradKey === state.sb.lastGradKey && state.sb.gradData) {
      drawSandboxCanvas();
      return;
    }
    const qs = new URLSearchParams({ theta_deg: String(thDeg) });
    if (sel.length === 1) {
      qs.set("src_node", String(sel[0]));
      qs.set("stage", "centre");
    } else if (sel.length === 2) {
      qs.set("src_node", String(sel[0]));
      qs.set("dst_node", String(sel[1]));
      qs.set("stage", "open_gate");
    } else {
      qs.set("src_node", String(state.sb.data.current_node));
      qs.set("stage", "centre");
    }
    const r = await fetch(`/api/sandbox/gradient_field?${qs.toString()}`);
    if (!r.ok) return;
    const gd = await r.json();
    // Guard against stale async replies
    if (state.sb.selectedNodes.length !== sel.length || (sel.length && gd.src_node !== sel[0])) return;
    state.sb.gradData = gd;
    state.sb.lastGradKey = gradKey;
    sbUpdateGradBar();
    drawSandboxCanvas();
  }

  function sbUpdateLocalConeRays() {
    const ov = state.sb.wallsOverlay, data = state.sb.data;
    if (!ov || !data || !data.world || !data.world.sensor_config) return;
    const sc = data.world.sensor_config;
    if (sc.alpha >= Math.PI - 1e-6) return;
    const [px, py, th] = data.pose;
    ov.cone_rays = [
      { label: "Cono sin. [g_+=0]", origin: [px, py], end: [px + sc.r_max * Math.cos(th + sc.alpha), py + sc.r_max * Math.sin(th + sc.alpha)] },
      { label: "Cono des. [g_-=0]", origin: [px, py], end: [px + sc.r_max * Math.cos(th - sc.alpha), py + sc.r_max * Math.sin(th - sc.alpha)] },
    ];
  }

  async function fetchSandboxOverlays(forceWalls = false) {
    if (el.sbLyrWalls.checked) {
      if (!state.sb.wallsOverlay || forceWalls) {
        const r = await fetch("/api/sandbox/walls_overlay");
        if (r.ok) state.sb.wallsOverlay = await r.json();
      } else {
        sbUpdateLocalConeRays();
      }
    } else state.sb.wallsOverlay = null;
    if (el.sbLyrGrad.checked || state.sb.selectedNodes.length > 0) {
      await fetchSandboxGradient();
    } else {
      state.sb.gradData = null;
      state.sb.lastGradKey = "";
      drawSandboxCanvas();
    }
  }

  function applySandboxData(data) {
    // Preserve immutable graph & cached theta_partition across delta move payloads!
    const prev = state.sb.data;
    if (prev && !data.graph && prev.graph) data.graph = prev.graph;
    if (prev && data.theta_partition_unchanged && !data.theta_partition && prev.theta_partition) {
      data.theta_partition = prev.theta_partition;
    }
    state.sb.data = data;
    if (data.cell_area && data.cell_area.slice_b64) {
      state.sb.areaCanvas = decodeMaskToCanvas(data.cell_area.slice_b64, data.cell_area.nx, data.cell_area.ny, [46,102,178], 102);
    } else state.sb.areaCanvas = null;
    if (data.theta_partition && !data.theta_partition_unchanged) {
      sbBuildPartitionCanvases(data.theta_partition, data.current_node, state.sb.selectedNodes);
    } else if (data.theta_partition && prev && prev.current_node !== data.current_node) {
      sbBuildPartitionCanvases(data.theta_partition, data.current_node, state.sb.selectedNodes);
    }
    if (el.sbLyrWalls.checked || el.sbLyrGrad.checked || state.sb.selectedNodes.length > 0) {
      fetchSandboxOverlays(false);
    }

    const p = data.pose;
    const thDeg = Math.round(radToDeg(p[2]));
    el.sbCoords.textContent = `x: ${p[0].toFixed(2)} m, y: ${p[1].toFixed(2)} m, θ: ${thDeg}°`;
    el.sbThetaSlider.value = String(thDeg);
    el.sbThetaLbl.textContent = `${thDeg}°`;

    const vis = data.current_view.visible.length ? `{${data.current_view.visible.map((o) => o.replace("OBJ_","")).join(", ")}}` : "∅";
    const curRgb = sbStateRgb(data.current_node, data.current_view.visible.length);
    const nNodes = (data.graph && data.graph.nodes) ? data.graph.nodes.length : 0;
    const nEdges = (data.graph && data.graph.edges) ? data.graph.edges.length : 0;
    const nFib = (data.fibre_node_ids || []).length;
    const curCol = sbStateColor(data.current_node, data.current_view.visible.length);
    const graphTag = data.source_mode && data.source_mode !== "procedural" ? "Grafo Ricostruito" : "Grafo GT";
    const diffTxt = (data.gt_diff && data.source_mode !== "procedural")
      ? ` (GT: ${data.gt_diff.gt_nodes_count}N/${data.gt_diff.gt_edges_count}E, mancanti: ${data.gt_diff.missing_nodes_count}N/${data.gt_diff.missing_edges_count}E)`
      : "";
    el.sbStateCard.innerHTML =
      `<b>Stato <span style="padding:1px 7px;border-radius:999px;background:${sbRgbCss(curCol.vivid)};color:#ffffff;border:1.5px solid ${curCol.dark}">${escapeHtml(data.current_letter)}</span></b>` +
      `<span class="mono">V=${escapeHtml(vis)}</span>` +
      `<span class="mono">R=${escapeHtml(formatRelations(data.current_view))}</span>` +
      `<span class="muted mono" style="margin-left:auto;font-size:10px">${graphTag}: ${nNodes}N/${nEdges}E${diffTxt} • S¹: ${nFib} stati</span>` +
      (data.collided ? `<span style="color:#dc2626;font-weight:700">⚠ COLLISIONE</span>` : "");

    // Sync Tab 2 source / compare_gt / walls switch badges
    const isNonProc = data.source_mode && data.source_mode !== "procedural";
    if (el.sbSourceBadge) {
      el.sbSourceBadge.classList.toggle("hidden", !isNonProc);
      if (isNonProc) el.sbSourceBadge.textContent = `${data.source_mode === "replay" ? "Replay" : "Live"}: ${data.source_label || data.source_run_id || ""}`;
    }
    if (el.sbCompareGtWrap) el.sbCompareGtWrap.classList.toggle("hidden", !isNonProc);
    if (el.sbCompareGt) el.sbCompareGt.checked = Boolean(data.compare_gt);

    // Wall proximities bars
    el.sbProxList.innerHTML = (data.wall_proximities || []).slice(0, 10).map((it) => {
      const pct = Math.max(4, Math.min(100, (1 - Math.abs(it.dist) / 2.5) * 100));
      const col = it.category === "relation" ? PALETTE.red : PALETTE.blue;
      return `<div class="prox-row"><span style="flex:1">${escapeHtml(it.label)}</span>` +
        `<div class="prox-bar-wrap"><div class="prox-bar" style="width:${pct}%;background:${col}"></div></div>` +
        `<span class="mono" style="min-width:44px;text-align:right;font-weight:${Math.abs(it.dist)<0.25?700:400}">${it.dist>=0?"+":""}${it.dist.toFixed(2)}</span></div>`;
    }).join("");

    // Recent events
    el.sbEvtList.innerHTML = (data.recent_events || []).slice().reverse().map((ev) =>
      `<div class="evt-row"><b>${escapeHtml(ev.from_letter)} → ${escapeHtml(ev.to_letter)}</b> ` +
      `<span class="muted">(${ev.kind})</span> ${escapeHtml(formatWall(ev.wall))}</div>`
    ).join("") || `<span class="muted">Muovi il robot o avvia una transizione per generare attraversamenti.</span>`;

    // Flash banner if a wall was crossed in this exact move
    if (data.last_events && data.last_events.length) {
      const ev = data.last_events[data.last_events.length - 1];
      state.sb.lastCrossWall = ev.wall;
      el.sbFlash.textContent = `⚡ ${ev.from_letter} → ${ev.to_letter}: ${formatWall(ev.wall)} (${ev.kind})`;
      el.sbFlash.classList.remove("hidden");
      clearTimeout(state.sb.flashTimer);
      state.sb.flashTimer = setTimeout(() => { el.sbFlash.classList.add("hidden"); state.sb.lastCrossWall = null; drawSandboxCanvas(); }, 2000);
    }
    sbUpdateGradBar();
    drawSandboxAll();
  }

  async function sandboxMove(payload) {
    if (state.sb.animActive) stopSandboxAnim();
    if (state.sb.busy) { state.sb.pendingMove = payload; return; }
    state.sb.busy = true;
    try {
      const data = await apiPost("/api/sandbox/move", { ...payload, delta: true });
      if (data) applySandboxData(data);
    } finally {
      state.sb.busy = false;
      if (state.sb.pendingMove) {
        const nxt = state.sb.pendingMove; state.sb.pendingMove = null;
        sandboxMove(nxt);
      }
    }
  }

  async function runSandboxTransition() {
    if (state.sb.selectedNodes.length !== 2 || state.sb.busy) return;
    stopSandboxSpin();
    stopSandboxAnim();
    const [srcNode, dstNode] = state.sb.selectedNodes;
    el.sbBtnRunTrans.disabled = true;
    el.sbBtnRunTrans.textContent = "⏳ Calcolo…";
    state.sb.busy = true;
    try {
      const res = await apiPost("/api/sandbox/run_transition", {
        src_node: srcNode,
        dst_node: dstNode,
        controller: el.sbCtrlSelect.value,
        kinematics: el.sbKinSelect.value,
      });
      if (!res || !res.ok) return;
      const frames = res.frames || [];
      if (!frames.length) {
        applySandboxData(res.final_state);
        return;
      }
      state.sb.animActive = true;
      state.sb.animTrail = [];
      let idx = 0;
      el.sbBtnRunTrans.textContent = "⏸ Animazione…";
      state.sb.animTimer = setInterval(() => {
        if (!state.sb.animActive || idx >= frames.length) {
          stopSandboxAnim();
          el.sbBtnRunTrans.textContent = "▶ Avvia transizione";
          el.sbBtnRunTrans.disabled = false;
          applySandboxData(res.final_state);
          const msg = res.reached
            ? `✓ Transizione completata (${res.steps} step, ${res.collisions} col.${res.fallback_used ? ", fallback funnel" : ""})`
            : `⚠ Transizione interrotta (${res.steps} step, ${res.collisions} col.)`;
          el.sbFlash.textContent = msg;
          el.sbFlash.classList.remove("hidden");
          clearTimeout(state.sb.flashTimer);
          state.sb.flashTimer = setTimeout(() => el.sbFlash.classList.add("hidden"), 2600);
          return;
        }
        const f = frames[idx++];
        state.sb.animTrail.push(f);
        // Live update robot pose, current state badge, fibre needle, and graph
        state.sb.data.pose = f.pose;
        state.sb.data.current_node = f.node;
        state.sb.data.current_letter = f.letter;
        const thDeg = Math.round(radToDeg(f.pose[2]));
        el.sbCoords.textContent = `x: ${f.pose[0].toFixed(2)} m, y: ${f.pose[1].toFixed(2)} m, θ: ${thDeg}° • Φ=${f.potential.toFixed(2)}`;
        el.sbThetaSlider.value = String(thDeg);
        el.sbThetaLbl.textContent = `${thDeg}°`;
        drawSandboxAll();
      }, 28);
    } finally {
      state.sb.busy = false;
      if (!state.sb.animActive) {
        el.sbBtnRunTrans.disabled = false;
        el.sbBtnRunTrans.textContent = "▶ Avvia transizione";
      }
    }
  }

  function drawSandboxRadialSectors(ctx, cam, w, h, data) {
    const sectors = data.fibre_sectors || [];
    if (!sectors.length || !data.world || !data.world.sensor_config) return;
    const [px, py] = data.pose;
    const [rx, ry] = worldToScreenCam(cam, px, py, w, h);
    const rRad = Math.min(data.world.sensor_config.r_max * 0.90, data.world.sensor_config.r_max) * cam.scale;
    const selSet = new Set(state.sb.selectedNodes);
    const curNid = data.current_node;

    ctx.save();
    sectors.forEach((s) => {
      const a0 = -((s.start_deg * Math.PI) / 180);
      const a1 = -((s.end_deg * Math.PI) / 180);
      const isCur = s.node_id === curNid;
      const isSel = selSet.has(s.node_id);
      const col = sbStateColor(s.node_id, s.level);
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      // Canvas Y is down, so increasing math angle goes anticlockwise (true)
      ctx.arc(rx, ry, rRad, a0, a1, true);
      ctx.closePath();
      ctx.fillStyle = isCur
        ? sbRgbCss(col.vivid, s.level === 0 ? 0.46 : 0.62)
        : isSel
          ? sbRgbCss(col.vivid, 0.54)
          : sbRgbCss(col.soft, s.level === 0 ? 0.16 : 0.30);
      ctx.fill();
      ctx.strokeStyle = isSel ? PALETTE.red : isCur ? col.dark : "rgba(51,65,85,.42)";
      ctx.lineWidth = isCur ? 2.8 : isSel ? 2.2 : 1.0;
      ctx.stroke();

      if (s.span_deg >= 10) {
        const am = -((s.mid_deg * Math.PI) / 180);
        const lr = rRad * 0.72;
        const lx = rx + Math.cos(am) * lr;
        const ly = ry + Math.sin(am) * lr;
        ctx.fillStyle = isCur ? sbRgbCss(col.vivid) : isSel ? sbRgbCss(col.vivid) : "rgba(255,255,255,.90)";
        ctx.beginPath(); ctx.arc(lx, ly, isCur ? 10 : 9, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = isCur ? col.dark : isSel ? PALETTE.red : col.dark;
        ctx.lineWidth = isCur || isSel ? 2.0 : 1.1; ctx.stroke();
        ctx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a"; ctx.font = "bold 9.5px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(s.letter, lx, ly + 0.5);
      }
    });
    ctx.restore();
  }

  function drawSandboxCanvas() {
    const data = state.sb.data; if (!data) return;
    const { w, h, dpr } = fitCanvas(sbCanvas);
    sbCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawRoomBase(sbCtx, state.sb.cam, data.world, w, h);

    const sel = state.sb.selectedNodes;
    const selSet = new Set(sel);

    // 1. Multi-state simultaneous partition layer
    if (el.sbLyrArea.checked) {
      if (state.sb.lockMode === "lock_theta" && data.theta_partition && state.sb.partitionCanvas) {
        const pt = data.theta_partition;
        const b = pt.bounds;
        const [x1, y1] = worldToScreenCam(state.sb.cam, b.min_x, b.max_y, w, h);
        const [x2, y2] = worldToScreenCam(state.sb.cam, b.max_x, b.min_y, w, h);
        sbCtx.save();
        sbCtx.imageSmoothingEnabled = true;
        sbCtx.imageSmoothingQuality = "high";
        sbCtx.drawImage(state.sb.partitionCanvas, x1, y1, x2 - x1, y2 - y1);
        // Smooth HiDPI vector partition borders (Dual-Midpoint Marching Squares)
        const segs = state.sb.partitionBorderSegs;
        if (segs && segs.length) {
          sbCtx.strokeStyle = "rgba(51,65,85,.50)";
          sbCtx.lineWidth = 1.25;
          sbCtx.lineCap = "round";
          sbCtx.beginPath();
          for (let i = 0; i < segs.length; i += 4) {
            const [sx1, sy1] = worldToScreenCam(state.sb.cam, segs[i], segs[i + 1], w, h);
            const [sx2, sy2] = worldToScreenCam(state.sb.cam, segs[i + 2], segs[i + 3], w, h);
            sbCtx.moveTo(sx1, sy1);
            sbCtx.lineTo(sx2, sy2);
          }
          sbCtx.stroke();
        }
        sbCtx.restore();

        // Crisp state letter pills at internal centroids
        sbCtx.save();
        pt.states.forEach((s) => {
          const isCur = s.id === data.current_node;
          const isSel = selSet.has(s.id);
          const isSel0 = sel.length >= 1 && s.id === sel[0];
          const isSel1 = sel.length === 2 && s.id === sel[1];
          if (s.area_m2 < 0.08 && !isCur && !isSel) return;
          const col = sbStateColor(s.id, s.level);
          const [cx, cy] = worldToScreenCam(state.sb.cam, s.centroid[0], s.centroid[1], w, h);
          const pr = isCur || isSel ? 10.5 : 8.5;
          if (isCur) {
            sbCtx.fillStyle = sbRgbCss(col.vivid, 0.30);
            sbCtx.beginPath(); sbCtx.arc(cx, cy, pr + 4.5, 0, Math.PI * 2); sbCtx.fill();
          }
          sbCtx.fillStyle = isCur || isSel ? sbRgbCss(col.vivid) : "rgba(255,255,255,.90)";
          sbCtx.strokeStyle = isSel1 ? "#7f1d1d" : isSel0 ? "#1e3a8a" : col.dark;
          sbCtx.lineWidth = isCur || isSel ? 2.4 : 1.3;
          sbCtx.beginPath(); sbCtx.arc(cx, cy, pr, 0, Math.PI * 2); sbCtx.fill(); sbCtx.stroke();
          sbCtx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a";
          sbCtx.font = `bold ${isCur || isSel ? 10 : 9}px sans-serif`;
          sbCtx.textAlign = "center"; sbCtx.textBaseline = "middle";
          sbCtx.fillText(s.letter, cx, cy + 0.5);
        });
        sbCtx.restore();
      } else if (state.sb.lockMode === "lock_pos") {
        drawSandboxRadialSectors(sbCtx, state.sb.cam, w, h, data);
      }
    }

    // 2. Learned smooth Phi_beta = 0 boundaries — exact same colors/strokes as Tab 1!
    if (el.sbLyrBeta.checked) {
      const gd = state.sb.gradData;
      if (sel.length >= 1 && gd && gd.src_area && gd.src_area.bounds && gd.src_node === sel[0]) {
        drawSdfContour(sbCtx, state.sb.cam, w, h, gd.src_area.sdf_slice_b64, gd.src_area.nx, gd.src_area.ny, gd.src_area.bounds, "#1d4ed8", 2.5, []);
        drawSdfContour(sbCtx, state.sb.cam, w, h, gd.src_area.sdf_beta_b64, gd.src_area.nx, gd.src_area.ny, gd.src_area.bounds, "#7c3aed", 1.6, [5, 4]);
      } else if (data.cell_area && data.cell_area.bounds) {
        drawSdfContour(sbCtx, state.sb.cam, w, h, data.cell_area.sdf_slice_b64, data.cell_area.nx, data.cell_area.ny, data.cell_area.bounds, "#1d4ed8", 2.5, []);
        drawSdfContour(sbCtx, state.sb.cam, w, h, data.cell_area.sdf_beta_b64, data.cell_area.nx, data.cell_area.ny, data.cell_area.bounds, "#7c3aed", 1.6, [5, 4]);
      }
      if (sel.length === 2 && gd && gd.dst_area && gd.dst_area.bounds && gd.dst_node === sel[1]) {
        drawSdfContour(sbCtx, state.sb.cam, w, h, gd.dst_area.sdf_slice_b64, gd.dst_area.nx, gd.dst_area.ny, gd.dst_area.bounds, PALETTE.red, 2.3, []);
        drawSdfContour(sbCtx, state.sb.cam, w, h, gd.dst_area.sdf_beta_b64, gd.dst_area.nx, gd.dst_area.ny, gd.dst_area.bounds, PALETTE.nav, 1.6, [5, 4]);
      }
    }

    // Highlight shared gate door when 2 states are selected
    if (sel.length === 2 && state.sb.gradData && state.sb.gradData.edge_boundary) {
      drawEdgeBoundaryClean(sbCtx, state.sb.cam, data.world, w, h, state.sb.gradData.edge_boundary, 0, false);
    }

    // 3. Analytic walls (Smart Focus on current or selected state objects)
    if (el.sbLyrWalls.checked && state.sb.wallsOverlay) {
      const focusSet = new Set();
      if (sel.length > 0) {
        sel.forEach((sid) => {
          const nd = nodeById(sid, data.graph);
          if (nd && nd.view && nd.view.visible) nd.view.visible.forEach((o) => focusSet.add(o));
        });
      } else {
        const vis = (data.current_view && data.current_view.visible) || [];
        vis.forEach((o) => focusSet.add(o));
      }
      drawAllWallsOverlay(sbCtx, state.sb.cam, w, h, state.sb.wallsOverlay, focusSet.size ? focusSet : null);
    }

    // 4. Dense gradient vector field
    if (el.sbLyrGrad.checked && state.sb.gradData) {
      drawGradientField(sbCtx, state.sb.cam, w, h, state.sb.gradData);
    }

    // 5. Transition animation trail
    const trail = state.sb.animTrail || [];
    if (trail.length > 1) {
      sbCtx.save();
      for (let i = 1; i < trail.length; i++) {
        const p0 = trail[i - 1].pose, p1 = trail[i].pose;
        const ph = trail[i].phase;
        const [sx0, sy0] = worldToScreenCam(state.sb.cam, p0[0], p0[1], w, h);
        const [sx1, sy1] = worldToScreenCam(state.sb.cam, p1[0], p1[1], w, h);
        sbCtx.beginPath(); sbCtx.moveTo(sx0, sy0); sbCtx.lineTo(sx1, sy1);
        if (ph === "to_src") {
          sbCtx.strokeStyle = "rgba(59,130,246,.75)"; sbCtx.setLineDash([4, 3]); sbCtx.lineWidth = 2.0;
        } else if (ph === "cross") {
          sbCtx.strokeStyle = PALETTE.red; sbCtx.setLineDash([]); sbCtx.lineWidth = 3.2;
        } else {
          sbCtx.strokeStyle = PALETTE.blue; sbCtx.setLineDash([]); sbCtx.lineWidth = 2.4;
        }
        sbCtx.stroke();
      }
      sbCtx.setLineDash([]);
      sbCtx.restore();
    }

    if (el.sbLyrFov.checked && data.world && data.world.sensor_config) {
      let side = null;
      for (const wp of data.wall_proximities || []) {
        if ((wp.wall[0] === "cone_plus" || wp.wall[0] === "cone_minus") && Math.abs(wp.dist) < 0.25) {
          side = wp.wall[0] === "cone_plus" ? "plus" : "minus"; break;
        }
      }
      drawFovConeCam(sbCtx, state.sb.cam, w, h, data.pose, data.world.sensor_config, {
        fill: "rgba(46,102,178,.13)", stroke: "rgba(46,102,178,.82)", width: 1.9,
      }, side);
    }

    drawObjectsAndObstacles(sbCtx, state.sb.cam, data.world, w, h);
    drawRobotCam(sbCtx, state.sb.cam, w, h, data.pose, data.world.robot_radius);
  }

  function drawSandboxFibre() {
    const data = state.sb.data; if (!data) return;
    const { w, h, dpr } = fitCanvas(sbFibreCanvas);
    sfCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    sfCtx.fillStyle = "#fcfdff"; sfCtx.fillRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, rOut = Math.min(w, h) * 0.42, rIn = rOut * 0.54;
    const selSet = new Set(state.sb.selectedNodes);
    const curNid = data.current_node;
    const sectors = data.fibre_sectors || [];

    if (sectors.length) {
      sectors.forEach((s) => {
        const a0 = -((s.start_deg * Math.PI) / 180);
        const a1 = -((s.end_deg * Math.PI) / 180);
        const isCur = s.node_id === curNid;
        const isSel = selSet.has(s.node_id);
        sfCtx.beginPath();
        sfCtx.arc(cx, cy, rOut, a0, a1, true);
        sfCtx.arc(cx, cy, rIn, a1, a0, false);
        sfCtx.closePath();
        const col = sbStateColor(s.node_id, s.level);
        sfCtx.fillStyle = isCur
          ? sbRgbCss(col.vivid, s.level === 0 ? 0.78 : 0.88)
          : isSel
            ? sbRgbCss(col.vivid, 0.80)
            : sbRgbCss(col.soft, s.level === 0 ? 0.40 : 0.58);
        sfCtx.fill();
        sfCtx.strokeStyle = isCur ? col.dark : isSel ? PALETTE.red : "rgba(51,65,85,.42)";
        sfCtx.lineWidth = isCur ? 2.8 : isSel ? 2.2 : 0.9;
        sfCtx.stroke();

        if (s.span_deg >= 12) {
          const am = -((s.mid_deg * Math.PI) / 180);
          const rm = 0.5 * (rOut + rIn);
          sfCtx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a";
          sfCtx.font = `bold ${isCur ? 10.5 : 9.5}px sans-serif`;
          sfCtx.textAlign = "center"; sfCtx.textBaseline = "middle";
          sfCtx.fillText(s.letter, cx + Math.cos(am) * rm, cy + Math.sin(am) * rm);
        }
      });
    } else if (data.fibre_s1) {
      const bins = data.fibre_s1, step = (Math.PI * 2) / bins.length;
      bins.forEach((b) => {
        const a0 = -(b.deg * Math.PI) / 180;
        sfCtx.beginPath();
        sfCtx.arc(cx, cy, rOut, a0 - step / 2, a0 + step / 2, false);
        sfCtx.arc(cx, cy, rIn, a0 + step / 2, a0 - step / 2, true);
        sfCtx.closePath();
        sfCtx.fillStyle = sbRgbCss(sbStateRgb(b.node_id, b.level), 0.85);
        sfCtx.fill();
      });
    }

    // Pointer at current θ
    const th = data.pose[2];
    sfCtx.strokeStyle = PALETTE.red; sfCtx.lineWidth = 3;
    sfCtx.beginPath();
    sfCtx.moveTo(cx + Math.cos(th) * (rIn - 5), cy - Math.sin(th) * (rIn - 5));
    sfCtx.lineTo(cx + Math.cos(th) * (rOut + 8), cy - Math.sin(th) * (rOut + 8));
    sfCtx.stroke();
    sfCtx.fillStyle = "#1c2430"; sfCtx.font = "bold 11px sans-serif"; sfCtx.textAlign = "center"; sfCtx.textBaseline = "middle";
    sfCtx.fillText("Fibra S¹", cx, cy - 8);
    sfCtx.font = "bold 12px monospace"; sfCtx.fillStyle = PALETTE.red;
    sfCtx.fillText(`${Math.round(radToDeg(th))}°`, cx, cy + 7);
    sfCtx.font = "9px sans-serif"; sfCtx.fillStyle = "#64748b";
    sfCtx.fillText("clicca per θ", cx, cy + 21);
  }

  function drawSandboxAll() {
    if (!state.sb.data) return;
    const data = state.sb.data;
    drawSandboxCanvas();
    drawSandboxFibre();

    const sel = state.sb.selectedNodes;
    let neighSet = null;
    if (sel.length === 1) {
      neighSet = new Set();
      (data.graph.edges || []).forEach((e) => {
        if (e.u === sel[0]) neighSet.add(e.v);
        else if (e.v === sel[0]) neighSet.add(e.u);
      });
    }
    const hlNodes = (state.sb.lockMode === "lock_pos" && data.fibre_node_ids && data.fibre_node_ids.length)
      ? new Set(data.fibre_node_ids)
      : null;

    const gtGhostArg = (data.compare_gt && data.gt_diff && (data.gt_diff.missing_gt_nodes?.length || data.gt_diff.missing_gt_edges?.length))
      ? {
          missing_nodes: data.gt_diff.missing_gt_nodes || [],
          missing_edges: data.gt_diff.missing_gt_edges || [],
        }
      : null;
    state.sb.graphLayout = drawLayeredGraph(sgCtx, sbGraphCanvas, data.graph, {
      currentNode: data.current_node,
      selectedNode: sel.length >= 1 ? sel[0] : null,
      selectedNode2: sel.length === 2 ? sel[1] : null,
      selectedEdge: sel.length === 2 ? [sel[0], sel[1]] : null,
      highlightNodes: hlNodes,
      neighborNodes: neighSet,
      gtGhost: gtGhostArg,
      nodeColorFn: (rn) => {
        const col = sbStateColor(rn.id, rn.level !== undefined ? rn.level : rn.view.visible.length);
        return { soft: sbRgbCss(col.soft, 0.85), vivid: sbRgbCss(col.vivid), dark: col.dark };
      },
    });
  }

  // Sandbox map pointer controls: ALWAYS free motion + click selects state!
  function sbPickStateAtWorld(wx, wy) {
    const data = state.sb.data; if (!data) return null;
    if (state.sb.lockMode === "lock_theta" && data.theta_partition && state.sb.partitionGridU16) {
      const pt = data.theta_partition, b = pt.bounds;
      if (wx < b.min_x || wx > b.max_x || wy < b.min_y || wy > b.max_y) return null;
      const ix = Math.floor(((wx - b.min_x) / Math.max(b.max_x - b.min_x, 1e-9)) * pt.nx);
      const iy = Math.floor(((wy - b.min_y) / Math.max(b.max_y - b.min_y, 1e-9)) * pt.ny);
      if (ix < 0 || ix >= pt.nx || iy < 0 || iy >= pt.ny) return null;
      const li = state.sb.partitionGridU16[iy * pt.nx + ix];
      if (!li) return null;
      const st = pt.states.find((s) => s.label_idx === li);
      return st ? st.id : null;
    }
    if (state.sb.lockMode === "lock_pos" && data.fibre_sectors && data.fibre_sectors.length) {
      const angDeg = radToDeg(Math.atan2(wy - data.pose[1], wx - data.pose[0]));
      for (const s of data.fibre_sectors) {
        if ((angDeg >= s.start_deg && angDeg <= s.end_deg) || (angDeg - 360 >= s.start_deg && angDeg - 360 <= s.end_deg)) {
          return s.node_id >= 0 ? s.node_id : null;
        }
      }
    }
    return null;
  }

  sbCanvas.addEventListener("mousedown", (e) => {
    state.sb.dragging = true;
    state.sb.dragDownX = e.clientX;
    state.sb.dragDownY = e.clientY;
    state.sb.dragMoved = false;
  });
  sbCanvas.addEventListener("mousemove", (e) => {
    if (!state.sb.dragging || !state.sb.data) return;
    if (!state.sb.dragMoved && Math.hypot(e.clientX - state.sb.dragDownX, e.clientY - state.sb.dragDownY) < 4) return;
    state.sb.dragMoved = true;
    const rect = sbCanvas.getBoundingClientRect();
    const [wx, wy] = screenToWorldCam(state.sb.cam, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    if (e.shiftKey) {
      const p = state.sb.data.pose;
      sandboxMove({ mode: "set_pose", x: p[0], y: p[1], theta: Math.atan2(wy - p[1], wx - p[0]) });
    } else {
      sandboxMove({ mode: "set_pose", x: wx, y: wy, theta: null });
    }
  });
  sbCanvas.addEventListener("mouseup", (e) => {
    if (!state.sb.dragging) return;
    const wasMoved = state.sb.dragMoved;
    state.sb.dragging = false;
    if (!wasMoved && state.sb.data) {
      const rect = sbCanvas.getBoundingClientRect();
      const [wx, wy] = screenToWorldCam(state.sb.cam, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
      const nid = sbPickStateAtWorld(wx, wy);
      if (nid !== null) selectSandboxState(nid);
    }
  });

  // Sandbox Fibre S1 ring direct angle setting + hover tooltip
  function sbFibreAngleEvent(e, commit) {
    const data = state.sb.data; if (!data) return;
    const rect = sbFibreCanvas.getBoundingClientRect();
    const dx = (e.clientX - rect.left) - rect.width / 2;
    const dy = (rect.height / 2) - (e.clientY - rect.top);
    const th = Math.atan2(dy, dx);
    const deg = radToDeg(th);
    const sector = (data.fibre_sectors || []).find(
      (s) => (deg >= s.start_deg && deg <= s.end_deg) || (deg - 360 >= s.start_deg && deg - 360 <= s.end_deg)
    );
    if (sector) {
      el.sbFibreTip.textContent = `${Math.round(deg)}° → Stato ${sector.letter} (${sector.label})`;
      el.sbFibreTip.classList.remove("hidden");
    } else {
      el.sbFibreTip.classList.add("hidden");
    }
    if (commit) {
      const p = data.pose;
      sandboxMove({ mode: "set_pose", x: p[0], y: p[1], theta: th });
    }
  }
  sbFibreCanvas.addEventListener("mousedown", (e) => { state.sb.fibreDragging = true; sbFibreAngleEvent(e, true); });
  sbFibreCanvas.addEventListener("mousemove", (e) => { sbFibreAngleEvent(e, state.sb.fibreDragging); });
  sbFibreCanvas.addEventListener("mouseleave", () => { el.sbFibreTip.classList.add("hidden"); });
  window.addEventListener("mouseup", () => { state.sb.fibreDragging = false; });

  // Sandbox Mini-Graph click to select 1 state (∇Φ_u) or 2 states (u → v transition!)
  sbGraphCanvas.addEventListener("mousemove", (e) => {
    const rect = sbGraphCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    let hit = false;
    for (const [, p] of state.sb.graphLayout.nodes.entries()) {
      if (Math.hypot(sx - p.x, sy - p.y) <= p.r + 3) { hit = true; break; }
    }
    sbGraphCanvas.style.cursor = hit ? "pointer" : "default";
  });
  sbGraphCanvas.addEventListener("click", (e) => {
    const rect = sbGraphCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    for (const [nid, p] of state.sb.graphLayout.nodes.entries()) {
      if (Math.hypot(sx - p.x, sy - p.y) <= p.r + 4) {
        selectSandboxState(nid);
        return;
      }
    }
  });

  // Variable-lock toggle buttons (scoped strictly to #sb-lock-seg!)
  document.querySelectorAll("#sb-lock-seg .seg-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#sb-lock-seg .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.sb.lockMode = b.dataset.sbmode;
      if (state.sb.lockMode === "lock_theta") {
        el.sbMapTitle.textContent = "θ bloccato per partizione — Trascina (x,y), slider/Shift per cambiare θ, clicca uno stato";
      } else {
        el.sbMapTitle.textContent = "(x,y) bloccato per fibra S¹ — Ruota per stati sul posto, trascina per nuova fibra";
      }
      drawSandboxAll();
    };
  });

  // Tab 2 Source selector (Procedural vs Replay Salvato), Compare GT, and Walls GT/EKF switch
  async function refreshSandboxReplayList() {
    if (!el.sbReplaySelect) return;
    try {
      const res = await apiFetch("/api/replay/runs");
      const runs = res.runs || [];
      el.sbReplaySelect.innerHTML = runs.length
        ? runs.map((r) => `<option value="${escapeHtml(r.run_id)}">${escapeHtml(r.run_id)}</option>`).join("")
        : `<option value="">(nessuna run salvata)</option>`;
    } catch (_e) {}
  }

  async function applyLoadedSandbox(data) {
    if (!data) return;
    state.sb.initialized = true;
    state.sb.selectedNodes = [];
    state.sb.gradData = null;
    state.sb.lastGradKey = "";
    state.sb.animTrail = [];
    state.sb.partitionCacheSig = "";
    state.sb.partitionBorderKey = "";
    state.sb.wallsOverlay = data.walls_overlay || null;
    applySandboxData(data);
    sbUpdateGradBar();
    autoFitCam(state.sb.cam, data.world, sbCanvas);
    await fetchSandboxOverlays(true);
    drawSandboxAll();
  }

  async function loadCurrentIntoTab2() {
    try {
      let data = null;
      if (state.exploreMode === "replay" && state.replay.runId) {
        data = await apiPost("/api/sandbox/load_replay", { run_id: state.replay.runId });
      } else {
        data = await apiPost("/api/sandbox/load_live", {});
      }
      if (!data) return;
      switchMainView("sandbox");
      await applyLoadedSandbox(data);
    } catch (err) {
      alert(err.message || "Impossibile caricare in Tab 2.");
    }
  }

  if (el.btnLoadTab2) el.btnLoadTab2.onclick = loadCurrentIntoTab2;

  if (el.sbSourceSeg) {
    el.sbSourceSeg.querySelectorAll(".seg-btn").forEach((b) => {
      b.onclick = async () => {
        el.sbSourceSeg.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        const isRp = b.dataset.sbsource === "replay";
        if (el.sbProcControls) el.sbProcControls.classList.toggle("hidden", isRp);
        if (el.sbReplayControls) el.sbReplayControls.classList.toggle("hidden", !isRp);
        if (isRp) await refreshSandboxReplayList();
        else await sandboxInit();
      };
    });
  }
  if (el.sbReplayRefresh) el.sbReplayRefresh.onclick = refreshSandboxReplayList;
  if (el.sbReplayLoad) {
    el.sbReplayLoad.onclick = async () => {
      const rid = el.sbReplaySelect?.value;
      if (!rid) return;
      const d = await apiPost("/api/sandbox/load_replay", { run_id: rid });
      if (d) await applyLoadedSandbox(d);
    };
  }
  if (el.sbCompareGt) {
    el.sbCompareGt.onchange = async () => {
      const d = await apiPost("/api/sandbox/wall_source", { compare_gt: el.sbCompareGt.checked });
      if (d) {
        state.sb.wallsOverlay = d.walls_overlay || state.sb.wallsOverlay;
        applySandboxData(d);
        drawSandboxAll();
      }
    };
  }
  el.sbBackend.onchange = sandboxInit;
  el.sbNobj.onchange = sandboxInit;
  el.sbLayout.onchange = sandboxInit;
  el.sbSeed.onchange = sandboxInit;
  el.sbOcc3d.onchange = sandboxInit;
  el.sbReset.onclick = async () => {
    stopSandboxAnim(); stopSandboxSpin();
    const d = await apiPost("/api/sandbox/reset", {});
    if (d) {
      state.sb.selectedNodes = [];
      state.sb.gradData = null;
      state.sb.animTrail = [];
      state.sb.partitionCacheSig = "";
      state.sb.partitionBorderKey = "";
      applySandboxData(d);
    }
  };
  $("sb-rot-m15").onclick = () => sandboxMove({ mode: "rotate", dtheta_deg: -15 });
  $("sb-rot-m5").onclick = () => sandboxMove({ mode: "rotate", dtheta_deg: -5 });
  $("sb-rot-p5").onclick = () => sandboxMove({ mode: "rotate", dtheta_deg: 5 });
  $("sb-rot-p15").onclick = () => sandboxMove({ mode: "rotate", dtheta_deg: 15 });
  el.sbThetaSlider.oninput = () => {
    if (!state.sb.data) return;
    const deg = Number(el.sbThetaSlider.value); el.sbThetaLbl.textContent = `${deg}°`;
    const p = state.sb.data.pose;
    sandboxMove({ mode: "set_pose", x: p[0], y: p[1], theta: (deg * Math.PI) / 180 });
  };
  el.sbSpin.onclick = () => {
    if (state.sb.spinTimer) { stopSandboxSpin(); return; }
    let done = 0; el.sbSpin.textContent = "⏸ Stop";
    state.sb.spinTimer = setInterval(() => {
      if (done >= 360) { stopSandboxSpin(); return; }
      done += 12; sandboxMove({ mode: "rotate", dtheta_deg: 12 });
    }, 120);
  };
  $("sb-tr-m05").onclick = () => sandboxMove({ mode: "translate", dist: -0.5 });
  $("sb-tr-m02").onclick = () => sandboxMove({ mode: "translate", dist: -0.2 });
  $("sb-tr-p02").onclick = () => sandboxMove({ mode: "translate", dist: 0.2 });
  $("sb-tr-p05").onclick = () => sandboxMove({ mode: "translate", dist: 0.5 });
  el.sbBtnInvert.onclick = () => {
    if (state.sb.selectedNodes.length !== 2) return;
    state.sb.selectedNodes = [state.sb.selectedNodes[1], state.sb.selectedNodes[0]];
    state.sb.animTrail = [];
    sbUpdateGradBar();
    fetchSandboxGradient();
    drawSandboxAll();
  };
  el.sbBtnRunTrans.onclick = runSandboxTransition;
  el.sbBtnClearSel.onclick = () => selectSandboxState(null);
  [el.sbLyrArea, el.sbLyrBeta, el.sbLyrFov].forEach((c) => (c.onchange = drawSandboxCanvas));
  el.sbLyrWalls.onchange = fetchSandboxOverlays;
  el.sbLyrGrad.onchange = fetchSandboxOverlays;

  window.addEventListener("keydown", (e) => {
    if (state.activeView !== "sandbox" || !state.sb.data) return;
    if (e.key === "ArrowLeft" || e.key === "a") sandboxMove({ mode: "rotate", dtheta_deg: 8 });
    else if (e.key === "ArrowRight" || e.key === "d") sandboxMove({ mode: "rotate", dtheta_deg: -8 });
    else if (e.key === "ArrowUp" || e.key === "w") sandboxMove({ mode: "translate", dist: 0.25 });
    else if (e.key === "ArrowDown" || e.key === "s") sandboxMove({ mode: "translate", dist: -0.25 });
  });

  // ------------------------------------------------------------------ TAB 1: REPLAY MODE (by Subtask)
  function stopReplayPlay() {
    if (state.replay.playTimer) { clearInterval(state.replay.playTimer); state.replay.playTimer = null; }
    el.rpBtnPlay.textContent = "▶ Play";
  }

  async function refreshReplayRuns(preferRunId = null) {
    const res = await fetch("/api/replay/runs");
    if (!res.ok) return;
    const payload = await res.json();
    state.replay.runs = payload.runs || [];
    if (!state.replay.runs.length) {
      el.rpRunSelect.innerHTML = `<option value="">(nessuna run salvata)</option>`;
      el.rpSubtaskSelect.innerHTML = "";
      return;
    }
    el.rpRunSelect.innerHTML = state.replay.runs
      .map((r) => {
        const sp = r.spec || {};
        const sm = r.summary || {};
        const txt = `${r.label} [${sp.n_objects || "?"}obj ${sp.explorer || ""} F1=${fmt(sm.edge_f1, 2)}]`;
        return `<option value="${escapeHtml(r.run_id)}">${escapeHtml(txt)}</option>`;
      })
      .join("");
    const targetId = preferRunId || state.replay.runId || state.replay.runs[0].run_id;
    el.rpRunSelect.value = state.replay.runs.some((r) => r.run_id === targetId) ? targetId : state.replay.runs[0].run_id;
    await loadReplayRun(el.rpRunSelect.value);
  }

  async function loadReplayRun(runId) {
    if (!runId) return;
    stopReplayPlay();
    const res = await fetch(`/api/replay/run/${encodeURIComponent(runId)}`);
    if (!res.ok) return;
    const manifest = await res.json();
    state.replay.runId = manifest.run_id;
    state.replay.manifest = manifest;
    const subs = manifest.subtasks || [];
    el.rpSubtaskSelect.innerHTML = subs
      .map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.title)} (${s.frame_count} frame)</option>`)
      .join("");
    if (subs.length) await loadReplaySubtask(runId, subs[0].id);
  }

  async function loadReplaySubtask(runId, subtaskId) {
    stopReplayPlay();
    const res = await fetch(`/api/replay/run/${encodeURIComponent(runId)}/subtask/${encodeURIComponent(subtaskId)}`);
    if (!res.ok) return;
    const data = await res.json();
    state.replay.subtaskId = subtaskId;
    state.replay.subtaskData = data;
    state.replay.events = data.events || [];
    state.replay.frameIndices = [];
    state.replay.events.forEach((ev, idx) => {
      if (ev.type === "frame") state.replay.frameIndices.push(idx);
    });
    const maxC = Math.max(0, state.replay.frameIndices.length - 1);
    el.rpScrubber.max = String(maxC);
    el.rpScrubber.value = "0";
    state.world = data.world;
    state.poseSource = (data.spec && data.spec.pose_source) || "oracle";
    state.geometrySource = (data.spec && data.spec.geometry_source) || "oracle";
    state.odomProfile = (data.spec && data.spec.odom_profile) || "zero";
    state.gtComparison = data.gt_comparison || null;
    state.selectedNode = null; state.selectedEdge = null;
    if (el.nodeActionPill) el.nodeActionPill.classList.add("hidden");
    autoFitCam(state.cam, state.world, worldCanvas);
    seekReplayFrame(0);
    if (el.lyrWalls.checked) fetchExploreWalls();
  }

  function seekReplayFrame(cursorIdx) {
    const fIdxs = state.replay.frameIndices;
    const data = state.replay.subtaskData;
    if (!data || !fIdxs.length) return;
    const c = Math.max(0, Math.min(fIdxs.length - 1, cursorIdx));
    state.replay.cursor = c;
    el.rpScrubber.value = String(c);
    el.rpFrameLbl.textContent = `${c + 1}/${fIdxs.length}`;

    const cp = data.initial_checkpoint || {};
    state.pose = cp.pose ? [...cp.pose] : [0, 0, 0];
    state.currentNode = cp.current_node ?? null;
    state.currentLetter = cp.current_letter || "";
    state.visible = cp.visible || [];
    state.graph = cp.graph ? JSON.parse(JSON.stringify(cp.graph)) : { nodes: [], edges: [] };
    if (!state.graph.nodes) state.graph.nodes = [];
    if (!state.graph.edges) state.graph.edges = [];
    const nodeIdxMap = new Map();
    const edgeIdxMap = new Map();
    const rebuildGraphMaps = () => {
      nodeIdxMap.clear();
      edgeIdxMap.clear();
      (state.graph.nodes || []).forEach((n, idx) => nodeIdxMap.set(Number(n.id), idx));
      (state.graph.edges || []).forEach((e, idx) => {
        const lo = Math.min(Number(e.u), Number(e.v));
        const hi = Math.max(Number(e.u), Number(e.v));
        edgeIdxMap.set(`${lo}-${hi}`, idx);
      });
    };
    rebuildGraphMaps();
    state.nodeMeta = cp.node_meta ? JSON.parse(JSON.stringify(cp.node_meta)) : {};
    state.edgeCrossings = cp.edge_crossings ? JSON.parse(JSON.stringify(cp.edge_crossings)) : {};
    state.empiricalWalls = (state.replay.manifest && state.replay.manifest.final_empirical_walls) ? state.replay.manifest.final_empirical_walls : {};
    state.odomPose = cp.odom_pose_world ? [...cp.odom_pose_world] : null;
    state.odomTrajectory = state.odomPose ? [{ x: state.odomPose[0], y: state.odomPose[1] }] : [];
    state.driftM = cp.drift_m ?? null;
    state.driftRad = null;
    state.maxDriftM = cp.max_drift_m ?? (cp.drift_m ?? null);
    state.semanticWallErrM = cp.semantic_wall_err_m ?? null;
    state.rangeScan = null;
    state.visualObs = null;
    state.collisions = cp.collisions || 0;
    state.trajectory = [];
    state.potentialHistory = [];
    state.frontierCandidates = [];
    state.plannedPath = [];
    state.activeNavEdge = null;
    state.controllerPhase = "";
    el.logBox.innerHTML = "";

    const endEvIdx = fIdxs[c];
    for (let i = 0; i <= endEvIdx; i++) {
      const ev = state.replay.events[i];
      if (!ev) continue;
      if (ev.type === "frame") {
        state.pose = ev.pose;
        state.step = ev.step;
        state.currentNode = ev.node;
        state.currentLetter = ev.letter || "";
        state.visible = ev.visible || [];
        state.phase = ev.phase || "replay";
        state.potential = ev.potential ?? null;
        state.minClearance = ev.min_clearance ?? null;
        if (ev.collided) state.collisions += 1;
        if (ev.controller_phase) state.controllerPhase = ev.controller_phase;
        if (ev.planned_path) state.plannedPath = ev.planned_path;
        if (ev.odom_pose_world) {
          state.odomPose = ev.odom_pose_world;
          state.odomTrajectory.push({ x: ev.odom_pose_world[0], y: ev.odom_pose_world[1] });
        }
        if (ev.drift_m !== undefined) {
          state.driftM = ev.drift_m;
          state.maxDriftM = state.maxDriftM === null ? ev.drift_m : Math.max(state.maxDriftM, ev.drift_m);
        }
        if (ev.semantic_wall_err_m !== undefined) state.semanticWallErrM = ev.semantic_wall_err_m;
        if (ev.range_scan) state.rangeScan = ev.range_scan;
        if (ev.visual_obs) state.visualObs = ev.visual_obs;
        if (ev.frontier_candidates) state.frontierCandidates = ev.frontier_candidates;
        state.trajectory.push({ x: ev.pose[0], y: ev.pose[1], phase: ev.phase === "nav" ? "nav" : "explore", collided: !!ev.collided });
        if (ev.phase === "nav" && ev.potential !== undefined) {
          state.potentialHistory.push({ step: ev.step, potential: ev.potential, phase: ev.controller_phase || "align", node: ev.node });
        }
      } else if (ev.type === "graph_delta") {
        if (ev.node) {
          const nid = Number(ev.node.id);
          if (nodeIdxMap.has(nid)) state.graph.nodes[nodeIdxMap.get(nid)] = ev.node;
          else {
            nodeIdxMap.set(nid, state.graph.nodes.length);
            state.graph.nodes.push(ev.node);
          }
        }
        if (ev.edge) {
          const lo = Math.min(Number(ev.edge.u), Number(ev.edge.v));
          const hi = Math.max(Number(ev.edge.u), Number(ev.edge.v));
          const ek = `${lo}-${hi}`;
          if (edgeIdxMap.has(ek)) state.graph.edges[edgeIdxMap.get(ek)] = ev.edge;
          else {
            edgeIdxMap.set(ek, state.graph.edges.length);
            state.graph.edges.push(ev.edge);
          }
        }
        if (ev.node_meta && ev.node_id !== undefined) {
          state.nodeMeta[String(ev.node_id)] = ev.node_meta;
        }
        if (ev.edge_key && ev.crossing) {
          if (!state.edgeCrossings[ev.edge_key]) state.edgeCrossings[ev.edge_key] = [];
          if (state.edgeCrossings[ev.edge_key].length < 40) state.edgeCrossings[ev.edge_key].push(ev.crossing);
        }
      } else if (ev.type === "graph_update") {
        state.graph = ev.graph || state.graph;
        if (!state.graph.nodes) state.graph.nodes = [];
        if (!state.graph.edges) state.graph.edges = [];
        rebuildGraphMaps();
        state.nodeMeta = ev.node_meta || state.nodeMeta;
        state.edgeCrossings = ev.edge_crossings || state.edgeCrossings;
      } else if (ev.type === "reasoning") {
        appendReasoningEntry(ev);
      }
    }
    el.banner.classList.remove("hidden");
    el.banner.textContent = `⏪ Replay: ${data.subtask.title} (${c + 1}/${fIdxs.length})`;
    updateMetrics();
    drawAllExplore();
  }

  function setExploreMode(mode) {
    state.exploreMode = mode === "replay" ? "replay" : "live";
    document.querySelectorAll("#exp-mode-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.expmode === state.exploreMode));
    const isRp = state.exploreMode === "replay";
    el.liveControlsGroup.classList.toggle("hidden", isRp);
    el.liveActionsGroup.classList.toggle("hidden", isRp);
    el.replayControlsGroup.classList.toggle("hidden", !isRp);
    if (isRp) {
      refreshReplayRuns();
    } else {
      stopReplayPlay();
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ cmd: "snapshot" }));
      }
    }
  }

  document.querySelectorAll("#exp-mode-seg .seg-btn").forEach((b) => {
    b.onclick = () => setExploreMode(b.dataset.expmode);
  });
  el.rpRunSelect.onchange = () => loadReplayRun(el.rpRunSelect.value);
  el.rpSubtaskSelect.onchange = () => loadReplaySubtask(state.replay.runId, el.rpSubtaskSelect.value);
  el.rpBtnRefresh.onclick = () => refreshReplayRuns(state.replay.runId);
  el.rpBtnRename.onclick = async () => {
    if (!state.replay.runId || !state.replay.manifest) return;
    const newLbl = prompt("Nuovo suffisso per questa run (YYYYMMDD_HHMMSS preservato):", state.replay.manifest.label);
    if (!newLbl || !newLbl.trim()) return;
    const info = await apiPost("/api/replay/rename", { run_id: state.replay.runId, new_label: newLbl.trim() });
    if (info && info.run_id) await refreshReplayRuns(info.run_id);
  };
  if (el.rpBtnDelete) {
    el.rpBtnDelete.onclick = async () => {
      if (!state.replay.runId) return;
      if (!confirm(`Eliminare definitivamente la run '${state.replay.runId}'?`)) return;
      try {
        await apiFetch(`/api/replay/run/${encodeURIComponent(state.replay.runId)}`, { method: "DELETE" });
        state.replay.runId = null;
        state.replay.manifest = null;
        await refreshReplayRuns();
        await refreshSandboxReplayList();
      } catch (err) { alert(err.message); }
    };
  }
  el.rpBtnReset.onclick = () => { stopReplayPlay(); seekReplayFrame(0); };
  el.rpBtnBack10.onclick = () => { stopReplayPlay(); seekReplayFrame(state.replay.cursor - 10); };
  el.rpBtnBack1.onclick = () => { stopReplayPlay(); seekReplayFrame(state.replay.cursor - 1); };
  el.rpBtnFwd1.onclick = () => { stopReplayPlay(); seekReplayFrame(state.replay.cursor + 1); };
  el.rpBtnFwd10.onclick = () => { stopReplayPlay(); seekReplayFrame(state.replay.cursor + 10); };
  el.rpScrubber.oninput = () => { stopReplayPlay(); seekReplayFrame(Number(el.rpScrubber.value)); };
  el.rpBtnPlay.onclick = () => {
    if (state.replay.playTimer) return stopReplayPlay();
    el.rpBtnPlay.textContent = "⏸ Pausa";
    state.replay.playTimer = setInterval(() => {
      if (state.replay.cursor >= state.replay.frameIndices.length - 1) return stopReplayPlay();
      seekReplayFrame(state.replay.cursor + 1);
    }, 55);
  };

  // ------------------------------------------------------------------ boot
  function syncOcc3dState() {
    const isP3d = el.backend.value === "panda3d";
    el.occ3d.disabled = !isP3d; if (!isP3d) el.occ3d.checked = false;
    el.nobj.max = isP3d ? "3" : "10";
    if (isP3d && Number(el.nobj.value) > 3) el.nobj.value = "3";
  }
  function syncLocalControls(autoPairGeom = false) {
    if (!el.poseSource || !el.geomSource) return;
    if (autoPairGeom) {
      el.geomSource.value = el.poseSource.value === "odom" ? "egocentric_image" : "oracle";
    }
    const isOdom = el.poseSource.value === "odom";
    const isEgo = el.geomSource.value === "egocentric_image";
    const isLocalAny = isOdom || isEgo;
    if (autoPairGeom && isOdom && el.explorer.value !== "egocentric_frontier") {
      el.explorer.value = "egocentric_frontier";
    }
    const oracleOpt = Array.from(el.explorer.options).find((o) => o.value === "oracle_upper_bound");
    if (oracleOpt) {
      oracleOpt.disabled = isLocalAny;
      if (isLocalAny && el.explorer.value === "oracle_upper_bound") {
        el.explorer.value = "egocentric_frontier";
        el.phaseText.textContent = "Modalità Egocentrica: 'Oracle Upper Bound' disabilitato → selezionato Egocentric Frontier.";
      }
    }
  }
  if (el.poseSource) el.poseSource.onchange = () => syncLocalControls(true);
  if (el.geomSource) el.geomSource.onchange = () => syncLocalControls(false);
  if (el.explorer) el.explorer.onchange = () => {
    if (!el.poseSource || !el.geomSource) return;
    if (el.explorer.value === "egocentric_frontier") {
      if (el.poseSource.value === "oracle" && el.geomSource.value === "oracle") {
        el.poseSource.value = "odom";
        el.geomSource.value = "egocentric_image";
      }
    } else if (el.explorer.value === "nbv_set_cover" || el.explorer.value === "oracle_upper_bound") {
      el.poseSource.value = "oracle";
      el.geomSource.value = "oracle";
    }
    syncLocalControls(false);
  };
  syncLocalControls(false);

  el.backend.onchange = syncOcc3dState; syncOcc3dState();
  window.addEventListener("resize", () => {
    if (state.activeView === "explore") { if (!state.cam.userMoved && state.world) autoFitCam(state.cam, state.world, worldCanvas); drawAllExplore(); }
    else if (state.activeView === "sandbox" && state.sb.data) { autoFitCam(state.sb.cam, state.sb.data.world, sbCanvas); drawSandboxAll(); }
  });

  loadUiConfig().then((cfg) => {
    if (cfg && cfg.palette) {
      applyPaletteConfig(PALETTE, cfg.palette);
      if (cfg.palette.empty_color) SB_EMPTY_COLOR = cfg.palette.empty_color;
      if (Array.isArray(cfg.palette.state_palette) && cfg.palette.state_palette.length) {
        SB_STATE_PALETTE = cfg.palette.state_palette;
      }
      drawAllExplore();
    }
    if (cfg && cfg.sensor && el.kMax) {
      const kv = cfg.sensor.max_visible_objects;
      el.kMax.value = kv && Number(kv) > 0 ? String(kv) : "";
    }
    if (cfg && cfg.odometry && Array.isArray(cfg.odometry.profiles) && el.odomProfile) {
      const prev = el.odomProfile.value;
      el.odomProfile.innerHTML = cfg.odometry.profiles
        .map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`)
        .join("");
      if (cfg.odometry.profiles.includes(prev)) el.odomProfile.value = prev;
      else if (cfg.odometry.default_profile) el.odomProfile.value = cfg.odometry.default_profile;
    }
  });
  // Wire Charts Modal & Batch Modal (ES modules)
  const chartsModal = createChartsModal({
    apiFetch,
    getPalette: () => ({ palopoli_blue: PALETTE.blue, idra_red: PALETTE.red }),
    getActiveContext: () => ({
      mode: "single",
      runId: state.exploreMode === "replay" && state.replay.runId ? state.replay.runId : "__live__",
    }),
  });
  const batchModal = createBatchModal({
    apiFetch,
    onBatchSaved: async (suite) => {
      el.phaseText.textContent = `Batch salvato: ${suite.suite_id} (${suite.n_runs} run)`;
      await refreshReplayRuns();
      await refreshSandboxReplayList();
      chartsModal.refreshRuns();
    },
    onOpenBatchCharts: (suiteId) => {
      chartsModal.open({ mode: "suite", sourceId: suiteId, tab: "versions" });
    },
    onStatusChange: (st) => {
      if (!el.btnOpenBatch) return;
      el.btnOpenBatch.textContent = st && st.state === "running"
        ? `🧪 Batch ${st.completed}/${st.total}`
        : "🧪 Batch";
    },
  });
  if (el.btnOpenCharts) el.btnOpenCharts.onclick = () => chartsModal.open();
  if (el.btnOpenBatch) el.btnOpenBatch.onclick = () => batchModal.open();

  connectWs();
  drawAllExplore();
})();
