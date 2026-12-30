/* Interactive Canvas/DOM Charts & Benchmark Modal (zero CDN dependencies) */

export function createChartsModal({ apiFetch, getPalette, getActiveContext, onSelectReplay }) {
  const modal = document.getElementById("charts-modal");
  if (!modal) {
    return { open: () => {}, close: () => {}, refreshRuns: () => {} };
  }

  const els = {
    close: document.getElementById("cm-close"),
    modeSeg: document.getElementById("cm-mode-seg"),
    sourceSel: document.getElementById("cm-source-select"),
    refreshBtn: document.getElementById("cm-refresh"),
    exportPng: document.getElementById("cm-export-png"),
    tabs: modal.querySelectorAll(".cm-tab"),
    panes: modal.querySelectorAll(".cm-pane"),
    subtitle: document.getElementById("cm-subtitle"),
    tooltip: document.getElementById("cm-tooltip"),
    // Tab 0: Overview (2x2)
    ovCurve: document.getElementById("cm-ov-curve"),
    ovGt: document.getElementById("cm-ov-gt"),
    ovDrift: document.getElementById("cm-ov-drift"),
    ovVer: document.getElementById("cm-ov-ver"),
    ovKpis: document.getElementById("cm-ov-kpis"),
    // Tab 1: Discovery curve
    cvCurve: document.getElementById("cm-cv-curve"),
    curveLegend: document.getElementById("cm-curve-legend"),
    curveNote: document.getElementById("cm-curve-note"),
    // Tab 2: GT error & Wall error
    cvGtBars: document.getElementById("cm-cv-gt"),
    cvDrift: document.getElementById("cm-cv-drift"),
    wallCards: document.getElementById("cm-wall-cards"),
    wallTableWrap: document.getElementById("cm-wall-table-wrap"),
    // Tab 3: Stages & Run Comparison
    cmpScopeSeg: document.getElementById("cm-cmp-scope"),
    verBackend: document.getElementById("cm-ver-backend"),
    verNobj: document.getElementById("cm-ver-nobj"),
    verExplorer: document.getElementById("cm-ver-explorer"),
    runPickerWrap: document.getElementById("cm-run-picker-wrap"),
    runPickerList: document.getElementById("cm-run-picker-list"),
    pickClear: document.getElementById("cm-pick-clear"),
    pickRun: document.getElementById("cm-pick-run"),
    cvVerF1: document.getElementById("cm-cv-ver-f1"),
    cvVerNav: document.getElementById("cm-cv-ver-nav"),
    cvVerErr: document.getElementById("cm-cv-ver-err"),
    cvVerTime: document.getElementById("cm-cv-ver-time"),
    verTableWrap: document.getElementById("cm-ver-table-wrap"),
    // Tab 4: Standard Report v3.0
    reportTableWrap: document.getElementById("cm-report-table-wrap"),
    drilldownWrap: document.getElementById("cm-drilldown-wrap"),
  };

  const local = {
    mode: "single", // "single" | "suite"
    activeTab: "overview",
    cmpScope: "store", // "store" | "suite" | "runs"
    sourceId: "__live__",
    data: null,
    versionsData: null,
    compareRunsData: null,
    selectedRunIds: new Set(),
    runs: [],
    suites: [],
    hoverTargets: new WeakMap(),
  };

  function colors() {
    const p = (getPalette && getPalette()) || {};
    return {
      blue: p.palopoli_blue || "#2e66b2",
      red: p.idra_red || "#c8102e",
      emerald: "#0f766e",
      amber: "#d97706",
      purple: "#7c3aed",
      slate: "#475569",
      muted: "#64748b",
      grid: "#e2e8f0",
      bg: "#ffffff",
      text: "#1c2430",
    };
  }

  function setupCanvas(cv, minH = 230) {
    if (!cv) return null;
    const rect = cv.parentElement.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width - 4));
    const h = Math.max(minH, Math.floor(cv.dataset.h ? Number(cv.dataset.h) : minH));
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.floor(w * dpr);
    cv.height = Math.floor(h * dpr);
    cv.style.width = `${w}px`;
    cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = colors().bg;
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtBundle(b, digits = 3, suffix = "") {
    if (!b || b.mean === undefined || b.mean === null) return "—";
    const m = Number(b.mean).toFixed(digits);
    const s = Number(b.std || 0).toFixed(digits);
    if ((b.n || 1) <= 1) return `${m}${suffix}`;
    return `${m} ± ${s}${suffix}`;
  }

  function showTip(cv, e, html) {
    const tip = els.tooltip;
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const mRect = modal.querySelector(".modal-box").getBoundingClientRect();
    const x = Math.min(mRect.width - 230, Math.max(10, e.clientX - mRect.left + 12));
    const y = Math.min(mRect.height - 80, Math.max(10, e.clientY - mRect.top + 12));
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTip() {
    if (els.tooltip) els.tooltip.classList.add("hidden");
  }

  function attachHover(cv) {
    if (!cv || cv._cmHoverBound) return;
    cv._cmHoverBound = true;
    cv.addEventListener("mousemove", (e) => {
      const targets = local.hoverTargets.get(cv);
      if (!targets || !targets.length) {
        hideTip();
        return;
      }
      const rect = cv.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let best = null;
      let bestD = Infinity;
      for (const t of targets) {
        if (t.kind === "rect") {
          if (mx >= t.x && mx <= t.x + t.w && my >= t.y && my <= t.y + t.h) {
            best = t;
            bestD = 0;
            break;
          }
        } else {
          const d = Math.abs(mx - t.x);
          if (d < 22 && d < bestD) {
            best = t;
            bestD = d;
          }
        }
      }
      if (best) showTip(cv, e, best.html);
      else hideTip();
    });
    cv.addEventListener("mouseleave", hideTip);
  }

  // ------------------------------------------------------------------ Drawing helpers

  function drawAxes(ctx, pad, w, h, xLabel, yLabel, xMin, xMax, yMin, yMax) {
    const c = colors();
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillStyle = c.muted;

    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const y = pad.t + ph - frac * ph;
      const val = yMin + frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(val % 1 === 0 ? 0 : 2), pad.l - 6, y);
    }

    const xTicks = 6;
    for (let i = 0; i <= xTicks; i++) {
      const frac = i / xTicks;
      const x = pad.l + frac * pw;
      const val = xMin + frac * (xMax - xMin);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(0) : val.toFixed(1).replace(/\.0$/, ""), x, pad.t + ph + 5);
    }

    ctx.strokeStyle = c.slate;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, pad.t + ph);
    ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.stroke();

    ctx.fillStyle = c.text;
    ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.l + pw / 2, h - 10);
    ctx.save();
    ctx.translate(12, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  function renderDiscoveryCurve(targetCv = null, minH = 340) {
    const cv = targetCv || els.cvCurve;
    const isMain = !targetCv;
    const setup = setupCanvas(cv, Number(cv?.dataset?.h || minH));
    if (!setup || !local.data) return;
    attachHover(cv);
    const { ctx, w, h } = setup;
    const c = colors();
    const dc = local.data.discovery_curve || { points: [], gt_targets: {} };
    const pts = dc.points || [];
    const gt = dc.gt_targets || {};
    const isSuite = local.mode === "suite";

    if (!pts.length) {
      ctx.fillStyle = c.muted;
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Nessun punto di curva scoperta disponibile.", w / 2, h / 2);
      return;
    }

    const xMax = Math.max(1, ...pts.map((p) => Number(p.step || 0)));
    const series = isSuite
      ? [
          { key: "nodes_mean", stdKey: "nodes_std", label: "Nodi", color: c.blue, target: gt.nodes },
          { key: "vis_edges_mean", stdKey: "vis_edges_std", label: "Archi Vis.", color: c.emerald, target: gt.vis_edges },
          { key: "rel_edges_mean", stdKey: "rel_edges_std", label: "Archi Rel.", color: c.red, target: gt.rel_edges },
        ]
      : [
          { key: "nodes", stdKey: null, label: "Nodi", color: c.blue, target: gt.nodes },
          { key: "vis_edges", stdKey: null, label: "Archi Vis.", color: c.emerald, target: gt.vis_edges },
          { key: "rel_edges", stdKey: null, label: "Archi Rel.", color: c.red, target: gt.rel_edges },
        ];

    let yMax = 1;
    for (const s of series) {
      if (s.target) yMax = Math.max(yMax, Number(s.target));
      for (const p of pts) {
        const v = Number(p[s.key] || 0) + (s.stdKey ? Number(p[s.stdKey] || 0) : 0);
        yMax = Math.max(yMax, v);
      }
    }
    yMax = Math.ceil(yMax * 1.12);

    const pad = { l: 48, r: 18, t: 18, b: 38 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const sx = (x) => pad.l + (x / xMax) * pw;
    const sy = (y) => pad.t + ph - (y / yMax) * ph;

    drawAxes(ctx, pad, w, h, "Step esplorazione", "Conteggio (Nodi / Archi)", 0, xMax, 0, yMax);

    for (const s of series) {
      // GT target dashed line
      if (s.target && s.target > 0) {
        ctx.save();
        ctx.strokeStyle = s.color;
        ctx.globalAlpha = 0.45;
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.4;
        const ty = sy(s.target);
        ctx.beginPath();
        ctx.moveTo(pad.l, ty);
        ctx.lineTo(pad.l + pw, ty);
        ctx.stroke();
        ctx.restore();
      }
      // ±1σ band in suite mode
      if (s.stdKey) {
        ctx.save();
        ctx.fillStyle = s.color;
        ctx.globalAlpha = 0.14;
        ctx.beginPath();
        pts.forEach((p, i) => {
          const x = sx(p.step);
          const y = sy(Number(p[s.key] || 0) + Number(p[s.stdKey] || 0));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        for (let i = pts.length - 1; i >= 0; i--) {
          const p = pts[i];
          const x = sx(p.step);
          const y = sy(Math.max(0, Number(p[s.key] || 0) - Number(p[s.stdKey] || 0)));
          ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      // Line
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = sx(p.step);
        const y = sy(Number(p[s.key] || 0));
        if (i === 0) ctx.moveTo(x, y);
        else if (!isSuite) {
          ctx.lineTo(x, sy(Number(pts[i - 1][s.key] || 0)));
          ctx.lineTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    }

    const targets = pts.map((p) => {
      const rows = series
        .map((s) => {
          const val = fmtNum(p[s.key], isSuite ? 1 : 0);
          const sd = s.stdKey ? ` ± ${fmtNum(p[s.stdKey], 1)}` : "";
          const tg = s.target ? ` / GT ${fmtNum(s.target, isSuite ? 1 : 0)}` : "";
          return `<div><span style="color:${s.color}">●</span> ${s.label}: <b>${val}${sd}</b>${tg}</div>`;
        })
        .join("");
      return { kind: "x", x: sx(p.step), html: `<div><b>Step ${p.step}</b></div>${rows}` };
    });
    local.hoverTargets.set(cv, targets);

    if (isMain && els.curveLegend) {
      els.curveLegend.innerHTML = series
        .map(
          (s) =>
            `<span class="cm-leg-item"><i style="background:${s.color}"></i>${s.label} (GT: ${s.target ? fmtNum(s.target, isSuite ? 1 : 0) : "—"})</span>`
        )
        .join("") + `<span class="cm-leg-item muted">--- target GT</span>`;
    }
    if (isMain && els.curveNote) {
      const last = pts[pts.length - 1];
      const plateauStep = [...pts].reverse().find((p) => {
        const k = isSuite ? "rel_edges_mean" : "rel_edges";
        const kn = isSuite ? "nodes_mean" : "nodes";
        const kv = isSuite ? "vis_edges_mean" : "vis_edges";
        return p[k] !== last[k] || p[kn] !== last[kn] || p[kv] !== last[kv];
      });
      if (plateauStep && last.step > plateauStep.step) {
        const tail = last.step - plateauStep.step;
        const pct = Math.round((tail / Math.max(1, last.step)) * 100);
        els.curveNote.textContent = `Coda finale senza nuove scoperte: ultimi ${tail} step (${pct}% del totale).`;
      } else {
        els.curveNote.textContent = `Step totali esplorazione: ${last.step}.`;
      }
    }
  }

  function renderGroupedBars(cv, title, groups, yMaxOverride = null, unit = "") {
    const setup = setupCanvas(cv, Number(cv?.dataset?.h || 220));
    if (!setup) return;
    attachHover(cv);
    const { ctx, w, h } = setup;
    const c = colors();
    if (!groups.length) {
      ctx.fillStyle = c.muted;
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Dati non disponibili.", w / 2, h / 2);
      return;
    }

    const barsPerGroup = Math.max(1, ...groups.map((g) => g.bars.length));
    let yMax = yMaxOverride || 0.01;
    if (!yMaxOverride) {
      for (const g of groups) {
        for (const b of g.bars) yMax = Math.max(yMax, Number(b.value || 0) + Number(b.std || 0));
      }
      yMax *= 1.18;
    }

    const pad = { l: 46, r: 16, t: 26, b: 56 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const sy = (v) => pad.t + ph - Math.min(1, Math.max(0, v / yMax)) * ph;

    ctx.fillStyle = c.text;
    ctx.font = "700 11px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(title, pad.l, 14);

    // Y grid
    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, Menlo, monospace";
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const y = pad.t + ph - f * ph;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = c.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const val = f * yMax;
      ctx.fillText(val >= 10 ? val.toFixed(0) : val.toFixed(2), pad.l - 5, y);
    }

    const gw = pw / groups.length;
    const innerPad = Math.min(14, gw * 0.14);
    const gap = barsPerGroup > 1 ? 2 : 0;
    const bw = Math.max(3, (gw - 2 * innerPad - gap * (barsPerGroup - 1)) / barsPerGroup);
    const hover = [];

    groups.forEach((g, gi) => {
      const gx = pad.l + gi * gw + innerPad;
      g.bars.forEach((b, bi) => {
        const bx = gx + bi * (bw + gap);
        if (b.planned) {
          ctx.save();
          ctx.strokeStyle = "#94a3b8";
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(bx, pad.t + ph - 18, bw, 18);
          ctx.restore();
          hover.push({
            kind: "rect",
            x: bx,
            y: pad.t,
            w: bw,
            h: ph,
            html: `<b>${g.label}</b><br/>${b.label}: <i>Slot predisposto (planned)</i>`,
          });
          return;
        }
        const val = Number(b.value || 0);
        const by = sy(val);
        const bh = Math.max(1, pad.t + ph - by);
        ctx.fillStyle = b.color || c.blue;
        ctx.fillRect(bx, by, bw, bh);
        if (b.std && b.std > 0) {
          const yTop = sy(val + b.std);
          const yBot = sy(Math.max(0, val - b.std));
          ctx.strokeStyle = c.text;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(bx + bw / 2, yTop);
          ctx.lineTo(bx + bw / 2, yBot);
          ctx.moveTo(bx + bw / 2 - 3, yTop);
          ctx.lineTo(bx + bw / 2 + 3, yTop);
          ctx.moveTo(bx + bw / 2 - 3, yBot);
          ctx.lineTo(bx + bw / 2 + 3, yBot);
          ctx.stroke();
        }
        hover.push({
          kind: "rect",
          x: bx,
          y: pad.t,
          w: bw,
          h: ph,
          html: `<b>${g.label}</b><br/><span style="color:${b.color}">■</span> ${b.label}: <b>${val.toFixed(val >= 10 ? 1 : 3)}${unit}</b>${
            b.std ? ` ± ${Number(b.std).toFixed(3)}${unit}` : ""
          }`,
        });
      });

      ctx.fillStyle = c.text;
      ctx.font = "9.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const lines = String(g.label || "").split("\n");
      lines.forEach((ln, li) => {
        ctx.fillText(ln, pad.l + gi * gw + gw / 2, pad.t + ph + 5 + li * 11);
      });
      if (g.sub) {
        ctx.fillStyle = c.muted;
        ctx.font = "8.5px ui-monospace, monospace";
        ctx.fillText(g.sub, pad.l + gi * gw + gw / 2, pad.t + ph + 5 + lines.length * 11 + 1);
      }
    });

    local.hoverTargets.set(cv, hover);
  }

  function renderDriftSeries(cv, minH = 240) {
    if (!cv || !local.data) return;
    const c = colors();
    const isSuite = local.mode === "suite";
    const we = local.data.wall_error || {};
    const ds = we.drift_series || [];
    const setup = setupCanvas(cv, Number(cv.dataset.h || minH));
    if (!setup) return;
    attachHover(cv);
    const { ctx, w, h } = setup;
    if (!ds.length) {
      ctx.fillStyle = c.muted;
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Nessuna serie temporale errore muri semantici.", w / 2, h / 2);
      return;
    }
    const xMax = Math.max(1, ...ds.map((p) => Number(p.step || 0)));
    const kB = isSuite ? "wall_err_m_mean" : "wall_err_m";
    const yMax = Math.max(
      0.1,
      ...ds.map((p) => Number(p[kB] || 0))
    ) * 1.18;
    const pad = { l: 48, r: 16, t: 22, b: 36 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const sx = (x) => pad.l + (x / xMax) * pw;
    const sy = (y) => pad.t + ph - (y / yMax) * ph;

    drawAxes(ctx, pad, w, h, "Step", "Errore [m]", 0, xMax, 0, yMax);
    ctx.fillStyle = c.text;
    ctx.font = "700 10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Errore Muri Semantici nel Tempo [m]", pad.l, 12);

    const drawLine = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (const p of ds) {
        if (p[key] === null || p[key] === undefined) continue;
        const x = sx(p.step);
        const y = sy(Number(p[key]));
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawLine(kB, c.red);

    local.hoverTargets.set(
      cv,
      ds.map((p) => ({
        kind: "x",
        x: sx(p.step),
        html: `<b>Step ${p.step}</b><br/>Err. Muri: <b>${fmtNum(p[kB], 3)} m</b>`,
      }))
    );
  }

  function buildGtBarGroups() {
    const c = colors();
    const g = (local.data && local.data.gt_error) || {};
    const isSuite = local.mode === "suite";
    const gv = (k) => (isSuite ? Number((g[k] || {}).mean || 0) : Number(g[k] || 0));
    const gs = (k) => (isSuite ? Number((g[k] || {}).std || 0) : 0);
    return [
      {
        label: "Nodi",
        bars: [
          { label: "Precision", value: gv("node_precision"), std: gs("node_precision"), color: "#60a5fa" },
          { label: "Recall", value: gv("node_recall"), std: gs("node_recall"), color: c.blue },
          { label: "F1", value: gv("node_f1"), std: gs("node_f1"), color: "#1e3a8a" },
        ],
      },
      {
        label: "Archi Vis.",
        bars: [
          { label: "Precision", value: gv("vis_edge_precision"), std: gs("vis_edge_precision"), color: "#5eead4" },
          { label: "Recall", value: gv("vis_edge_recall"), std: gs("vis_edge_recall"), color: c.emerald },
          { label: "F1", value: gv("vis_edge_f1"), std: gs("vis_edge_f1"), color: "#115e59" },
        ],
      },
      {
        label: "Archi Rel.",
        bars: [
          { label: "Precision", value: gv("rel_edge_precision"), std: gs("rel_edge_precision"), color: "#fca5a5" },
          { label: "Recall", value: gv("rel_edge_recall"), std: gs("rel_edge_recall"), color: c.red },
          { label: "F1", value: gv("rel_edge_f1"), std: gs("rel_edge_f1"), color: "#7f1d1d" },
        ],
      },
      {
        label: "Copertura",
        bars: [
          { label: "Area 2D", value: gv("area_coverage_2d"), std: gs("area_coverage_2d"), color: "#c084fc" },
          { label: "Vol. SE(2)", value: gv("se2_volume_coverage"), std: gs("se2_volume_coverage"), color: c.purple },
          { label: "Archi", value: gv("edge_coverage_ratio"), std: gs("edge_coverage_ratio"), color: c.amber },
        ],
      },
    ];
  }

  function renderGtAndWalls() {
    if (!local.data) return;
    const isSuite = local.mode === "suite";
    renderGroupedBars(els.cvGtBars, "Precision / Recall / F1 & Copertura Pesata vs GT", buildGtBarGroups(), 1.0);
    renderDriftSeries(els.cvDrift, 280);

    // Wall errors cards & table
    const we = local.data.wall_error || {};
    if (els.wallCards) {
      if (!we.available) {
        els.wallCards.innerHTML = `<div class="muted" style="font-size:11px;padding:6px">Nessun crossing di muro semantico registrato per valutare |h_w^GT(q_world)|.</div>`;
      } else {
        const wfmt = (k, d = 3, unit = " m") =>
          isSuite ? fmtBundle(we[k], d, unit) : we[k] !== null && we[k] !== undefined ? `${fmtNum(we[k], d)}${unit}` : "—";
        els.wallCards.innerHTML = `
          <div class="cm-kpi"><span class="cm-kl">Err. Muri Medio</span><span class="cm-kv">${wfmt("wall_err_mean_m")}</span></div>
          <div class="cm-kpi"><span class="cm-kl">Err. Visibilità g</span><span class="cm-kv">${wfmt("vis_err_mean_m")}</span></div>
          <div class="cm-kpi"><span class="cm-kl">Err. h_L medio</span><span class="cm-kv">${wfmt("hl_err_mean_m")}</span></div>
          <div class="cm-kpi"><span class="cm-kl">Err. h_F medio</span><span class="cm-kv">${wfmt("hf_err_mean_m")}</span></div>
          <div class="cm-kpi"><span class="cm-kl">Crossing</span><span class="cm-kv">${wfmt("n_crossings", 0, "")}</span></div>
        `;
      }
    }

    if (els.wallTableWrap) {
      if (!isSuite && we.available && we.per_wall?.length) {
        const rows = (we.per_wall || [])
          .map(
            (w) =>
              `<tr><td><b>${w.label}</b></td><td>${w.n_points}</td><td>${w.has_line ? "Sì (PCA)" : "Solo punti"}</td><td>${fmtNum(w.dispersion_m, 2)} m</td><td>${w.err_mean_m !== null ? `${fmtNum(w.err_mean_m, 3)} m` : "—"}</td><td>${w.err_max_m !== null ? `${fmtNum(w.err_max_m, 3)} m` : "—"}</td><td>${w.angle_err_deg !== null ? `${fmtNum(w.angle_err_deg, 2)}°` : "—"}</td></tr>`
          )
          .join("");
        els.wallTableWrap.innerHTML = `
          <div style="margin-top:6px">
            <table class="cmp-table"><thead><tr><th>Muro Semantico</th><th>Crossing</th><th>Fit Retta</th><th>Dispersione</th><th>Err. Medio</th><th>Err. Max</th><th>Angolo</th></tr></thead><tbody>${rows}</tbody></table>
          </div>
        `;
      } else {
        els.wallTableWrap.innerHTML = "";
      }
    }
  }

  function shortVersionLabel(s) {
    if (s.short) return s.short;
    const map = {
      "v3.0_oracle": "v3.0\nOracle",
      "v3.1_ego": "v3.1\nEgo",
      "v3.1a_odom_zero": "v3.1\nEgo",
      "v3.1a_odom_realistic": "Odom\nreal.",
      "v3.1a_odom_stress": "Odom\nstress",
      "v3.1b_cv_raw": "CV\nRaw",
      "v3.1c_cv_hyst": "CV\nHyst",
      "v3.1c_cv_hmm": "CV\nHMM",
      "v3.1b_vlm_raw": "VLM\nRaw",
      "v3.1c_vlm_hyst": "VLM\nHyst",
      "v3.1c_vlm_hmm": "VLM\nHMM",
      "v3.1bc_uncertainty": "v3.1-B/C\nincert.",
      "v3.2_camera": "v3.2\ncamera",
    };
    return map[s.tag] || String(s.label || s.tag || "").replace(" ", "\n").slice(0, 14);
  }

  function evaluateVerdict(row) {
    if (row.status === "planned") return { cls: "cm-badge-plan", text: "Slot futuro" };
    const ef1 = row.edge_f1?.mean ?? row.report_stats?.edge_f1 ?? null;
    const nf1 = row.node_f1?.mean ?? row.report_stats?.node_f1 ?? null;
    const nav = row.nav_success_pct?.mean ?? row.report_stats?.nav_success_pct ?? null;
    const col = row.collisions?.mean ?? row.report_stats?.collisions ?? 0;
    const werr = row.wall_err_mean_m?.mean ?? row.report_stats?.wall_err_mean_m ?? null;
    const issues = [];
    if (col > 0) issues.push("Collisioni");
    if (nf1 !== null && nf1 < 0.9) issues.push("Nodi fantasma/manc.");
    if (ef1 !== null && ef1 < 0.85) issues.push("Archi imprecisi");
    if (nav !== null && nav < 75) issues.push("Nav instabile");
    if (werr !== null && werr > 0.35) issues.push("Err. muri alto");
    if (!issues.length) {
      if (ef1 !== null && ef1 >= 0.97 && (nav === null || nav >= 95)) return { cls: "cm-badge-ok", text: "✓ Ottimo" };
      return { cls: "cm-badge-ok", text: "✓ Buono" };
    }
    return { cls: issues.length >= 2 ? "cm-badge-bad" : "cm-badge-warn", text: `⚠ ${issues.slice(0, 2).join(", ")}` };
  }

  function syncScopeButtons() {
    els.cmpScopeSeg?.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cmscope === local.cmpScope);
    });
    const showFilters = local.cmpScope === "store";
    ["cm-filter-backend-wrap", "cm-filter-nobj-wrap", "cm-filter-exp-wrap"].forEach((id) => {
      const node = document.getElementById(id);
      if (node) node.classList.toggle("hidden", !showFilters);
    });
    if (els.runPickerWrap) els.runPickerWrap.classList.toggle("hidden", local.cmpScope !== "runs");
  }

  function renderRunPicker() {
    if (!els.runPickerList) return;
    const items = local.runs || [];
    if (!items.length) {
      els.runPickerList.innerHTML = `<span class="muted">Nessuna run salvata.</span>`;
      return;
    }
    els.runPickerList.innerHTML = items
      .slice(0, 120)
      .map((r) => {
        const chk = local.selectedRunIds.has(r.run_id) ? "checked" : "";
        const nObj = r.spec?.n_objects ?? "?";
        const exp = r.spec?.explorer ?? "";
        return `<label class="ctrl-check" title="${r.run_id}"><input type="checkbox" data-pick-rid="${r.run_id}" ${chk} /> <span class="mono" style="font-size:10px">${r.label || r.run_id} (${nObj}o ${exp})</span></label>`;
      })
      .join("");
    els.runPickerList.querySelectorAll("input[data-pick-rid]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const rid = inp.dataset.pickRid;
        if (inp.checked) local.selectedRunIds.add(rid);
        else local.selectedRunIds.delete(rid);
      });
    });
  }

  function activeComparisonSlots() {
    if (local.cmpScope === "suite" && local.mode === "suite" && local.data?.stage_breakdown?.length) {
      return local.data.stage_breakdown;
    }
    if (local.cmpScope === "runs" && local.compareRunsData?.runs?.length) {
      return local.compareRunsData.runs.map((r) => ({
        tag: r.stage_tag || r.run_id,
        label: `${r.label || r.run_id}`,
        short: String(r.stage_label || r.label || "").replace("v3.1-", "").slice(0, 12).replace(" ", "\n"),
        status: "active",
        n_runs: 1,
        node_f1: r.report_stats?.node_f1 != null ? { mean: r.report_stats.node_f1, std: 0, n: 1 } : null,
        edge_f1: r.report_stats?.edge_f1 != null ? { mean: r.report_stats.edge_f1, std: 0, n: 1 } : null,
        se2_volume_coverage: r.report_stats?.se2_volume_coverage != null ? { mean: r.report_stats.se2_volume_coverage, std: 0, n: 1 } : null,
        nav_success_pct: r.report_stats?.nav_success_pct != null ? { mean: r.report_stats.nav_success_pct, std: 0, n: 1 } : null,
        exact_plan_pct: r.report_stats?.exact_plan_pct != null ? { mean: r.report_stats.exact_plan_pct, std: 0, n: 1 } : null,
        collisions: r.report_stats?.collisions != null ? { mean: r.report_stats.collisions, std: 0, n: 1 } : null,
        drift_max_m: r.report_stats?.drift_max_m != null ? { mean: r.report_stats.drift_max_m, std: 0, n: 1 } : null,
        wall_err_mean_m: r.report_stats?.wall_err_mean_m != null ? { mean: r.report_stats.wall_err_mean_m, std: 0, n: 1 } : null,
        exploration_steps: r.report_stats?.exploration_steps != null ? { mean: r.report_stats.exploration_steps, std: 0, n: 1 } : null,
        elapsed_s: r.report_stats?.elapsed_s != null ? { mean: r.report_stats.elapsed_s, std: 0, n: 1 } : null,
        delta_edge_f1_vs_oracle: r.delta_edge_f1_vs_base ?? null,
        hint: `${r.spec?.n_objects ?? "?"}obj • ${r.spec?.explorer ?? ""}`,
      }));
    }
    const vd = local.versionsData;
    if (!vd) return [];
    const stages = vd.stages || [];
    const active = stages.filter((s) => s.n_runs > 0 || s.status === "planned");
    return active.length ? active : (vd.versions || []);
  }

  function renderVersions(ovTargetCv = null) {
    const c = colors();
    let slots = activeComparisonSlots();
    if (!ovTargetCv && local.cmpScope === "store" && local.versionsData?.stages?.length) {
      slots = local.versionsData.stages;
    }
    if (ovTargetCv && local.mode === "suite" && local.data?.stage_breakdown?.length) {
      slots = local.data.stage_breakdown;
    }
    if (!slots.length) return;

    if (ovTargetCv) {
      renderGroupedBars(
        ovTargetCv,
        "Edge F1 (verde) & Vol. SE(2) (viola)",
        slots.map((s) => ({
          label: shortVersionLabel(s),
          sub: s.n_runs ? `n=${s.n_runs}` : "slot",
          bars:
            s.status === "planned"
              ? [
                  { label: "Edge F1", planned: true },
                  { label: "Vol. SE(2)", planned: true },
                ]
              : [
                  { label: "Edge F1", value: s.edge_f1?.mean || 0, std: s.edge_f1?.std || 0, color: c.emerald },
                  { label: "Vol. SE(2)", value: s.se2_volume_coverage?.mean || 0, std: s.se2_volume_coverage?.std || 0, color: c.purple },
                ],
        })),
        1.0
      );
      return;
    }

    renderGroupedBars(
      els.cvVerF1,
      "Qualità Grafo: Node F1 (blu) • Edge F1 (verde) • Vol. SE(2) (viola)",
      slots.map((s) => ({
        label: shortVersionLabel(s),
        sub: s.n_runs ? `n=${s.n_runs}` : "slot",
        bars:
          s.status === "planned"
            ? [{ label: "Node F1", planned: true }, { label: "Edge F1", planned: true }, { label: "Vol. SE(2)", planned: true }]
            : [
                { label: "Node F1", value: s.node_f1?.mean || 0, std: s.node_f1?.std || 0, color: c.blue },
                { label: "Edge F1", value: s.edge_f1?.mean || 0, std: s.edge_f1?.std || 0, color: c.emerald },
                { label: "Vol. SE(2)", value: s.se2_volume_coverage?.mean || 0, std: s.se2_volume_coverage?.std || 0, color: c.purple },
              ],
      })),
      1.0
    );

    renderGroupedBars(
      els.cvVerNav,
      "Navigazione: Success % (verde) • Exact Plan % (blu)",
      slots.map((s) => ({
        label: shortVersionLabel(s),
        sub: s.n_runs ? `n=${s.n_runs}` : "slot",
        bars:
          s.status === "planned"
            ? [{ label: "Nav OK %", planned: true }, { label: "Exact %", planned: true }]
            : [
                { label: "Nav OK %", value: s.nav_success_pct?.mean || 0, std: s.nav_success_pct?.std || 0, color: c.emerald },
                { label: "Exact %", value: s.exact_plan_pct?.mean || 0, std: s.exact_plan_pct?.std || 0, color: c.blue },
              ],
      })),
      100.0,
      "%"
    );

    renderGroupedBars(
      els.cvVerErr,
      "Errore Muri Semantici [m]",
      slots.map((s) => ({
        label: shortVersionLabel(s),
        sub: s.n_runs ? `n=${s.n_runs}` : "slot",
        bars:
          s.status === "planned"
            ? [{ label: "Err. Muri", planned: true }]
            : [
                { label: "Err. Muri [m]", value: s.wall_err_mean_m?.mean || 0, std: s.wall_err_mean_m?.std || 0, color: c.red },
              ],
      })),
      null,
      " m"
    );

    renderGroupedBars(
      els.cvVerTime,
      "Costo Computazionale: Tempo [s] (blu) • Step [k] (ambra)",
      slots.map((s) => ({
        label: shortVersionLabel(s),
        sub: s.n_runs ? `n=${s.n_runs}` : "slot",
        bars:
          s.status === "planned"
            ? [{ label: "Tempo [s]", planned: true }, { label: "Step [k]", planned: true }]
            : [
                { label: "Tempo [s]", value: s.elapsed_s?.mean || 0, std: s.elapsed_s?.std || 0, color: c.blue },
                { label: "Step [k]", value: (s.exploration_steps?.mean || 0) / 1000.0, std: (s.exploration_steps?.std || 0) / 1000.0, color: c.amber },
              ],
      })),
      null
    );

    if (els.verTableWrap) {
      const rows = slots
        .map((s) => {
          const vdBadge = evaluateVerdict(s);
          const dEf1 = s.delta_edge_f1_vs_oracle;
          const dTxt = dEf1 === null || dEf1 === undefined ? "—" : `${dEf1 >= 0 ? "+" : ""}${Number(dEf1).toFixed(3)}`;
          return `
          <tr class="${s.status === "planned" ? "muted" : ""}">
            <td><b>${s.label}</b>${s.hint ? `<div class="muted" style="font-size:9.5px">${s.hint}</div>` : ""}</td>
            <td>${s.status === "planned" ? "planned" : s.n_runs}</td>
            <td>${fmtBundle(s.node_f1, 3)}</td>
            <td>${fmtBundle(s.edge_f1, 3)}</td>
            <td>${fmtBundle(s.sig_edge_f1, 3)}</td>
            <td class="mono">${dTxt}</td>
            <td>${fmtBundle(s.se2_volume_coverage, 3)}</td>
            <td>${fmtBundle(s.nav_success_pct, 1, "%")}</td>
            <td>${fmtBundle(s.collisions, 1)}</td>
            <td>${fmtBundle(s.wall_err_mean_m, 3, " m")}</td>
            <td>${fmtBundle(s.exploration_steps, 0)}</td>
            <td>${fmtBundle(s.elapsed_s, 2, " s")}</td>
            <td><span class="cm-badge ${vdBadge.cls}">${vdBadge.text}</span></td>
          </tr>`;
        })
        .join("");
      els.verTableWrap.innerHTML = `
        <table class="cmp-table">
          <thead><tr><th>Stadio / Run</th><th>N</th><th>Node F1</th><th>Edge F1</th><th>Macro EF1</th><th>Δ EF1</th><th>Vol. SE(2)</th><th>Nav OK</th><th>Col.</th><th>Err. Muri</th><th>Step</th><th>Tempo</th><th>Valutazione</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }
  }

  function renderOverview() {
    if (!local.data) return;
    renderDiscoveryCurve(els.ovCurve, 255);
    renderGroupedBars(els.ovGt, "P / R / F1 & Copertura Pesata", buildGtBarGroups(), 1.0);
    renderDriftSeries(els.ovDrift, 245);
    renderVersions(els.ovVer);
    if (els.ovKpis) {
      const rs = local.data.report_stats || {};
      const isSuite = local.mode === "suite";
      const fmt = (k, d = 3, unit = "") =>
        isSuite ? fmtBundle(rs[k], d, unit) : rs[k] !== null && rs[k] !== undefined ? `${fmtNum(rs[k], d)}${unit}` : "—";
      els.ovKpis.innerHTML = `
        <div class="cm-kpi"><span class="cm-kl">Nodi</span><span class="cm-kv">${fmt("nodes_found", 1)} / ${fmt("gt_nodes", 0)}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Archi Vis / Rel</span><span class="cm-kv">${fmt("vis_edges_found", 0)} / ${fmt("rel_edges_found", 0)}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Edge F1</span><span class="cm-kv">${fmt("edge_f1", 3)}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Vol. SE(2)</span><span class="cm-kv">${fmt("se2_volume_coverage", 3)}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Step</span><span class="cm-kv">${fmt("exploration_steps", 0)}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Tempo</span><span class="cm-kv">${fmt("elapsed_s", 2, " s")}</span></div>
        <div class="cm-kpi"><span class="cm-kl">Err. Muri</span><span class="cm-kv">${fmt("wall_err_mean_m", 3, " m")}</span></div>
      `;
    }
  }

  function renderReportTable() {
    if (!local.data || !els.reportTableWrap) return;
    const rs = local.data.report_stats || {};
    const isSuite = local.mode === "suite";
    const fmt = (k, d = 3, unit = "") => {
      if (isSuite) return fmtBundle(rs[k], d, unit);
      return rs[k] !== null && rs[k] !== undefined ? `${fmtNum(rs[k], d)}${unit}` : "—";
    };
    const med = (k, d = 3, unit = "") => {
      if (!isSuite) return "—";
      const b = rs[k];
      if (!b || b.median === undefined) return "—";
      return `${fmtNum(b.median, d)}${unit} [${fmtNum(b.iqr, d)}]`;
    };

    const items = [
      ["Nodi scoperti", fmt("nodes_found", 1), med("nodes_found", 1), `GT: ${fmt("gt_nodes", 0)}`],
      ["Archi Visibilità", fmt("vis_edges_found", 1), med("vis_edges_found", 1), `GT: ${fmt("gt_vis_edges", 0)}`],
      ["Archi Relazionali", fmt("rel_edges_found", 1), med("rel_edges_found", 1), `GT: ${fmt("gt_rel_edges", 0)}`],
      ["Edge F1", fmt("edge_f1", 4), med("edge_f1", 4), "—"],
      ["Node F1", fmt("node_f1", 4), med("node_f1", 4), "—"],
      ["Macro Node Recall", fmt("sig_node_recall", 4), med("sig_node_recall", 4), "area≥0.15m², vol≥0.05"],
      ["Macro Node F1", fmt("sig_node_f1", 4), med("sig_node_f1", 4), "P full GT · R macro"],
      ["Macro Edge Recall", fmt("sig_edge_recall", 4), med("sig_edge_recall", 4), "tra macro-stati"],
      ["Macro Edge F1", fmt("sig_edge_f1", 4), med("sig_edge_f1", 4), "P full GT · R macro"],
      ["Cop. Area 2D", fmt("area_coverage_2d", 4), med("area_coverage_2d", 4), "—"],
      ["Cop. Vol. SE(2)", fmt("se2_volume_coverage", 4), med("se2_volume_coverage", 4), "—"],
      ["Cop. Archi", fmt("edge_coverage_ratio", 4), med("edge_coverage_ratio", 4), "—"],
      ["Step Esplorazione", fmt("exploration_steps", 0), med("exploration_steps", 0), "—"],
      ["Tempo [s]", fmt("elapsed_s", 2, " s"), med("elapsed_s", 2, " s"), "—"],
      ["Collisioni", fmt("collisions", 1), med("collisions", 1), "—"],
      ["Nav Success %", fmt("nav_success_pct", 1, "%"), med("nav_success_pct", 1, "%"), `Task: ${fmt("nav_total", 0)}`],
      ["Exactly Planned %", fmt("exact_plan_pct", 1, "%"), med("exact_plan_pct", 1, "%"), "—"],
      ["Mediana Step Nav", fmt("nav_median_steps", 1), med("nav_median_steps", 1), "—"],
      ["Err. Muri medio [m]", fmt("wall_err_mean_m", 4, " m"), med("wall_err_mean_m", 4, " m"), "|h_w^GT(q)|"],
      ["Err. Muri mediano [m]", fmt("wall_err_median_m", 4, " m"), med("wall_err_median_m", 4, " m"), "|h_w^GT(q)|"],
      ["Err. Visibilità g [m]", fmt("vis_err_mean_m", 4, " m"), med("vis_err_mean_m", 4, " m"), "g_max/min/±"],
      ["Err. h_L medio [m]", fmt("hl_err_mean_m", 4, " m"), med("hl_err_mean_m", 4, " m"), "left_of"],
      ["Err. h_F medio [m]", fmt("hf_err_mean_m", 4, " m"), med("hf_err_mean_m", 4, " m"), "in_front_of"],
      ["Angolo h_L/h_F [deg]", fmt("rel_angle_mean_deg", 2, "°"), med("rel_angle_mean_deg", 2, "°"), "PCA ≥0.35m"],
    ];

    els.reportTableWrap.innerHTML = `
      <table class="cmp-table">
        <thead><tr><th>Metrica Report v3.0</th><th>${isSuite ? "Media ± Dev.Std" : "Valore"}</th>${isSuite ? "<th>Mediana [IQR]</th>" : ""}<th>Note / GT</th></tr></thead>
        <tbody>${items
          .map(
            ([k, v, m, n]) =>
              `<tr><td><b>${k}</b></td><td>${v}</td>${isSuite ? `<td>${m}</td>` : ""}<td class="muted">${n}</td></tr>`
          )
          .join("")}</tbody>
      </table>
    `;

    if (els.drilldownWrap) {
      const runs = (local.data.runs || []);
      if (isSuite && runs.length) {
        const rows = runs
          .map(
            (r) =>
              `<tr>
                <td><button class="btn btn-xs cm-drill-btn" data-rid="${r.run_id}">${r.label || r.run_id}</button></td>
                <td>${r.version_label || "—"}</td>
                <td>${fmtNum(r.report_stats?.edge_f1, 3)}</td>
                <td>${fmtNum(r.report_stats?.se2_volume_coverage, 3)}</td>
                <td>${fmtNum(r.report_stats?.exploration_steps, 0)}</td>
                <td>${fmtNum(r.report_stats?.elapsed_s, 2)} s</td>
                <td>${fmtNum(r.report_stats?.collisions, 0)}</td>
              </tr>`
          )
          .join("");
        els.drilldownWrap.innerHTML = `
          <div style="margin-top:10px;font-weight:700;font-size:11px;margin-bottom:4px">Singole run del Batch (clicca per aprire in modalità Singola Run):</div>
          <table class="cmp-table">
            <thead><tr><th>Run</th><th>Versione</th><th>Edge F1</th><th>Vol. SE(2)</th><th>Step</th><th>Tempo</th><th>Col.</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        `;
        els.drilldownWrap.querySelectorAll(".cm-drill-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const rid = btn.dataset.rid;
            if (!rid) return;
            local.mode = "single";
            local.sourceId = rid;
            syncModeButtons();
            populateSourceSelect();
            loadActiveData();
          });
        });
      } else {
        els.drilldownWrap.innerHTML = "";
      }
    }
  }

  function renderActiveTab() {
    hideTip();
    if (local.activeTab === "overview") renderOverview();
    else if (local.activeTab === "curve") renderDiscoveryCurve();
    else if (local.activeTab === "gt") renderGtAndWalls();
    else if (local.activeTab === "versions") renderVersions();
    else if (local.activeTab === "report") renderReportTable();
  }

  function syncModeButtons() {
    if (!els.modeSeg) return;
    els.modeSeg.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cmmode === local.mode);
    });
  }

  function populateSourceSelect() {
    if (!els.sourceSel) return;
    els.sourceSel.innerHTML = "";
    if (local.mode === "single") {
      const optLive = document.createElement("option");
      optLive.value = "__live__";
      optLive.textContent = "● Live / Staging corrente";
      els.sourceSel.appendChild(optLive);
      for (const r of local.runs) {
        const opt = document.createElement("option");
        opt.value = r.run_id;
        opt.textContent = `${r.run_id} (${r.summary?.n_objects || r.spec?.n_objects || "?"}obj)`;
        els.sourceSel.appendChild(opt);
      }
    } else {
      const optBatch = document.createElement("option");
      optBatch.value = "__active_batch__";
      optBatch.textContent = "🧪 Batch corrente / staging";
      els.sourceSel.appendChild(optBatch);
      for (const s of local.suites) {
        const opt = document.createElement("option");
        opt.value = s.suite_id;
        opt.textContent = `${s.suite_id} (${s.n_runs || 0} run)`;
        els.sourceSel.appendChild(opt);
      }
    }
    if ([...els.sourceSel.options].some((o) => o.value === local.sourceId)) {
      els.sourceSel.value = local.sourceId;
    } else if (els.sourceSel.options.length) {
      local.sourceId = els.sourceSel.options[0].value;
      els.sourceSel.value = local.sourceId;
    }
  }

  async function refreshRuns() {
    try {
      const res = await apiFetch("/api/replay/runs");
      local.runs = res.runs || [];
      local.suites = res.suites || [];
      populateSourceSelect();
    } catch (_err) {}
  }

  async function loadVersions() {
    syncScopeButtons();
    if (local.cmpScope === "suite" && local.mode === "suite" && local.data?.stage_breakdown?.length) {
      if (local.activeTab === "versions") renderVersions();
      return;
    }
    if (local.cmpScope === "runs") {
      renderRunPicker();
      if (local.activeTab === "versions") renderVersions();
      return;
    }
    const q = new URLSearchParams();
    if (els.verBackend?.value) q.set("backend", els.verBackend.value);
    if (els.verNobj?.value) q.set("n_objects", els.verNobj.value);
    if (els.verExplorer?.value) q.set("explorer", els.verExplorer.value);
    q.set("include_live", "true");
    try {
      local.versionsData = await apiFetch(`/api/analytics/versions?${q.toString()}`);
      if (local.activeTab === "versions") renderVersions();
      else if (local.activeTab === "overview") renderOverview();
    } catch (_err) {}
  }

  async function runSelectedComparison() {
    const ids = [...local.selectedRunIds];
    if (!ids.length) return;
    try {
      local.compareRunsData = await apiFetch("/api/analytics/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_ids: ids }),
      });
      renderVersions();
    } catch (_err) {}
  }

  async function loadActiveData() {
    if (local.activeTab === "versions" && local.cmpScope !== "suite") {
      await loadVersions();
      return;
    }
    try {
      if (local.mode === "single") {
        const url = local.sourceId === "__live__"
          ? "/api/analytics/live"
          : `/api/analytics/run/${encodeURIComponent(local.sourceId)}`;
        local.data = await apiFetch(url);
        if (els.subtitle) {
          const m = local.data.meta || {};
          els.subtitle.textContent = `${m.label || m.run_id} • ${m.version_label || ""} • ${fmtNum(m.elapsed_s, 2)} s`;
        }
      } else {
        const sid = local.sourceId || "__active_batch__";
        local.data = await apiFetch(`/api/analytics/suite/${encodeURIComponent(sid)}`);
        if (els.subtitle) {
          const m = local.data.meta || {};
          els.subtitle.textContent = `Batch: ${m.label || m.suite_id} • ${m.n_runs || 0} run`;
        }
      }
      renderActiveTab();
    } catch (err) {
      if (els.subtitle) els.subtitle.textContent = `Nessun dato: ${err.message || err}`;
      local.data = null;
    }
  }

  function exportPng() {
    let cv = els.cvCurve;
    if (local.activeTab === "overview") cv = els.ovCurve;
    else if (local.activeTab === "gt") cv = els.cvGtBars;
    else if (local.activeTab === "versions") cv = els.cvVerTime;
    if (!cv) return;
    const a = document.createElement("a");
    a.download = `semantic_states_chart_${local.mode}_${local.activeTab}.png`;
    a.href = cv.toDataURL("image/png");
    a.click();
  }

  async function open(opts = {}) {
    modal.classList.remove("hidden");
    await refreshRuns();
    const ctx = (getActiveContext && getActiveContext()) || {};
    if (opts.mode) local.mode = opts.mode;
    else local.mode = ctx.mode || "single";
    if (opts.sourceId) local.sourceId = opts.sourceId;
    else if (local.mode === "single") local.sourceId = ctx.runId || "__live__";
    else local.sourceId = ctx.suiteId || "__active_batch__";
    if (opts.tab) local.activeTab = opts.tab;
    if (local.mode === "suite" && opts.tab === "versions") local.cmpScope = "suite";
    else if (!opts.scope) local.cmpScope = "store";

    syncModeButtons();
    syncScopeButtons();
    populateSourceSelect();
    renderRunPicker();
    els.tabs.forEach((t) => t.classList.toggle("active", t.dataset.cmtab === local.activeTab));
    els.panes.forEach((p) => p.classList.toggle("active", p.dataset.cmtab === local.activeTab));
    await loadActiveData();
    await loadVersions();
  }

  function close() {
    hideTip();
    modal.classList.add("hidden");
  }

  // Event bindings
  els.close?.addEventListener("click", close);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) close();
  });
  els.refreshBtn?.addEventListener("click", async () => {
    await refreshRuns();
    await loadActiveData();
  });
  els.exportPng?.addEventListener("click", exportPng);
  els.sourceSel?.addEventListener("change", () => {
    local.sourceId = els.sourceSel.value;
    loadActiveData();
  });
  els.modeSeg?.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      local.mode = b.dataset.cmmode;
      syncModeButtons();
      populateSourceSelect();
      loadActiveData();
    });
  });
  els.tabs.forEach((t) => {
    t.addEventListener("click", () => {
      local.activeTab = t.dataset.cmtab;
      els.tabs.forEach((x) => x.classList.toggle("active", x === t));
      els.panes.forEach((p) => p.classList.toggle("active", p.dataset.cmtab === local.activeTab));
      loadActiveData();
    });
  });
  els.verBackend?.addEventListener("change", loadVersions);
  els.verNobj?.addEventListener("change", loadVersions);
  els.verExplorer?.addEventListener("change", loadVersions);
  els.cmpScopeSeg?.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      local.cmpScope = b.dataset.cmscope || "store";
      syncScopeButtons();
      loadVersions();
    });
  });
  els.pickClear?.addEventListener("click", () => {
    local.selectedRunIds.clear();
    local.compareRunsData = null;
    renderRunPicker();
    renderVersions();
  });
  els.pickRun?.addEventListener("click", runSelectedComparison);
  window.addEventListener("resize", () => {
    if (!modal.classList.contains("hidden")) renderActiveTab();
  });

  return { open, close, refreshRuns };
}
