/**
 * Tab 3 — Combinatorial QSR Geometry (A_L, A_F, A_LF), Nyquist Sliver Analysis,
 * n=4 Order Type & Delaunay Flip Diagnostics, and Stratified 3-Tier Salience.
 * Reuses shared createLabShell(), createSingleFlight(), createMapCamera(),
 * bindMapZoomPan(..., { leftDragPan: false }), canvas_2d.js, chart_utils.js, palette.js, store.js.
 */
import { PALETTE } from "../core/palette.js";
import { store } from "../core/store.js";
import { createLabShell, createSingleFlight } from "../core/layout.js";
import {
  bindMapZoomPan,
  createMapCamera,
  drawAxes,
  drawLandmarks,
  drawSensorCone,
  fitCanvas,
  makeViewport,
} from "../core/canvas_2d.js";
import { drawScalingCurvesChart, formatNum } from "../core/chart_utils.js";

const LABELS = "ABCDEFGHIJ";
const MAX_LANDMARKS = 10;

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function pointInPoly(wx, wy, verts) {
  let inside = false;
  for (let i = 0, j = verts.length - 1; i < verts.length; j = i++) {
    const [xi, yi] = verts[i];
    const [xj, yj] = verts[j];
    const intersect = (yi > wy) !== (yj > wy) && wx < ((xj - xi) * (wy - yi)) / (yj - yi + 1e-18) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function computeClientNyquist(cells, rNyq) {
  let stable = 0;
  let sliver = 0;
  let stableArea = 0;
  let sliverArea = 0;
  const radii = [];
  for (const c of cells || []) {
    radii.push(c.r_in);
    if (c.r_in >= rNyq) {
      stable += 1;
      stableArea += c.area;
    } else {
      sliver += 1;
      sliverArea += c.area;
    }
  }
  radii.sort((a, b) => a - b);
  const total = stable + sliver;
  const mid = Math.floor(radii.length / 2);
  const med = radii.length === 0 ? 0 : radii.length % 2 === 1 ? radii[mid] : 0.5 * (radii[mid - 1] + radii[mid]);
  return {
    r_nyquist: rNyq,
    total_clipped_cells: total,
    stable_count: stable,
    sliver_count: sliver,
    stable_ratio: total ? stable / total : 0,
    stable_area_m2: stableArea,
    sliver_area_m2: sliverArea,
    min_r_in: radii.length ? radii[0] : 0,
    median_r_in: med,
    max_r_in: radii.length ? radii[radii.length - 1] : 0,
  };
}

function aimPoseAtLandmarks(landmarks, cone) {
  const pts = Object.values(landmarks);
  if (!pts.length) {
    return {
      pose: { qx: 0, qy: -3.0, theta_deg: 90 },
      coneEff: { r_min: Math.min(0.4, cone.r_min), r_max: cone.r_max, alpha_deg: Math.max(55, cone.alpha_deg) },
    };
  }
  let cx = 0;
  let cy = 0;
  let minY = Infinity;
  for (const [x, y] of pts) {
    cx += x;
    cy += y;
    if (y < minY) minY = y;
  }
  cx /= pts.length;
  cy /= pts.length;
  const qx = cx;
  const qy = Math.min(minY - 1.6, cy - Math.max(2.2, cone.r_min + 0.8));
  const theta_deg = (Math.atan2(cy - qy, cx - qx) * 180) / Math.PI;
  const thRad = (theta_deg * Math.PI) / 180;
  let maxDist = 0;
  let maxBear = 0;
  for (const [x, y] of pts) {
    const d = Math.hypot(x - qx, y - qy);
    if (d > maxDist) maxDist = d;
    let b = Math.atan2(y - qy, x - qx) - thRad;
    while (b > Math.PI) b -= 2 * Math.PI;
    while (b < -Math.PI) b += 2 * Math.PI;
    if (Math.abs(b) > maxBear) maxBear = Math.abs(b);
  }
  const alphaEff = Math.min(120, Math.max(cone.alpha_deg, (maxBear * 180) / Math.PI + 8));
  const coneEff = {
    r_min: Math.min(cone.r_min, 0.5),
    r_max: Math.max(cone.r_max, Number((maxDist + 1.1).toFixed(2))),
    alpha_deg: Number(alphaEff.toFixed(1)),
  };
  return {
    pose: { qx: Number(qx.toFixed(2)), qy: Number(qy.toFixed(2)), theta_deg: Number(theta_deg.toFixed(1)) },
    coneEff,
  };
}

export async function mountTab3(container) {
  let renderAllRef = () => {};
  const { mapTitleEl, mapZoomEl } = createLabShell(container, {
    prefix: "t3",
    inputTitle: "Combinatoria &amp; Nyquist",
    inputRailLabel: "Parametri",
    inputHTML: `
      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Scenario &amp; Landmark (2–${MAX_LANDMARKS})</div>
        <div class="control-group">
          <select id="t3-preset"></select>
        </div>
        <div class="btn-row" style="margin-top:6px">
          <button id="t3-btn-add" class="btn btn-xs" style="flex:1">+ Landmark</button>
          <button id="t3-btn-rem" class="btn btn-xs" style="flex:1">− Landmark</button>
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Arrangiamento</div>
        <div class="control-group">
          <div class="mode-seg" id="t3-mode-seg">
            <button class="seg-btn" data-mode="L">A_L</button>
            <button class="seg-btn" data-mode="F">A_F</button>
            <button class="seg-btn active" data-mode="LF">A_LF</button>
          </div>
        </div>
        <div class="control-group" style="margin-top:8px">
          <label>Soglia Nyquist r_nyq <span class="val" id="t3-rnyq-val">0.30 m</span></label>
          <input id="t3-rnyq" type="range" min="0.05" max="1.00" step="0.01" value="0.30" />
        </div>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Layer Mappa</div>
        <div class="layer-toggles" style="flex-direction:column;align-items:flex-start;gap:5px">
          <label><input type="checkbox" id="t3-lyr-cells" checked /> Celle Nyquist (stable / sliver)</label>
          <label><input type="checkbox" id="t3-lyr-circles" checked /> Cerchi inscritti r_in</label>
          <label><input type="checkbox" id="t3-lyr-lines" checked /> Rette A_L &amp; Bisettrici A_F</label>
          <label><input type="checkbox" id="t3-lyr-ghost" checked /> Rette soppresse (fantasma)</label>
          <label><input type="checkbox" id="t3-lyr-deptharcs" checked /> Archi profondità Δρ_min</label>
          <label><input type="checkbox" id="t3-lyr-delaunay" checked /> Delaunay &amp; Circocerchio (n=4)</label>
          <label><input type="checkbox" id="t3-lyr-salcone" checked /> Cono camera salienza</label>
        </div>
        <p class="hint">Trascina i <strong>landmark</strong> o il marker <strong>cam</strong> con il tasto sinistro. Pan: 2 dita / tasto dx / Spazio+drag / <code>✋</code>.</p>
      </div>

      <div class="ctrl-sec">
        <div class="ctrl-sec-title">Salienza Stratificata (no Top-K)</div>
        <div class="control-group" style="margin-bottom:8px">
          <div class="mode-seg" id="t3-salmap-seg">
            <button class="seg-btn active" data-salmap="filtered">Filtrata (Salienza)</button>
            <button class="seg-btn" data-salmap="full">Completa (A_LF)</button>
          </div>
        </div>
        <div class="control-group">
          <label>Tier 1 · k_left <span class="val" id="t3-kleft-val">6</span></label>
          <input id="t3-kleft" type="range" min="0" max="${MAX_LANDMARKS}" step="1" value="6" />
        </div>
        <div class="control-group">
          <label>Tier 2 · k_front <span class="val" id="t3-kfront-val">4</span></label>
          <input id="t3-kfront" type="range" min="0" max="${MAX_LANDMARKS}" step="1" value="4" />
        </div>
        <div class="control-group">
          <label>Margine Δρ_min <span class="val" id="t3-dmargin-val">0.15 m</span></label>
          <input id="t3-dmargin" type="range" min="0.00" max="2.50" step="0.05" value="0.15" />
        </div>
      </div>
    `,
    mapTitle: "Arrangiamento A_LF — Trascina landmark (3–5 consigliati)",
    mapActionsHTML: `<span id="t3-meta" class="badge badge-navy">—</span>`,
    mapStageHTML: `
      <canvas id="t3-map-canvas"></canvas>
      <div id="t3-coords" class="coords-badge">mode: A_LF | r_nyq: 0.30 m</div>
      <div class="sb-mini-legend">
        <span><i class="sw" style="background:rgba(22,128,60,0.28);border:1px solid #16803C;height:7px"></i>Stable</span>
        <span><i class="sw" style="background:rgba(200,16,46,0.32);border:1px solid #C8102E;height:7px"></i>Sliver</span>
        <span><i class="sw" style="background:#007A87;height:5px"></i>T2</span>
        <span><i class="sw" style="background:#2E66B2;height:5px"></i>T1</span>
        <span><i class="sw" style="background:#16803C;height:5px"></i>T0</span>
        <span><i class="sw" style="background:rgba(217,119,6,0.45);height:5px"></i>Δρ&lt;min</span>
      </div>
    `,
    outputRailLabel: "Metriche",
    outputLayout: "stack",
    topCards: [
      {
        key: "scaling",
        title: "Curve F_L, F_F, F_LF & Frazione Realizzabile",
        metaId: "t3-scale-meta",
        metaText: "—",
        stageHTML: `<canvas id="t3-scale-canvas"></canvas>`,
      },
      {
        key: "diag",
        title: "Nyquist, Order Type & Delaunay",
        metaId: "t3-diag-meta",
        metaText: "—",
        allowCollapseOutput: true,
        stageHTML: `<div id="t3-diag-body" class="pane-body" style="padding:8px 10px;font-size:11px"></div>`,
      },
    ],
    bottomHTML: `
      <div class="sb-state-card" id="t3-sal-header">
        <span class="muted">Salienza stratificata (Tier 0 preserva sempre tutti gli oggetti visibili in V(x)).</span>
      </div>
      <div id="t3-sal-table" class="pane-body" style="padding:6px 10px;font-size:11px"></div>
    `,
    onResize: () => renderAllRef(),
  });

  const selPreset = container.querySelector("#t3-preset");
  const btnAdd = container.querySelector("#t3-btn-add");
  const btnRem = container.querySelector("#t3-btn-rem");
  const rNyqEl = container.querySelector("#t3-rnyq");
  const kLeftEl = container.querySelector("#t3-kleft");
  const kFrontEl = container.querySelector("#t3-kfront");
  const dMarginEl = container.querySelector("#t3-dmargin");
  const lyrCells = container.querySelector("#t3-lyr-cells");
  const lyrCircles = container.querySelector("#t3-lyr-circles");
  const lyrLines = container.querySelector("#t3-lyr-lines");
  const lyrGhost = container.querySelector("#t3-lyr-ghost");
  const lyrDepthArcs = container.querySelector("#t3-lyr-deptharcs");
  const lyrDelaunay = container.querySelector("#t3-lyr-delaunay");
  const lyrSalCone = container.querySelector("#t3-lyr-salcone");
  const mapCanvas = container.querySelector("#t3-map-canvas");
  const scaleCanvas = container.querySelector("#t3-scale-canvas");
  const coordsEl = container.querySelector("#t3-coords");

  let presets = [];
  let mode = "LF";
  let salMapMode = "filtered"; // "filtered" | "full"
  let rNyquist = 0.30;
  let kLeft = 6;
  let kFront = 4;
  let minDepthMargin = 0.15;
  let landmarks = { A: [0.0, 0.0], B: [4.0, 0.0], C: [1.0, 3.0] };
  let cone = { r_min: 0.8, r_max: 7.5, alpha_deg: 45.0 };
  let saliencePose = { qx: 2.0, qy: -2.0, theta_deg: 90.0 };
  let salienceCone = { r_min: 0.4, r_max: 7.5, alpha_deg: 55.0 };
  let bounds = [-4, 6, -4, 6];
  let arrData = null;
  let lastFullActual = null;
  let lastFullN4 = null;
  let lastFullDegen = null;
  let salData = null;
  let arrLoading = false;
  let camManuallyPlaced = false;
  let mapCamera = createMapCamera();
  let lastVp = null;
  let dragKind = null;
  let dragId = null;
  let hoveredId = null;
  let hoveredCell = null;

  function renderDiagnostics() {
    const diagBody = container.querySelector("#t3-diag-body");
    const diagMeta = container.querySelector("#t3-diag-meta");
    const scaleMeta = container.querySelector("#t3-scale-meta");
    const metaEl = container.querySelector("#t3-meta");

    if (!arrData) {
      diagBody.innerHTML = `<span class="muted">Caricamento geometria combinatoria…</span>`;
      return;
    }

    const nyq = computeClientNyquist(arrData.cells, rNyquist);
    const theo = arrData.theoretical;
    const act = arrData.actual || lastFullActual;
    const ratioVal = act ? act.realizable_fraction : theo.realizable_fraction;
    const ratioPct = (ratioVal * 100).toFixed(ratioVal < 0.01 ? 3 : 1);

    metaEl.textContent = arrLoading
      ? `⏳ n=${Object.keys(landmarks).length}…`
      : `n=${arrData.n_objects} · ${nyq.stable_count} stable / ${nyq.sliver_count} sliver`;
    scaleMeta.textContent = act ? `F_LF=${act.F_LF} (${ratioPct}%)` : `F_LF≤${theo.F_LF}`;
    const n4 = arrData.actual ? arrData.n4_diagnostics : lastFullN4;
    diagMeta.textContent = n4 ? n4.order_type : `n=${arrData.n_objects}`;

    let n4Html = "";
    if (n4) {
      if (n4.order_type === "convex_quad") {
        const d = n4.delaunay;
        const badgeCls = d.is_cocircular ? "badge-amber" : d.is_near_cocircular ? "badge-amber" : "badge-teal";
        const diagTxt = d.delaunay_diagonal ? d.delaunay_diagonal.join("–") : "cocircolare";
        const forbTxt = d.forbidden_closest_opposite_pair ? `{${d.forbidden_closest_opposite_pair.join(",")}}` : "—";
        n4Html = `
          <div style="margin-top:8px;padding-top:7px;border-top:1px solid var(--border-soft)">
            <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:4px">
              <span class="badge ${badgeCls}">convex_quad · ${n4.actual_outer_orders}/${n4.expected_outer_orders} ordini est.</span>
              ${d.is_near_cocircular ? `<span class="badge badge-amber">quasi-cocircolare</span>` : ""}
            </div>
            <div class="mono" style="font-size:10px;line-height:1.45">
              ∠${n4.hull[0]}+∠${n4.hull[2]} = <b>${d.angle_sum_ac_deg.toFixed(2)}°</b> · ∠${n4.hull[1]}+∠${n4.hull[3]} = <b>${d.angle_sum_bd_deg.toFixed(2)}°</b><br/>
              Diagonale Delaunay: <b style="color:${PALETTE.emerald}">${escapeHtml(diagTxt)}</b> · ΔR=${d.d_offset_m.toFixed(4)} m<br/>
              Coppia più vicina vietata: <b style="color:${PALETTE.red}">${escapeHtml(forbTxt)}</b>
            </div>
          </div>`;
      } else if (n4.order_type === "interior_point") {
        n4Html = `
          <div style="margin-top:8px;padding-top:7px;border-top:1px solid var(--border-soft)">
            <span class="badge badge-navy">interior_point · ${n4.actual_outer_orders}/${n4.expected_outer_orders} ordini est.</span>
            <div class="mono" style="font-size:10px;margin-top:4px">
              Interno: <b>${escapeHtml(n4.interior_landmark)}</b> ∈ int(△${escapeHtml(n4.hull.join(""))})<br/>
              ${escapeHtml(n4.forbidden_farthest_landmark)} non può mai essere il più lontano in κ.
            </div>
          </div>`;
      } else {
        n4Html = `
          <div style="margin-top:8px;padding-top:7px;border-top:1px solid var(--border-soft)">
            <span class="badge badge-crimson">${escapeHtml(n4.order_type)}</span>
          </div>`;
      }
    }

    const deg = (arrData.actual ? arrData.degeneracies : lastFullDegen) || {};
    const degNotes = [];
    if ((deg.collinear_triples || []).length) degNotes.push(`${deg.collinear_triples.length} collineari`);
    if ((deg.equilateral_triples || []).length) degNotes.push(`${deg.equilateral_triples.length} equilatero`);
    else if ((deg.isosceles_triples || []).length) degNotes.push(`${deg.isosceles_triples.length} isoscele`);
    if ((deg.parallel_line_pairs || []).length) degNotes.push(`${deg.parallel_line_pairs.length} rette //`);
    if ((deg.cocircular_quads || []).length) degNotes.push(`${deg.cocircular_quads.length} cocircolare`);

    const fullNyq = arrData.apply_salience ? arrData.full_nyquist : null;
    const sliverDeltaHtml = (() => {
      if (!fullNyq) return "";
      const before = fullNyq.sliver_count;
      const after = nyq.sliver_count;
      if (before <= 0) return "";
      const redPct = Math.round(((before - after) / before) * 100);
      return `<span class="badge badge-teal">Sliver: ${before} → ${after} (${redPct >= 0 ? "−" : "+"}${Math.abs(redPct)}%)</span>`;
    })();

    const fLStr = act ? `<b>${act.F_L}</b>` : `<span class="muted">~</span>`;
    const fFStr = act ? `<b>${act.F_F}</b>` : `<span class="muted">~</span>`;
    const fLFStr = act ? `<b>${act.F_LF}</b>` : `<span class="muted">~</span>`;
    const o5Str = act ? `≤${act.fiber_bound_o_n5}` : `≤${theo.fiber_bound_o_n5}`;

    diagBody.innerHTML = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 8px" class="mono">
        <div>F_L: ${fLStr} <span class="muted">/ ${theo.F_L}</span></div>
        <div>F_F: ${fFStr} <span class="muted">/ ${theo.F_F}</span></div>
        <div>F_LF: ${fLFStr} <span class="muted">/ ${theo.F_LF}</span></div>
        <div>(n!)²: <b>${theo.syntactic_pairs}</b></div>
        <div>Ratio: <b>${ratioPct}%</b></div>
        <div>O(n⁵): <b>${o5Str}</b></div>
      </div>
      <div style="margin-top:7px;padding-top:6px;border-top:1px solid var(--border-soft)">
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:3px">
          <span class="badge badge-emerald">Stable: ${nyq.stable_count}</span>
          <span class="badge badge-crimson">Sliver: ${nyq.sliver_count}</span>
          ${sliverDeltaHtml}
          <span class="badge badge-slate">r_nyq=${rNyquist.toFixed(2)} m</span>
        </div>
        <div class="mono" style="font-size:10px;color:#475569">
          ${arrData.apply_salience ? `Vista mappa: <b>filtrata da salienza</b> (${arrData.lines.length} rette attive / ${arrData.lines.length + (arrData.suppressed_lines || []).length} totali)<br/>` : ""}
          r_in min/med/max: ${nyq.min_r_in.toFixed(3)} / ${nyq.median_r_in.toFixed(3)} / ${nyq.max_r_in.toFixed(3)} m<br/>
          Area stable/sliver: ${nyq.stable_area_m2.toFixed(2)} / ${nyq.sliver_area_m2.toFixed(2)} m²
          ${degNotes.length ? `<br/><span style="color:${PALETTE.amber}">Degen: ${escapeHtml(degNotes.join(", "))}</span>` : ""}
        </div>
      </div>
      ${n4Html}
    `;
  }

  function renderSalienceTable() {
    const hdr = container.querySelector("#t3-sal-header");
    const tbl = container.querySelector("#t3-sal-table");
    if (!salData) {
      tbl.innerHTML = `<span class="muted">In attesa del calcolo salienza…</span>`;
      return;
    }
    const rawN = salData.raw_visible.length;
    const filtN = salData.filtered_visible.length;
    const pct = rawN === 0 ? 100 : Math.round((filtN / rawN) * 100);
    hdr.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;width:100%">
        <div>
          <span class="badge badge-emerald">Tier 0 |V(x)|: ${filtN}/${rawN} (${pct}%)</span>
          <span class="badge badge-blue">T1 left_of: ${salData.kept_left_count}</span>
          <span class="badge badge-teal">T2 in_front: ${salData.kept_front_count}</span>
        </div>
        <span class="mono muted" style="font-size:10px">cam (${saliencePose.qx.toFixed(1)}, ${saliencePose.qy.toFixed(1)}) θ=${Math.round(saliencePose.theta_deg)}°</span>
      </div>
    `;
    const rows = salData.object_scores || [];
    if (!rows.length) {
      tbl.innerHTML = `<span class="muted">Nessun oggetto visibile dal punto camera attuale. Trascina i landmark o cambia preset.</span>`;
      return;
    }
    const rawRels = (salData.raw_view && salData.raw_view.relations) || [];
    const keptRels = (salData.filtered_view && salData.filtered_view.relations) || [];
    const keptKeySet = new Set(keptRels.map((r) => `${r[0]}:${r[1]}:${r[2]}`));
    const depthById = Object.fromEntries(rows.map((r) => [r.obj_id, r.depth]));
    const fmtPair = (r) => r[0] === "left_of" ? `${r[1]}≺L${r[2]}` : `${r[1]}≺F${r[2]}`;
    const keptPairs = keptRels.map(fmtPair);
    const suppressedFrontMargin = [];
    const suppressedOther = [];
    for (const r of rawRels) {
      const k = `${r[0]}:${r[1]}:${r[2]}`;
      if (keptKeySet.has(k)) continue;
      if (r[0] === "in_front_of" && salData.tier2_objects.includes(r[1]) && salData.tier2_objects.includes(r[2])) {
        const da = depthById[r[1]];
        const db = depthById[r[2]];
        if (da !== null && db !== null && Math.abs(da - db) < minDepthMargin) {
          suppressedFrontMargin.push(`${fmtPair(r)} (Δρ=${Math.abs(da - db).toFixed(2)}m)`);
          continue;
        }
      }
      suppressedOther.push(fmtPair(r));
    }

    tbl.innerHTML = `
      <table style="width:100%;border-collapse:collapse;font-size:10.5px" class="mono">
        <thead>
          <tr style="border-bottom:1px solid var(--border);color:#475569;text-align:left">
            <th style="padding:3px 4px">Obj</th>
            <th style="padding:3px 4px">Score</th>
            <th style="padding:3px 4px">Depth</th>
            <th style="padding:3px 4px">|u_x|</th>
            <th style="padding:3px 4px;text-align:center" title="Tier 0: presenza sempre mantenuta">T0</th>
            <th style="padding:3px 4px;text-align:center" title="Tier 1: top k_left per left_of">T1 L</th>
            <th style="padding:3px 4px;text-align:center" title="Tier 2: top k_front per in_front_of">T2 F</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r) => `
            <tr style="border-bottom:1px solid var(--border-soft)">
              <td style="padding:3px 4px;font-weight:700">${escapeHtml(r.obj_id)}</td>
              <td style="padding:3px 4px">${formatNum(r.score, 3)}</td>
              <td style="padding:3px 4px">${r.depth !== null ? r.depth.toFixed(2) + "m" : "—"}</td>
              <td style="padding:3px 4px">${r.abs_ux !== null ? r.abs_ux.toFixed(2) : "—"}</td>
              <td style="padding:3px 4px;text-align:center;color:${PALETTE.emerald}">✓</td>
              <td style="padding:3px 4px;text-align:center;color:${r.in_left ? PALETTE.blue : "#94a3b8"}">${r.in_left ? "✓" : "·"}</td>
              <td style="padding:3px 4px;text-align:center;color:${r.in_front ? PALETTE.teal : "#94a3b8"}">${r.in_front ? "✓" : "·"}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
      <div class="muted mono" style="font-size:9.5px;margin-top:5px;line-height:1.45">
        Relazioni: <b>${salData.kept_relation_count}/${salData.raw_relation_count}</b> conservate
        (soppresse L:${salData.suppressed_left_count}, F:${salData.suppressed_front_count} · rapporto ${salData.compression_ratio.toFixed(2)})
        ${keptPairs.length ? `<br/><span style="color:${PALETTE.emerald}">Tenute:</span> ${escapeHtml(keptPairs.slice(0, 12).join(", "))}${keptPairs.length > 12 ? ` (+${keptPairs.length - 12})` : ""}` : ""}
        ${suppressedFrontMargin.length ? `<br/><span style="color:${PALETTE.amber}">Tagliate Δρ_min:</span> ${escapeHtml(suppressedFrontMargin.slice(0, 8).join(", "))}` : ""}
        ${suppressedOther.length ? `<br/><span style="color:#64748b">Tagliate k_L/k_F:</span> ${escapeHtml(suppressedOther.slice(0, 8).join(", "))}${suppressedOther.length > 8 ? ` (+${suppressedOther.length - 8})` : ""}` : ""}
      </div>
    `;
  }

  function renderAll() {
    container.querySelector("#t3-rnyq-val").textContent = `${rNyquist.toFixed(2)} m`;
    container.querySelector("#t3-kleft-val").textContent = String(kLeft);
    container.querySelector("#t3-kfront-val").textContent = String(kFront);
    container.querySelector("#t3-dmargin-val").textContent = `${minDepthMargin.toFixed(2)} m`;
    mapTitleEl.textContent = `Arrangiamento A_${mode} — Trascina landmark (${Object.keys(landmarks).length})`;

    const hoverInfo = hoveredCell
      ? ` | cell#${hoveredCell.id} r_in=${hoveredCell.r_in.toFixed(3)}m A=${hoveredCell.area.toFixed(2)}m²`
      : "";
    coordsEl.textContent = `mode: A_${mode} | r_nyq: ${rNyquist.toFixed(2)} m${hoverInfo}`;

    const { w, h, dpr } = fitCanvas(mapCanvas);
    const ctx = mapCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#FCFDFE";
    ctx.fillRect(0, 0, w, h);

    const vp = makeViewport(bounds, w, h, mapCamera);
    lastVp = vp;
    drawAxes(ctx, w, h, bounds, vp);

    if (arrData) {
      // 1. Cells colored by live Nyquist r_in vs r_nyquist
      if (lyrCells.checked) {
        for (const c of arrData.cells) {
          const verts = c.vertices;
          if (!verts || verts.length < 3) continue;
          const isStable = c.r_in >= rNyquist;
          const isHov = hoveredCell && hoveredCell.id === c.id;
          ctx.beginPath();
          verts.forEach(([vx, vy], i) => {
            const [px, py] = vp.toPx(vx, vy);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          if (isStable) {
            ctx.fillStyle = isHov ? "rgba(22, 128, 60, 0.34)" : c.is_external ? "rgba(22, 128, 60, 0.14)" : "rgba(22, 128, 60, 0.24)";
          } else {
            ctx.fillStyle = isHov ? "rgba(200, 16, 46, 0.42)" : "rgba(200, 16, 46, 0.22)";
          }
          ctx.fill();
          ctx.strokeStyle = isHov ? PALETTE.navy : "rgba(71, 85, 105, 0.28)";
          ctx.lineWidth = isHov ? 1.8 : 0.7;
          ctx.stroke();
        }
      }

      // 2. Chebyshev inscribed circles
      if (lyrCircles.checked) {
        ctx.save();
        for (const c of arrData.cells) {
          if (c.r_in < 0.015) continue;
          const [cx, cy] = vp.toPx(c.chebyshev_center[0], c.chebyshev_center[1]);
          const rp = c.r_in * vp.scale;
          if (rp < 2.2) continue;
          const isStable = c.r_in >= rNyquist;
          ctx.strokeStyle = isStable ? "rgba(22, 128, 60, 0.55)" : "rgba(200, 16, 46, 0.65)";
          ctx.lineWidth = isStable ? 1.0 : 1.1;
          ctx.setLineDash(isStable ? [] : [2, 2]);
          ctx.beginPath();
          ctx.arc(cx, cy, rp, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3a. Ghost suppressed lines (when salience filtering is active)
      if (lyrLines.checked && lyrGhost.checked && arrData.suppressed_lines && arrData.suppressed_lines.length) {
        ctx.save();
        for (const ln of arrData.suppressed_lines) {
          if (!ln.p1 || !ln.p2) continue;
          const [x1, y1] = vp.toPx(ln.p1[0], ln.p1[1]);
          const [x2, y2] = vp.toPx(ln.p2[0], ln.p2[1]);
          if (ln.reason === "depth_margin") {
            ctx.strokeStyle = "rgba(217, 119, 6, 0.44)";
            ctx.lineWidth = 1.15;
            ctx.setLineDash([4, 4]);
          } else if (ln.reason === "bearing_margin") {
            ctx.strokeStyle = "rgba(46, 102, 178, 0.44)";
            ctx.lineWidth = 1.15;
            ctx.setLineDash([4, 4]);
          } else {
            ctx.strokeStyle = "rgba(148, 163, 184, 0.30)";
            ctx.lineWidth = 0.85;
            ctx.setLineDash([2, 3]);
          }
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3b. Active arrangement lines A_L (solid navy) and A_F (dashed teal)
      if (lyrLines.checked) {
        ctx.save();
        for (const ln of arrData.lines) {
          if (!ln.p1 || !ln.p2) continue;
          const [x1, y1] = vp.toPx(ln.p1[0], ln.p1[1]);
          const [x2, y2] = vp.toPx(ln.p2[0], ln.p2[1]);
          ctx.strokeStyle = ln.kind === "left_of" ? "rgba(27, 54, 93, 0.78)" : "rgba(0, 122, 135, 0.78)";
          ctx.lineWidth = arrData.apply_salience ? 1.65 : 1.25;
          ctx.setLineDash(ln.kind === "left_of" ? [] : [6, 4]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 4. n=4 Hull, Empty Circumcircles & Delaunay Flip Diagonals
      if (lyrDelaunay.checked && arrData.n4_diagnostics) {
        const n4 = arrData.n4_diagnostics;
        const hull = n4.hull || [];
        if (hull.length >= 3) {
          ctx.save();
          ctx.beginPath();
          hull.forEach((id, i) => {
            const p = landmarks[id];
            if (!p) return;
            const [px, py] = vp.toPx(p[0], p[1]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.strokeStyle = PALETTE.navy;
          ctx.lineWidth = 2.0;
          ctx.stroke();
          ctx.restore();
        }
        const d = n4.delaunay;
        if (d) {
          ctx.save();
          for (const cc of d.empty_circumcircles || []) {
            const [cx, cy] = vp.toPx(cc.center[0], cc.center[1]);
            ctx.strokeStyle = "rgba(0, 122, 135, 0.85)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.arc(cx, cy, cc.radius * vp.scale, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.setLineDash([]);
          if (d.delaunay_diagonal) {
            const [a, b] = d.delaunay_diagonal;
            const [x1, y1] = vp.toPx(landmarks[a][0], landmarks[a][1]);
            const [x2, y2] = vp.toPx(landmarks[b][0], landmarks[b][1]);
            ctx.strokeStyle = PALETTE.emerald;
            ctx.lineWidth = 2.6;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
          }
          if (d.non_delaunay_diagonal) {
            const [a, b] = d.non_delaunay_diagonal;
            const [x1, y1] = vp.toPx(landmarks[a][0], landmarks[a][1]);
            const [x2, y2] = vp.toPx(landmarks[b][0], landmarks[b][1]);
            ctx.strokeStyle = PALETTE.red;
            ctx.lineWidth = 1.6;
            ctx.setLineDash([5, 5]);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      drawScalingCurvesChart(scaleCanvas, arrData.scaling_curve, arrData.n_objects);
    }

    if (lyrSalCone.checked) {
      drawSensorCone(ctx, vp, saliencePose, salienceCone);
      const [cx, cy] = vp.toPx(saliencePose.qx, saliencePose.qy);
      const thRad = (saliencePose.theta_deg * Math.PI) / 180;
      const alRad = (salienceCone.alpha_deg * Math.PI) / 180;

      // Iso-depth concentric arcs for Tier 2 landmarks + amber bands where Δρ < Δρ_min
      if (lyrDepthArcs.checked && salData && Array.isArray(salData.object_scores)) {
        const t2Objs = salData.object_scores
          .filter((s) => s.in_front && Number.isFinite(s.depth))
          .sort((a, b) => a.depth - b.depth);
        const aStart = -(thRad + alRad);
        const aEnd = -(thRad - alRad);
        ctx.save();
        for (let i = 0; i < t2Objs.length - 1; i++) {
          const r0 = t2Objs[i].depth;
          const r1 = t2Objs[i + 1].depth;
          if (r1 - r0 < minDepthMargin && r1 > r0) {
            ctx.beginPath();
            ctx.arc(cx, cy, r1 * vp.scale, aStart, aEnd, false);
            ctx.arc(cx, cy, r0 * vp.scale, aEnd, aStart, true);
            ctx.closePath();
            ctx.fillStyle = "rgba(217, 119, 6, 0.17)";
            ctx.fill();
          }
        }
        for (let i = 0; i < t2Objs.length; i++) {
          const r = t2Objs[i].depth;
          const tooClose =
            (i > 0 && r - t2Objs[i - 1].depth < minDepthMargin) ||
            (i < t2Objs.length - 1 && t2Objs[i + 1].depth - r < minDepthMargin);
          ctx.beginPath();
          ctx.arc(cx, cy, r * vp.scale, aStart, aEnd, false);
          ctx.strokeStyle = tooClose ? "rgba(217, 119, 6, 0.72)" : "rgba(0, 122, 135, 0.36)";
          ctx.lineWidth = tooClose ? 1.35 : 0.9;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
        }
        ctx.restore();
      }

      const [hx, hy] = vp.toPx(
        saliencePose.qx + 0.45 * Math.cos(thRad),
        saliencePose.qy + 0.45 * Math.sin(thRad),
      );
      ctx.save();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(hx, hy);
      ctx.stroke();
      ctx.fillStyle = hoveredId === "__cam__" || dragKind === "cam" ? PALETTE.blue : "#0f172a";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 7.5px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("cam", cx, cy + 0.5);
      ctx.restore();
    }

    const visSet = new Set(salData ? salData.filtered_visible : []);
    drawLandmarks(ctx, vp, landmarks, visSet, hoveredId || dragId);

    // Tier 0 / Tier 1 / Tier 2 rings and mini badges directly on visible landmarks
    if (salData && Array.isArray(salData.object_scores)) {
      ctx.save();
      for (const s of salData.object_scores) {
        const pt = landmarks[s.obj_id];
        if (!pt) continue;
        const [lx, ly] = vp.toPx(pt[0], pt[1]);
        const tierCol = s.tier === 2 ? PALETTE.teal : s.tier === 1 ? PALETTE.blue : PALETTE.emerald;
        const tierLbl = `T${s.tier}`;
        ctx.beginPath();
        ctx.arc(lx, ly, 16.5, 0, Math.PI * 2);
        ctx.strokeStyle = tierCol;
        ctx.lineWidth = s.tier === 2 ? 2.4 : s.tier === 1 ? 2.0 : 1.7;
        ctx.setLineDash(s.tier === 0 ? [3, 2] : []);
        ctx.stroke();
        ctx.setLineDash([]);

        const bx = lx + 12;
        const by = ly - 12;
        ctx.fillStyle = tierCol;
        ctx.beginPath();
        ctx.roundRect(bx - 9, by - 6.5, 18, 12.5, 4);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.0;
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 7.5px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tierLbl, bx, by);
      }
      ctx.restore();
    }

    renderDiagnostics();
    renderSalienceTable();
  }

  renderAllRef = renderAll;

  const fetchArrangements = createSingleFlight(async () => {
    arrLoading = true;
    const nObj = Object.keys(landmarks).length;
    const metaEl = container.querySelector("#t3-meta");
    if (metaEl && nObj > 4) {
      metaEl.textContent = `⏳ n=${nObj}…`;
    }
    try {
      const resp = await fetch("/api/lab/qsr/arrangements", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          landmarks,
          cone,
          mode,
          r_nyquist: rNyquist,
          apply_salience: salMapMode === "filtered",
          include_full_diagnostics: true,
          salience_cone: salienceCone,
          qx: saliencePose.qx,
          qy: saliencePose.qy,
          theta_deg: saliencePose.theta_deg,
          k_left: kLeft,
          k_front: kFront,
          min_depth_margin_m: minDepthMargin,
        }),
      });
      if (!resp.ok) return;
      arrData = await resp.json();
      if (arrData.actual) {
        lastFullActual = arrData.actual;
        lastFullN4 = arrData.n4_diagnostics;
        lastFullDegen = arrData.degeneracies;
      }
      if (arrData.salience) {
        salData = arrData.salience;
      }
      bounds = arrData.bounds;
      hoveredCell = null;
    } finally {
      arrLoading = false;
      renderAll();
    }
  });

  const fetchSalience = createSingleFlight(async () => {
    const resp = await fetch("/api/lab/qsr/salience", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        landmarks,
        cone: salienceCone,
        qx: saliencePose.qx,
        qy: saliencePose.qy,
        theta_deg: saliencePose.theta_deg,
        k_left: kLeft,
        k_front: kFront,
        min_depth_margin_m: minDepthMargin,
      }),
    });
    if (!resp.ok) return;
    salData = await resp.json();
    renderAll();
  });

  function refreshAll() {
    store.update({ landmarks: { ...landmarks }, cone: { ...cone } });
    // Single HTTP call in filtered mode (arrangements already embeds salience)
    fetchArrangements();
    if (salMapMode !== "filtered") {
      fetchSalience();
    }
  }

  function applyPreset(name) {
    const pr = presets.find((p) => p.name === name);
    if (!pr) return;
    landmarks = Object.fromEntries(Object.entries(pr.world).map(([k, v]) => [k, [v[0], v[1]]]));
    cone = { ...pr.sensor };
    camManuallyPlaced = false;
    lastFullActual = null;
    lastFullN4 = null;
    lastFullDegen = null;
    const aimed = aimPoseAtLandmarks(landmarks, cone);
    saliencePose = aimed.pose;
    salienceCone = aimed.coneEff;
    mapCamera = createMapCamera();
    btnAdd.disabled = Object.keys(landmarks).length >= MAX_LANDMARKS;
    btnRem.disabled = Object.keys(landmarks).length <= 2;
    refreshAll();
  }

  // Bind zoom/pan (leftDragPan=false so left-drag moves landmarks directly!)
  const camCtrl = bindMapZoomPan(mapCanvas, {
    getCamera: () => mapCamera,
    setCamera: (next) => { mapCamera = next; },
    getBaseBounds: () => bounds,
    onChange: () => renderAll(),
    controlsEl: mapZoomEl,
    leftDragPan: false,
  });

  function hitLandmark(px, py) {
    if (!lastVp) return null;
    for (const id of Object.keys(landmarks)) {
      const [lx, ly] = lastVp.toPx(landmarks[id][0], landmarks[id][1]);
      if (Math.hypot(px - lx, py - ly) <= 16) return id;
    }
    return null;
  }

  function hitCam(px, py) {
    if (!lastVp || !lyrSalCone.checked) return false;
    const [cx, cy] = lastVp.toPx(saliencePose.qx, saliencePose.qy);
    return Math.hypot(px - cx, py - cy) <= 15;
  }

  mapCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || camCtrl.isPanMode() || camCtrl.isSpaceDown()) return;
    const rect = mapCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const hit = hitLandmark(px, py);
    if (hit) {
      dragKind = "landmark";
      dragId = hit;
      mapCanvas.setPointerCapture(e.pointerId);
      mapCanvas.style.cursor = "grabbing";
      return;
    }
    if (hitCam(px, py)) {
      dragKind = "cam";
      dragId = "__cam__";
      mapCanvas.setPointerCapture(e.pointerId);
      mapCanvas.style.cursor = "grabbing";
    }
  });

  mapCanvas.addEventListener("pointermove", (e) => {
    const rect = mapCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    if (dragKind === "landmark" && dragId && lastVp) {
      const [wx, wy] = lastVp.toWorld(px, py);
      landmarks[dragId] = [Number(wx.toFixed(3)), Number(wy.toFixed(3))];
      if (!camManuallyPlaced) {
        const aimed = aimPoseAtLandmarks(landmarks, cone);
        saliencePose = aimed.pose;
        salienceCone = aimed.coneEff;
      }
      renderAll();
      if (Object.keys(landmarks).length <= 4) {
        refreshAll();
      } else {
        const metaEl = container.querySelector("#t3-meta");
        if (metaEl) metaEl.textContent = `rilascia per ricalcolare (n=${Object.keys(landmarks).length})`;
      }
      return;
    }
    if (dragKind === "cam" && lastVp) {
      camManuallyPlaced = true;
      const [wx, wy] = lastVp.toWorld(px, py);
      const pts = Object.values(landmarks);
      const cx = pts.reduce((s, p) => s + p[0], 0) / Math.max(1, pts.length);
      const cy = pts.reduce((s, p) => s + p[1], 0) / Math.max(1, pts.length);
      const thDeg = (Math.atan2(cy - wy, cx - wx) * 180) / Math.PI;
      saliencePose = { qx: Number(wx.toFixed(2)), qy: Number(wy.toFixed(2)), theta_deg: Number(thDeg.toFixed(1)) };
      renderAll();
      if (salMapMode === "filtered") fetchArrangements();
      else fetchSalience();
      return;
    }
    const hit = hitLandmark(px, py);
    const overCam = !hit && hitCam(px, py);
    hoveredId = hit || (overCam ? "__cam__" : null);
    if (!camCtrl.isPanning() && !camCtrl.isPanMode()) {
      mapCanvas.style.cursor = hoveredId ? "grab" : "";
    }
    if (lastVp && arrData && lyrCells.checked) {
      const [wx, wy] = lastVp.toWorld(px, py);
      let found = null;
      for (const c of arrData.cells) {
        if (c.vertices && pointInPoly(wx, wy, c.vertices)) {
          found = c;
          break;
        }
      }
      if (found !== hoveredCell) {
        hoveredCell = found;
        renderAll();
      }
    }
  });

  const endDrag = () => {
    if (!dragKind) return;
    const wasLmDrag = dragKind === "landmark";
    dragKind = null;
    dragId = null;
    mapCanvas.style.cursor = hoveredId ? "grab" : "";
    if (wasLmDrag && Object.keys(landmarks).length > 4) {
      refreshAll(); // Compute arrangement, diagnostics & salience once on release for n > 4
    }
  };
  mapCanvas.addEventListener("pointerup", endDrag);
  mapCanvas.addEventListener("pointercancel", endDrag);
  mapCanvas.addEventListener("dblclick", (e) => {
    const rect = mapCanvas.getBoundingClientRect();
    if (hitCam(e.clientX - rect.left, e.clientY - rect.top)) {
      camManuallyPlaced = false;
      const aimed = aimPoseAtLandmarks(landmarks, cone);
      saliencePose = aimed.pose;
      salienceCone = aimed.coneEff;
      refreshAll();
    }
  });

  // Control bindings
  selPreset.addEventListener("change", () => applyPreset(selPreset.value));

  btnAdd.addEventListener("click", () => {
    const keys = Object.keys(landmarks);
    if (keys.length >= MAX_LANDMARKS) return;
    const nextLbl = [...LABELS].find((ch) => !(ch in landmarks)) || `P${keys.length + 1}`;
    const idx = keys.length;
    const pts = Object.values(landmarks);
    const cx = pts.reduce((s, p) => s + p[0], 0) / Math.max(1, pts.length);
    const cy = pts.reduce((s, p) => s + p[1], 0) / Math.max(1, pts.length);
    const ang = idx * 2.3999632297; // golden angle avoids collinear/cocircular degeneracies
    const rad = 1.35 + (idx % 4) * 0.48 + idx * 0.08;
    landmarks[nextLbl] = [
      Number((cx + rad * Math.cos(ang)).toFixed(2)),
      Number((cy + rad * Math.sin(ang)).toFixed(2)),
    ];
    if (!camManuallyPlaced) {
      const aimed = aimPoseAtLandmarks(landmarks, cone);
      saliencePose = aimed.pose;
      salienceCone = aimed.coneEff;
    }
    btnAdd.disabled = Object.keys(landmarks).length >= MAX_LANDMARKS;
    btnRem.disabled = Object.keys(landmarks).length <= 2;
    refreshAll();
  });

  btnRem.addEventListener("click", () => {
    const keys = Object.keys(landmarks).sort();
    if (keys.length <= 2) return;
    delete landmarks[keys[keys.length - 1]];
    if (!camManuallyPlaced) {
      const aimed = aimPoseAtLandmarks(landmarks, cone);
      saliencePose = aimed.pose;
      salienceCone = aimed.coneEff;
    }
    btnAdd.disabled = Object.keys(landmarks).length >= MAX_LANDMARKS;
    btnRem.disabled = Object.keys(landmarks).length <= 2;
    refreshAll();
  });

  container.querySelectorAll("#t3-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#t3-mode-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      mode = btn.dataset.mode;
      fetchArrangements();
    });
  });

  container.querySelectorAll("#t3-salmap-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#t3-salmap-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      salMapMode = btn.dataset.salmap;
      fetchArrangements();
    });
  });

  rNyqEl.addEventListener("input", () => {
    rNyquist = Number(rNyqEl.value);
    renderAll(); // Instant client-side reclassification over cached r_in values
  });

  kLeftEl.addEventListener("input", () => {
    kLeft = Number(kLeftEl.value);
    if (kFront > kLeft) {
      kFront = kLeft;
      kFrontEl.value = String(kFront);
    }
    renderAll();
    if (salMapMode === "filtered") fetchArrangements();
    else fetchSalience();
  });

  kFrontEl.addEventListener("input", () => {
    kFront = Math.min(Number(kFrontEl.value), kLeft);
    kFrontEl.value = String(kFront);
    renderAll();
    if (salMapMode === "filtered") fetchArrangements();
    else fetchSalience();
  });

  dMarginEl.addEventListener("input", () => {
    minDepthMargin = Number(dMarginEl.value);
    renderAll();
    if (salMapMode === "filtered") fetchArrangements();
    else fetchSalience();
  });

  [lyrCells, lyrCircles, lyrLines, lyrGhost, lyrDepthArcs, lyrDelaunay, lyrSalCone].forEach((el) => {
    el.addEventListener("change", () => renderAll());
  });

  // Load presets and initialize on worked_n3 (or first available)
  try {
    const resp = await fetch("/api/lab/scenarios");
    const data = await resp.json();
    presets = data.scenarios || [];
    selPreset.innerHTML = presets
      .map((p) => `<option value="${escapeHtml(p.name)}">${escapeHtml(p.label)}</option>`)
      .join("");
    const preferred = presets.find((p) => p.name === "convex_4") || presets.find((p) => p.name === "worked_n3") || presets[0];
    if (preferred) {
      selPreset.value = preferred.name;
      applyPreset(preferred.name);
      return;
    }
  } catch {
    // Fallback to initial defaults
  }
  refreshAll();
}
