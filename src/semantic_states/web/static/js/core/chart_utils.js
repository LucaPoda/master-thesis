/**
 * Lightweight Canvas chart helpers shared across tabs (Tabs 2, 5, 7).
 */
import { PALETTE } from "./palette.js";
import { fitCanvas } from "./canvas_2d.js";

export function formatNum(v, digits = 3) {
  return Number.isFinite(v) ? v.toFixed(digits) : "—";
}

/**
 * Dual-line telemetry chart plotting potential Φ(t) (blue) and clearance d_min(t) (emerald/red).
 */
export function drawHopTelemetryChart(canvas, frames) {
  const { w, h, dpr } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fcfdff";
  ctx.fillRect(0, 0, w, h);

  if (!frames || frames.length < 2) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Avvia un hop u → v per vedere Φ(t) e d_min(t)", w * 0.5, h * 0.5);
    return;
  }

  const padL = 38;
  const padR = 12;
  const padT = 18;
  const padB = 22;
  const pw = Math.max(40, w - padL - padR);
  const ph = Math.max(40, h - padT - padB);

  const pots = frames.map((f) => (Number.isFinite(f.potential) ? f.potential : 0));
  const clrs = frames.map((f) => (Number.isFinite(f.clearance) ? f.clearance : null));
  const allVals = [...pots, ...clrs.filter((v) => v !== null)];
  let yMin = Math.min(0, ...allVals);
  let yMax = Math.max(0.5, ...allVals);
  if (yMax - yMin < 0.2) yMax = yMin + 0.2;
  const padY = 0.08 * (yMax - yMin);
  yMin -= padY;
  yMax += padY;

  const xOf = (i) => padL + (i / Math.max(1, frames.length - 1)) * pw;
  const yOf = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;

  // Zero reference line
  const y0 = yOf(0);
  ctx.strokeStyle = "#CBD5E1";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, y0);
  ctx.lineTo(padL + pw, y0);
  ctx.stroke();
  ctx.setLineDash([]);

  // Axes
  ctx.strokeStyle = "#94A3B8";
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + ph);
  ctx.lineTo(padL + pw, padT + ph);
  ctx.stroke();

  // Plot Φ(t)
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  pots.forEach((v, i) => {
    const x = xOf(i);
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Plot d_min(t)
  const clrCol = clrs.some((v) => v !== null && v < 0.05) ? PALETTE.red : PALETTE.emerald;
  ctx.strokeStyle = clrCol;
  ctx.lineWidth = 1.7;
  let started = false;
  ctx.beginPath();
  clrs.forEach((v, i) => {
    if (v === null) return;
    const x = xOf(i);
    const y = yOf(v);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else ctx.lineTo(x, y);
  });
  if (started) ctx.stroke();

  // Labels
  ctx.fillStyle = "#475569";
  ctx.font = "9px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(yMax.toFixed(2), padL - 4, padT + 4);
  ctx.fillText(yMin.toFixed(2), padL - 4, padT + ph - 4);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("step", padL + pw * 0.5, padT + ph + 5);

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = PALETTE.blue;
  ctx.fillText("— Φ(t)", padL + 6, 4);
  ctx.fillStyle = clrCol;
  ctx.fillText("— d_min(t)", padL + 58, 4);
}

/**
 * Dual-axis chart plotting F_L, F_F, F_LF vs n (left linear axis: # cells) and
 * log10(F_LF / (n!)^2) realizable fraction (right logarithmic axis: %).
 * Dynamically scales up to n=10 when activeN > 6.
 */
export function drawScalingCurvesChart(canvas, scalingCurve, activeN = null) {
  const { w, h, dpr } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fcfdff";
  ctx.fillRect(0, 0, w, h);

  if (!scalingCurve || scalingCurve.length < 2) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Curve teoriche F_L, F_F, F_LF non disponibili", w * 0.5, h * 0.5);
    return;
  }

  const nCap = Math.max(6, Math.min(10, Number(activeN) || 6));
  const rows = scalingCurve.filter((r) => r.n >= 2 && r.n <= nCap);
  if (rows.length < 2) return;

  const padL = 44;
  const padR = 52;
  const padT = 46;
  const padB = 24;
  const pw = Math.max(40, w - padL - padR);
  const ph = Math.max(40, h - padT - padB);

  const nMin = rows[0].n;
  const nMax = rows[rows.length - 1].n;
  const yMax = Math.max(10, ...rows.map((r) => r.F_LF)) * 1.12;

  const logVals = rows.map((r) => Math.log10(Math.max(r.realizable_fraction || 1e-12, 1e-12)));
  const logMin = Math.floor(Math.min(-3.5, ...logVals));
  const logMax = 0.15;

  const xOf = (nVal) => padL + ((nVal - nMin) / Math.max(1, nMax - nMin)) * pw;
  const yLeft = (v) => padT + ph - (v / yMax) * ph;
  const yRight = (lv) => padT + ph - ((lv - logMin) / Math.max(0.5, logMax - logMin)) * ph;

  // Helper to format tiny probabilities cleanly
  const fmtPct = (frac) => {
    const pct = frac * 100;
    if (pct >= 1) return `${pct.toFixed(1)}%`;
    if (pct >= 0.01) return `${pct.toFixed(3)}%`;
    return `${pct.toExponential(1)}%`;
  };
  const fmtLogTick = (exp) => {
    // frac = 10^exp => pct = 10^(exp+2)
    const pctExp = exp + 2;
    if (pctExp === 2) return "100%";
    if (pctExp === 0) return "1%";
    if (pctExp === -1) return "0.1%";
    return `1e${pctExp}%`;
  };

  // Horizontal grid
  ctx.strokeStyle = "rgba(148,163,184,0.22)";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 4; i++) {
    const gy = padT + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + pw, gy);
    ctx.stroke();
  }

  // Active n vertical highlight
  const activeRow = rows.find((r) => r.n === activeN) || null;
  if (activeRow) {
    const ax = xOf(activeRow.n);
    ctx.save();
    ctx.fillStyle = "rgba(27,54,93,0.08)";
    ctx.fillRect(ax - 8, padT, 16, ph);
    ctx.strokeStyle = PALETTE.navy;
    ctx.lineWidth = 1.15;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(ax, padT);
    ctx.lineTo(ax, padT + ph);
    ctx.stroke();
    ctx.restore();
  }

  // Axes
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + ph);
  ctx.lineTo(padL + pw, padT + ph);
  ctx.lineTo(padL + pw, padT);
  ctx.stroke();

  const drawSeries = (getter, yFn, color, dash = [], lw = 1.9, rDot = 2.6) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xOf(r.n);
      const y = yFn(getter(r));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    rows.forEach((r) => {
      const x = xOf(r.n);
      const y = yFn(getter(r));
      ctx.fillStyle = r.n === activeN ? color : "#fff";
      ctx.strokeStyle = color;
      ctx.lineWidth = r.n === activeN ? 2 : 1.3;
      ctx.beginPath();
      ctx.arc(x, y, r.n === activeN ? rDot + 1.4 : rDot, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  };

  drawSeries((r) => r.F_L, yLeft, PALETTE.blue);
  drawSeries((r) => r.F_F, yLeft, PALETTE.teal);
  drawSeries((r) => r.F_LF, yLeft, PALETTE.navy, [], 2.1, 2.8);
  drawSeries((r) => Math.log10(Math.max(r.realizable_fraction || 1e-12, 1e-12)), yRight, PALETTE.amber, [5, 3], 1.75, 2.4);

  // Left axis ticks (linear cell count)
  ctx.font = "9px ui-monospace, monospace";
  ctx.fillStyle = "#334155";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(String(Math.round(yMax)), padL - 5, padT + 3);
  ctx.fillText(String(Math.round(yMax * 0.5)), padL - 5, padT + ph * 0.5);
  ctx.fillText("0", padL - 5, padT + ph);

  // Right axis ticks (log realizable fraction %)
  const minGapPx = 18;
  const candidateExps = [];
  if (logMin >= -4) {
    candidateExps.push(0, -2, -3);
  } else {
    const stepExp = Math.max(2, Math.ceil(Math.abs(logMin) / 3));
    candidateExps.push(0);
    for (let e = -stepExp; e >= logMin; e -= stepExp) candidateExps.push(e);
  }
  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.amber;
  let lastTickY = -999;
  for (const exp of candidateExps) {
    if (exp < logMin) continue;
    const ty = yRight(exp);
    if (ty < padT + 2 || ty > padT + ph - 2) continue;
    if (Math.abs(ty - lastTickY) < minGapPx) continue;
    ctx.fillText(fmtLogTick(exp), padL + pw + 4, ty);
    lastTickY = ty;
  }

  // Axis headers
  ctx.font = "bold 8.5px sans-serif";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "right";
  ctx.fillStyle = PALETTE.navy;
  ctx.fillText("Celle", padL - 4, padT - 3);
  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.amber;
  ctx.fillText("% realizz.", padL + pw + 3, padT - 3);

  // X ticks
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#334155";
  rows.forEach((r) => {
    ctx.font = r.n === activeN ? "bold 9.5px ui-monospace, monospace" : "9px ui-monospace, monospace";
    ctx.fillText(`n=${r.n}`, xOf(r.n), padT + ph + 5);
  });

  // Active n compact readout pill at top center of plot
  if (activeRow && pw >= 135) {
    const label = `n=${activeRow.n}: ${activeRow.F_LF} celle · ${fmtPct(activeRow.realizable_fraction)}`;
    ctx.font = "bold 9px ui-monospace, monospace";
    const tw = ctx.measureText(label).width;
    const pillW = tw + 10;
    const pillX = Math.max(padL + 4, Math.min(padL + pw - pillW - 4, xOf(activeRow.n) - pillW * 0.5));
    const pillY = padT + 4;
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, 15, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = PALETTE.navy;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, pillX + pillW * 0.5, pillY + 7.5);
  }

  // Clear 2-row drawn-swatch legend
  const drawSwatch = (x, y, text, color, dash = [], lw = 2.0) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x, y + 4.5);
    ctx.lineTo(x + 14, y + 4.5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#1e293b";
    ctx.font = "9px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(text, x + 18, y);
    const width = 18 + ctx.measureText(text).width;
    ctx.restore();
    return width;
  };

  const compact = w < 300;
  let lx = 8;
  lx += drawSwatch(lx, 6, compact ? "F_L" : "F_L (left_of)", PALETTE.blue) + 10;
  lx += drawSwatch(lx, 6, compact ? "F_F" : "F_F (in_front)", PALETTE.teal) + 10;
  drawSwatch(lx, 6, compact ? "F_LF" : "F_LF (combinate)", PALETTE.navy, [], 2.3);

  const row2Label = compact
    ? "F_LF/(n!)² (% realizz., dx log)"
    : "F_LF / (n!)²  —  % stati validi su tutti i possibili (asse dx, log)";
  drawSwatch(8, 20, row2Label, PALETTE.amber, [5, 3], 1.9);
}
