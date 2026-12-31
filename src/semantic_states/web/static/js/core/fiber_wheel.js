/**
 * Interactive S^1 Visibility Fiber Wheel ported from v3 with synced stateColor,
 * direct click/drag heading control, and hover tooltip.
 */
import { PALETTE, rgbCss, stateColor } from "./palette.js";
import { fitCanvas } from "./canvas_2d.js";
import { degToRad, radToDeg } from "./local_cone.js";

export function drawFiberWheel(canvas, sectors, thetaDeg, curNodeId, selectedNodes = []) {
  const { w, h, dpr } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fcfdff";
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const rOut = Math.min(w, h) * 0.42;
  const rIn = rOut * 0.54;
  const selSet = new Set(selectedNodes);

  (sectors || []).forEach((s) => {
    const a0 = -degToRad(s.start_deg);
    const a1 = -degToRad(s.end_deg);
    const isCur = s.node_id === curNodeId;
    const isSel = selSet.has(s.node_id);
    const col = stateColor(s.node_id, s.level);

    ctx.beginPath();
    ctx.arc(cx, cy, rOut, a0, a1, true);
    ctx.arc(cx, cy, rIn, a1, a0, false);
    ctx.closePath();
    ctx.fillStyle = isCur
      ? rgbCss(col.vivid, s.level === 0 ? 0.78 : 0.90)
      : isSel
        ? rgbCss(col.vivid, 0.80)
        : rgbCss(col.soft, s.level === 0 ? 0.42 : 0.62);
    ctx.fill();
    ctx.strokeStyle = isCur ? col.dark : isSel ? PALETTE.red : "rgba(51,65,85,0.42)";
    ctx.lineWidth = isCur ? 2.6 : isSel ? 2.1 : 0.9;
    ctx.stroke();

    if (s.span_deg >= 12) {
      const am = -degToRad(s.mid_deg);
      const rm = 0.5 * (rOut + rIn);
      ctx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a";
      ctx.font = `bold ${isCur ? 10.5 : 9.5}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(s.letter, cx + Math.cos(am) * rm, cy + Math.sin(am) * rm);
    }
  });

  // Heading needle at current θ
  const th = degToRad(thetaDeg);
  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx + Math.cos(th) * (rIn - 5), cy - Math.sin(th) * (rIn - 5));
  ctx.lineTo(cx + Math.cos(th) * (rOut + 8), cy - Math.sin(th) * (rOut + 8));
  ctx.stroke();

  ctx.fillStyle = "#1c2430";
  ctx.font = "bold 11px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("Fibra S¹", cx, cy - 10);
  ctx.font = "bold 12px ui-monospace, monospace";
  ctx.fillStyle = PALETTE.red;
  ctx.fillText(`${Math.round(thetaDeg)}°`, cx, cy + 6);
  ctx.font = "9px sans-serif";
  ctx.fillStyle = "#64748b";
  ctx.fillText("trascina per θ", cx, cy + 20);
}

export function bindFiberWheelEvents(canvas, tipEl, getSectors, onAngleChange) {
  let dragging = false;

  function findSector(deg) {
    const sectors = getSectors() || [];
    return sectors.find(
      (s) => (deg >= s.start_deg && deg <= s.end_deg) || (deg - 360 >= s.start_deg && deg - 360 <= s.end_deg)
    );
  }

  function handle(e, commit) {
    const rect = canvas.getBoundingClientRect();
    const dx = e.clientX - rect.left - rect.width * 0.5;
    const dy = rect.height * 0.5 - (e.clientY - rect.top);
    const deg = radToDeg(Math.atan2(dy, dx));
    const sec = findSector(deg);
    if (tipEl) {
      if (sec) {
        tipEl.textContent = `${Math.round(deg)}° → Stato ${sec.letter} (${sec.label})`;
        tipEl.classList.remove("hidden");
      } else {
        tipEl.classList.add("hidden");
      }
    }
    if (commit) onAngleChange(deg);
  }

  canvas.style.cursor = "grab";
  const onDown = (e) => {
    dragging = true;
    canvas.style.cursor = "grabbing";
    handle(e, true);
  };
  const onMove = (e) => handle(e, dragging);
  const onLeave = () => {
    if (tipEl && !dragging) tipEl.classList.add("hidden");
  };
  const onUp = () => {
    dragging = false;
    canvas.style.cursor = "grab";
  };

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerleave", onLeave);
  window.addEventListener("pointerup", onUp);

  return () => {
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerleave", onLeave);
    window.removeEventListener("pointerup", onUp);
  };
}
