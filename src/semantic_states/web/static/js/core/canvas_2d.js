/**
 * Shared HiDPI 2D canvas renderer ported from v3 with cached uint16 partitions,
 * Dual-Midpoint Marching Squares vector borders, state pills, radial S^1 sectors,
 * analytic wall overlays, sensor cone highlight, and landmarks/robot drawing.
 */
import { PALETTE, rgbCss, stateColor } from "./palette.js";
import { degToRad } from "./local_cone.js";

export function fitCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(120, Math.round(rect.width || 300));
  const h = Math.max(120, Math.round(rect.height || 300));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const tw = Math.round(w * dpr);
  const th = Math.round(h * dpr);
  if (canvas.width !== tw || canvas.height !== th) {
    canvas.width = tw;
    canvas.height = th;
  }
  return { w, h, dpr };
}

export function createMapCamera() {
  return { zoom: 1, panX: 0, panY: 0 };
}

export function makeViewport(bounds, width, height, camera = null) {
  const [minX, maxX, minY, maxY] = bounds;
  const scaleX = width / Math.max(maxX - minX, 1e-6);
  const scaleY = height / Math.max(maxY - minY, 1e-6);
  const baseScale = Math.min(scaleX, scaleY);
  const zoom = camera ? Math.max(0.5, Math.min(12.0, Number(camera.zoom) || 1)) : 1;
  const panX = camera ? Number(camera.panX) || 0 : 0;
  const panY = camera ? Number(camera.panY) || 0 : 0;
  const scale = baseScale * zoom;
  const cx = 0.5 * (minX + maxX) + panX;
  const cy = 0.5 * (minY + maxY) + panY;
  const halfW = (0.5 * width) / scale;
  const halfH = (0.5 * height) / scale;
  return {
    scale,
    baseScale,
    zoom,
    cx,
    cy,
    visibleBounds: [cx - halfW, cx + halfW, cy - halfH, cy + halfH],
    toPx: (wx, wy) => [width * 0.5 + (wx - cx) * scale, height * 0.5 - (wy - cy) * scale],
    toWorld: (px, py) => [cx + (px - width * 0.5) / scale, cy - (py - height * 0.5) / scale],
  };
}

/**
 * Shared local map camera controller tuned for BOTH trackpad and mouse:
 * - Trackpad pinch (ctrl/meta+wheel or Safari gesture*) -> proportional zoom centered on cursor (instant stop)
 * - Trackpad 2-finger swipe (pixel deltas) -> direct smooth pan (like Apple/Google Maps)
 * - Mouse notched wheel -> gentle proportional zoom centered on cursor
 * - Mouse pan -> right/middle drag, Space+drag, toggleable ✋ pan mode, or left-drag (>=4px) when leftDragPan=true
 */
export function bindMapZoomPan(canvas, opts) {
  const {
    getCamera,
    setCamera,
    getBaseBounds,
    onChange,
    onZoomSettled = null,
    controlsEl = null,
    leftDragPan = false,
  } = opts;

  let spaceDown = false;
  let panMode = false;
  let panning = false;
  let pendingLeftPan = false;
  let panPointerId = null;
  let downPx = 0;
  let downPy = 0;
  let lastPx = 0;
  let lastPy = 0;
  let lastPanEndMs = 0;
  let settleTimer = null;
  let lastGestureScale = 1;
  let lastGestureClientX = 0;
  let lastGestureClientY = 0;

  function updateLabel() {
    if (!controlsEl) return;
    const lbl = controlsEl.querySelector("[data-zoom-label]");
    if (lbl) {
      const z = getCamera().zoom || 1;
      lbl.textContent = `${Math.round(z * 100)}%`;
    }
  }

  function scheduleSettled() {
    if (typeof onZoomSettled !== "function") return;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => onZoomSettled(), 160);
  }

  function applyZoomAt(factor, px, py) {
    if (!Number.isFinite(factor) || Math.abs(factor - 1.0) < 1e-4) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, rect.width || 300);
    const h = Math.max(120, rect.height || 300);
    const baseBounds = getBaseBounds();
    const cam = getCamera();
    const vpBefore = makeViewport(baseBounds, w, h, cam);
    const [wx, wy] = vpBefore.toWorld(px, py);

    const nextZoom = Math.max(0.5, Math.min(12.0, (cam.zoom || 1) * factor));
    const nextScale = vpBefore.baseScale * nextZoom;
    const nextCx = wx - (px - 0.5 * w) / nextScale;
    const nextCy = wy + (py - 0.5 * h) / nextScale;
    const baseCx = 0.5 * (baseBounds[0] + baseBounds[1]);
    const baseCy = 0.5 * (baseBounds[2] + baseBounds[3]);

    setCamera({ zoom: nextZoom, panX: nextCx - baseCx, panY: nextCy - baseCy });
    updateLabel();
    if (typeof onChange === "function") onChange();
    scheduleSettled();
  }

  function applyPanByPx(dx, dy) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(120, rect.width || 300);
    const h = Math.max(120, rect.height || 300);
    const cam = getCamera();
    const vp = makeViewport(getBaseBounds(), w, h, cam);
    setCamera({
      zoom: cam.zoom,
      panX: (cam.panX || 0) - dx / vp.scale,
      panY: (cam.panY || 0) + dy / vp.scale,
    });
    if (typeof onChange === "function") onChange();
    scheduleSettled();
  }

  function reset() {
    setCamera(createMapCamera());
    updateLabel();
    if (typeof onChange === "function") onChange();
    if (typeof onZoomSettled === "function") onZoomSettled();
  }

  const onWheel = (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    // Normalize deltaMode (0=px, 1=lines, 2=pages)
    const mult = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    const dx = e.deltaX * mult;
    const dy = e.deltaY * mult;

    // Case A: Trackpad pinch-to-zoom (Chromium/Firefox emit wheel with ctrlKey/metaKey)
    if (e.ctrlKey || e.metaKey) {
      const clamped = Math.max(-50, Math.min(50, dy));
      const factor = Math.exp(-clamped * 0.0085);
      applyZoomAt(factor, px, py);
      return;
    }

    // Case B: Physical notched mouse wheel -> gentle proportional zoom (stops instantly)
    const isWheelDeltaDiscrete =
      typeof e.wheelDeltaY === "number" && e.wheelDeltaY !== 0 && Math.abs(e.wheelDeltaY) % 120 === 0;
    const isDiscreteMouseWheel =
      e.deltaMode !== 0 || (Math.abs(dx) === 0 && (isWheelDeltaDiscrete || Math.abs(dy) >= 48));

    if (isDiscreteMouseWheel) {
      const step = Math.max(-120, Math.min(120, dy));
      const factor = Math.exp(-step * 0.0012);
      applyZoomAt(factor, px, py);
      return;
    }

    // Case C: Trackpad 2-finger smooth swipe -> direct natural pan
    applyPanByPx(-dx, -dy);
  };

  // Safari macOS trackpad pinch fallback
  const onGestureStart = (e) => {
    e.preventDefault();
    lastGestureScale = Number(e.scale) || 1;
    lastGestureClientX = Number(e.clientX) || 0;
    lastGestureClientY = Number(e.clientY) || 0;
  };
  const onGestureChange = (e) => {
    e.preventDefault();
    const s = Number(e.scale) || 1;
    const factor = s / Math.max(lastGestureScale, 1e-4);
    lastGestureScale = s;
    const rect = canvas.getBoundingClientRect();
    const cx = (Number(e.clientX) || lastGestureClientX) - rect.left;
    const cy = (Number(e.clientY) || lastGestureClientY) - rect.top;
    applyZoomAt(Math.max(0.85, Math.min(1.18, factor)), cx, cy);
  };
  const onGestureEnd = (e) => {
    e.preventDefault();
    lastGestureScale = 1;
  };

  const onContextMenu = (e) => {
    e.preventDefault();
  };

  const onPointerDown = (e) => {
    const forcePan = e.button === 1 || e.button === 2 || (e.button === 0 && (spaceDown || panMode));
    if (forcePan) {
      e.preventDefault();
      e.stopImmediatePropagation();
      panning = true;
      pendingLeftPan = false;
      panPointerId = e.pointerId;
      lastPx = e.clientX;
      lastPy = e.clientY;
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
      return;
    }
    if (leftDragPan && e.button === 0) {
      pendingLeftPan = true;
      panning = false;
      panPointerId = e.pointerId;
      downPx = e.clientX;
      downPy = e.clientY;
      lastPx = e.clientX;
      lastPy = e.clientY;
    }
  };

  const onPointerMove = (e) => {
    if (e.pointerId !== panPointerId) return;
    if (pendingLeftPan && !panning) {
      if (Math.hypot(e.clientX - downPx, e.clientY - downPy) < 4) return;
      panning = true;
      pendingLeftPan = false;
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if capture unsupported
      }
      canvas.style.cursor = "grabbing";
    }
    if (!panning) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    const dx = e.clientX - lastPx;
    const dy = e.clientY - lastPy;
    lastPx = e.clientX;
    lastPy = e.clientY;
    applyPanByPx(dx, dy);
  };

  const onPointerUp = (e) => {
    if (e.pointerId !== panPointerId) return;
    const wasPanning = panning;
    panning = false;
    pendingLeftPan = false;
    panPointerId = null;
    if (wasPanning) {
      lastPanEndMs = Date.now();
      e.stopImmediatePropagation();
      canvas.style.cursor = spaceDown || panMode ? "grab" : "";
    }
  };

  const onKeyDown = (e) => {
    const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (e.code === "Space" && !spaceDown) {
      spaceDown = true;
      canvas.style.cursor = "grab";
    }
  };
  const onKeyUp = (e) => {
    if (e.code === "Space") {
      spaceDown = false;
      if (!panning) canvas.style.cursor = panMode ? "grab" : "";
    }
  };

  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("gesturestart", onGestureStart, { passive: false });
  canvas.addEventListener("gesturechange", onGestureChange, { passive: false });
  canvas.addEventListener("gestureend", onGestureEnd, { passive: false });
  canvas.addEventListener("contextmenu", onContextMenu);
  canvas.addEventListener("pointerdown", onPointerDown, true);
  canvas.addEventListener("pointermove", onPointerMove, true);
  canvas.addEventListener("pointerup", onPointerUp, true);
  canvas.addEventListener("pointercancel", onPointerUp, true);
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);

  const btnPan = controlsEl ? controlsEl.querySelector("[data-pan-toggle]") : null;
  const btnIn = controlsEl ? controlsEl.querySelector('[data-zoom="in"]') : null;
  const btnOut = controlsEl ? controlsEl.querySelector('[data-zoom="out"]') : null;
  const btnReset = controlsEl ? controlsEl.querySelector('[data-zoom="reset"]') : null;
  const onBtnPan = () => {
    panMode = !panMode;
    if (btnPan) btnPan.classList.toggle("active", panMode);
    canvas.style.cursor = panMode ? "grab" : "";
  };
  const onBtnIn = () => {
    const rect = canvas.getBoundingClientRect();
    applyZoomAt(1.22, rect.width * 0.5, rect.height * 0.5);
  };
  const onBtnOut = () => {
    const rect = canvas.getBoundingClientRect();
    applyZoomAt(1 / 1.22, rect.width * 0.5, rect.height * 0.5);
  };
  if (btnPan) btnPan.addEventListener("click", onBtnPan);
  if (btnIn) btnIn.addEventListener("click", onBtnIn);
  if (btnOut) btnOut.addEventListener("click", onBtnOut);
  if (btnReset) btnReset.addEventListener("click", reset);
  updateLabel();

  return {
    isPanning: () => panning,
    isPanMode: () => panMode,
    wasRecentPan: () => Date.now() - lastPanEndMs < 120,
    isSpaceDown: () => spaceDown,
    updateLabel,
    reset,
    destroy() {
      clearTimeout(settleTimer);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("gesturestart", onGestureStart);
      canvas.removeEventListener("gesturechange", onGestureChange);
      canvas.removeEventListener("gestureend", onGestureEnd);
      canvas.removeEventListener("contextmenu", onContextMenu);
      canvas.removeEventListener("pointerdown", onPointerDown, true);
      canvas.removeEventListener("pointermove", onPointerMove, true);
      canvas.removeEventListener("pointerup", onPointerUp, true);
      canvas.removeEventListener("pointercancel", onPointerUp, true);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      if (btnPan) btnPan.removeEventListener("click", onBtnPan);
      if (btnIn) btnIn.removeEventListener("click", onBtnIn);
      if (btnOut) btnOut.removeEventListener("click", onBtnOut);
      if (btnReset) btnReset.removeEventListener("click", reset);
    },
  };
}

export function decodeU16B64(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint16Array(bytes.buffer);
}

export function buildMarchingSquaresBorders(grid, nx, ny, bounds) {
  const [minX, maxX, minY, maxY] = bounds;
  const dx = (maxX - minX) / Math.max(nx - 1, 1);
  const dy = (maxY - minY) / Math.max(ny - 1, 1);
  const segs = [];
  for (let iy = 0; iy < ny - 1; iy++) {
    const y0 = minY + iy * dy;
    const row0 = iy * nx;
    const row1 = row0 + nx;
    for (let ix = 0; ix < nx - 1; ix++) {
      const l00 = grid[row0 + ix];
      const l10 = grid[row0 + ix + 1];
      const l11 = grid[row1 + ix + 1];
      const l01 = grid[row1 + ix];
      if (l00 === l10 && l10 === l11 && l11 === l01) continue;
      const x0 = minX + ix * dx;
      const pts = [];
      if (l00 !== l10) pts.push(x0 + 0.5 * dx, y0);
      if (l10 !== l11) pts.push(x0 + dx, y0 + 0.5 * dy);
      if (l01 !== l11) pts.push(x0 + 0.5 * dx, y0 + dy);
      if (l00 !== l01) pts.push(x0, y0 + 0.5 * dy);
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

/**
 * Reusable cached offscreen partition canvas manager.
 * - Border segments are rebuilt only when grid geometry changes.
 * - Color LUT is re-applied quickly when current/selected state changes.
 */
export function createPartitionCache() {
  return {
    canvas: null,
    gridU16: null,
    borderSegs: null,
    borderKey: "",
    colorSig: "",
    imageData: null,
    offCtx: null,
    nx: 0,
    ny: 0,
  };
}

export function updatePartitionCache(cache, part, curNode, selectedNodes = []) {
  if (!part || !part.label_grid_b64 || !part.nx || !part.ny) {
    cache.canvas = null;
    cache.gridU16 = null;
    cache.borderSegs = null;
    cache.borderKey = "";
    cache.colorSig = "";
    return;
  }
  const nx = part.nx;
  const ny = part.ny;
  const borderKey = `${part.theta_deg}|${nx}x${ny}|${part.states.length}|${part.bounds.join(",")}`;
  if (borderKey !== cache.borderKey || !cache.gridU16) {
    cache.borderKey = borderKey;
    cache.gridU16 = decodeU16B64(part.label_grid_b64);
    cache.borderSegs = buildMarchingSquaresBorders(cache.gridU16, nx, ny, part.bounds);
    cache.colorSig = "";
    if (!cache.canvas || cache.nx !== nx || cache.ny !== ny) {
      cache.canvas = document.createElement("canvas");
      cache.canvas.width = nx;
      cache.canvas.height = ny;
      cache.offCtx = cache.canvas.getContext("2d");
      cache.imageData = cache.offCtx.createImageData(nx, ny);
      cache.nx = nx;
      cache.ny = ny;
    }
  }

  const colorSig = `${borderKey}|${curNode}|${selectedNodes.join(",")}`;
  if (colorSig === cache.colorSig) return;
  cache.colorSig = colorSig;

  const grid = cache.gridU16;
  const selSet = new Set(selectedNodes);
  const hasSel = selectedNodes.length > 0;
  const maxIdx = part.states.reduce((m, s) => Math.max(m, s.label_idx), 0);
  const rLut = new Uint8Array(maxIdx + 1);
  const gLut = new Uint8Array(maxIdx + 1);
  const bLut = new Uint8Array(maxIdx + 1);
  const aLut = new Uint8Array(maxIdx + 1);

  part.states.forEach((s) => {
    const isCur = s.id === curNode;
    const isSel = selSet.has(s.id);
    const col = stateColor(s.id, s.level);
    let rgb = col.soft;
    let alpha = s.level === 0 ? 42 : 98;
    if (isCur) {
      rgb = col.vivid;
      alpha = s.level === 0 ? 112 : 162;
    } else if (isSel) {
      rgb = col.vivid;
      alpha = s.level === 0 ? 88 : 144;
    } else if (hasSel) {
      alpha = s.level === 0 ? 28 : 66;
    }
    rLut[s.label_idx] = rgb[0];
    gLut[s.label_idx] = rgb[1];
    bLut[s.label_idx] = rgb[2];
    aLut[s.label_idx] = alpha;
  });

  const d = cache.imageData.data;
  for (let y = 0; y < ny; y++) {
    const srcRow = ny - 1 - y; // y_order="asc"
    for (let x = 0; x < nx; x++) {
      const li = grid[srcRow * nx + x];
      const p = (y * nx + x) * 4;
      if (li === 0 || li > maxIdx) {
        d[p + 3] = 0;
        continue;
      }
      d[p] = rLut[li];
      d[p + 1] = gLut[li];
      d[p + 2] = bLut[li];
      d[p + 3] = aLut[li];
    }
  }
  cache.offCtx.putImageData(cache.imageData, 0, 0);
}

export function drawPartitionLayer(ctx, vp, part, cache, curNode, selectedNodes = []) {
  if (!part || !cache.canvas) return;
  const [minX, maxX, minY, maxY] = part.bounds;
  const [x1, y1] = vp.toPx(minX, maxY);
  const [x2, y2] = vp.toPx(maxX, minY);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(cache.canvas, x1, y1, x2 - x1, y2 - y1);

  const segs = cache.borderSegs;
  if (segs && segs.length) {
    ctx.strokeStyle = "rgba(51,65,85,0.48)";
    ctx.lineWidth = 1.15;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < segs.length; i += 4) {
      const [sx1, sy1] = vp.toPx(segs[i], segs[i + 1]);
      const [sx2, sy2] = vp.toPx(segs[i + 2], segs[i + 3]);
      ctx.moveTo(sx1, sy1);
      ctx.lineTo(sx2, sy2);
    }
    ctx.stroke();
  }
  ctx.restore();

  // State letter pills at interior poles of inaccessibility
  const selSet = new Set(selectedNodes);
  ctx.save();
  part.states.forEach((s) => {
    const isCur = s.id === curNode;
    const isSel = selSet.has(s.id);
    if (s.area_m2 < 0.08 && !isCur && !isSel) return;
    const col = stateColor(s.id, s.level);
    const [cx, cy] = vp.toPx(s.centroid[0], s.centroid[1]);
    const pr = isCur || isSel ? 10.5 : 8.5;
    if (isCur) {
      ctx.fillStyle = rgbCss(col.vivid, 0.30);
      ctx.beginPath();
      ctx.arc(cx, cy, pr + 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = isCur || isSel ? rgbCss(col.vivid) : "rgba(255,255,255,0.92)";
    ctx.strokeStyle = isSel ? PALETTE.red : col.dark;
    ctx.lineWidth = isCur || isSel ? 2.3 : 1.25;
    ctx.beginPath();
    ctx.arc(cx, cy, pr, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a";
    ctx.font = `bold ${isCur || isSel ? 10 : 9}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(s.letter, cx, cy + 0.5);
  });
  ctx.restore();
}

export function drawRadialSectors(ctx, vp, robot, cone, sectors, curNode, selectedNodes = []) {
  if (!sectors || !sectors.length) return;
  const [rx, ry] = vp.toPx(robot.qx, robot.qy);
  const rRad = cone.r_max * 0.92 * vp.scale;
  const selSet = new Set(selectedNodes);

  ctx.save();
  sectors.forEach((s) => {
    const a0 = -degToRad(s.start_deg);
    const a1 = -degToRad(s.end_deg);
    const isCur = s.node_id === curNode;
    const isSel = selSet.has(s.node_id);
    const col = stateColor(s.node_id, s.level);
    ctx.beginPath();
    ctx.moveTo(rx, ry);
    ctx.arc(rx, ry, rRad, a0, a1, true);
    ctx.closePath();
    ctx.fillStyle = isCur
      ? rgbCss(col.vivid, s.level === 0 ? 0.48 : 0.62)
      : isSel
        ? rgbCss(col.vivid, 0.52)
        : rgbCss(col.soft, s.level === 0 ? 0.16 : 0.30);
    ctx.fill();
    ctx.strokeStyle = isSel ? PALETTE.red : isCur ? col.dark : "rgba(51,65,85,0.40)";
    ctx.lineWidth = isCur ? 2.6 : isSel ? 2.1 : 1.0;
    ctx.stroke();

    if (s.span_deg >= 10) {
      const am = -degToRad(s.mid_deg);
      const lr = rRad * 0.72;
      const lx = rx + Math.cos(am) * lr;
      const ly = ry + Math.sin(am) * lr;
      ctx.fillStyle = isCur || isSel ? rgbCss(col.vivid) : "rgba(255,255,255,0.92)";
      ctx.beginPath();
      ctx.arc(lx, ly, isCur ? 10 : 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isSel ? PALETTE.red : col.dark;
      ctx.lineWidth = isCur || isSel ? 2.0 : 1.1;
      ctx.stroke();
      ctx.fillStyle = isCur || isSel ? "#ffffff" : "#0f172a";
      ctx.font = "bold 9.5px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(s.letter, lx, ly + 0.5);
    }
  });
  ctx.restore();
}

export function drawAxes(ctx, width, height, bounds, vp) {
  const [minX, maxX, minY, maxY] = vp.visibleBounds || bounds;
  const span = Math.max(maxX - minX, maxY - minY);
  let step = 1;
  if (span > 28) step = 5;
  else if (span > 16) step = 2;
  else if (span < 3.2) step = 0.5;

  ctx.save();
  ctx.strokeStyle = "rgba(100,116,139,0.18)";
  ctx.lineWidth = 1;
  for (let x = Math.ceil(minX / step) * step; x <= maxX; x += step) {
    const [px] = vp.toPx(x, 0);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, height);
    ctx.stroke();
  }
  for (let y = Math.ceil(minY / step) * step; y <= maxY; y += step) {
    const [, py] = vp.toPx(0, y);
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(width, py);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(27,54,93,0.35)";
  const [ax, ay] = vp.toPx(0, 0);
  ctx.beginPath();
  ctx.moveTo(0, ay);
  ctx.lineTo(width, ay);
  ctx.moveTo(ax, 0);
  ctx.lineTo(ax, height);
  ctx.stroke();
  ctx.restore();
}

export function drawWallsOverlay(ctx, vp, overlay, focusSet = null) {
  if (!overlay) return;
  ctx.save();

  for (const c of overlay.circles || []) {
    const inFocus = !focusSet || c.objects.some((o) => focusSet.has(o));
    const [cx, cy] = vp.toPx(c.center[0], c.center[1]);
    ctx.save();
    ctx.globalAlpha = inFocus ? 0.72 : 0.14;
    ctx.strokeStyle = c.color || PALETTE.blue;
    ctx.lineWidth = inFocus ? 1.3 : 0.9;
    ctx.setLineDash(c.dashed ? [4, 4] : []);
    ctx.beginPath();
    ctx.arc(cx, cy, c.radius * vp.scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  for (const ln of overlay.lines || []) {
    const inFocus = !focusSet || ln.objects.every((o) => focusSet.has(o));
    const [x1, y1] = vp.toPx(ln.p1[0], ln.p1[1]);
    const [x2, y2] = vp.toPx(ln.p2[0], ln.p2[1]);
    ctx.save();
    ctx.globalAlpha = inFocus ? 0.85 : 0.16;
    ctx.strokeStyle = ln.color || PALETTE.red;
    ctx.lineWidth = inFocus ? 1.65 : 1.0;
    ctx.setLineDash(ln.dashed ? [6, 4] : []);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    if (inFocus && ln.label_pos) {
      const [lx, ly] = vp.toPx(ln.label_pos[0], ln.label_pos[1]);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(255,255,255,0.86)";
      ctx.font = "bold 9px ui-monospace, monospace";
      const tw = ctx.measureText(ln.label).width;
      ctx.fillRect(lx - tw * 0.5 - 2, ly - 6, tw + 4, 12);
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ln.label, lx, ly);
    }
    ctx.restore();
  }
  ctx.restore();
}

export function drawSensorCone(ctx, vp, robot, cone, nearSide = null) {
  const th = degToRad(robot.theta_deg);
  const al = degToRad(cone.alpha_deg);
  const [rx, ry] = vp.toPx(robot.qx, robot.qy);
  const rMinPx = cone.r_min * vp.scale;
  const rMaxPx = cone.r_max * vp.scale;

  ctx.save();
  const aStart = -(th + al);
  const aEnd = -(th - al);
  ctx.beginPath();
  ctx.arc(rx, ry, rMaxPx, aStart, aEnd, false);
  ctx.arc(rx, ry, rMinPx, aEnd, aStart, true);
  ctx.closePath();
  ctx.fillStyle = "rgba(46, 102, 178, 0.13)";
  ctx.fill();
  ctx.strokeStyle = "rgba(46, 102, 178, 0.85)";
  ctx.lineWidth = 1.9;
  ctx.stroke();

  if (nearSide === "plus" || nearSide === "minus") {
    const ang = nearSide === "plus" ? th + al : th - al;
    const [ex, ey] = vp.toPx(robot.qx + cone.r_max * Math.cos(ang), robot.qy + cone.r_max * Math.sin(ang));
    ctx.strokeStyle = PALETTE.red;
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    ctx.moveTo(rx, ry);
    ctx.lineTo(ex, ey);
    ctx.stroke();
  }
  ctx.restore();
}

export function drawRobot(ctx, vp, robot) {
  const th = degToRad(robot.theta_deg);
  const [rx, ry] = vp.toPx(robot.qx, robot.qy);
  const [hx, hy] = vp.toPx(robot.qx + 0.50 * Math.cos(th), robot.qy + 0.50 * Math.sin(th));

  ctx.save();
  ctx.strokeStyle = "#0F172A";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  ctx.lineTo(hx, hy);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(rx, ry, 9.5, 0, Math.PI * 2);
  ctx.fillStyle = "#1E293B";
  ctx.fill();
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#FFFFFF";
  ctx.font = "bold 9px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("q*", rx, ry + 0.5);
  ctx.restore();
}

export function drawLandmarks(ctx, vp, landmarks, visibleSet = new Set(), hoveredId = null) {
  const keys = Object.keys(landmarks).sort();
  ctx.save();
  keys.forEach((id, idx) => {
    const [wx, wy] = landmarks[id];
    const [px, py] = vp.toPx(wx, wy);
    const col = PALETTE.landmarks[idx % PALETTE.landmarks.length];
    const vis = visibleSet.has(id);
    const hov = hoveredId === id;

    if (hov) {
      ctx.beginPath();
      ctx.arc(px, py, 16, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(27,54,93,0.12)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(px, py, vis ? 12 : 10.5, 0, Math.PI * 2);
    ctx.fillStyle = vis ? col : "#FFFFFF";
    ctx.fill();
    ctx.lineWidth = hov ? 3 : 2.2;
    ctx.strokeStyle = col;
    ctx.stroke();

    ctx.fillStyle = vis ? "#FFFFFF" : col;
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(id, px, py + 0.5);
  });
  ctx.restore();
}

export function pickStateAtWorld(wx, wy, part, gridU16, lockMode, fiberSectors, robot) {
  if (lockMode === "lock_theta" && part && gridU16) {
    const [minX, maxX, minY, maxY] = part.bounds;
    if (wx < minX || wx > maxX || wy < minY || wy > maxY) return null;
    const ix = Math.floor(((wx - minX) / Math.max(maxX - minX, 1e-9)) * part.nx);
    const iy = Math.floor(((wy - minY) / Math.max(maxY - minY, 1e-9)) * part.ny);
    if (ix < 0 || ix >= part.nx || iy < 0 || iy >= part.ny) return null;
    const li = gridU16[iy * part.nx + ix];
    if (!li) return null;
    const st = part.states.find((s) => s.label_idx === li);
    return st ? st.id : null;
  }
  if (lockMode === "lock_pos" && fiberSectors && fiberSectors.length) {
    const angDeg = (Math.atan2(wy - robot.qy, wx - robot.qx) * 180) / Math.PI;
    for (const s of fiberSectors) {
      if ((angDeg >= s.start_deg && angDeg <= s.end_deg) || (angDeg - 360 >= s.start_deg && angDeg - 360 <= s.end_deg)) {
        return s.node_id >= 0 ? s.node_id : null;
      }
    }
  }
  return null;
}

/**
 * Marching-Squares iso-contour drawer for uint8 SDF buffers (128 == 0.0, y_order="asc").
 */
export function drawSdfContour(ctx, vp, b64, nx, ny, bounds, color, lineWidth = 2.0, dash = []) {
  if (!b64 || !nx || !ny || !bounds) return;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const [minX, maxX, minY, maxY] = bounds;
  const dx = (maxX - minX) / Math.max(nx - 1, 1);
  const dy = (maxY - minY) / Math.max(ny - 1, 1);
  const iso = 128;

  const interp = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-6) return 0.5;
    return Math.max(0, Math.min(1, (iso - a) / d));
  };

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.setLineDash(dash);
  ctx.lineCap = "round";
  ctx.beginPath();

  for (let iy = 0; iy < ny - 1; iy++) {
    const y0 = minY + iy * dy;
    const r0 = iy * nx;
    const r1 = r0 + nx;
    for (let ix = 0; ix < nx - 1; ix++) {
      const v00 = bytes[r0 + ix];
      const v10 = bytes[r0 + ix + 1];
      const v11 = bytes[r1 + ix + 1];
      const v01 = bytes[r1 + ix];
      const m = (v00 >= iso ? 1 : 0) | (v10 >= iso ? 2 : 0) | (v11 >= iso ? 4 : 0) | (v01 >= iso ? 8 : 0);
      if (m === 0 || m === 15) continue;
      const x0 = minX + ix * dx;
      const pts = [];
      if ((v00 >= iso) !== (v10 >= iso)) pts.push([x0 + interp(v00, v10) * dx, y0]);
      if ((v10 >= iso) !== (v11 >= iso)) pts.push([x0 + dx, y0 + interp(v10, v11) * dy]);
      if ((v01 >= iso) !== (v11 >= iso)) pts.push([x0 + interp(v01, v11) * dx, y0 + dy]);
      if ((v00 >= iso) !== (v01 >= iso)) pts.push([x0, y0 + interp(v00, v01) * dy]);
      if (pts.length === 2) {
        const [x1, y1] = vp.toPx(pts[0][0], pts[0][1]);
        const [x2, y2] = vp.toPx(pts[1][0], pts[1][1]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      } else if (pts.length === 4) {
        for (let k = 0; k < 4; k += 2) {
          const [x1, y1] = vp.toPx(pts[k][0], pts[k][1]);
          const [x2, y2] = vp.toPx(pts[k + 1][0], pts[k + 1][1]);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
      }
    }
  }
  ctx.stroke();
  ctx.restore();
}

const _ALPHA_MASK_CACHE = new Map();

/**
 * Draw a cached anti-aliased uint8 alpha mask (`s1_b64` / `slice_b64`, y_order="asc")
 * tinted with a given RGB triple.
 */
export function drawAlphaMaskLayer(ctx, vp, b64, nx, ny, bounds, rgb, maxAlpha = 0.28) {
  if (!b64 || !nx || !ny || !bounds) return;
  const key = `${nx}x${ny}|${rgb[0]},${rgb[1]},${rgb[2]}|${Math.round(maxAlpha * 100)}|${b64.length}|${b64.slice(0, 24)}|${b64.slice(-24)}`;
  let off = _ALPHA_MASK_CACHE.get(key);
  if (!off) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    off = document.createElement("canvas");
    off.width = nx;
    off.height = ny;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nx, ny);
    const d = img.data;
    const r = rgb[0], g = rgb[1], b = rgb[2];
    for (let y = 0; y < ny; y++) {
      const srcRow = ny - 1 - y; // y_order="asc"
      for (let x = 0; x < nx; x++) {
        const aVal = bytes[srcRow * nx + x];
        const p = (y * nx + x) * 4;
        if (aVal === 0) {
          d[p + 3] = 0;
          continue;
        }
        d[p] = r;
        d[p + 1] = g;
        d[p + 2] = b;
        d[p + 3] = Math.round(aVal * maxAlpha);
      }
    }
    octx.putImageData(img, 0, 0);
    _ALPHA_MASK_CACHE.set(key, off);
    if (_ALPHA_MASK_CACHE.size > 48) {
      const firstKey = _ALPHA_MASK_CACHE.keys().next().value;
      _ALPHA_MASK_CACHE.delete(firstKey);
    }
  }
  const [minX, maxX, minY, maxY] = bounds;
  const [x1, y1] = vp.toPx(minX, maxY);
  const [x2, y2] = vp.toPx(maxX, minY);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, x1, y1, x2 - x1, y2 - y1);
  ctx.restore();
}

/**
 * Draw gradient vector field ∇Φ arrows scaled to screen grid spacing + optional pre/face/post markers.
 */
export function drawGradientField(ctx, vp, gradData) {
  if (!gradData || !gradData.arrows || !gradData.arrows.length) return;
  const isGate = gradData.stage === "open_gate";
  const b = gradData.bounds;
  const gn = gradData.grid_n || Math.round(Math.sqrt(gradData.arrows.length)) || 20;
  let cellPx = 22;
  if (b && b.length === 4) {
    const dxW = (b[1] - b[0]) / Math.max(gn - 1, 1);
    const dyW = (b[3] - b[2]) / Math.max(gn - 1, 1);
    cellPx = Math.min(dxW, dyW) * vp.scale;
  }
  const maxLenPx = Math.max(6, Math.min(20, cellPx * 0.78));
  const minLenPx = Math.max(2.5, Math.min(5, cellPx * 0.25));
  const lwIn = cellPx < 14 ? 1.05 : 1.3;
  const lwOut = cellPx < 14 ? 0.75 : 0.95;
  const hlBase = Math.max(2.2, Math.min(3.8, cellPx * 0.20));

  ctx.save();
  ctx.lineCap = "round";
  for (const a of gradData.arrows) {
    const mag = Math.hypot(a.gx, a.gy);
    if (mag < 1e-4) continue;
    const [sx, sy] = vp.toPx(a.x, a.y);
    const len = Math.min(maxLenPx, minLenPx + Math.min(1.0, mag) * (maxLenPx - minLenPx));
    const ux = a.gx / mag;
    const uy = -a.gy / mag; // canvas Y down
    const ex = sx + ux * len;
    const ey = sy + uy * len;
    ctx.strokeStyle = a.inside
      ? (isGate ? "rgba(200,16,46,0.82)" : "rgba(22,128,60,0.82)")
      : "rgba(100,116,139,0.40)";
    ctx.lineWidth = a.inside ? lwIn : lwOut;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    const hl = Math.min(hlBase, len * 0.45);
    const ang = Math.atan2(uy, ux);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - hl * Math.cos(ang - 0.55), ey - hl * Math.sin(ang - 0.55));
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - hl * Math.cos(ang + 0.55), ey - hl * Math.sin(ang + 0.55));
    ctx.stroke();
  }

  const drawMarker = (pose, label, col) => {
    if (!pose) return;
    const [mx, my] = vp.toPx(pose[0], pose[1]);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(mx, my, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.fillStyle = col;
    ctx.font = "bold 9px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, mx + 8, my);
  };
  drawMarker(gradData.pre_pose, "pre", "#1d4ed8");
  drawMarker(gradData.face_pose, "F_uv", PALETTE.red);
  drawMarker(gradData.post_pose, "post", PALETTE.emerald);
  ctx.restore();
}
