/**
 * Palopoli layered state-graph renderer ported from v3.
 * Supports synced stateColor (soft/vivid/dark), current halo, selected state,
 * neighbor dashed gold highlight, S^1 fiber highlighting, and click/hover hit-test.
 */
import { PALETTE, rgbCss, stateColor } from "./palette.js";
import { fitCanvas } from "./canvas_2d.js";

function edgeKey(u, v) {
  return u < v ? `${u}-${v}` : `${v}-${u}`;
}

export function drawLayeredGraph(canvas, graphObj, opts = {}) {
  const { w, h, dpr } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#fcfdff";
  ctx.fillRect(0, 0, w, h);

  const nodes = (graphObj && graphObj.nodes) || [];
  const edges = (graphObj && graphObj.edges) || [];
  if (!nodes.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Calcolo grafo…", w * 0.5, h * 0.5);
    return { nodes: new Map(), edges: [] };
  }

  const byId = new Map();
  const layers = new Map();
  nodes.forEach((n) => {
    byId.set(n.id, n);
    const lvl = n.level !== undefined ? n.level : ((n.visible && n.visible.length) || 0);
    if (!layers.has(lvl)) layers.set(lvl, []);
    layers.get(lvl).push(n);
  });

  const levels = [...layers.keys()].sort((a, b) => a - b);
  const pos = new Map();
  const padX = 22;
  const padY = 22;
  const usableH = Math.max(30, h - padY * 2 - 14);
  const rowStep = levels.length > 1 ? usableH / (levels.length - 1) : 0;

  levels.forEach((lvl, li) => {
    const items = layers.get(lvl).sort((a, b) => String(a.view_key).localeCompare(String(b.view_key)));
    const y = h - padY - 10 - li * rowStep;
    const usableW = Math.max(30, w - padX * 2);
    const xStep = items.length > 1 ? usableW / (items.length - 1) : 0;
    items.forEach((nd, idx) => {
      pos.set(nd.id, { x: items.length === 1 ? w * 0.5 : padX + idx * xStep, y, node: nd });
    });
  });

  const selEdge = opts.selectedEdge ? edgeKey(opts.selectedEdge[0], opts.selectedEdge[1]) : null;
  const hlSet = opts.highlightNodes || null;
  const pathNodes = Array.isArray(opts.pathNodes) ? opts.pathNodes : null;
  const pathNodeSet = pathNodes && pathNodes.length > 1 ? new Set(pathNodes) : null;
  const pathEdgeSet = new Set();
  if (pathNodes && pathNodes.length > 1) {
    for (let i = 0; i < pathNodes.length - 1; i++) {
      pathEdgeSet.add(edgeKey(pathNodes[i], pathNodes[i + 1]));
    }
  }

  // Draw edges
  const outEdges = [];
  edges.forEach((e) => {
    const p1 = pos.get(e.u);
    const p2 = pos.get(e.v);
    if (!p1 || !p2) return;
    const ek = edgeKey(e.u, e.v);
    const isRel = e.category === "relation";
    const isSel = selEdge === ek;
    const isPath = pathEdgeSet.has(ek);
    const bothHl = !hlSet || (hlSet.has(e.u) && hlSet.has(e.v));

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.globalAlpha = isSel || isPath || bothHl ? 1.0 : 0.20;
    ctx.strokeStyle = isSel ? PALETTE.red : isPath ? "#1d4ed8" : isRel ? PALETTE.red : PALETTE.black;
    ctx.lineWidth = isSel || isPath ? 3.2 : isRel ? 2.1 : 1.25;
    ctx.stroke();
    ctx.restore();
    outEdges.push({ u: e.u, v: e.v, x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y });
  });

  // Draw nodes
  const r = pos.size > 20 ? 9.5 : pos.size > 12 ? 11.5 : 13;
  const outNodes = new Map();
  pos.forEach(({ x, y, node: nd }) => {
    const isCur = nd.id === opts.currentNode;
    const isSel = nd.id === opts.selectedNode;
    const isSel2 = nd.id === opts.selectedNode2;
    const isHov = nd.id === opts.hoveredNode;
    const isPathMid = pathNodeSet && pathNodeSet.has(nd.id) && !isSel && !isSel2 && !isCur;
    const isNeigh = opts.neighborNodes && opts.neighborNodes.has(nd.id);
    const isDim = hlSet && !hlSet.has(nd.id) && !isCur && !isSel && !isSel2 && !isPathMid && !isNeigh;

    const lvl = nd.level !== undefined ? nd.level : ((nd.visible && nd.visible.length) || 0);
    const col = opts.nodeColorFn ? opts.nodeColorFn(nd, isCur) : stateColor(nd.id, lvl);
    const vivid = typeof col.vivid === "string" ? col.vivid : rgbCss(col.vivid);
    const soft = typeof col.soft === "string" ? col.soft : rgbCss(col.soft, 0.88);
    const dark = col.dark || PALETTE.black;

    ctx.save();
    ctx.globalAlpha = isDim ? 0.28 : 1.0;
    if (isCur) {
      ctx.fillStyle = vivid;
      ctx.globalAlpha = isDim ? 0.14 : 0.28;
      ctx.beginPath();
      ctx.arc(x, y, r + 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = isDim ? 0.28 : 1.0;
    }

    ctx.fillStyle = isCur || isSel ? vivid : soft;
    ctx.strokeStyle = isSel2 ? PALETTE.red : isSel ? "#1d4ed8" : isPathMid ? "#1d4ed8" : isHov ? PALETTE.red : isCur ? dark : isNeigh ? PALETTE.gold : PALETTE.black;
    ctx.lineWidth = isCur || isSel || isSel2 || isHov ? 2.6 : isPathMid ? 2.3 : isNeigh ? 2.1 : 1.35;
    if (isNeigh && !isSel && !isSel2 && !isCur && !isPathMid) ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = isCur || isSel ? "#ffffff" : "#111827";
    ctx.font = `bold ${r > 10 ? 10 : 8.5}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(nd.letter, x, y + 0.5);
    ctx.restore();

    outNodes.set(nd.id, { x, y, r, node: nd });
  });

  // Subtle level labels along left edge
  ctx.save();
  ctx.fillStyle = "#94a3b8";
  ctx.font = "9px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  levels.forEach((lvl, li) => {
    const y = h - padY - 10 - li * rowStep;
    ctx.fillText(`|V|=${lvl}`, 4, y);
  });
  ctx.restore();

  return { nodes: outNodes, edges: outEdges };
}

export function hitTestGraphNode(layout, sx, sy) {
  if (!layout || !layout.nodes) return null;
  for (const [nid, info] of layout.nodes.entries()) {
    if (Math.hypot(sx - info.x, sy - info.y) <= info.r + 4) return nid;
  }
  return null;
}
