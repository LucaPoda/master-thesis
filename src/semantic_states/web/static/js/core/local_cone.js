/**
 * Pure JS zero-lag mirror of semantic_states.math.cone / se2 (ROS REP-103).
 * Enables 60 FPS robot dragging, S^1 fiber rotation, and wall-proximity updates
 * with ZERO HTTP round-trips for local pose changes.
 */

export function wrapAngle(rad) {
  return Math.atan2(Math.sin(rad), Math.cos(rad));
}

export function radToDeg(rad) {
  return (rad * 180) / Math.PI;
}

export function degToRad(deg) {
  return (deg * Math.PI) / 180;
}

export function formatViewKey(visible, relations) {
  const visS = [...visible].sort().join(",");
  const relS = relations.map((r) => `${r[0]}:${r[1]}:${r[2]}`).sort().join(",");
  return `${visS}|${relS}`;
}

export function toBody(qx, qy, theta, px, py) {
  const dx = px - qx;
  const dy = py - qy;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [c * dx + s * dy, -s * dx + c * dy];
}

export function isVisibleInCone(px, py, qx, qy, theta, cone) {
  const [xb, yb] = toBody(qx, qy, theta, px, py);
  const rho = Math.hypot(xb, yb);
  if (rho < cone.r_min || rho > cone.r_max) return false;
  const alpha = degToRad(cone.alpha_deg);
  if (alpha >= Math.PI - 1e-6) return true;
  if (alpha < Math.PI * 0.5 - 1e-9) {
    const sa = Math.sin(alpha);
    const ca = Math.cos(alpha);
    return xb * sa - yb * ca >= 0 && xb * sa + yb * ca >= 0;
  }
  return Math.abs(Math.atan2(yb, xb)) <= alpha;
}

export function computeLocalObservation(landmarks, cone, robot, viewKeyToNode = null, nodes = null) {
  const th = degToRad(robot.theta_deg);
  const ids = Object.keys(landmarks).sort();
  const visible = [];
  for (const oid of ids) {
    const [ox, oy] = landmarks[oid];
    if (isVisibleInCone(ox, oy, robot.qx, robot.qy, th, cone)) visible.push(oid);
  }
  const relations = [];
  const leftWins = Object.fromEntries(visible.map((id) => [id, 0]));
  const frontWins = Object.fromEntries(visible.map((id) => [id, 0]));
  for (let i = 0; i < visible.length; i++) {
    const a = visible[i];
    const [ax, ay] = landmarks[a];
    const da2 = (robot.qx - ax) ** 2 + (robot.qy - ay) ** 2;
    for (let j = i + 1; j < visible.length; j++) {
      const b = visible[j];
      const [bx, by] = landmarks[b];
      const db2 = (robot.qx - bx) ** 2 + (robot.qy - by) ** 2;
      const cross = (bx - ax) * (robot.qy - ay) - (by - ay) * (robot.qx - ax);
      if (cross < 0) {
        relations.push(["left_of", a, b]);
        leftWins[a] += 1;
      } else if (cross > 0) {
        relations.push(["left_of", b, a]);
        leftWins[b] += 1;
      }
      if (db2 > da2) {
        relations.push(["in_front_of", a, b]);
        frontWins[a] += 1;
      } else if (da2 > db2) {
        relations.push(["in_front_of", b, a]);
        frontWins[b] += 1;
      }
    }
  }
  const viewKey = formatViewKey(visible, relations);
  const leftOrder = [...visible].sort((a, b) => (leftWins[b] - leftWins[a]) || a.localeCompare(b));
  const frontOrder = [...visible].sort((a, b) => (frontWins[b] - frontWins[a]) || a.localeCompare(b));
  let nodeId = -1;
  let letter = visible.length === 0 ? "∅" : "?";
  if (viewKeyToNode && viewKey in viewKeyToNode) {
    nodeId = viewKeyToNode[viewKey];
    if (nodes && nodes[nodeId]) letter = nodes[nodeId].letter;
  } else if (visible.length === 0) {
    nodeId = 0;
  }
  return {
    visible,
    relations,
    leftOrder,
    frontOrder,
    viewKey,
    nodeId,
    letter,
    level: visible.length,
  };
}

function arcIntervals(lo, hi) {
  if (hi - lo >= Math.PI * 2 - 1e-12) return [[-Math.PI, Math.PI]];
  if (hi - lo <= 1e-12) return [];
  const a = wrapAngle(lo);
  const b = wrapAngle(hi);
  if (a <= b) return [[a, b]];
  return [[a, Math.PI], [-Math.PI, b]];
}

export function computeLocalFiberS1(landmarks, cone, qx, qy, viewKeyToNode = null, nodes = null) {
  const alpha = degToRad(cone.alpha_deg);
  const ids = Object.keys(landmarks).sort();
  const cuts = [-Math.PI, Math.PI];

  for (const oid of ids) {
    const [ox, oy] = landmarks[oid];
    const dx = ox - qx;
    const dy = oy - qy;
    const rho = Math.hypot(dx, dy);
    if (rho >= cone.r_min && rho <= cone.r_max) {
      const phi = Math.atan2(dy, dx);
      for (const [s, e] of arcIntervals(phi - alpha, phi + alpha)) {
        cuts.push(s, e);
      }
    }
  }
  cuts.sort((a, b) => a - b);
  const uniq = [cuts[0]];
  for (let i = 1; i < cuts.length; i++) {
    if (cuts[i] - uniq[uniq.length - 1] > 1e-7) uniq.push(cuts[i]);
  }

  const raw = [];
  for (let i = 0; i < uniq.length - 1; i++) {
    const t0 = uniq[i];
    const t1 = uniq[i + 1];
    if (t1 - t0 < 1e-6) continue;
    const mid = 0.5 * (t0 + t1);
    const obs = computeLocalObservation(
      landmarks,
      cone,
      { qx, qy, theta_deg: radToDeg(mid) },
      viewKeyToNode,
      nodes
    );
    raw.push({
      t0,
      t1,
      view_key: obs.viewKey,
      node_id: obs.nodeId,
      letter: obs.letter,
      level: obs.level,
      visible: obs.visible,
      label: obs.visible.length ? obs.visible.join(",") : "∅",
    });
  }

  const merged = [];
  for (const sec of raw) {
    if (merged.length && merged[merged.length - 1].view_key === sec.view_key) {
      merged[merged.length - 1].t1 = sec.t1;
    } else {
      merged.push({ ...sec });
    }
  }
  if (merged.length > 1 && merged[0].view_key === merged[merged.length - 1].view_key) {
    merged[merged.length - 1].t1 = merged[0].t1 + Math.PI * 2;
    merged.shift();
  }

  const sectors = merged.map((s) => ({
    node_id: s.node_id,
    letter: s.letter,
    level: s.level,
    view_key: s.view_key,
    visible: s.visible,
    label: s.label,
    start_deg: radToDeg(s.t0),
    end_deg: radToDeg(s.t1),
    mid_deg: radToDeg(0.5 * (s.t0 + s.t1)),
    span_deg: radToDeg(s.t1 - s.t0),
  }));

  const nodeIds = [...new Set(sectors.map((s) => s.node_id).filter((id) => id >= 0))];
  return { sectors, nodeIds, numDistinct: new Set(sectors.map((s) => s.view_key)).size };
}

export function computeLocalWallProximities(landmarks, cone, robot) {
  const th = degToRad(robot.theta_deg);
  const alpha = degToRad(cone.alpha_deg);
  const sa = Math.sin(alpha);
  const ca = Math.cos(alpha);
  const ids = Object.keys(landmarks).sort();
  const items = [];

  for (const oid of ids) {
    const [ox, oy] = landmarks[oid];
    const [xb, yb] = toBody(robot.qx, robot.qy, th, ox, oy);
    const rho = Math.hypot(xb, yb);
    items.push({ label: `g_max(${oid})`, dist: cone.r_max - rho, category: "visibility", wall: ["rmax", oid, ""] });
    items.push({ label: `g_min(${oid})`, dist: rho - cone.r_min, category: "visibility", wall: ["rmin", oid, ""] });
    if (alpha < Math.PI - 1e-6) {
      items.push({ label: `g+(${oid})`, dist: xb * sa - yb * ca, category: "visibility", wall: ["cone_plus", oid, ""] });
      items.push({ label: `g−(${oid})`, dist: xb * sa + yb * ca, category: "visibility", wall: ["cone_minus", oid, ""] });
    }
  }
  for (let i = 0; i < ids.length; i++) {
    const a = ids[i];
    const [ax, ay] = landmarks[a];
    const da2 = (robot.qx - ax) ** 2 + (robot.qy - ay) ** 2;
    for (let j = i + 1; j < ids.length; j++) {
      const b = ids[j];
      const [bx, by] = landmarks[b];
      const db2 = (robot.qx - bx) ** 2 + (robot.qy - by) ** 2;
      const ux = bx - ax;
      const uy = by - ay;
      const norm = Math.max(Math.hypot(ux, uy), 1e-9);
      const hl = (ux * (robot.qy - ay) - uy * (robot.qx - ax)) / norm;
      const hf = (db2 - da2) / (2 * norm);
      items.push({ label: `h_L(${a},${b})`, dist: hl, category: "relation", wall: ["left_of", a, b] });
      items.push({ label: `h_F(${a},${b})`, dist: hf, category: "relation", wall: ["in_front_of", a, b] });
    }
  }
  items.sort((u, v) => Math.abs(u.dist) - Math.abs(v.dist));
  return items;
}
