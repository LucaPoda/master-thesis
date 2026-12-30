"""Pure analytics module for Semantic States v3.1 (curves, wall errors, batch & version stats)."""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Optional, Sequence

import numpy as np

VERSION_SLOTS: tuple[dict[str, str], ...] = (
    {"tag": "v3.0_oracle", "label": "v3.0 Oracle", "status": "active"},
    {"tag": "v3.1a_odom_zero", "label": "v3.1-A Odom (zero)", "status": "active"},
    {"tag": "v3.1a_odom_realistic", "label": "v3.1-A Odom (realistic)", "status": "active"},
    {"tag": "v3.1a_odom_stress", "label": "v3.1-A Odom (stress)", "status": "active"},
    {"tag": "v3.1bc_uncertainty", "label": "v3.1-B/C Incertezza", "status": "planned"},
    {"tag": "v3.2_camera", "label": "v3.2 Camera", "status": "planned"},
)

BENCHMARK_MODES: dict[str, dict[str, str]] = {
    "v3.0_oracle": {"pose_source": "oracle", "geometry_source": "oracle", "odom_profile": "zero", "noise_profile": "none", "filter_mode": "none", "label": "v3.0 Oracle"},
    "v3.1_ego": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "none", "filter_mode": "none", "label": "v3.1 Egocentric"},
    "v3.1a_odom_zero": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "none", "filter_mode": "none", "label": "v3.1 Egocentric"},
    "v3.1b_cv_raw": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer1_cv", "filter_mode": "none", "label": "v3.1-B Raw (CV)"},
    "v3.1c_cv_hyst": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer1_cv", "filter_mode": "hysteresis", "label": "v3.1-C Hyst (CV)"},
    "v3.1c_cv_hmm": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer1_cv", "filter_mode": "full_hmm", "label": "v3.1-C HMM (CV)"},
    "v3.1b_vlm_raw": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer2_vlm", "filter_mode": "none", "label": "v3.1-B Raw (VLM)"},
    "v3.1c_vlm_hyst": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer2_vlm", "filter_mode": "hysteresis", "label": "v3.1-C Hyst (VLM)"},
    "v3.1c_vlm_hmm": {"pose_source": "odom", "geometry_source": "egocentric_image", "odom_profile": "zero", "noise_profile": "layer2_vlm", "filter_mode": "full_hmm", "label": "v3.1-C HMM (VLM)"},
}

STAGE_SLOTS: tuple[dict[str, str], ...] = (
    {"tag": "v3.0_oracle", "label": "v3.0 Oracle", "short": "Oracle", "group": "oracle", "status": "active", "hint": "Baseline ideale (posa + GT esatti)"},
    {"tag": "v3.1a_odom_zero", "label": "v3.1 Egocentric", "short": "v3.1\nEgo", "group": "ego", "status": "active", "hint": "Pipeline egocentrica image-space (zero centroidi)"},
    {"tag": "v3.1b_cv_raw", "label": "v3.1-B Raw (CV)", "short": "CV\nRaw", "group": "cv", "status": "active", "hint": "Camera singola + YOLOE senza filtri"},
    {"tag": "v3.1c_cv_hyst", "label": "v3.1-C Hyst (CV)", "short": "CV\nHyst", "group": "cv", "status": "active", "hint": "Camera singola + YOLOE con sanitizer, isteresi e R2-R3 gating"},
    {"tag": "v3.1c_cv_hmm", "label": "v3.1-C HMM (CV)", "short": "CV\nHMM", "group": "cv", "status": "active", "hint": "Camera singola + YOLOE con pipeline completa e resolver bayesiano"},
    {"tag": "v3.1b_vlm_raw", "label": "v3.1-B Raw (VLM)", "short": "VLM\nRaw", "group": "vlm", "status": "active", "hint": "VLM stress con rumore e allucinazioni senza filtri"},
    {"tag": "v3.1c_vlm_hyst", "label": "v3.1-C Hyst (VLM)", "short": "VLM\nHyst", "group": "vlm", "status": "active", "hint": "VLM stress con rumore e allucinazioni + isteresi temporale"},
    {"tag": "v3.1c_vlm_hmm", "label": "v3.1-C HMM (VLM)", "short": "VLM\nHMM", "group": "vlm", "status": "active", "hint": "VLM stress con rumore e allucinazioni + pipeline completa e HMM"},
    {"tag": "v3.2_camera", "label": "v3.2 Camera", "short": "v3.2\nCam", "group": "camera", "status": "planned", "hint": "Slot camera RGB-D / percezione reale"},
)

_VERSION_LABEL_MAP: dict[str, str] = {s["tag"]: s["label"] for s in VERSION_SLOTS}
_STAGE_LABEL_MAP: dict[str, str] = {s["tag"]: s["label"] for s in STAGE_SLOTS}


def classify_stage_tag(spec: Mapping[str, Any]) -> tuple[str, str]:
    """Return granular processing-stage `(stage_tag, stage_label)` for a run spec."""
    noise_prof = str(spec.get("noise_profile", "none")).lower()
    filt_mode = str(spec.get("filter_mode", "none")).lower()
    pose_src = str(spec.get("pose_source", "oracle"))
    geom_src = str(spec.get("geometry_source", "oracle"))
    odom_prof = str(spec.get("odom_profile", "zero")).lower()
    if odom_prof not in ("zero", "realistic", "stress"):
        odom_prof = "zero"

    if noise_prof == "layer1_cv":
        if filt_mode == "full_hmm":
            return "v3.1c_cv_hmm", _STAGE_LABEL_MAP["v3.1c_cv_hmm"]
        if filt_mode == "hysteresis":
            return "v3.1c_cv_hyst", _STAGE_LABEL_MAP["v3.1c_cv_hyst"]
        return "v3.1b_cv_raw", _STAGE_LABEL_MAP["v3.1b_cv_raw"]

    if noise_prof == "layer2_vlm":
        if filt_mode == "full_hmm":
            return "v3.1c_vlm_hmm", _STAGE_LABEL_MAP["v3.1c_vlm_hmm"]
        if filt_mode == "hysteresis":
            return "v3.1c_vlm_hyst", _STAGE_LABEL_MAP["v3.1c_vlm_hyst"]
        return "v3.1b_vlm_raw", _STAGE_LABEL_MAP["v3.1b_vlm_raw"]

    if pose_src == "odom":
        tag = f"v3.1a_odom_{odom_prof}"
        return tag, _STAGE_LABEL_MAP.get(tag, f"v3.1-A Odom ({odom_prof})")
    if geom_src == "egocentric_image":
        return "v3.1a_est_oracle", "v3.1-A Egocentric (oracle pose)"
    return "v3.0_oracle", _STAGE_LABEL_MAP["v3.0_oracle"]


def classify_version_tag(spec: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize a run's version tag & human label from its spec."""
    explicit = spec.get("version_tag")
    if explicit:
        tag = str(explicit)
        return tag, _VERSION_LABEL_MAP.get(tag, tag)

    noise_prof = str(spec.get("noise_profile", "none")).lower()
    if noise_prof and noise_prof != "none":
        return "v3.1bc_uncertainty", _VERSION_LABEL_MAP["v3.1bc_uncertainty"]

    pose_src = str(spec.get("pose_source", "oracle"))
    geom_src = str(spec.get("geometry_source", "oracle"))
    profile = str(spec.get("odom_profile", "zero")).lower()
    if profile not in ("zero", "realistic", "stress"):
        profile = "zero"

    if pose_src == "odom":
        tag = f"v3.1a_odom_{profile}"
        return tag, _VERSION_LABEL_MAP.get(tag, f"v3.1-A Odom ({profile})")
    if geom_src == "egocentric_image":
        tag = "v3.1a_est_oracle"
        return tag, "v3.1-A Egocentric (oracle pose)"
    return "v3.0_oracle", _VERSION_LABEL_MAP["v3.0_oracle"]


def _detail_version_label(spec: Mapping[str, Any], base_label: str) -> str:
    noise_prof = str(spec.get("noise_profile", "none")).lower()
    filt_mode = str(spec.get("filter_mode", "none")).lower()
    if noise_prof and noise_prof != "none":
        if filt_mode == "full_hmm":
            return f"v3.1-C HMM ({noise_prof})"
        if filt_mode == "hysteresis":
            return f"v3.1-C Hyst ({noise_prof})"
        return f"v3.1-B Raw ({noise_prof})"
    return base_label


def _count_graph_edges_by_category(edges: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    vis = 0
    rel = 0
    for e in edges:
        cat = str(e.get("category", "")).lower()
        if cat == "visibility":
            vis += 1
        elif cat == "relation":
            rel += 1
        else:
            walls = e.get("walls") or []
            if any(str(w[0]) in ("left_of", "in_front_of") for w in walls if w):
                rel += 1
            else:
                vis += 1
    return vis, rel


def build_discovery_curve_point(step: int, graph: Any) -> dict[str, int]:
    """Build a single compact discovery-curve sample from a live StateGraph."""
    vis = 0
    rel = 0
    for _u, _v, info in graph.iter_edges():
        if info.category == "relation":
            rel += 1
        else:
            vis += 1
    return {
        "step": int(step),
        "nodes": int(graph.num_nodes),
        "vis_edges": int(vis),
        "rel_edges": int(rel),
        "total_edges": int(vis + rel),
    }


def compute_discovery_curve_from_events(
    events: Sequence[Mapping[str, Any]],
    initial_checkpoint: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, int]]:
    """Derive a compact step → (nodes, vis_edges, rel_edges) curve from replay events."""
    nodes_seen: set[int] = set()
    edges_cat: dict[tuple[int, int], str] = {}

    def _register_edge(ed: Mapping[str, Any]) -> None:
        if "u" not in ed or "v" not in ed:
            return
        u, v = int(ed["u"]), int(ed["v"])
        key = (u, v) if u < v else (v, u)
        cat = str(ed.get("category", "")).lower()
        if cat not in ("visibility", "relation"):
            walls = ed.get("walls") or []
            cat = "relation" if any(str(w[0]) in ("left_of", "in_front_of") for w in walls if w) else "visibility"
        edges_cat[key] = cat

    def _counts() -> tuple[int, int, int]:
        vis = sum(1 for c in edges_cat.values() if c == "visibility")
        rel = sum(1 for c in edges_cat.values() if c == "relation")
        return len(nodes_seen), vis, rel

    if initial_checkpoint:
        g0 = initial_checkpoint.get("graph") or {}
        for nd in g0.get("nodes", ()):
            nodes_seen.add(int(nd["id"]))
        for ed in g0.get("edges", ()):
            _register_edge(ed)

    n0, v0, r0 = _counts()
    curve: list[dict[str, int]] = [
        {"step": 0, "nodes": n0, "vis_edges": v0, "rel_edges": r0, "total_edges": v0 + r0}
    ]
    last_step = 0
    last_sig = (n0, v0, r0)

    for ev in events:
        sub = ev.get("subtask", "")
        if sub and sub != "explore":
            continue
        etype = ev.get("type")
        step = int(ev.get("step", last_step))
        last_step = max(last_step, step)
        if etype == "graph_delta":
            if ev.get("node") is not None:
                nodes_seen.add(int(ev["node"]["id"]))
            if ev.get("edge") is not None:
                _register_edge(ev["edge"])
            sig = _counts()
            if sig != last_sig:
                curve.append(
                    {"step": step, "nodes": sig[0], "vis_edges": sig[1], "rel_edges": sig[2], "total_edges": sig[1] + sig[2]}
                )
                last_sig = sig
        elif etype == "graph_update":
            g = ev.get("graph") or {}
            nodes_seen = {int(nd["id"]) for nd in g.get("nodes", ())}
            edges_cat = {}
            for ed in g.get("edges", ()):
                _register_edge(ed)
            sig = _counts()
            if sig != last_sig:
                curve.append(
                    {"step": step, "nodes": sig[0], "vis_edges": sig[1], "rel_edges": sig[2], "total_edges": sig[1] + sig[2]}
                )
                last_sig = sig
        elif etype == "transition":
            if "to" in ev:
                nodes_seen.add(int(ev["to"]))
            if "from" in ev and "to" in ev:
                u, v = int(ev["from"]), int(ev["to"])
                key = (u, v) if u < v else (v, u)
                if key not in edges_cat:
                    w = ev.get("wall") or []
                    cat = "relation" if (w and str(w[0]) in ("left_of", "in_front_of")) else "visibility"
                    edges_cat[key] = cat
            sig = _counts()
            if sig != last_sig:
                curve.append(
                    {"step": step, "nodes": sig[0], "vis_edges": sig[1], "rel_edges": sig[2], "total_edges": sig[1] + sig[2]}
                )
                last_sig = sig

    if curve[-1]["step"] < last_step:
        n_end, v_end, r_end = last_sig
        curve.append(
            {"step": last_step, "nodes": n_end, "vis_edges": v_end, "rel_edges": r_end, "total_edges": v_end + r_end}
        )
    return curve


def _world_to_body(pose: Sequence[float], pt: Sequence[float]) -> tuple[float, float]:
    px, py, th = float(pose[0]), float(pose[1]), float(pose[2])
    dx, dy = float(pt[0]) - px, float(pt[1]) - py
    c, s = math.cos(th), math.sin(th)
    return (c * dx + s * dy, -s * dx + c * dy)


def evaluate_gt_wall_residual(
    pose_world: Sequence[float],
    wall: Sequence[str],
    world_objects: Mapping[str, Sequence[float]],
    sensor_config: Mapping[str, Any],
) -> Optional[float]:
    """Compute exact analytical distance [m] from true world pose to the GT semantic wall.

    Telemetry/analytics-only helper (never called by runtime controllers or explorers).
    """
    if not wall or len(pose_world) < 3:
        return None
    kind = str(wall[0])
    a = str(wall[1]) if len(wall) > 1 else ""
    b = str(wall[2]) if len(wall) > 2 else ""
    qx, qy, qth = float(pose_world[0]), float(pose_world[1]), float(pose_world[2])

    if kind in ("left_of", "in_front_of"):
        if a not in world_objects or b not in world_objects:
            return None
        pax, pay = float(world_objects[a][0]), float(world_objects[a][1])
        pbx, pby = float(world_objects[b][0]), float(world_objects[b][1])
        dx, dy = pbx - pax, pby - pay
        l_ab = math.hypot(dx, dy)
        if l_ab < 1e-6:
            return None
        if kind == "left_of":
            return abs(dx * (qy - pay) - dy * (qx - pax)) / l_ab
        mx, my = 0.5 * (pax + pbx), 0.5 * (pay + pby)
        return abs((qx - mx) * dx + (qy - my) * dy) / l_ab

    if a not in world_objects:
        return None
    ox, oy = float(world_objects[a][0]), float(world_objects[a][1])
    dx, dy = ox - qx, oy - qy
    rho = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    rel_b = math.atan2(math.sin(ang - qth), math.cos(ang - qth))
    r_min = float(sensor_config.get("r_min", 1.0))
    r_max = float(sensor_config.get("r_max", 4.2))
    alpha = float(sensor_config.get("alpha", math.radians(45.0)))
    if kind == "rmax":
        return abs(rho - r_max)
    if kind == "rmin":
        return abs(rho - r_min)
    if kind == "cone_plus":
        return rho * abs(math.atan2(math.sin(rel_b - alpha), math.cos(rel_b - alpha)))
    if kind == "cone_minus":
        return rho * abs(math.atan2(math.sin(rel_b + alpha), math.cos(rel_b + alpha)))
    if kind == "visibility":
        d_rmax = abs(rho - r_max)
        d_rmin = abs(rho - r_min)
        d_cp = rho * abs(math.atan2(math.sin(rel_b - alpha), math.cos(rel_b - alpha)))
        d_cm = rho * abs(math.atan2(math.sin(rel_b + alpha), math.cos(rel_b + alpha)))
        return min(d_rmax, d_rmin, d_cp, d_cm)
    return None


def fit_empirical_walls(
    edge_crossings: Mapping[str, Sequence[Mapping[str, Any]]],
    world_objects: Mapping[str, Sequence[float]],
    sensor_config: Mapping[str, Any],
    *,
    min_dispersion_m: float = 0.35,
) -> dict[str, Any]:
    """Group real crossing points by canonical wall and fit PCA/TLS lines where well-conditioned.

    A fitted line is emitted ONLY for relation walls (`left_of`, `in_front_of`) with >= 2
    crossings and principal-axis dispersion >= `min_dispersion_m` (default 0.35 m).
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for _ek, crs in (edge_crossings or {}).items():
        for cr in crs:
            w = cr.get("wall") or []
            pose = cr.get("pose") or []
            if not w or len(pose) < 3:
                continue
            kind = str(w[0])
            a = str(w[1]) if len(w) > 1 else ""
            b = str(w[2]) if len(w) > 2 else ""
            if kind in ("left_of", "in_front_of") and a > b:
                a, b = b, a
            if not a:
                continue
            key = (kind, a, b)
            err = evaluate_gt_wall_residual(pose, (kind, a, b), world_objects, sensor_config)
            grouped.setdefault(key, []).append(
                {
                    "x": float(pose[0]),
                    "y": float(pose[1]),
                    "err_m": err,
                    "step": int(cr.get("step", 0)),
                }
            )

    out: dict[str, Any] = {}
    for (kind, a, b), items in sorted(grouped.items()):
        sa = a.replace("OBJ_", "")
        sb = b.replace("OBJ_", "")
        wkey = f"{kind}:{a}:{b}" if b else f"{kind}:{a}"
        lbl = (
            f"h_L({sa},{sb})"
            if kind == "left_of"
            else (f"h_F({sa},{sb})" if kind == "in_front_of" else f"g({sa})")
        )
        errs = [float(it["err_m"]) for it in items if it["err_m"] is not None]
        pts_xy = np.asarray([[it["x"], it["y"]] for it in items], dtype=np.float64)
        dispersion = 0.0
        has_line = False
        p1: Optional[list[float]] = None
        p2: Optional[list[float]] = None
        angle_err_deg: Optional[float] = None

        if len(items) >= 2:
            mean_xy = pts_xy.mean(axis=0)
            centered = pts_xy - mean_xy
            cov = centered.T @ centered / max(1, len(items))
            eigvals, eigvecs = np.linalg.eigh(cov)
            u_dir = eigvecs[:, int(np.argmax(eigvals))]
            proj = centered @ u_dir
            t_min, t_max = float(proj.min()), float(proj.max())
            dispersion = t_max - t_min
            if kind in ("left_of", "in_front_of") and dispersion >= min_dispersion_m:
                has_line = True
                pad = 0.25
                pt1 = mean_xy + (t_min - pad) * u_dir
                pt2 = mean_xy + (t_max + pad) * u_dir
                p1 = [round(float(pt1[0]), 4), round(float(pt1[1]), 4)]
                p2 = [round(float(pt2[0]), 4), round(float(pt2[1]), 4)]
                if a in world_objects and b in world_objects:
                    pa, pb = world_objects[a], world_objects[b]
                    dx, dy = float(pb[0]) - float(pa[0]), float(pb[1]) - float(pa[1])
                    l_ab = math.hypot(dx, dy)
                    if l_ab > 1e-6:
                        gt_dir = np.asarray([dx / l_ab, dy / l_ab] if kind == "left_of" else [-dy / l_ab, dx / l_ab])
                        dot = min(1.0, abs(float(np.dot(u_dir, gt_dir))))
                        angle_err_deg = round(math.degrees(math.acos(dot)), 2)

        entry: dict[str, Any] = {
            "key": wkey,
            "kind": kind,
            "a": a,
            "b": b,
            "label": lbl,
            "n_points": len(items),
            "points": [
                [round(it["x"], 4), round(it["y"], 4), round(float(it["err_m"]), 4) if it["err_m"] is not None else None, it["step"]]
                for it in items
            ],
            "dispersion_m": round(dispersion, 4),
            "has_line": has_line,
            "err_mean_m": round(statistics.mean(errs), 4) if errs else None,
            "err_max_m": round(max(errs), 4) if errs else None,
            "angle_err_deg": angle_err_deg,
        }
        if has_line and p1 is not None and p2 is not None:
            entry["p1"] = p1
            entry["p2"] = p2
        out[wkey] = entry
    return out


def compute_semantic_wall_metrics(
    world_objects: Mapping[str, Sequence[float]],
    sensor_config: Mapping[str, Any],
    edge_crossings: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    drift_series: Optional[Sequence[Mapping[str, Any]]] = None,
    min_dispersion_m: float = 0.35,
) -> dict[str, Any]:
    """Evaluate empirical semantic wall crossings against exact GT analytical walls (zero centroids)."""
    emp_walls = fit_empirical_walls(
        edge_crossings,
        world_objects,
        sensor_config,
        min_dispersion_m=min_dispersion_m,
    )
    all_errs: list[float] = []
    vis_errs: list[float] = []
    hl_errs: list[float] = []
    hf_errs: list[float] = []
    ang_errs: list[float] = []
    per_wall: list[dict[str, Any]] = []
    crossing_events: list[tuple[int, float]] = []

    for w in emp_walls.values():
        kind = w["kind"]
        pts = w["points"]
        for _x, _y, e, st in pts:
            if e is None:
                continue
            ev = float(e)
            all_errs.append(ev)
            crossing_events.append((int(st), ev))
            if kind == "left_of":
                hl_errs.append(ev)
            elif kind == "in_front_of":
                hf_errs.append(ev)
            else:
                vis_errs.append(ev)
        if w.get("angle_err_deg") is not None:
            ang_errs.append(float(w["angle_err_deg"]))
        per_wall.append(
            {
                "key": w["key"],
                "label": w["label"],
                "kind": kind,
                "n_points": w["n_points"],
                "has_line": w["has_line"],
                "dispersion_m": w["dispersion_m"],
                "err_mean_m": w["err_mean_m"],
                "err_max_m": w["err_max_m"],
                "angle_err_deg": w["angle_err_deg"],
            }
        )

    crossing_events.sort(key=lambda t: t[0])
    merged_series: list[dict[str, Any]] = []
    if drift_series:
        c_idx = 0
        ema: Optional[float] = None
        for pt in drift_series:
            st = int(pt.get("step", 0))
            while c_idx < len(crossing_events) and crossing_events[c_idx][0] <= st:
                val = crossing_events[c_idx][1]
                ema = val if ema is None else (0.35 * val + 0.65 * ema)
                c_idx += 1
            we_pt = pt.get("wall_err_m")
            if we_pt is None:
                we_pt = ema
            merged_series.append(
                {
                    "step": st,
                    "drift_m": round(float(pt["drift_m"]), 4) if pt.get("drift_m") is not None else None,
                    "wall_err_m": round(float(we_pt), 4) if we_pt is not None else None,
                }
            )
    elif crossing_events:
        ema = None
        for st, val in crossing_events:
            ema = val if ema is None else (0.35 * val + 0.65 * ema)
            merged_series.append(
                {
                    "step": int(st),
                    "drift_m": None,
                    "wall_err_m": round(float(ema), 4),
                }
            )

    return {
        "available": bool(all_errs),
        "n_crossings": len(all_errs),
        "n_fitted_lines": sum(1 for w in emp_walls.values() if w["has_line"]),
        "wall_err_mean_m": round(statistics.mean(all_errs), 4) if all_errs else None,
        "wall_err_median_m": round(statistics.median(all_errs), 4) if all_errs else None,
        "wall_err_max_m": round(max(all_errs), 4) if all_errs else None,
        "vis_err_mean_m": round(statistics.mean(vis_errs), 4) if vis_errs else None,
        "hl_err_mean_m": round(statistics.mean(hl_errs), 4) if hl_errs else None,
        "hf_err_mean_m": round(statistics.mean(hf_errs), 4) if hf_errs else None,
        "rel_angle_mean_deg": round(statistics.mean(ang_errs), 2) if ang_errs else None,
        "per_wall": per_wall,
        "empirical_walls": emp_walls,
        "drift_series": merged_series,
    }


def extract_drift_series_from_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract compact (step, drift_m, wall_err_m) time-series from replay events."""
    out: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("type") != "frame":
            continue
        dm = ev.get("drift_m")
        we = ev.get("semantic_wall_err_m")
        if dm is None and we is None:
            continue
        out.append(
            {
                "step": int(ev.get("step", 0)),
                "drift_m": round(float(dm), 4) if dm is not None else None,
                "wall_err_m": round(float(we), 4) if we is not None else None,
            }
        )
    if len(out) > 120:
        stride = max(1, len(out) // 100)
        sampled = out[::stride]
        if sampled[-1] is not out[-1]:
            sampled.append(out[-1])
        return sampled
    return out


def analyze_single_run(
    manifest: Mapping[str, Any],
    events: Optional[Sequence[Mapping[str, Any]]] = None,
    drift_series: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Produce unified 4-tab analytics payload for a single run (live or replay)."""
    spec = dict(manifest.get("spec") or {})
    summary = dict(manifest.get("summary") or {})
    gt_cmp = dict(manifest.get("gt_comparison") or {})
    world = dict(manifest.get("world") or {})
    v_tag, v_label = classify_version_tag({**spec, "version_tag": manifest.get("version_tag") or spec.get("version_tag")})
    st_tag, st_label = classify_stage_tag(spec)

    elapsed_s = manifest.get("elapsed_s")
    if elapsed_s is None:
        elapsed_s = summary.get("elapsed_s", 0.0)
    elapsed_s_f = round(float(elapsed_s or 0.0), 3)

    # Discovery curve
    if manifest.get("discovery_curve"):
        curve = [dict(pt) for pt in manifest["discovery_curve"]]
    elif events is not None:
        icp = None
        subs = manifest.get("subtasks") or []
        if subs:
            icp = subs[0].get("initial_checkpoint")
        curve = compute_discovery_curve_from_events(events, initial_checkpoint=icp)
    else:
        fg = manifest.get("final_graph") or {}
        ve, re_ = _count_graph_edges_by_category(fg.get("edges", ()))
        n_end = int(summary.get("nodes_discovered", len(fg.get("nodes", ()))))
        st_end = int(summary.get("explore_steps", 0))
        curve = [
            {"step": 0, "nodes": 0, "vis_edges": 0, "rel_edges": 0, "total_edges": 0},
            {"step": st_end, "nodes": n_end, "vis_edges": ve, "rel_edges": re_, "total_edges": ve + re_},
        ]

    # Graph counts (found vs GT)
    fg = manifest.get("final_graph") or {}
    vis_found, rel_found = _count_graph_edges_by_category(fg.get("edges", ()))
    if vis_found == 0 and rel_found == 0:
        vis_found = int(gt_cmp.get("vis_edge_tp", 0)) + int(gt_cmp.get("vis_edge_fp", 0))
        rel_found = int(gt_cmp.get("rel_edge_tp", 0)) + int(gt_cmp.get("rel_edge_fp", 0))

    gt_nodes = int(gt_cmp.get("gt_nodes", summary.get("gt_nodes", 0)))
    gt_vis = int(gt_cmp.get("gt_vis_edges", 0))
    gt_rel = int(gt_cmp.get("gt_rel_edges", 0))
    gt_edges = int(gt_cmp.get("gt_edges", summary.get("gt_edges", gt_vis + gt_rel)))
    if gt_vis == 0 and gt_rel == 0 and gt_edges > 0:
        # Derive from TP + FN if present
        if "vis_edge_tp" in gt_cmp or "vis_edge_fn" in gt_cmp:
            gt_vis = int(gt_cmp.get("vis_edge_tp", 0)) + int(gt_cmp.get("vis_edge_fn", 0))
            gt_rel = int(gt_cmp.get("rel_edge_tp", 0)) + int(gt_cmp.get("rel_edge_fn", 0))

    nodes_found = int(summary.get("nodes_discovered", len(fg.get("nodes", ()))))
    exp_steps = int(summary.get("explore_steps", curve[-1]["step"] if curve else 0))
    collisions = int(summary.get("total_collisions", summary.get("explore_collisions", 0)))

    # Semantic wall metrics & drift vs wall-error series (zero centroids!)
    world_objs = world.get("objects") or {}
    sc_dict = world.get("sensor_config") or {}
    edge_crossings = manifest.get("final_edge_crossings") or {}
    if drift_series is not None:
        d_series = [dict(x) for x in drift_series]
    elif events is not None:
        d_series = extract_drift_series_from_events(events)
    else:
        d_series = []
    wall_error = compute_semantic_wall_metrics(
        world_objs,
        sc_dict,
        edge_crossings,
        drift_series=d_series,
    )
    drift_max_val = summary.get("max_odom_drift_m", summary.get("odom_drift_m"))
    if d_series:
        dms = [float(x["drift_m"]) for x in d_series if x.get("drift_m") is not None]
        if dms:
            drift_max_val = max(float(drift_max_val or 0.0), max(dms))
    wall_err_mean = wall_error["wall_err_mean_m"]
    if wall_err_mean is None and summary.get("semantic_wall_err_mean_m") is not None:
        wall_err_mean = float(summary["semantic_wall_err_mean_m"])

    # Navigation metrics
    nav_list = summary.get("navigation") or []
    nav_total = int(summary.get("nav_tasks", len(nav_list)))
    nav_succ_rate = float(summary.get("nav_success_rate", 0.0)) if nav_total > 0 else None
    nav_exact_rate = float(summary.get("nav_exact_rate", 0.0)) if nav_total > 0 else None
    nav_med_steps = float(summary.get("nav_median_steps", 0.0)) if nav_total > 0 else None

    def _f(d: Mapping[str, Any], k: str, default: float = 0.0) -> float:
        val = d.get(k, default)
        return round(float(val if val is not None else default), 4)

    edge_f1 = _f(gt_cmp, "edge_f1", float(summary.get("edge_f1", 0.0)))
    node_f1 = _f(gt_cmp, "node_f1", float(summary.get("node_f1", 0.0)))
    area_cov = _f(gt_cmp, "weighted_node_area_recall", float(summary.get("weighted_node_area_recall", 0.0)))
    vol_cov = _f(gt_cmp, "weighted_node_volume_recall", float(summary.get("weighted_node_volume_recall", 0.0)))
    edge_cov = _f(gt_cmp, "weighted_edge_recall", float(summary.get("weighted_edge_recall", 0.0)))
    sig_node_rec = _f(gt_cmp, "sig_node_recall", float(summary.get("sig_node_recall", 0.0))) if ("sig_node_recall" in gt_cmp or "sig_node_recall" in summary) else None
    sig_node_f1 = _f(gt_cmp, "sig_node_f1", float(summary.get("sig_node_f1", 0.0))) if ("sig_node_f1" in gt_cmp or "sig_node_f1" in summary) else None
    sig_edge_rec = _f(gt_cmp, "sig_edge_recall", float(summary.get("sig_edge_recall", 0.0))) if ("sig_edge_recall" in gt_cmp or "sig_edge_recall" in summary) else None
    sig_edge_f1 = _f(gt_cmp, "sig_edge_f1", float(summary.get("sig_edge_f1", 0.0))) if ("sig_edge_f1" in gt_cmp or "sig_edge_f1" in summary) else None
    sig_gt_nodes = gt_cmp.get("sig_gt_nodes", summary.get("sig_gt_nodes"))
    sig_nodes_found = gt_cmp.get("sig_nodes_found", summary.get("sig_nodes_found"))
    sig_gt_edges = gt_cmp.get("sig_gt_edges", summary.get("sig_gt_edges"))
    sig_edges_found = gt_cmp.get("sig_edges_found", summary.get("sig_edges_found"))

    gt_error = {
        "node_precision": _f(gt_cmp, "node_precision", node_f1),
        "node_recall": _f(gt_cmp, "node_recall", node_f1),
        "node_f1": node_f1,
        "vis_edge_precision": _f(gt_cmp, "vis_edge_precision", float(gt_cmp.get("vis_edge_f1", 0.0))),
        "vis_edge_recall": _f(gt_cmp, "vis_edge_recall", float(gt_cmp.get("vis_edge_f1", 0.0))),
        "vis_edge_f1": _f(gt_cmp, "vis_edge_f1", float(summary.get("vis_edge_f1", 0.0))),
        "rel_edge_precision": _f(gt_cmp, "rel_edge_precision", float(gt_cmp.get("rel_edge_f1", 0.0))),
        "rel_edge_recall": _f(gt_cmp, "rel_edge_recall", float(gt_cmp.get("rel_edge_f1", 0.0))),
        "rel_edge_f1": _f(gt_cmp, "rel_edge_f1", float(summary.get("rel_edge_f1", 0.0))),
        "edge_f1": edge_f1,
        "area_coverage_2d": area_cov,
        "se2_volume_coverage": vol_cov,
        "edge_coverage_ratio": edge_cov,
        "missing_nodes": max(0, gt_nodes - int(gt_cmp.get("node_tp", nodes_found))),
        "missing_vis_edges": max(0, gt_vis - int(gt_cmp.get("vis_edge_tp", vis_found))),
        "missing_rel_edges": max(0, gt_rel - int(gt_cmp.get("rel_edge_tp", rel_found))),
    }

    report_stats = {
        "nodes_found": nodes_found,
        "gt_nodes": gt_nodes,
        "vis_edges_found": vis_found,
        "gt_vis_edges": gt_vis,
        "rel_edges_found": rel_found,
        "gt_rel_edges": gt_rel,
        "edge_f1": edge_f1,
        "node_f1": node_f1,
        "area_coverage_2d": area_cov,
        "se2_volume_coverage": vol_cov,
        "edge_coverage_ratio": edge_cov,
        "sig_gt_nodes": int(sig_gt_nodes) if sig_gt_nodes is not None else None,
        "sig_nodes_found": int(sig_nodes_found) if sig_nodes_found is not None else None,
        "sig_node_recall": sig_node_rec,
        "sig_node_f1": sig_node_f1,
        "sig_gt_edges": int(sig_gt_edges) if sig_gt_edges is not None else None,
        "sig_edges_found": int(sig_edges_found) if sig_edges_found is not None else None,
        "sig_edge_recall": sig_edge_rec,
        "sig_edge_f1": sig_edge_f1,
        "exploration_steps": exp_steps,
        "elapsed_s": elapsed_s_f,
        "collisions": collisions,
        "nav_total": nav_total,
        "nav_success_pct": round(nav_succ_rate * 100.0, 1) if nav_succ_rate is not None else None,
        "exact_plan_pct": round(nav_exact_rate * 100.0, 1) if nav_exact_rate is not None else None,
        "nav_median_steps": round(nav_med_steps, 1) if nav_med_steps is not None else None,
        "drift_max_m": round(float(drift_max_val), 4) if (drift_max_val is not None and spec.get("pose_source") == "odom") else None,
        "wall_err_mean_m": round(float(wall_err_mean), 4) if wall_err_mean is not None else None,
        "wall_err_median_m": wall_error["wall_err_median_m"],
        "wall_err_max_m": wall_error["wall_err_max_m"],
        "vis_err_mean_m": wall_error["vis_err_mean_m"],
        "hl_err_mean_m": wall_error["hl_err_mean_m"],
        "hf_err_mean_m": wall_error["hf_err_mean_m"],
        "rel_angle_mean_deg": wall_error["rel_angle_mean_deg"],
        "n_crossings": wall_error["n_crossings"],
        "rejected_r2r3_flips": int(summary.get("rejected_r2r3_flips", 0) or 0),
        "suppressed_splits": int(summary.get("suppressed_splits", 0) or 0),
    }

    return {
        "meta": {
            "run_id": manifest.get("run_id", ""),
            "label": manifest.get("label", manifest.get("run_id", "Live")),
            "timestamp": manifest.get("timestamp", ""),
            "version_tag": v_tag,
            "version_label": _detail_version_label(spec, v_label),
            "stage_tag": st_tag,
            "stage_label": st_label,
            "spec": spec,
            "max_visible_objects": spec.get("max_visible_objects"),
            "elapsed_s": elapsed_s_f,
        },
        "discovery_curve": {
            "points": curve,
            "gt_targets": {
                "nodes": gt_nodes,
                "vis_edges": gt_vis,
                "rel_edges": gt_rel,
                "total_edges": gt_edges,
            },
        },
        "gt_error": gt_error,
        "wall_error": wall_error,
        "report_stats": report_stats,
    }


def _stat_bundle(values: Sequence[Optional[float]]) -> Optional[dict[str, float]]:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "n": len(clean),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4) if len(clean) > 1 else 0.0,
        "median": round(float(np.median(arr)), 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(q75 - q25, 4),
        "min": round(float(arr[0]), 4),
        "max": round(float(arr[-1]), 4),
    }


def _sample_curve_at_step(points: Sequence[Mapping[str, Any]], step: float, key: str) -> float:
    if not points:
        return 0.0
    val = float(points[0].get(key, 0.0))
    for p in points:
        if float(p.get("step", 0.0)) <= step + 1e-9:
            val = float(p.get(key, val))
        else:
            break
    return val


def _build_stage_breakdown(
    run_analytics_list: Sequence[Mapping[str, Any]],
    *,
    include_planned: bool = False,
) -> list[dict[str, Any]]:
    by_stage: dict[str, list[Mapping[str, Any]]] = {}
    for r in run_analytics_list:
        meta = r.get("meta") or {}
        st = meta.get("stage_tag") or classify_stage_tag(meta.get("spec") or {})[0]
        by_stage.setdefault(str(st), []).append(r)

    oracle_grp = by_stage.get("v3.0_oracle") or []
    oracle_ef1: Optional[float] = None
    if oracle_grp:
        ob = _stat_bundle([(r.get("report_stats") or {}).get("edge_f1") for r in oracle_grp])
        if ob is not None:
            oracle_ef1 = float(ob["mean"])

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for slot in STAGE_SLOTS:
        tag = slot["tag"]
        seen.add(tag)
        grp = by_stage.get(tag, [])
        if not grp and not include_planned:
            continue
        item = _build_version_slot(tag, slot["label"], slot["status"], grp)
        item["short"] = slot["short"]
        item["group"] = slot["group"]
        item["hint"] = slot["hint"]
        if oracle_ef1 is not None and item["edge_f1"] is not None:
            item["delta_edge_f1_vs_oracle"] = round(float(item["edge_f1"]["mean"]) - oracle_ef1, 4)
        else:
            item["delta_edge_f1_vs_oracle"] = None
        out.append(item)

    for tag, grp in by_stage.items():
        if tag in seen or not grp:
            continue
        lbl = str((grp[0].get("meta") or {}).get("stage_label", tag))
        item = _build_version_slot(tag, lbl, "active", grp)
        item["short"] = lbl.replace(" ", "\n")
        item["group"] = "custom"
        item["hint"] = ""
        if oracle_ef1 is not None and item["edge_f1"] is not None:
            item["delta_edge_f1_vs_oracle"] = round(float(item["edge_f1"]["mean"]) - oracle_ef1, 4)
        else:
            item["delta_edge_f1_vs_oracle"] = None
        out.append(item)
    return out


def aggregate_suite_analytics(
    run_analytics_list: Sequence[Mapping[str, Any]],
    suite_meta: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Aggregate multiple single-run analytics payloads into mean±std / median+IQR summaries."""
    meta = dict(suite_meta or {})
    if not run_analytics_list:
        return {
            "meta": {**meta, "n_runs": 0},
            "discovery_curve": {"points": [], "gt_targets": {"nodes": 0, "vis_edges": 0, "rel_edges": 0, "total_edges": 0}},
            "gt_error": {},
            "wall_error": {"available": False, "drift_series": []},
            "report_stats": {},
            "version_breakdown": [],
            "stage_breakdown": [],
            "runs": [],
        }

    # Aligned discovery curve on evenly spaced grid
    max_step = max(
        (int(p.get("step", 0)) for r in run_analytics_list for p in (r.get("discovery_curve") or {}).get("points", ())),
        default=0,
    )
    n_ticks = min(40, max(2, max_step + 1)) if max_step > 0 else 2
    grid = np.linspace(0.0, float(max_step), n_ticks)
    agg_curve: list[dict[str, Any]] = []
    for st in grid:
        st_i = int(round(float(st)))
        ns = [_sample_curve_at_step((r.get("discovery_curve") or {}).get("points", ()), st, "nodes") for r in run_analytics_list]
        vs = [_sample_curve_at_step((r.get("discovery_curve") or {}).get("points", ()), st, "vis_edges") for r in run_analytics_list]
        rs = [_sample_curve_at_step((r.get("discovery_curve") or {}).get("points", ()), st, "rel_edges") for r in run_analytics_list]
        agg_curve.append(
            {
                "step": st_i,
                "nodes_mean": round(float(np.mean(ns)), 3),
                "nodes_std": round(float(np.std(ns)), 3),
                "vis_edges_mean": round(float(np.mean(vs)), 3),
                "vis_edges_std": round(float(np.std(vs)), 3),
                "rel_edges_mean": round(float(np.mean(rs)), 3),
                "rel_edges_std": round(float(np.std(rs)), 3),
            }
        )

    gt_targets = {
        k: round(float(np.mean([(r.get("discovery_curve") or {}).get("gt_targets", {}).get(k, 0) for r in run_analytics_list])), 2)
        for k in ("nodes", "vis_edges", "rel_edges", "total_edges")
    }

    # Aggregate report stats & GT error metrics
    stat_keys = [
        "nodes_found", "gt_nodes", "vis_edges_found", "gt_vis_edges", "rel_edges_found", "gt_rel_edges",
        "edge_f1", "node_f1", "area_coverage_2d", "se2_volume_coverage", "edge_coverage_ratio",
        "sig_node_recall", "sig_node_f1", "sig_edge_recall", "sig_edge_f1",
        "exploration_steps", "elapsed_s", "collisions", "nav_total", "nav_success_pct", "exact_plan_pct",
        "nav_median_steps", "drift_max_m", "wall_err_mean_m", "wall_err_median_m", "wall_err_max_m",
        "vis_err_mean_m", "hl_err_mean_m", "hf_err_mean_m", "rel_angle_mean_deg", "n_crossings",
    ]
    report_agg = {k: _stat_bundle([(r.get("report_stats") or {}).get(k) for r in run_analytics_list]) for k in stat_keys}

    gt_keys = [
        "node_precision", "node_recall", "node_f1",
        "vis_edge_precision", "vis_edge_recall", "vis_edge_f1",
        "rel_edge_precision", "rel_edge_recall", "rel_edge_f1",
        "edge_f1", "area_coverage_2d", "se2_volume_coverage", "edge_coverage_ratio",
    ]
    gt_agg = {k: _stat_bundle([(r.get("gt_error") or {}).get(k) for r in run_analytics_list]) for k in gt_keys}

    # Wall error aggregate + aligned drift series
    wall_runs = [r.get("wall_error") or {} for r in run_analytics_list if (r.get("wall_error") or {}).get("available")]
    drift_runs = [w.get("drift_series") or [] for w in wall_runs if w.get("drift_series")]
    agg_drift: list[dict[str, Any]] = []
    if drift_runs:
        max_ds = max(int(p.get("step", 0)) for ds in drift_runs for p in ds)
        d_grid = np.linspace(0.0, float(max_ds), min(36, max(2, max_ds + 1)))
        for st in d_grid:
            dms = [
                _sample_curve_at_step([p for p in ds if p.get("drift_m") is not None], st, "drift_m")
                for ds in drift_runs
                if any(p.get("drift_m") is not None for p in ds)
            ]
            wes = [
                _sample_curve_at_step([p for p in ds if p.get("wall_err_m") is not None], st, "wall_err_m")
                for ds in drift_runs
                if any(p.get("wall_err_m") is not None for p in ds)
            ]
            agg_drift.append(
                {
                    "step": int(round(float(st))),
                    "drift_m_mean": round(float(np.mean(dms)), 4) if dms else None,
                    "drift_m_std": round(float(np.std(dms)), 4) if dms else None,
                    "wall_err_m_mean": round(float(np.mean(wes)), 4) if wes else None,
                    "wall_err_m_std": round(float(np.std(wes)), 4) if wes else None,
                }
            )

    wall_agg: dict[str, Any] = {
        "available": bool(wall_runs),
        "n_local_runs": len(wall_runs),
        "wall_err_mean_m": _stat_bundle([w.get("wall_err_mean_m") for w in wall_runs]),
        "wall_err_median_m": _stat_bundle([w.get("wall_err_median_m") for w in wall_runs]),
        "wall_err_max_m": _stat_bundle([w.get("wall_err_max_m") for w in wall_runs]),
        "vis_err_mean_m": _stat_bundle([w.get("vis_err_mean_m") for w in wall_runs]),
        "hl_err_mean_m": _stat_bundle([w.get("hl_err_mean_m") for w in wall_runs]),
        "hf_err_mean_m": _stat_bundle([w.get("hf_err_mean_m") for w in wall_runs]),
        "rel_angle_mean_deg": _stat_bundle([w.get("rel_angle_mean_deg") for w in wall_runs]),
        "n_crossings": _stat_bundle([w.get("n_crossings") for w in wall_runs]),
        "drift_series": agg_drift,
    }

    # Group by version_tag inside batch
    by_ver: dict[str, list[Mapping[str, Any]]] = {}
    for r in run_analytics_list:
        tag = str((r.get("meta") or {}).get("version_tag", "v3.0_oracle"))
        by_ver.setdefault(tag, []).append(r)

    version_breakdown = []
    for tag, grp in by_ver.items():
        version_breakdown.append(
            {
                "version_tag": tag,
                "version_label": str((grp[0].get("meta") or {}).get("version_label", tag)),
                "n_runs": len(grp),
                "elapsed_s": _stat_bundle([(r.get("report_stats") or {}).get("elapsed_s") for r in grp]),
                "exploration_steps": _stat_bundle([(r.get("report_stats") or {}).get("exploration_steps") for r in grp]),
                "edge_f1": _stat_bundle([(r.get("report_stats") or {}).get("edge_f1") for r in grp]),
                "se2_volume_coverage": _stat_bundle([(r.get("report_stats") or {}).get("se2_volume_coverage") for r in grp]),
                "collisions": _stat_bundle([(r.get("report_stats") or {}).get("collisions") for r in grp]),
                "nav_success_pct": _stat_bundle([(r.get("report_stats") or {}).get("nav_success_pct") for r in grp]),
                "drift_max_m": _stat_bundle([(r.get("report_stats") or {}).get("drift_max_m") for r in grp]),
                "wall_err_mean_m": _stat_bundle([(r.get("report_stats") or {}).get("wall_err_mean_m") for r in grp]),
            }
        )

    stage_breakdown = _build_stage_breakdown(run_analytics_list, include_planned=False)

    runs_compact = [
        {
            "run_id": (r.get("meta") or {}).get("run_id", ""),
            "label": (r.get("meta") or {}).get("label", ""),
            "version_tag": (r.get("meta") or {}).get("version_tag", ""),
            "version_label": (r.get("meta") or {}).get("version_label", ""),
            "stage_tag": (r.get("meta") or {}).get("stage_tag", ""),
            "stage_label": (r.get("meta") or {}).get("stage_label", ""),
            "spec": (r.get("meta") or {}).get("spec", {}),
            "report_stats": r.get("report_stats") or {},
        }
        for r in run_analytics_list
    ]

    return {
        "meta": {**meta, "n_runs": len(run_analytics_list)},
        "discovery_curve": {"points": agg_curve, "gt_targets": gt_targets},
        "gt_error": gt_agg,
        "wall_error": wall_agg,
        "report_stats": report_agg,
        "version_breakdown": version_breakdown,
        "stage_breakdown": stage_breakdown,
        "runs": runs_compact,
    }


def compare_selected_runs(run_analytics_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare an arbitrary list of user-selected runs side by side with baseline deltas."""
    items: list[dict[str, Any]] = []
    oracle_ef1: Optional[float] = None
    for r in run_analytics_list:
        meta = r.get("meta") or {}
        rs = r.get("report_stats") or {}
        if meta.get("stage_tag") == "v3.0_oracle" and oracle_ef1 is None and rs.get("edge_f1") is not None:
            oracle_ef1 = float(rs["edge_f1"])
    if oracle_ef1 is None and run_analytics_list:
        base_rs = (run_analytics_list[0].get("report_stats") or {})
        if base_rs.get("edge_f1") is not None:
            oracle_ef1 = float(base_rs["edge_f1"])

    for r in run_analytics_list:
        meta = r.get("meta") or {}
        rs = r.get("report_stats") or {}
        ef1 = rs.get("edge_f1")
        items.append(
            {
                "run_id": meta.get("run_id", ""),
                "label": meta.get("label", meta.get("run_id", "")),
                "stage_tag": meta.get("stage_tag", ""),
                "stage_label": meta.get("stage_label", ""),
                "version_tag": meta.get("version_tag", ""),
                "version_label": meta.get("version_label", ""),
                "spec": meta.get("spec", {}),
                "report_stats": rs,
                "delta_edge_f1_vs_base": round(float(ef1) - oracle_ef1, 4) if (ef1 is not None and oracle_ef1 is not None) else None,
            }
        )
    return {
        "n_runs": len(items),
        "runs": items,
        "stages": _build_stage_breakdown(run_analytics_list, include_planned=False),
    }


def compare_versions_across_store(
    store: Any,
    backend: Optional[str] = None,
    n_objects: Optional[int] = None,
    extra_runs: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    explorer: Optional[str] = None,
    odom_profile: Optional[str] = None,
    noise_profile: Optional[str] = None,
) -> dict[str, Any]:
    """Compare metrics across all saved runs grouped by version slots and granular stages."""
    buckets: dict[str, list[dict[str, Any]]] = {s["tag"]: [] for s in VERSION_SLOTS}
    matched_runs: list[dict[str, Any]] = []
    all_runs_info = store.list_runs()

    def _matches(spec: Mapping[str, Any]) -> bool:
        if backend and str(spec.get("backend", "")) != str(backend):
            return False
        if n_objects is not None and int(spec.get("n_objects", 0)) != int(n_objects):
            return False
        if explorer and str(spec.get("explorer", "")) != str(explorer):
            return False
        if odom_profile and str(spec.get("odom_profile", "zero")) != str(odom_profile):
            return False
        if noise_profile and str(spec.get("noise_profile", "none")) != str(noise_profile):
            return False
        return True

    for info in all_runs_info:
        spec = dict(info.get("spec") or {})
        if not _matches(spec):
            continue
        try:
            manifest = store.load_manifest(info["run_id"])
            ar = analyze_single_run(manifest)
        except Exception:
            continue
        matched_runs.append(ar)
        tag = str(ar["meta"]["version_tag"])
        buckets.setdefault(tag, []).append(ar)

    for ar in extra_runs or ():
        spec = dict((ar.get("meta") or {}).get("spec") or {})
        if not _matches(spec):
            continue
        matched_runs.append(dict(ar))
        tag = str((ar.get("meta") or {}).get("version_tag", "v3.0_oracle"))
        buckets.setdefault(tag, []).append(dict(ar))

    slots_out: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for slot in VERSION_SLOTS:
        tag = slot["tag"]
        seen_tags.add(tag)
        grp = buckets.get(tag, [])
        slots_out.append(_build_version_slot(tag, slot["label"], slot["status"], grp))

    for tag, grp in buckets.items():
        if tag in seen_tags or not grp:
            continue
        lbl = str((grp[0].get("meta") or {}).get("version_label", tag))
        slots_out.append(_build_version_slot(tag, lbl, "active", grp))

    stages_out = _build_stage_breakdown(matched_runs, include_planned=True)
    runs_index = [
        {
            "run_id": (r.get("meta") or {}).get("run_id", ""),
            "label": (r.get("meta") or {}).get("label", ""),
            "stage_tag": (r.get("meta") or {}).get("stage_tag", ""),
            "stage_label": (r.get("meta") or {}).get("stage_label", ""),
            "n_objects": ((r.get("meta") or {}).get("spec") or {}).get("n_objects"),
            "explorer": ((r.get("meta") or {}).get("spec") or {}).get("explorer"),
            "backend": ((r.get("meta") or {}).get("spec") or {}).get("backend"),
        }
        for r in matched_runs
        if (r.get("meta") or {}).get("run_id")
    ]

    return {
        "filters": {
            "backend": backend,
            "n_objects": n_objects,
            "explorer": explorer,
            "odom_profile": odom_profile,
            "noise_profile": noise_profile,
        },
        "total_runs": sum(s["n_runs"] for s in slots_out),
        "versions": slots_out,
        "stages": stages_out,
        "runs_index": runs_index,
    }


def _build_version_slot(tag: str, label: str, status: str, grp: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "tag": tag,
        "label": label,
        "status": "active" if grp else status,
        "n_runs": len(grp),
        "elapsed_s": _stat_bundle([(r.get("report_stats") or {}).get("elapsed_s") for r in grp]),
        "exploration_steps": _stat_bundle([(r.get("report_stats") or {}).get("exploration_steps") for r in grp]),
        "node_f1": _stat_bundle([(r.get("report_stats") or {}).get("node_f1") for r in grp]),
        "edge_f1": _stat_bundle([(r.get("report_stats") or {}).get("edge_f1") for r in grp]),
        "sig_node_f1": _stat_bundle([(r.get("report_stats") or {}).get("sig_node_f1") for r in grp]),
        "sig_edge_f1": _stat_bundle([(r.get("report_stats") or {}).get("sig_edge_f1") for r in grp]),
        "vis_edge_f1": _stat_bundle([(r.get("gt_error") or {}).get("vis_edge_f1") for r in grp]),
        "rel_edge_f1": _stat_bundle([(r.get("gt_error") or {}).get("rel_edge_f1") for r in grp]),
        "se2_volume_coverage": _stat_bundle([(r.get("report_stats") or {}).get("se2_volume_coverage") for r in grp]),
        "area_coverage_2d": _stat_bundle([(r.get("report_stats") or {}).get("area_coverage_2d") for r in grp]),
        "collisions": _stat_bundle([(r.get("report_stats") or {}).get("collisions") for r in grp]),
        "nav_success_pct": _stat_bundle([(r.get("report_stats") or {}).get("nav_success_pct") for r in grp]),
        "exact_plan_pct": _stat_bundle([(r.get("report_stats") or {}).get("exact_plan_pct") for r in grp]),
        "drift_max_m": _stat_bundle([(r.get("report_stats") or {}).get("drift_max_m") for r in grp]),
        "wall_err_mean_m": _stat_bundle([(r.get("report_stats") or {}).get("wall_err_mean_m") for r in grp]),
        "rejected_r2r3_flips": _stat_bundle([(r.get("report_stats") or {}).get("rejected_r2r3_flips") for r in grp]),
        "suppressed_splits": _stat_bundle([(r.get("report_stats") or {}).get("suppressed_splits") for r in grp]),
    }
