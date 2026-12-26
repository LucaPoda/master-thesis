"""Didactic thesis-chapter figures for Semantic States v3.0 in the IDRA/Palopoli visual language.

Generates five publication-ready PNG figures directly from the live v3 models:
  1. fig1_cone_and_relations.png     — REP-103 truncated FOV cone, egocentric relations, R1–R3 rules
  2. fig2_slices_and_fibre.png       — Real 2obj SE(2) slices (30° and 110°) + S¹ fibre wheel
  3. fig3_state_graph_and_walls.png  — Complete 2obj Palopoli state graph + soft-min/soft-max cell walls
  4. fig4_gradient_and_transition.png — Real CLF-CBF transition: centre ∇Φ_u, gate ∇Φ_{u→v}, Φ(t) & d_min(t)
  5. fig5_occlusion_3d_paradox.png   — Real Panda3D v3_room_2obj.yaml AABB shadow & σ_ab=0 paradox graph
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml

from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import load_v3_config
from v3.controllers import CLFCBFCellController
from v3.gt_graph import build_reachable_gt_graph
from v3.scenarios import generate_2d_scenario
from v3.se2_cells import SE2CellModel
from v3.sensors.oracle import OracleQualitativeSensor, segment_intersects_aabb_3d
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Pose2D,
    View,
    wrap_angle,
)
from v3.web.geometry_inspector import (
    compute_all_walls_overlay,
    compute_gradient_field,
    compute_theta_slice_partition,
)


def _rgb01(rgb: list[int] | tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _state_color_rgb(nid: int, level: int, palette_cfg: Mapping[str, Any], vivid: bool = False) -> tuple[float, float, float]:
    if level == 0:
        em = palette_cfg.get("empty_color", {})
        arr = em.get("vivid" if vivid else "soft", [226, 232, 240])
        return _rgb01(arr)
    pal = palette_cfg.get("state_palette", [])
    if not pal:
        return (0.65, 0.79, 0.94)
    entry = pal[abs(int(nid) - 1) % len(pal)]
    arr = entry.get("vivid" if vivid else "soft", [165, 203, 240])
    return _rgb01(arr)


def _draw_robot(ax: plt.Axes, x: float, y: float, theta: float, radius: float = 0.28, color: str = "#1e293b") -> None:
    circ = patches.Circle((x, y), radius, facecolor="#e2e8f0", edgecolor=color, linewidth=1.6, zorder=12)
    ax.add_patch(circ)
    dx = radius * 1.45 * math.cos(theta)
    dy = radius * 1.45 * math.sin(theta)
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color="#C8102E", lw=2.0, mutation_scale=11),
        zorder=13,
    )


def _draw_cone(
    ax: plt.Axes,
    x: float,
    y: float,
    theta: float,
    r_min: float,
    r_max: float,
    alpha: float,
    color: str = "#2E66B2",
    fill_alpha: float = 0.14,
) -> None:
    ang = np.linspace(theta - alpha, theta + alpha, 80)
    xo = x + r_max * np.cos(ang)
    yo = y + r_max * np.sin(ang)
    xi = x + r_min * np.cos(ang[::-1])
    yi = y + r_min * np.sin(ang[::-1])
    px = np.concatenate([xo, xi])
    py = np.concatenate([yo, yi])
    ax.fill(px, py, facecolor=color, alpha=fill_alpha, edgecolor=color, linewidth=1.4, zorder=3)


def _relation_short_it(view: View) -> str:
    if not view.relations:
        return "nessuna"
    parts: list[str] = []
    for r in sorted(view.relations, key=lambda rr: (rr.kind, rr.a, rr.b)):
        sa, sb = r.a.replace("OBJ_", ""), r.b.replace("OBJ_", "")
        parts.append(f"{sa}<L {sb}" if r.kind == LEFT_OF else f"{sa}<F {sb}")
    return ", ".join(parts)


# ------------------------------------------------------------------ Fig 1: Cone, Relations & R1-R3


def _fig1_cone_and_relations(out_path: Path, theme: dict[str, str], dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))
    c_blue, c_red, c_blk = theme["blue"], theme["red"], theme["black"]

    # Panel A: Truncated FOV cone (ROS REP-103)
    ax = axes[0]
    r_min, r_max, alpha = 1.0, 4.2, math.radians(45.0)
    rx, ry, th = -0.3, -1.5, math.radians(65.0)
    _draw_cone(ax, rx, ry, th, r_min, r_max, alpha, color=c_blue, fill_alpha=0.16)
    _draw_robot(ax, rx, ry, th, radius=0.26)
    # Body axes hint
    ax.annotate("", xy=(rx + 1.05 * math.cos(th), ry + 1.05 * math.sin(th)), xytext=(rx, ry),
                arrowprops=dict(arrowstyle="->", color=c_blk, lw=1.0, ls="--"), zorder=11)
    ax.text(rx + 1.15 * math.cos(th) - 0.1, ry + 1.15 * math.sin(th) + 0.08, "+X_r", fontsize=8, fontweight="bold")
    th_y = th + math.pi / 2.0
    ax.annotate("", xy=(rx + 0.85 * math.cos(th_y), ry + 0.85 * math.sin(th_y)), xytext=(rx, ry),
                arrowprops=dict(arrowstyle="->", color=c_blk, lw=1.0, ls="--"), zorder=11)
    ax.text(rx + 0.95 * math.cos(th_y) - 0.35, ry + 0.95 * math.sin(th_y), "+Y_r", fontsize=8, fontweight="bold")

    objs_demo = [
        ("A", -0.2, 1.35, True, "visibile", 0.0, -0.43),
        ("B", 1.55, 0.85, True, "visibile", 0.0, -0.43),
        ("I", 0.12, -0.82, False, "< r_min", 0.56, 0.0),
        ("G", 1.75, 2.75, False, "> r_max", 0.0, -0.43),
        ("H", -2.15, 0.55, False, "|φ| > α", 0.0, -0.43),
    ]
    for name, ox, oy, vis, note, ldx, ldy in objs_demo:
        fc = "#fee2e2" if vis else "#f1f5f9"
        ec = c_red if vis else "#64748b"
        ax.add_patch(patches.Circle((ox, oy), 0.23, facecolor=fc, edgecolor=ec, lw=1.9, zorder=10))
        ax.text(ox, oy, name, ha="center", va="center", fontsize=9.5, fontweight="bold", color=c_blk, zorder=11)
        va_lbl = "center" if ldy == 0.0 else "top"
        ax.text(ox + ldx, oy + ldy, note, ha="center", va=va_lbl, fontsize=7.5, color=ec, fontweight="bold" if vis else "normal", zorder=12)

    ax.text(
        0.03,
        0.04,
        "z(x) = ( {A, B},  {A a sin. di B, B davanti ad A} )",
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor=c_blue, lw=1.0),
    )
    ax.set_xlim(-3.0, 3.2)
    ax.set_ylim(-2.4, 3.5)
    ax.set_aspect("equal")
    ax.set_title("A. Cono di visione troncato (REP-103)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    # Panel B: Two egocentric relation walls (2obj real geometry)
    ax = axes[1]
    pa = np.array([-0.9, 0.3])
    pb = np.array([0.9, 0.9])
    u = (pb - pa) / np.linalg.norm(pb - pa)
    n_perp = np.array([-u[1], u[0]])
    mid = 0.5 * (pa + pb)
    t_vals = np.array([-6.0, 6.0])
    line_l = mid[:, None] + u[:, None] * t_vals[None, :]
    line_f = mid[:, None] + n_perp[:, None] * t_vals[None, :]
    ax.plot(line_l[0], line_l[1], color=c_red, lw=2.0, label="Retta AB: Sin/Des (h_L = 0)")
    ax.plot(line_f[0], line_f[1], color=c_red, lw=1.8, ls="--", label="Mediana: Dav/Die (h_F = 0)")
    for lbl, p in (("A", pa), ("B", pb)):
        ax.add_patch(patches.Circle((p[0], p[1]), 0.25, facecolor="#ffffff", edgecolor=c_blk, lw=2.0, zorder=10))
        ax.text(p[0], p[1], lbl, ha="center", va="center", fontsize=10, fontweight="bold", zorder=11)

    quads = [
        (-1.45, 2.05, "B a sin. di A\nA davanti a B\n(σ=+1, τ=+1)"),
        (1.45, 2.05, "B a sin. di A\nB davanti ad A\n(σ=+1, τ=−1)"),
        (-1.45, -1.25, "A a sin. di B\nA davanti a B\n(σ=−1, τ=+1)"),
        (1.45, -1.25, "A a sin. di B\nB davanti ad A\n(σ=−1, τ=−1)"),
    ]
    for qx, qy, txt in quads:
        ax.text(
            qx,
            qy,
            txt,
            ha="center",
            va="center",
            fontsize=7.6,
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff7f7", edgecolor="#f5c2c7", lw=0.9),
        )
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-2.4, 3.2)
    ax.set_aspect("equal")
    ax.set_title("B. Le due relazioni egocentriche (A, B)")
    ax.set_xlabel("x [m]")
    ax.legend(fontsize=7.4, loc="lower center", ncol=1, framealpha=0.95)

    # Panel C: Viewpoint Rules R1, R2, R3 schematic
    ax = axes[2]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("C. Regole di transizione R1, R2, R3")
    cards = [
        (
            7.0,
            c_blue,
            "#eff6ff",
            "R1 — Rotazione sul posto (fibra S¹)",
            "Solo gli oggetti entrano/escono dal cono.\nLe relazioni tra oggetti che restano visibili\nNON cambiano mai.\n(Archi neri nel grafo degli stati)",
        ),
        (
            3.9,
            c_red,
            "#fef2f2",
            "R2 — Attraversamento retta AB (h_L = 0)",
            "Solo per traslazione mentre A e B sono visibili.\nSi inverte soltanto Sinistra/Destra (σ_AB).\nDavanti/Dietro resta invariato.\n(Archi rossi continui)",
        ),
        (
            0.8,
            c_red,
            "#fff7ed",
            "R3 — Attraversamento mediana (h_F = 0)",
            "Solo per traslazione mentre A e B sono visibili.\nSi inverte soltanto Davanti/Dietro (τ_AB).\nSinistra/Destra resta invariato.\n(Archi rossi tratteggiati)",
        ),
    ]
    for y0, ec, fc, head, body in cards:
        box = patches.FancyBboxPatch(
            (0.3, y0),
            9.4,
            2.35,
            boxstyle="round,pad=0.2,rounding_size=0.35",
            facecolor=fc,
            edgecolor=ec,
            lw=1.7,
        )
        ax.add_patch(box)
        ax.text(0.65, y0 + 1.88, head, fontsize=8.8, fontweight="bold", color=ec, va="center")
        ax.text(0.65, y0 + 0.90, body, fontsize=7.9, color="#1e293b", va="center", linespacing=1.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 2: SE(2) Slices & S¹ Fibre


def _render_partition_ax(
    ax: plt.Axes,
    part: dict[str, Any],
    objects: Mapping[str, tuple[float, float]],
    sc: ConeSensorConfig,
    palette_cfg: Mapping[str, Any],
    theme: dict[str, str],
    title: str,
    show_ylabel: bool = True,
) -> dict[int, tuple[float, float]]:
    nx, ny = int(part["nx"]), int(part["ny"])
    b = part["bounds"]
    extent = [b["min_x"], b["max_x"], b["min_y"], b["max_y"]]
    raw = base64.b64decode(part["label_grid_b64"])
    grid = np.frombuffer(raw, dtype="<u2").reshape((ny, nx))

    img = np.ones((ny, nx, 3), dtype=np.float32) * 0.97
    states_info = {int(s["label_idx"]): s for s in part["states"]}
    centroids: dict[int, tuple[float, float]] = {}

    for gid, s in states_info.items():
        mask = grid == gid
        if not np.any(mask):
            continue
        nid = int(s["id"])
        lvl = int(s.get("level", len(s.get("visible", ()))))
        col = _state_color_rgb(nid, lvl, palette_cfg, vivid=(lvl >= 2))
        img[mask] = col
        if np.count_nonzero(mask) > 85 and lvl >= 1 and s.get("centroid"):
            centroids[nid] = (float(s["centroid"][0]), float(s["centroid"][1]))

    # Crisp dark borders between states
    bnd = np.zeros((ny, nx), dtype=bool)
    bnd[1:, :] |= grid[1:, :] != grid[:-1, :]
    bnd[:, 1:] |= grid[:, 1:] != grid[:, :-1]
    img[bnd] = (0.18, 0.22, 0.28)

    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest", zorder=1)

    # Overlay analytic relation walls (subtle)
    walls = compute_all_walls_overlay(objects, sc, None, Pose2D(0.0, 0.0, math.radians(float(part["theta_deg"]))))
    for ln in walls.get("lines", ()):
        ls = "--" if ln.get("dashed") else "-"
        ax.plot([ln["p1"][0], ln["p2"][0]], [ln["p1"][1], ln["p2"][1]], color=theme["red"], lw=1.0, ls=ls, alpha=0.65, zorder=3)

    # Objects
    for oid, (ox, oy) in sorted(objects.items()):
        lbl = oid.replace("OBJ_", "")
        ax.add_patch(patches.Circle((ox, oy), 0.26, facecolor="#ffffff", edgecolor=theme["black"], lw=1.8, zorder=8))
        ax.text(ox, oy, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=9)

    # Circular state badges
    for gid, s in states_info.items():
        nid = int(s["id"])
        if nid not in centroids:
            continue
        cx, cy = centroids[nid]
        ax.text(
            cx,
            cy,
            s["letter"],
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="circle,pad=0.22", facecolor="#ffffff", edgecolor="#334155", lw=1.1, alpha=0.92),
            zorder=10,
        )

    ax.set_xlim(b["min_x"], b["max_x"])
    ax.set_ylim(b["min_y"], b["max_y"])
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    if show_ylabel:
        ax.set_ylabel("y [m]")
    return centroids


def _fig2_slices_and_fibre(out_path: Path, theme: dict[str, str], palette_cfg: Mapping[str, Any], dpi: int) -> None:
    sc_data = generate_2d_scenario(n_objects=2, layout="default", seed=0)
    objs = sc_data["world"]
    sc = sc_data["sensor_config"]
    obs = sc_data["obstacles"]
    bounds = sc_data["room_bounds"]
    gt = build_reachable_gt_graph(
        objs, sc, sc_data["start_pose"],
        bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
        obstacles=obs, robot_radius=0.30, method="exact",
    )

    p30 = compute_theta_slice_partition(gt.graph, objs, sc, obs, bounds, theta_deg=30.0, nx=240, ny=240, robot_radius=0.30)
    p110 = compute_theta_slice_partition(gt.graph, objs, sc, obs, bounds, theta_deg=110.0, nx=240, ny=240, robot_radius=0.30)

    fig = plt.figure(figsize=(14.4, 4.7))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3, projection="polar")

    _render_partition_ax(ax1, p30, objs, sc, palette_cfg, theme, "A. Sezione a θ₁ = 30° (slice fissa)")
    _render_partition_ax(ax2, p110, objs, sc, palette_cfg, theme, "B. Sezione a θ₂ = 110° (volume twisted)", show_ylabel=False)

    # Mark sample pose q* on both slices
    q_star = (0.0, -1.6)
    for ax in (ax1, ax2):
        ax.plot(q_star[0], q_star[1], marker="*", markersize=11, color="#C8102E", markeredgecolor="white", zorder=12)
        ax.text(q_star[0] + 0.25, q_star[1] - 0.15, "q*", fontsize=9, fontweight="bold", color="#C8102E",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8), zorder=12)

    # Panel C: S^1 Fibre wheel at q*
    env = Sim2DEnv(objs, sc, sc_data["start_pose"], obstacles=obs, room_bounds=bounds)
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)
    v2n = {gt.graph.view_of(nid): int(nid) for nid in gt.graph.node_ids()}
    n_ang = 360
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    dth = 2.0 * math.pi / n_ang
    nids_ring: list[int] = []
    for th in thetas:
        env.set_pose(Pose2D(q_star[0], q_star[1], float(th)))
        v = sensor.observe(env)
        nids_ring.append(v2n.get(v, 0))

    for i, nid in enumerate(nids_ring):
        lvl = len(gt.graph.view_of(nid).visible)
        col = _state_color_rgb(nid, lvl, palette_cfg, vivid=(lvl >= 2))
        ax3.bar(thetas[i], 0.34, width=dth * 1.04, bottom=0.62, color=col, edgecolor="none", linewidth=0)

    # Outer arcs showing visibility of A and B (2*alpha wide)
    for oid, col, r_arc in (("A", theme["blue"], 1.03), ("B", theme["red"], 1.12)):
        ox, oy = objs[oid]
        phi = math.atan2(oy - q_star[1], ox - q_star[0])
        arc_t = np.linspace(phi - sc.alpha, phi + sc.alpha, 60)
        ax3.plot(arc_t, np.full_like(arc_t, r_arc), color=col, lw=4.0, solid_capstyle="round", label=f"Arco vis. {oid} (2α)")

    # Label contiguous state runs on ring
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, n_ang + 1):
        if i == n_ang or nids_ring[i] != nids_ring[start]:
            runs.append((nids_ring[start], start, i - 1))
            start = i
    for nid, i0, i1 in runs:
        if (i1 - i0) < 12:
            continue
        mid_a = thetas[(i0 + i1) // 2]
        ltr = gt.graph.node_letter(nid)
        ax3.text(mid_a, 0.79, ltr, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    ax3.set_ylim(0, 1.24)
    ax3.set_yticks([])
    ax3.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax3.set_xticklabels(["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"], fontsize=8)
    ax3.set_title("C. Fibra S¹ a q* = (0.0, −1.6) m", pad=14)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, framealpha=0.95)
    ax3.text(0, 0, "q*\nfisso", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 3: State Graph & Smooth Cell Walls


def _fig3_state_graph_and_walls(out_path: Path, theme: dict[str, str], palette_cfg: Mapping[str, Any], dpi: int) -> None:
    sc_data = generate_2d_scenario(n_objects=2, layout="default", seed=0)
    objs = sc_data["world"]
    sc = sc_data["sensor_config"]
    obs = sc_data["obstacles"]
    bounds = sc_data["room_bounds"]
    gt = build_reachable_gt_graph(
        objs, sc, sc_data["start_pose"],
        bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
        obstacles=obs, robot_radius=0.30, method="exact",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # Panel A: Complete 2obj State Graph in Palopoli layout
    ax = axes[0]
    g = gt.graph
    nids = g.node_ids()
    lvl0 = [n for n in nids if len(g.view_of(n).visible) == 0]
    lvl1 = sorted([n for n in nids if len(g.view_of(n).visible) == 1])
    lvl2 = [n for n in nids if len(g.view_of(n).visible) == 2]

    # Order lvl2 around the 4-cycle so R2 edges are horizontal and R3 edges vertical
    def _sig_tau(n: int) -> tuple[int, int]:
        v = g.view_of(n)
        s = -1 if v.has_relation(LEFT_OF, "A", "B") else 1
        t = 1 if v.has_relation(IN_FRONT_OF, "A", "B") else -1
        return (s, t)

    pos: dict[int, tuple[float, float]] = {}
    for n in lvl0:
        pos[n] = (0.0, 0.0)
    if len(lvl1) == 2:
        pos[lvl1[0]] = (-1.65, 1.35)
        pos[lvl1[1]] = (1.65, 1.35)
    quad_pos = {(-1, 1): (-0.95, 2.55), (1, 1): (0.95, 2.55), (-1, -1): (-0.95, 3.85), (1, -1): (0.95, 3.85)}
    for n in lvl2:
        pos[n] = quad_pos.get(_sig_tau(n), (0.0, 3.0))

    # Draw edges first
    for u, v, info in g.iter_edges():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        if info.category == "relation":
            wkinds = {w.kind for w in info.walls}
            ls = "-" if LEFT_OF in wkinds else "--"
            lbl = "R2 (Sin/Des)" if LEFT_OF in wkinds else "R3 (Dav/Die)"
            ax.plot([x1, x2], [y1, y2], color=theme["red"], lw=2.3, ls=ls, zorder=2)
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            ox, oy = (0.0, 0.16) if LEFT_OF in wkinds else (0.38, 0.0)
            ax.text(mx + ox, my + oy, lbl, ha="center", va="center", fontsize=7.0, color=theme["red"], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88), zorder=4)
        else:
            ax.plot([x1, x2], [y1, y2], color=theme["black"], lw=1.3, alpha=0.72, zorder=1)

    for n in nids:
        px, py = pos[n]
        v = g.view_of(n)
        lvl = len(v.visible)
        col = _state_color_rgb(n, lvl, palette_cfg, vivid=(lvl >= 2))
        ax.add_patch(patches.Circle((px, py), 0.28, facecolor=col, edgecolor=theme["black"], lw=1.6, zorder=5))
        ax.text(px, py, g.node_letter(n), ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a", zorder=6)
        if lvl == 0:
            sub = "∅ (nulla)"
        elif lvl == 1:
            sub = "{" + next(iter(v.visible)) + "}"
        else:
            sub = _relation_short_it(v)
        dy_sub = -0.45 if lvl <= 1 else (0.43 if _sig_tau(n)[1] == -1 else -0.48)
        ax.text(
            px, py + dy_sub, sub, ha="center", va="center", fontsize=7.0, color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=6,
        )

    ax.plot([], [], color=theme["black"], lw=1.4, label="Arco visibilità (nero)")
    ax.plot([], [], color=theme["red"], lw=2.2, label="R2 Sin/Des (rosso)")
    ax.plot([], [], color=theme["red"], lw=2.0, ls="--", label="R3 Dav/Die (rosso trat.)")
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-0.75, 4.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A. Grafo degli stati completo (2 oggetti: 7 nodi, 14 archi)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=7.3, framealpha=0.95)

    # Panel B: Smooth walls of state {A} with B excluded (soft-min Φ_β and soft-max e_B)
    ax = axes[1]
    cm = SE2CellModel(sc, beta=8.0, beta_excl=14.0)
    th_rad = math.radians(110.0)
    xs = np.linspace(-3.8, 3.6, 170)
    ys = np.linspace(-4.2, 2.6, 170)
    X, Y = np.meshgrid(xs, ys)
    hard_a = np.zeros_like(X)
    hard_excl_b = np.zeros_like(X)
    e_soft_b = np.zeros_like(X)
    phi_3 = np.zeros_like(X)
    phi_10 = np.zeros_like(X)
    phi_30 = np.zeros_like(X)

    pa = objs["A"]
    pb = objs["B"]
    shift4 = math.log(4.0)
    for iy in range(X.shape[0]):
        for ix in range(X.shape[1]):
            pose = Pose2D(float(X[iy, ix]), float(Y[iy, ix]), th_rad)
            ga = [vg[0] for _name, vg in cm.visibility_walls_with_grad(pa, pose)]
            gb = [vg[0] for _name, vg in cm.visibility_walls_with_grad(pb, pose)]
            ha = min(ga)
            hb = max(-val for val in gb)
            hard_a[iy, ix] = ha
            hard_excl_b[iy, ix] = hb
            # Soft-max shifted exclusion e_B
            vals_neg = [-val for val in gb]
            m_ex = max(vals_neg)
            eb = m_ex + (math.log(sum(math.exp(14.0 * (z - m_ex)) for z in vals_neg)) - shift4) / 14.0
            e_soft_b[iy, ix] = eb
            all_terms = ga + [eb]
            lo = min(all_terms)
            for arr, beta_v in ((phi_3, 3.0), (phi_10, 10.0), (phi_30, 30.0)):
                arr[iy, ix] = lo - math.log(sum(math.exp(-beta_v * (z - lo)) for z in all_terms)) / beta_v

    hard_cell = np.minimum(hard_a, hard_excl_b)
    ax.contourf(X, Y, hard_cell, levels=[0.0, 10.0], colors=["#dbeafe"], alpha=0.55, zorder=1)
    ax.contour(X, Y, hard_a, levels=[0.0], colors=[theme["blue"]], linewidths=1.3, linestyles="-", zorder=3)
    ax.contour(X, Y, hard_excl_b, levels=[0.0], colors=[theme["red"]], linewidths=1.2, linestyles="--", zorder=3)
    ax.contour(X, Y, e_soft_b, levels=[0.0], colors=[theme["red"]], linewidths=1.5, linestyles=":", zorder=4)
    ax.contour(X, Y, hard_cell, levels=[0.0], colors=[theme["black"]], linewidths=1.8, zorder=5)
    ax.contour(X, Y, phi_3, levels=[0.0], colors=["#93c5fd"], linewidths=1.4, zorder=6)
    ax.contour(X, Y, phi_10, levels=[0.0], colors=["#3b82f6"], linewidths=1.6, zorder=6)
    ax.contour(X, Y, phi_30, levels=[0.0], colors=["#1e3a8a"], linewidths=1.8, zorder=6)

    for lbl, (ox, oy) in sorted(objs.items()):
        ax.add_patch(patches.Circle((ox, oy), 0.23, facecolor="#ffffff", edgecolor=theme["black"], lw=1.8, zorder=10))
        ax.text(ox, oy, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=11)

    ax.plot([], [], color=theme["black"], lw=1.8, label="Bordo rigido min_k g_k = 0")
    ax.plot([], [], color=theme["red"], lw=1.4, ls=":", label="Esclusione soft-max e_B = 0")
    ax.plot([], [], color="#93c5fd", lw=1.6, label="Φ_β = 0 (β = 3)")
    ax.plot([], [], color="#3b82f6", lw=1.6, label="Φ_β = 0 (β = 10)")
    ax.plot([], [], color="#1e3a8a", lw=1.8, label="Φ_β = 0 (β = 30)")
    ax.set_xlim(-3.4, 3.2)
    ax.set_ylim(-4.0, 2.2)
    ax.set_aspect("equal")
    ax.set_title("B. Cella {A} (B escluso) a θ = 110°: soft-min Φ_β ed e_B")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 4: Real CLF-CBF Gradient & Transition


def _fig4_gradient_and_transition(out_path: Path, theme: dict[str, str], palette_cfg: Mapping[str, Any], dpi: int) -> None:
    sc_data = generate_2d_scenario(n_objects=2, layout="default", seed=0)
    objs = sc_data["world"]
    sc = sc_data["sensor_config"]
    obs = sc_data["obstacles"]
    bounds = sc_data["room_bounds"]
    gt = build_reachable_gt_graph(
        objs, sc, sc_data["start_pose"],
        bounds=(bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y),
        obstacles=obs, robot_radius=0.30, method="exact",
    )

    # Pick the clean adjacent {A,B} pair sharing the h_F=0 wall visible on the theta=110° slice
    th_deg = 110.0
    th_rad = math.radians(th_deg)
    env_probe = Sim2DEnv(objs, sc, sc_data["start_pose"], obstacles=obs, room_bounds=bounds)
    sensor_probe = OracleQualitativeSensor(env_probe, occlusion_3d=False)
    v2n = {gt.graph.view_of(n): n for n in gt.graph.node_ids()}

    # Find a relation edge (across h_F) whose src state actually contains a spacious pose at theta=110°
    edge_pair = None
    start_p = Pose2D(0.0, -1.6, th_rad)
    for u, v, info in gt.graph.iter_edges():
        if info.category != "relation" or not any(w.kind == IN_FRONT_OF for w in info.walls):
            continue
        # Test both directions; prefer the one with a clean pose on the left side of the median (x < 0.2)
        for uu, vv in ((u, v), (v, u)):
            zu_c = gt.graph.view_of(uu)
            for px_t, py_t in ((-0.15, -1.9), (0.35, -2.0), (1.35, -1.8), (-0.35, -2.3), (0.85, -2.2)):
                p_try = Pose2D(px_t, py_t, th_rad)
                env_probe.set_pose(p_try)
                if sensor_probe.observe(env_probe) == zu_c:
                    edge_pair = (uu, vv, tuple(sorted(info.walls)))
                    start_p = p_try
                    break
            if edge_pair is not None:
                break
        if edge_pair is not None:
            break

    if edge_pair is None:
        u0, v0, info0 = next(gt.graph.iter_edges())
        edge_pair = (u0, v0, tuple(sorted(info0.walls)))
    u_nid, v_nid, e_walls = edge_pair
    zu, zv = gt.graph.view_of(u_nid), gt.graph.view_of(v_nid)

    # Run real CLF-CBF holonomic transition
    env = Sim2DEnv(objs, sc, start_p, kinematics="holonomic", obstacles=obs, room_bounds=bounds)
    sensor = OracleQualitativeSensor(env, occlusion_3d=False)
    cm = SE2CellModel(sc)
    ctrl = CLFCBFCellController(cm, kinematics="holonomic", robot_radius=0.30, safety_margin=0.12)
    ctrl.reset_edge(zu, zv, e_walls, start_p, env)

    xs_tr, ys_tr, ph_tr, pot_tr, clr_tr = [start_p.x], [start_p.y], [ctrl.last_phase], [], []
    event_step = None
    dt = 0.05
    for step_i in range(1, 500):
        pose = env.get_pose()
        cmd = ctrl.compute_velocity(pose, zu, zv, e_walls, env, dt)
        pot_tr.append(float(ctrl.last_potential))
        clr_tr.append(float(ctrl.last_min_clearance))
        env.step_velocity(cmd, dt)
        p_new = env.get_pose()
        xs_tr.append(p_new.x)
        ys_tr.append(p_new.y)
        ph_tr.append(str(ctrl.last_phase))
        if sensor.observe(env) == zv:
            event_step = step_i
            break

    # Compute gradient fields (centre and open_gate)
    g_centre = compute_gradient_field(env, zu, zv, e_walls, start_p, theta_deg=th_deg, stage="centre", grid_n=23, robot_radius=0.30)
    g_gate = compute_gradient_field(env, zu, zv, e_walls, start_p, theta_deg=th_deg, stage="open_gate", grid_n=23, robot_radius=0.30)
    part = compute_theta_slice_partition(gt.graph, objs, sc, obs, bounds, theta_deg=th_deg, nx=320, ny=320, robot_radius=0.30)

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    u_ltr, v_ltr = gt.graph.node_letter(u_nid), gt.graph.node_letter(v_nid)

    # Exact relation line h_F=0 (the gate) for crisp red highlight
    pa_g, pb_g = np.array(objs["A"]), np.array(objs["B"])
    ug = (pb_g - pa_g) / np.linalg.norm(pb_g - pa_g)
    ng = np.array([-ug[1], ug[0]])
    mg = 0.5 * (pa_g + pb_g)
    gate_pts = mg[:, None] + ng[:, None] * np.array([-5.5, 5.5])[None, :]

    def _draw_uv_base(ax: plt.Axes, gf: dict[str, Any], title: str, show_gate: bool = False) -> None:
        nx, ny = int(part["nx"]), int(part["ny"])
        b = part["bounds"]
        raw = base64.b64decode(part["label_grid_b64"])
        grid = np.frombuffer(raw, dtype="<u2").reshape((ny, nx))
        img = np.ones((ny, nx, 3), dtype=np.float32) * 0.97
        for s in part["states"]:
            nid = int(s["id"])
            gid = int(s["label_idx"])
            lvl = int(s.get("level", 1))
            if nid == u_nid:
                img[grid == gid] = _state_color_rgb(nid, 2, palette_cfg, vivid=False)
            elif nid == v_nid:
                img[grid == gid] = _state_color_rgb(nid, 2, palette_cfg, vivid=True)
            elif lvl >= 1:
                c_bg = _state_color_rgb(nid, lvl, palette_cfg, vivid=False)
                img[grid == gid] = (0.72 + 0.28 * c_bg[0], 0.72 + 0.28 * c_bg[1], 0.72 + 0.28 * c_bg[2])
        ax.imshow(img, origin="lower", extent=[b["min_x"], b["max_x"], b["min_y"], b["max_y"]], interpolation="bilinear", zorder=1)
        # Crisp thin contour borders instead of thick pixelated grid steps
        xs_g = np.linspace(b["min_x"], b["max_x"], nx)
        ys_g = np.linspace(b["min_y"], b["max_y"], ny)
        Xg, Yg = np.meshgrid(xs_g, ys_g)
        ax.contour(Xg, Yg, grid.astype(float), levels=np.arange(0.5, grid.max() + 0.5, 1.0), colors=["#475569"], linewidths=0.75, alpha=0.65, zorder=2)

        if show_gate:
            ax.plot(gate_pts[0], gate_pts[1], color=theme["red"], lw=2.2, ls="--", zorder=3, label="Porta h_F = 0 (R3)")

        # Quiver arrows (normalized unit vectors for clean visual direction)
        ax_x, ax_y, au, av = [], [], [], []
        for ar in gf.get("arrows", ()):
            gx, gy = float(ar["gx"]), float(ar["gy"])
            gn = math.hypot(gx, gy)
            if gn < 1e-6:
                continue
            ax_x.append(ar["x"])
            ax_y.append(ar["y"])
            au.append(gx / gn)
            av.append(gy / gn)
        if ax_x:
            ax.quiver(ax_x, ax_y, au, av, color="#0f172a", alpha=0.52, scale=21, width=0.004, zorder=4)

        for oid, (ox, oy) in sorted(objs.items()):
            ax.add_patch(patches.Circle((ox, oy), 0.25, facecolor="#ffffff", edgecolor=theme["black"], lw=1.7, zorder=8))
            ax.text(ox, oy, oid, ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=9)

        # Label centroids of u and v
        for s in part["states"]:
            if int(s["id"]) in (u_nid, v_nid) and s.get("centroid"):
                cx, cy = float(s["centroid"][0]), float(s["centroid"][1])
                ax.text(
                    cx, cy - 0.55 if int(s["id"]) == u_nid else cy,
                    s["letter"], ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="circle,pad=0.22", facecolor="#ffffff", edgecolor="#334155", lw=1.2, alpha=0.92),
                    zorder=9,
                )

        ax.set_xlim(-2.4, 3.6)
        ax.set_ylim(-3.8, 1.8)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x [m]")

    _draw_uv_base(axes[0], g_centre, f"A. Fase 1: Centra cella {u_ltr} (∇Φ_u)", show_gate=False)
    axes[0].set_ylabel("y [m]")
    axes[0].plot(xs_tr[0], ys_tr[0], "o", color="#475569", markersize=7, zorder=10, label="Start")
    axes[0].legend(fontsize=7.6, loc="upper left", framealpha=0.94)

    _draw_uv_base(axes[1], g_gate, f"B. Fase 2: Apri porta {u_ltr} → {v_ltr} (CLF-CBF)", show_gate=True)
    # Split trajectory into align (grey) and cross (red)
    for k in range(len(xs_tr) - 1):
        col = theme["red"] if ph_tr[k] == "cross" else "#475569"
        axes[1].plot(xs_tr[k : k + 2], ys_tr[k : k + 2], color=col, lw=2.5, zorder=10)
    axes[1].plot(xs_tr[0], ys_tr[0], "o", color="#475569", markersize=7, zorder=11, label="Start")
    axes[1].plot(xs_tr[-1], ys_tr[-1], "*", color=theme["red"], markersize=13, markeredgecolor="white", zorder=12,
                 label=f"Ingresso in {v_ltr}")
    axes[1].legend(fontsize=7.4, loc="upper left", framealpha=0.94)

    # Panel C: Φ(t) and min obstacle clearance d_min(t)
    axc = axes[2]
    t_steps = np.arange(1, len(pot_tr) + 1)
    for k in range(len(pot_tr) - 1):
        col = theme["red"] if ph_tr[k] == "cross" else "#475569"
        axc.plot(t_steps[k : k + 2], pot_tr[k : k + 2], color=col, lw=2.1)
    axc.plot([], [], color="#475569", lw=2.1, label="Φ(t): Centra (align)")
    axc.plot([], [], color=theme["red"], lw=2.1, label="Φ(t): Apri porta (cross)")
    if event_step is not None:
        axc.axvline(event_step, color=theme["blue"], ls="--", lw=1.6, label=f"Evento {u_ltr}→{v_ltr} (step {event_step})")
    axc.set_xlabel("Step di controllo (Δt = 0.05 s)")
    axc.set_ylabel("Potenziale Φ(t)", color=theme["black"])
    axc2 = axc.twinx()
    axc2.plot(t_steps, clr_tr, color=theme["teal"], lw=1.7, ls="-.", label="d_min ostacoli [m]")
    axc2.axhline(0.0, color="#dc2626", ls=":", lw=1.0)
    axc2.set_ylabel("Clearance minima [m]", color=theme["teal"])
    axc.set_title("C. Potenziale Φ(t) e sicurezza CBF")
    l1, lb1 = axc.get_legend_handles_labels()
    l2, lb2 = axc2.get_legend_handles_labels()
    axc.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="lower right", bbox_to_anchor=(0.99, 0.09), framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 5: 3D Occlusion Paradox


def _fig5_occlusion_3d_paradox(out_path: Path, theme: dict[str, str], dpi: int) -> None:
    cfg = load_v3_config()
    map_path = cfg.root_dir / "config" / "v3_room_2obj.yaml"
    raw = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    objs_raw = raw.get("objects", {})
    cam_z = float(raw.get("agent_start_pos", [7.0, 4.6, 0.9])[2])

    aabbs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    centers: dict[str, tuple[float, float]] = {}
    for oid in ("OBJ_A", "OBJ_B"):
        c = objs_raw[oid]["center"]
        e = objs_raw[oid]["extensions"]
        mn = (float(c[0] - e[0]), float(c[1] - e[1]), float(c[2] - e[2]))
        mx = (float(c[0] + e[0]), float(c[1] + e[1]), float(c[2] + e[2]))
        aabbs[oid] = (mn, mx)
        centers[oid] = (float(c[0]), float(c[1]))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: Shadow cast by A obscuring B (and B obscuring A) computed via segment_intersects_aabb_3d
    ax = axes[0]
    pa = centers["OBJ_A"]
    pb = centers["OBJ_B"]
    xs = np.linspace(3.0, 11.0, 150)
    ys = np.linspace(4.5, 9.5, 110)
    X, Y = np.meshgrid(xs, ys)
    occ_b_by_a = np.zeros_like(X, dtype=bool)
    occ_a_by_b = np.zeros_like(X, dtype=bool)
    zb = 0.5 * (aabbs["OBJ_B"][0][2] + aabbs["OBJ_B"][1][2])
    za = 0.5 * (aabbs["OBJ_A"][0][2] + aabbs["OBJ_A"][1][2])
    for iy in range(X.shape[0]):
        for ix in range(X.shape[1]):
            p0 = (float(X[iy, ix]), float(Y[iy, ix]), cam_z)
            if segment_intersects_aabb_3d(p0, (pb[0], pb[1], zb), aabbs["OBJ_A"][0], aabbs["OBJ_A"][1]):
                occ_b_by_a[iy, ix] = True
            if segment_intersects_aabb_3d(p0, (pa[0], pa[1], za), aabbs["OBJ_B"][0], aabbs["OBJ_B"][1]):
                occ_a_by_b[iy, ix] = True

    ax.contourf(X, Y, occ_b_by_a.astype(float), levels=[0.5, 1.5], colors=["#cbd5e1"], alpha=0.80, zorder=2)
    ax.contourf(X, Y, occ_a_by_b.astype(float), levels=[0.5, 1.5], colors=["#e2e8f0"], alpha=0.80, zorder=2)

    u = np.array([pb[0] - pa[0], pb[1] - pa[1]])
    u = u / np.linalg.norm(u)
    mid = 0.5 * np.array([pa[0] + pb[0], pa[1] + pb[1]])
    t_vals = np.array([-5.0, 5.0])
    ln = mid[:, None] + u[:, None] * t_vals[None, :]
    ax.plot(ln[0], ln[1], color=theme["red"], lw=1.6, ls="--", label="Retta collinearità h_L(A,B) = 0", zorder=4)

    for oid, short, col in (("OBJ_A", "A", theme["red"]), ("OBJ_B", "B", theme["blue"])):
        mn, mx = aabbs[oid]
        rect = patches.Rectangle((mn[0], mn[1]), mx[0] - mn[0], mx[1] - mn[1], facecolor=col, alpha=0.28, edgecolor=col, lw=2.0, zorder=6)
        ax.add_patch(rect)
        ax.text(centers[oid][0], centers[oid][1], short, ha="center", va="center", fontsize=10, fontweight="bold", zorder=7)

    # 3 poses crossing line AB behind A
    pts_cross = [(3.95, 6.72, "1: B a sin. di A"), (4.05, 6.02, "2: solo {A}\n(B occluso!)"), (4.25, 5.25, "3: A a sin. di B")]
    ax.plot([p[0] for p in pts_cross], [p[1] for p in pts_cross], color=theme["black"], lw=1.6, ls=":", zorder=8)
    for k, (px, py, note) in enumerate(pts_cross, start=1):
        fc = "#fef08a" if k == 2 else "#ffffff"
        ax.plot(px, py, "o", markersize=9, markerfacecolor=fc, markeredgecolor=theme["black"], lw=1.4, zorder=9)
        dy = 0.42 if k == 1 else (-0.48 if k == 3 else 0.46)
        ax.text(px + 0.05, py + dy, note, ha="center", va="center", fontsize=7.5, fontweight="bold" if k == 2 else "normal",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#94a3b8", lw=0.7, alpha=0.92), zorder=10)

    ax.set_xlim(3.0, 10.6)
    ax.set_ylim(4.6, 9.2)
    ax.set_aspect("equal")
    ax.set_title("A. Zona d'ombra 3D (config/v3_room_2obj.yaml)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.95)

    # Panel B: Topological graph comparison (ideal 2D vs 3D occlusion paradox)
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)
    ax.set_title("B. Impatto topologico: paradosso σ_AB = 0")

    # Left sub-graph: occlusion_3d=False
    ax.add_patch(patches.FancyBboxPatch((0.25, 0.5), 4.45, 5.4, boxstyle="round,pad=0.15,rounding_size=0.3",
                                        facecolor="#f8fafc", edgecolor=theme["blue"], lw=1.5))
    ax.text(2.47, 5.5, "occlusion_3d = False\n(parità cono 2D ideale)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=theme["blue"])
    ax.plot([1.2, 3.75], [3.2, 3.2], color=theme["red"], lw=2.8, zorder=3)
    ax.text(2.47, 3.55, "R2 diretto (σ_AB)", ha="center", va="center", fontsize=7.8, color=theme["red"], fontweight="bold")
    for px, py, lbl, sub in ((1.2, 3.2, "c", "B<L A"), (3.75, 3.2, "e", "A<L B")):
        ax.add_patch(patches.Circle((px, py), 0.45, facecolor="#dbeafe", edgecolor=theme["black"], lw=1.6, zorder=4))
        ax.text(px, py, lbl, ha="center", va="center", fontsize=10, fontweight="bold", zorder=5)
        ax.text(px, py - 0.72, sub, ha="center", va="center", fontsize=7.5)
    ax.text(2.47, 1.15, "Panda3D 2obj:\nEdge F1 = 1.000\nCop. Vol. SE(2) = 100%", ha="center", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor=theme["teal"], lw=1.0))

    # Right sub-graph: occlusion_3d=True
    ax.add_patch(patches.FancyBboxPatch((5.30, 0.5), 4.45, 5.4, boxstyle="round,pad=0.15,rounding_size=0.3",
                                        facecolor="#fff7f7", edgecolor=theme["red"], lw=1.5))
    ax.text(7.52, 5.5, "occlusion_3d = True\n(raycasting AABB 3D)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=theme["red"])
    ax.plot([6.25, 8.80], [3.7, 3.7], color="#cbd5e1", lw=1.8, ls=":", zorder=2)
    ax.text(7.52, 4.02, "✕ R2 scomparso", ha="center", va="center", fontsize=7.5, color="#991b1b")
    ax.plot([6.25, 7.52], [3.7, 2.35], color=theme["black"], lw=2.2, zorder=3)
    ax.plot([7.52, 8.80], [2.35, 3.7], color=theme["black"], lw=2.2, zorder=3)
    for px, py, lbl, fc in ((6.25, 3.7, "c", "#dbeafe"), (8.80, 3.7, "e", "#dbeafe"), (7.52, 2.35, "a", "#fee2e2")):
        ax.add_patch(patches.Circle((px, py), 0.42, facecolor=fc, edgecolor=theme["black"], lw=1.6, zorder=4))
        ax.text(px, py, lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", zorder=5)
    ax.text(7.52, 1.72, "stato ponte {A}", ha="center", va="center", fontsize=7.5, color="#991b1b", fontweight="bold")
    ax.text(7.52, 1.05, "Panda3D 2obj occ3d:\nEdge F1 = 0.828\nCop. Vol. SE(2) = 100%", ha="center", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor=theme["gold"], lw=1.0))

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Public entry point


def render_concepts_group(
    out_dir: Path,
    theme: dict[str, str],
    palette_cfg: Mapping[str, Any],
    dpi: int,
) -> tuple[list[str], str, dict[str, Any]]:
    """Render all 5 didactic thesis figures under figs/concepts_and_geometry/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = [
        ("fig1_cone_and_relations.png", lambda p: _fig1_cone_and_relations(p, theme, dpi)),
        ("fig2_slices_and_fibre.png", lambda p: _fig2_slices_and_fibre(p, theme, palette_cfg, dpi)),
        ("fig3_state_graph_and_walls.png", lambda p: _fig3_state_graph_and_walls(p, theme, palette_cfg, dpi)),
        ("fig4_gradient_and_transition.png", lambda p: _fig4_gradient_and_transition(p, theme, palette_cfg, dpi)),
        ("fig5_occlusion_3d_paradox.png", lambda p: _fig5_occlusion_3d_paradox(p, theme, dpi)),
    ]
    names: list[str] = []
    for fname, fn in figs:
        fn(out_dir / fname)
        names.append(fname)

    md = (
        "- *Sorgente*: generazione analitica/simulata riproducibile dai modelli live `src/v3/` "
        "(`SE2CellModel`, `compute_theta_slice_partition`, `CLFCBFCellController`, `segment_intersects_aabb_3d`).\n"
        "- Figure collegate inline nei Capitoli 2–5 di questo report:\n"
        + "\n".join(f"  - [`{n}`](figs/concepts_and_geometry/{n})" for n in names)
        + "\n"
    )
    meta = {
        "source_type": "analytical",
        "suite_id": None,
        "run_ids": [],
        "figures": names,
    }
    return names, md, meta
