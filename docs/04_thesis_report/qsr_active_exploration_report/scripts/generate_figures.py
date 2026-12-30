#!/usr/bin/env python3
"""Generate 18 atomic, publication-grade vector PDF + 300-DPI PNG figures
for the QSR-Guided Active Exploration technical report and Beamer slides.

Does NOT import or modify anything under src/, tests/, or config/.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from scipy.ndimage import label as cc_label
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge, Polygon as MplPolygon
from matplotlib.lines import Line2D

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Unified Academic Palette & Typography
# ---------------------------------------------------------------------------
NAVY = "#1B365D"      # left_of lines h^L, primary structure
TEAL = "#007A87"      # in_front_of bisectors h^F, secondary structure
CRIMSON = "#C8102E"   # active gate, impossible/blocked, alerts, R2/R3
EMERALD = "#16803C"   # inferred certain, navigable, safe
AMBER = "#D97706"     # hypothetical / ambiguous
STEEL = "#3B6FA0"     # confirmed states
SLATE = "#475569"     # neutral text / secondary axes
LGRAY = "#E2E8F0"     # unobservable interior / soft background
BG_LIGHT = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = OUT_DIR / f"{name}.pdf"
    png_path = OUT_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {name}.pdf & .png")


# ---------------------------------------------------------------------------
# Exact Geometric Helpers (matching 01_framework_and_algorithms.md)
# ---------------------------------------------------------------------------
def line_signed_dist(X: np.ndarray, Y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """h_{ab}^L(q) = ((p_b - p_a) x (q - p_a)) / ||p_b - p_a||."""
    d = p_b - p_a
    norm = np.hypot(d[0], d[1])
    return (d[0] * (Y - p_a[1]) - d[1] * (X - p_a[0])) / norm


def bisector_signed_dist(X: np.ndarray, Y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """h_{ab}^F(q) = (||q - p_b||^2 - ||q - p_a||^2) / (2 ||p_b - p_a||)."""
    d = p_b - p_a
    norm = np.hypot(d[0], d[1])
    da2 = (X - p_a[0]) ** 2 + (Y - p_a[1]) ** 2
    db2 = (X - p_b[0]) ** 2 + (Y - p_b[1]) ** 2
    return (db2 - da2) / (2.0 * norm)


def cone_walls_for_obj(X: np.ndarray, Y: np.ndarray, theta: float, p_i: np.ndarray,
                       r_min: float = 1.0, r_max: float = 4.2, alpha: float = np.pi / 4):
    """Signed distances [g_max, g_min, g_plus, g_minus] for object p_i at pose (X,Y,theta)."""
    dx = p_i[0] - X
    dy = p_i[1] - Y
    rho = np.hypot(dx, dy)
    c, s = np.cos(theta), np.sin(theta)
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    b = np.arctan2(by, bx)
    g_max = r_max - rho
    g_min = rho - r_min
    g_plus = rho * np.sin(alpha - b)
    g_minus = rho * np.sin(alpha + b)
    return g_max, g_min, g_plus, g_minus


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def draw_extended_line(ax, p_a, p_b, xlim, ylim, **kwargs):
    """Draw the infinite line through p_a and p_b clipped to axes box."""
    p_a = np.asarray(p_a, float)
    p_b = np.asarray(p_b, float)
    d = p_b - p_a
    t_vals = np.linspace(-50, 50, 2)
    xs = p_a[0] + t_vals * d[0]
    ys = p_a[1] + t_vals * d[1]
    ax.plot(xs, ys, clip_on=True, **kwargs)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def draw_bisector_line(ax, p_a, p_b, xlim, ylim, **kwargs):
    """Draw the infinite perpendicular bisector of segment p_a p_b."""
    p_a = np.asarray(p_a, float)
    p_b = np.asarray(p_b, float)
    mid = 0.5 * (p_a + p_b)
    d = p_b - p_a
    perp = np.array([-d[1], d[0]])
    t_vals = np.linspace(-50, 50, 2)
    ax.plot(mid[0] + t_vals * perp[0], mid[1] + t_vals * perp[1], clip_on=True, **kwargs)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def circumcenter(a, b, c) -> np.ndarray:
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    ux = ((a[0]**2 + a[1]**2) * (b[1] - c[1]) + (b[0]**2 + b[1]**2) * (c[1] - a[1]) + (c[0]**2 + c[1]**2) * (a[1] - b[1])) / d
    uy = ((a[0]**2 + a[1]**2) * (c[0] - b[0]) + (b[0]**2 + b[1]**2) * (a[0] - c[0]) + (c[0]**2 + c[1]**2) * (b[0] - a[0])) / d
    return np.array([ux, uy])


def label_box(ax, x, y, text, fc="white", ec=SLATE, color="#0F172A", fontsize=8.0,
              alpha=0.92, lw=0.7, fontweight="bold", zorder=6):
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color,
            fontweight=fontweight, zorder=zorder,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, edgecolor=ec,
                      alpha=alpha, linewidth=lw))


def compute_arrangement_code(X, Y, pts):
    """Return tuple arrays of sigma and tau signs for every pair (i < j)."""
    n = len(pts)
    code = np.zeros(X.shape, dtype=np.int64)
    bit = 0
    for i in range(n):
        for j in range(i + 1, n):
            sig = (line_signed_dist(X, Y, pts[i], pts[j]) > 0).astype(np.int64)
            tau = (bisector_signed_dist(X, Y, pts[i], pts[j]) > 0).astype(np.int64)
            code |= (sig << bit)
            bit += 1
            code |= (tau << bit)
            bit += 1
    return code


def is_outside_convex_hull_mask(X, Y, pts):
    """True where q is outside conv(pts)."""
    hull = ConvexHull(pts)
    inside = np.ones(X.shape, dtype=bool)
    for eq in hull.equations:
        # eq: a*x + b*y + c <= 0 inside hull
        inside &= (eq[0] * X + eq[1] * Y + eq[2] <= 0.0)
    return ~inside


def get_perm_left(q, pts, names):
    """Return left-to-right order (largest bearing to smallest relative to centroid)."""
    center = np.mean(pts, axis=0)
    fwd = center - q
    th = np.arctan2(fwd[1], fwd[0])
    angles = []
    for p, nm in zip(pts, names):
        d = p - q
        ang = wrap_angle(np.arctan2(d[1], d[0]) - th)
        angles.append((ang, nm))
    angles.sort(key=lambda t: -t[0])  # leftmost (+angle) first
    return "".join(nm for _, nm in angles)


def get_perm_front(q, pts, names):
    """Return near-to-far order (smallest Euclidean distance first)."""
    dists = [(np.hypot(p[0] - q[0], p[1] - q[1]), nm) for p, nm in zip(pts, names)]
    dists.sort(key=lambda t: t[0])
    return "".join(nm for _, nm in dists)


# ===========================================================================
# FIGURE 1: Truncated Sensor Cone & Single-Pair (A, B) Relations
# ===========================================================================
def fig01_sensor_cone_and_relations():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5))

    # --- Panel A: ROS REP-103 truncated cone ---
    r_min, r_max, alpha_deg = 1.0, 4.2, 45.0
    wedge_vis = Wedge((0, 0), r_max, -alpha_deg, alpha_deg, width=r_max - r_min,
                      facecolor="#D6EAF2", edgecolor=TEAL, linewidth=1.6, zorder=1)
    ax1.add_patch(wedge_vis)
    wedge_blind = Wedge((0, 0), r_min, -alpha_deg, alpha_deg,
                        facecolor="#FEE2E2", edgecolor=CRIMSON, linestyle="--",
                        linewidth=1.0, alpha=0.65, zorder=1)
    ax1.add_patch(wedge_blind)

    # Robot triangle at origin facing +X
    rob = MplPolygon([(-0.22, -0.18), (0.30, 0.0), (-0.22, 0.18)],
                     closed=True, facecolor=NAVY, edgecolor="white", lw=1.2, zorder=5)
    ax1.add_patch(rob)
    ax1.annotate("", xy=(1.35, 0), xytext=(0.30, 0),
                 arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4), zorder=4)
    ax1.text(1.42, 0.05, "+X (heading)", fontsize=8, color=NAVY, va="bottom")
    ax1.annotate("", xy=(0, 1.05), xytext=(0, 0.22),
                 arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.0), zorder=4)
    ax1.text(0.08, 1.05, "+Y (left)", fontsize=8, color=SLATE, va="center")

    # Radius & angle annotations
    ax1.text(0.56, -0.22, r"$r_{\min}$", fontsize=8.3, color=CRIMSON, ha="center")
    ax1.text(3.75, -2.55, r"$r_{\max} = 4.2\,\mathrm{m}$", fontsize=8.5, color=TEAL, ha="left")
    arc = patches.Arc((0, 0), 3.1, 3.1, theta1=0, theta2=alpha_deg, color=NAVY, lw=1.1)
    ax1.add_patch(arc)
    ax1.text(1.48, 0.44, r"$\alpha = 45^\circ$", fontsize=8.2, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.10", fc="#D6EAF2", ec="none", alpha=0.85))

    # Visible & rejected objects
    vis_pts = {"A": (2.55, 1.05), "B": (3.1, -0.65)}
    rej_pts = {"I": (0.62, 0.28), "G": (4.65, 1.1), "H": (1.55, 2.35)}
    for nm, (x, y) in vis_pts.items():
        ax1.scatter([x], [y], s=110, color=EMERALD, edgecolor="white", lw=1.3, zorder=6)
        ax1.text(x, y + 0.27, f"{nm} (vis.)", ha="center", fontsize=8.4, color=EMERALD, fontweight="bold")
    for nm, (x, y) in rej_pts.items():
        ax1.scatter([x], [y], s=95, color=CRIMSON, marker="X", edgecolor="white", lw=0.6, zorder=6)
    ax1.annotate("I (too close)", xy=(0.62, 0.22), xytext=(0.15, -1.35),
                 arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.1),
                 ha="center", fontsize=7.8, color=CRIMSON, fontweight="bold")
    ax1.text(4.65, 1.38, "G (too far)", ha="center", fontsize=7.8, color=CRIMSON)
    ax1.text(1.55, 2.63, "H (outside FOV)", ha="center", fontsize=7.8, color=CRIMSON)

    ax1.set_xlim(-0.7, 5.25)
    ax1.set_ylim(-3.2, 3.2)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m] (robot frame, REP-103)")
    ax1.set_ylabel("y [m]")
    ax1.set_title("(a) Truncated Sensor Cone S(r_min, r_max, alpha)")
    ax1.grid(True, linestyle=":", alpha=0.45)

    # --- Panel B: Single pair (A, B) 2obj walls ---
    A = np.array([-0.9, 0.3])
    B = np.array([0.9, 0.9])
    xlim, ylim = (-2.6, 2.6), (-2.1, 2.9)

    # Shade 4 quadrants lightly
    xg = np.linspace(xlim[0], xlim[1], 300)
    yg = np.linspace(ylim[0], ylim[1], 300)
    X, Y = np.meshgrid(xg, yg)
    sL = line_signed_dist(X, Y, A, B) > 0
    sF = bisector_signed_dist(X, Y, A, B) > 0
    quad = sL.astype(int) * 2 + sF.astype(int)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#E0F2FE", "#DCFCE7", "#FEF3C7", "#FCE7F3"])
    ax2.pcolormesh(X, Y, quad, cmap=cmap, shading="auto", alpha=0.65, zorder=0)

    draw_extended_line(ax2, A, B, xlim, ylim, color=NAVY, lw=2.0, label=r"$h_{AB}^L = 0$ (left/right, R2)", zorder=3)
    draw_bisector_line(ax2, A, B, xlim, ylim, color=TEAL, lw=2.0, ls="--", label=r"$h_{AB}^F = 0$ (front/back, R3)", zorder=3)

    ax2.scatter([A[0], B[0]], [A[1], B[1]], s=140, color="#0F172A", edgecolor="white", lw=1.4, zorder=6)
    ax2.text(A[0] - 0.16, A[1] + 0.22, "A", fontsize=10, fontweight="bold", ha="center", zorder=7)
    ax2.text(B[0] + 0.16, B[1] + 0.22, "B", fontsize=10, fontweight="bold", ha="center", zorder=7)

    label_box(ax2, -1.55, -0.95, "A <L B\nA <F B", fc="white", ec=NAVY, fontsize=8.0)
    label_box(ax2, 1.35, -0.35, "A <L B\nB <F A", fc="white", ec=EMERALD, fontsize=8.0)
    label_box(ax2, -1.35, 1.75, "B <L A\nA <F B", fc="white", ec=AMBER, fontsize=8.0)
    label_box(ax2, 1.45, 2.25, "B <L A\nB <F A", fc="white", ec=CRIMSON, fontsize=8.0)

    ax2.set_aspect("equal")
    ax2.set_xlabel("x [m] (world frame)")
    ax2.set_ylabel("y [m]")
    ax2.set_title("(b) Relational Walls for Pair (A, B) [2obj]")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig01_sensor_cone_and_relations")


# ===========================================================================
# FIGURE 2: Twisted SE(2) Slices at theta1 = 30 deg and theta2 = 110 deg
# ===========================================================================
def fig02_se2_slice_and_twist():
    A = np.array([-0.9, 0.3])
    B = np.array([0.9, 0.9])
    r_min, r_max, alpha = 1.0, 4.2, np.pi / 4
    xlim, ylim = (-4.5, 4.5), (-4.5, 4.0)
    xg = np.linspace(xlim[0], xlim[1], 380)
    yg = np.linspace(ylim[0], ylim[1], 380)
    X, Y = np.meshgrid(xg, yg)

    # State codes: 0=empty, 1={A}, 2={B}, 3=AL<B AF<B, 4=AL<B BF<A, 5=BL<A AF<B, 6=BL<A BF<A
    sL = (line_signed_dist(X, Y, A, B) > 0)
    sF = (bisector_signed_dist(X, Y, A, B) > 0)

    palette = ["#F1F5F9", "#BFDBFE", "#FDE68A", "#6EE7B7", "#34D399", "#FDBA74", "#FCA5A5"]
    labels = [
        r"$\emptyset$ (none)",
        r"$\{A\}$",
        r"$\{B\}$",
        r"$\{A,B\}$: $A<_L B, A<_F B$",
        r"$\{A,B\}$: $A<_L B, B<_F A$",
        r"$\{A,B\}$: $B<_L A, A<_F B$",
        r"$\{A,B\}$: $B<_L A, B<_F A$",
    ]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(palette)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True)
    for ax, th_deg in zip(axes, [30.0, 110.0]):
        th = np.deg2rad(th_deg)
        gA = cone_walls_for_obj(X, Y, th, A, r_min, r_max, alpha)
        gB = cone_walls_for_obj(X, Y, th, B, r_min, r_max, alpha)
        vA = (gA[0] >= 0) & (gA[1] >= 0) & (gA[2] >= 0) & (gA[3] >= 0)
        vB = (gB[0] >= 0) & (gB[1] >= 0) & (gB[2] >= 0) & (gB[3] >= 0)
        state = np.zeros(X.shape, dtype=int)
        state[vA & ~vB] = 1
        state[~vA & vB] = 2
        both = vA & vB
        state[both & ~sL & sF] = 3
        state[both & ~sL & ~sF] = 4
        state[both & sL & sF] = 5
        state[both & sL & ~sF] = 6

        ax.pcolormesh(X, Y, state, cmap=cmap, vmin=0, vmax=6, shading="auto", zorder=0)
        ax.contour(X, Y, state, levels=np.arange(0.5, 6.5, 1.0), colors="#475569", linewidths=0.45, alpha=0.6)
        draw_extended_line(ax, A, B, xlim, ylim, color=NAVY, lw=1.0, alpha=0.7)
        draw_bisector_line(ax, A, B, xlim, ylim, color=TEAL, lw=1.0, ls="--", alpha=0.7)
        ax.scatter([A[0], B[0]], [A[1], B[1]], s=95, color="#0F172A", edgecolor="white", lw=1.2, zorder=6)
        ax.text(A[0] - 0.25, A[1] + 0.25, "A", fontsize=9, fontweight="bold", zorder=7)
        ax.text(B[0] + 0.25, B[1] + 0.25, "B", fontsize=9, fontweight="bold", zorder=7)

        # Heading indicator arrow
        hx, hy = -3.6, 2.95
        ax.annotate("", xy=(hx + 0.95 * np.cos(th), hy + 0.95 * np.sin(th)),
                    xytext=(hx, hy),
                    arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=2.2), zorder=7)
        ax.text(hx, hy - 0.52, rf"$\theta = {int(th_deg)}^\circ$", color=CRIMSON,
                fontsize=8.8, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CRIMSON, lw=0.7))

        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_title(rf"Slice at $\theta = {int(th_deg)}^\circ$")

    axes[0].set_ylabel("y [m]")
    handles = [patches.Patch(facecolor=palette[i], edgecolor="#64748B", lw=0.6, label=labels[i]) for i in range(7)]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07),
               frameon=True, edgecolor="#CBD5E1", fontsize=8.0)
    fig.suptitle(r"Twisted Semantic State Slices in $SE(2) = \mathbb{R}^2 \times S^1$ (2obj)", fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    save_fig(fig, "fig02_se2_slice_and_twist")


# ===========================================================================
# FIGURE 3: S^1 Visibility Fiber Wheel at Fixed q* = (0.0, -1.6)
# ===========================================================================
def fig03_fiber_s1_wheel():
    """Draw the S^1 visibility wheel in crisp equal-aspect Cartesian wedges."""
    A = np.array([-0.9, 0.3])
    B = np.array([0.9, 0.9])
    q = np.array([0.0, -1.6])
    alpha_deg = 45.0

    phiA_deg = float(np.rad2deg(np.arctan2(A[1] - q[1], A[0] - q[0])))
    phiB_deg = float(np.rad2deg(np.arctan2(B[1] - q[1], B[0] - q[0])))

    # Sample 3600 angles to get exact contiguous visibility intervals
    ang_deg = np.linspace(-180.0, 180.0, 3600, endpoint=False)
    vA = np.abs((phiA_deg - ang_deg + 180.0) % 360.0 - 180.0) <= alpha_deg
    vB = np.abs((phiB_deg - ang_deg + 180.0) % 360.0 - 180.0) <= alpha_deg
    state = vA.astype(int) + 2 * vB.astype(int)

    colors = {0: "#E2E8F0", 1: "#93C5FD", 2: "#FCD34D", 3: "#34D399"}
    labels_txt = {
        0: r"$\emptyset$",
        1: "{A}",
        2: "{B}",
        3: "{A, B}\nA<L B, A<F B",
    }

    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    # Build contiguous angular runs
    runs = []
    start = 0
    for i in range(1, len(state)):
        if state[i] != state[start]:
            runs.append((state[start], ang_deg[start], ang_deg[i]))
            start = i
    runs.append((state[start], ang_deg[start], 180.0))

    for st, a0, a1 in runs:
        w = Wedge((0, 0), 1.0, a0, a1, facecolor=colors[st], edgecolor="white", lw=0.8, alpha=0.88, zorder=1)
        ax.add_patch(w)

    # Circle outline & subtle radial grid every 45 deg
    outer_c = patches.Circle((0, 0), 1.0, fill=False, edgecolor="#64748B", lw=1.0, zorder=2)
    ax.add_patch(outer_c)
    for dg in [0, 45, 90, 135, 180, -135, -90, -45]:
        rr = np.deg2rad(dg)
        ax.plot([0, 1.0], [0, 0], alpha=0)
        ax.plot([0.97 * np.cos(rr), 1.03 * np.cos(rr)], [0.97 * np.sin(rr), 1.03 * np.sin(rr)],
                color="#475569", lw=0.9, zorder=3)
        ax.text(1.52 * np.cos(rr), 1.52 * np.sin(rr), f"{dg}°", ha="center", va="center",
                fontsize=7.8, color=SLATE)

    # Outer concentric visibility arcs (exact width 2*alpha = 90 deg)
    arcA = Wedge((0, 0), 1.18, phiA_deg - alpha_deg, phiA_deg + alpha_deg, width=0.08,
                 facecolor=NAVY, edgecolor="white", lw=0.8, zorder=4)
    arcB = Wedge((0, 0), 1.32, phiB_deg - alpha_deg, phiB_deg + alpha_deg, width=0.08,
                 facecolor=CRIMSON, edgecolor="white", lw=0.8, zorder=4)
    ax.add_patch(arcA)
    ax.add_patch(arcB)

    # Bearing rays
    rA, rB = np.deg2rad(phiA_deg), np.deg2rad(phiB_deg)
    ax.plot([0, 1.18 * np.cos(rA)], [0, 1.18 * np.sin(rA)], color=NAVY, lw=1.3, ls="--", zorder=5)
    ax.plot([0, 1.32 * np.cos(rB)], [0, 1.32 * np.sin(rB)], color=CRIMSON, lw=1.3, ls="--", zorder=5)
    ax.text(1.34 * np.cos(rA), 1.34 * np.sin(rA) + 0.08,
            rf"$\varphi_A = {phiA_deg:.0f}^\circ$", ha="center", va="bottom",
            fontsize=8.3, color=NAVY, fontweight="bold")
    ax.text(1.42 * np.cos(rB), 1.42 * np.sin(rB) + 0.06,
            rf"$\varphi_B = {phiB_deg:.0f}^\circ$", ha="center", va="bottom",
            fontsize=8.3, color=CRIMSON, fontweight="bold")

    # Sector labels inside each state
    for code, rad in [(3, 0.56), (1, 0.66), (2, 0.66), (0, 0.55)]:
        idx = np.where(state == code)[0]
        if len(idx) == 0:
            continue
        ang_m = np.deg2rad(-90.0) if code == 0 else np.angle(np.mean(np.exp(1j * np.deg2rad(ang_deg[idx]))))
        ax.text(rad * np.cos(ang_m), rad * np.sin(ang_m), labels_txt[code],
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.80), zorder=6)

    # Center dot q*
    ax.scatter([0], [0], s=85, color="#0F172A", edgecolor="white", lw=1.1, zorder=7)
    handles = [
        patches.Patch(facecolor=NAVY, edgecolor="white", label=r"A visible ($\varphi_A \pm 45^\circ$)"),
        patches.Patch(facecolor=CRIMSON, edgecolor="white", label=r"B visible ($\varphi_B \pm 45^\circ$)"),
        patches.Patch(facecolor=colors[3], edgecolor="#64748B", lw=0.5, label=r"Co-visible $\{A,B\}$"),
        patches.Patch(facecolor=colors[0], edgecolor="#64748B", lw=0.5, label=r"Empty $\emptyset$"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=2,
              frameon=True, edgecolor="#CBD5E1", fontsize=8.0)
    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(-1.72, 1.72)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(r"$S^1$ Visibility Fiber at Fixed $q^* = (0.0, -1.6)\,\mathrm{m}$" + "\n"
                 r"(Rule R1: $(\sigma, \tau)$ constant across all $360^\circ$)",
                 fontweight="bold", pad=10)
    save_fig(fig, "fig03_fiber_s1_wheel")


# ===========================================================================
# FIGURE 4: Soft-Min Cell Barrier Phi_beta & Soft-Max Exclusion e_B
# ===========================================================================
def fig04_softmin_cell_barrier():
    A = np.array([-0.9, 0.3])
    B = np.array([0.9, 0.9])
    theta = np.deg2rad(110.0)
    r_min, r_max, alpha = 1.0, 4.2, np.pi / 4

    # Zoom onto state {A} (B excluded) at theta = 110 deg
    xlim, ylim = (-2.6, 1.9), (-4.0, 0.3)
    xg = np.linspace(xlim[0], xlim[1], 360)
    yg = np.linspace(ylim[0], ylim[1], 360)
    X, Y = np.meshgrid(xg, yg)

    gA = np.stack(cone_walls_for_obj(X, Y, theta, A, r_min, r_max, alpha), axis=0)  # (4, H, W)
    gB = np.stack(cone_walls_for_obj(X, Y, theta, B, r_min, r_max, alpha), axis=0)

    # Shifted soft-max exclusion e_B(x) = (1/beta)*logsumexp(-beta*gB) - log(4)/beta
    beta_ex = 10.0
    mB = np.max(-beta_ex * gB, axis=0)
    eB = (mB + np.log(np.sum(np.exp(-beta_ex * gB - mB), axis=0))) / beta_ex - np.log(4.0) / beta_ex

    # Rigid minimum of {gA_0..gA_3, max(-gB)}
    hard_min = np.minimum(np.min(gA, axis=0), np.max(-gB, axis=0))

    # Stack 5 active functions for soft-min
    C = np.concatenate([gA, eB[None, :, :]], axis=0)

    def softmin(arr, beta):
        # saturation s(u): u for u <= 0, delta*tanh(u/delta) for u > 0
        delta = 0.5
        s_arr = np.where(arr <= 0, arr, delta * np.tanh(arr / delta))
        m = np.max(-beta * s_arr, axis=0)
        return -(m + np.log(np.sum(np.exp(-beta * s_arr - m), axis=0))) / beta

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    # Subtle filled background showing interior of Phi_30
    phi30 = softmin(C, 30.0)
    ax.contourf(X, Y, hard_min, levels=[0.0, 10.0], colors=["#E0F2FE"], alpha=0.55, zorder=0)
    ax.contourf(X, Y, phi30, levels=[0.0, 10.0], colors=["#BAE6FD"], alpha=0.55, zorder=1)

    ax.contour(X, Y, hard_min, levels=[0.0], colors=["#0F172A"], linewidths=2.0, zorder=3)
    ax.contour(X, Y, eB, levels=[0.0], colors=[CRIMSON], linewidths=1.7, linestyles=":", zorder=4)

    betas_colors = [(5.0, AMBER, "-."), (12.0, TEAL, "--"), (30.0, NAVY, "-")]
    for beta, col, ls in betas_colors:
        phi = softmin(C, beta)
        ax.contour(X, Y, phi, levels=[0.0], colors=[col], linewidths=1.8, linestyles=ls, zorder=5)

    # Analytic center (argmax of phi_12)
    phi12 = softmin(C, 12.0)
    iy, ix = np.unravel_index(np.argmax(phi12), phi12.shape)
    cx, cy = X[iy, ix], Y[iy, ix]
    ax.scatter([cx], [cy], s=120, color=CRIMSON, marker="*", edgecolor="white", lw=0.8, zorder=7)
    ax.text(cx + 0.14, cy - 0.12, "analytic\ncenter", fontsize=8.0, color=CRIMSON, fontweight="bold")

    handles = [
        Line2D([0], [0], color="#0F172A", lw=2.0, label=r"Rigid boundary ($\min_k c_k = 0$)"),
        Line2D([0], [0], color=CRIMSON, lw=1.7, ls=":", label=r"Shifted soft-max excl. ($e_B = 0$)"),
        Line2D([0], [0], color=AMBER, lw=1.8, ls="-.", label=r"Soft-min $\Phi_{\beta=5} = 0$"),
        Line2D([0], [0], color=TEAL, lw=1.8, ls="--", label=r"Soft-min $\Phi_{\beta=12} = 0$"),
        Line2D([0], [0], color=NAVY, lw=1.8, ls="-", label=r"Soft-min $\Phi_{\beta=30} = 0$"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=CRIMSON, markersize=10, label=r"Analytic center ($\arg\max \Phi_{12}$)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"Smooth Inner Barrier $\Phi_\beta(x)$ on State $\{A\}$ ($\theta = 110^\circ$)")
    ax.grid(True, linestyle=":", alpha=0.35)
    save_fig(fig, "fig04_softmin_cell_barrier")


# ===========================================================================
# FIGURE 5: Centre + Open the Gate Gradient Funnel
# ===========================================================================
def fig05_gradient_funnel():
    # Clean convex 4-wall cell (represents an {A,B} region with bottom gate h^F = 0)
    # Walls: c1: y >= 0 (TARGET GATE h^F), c2: x >= 0, c3: x <= 2.4, c4: y <= 2.0 (slanted top)
    def wall_list(X, Y, flip_gate=False):
        c1 = Y - 0.0
        if flip_gate:
            c1 = -c1
        c2 = X - 0.0
        c3 = 2.4 - X
        c4 = 2.0 - 0.18 * X - Y
        return [c1, c2, c3, c4]

    def phi_and_grad(X, Y, beta=6.0, delta=0.8, flip_gate=False):
        ws = wall_list(X, Y, flip_gate=flip_gate)
        s_ws = [np.where(w <= 0, w, delta * np.tanh(w / delta)) for w in ws]
        arr = np.stack(s_ws, axis=0)
        m = np.max(-beta * arr, axis=0)
        ex = np.exp(-beta * arr - m)
        denom = np.sum(ex, axis=0)
        phi = -(m + np.log(denom)) / beta
        gy, gx = np.gradient(phi, Y[:, 0], X[0, :])
        return phi, gx, gy

    xlim, ylim = (-0.35, 2.75), (-0.75, 2.25)
    xg = np.linspace(xlim[0], xlim[1], 140)
    yg = np.linspace(ylim[0], ylim[1], 140)
    X, Y = np.meshgrid(xg, yg)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True)
    for ax, flip, title in [
        (ax1, False, r"(a) Phase 1: Centre ($\nabla \Phi_u$)"),
        (ax2, True, r"(b) Phase 2: Open the Gate ($\nabla \Phi_{u \to v}$)"),
    ]:
        phi, gx, gy = phi_and_grad(X, Y, beta=5.0, delta=0.9, flip_gate=flip)
        mag = np.hypot(gx, gy) + 1e-8
        ax.contourf(X, Y, np.minimum.reduce(wall_list(X, Y, False)), levels=[0.0, 5.0],
                    colors=["#E0F2FE"], alpha=0.65, zorder=0)
        if flip:
            ax.contourf(X, Y, -Y, levels=[0.0, 5.0], colors=["#DCFCE7"], alpha=0.45, zorder=0)
        ax.streamplot(xg, yg, gx / mag, gy / mag, color="#64748B", density=1.05,
                      linewidth=0.85, arrowsize=0.95, zorder=2)

        # Draw guard-rails & gate
        ax.plot([0, 0], [0, 2.0], color=NAVY, lw=2.3, zorder=4, label="Guard-rail walls")
        ax.plot([2.4, 2.4], [0, 2.0 - 0.18 * 2.4], color=NAVY, lw=2.3, zorder=4)
        ax.plot([0, 2.4], [2.0, 2.0 - 0.18 * 2.4], color=NAVY, lw=2.3, zorder=4)
        ax.plot([0, 2.4], [0, 0], color=CRIMSON, lw=3.0, ls="--" if flip else "-", zorder=5,
                label=r"Target wall $h_{ab}^F = 0$" + (" (inverted)" if flip else ""))

        ax.text(1.2, 1.38, "Source state u", ha="center", fontsize=8.6, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="#E0F2FE", ec="none", alpha=0.8))
        ax.text(1.2, -0.58, "Target state v", ha="center", fontsize=8.6, color=EMERALD, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

        # Analytic center
        phi_c, _, _ = phi_and_grad(X, Y, beta=5.0, delta=0.9, flip_gate=False)
        iy, ix = np.unravel_index(np.argmax(phi_c), phi_c.shape)
        cx, cy = X[iy, ix], Y[iy, ix]

        if not flip:
            # Trajectory converging to analytic center
            tx, ty = [0.35], [1.45]
            for _ in range(95):
                x0, y0 = tx[-1], ty[-1]
                _, gxi, gyi = phi_and_grad(np.array([[x0, x0 + 0.01], [x0, x0 + 0.01]]),
                                           np.array([[y0, y0], [y0 + 0.01, y0 + 0.01]]),
                                           beta=5.0, delta=0.9, flip_gate=False)
                vx, vy = gxi[0, 0], gyi[0, 0]
                n = np.hypot(vx, vy)
                if n < 0.02:
                    break
                tx.append(x0 + 0.02 * vx / n)
                ty.append(y0 + 0.02 * vy / n)
            ax.plot(tx, ty, color=STEEL, lw=2.3, zorder=6, label="Gradient ascent path")
            ax.scatter([tx[0]], [ty[0]], s=60, color=STEEL, edgecolor="white", zorder=7)
            ax.scatter([cx], [cy], s=130, color=CRIMSON, marker="*", edgecolor="white", lw=0.7, zorder=8)
        else:
            # Trajectory crossing the open gate from center
            tx, ty = [cx], [cy]
            for _ in range(120):
                x0, y0 = tx[-1], ty[-1]
                _, gxi, gyi = phi_and_grad(np.array([[x0, x0 + 0.01], [x0, x0 + 0.01]]),
                                           np.array([[y0, y0], [y0 + 0.01, y0 + 0.01]]),
                                           beta=5.0, delta=0.9, flip_gate=True)
                vx, vy = gxi[0, 0], gyi[0, 0]
                n = np.hypot(vx, vy) + 1e-9
                tx.append(x0 + 0.02 * vx / n)
                ty.append(y0 + 0.02 * vy / n)
                if ty[-1] <= -0.22:
                    break
            ax.plot(tx, ty, color=CRIMSON, lw=2.5, zorder=6, label="Gate-crossing trajectory")
            ax.scatter([cx], [cy], s=130, color=CRIMSON, marker="*", edgecolor="white", lw=0.7, zorder=8)
            ax.scatter([tx[-1]], [ty[-1]], s=75, color=EMERALD, edgecolor="white", lw=1.0, zorder=8)
            ax.text(tx[-1] + 0.14, ty[-1], "event!\nstop", fontsize=7.8, color=EMERALD, fontweight="bold", va="center")

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
                  frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.5)

    ax1.set_ylabel("y [m]")
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig05_gradient_funnel")


# ===========================================================================
# FIGURE 6: Empirical Physical-Time Exploration Bottleneck (v3.0/v3.1)
# ===========================================================================
def fig06_exploration_bottleneck():
    cats = ["3 objects\n(full)", "4 objects\n(Top-3 cut)", "5 objects\n(Top-3 cut)", "6 objects\n(Top-3 cut)"]
    low_min = np.array([16.0, 33.0, 49.0, 58.0])
    high_min = np.array([24.0, 37.0, 50.0, 58.0])
    mid_min = 0.5 * (low_min + high_min)
    err_low = mid_min - low_min
    err_high = high_min - mid_min
    steps_txt = ["19k–29k steps", "40k–44k steps", "59k–60k steps", "~70k steps\n(>1 h full)"]

    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(7.6, 4.5))

    # Practical real-robot lab budget band
    ax.axhspan(0, 5.0, color="#DCFCE7", alpha=0.9, zorder=0, label="Practical real-robot lab budget (1–5 min)")
    ax.axhline(5.0, color=EMERALD, lw=1.3, ls="--", zorder=1)

    bars = ax.bar(x, mid_min, width=0.55, color=[STEEL, AMBER, "#EA580C", CRIMSON],
                  edgecolor="white", lw=1.2, zorder=3, alpha=0.92)
    ax.errorbar(x, mid_min, yerr=[err_low, err_high], fmt="none", ecolor="#0F172A",
                elinewidth=1.4, capsize=5, zorder=4)

    for i, (b, m, h, st) in enumerate(zip(bars, mid_min, high_min, steps_txt)):
        lbl = f"{int(low_min[i])}–{int(high_min[i])} min\n({st})" if low_min[i] != high_min[i] else f"~{int(m)} min\n({st})"
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, lbl, ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Equivalent physical time at 1x speed [min]\n(dt = 0.05 s/step)")
    ax.set_ylim(0, 74)
    ax.set_title("Physical-Time Bottleneck of Exhaustive Exploration (v3.1 Baseline)", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    save_fig(fig, "fig06_exploration_bottleneck")


# ===========================================================================
# FIGURE 7: Nyquist Spatial Threshold & Sliver Cells (Exact n=4 Arrangement)
# ===========================================================================
def fig07_nyquist_sliver_cells():
    pts = np.array([[-1.2, -0.7], [1.3, -0.5], [0.8, 1.3], [-0.9, 1.0]])
    names = ["A", "B", "C", "D"]
    xlim, ylim = (-3.0, 3.0), (-3.0, 3.0)
    nx = 460
    xg = np.linspace(xlim[0], xlim[1], nx)
    yg = np.linspace(ylim[0], ylim[1], nx)
    X, Y = np.meshgrid(xg, yg)

    # Exact minimum distance from each grid point to all lines & bisectors
    min_d = np.full(X.shape, np.inf)
    code = np.zeros(X.shape, dtype=np.int64)
    bit = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dL = line_signed_dist(X, Y, pts[i], pts[j])
            dF = bisector_signed_dist(X, Y, pts[i], pts[j])
            min_d = np.minimum(min_d, np.abs(dL))
            min_d = np.minimum(min_d, np.abs(dF))
            code |= ((dL > 0).astype(np.int64) << bit)
            bit += 1
            code |= ((dF > 0).astype(np.int64) << bit)
            bit += 1

    # Also include room wall distance
    room_d = np.minimum.reduce([X - xlim[0], xlim[1] - X, Y - ylim[0], ylim[1] - Y])
    min_d = np.minimum(min_d, room_d)

    r_nyquist = 0.30
    uniq = np.unique(code)
    rin_map = np.zeros(X.shape, dtype=float)
    best_wide = (0.0, 0.0, 0.0)
    best_sliver = (0.0, 0.0, 0.0)
    n_wide = 0
    n_sliver = 0
    for c in uniq:
        mask = (code == c)
        if np.sum(mask) < 6:
            continue
        r_max_cell = float(np.max(min_d[mask]))
        rin_map[mask] = r_max_cell
        iy, ix = np.unravel_index(np.argmax(np.where(mask, min_d, -1.0)), X.shape)
        if r_max_cell >= r_nyquist:
            n_wide += 1
            if r_max_cell > best_wide[0] and abs(X[iy, ix]) < 2.3 and abs(Y[iy, ix]) < 2.3:
                best_wide = (r_max_cell, X[iy, ix], Y[iy, ix])
        else:
            n_sliver += 1
            if 0.10 <= r_max_cell <= 0.22 and abs(X[iy, ix]) < 1.8 and abs(Y[iy, ix]) < 1.8:
                if best_sliver[0] == 0.0 or r_max_cell > best_sliver[0]:
                    best_sliver = (r_max_cell, X[iy, ix], Y[iy, ix])

    is_wide = (rin_map >= r_nyquist).astype(int)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#FCA5A5", "#A7F3D0"])

    fig, ax = plt.subplots(figsize=(6.7, 5.8))
    ax.pcolormesh(X, Y, is_wide, cmap=cmap, vmin=0, vmax=1, shading="auto", alpha=0.82, zorder=0)

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            draw_extended_line(ax, pts[i], pts[j], xlim, ylim, color=NAVY, lw=0.8, alpha=0.55, zorder=2)
            draw_bisector_line(ax, pts[i], pts[j], xlim, ylim, color=TEAL, lw=0.75, ls="--", alpha=0.55, zorder=2)

    ax.scatter(pts[:, 0], pts[:, 1], s=110, color="#0F172A", edgecolor="white", lw=1.2, zorder=6)
    for p, nm in zip(pts, names):
        ax.text(p[0], p[1] + 0.18, nm, ha="center", fontsize=8.5, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8), zorder=7)

    # Draw sample inscribed circles
    if best_wide[0] > 0:
        c_w = patches.Circle((best_wide[1], best_wide[2]), best_wide[0], fill=False,
                             edgecolor=EMERALD, lw=2.2, zorder=8)
        ax.add_patch(c_w)
        ax.text(best_wide[1], best_wide[2], f"r_in={best_wide[0]:.2f}m", ha="center", va="center",
                fontsize=7.0, color="#064E3B", fontweight="bold", zorder=9)
    if best_sliver[0] > 0:
        c_s = patches.Circle((best_sliver[1], best_sliver[2]), best_sliver[0], fill=False,
                             edgecolor=CRIMSON, lw=2.2, zorder=8)
        ax.add_patch(c_s)
        ax.annotate(f"sliver\nr_in={best_sliver[0]:.2f}m",
                    xy=(best_sliver[1], best_sliver[2]), xytext=(best_sliver[1] - 1.55, best_sliver[2] - 0.9),
                    arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.3),
                    fontsize=7.6, color=CRIMSON, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CRIMSON, lw=0.7), zorder=9)

    handles = [
        patches.Patch(facecolor="#A7F3D0", edgecolor=EMERALD, label=rf"Stable navigable cells ($r_{{\mathrm{{in}}}} \geq 0.30\,\mathrm{{m}}$, count={n_wide})"),
        patches.Patch(facecolor="#FCA5A5", edgecolor=CRIMSON, label=rf"Sliver cells below Nyquist ($r_{{\mathrm{{in}}}} < 0.30\,\mathrm{{m}}$, count={n_sliver})"),
        Line2D([0], [0], color=NAVY, lw=1.0, label=r"Lines $h_{ab}^L = 0$"),
        Line2D([0], [0], color=TEAL, lw=1.0, ls="--", label=r"Bisectors $h_{ab}^F = 0$"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=True, edgecolor="#CBD5E1", fontsize=7.9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"Exact $\mathcal{A}_{LF}(4)$ in a $6\times 6\,\mathrm{m}$ Room: Navigable vs Sliver Cells")
    save_fig(fig, "fig07_nyquist_sliver_cells")


# ===========================================================================
# FIGURE 8: left_of Partition A_L(3) — Chirotope & 6 Outer Permutations
# ===========================================================================
def fig08_left_of_n3_chirotope():
    A = np.array([0.0, 0.0])
    B = np.array([4.0, 0.0])
    C = np.array([1.0, 3.0])
    pts = [A, B, C]
    names = ["A", "B", "C"]
    xlim, ylim = (-2.6, 6.6), (-2.4, 5.8)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    # Shade inner triangle (3-cycle)
    tri = MplPolygon([A, B, C], closed=True, facecolor=LGRAY, edgecolor="none", alpha=0.9, zorder=0)
    ax.add_patch(tri)

    draw_extended_line(ax, A, B, xlim, ylim, color=NAVY, lw=2.0, label=r"$\ell_{AB}$", zorder=3)
    draw_extended_line(ax, B, C, xlim, ylim, color=NAVY, lw=2.0, zorder=3)
    draw_extended_line(ax, C, A, xlim, ylim, color=NAVY, lw=2.0, zorder=3)

    ax.scatter([A[0], B[0], C[0]], [A[1], B[1], C[1]], s=150, color="#0F172A", edgecolor="white", lw=1.4, zorder=6)
    ax.text(A[0] - 0.35, A[1] - 0.38, "A (0,0)", fontsize=9, fontweight="bold", ha="center", zorder=7)
    ax.text(B[0] + 0.42, B[1] - 0.38, "B (4,0)", fontsize=9, fontweight="bold", ha="center", zorder=7)
    ax.text(C[0] + 0.02, C[1] + 0.48, "C (1,3)", fontsize=9, fontweight="bold", ha="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))

    # Inner 3-cycle label
    label_box(ax, 1.65, 1.05, "Inner cell\n3-cycle\n(no cone view)", fc="#F1F5F9", ec=SLATE, fontsize=7.6, lw=0.8)

    # Compute exact outer labels at well-spaced positions
    label_positions = [
        (2.0, -1.55, "side AB"),
        (5.25, -1.25, "vertex B"),
        (4.35, 2.55, "side BC"),
        (0.75, 4.85, "vertex C"),
        (-1.25, 2.25, "side AC"),
        (-1.45, -1.25, "vertex A"),
    ]
    for lx, ly, sec in label_positions:
        perm = get_perm_left(np.array([lx, ly]), pts, names)
        label_box(ax, lx, ly, f"pi = ({perm[0]}, {perm[1]}, {perm[2]})\n[{sec}]",
                  fc="#EFF6FF", ec=NAVY, fontsize=7.8, lw=0.9)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"$\mathcal{A}_L(3)$ (left_of): 3 Lines, 6 Outer Permutations, 1 Inner 3-Cycle")
    save_fig(fig, "fig08_left_of_n3_chirotope")


# ===========================================================================
# FIGURE 9: in_front_of Partition A_F(3) — Bisectors & Circumcenter O
# ===========================================================================
def fig09_in_front_of_n3_bisectors():
    A = np.array([0.0, 0.0])
    B = np.array([4.0, 0.0])
    C = np.array([1.0, 3.0])
    O = circumcenter(A, B, C)
    R = np.linalg.norm(A - O)
    pts = [A, B, C]
    names = ["A", "B", "C"]
    xlim, ylim = (-2.6, 6.6), (-2.6, 5.6)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    # Lightly shade 6 Voronoi order-k sectors
    xg = np.linspace(xlim[0], xlim[1], 360)
    yg = np.linspace(ylim[0], ylim[1], 360)
    X, Y = np.meshgrid(xg, yg)
    tAB = (bisector_signed_dist(X, Y, A, B) > 0).astype(int)
    tBC = (bisector_signed_dist(X, Y, B, C) > 0).astype(int)
    tCA = (bisector_signed_dist(X, Y, C, A) > 0).astype(int)
    sec = tAB * 4 + tBC * 2 + tCA
    uniq = np.unique(sec)
    idx_map = np.zeros_like(sec)
    for k, u in enumerate(uniq):
        idx_map[sec == u] = k
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#E0F2FE", "#DCFCE7", "#FEF3C7", "#FCE7F3", "#EDE9FE", "#FFEDD5"])
    ax.pcolormesh(X, Y, idx_map, cmap=cmap, shading="auto", alpha=0.55, zorder=0)

    # Circumcircle
    circ = patches.Circle(O, R, fill=False, edgecolor="#94A3B8", lw=1.2, ls=":", zorder=2, label="Circumcircle")
    ax.add_patch(circ)

    # 3 perpendicular bisectors
    draw_bisector_line(ax, A, B, xlim, ylim, color=TEAL, lw=2.0, ls="--", label=r"Bisectors $b_{ab}$ ($h_{ab}^F=0$)", zorder=3)
    draw_bisector_line(ax, B, C, xlim, ylim, color=TEAL, lw=2.0, ls="--", zorder=3)
    draw_bisector_line(ax, C, A, xlim, ylim, color=TEAL, lw=2.0, ls="--", zorder=3)

    # Triangle edges subtly
    tri = MplPolygon([A, B, C], closed=True, fill=False, edgecolor="#64748B", lw=1.0, alpha=0.6, zorder=2)
    ax.add_patch(tri)

    ax.scatter([A[0], B[0], C[0]], [A[1], B[1], C[1]], s=140, color="#0F172A", edgecolor="white", lw=1.3, zorder=6)
    ax.text(A[0] - 0.25, A[1] - 0.35, "A", fontsize=9.5, fontweight="bold", ha="center", zorder=7)
    ax.text(B[0] + 0.25, B[1] - 0.35, "B", fontsize=9.5, fontweight="bold", ha="center", zorder=7)
    ax.text(C[0], C[1] + 0.32, "C", fontsize=9.5, fontweight="bold", ha="center", zorder=7)

    ax.scatter([O[0]], [O[1]], s=135, color=CRIMSON, marker="*", edgecolor="white", lw=0.8, zorder=8,
               label=r"Circumcenter $O=(2,1)$")
    ax.text(O[0] + 0.28, O[1] - 0.25, "O (2,1)", fontsize=8.3, color=CRIMSON, fontweight="bold", zorder=8)

    # 6 sector labels positioned along rays from O
    sector_pts = [
        (0.2, -1.65),
        (4.2, -1.65),
        (5.1, 1.5),
        (3.3, 4.4),
        (-0.5, 4.35),
        (-1.4, 0.8),
    ]
    for lx, ly in sector_pts:
        kp = get_perm_front(np.array([lx, ly]), pts, names)
        label_box(ax, lx, ly, f"k = ({kp[0]}, {kp[1]}, {kp[2]})", fc="white", ec=TEAL, fontsize=7.9, lw=0.9)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"$\mathcal{A}_F(3)$ (in_front_of): 3 Concurrent Bisectors, 6 Depth Sectors")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.8)
    save_fig(fig, "fig09_in_front_of_n3_bisectors")


# ===========================================================================
# FIGURE 10: The Two n=4 Order Types (Convex Quad vs Interior Point)
# ===========================================================================
def fig10_n4_order_types():
    xlim, ylim = (-3.6, 5.6), (-3.2, 5.0)
    xg = np.linspace(xlim[0], xlim[1], 360)
    yg = np.linspace(ylim[0], ylim[1], 360)
    X, Y = np.meshgrid(xg, yg)

    # Convex non-trapezoid quadrilateral
    pts_conv = np.array([[0.0, 0.0], [2.4, -0.15], [2.8, 2.1], [0.25, 1.65]])
    # Triangle with interior point D
    pts_int = np.array([[-0.3, -0.1], [2.8, -0.1], [1.1, 2.8], [1.15, 0.95]])
    names = ["A", "B", "C", "D"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True)
    configs = [
        (ax1, pts_conv, "(a) Convex Quadrilateral\n(14 outer linear orders, 4 inner cells)"),
        (ax2, pts_int, "(b) Triangle + Interior Point D\n(12 outer linear orders, 6 inner cells)"),
    ]
    for ax, pts, title in configs:
        out = is_outside_convex_hull_mask(X, Y, pts)
        ax.pcolormesh(X, Y, (~out).astype(int), cmap=matplotlib.colors.ListedColormap(["#EFF6FF", "#CBD5E1"]),
                      vmin=0, vmax=1, shading="auto", alpha=0.85, zorder=0)

        for i in range(4):
            for j in range(i + 1, 4):
                draw_extended_line(ax, pts[i], pts[j], xlim, ylim, color=NAVY, lw=1.35, alpha=0.85, zorder=3)

        ax.scatter(pts[:, 0], pts[:, 1], s=120, color="#0F172A", edgecolor="white", lw=1.3, zorder=6)
        offsets = [(-0.28, -0.32), (0.30, -0.32), (0.28, 0.28), (-0.28, 0.28)]
        for p, nm, (dx, dy) in zip(pts, names, offsets):
            if ax is ax2 and nm == "D":
                dx, dy = 0.0, -0.40
            ax.text(p[0] + dx, p[1] + dy, nm, ha="center", fontsize=9.2, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.75))

        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_title(title)

    label_box(ax1, 1.35, 0.9, "4 inner\ncells", fc="#E2E8F0", ec=SLATE, fontsize=7.6)
    label_box(ax1, -1.6, 3.8, "Diagonals AC, BD cross\n-> (A,C,B,D) impossible", fc="#FEF3C7", ec=AMBER, fontsize=7.4)
    label_box(ax2, 1.2, -1.85, "D never leftmost or rightmost\n-> 12 of 24 orders eliminated", fc="#FEE2E2", ec=CRIMSON, fontsize=7.4)
    ax1.set_ylabel("y [m]")
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig10_n4_order_types")


# ===========================================================================
# FIGURE 11: n=4 Delaunay Flip (Opposite Angle Sum > 180 deg)
# ===========================================================================
def fig11_n4_delaunay_flip():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5))

    def plot_quad(ax, pts, diag_pair, title, note_col, note_txt):
        A, B, C, D = pts
        quad = MplPolygon(pts, closed=True, facecolor="#F8FAFC", edgecolor=NAVY, lw=1.8, zorder=2)
        ax.add_patch(quad)
        # Circumcircle of triangle ABC
        O = circumcenter(A, B, C)
        R = np.linalg.norm(A - O)
        circ = patches.Circle(O, R, fill=False, edgecolor=TEAL, lw=1.6, ls="--", zorder=3, label="Circumcircle(A,B,C)")
        ax.add_patch(circ)

        # Highlight Delaunay diagonal vs forbidden diagonal
        if diag_pair == "BD":
            ax.plot([B[0], D[0]], [B[1], D[1]], color=EMERALD, lw=2.5, zorder=4, label="Delaunay edge (BD)")
            ax.plot([A[0], C[0]], [A[1], C[1]], color=CRIMSON, lw=1.4, ls=":", zorder=3, label="Non-Delaunay (AC)")
        else:
            ax.plot([A[0], C[0]], [A[1], C[1]], color=EMERALD, lw=2.5, zorder=4, label="Delaunay edge (AC)")
            ax.plot([B[0], D[0]], [B[1], D[1]], color=CRIMSON, lw=1.4, ls=":", zorder=3, label="Non-Delaunay (BD)")

        for p, nm in zip(pts, ["A", "B", "C", "D"]):
            col = CRIMSON if (nm == "D" and diag_pair == "BD") else "#0F172A"
            ax.scatter([p[0]], [p[1]], s=135, color=col, edgecolor="white", lw=1.3, zorder=6)
            off = np.array(p) - np.mean(pts, axis=0)
            off = off / np.linalg.norm(off) * 0.34
            ax.text(p[0] + off[0], p[1] + off[1], nm, ha="center", va="center", fontsize=9.8, fontweight="bold", zorder=7)

        ax.text(0.5, 0.05, note_txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=note_col,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=note_col, lw=0.9))
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.6)
        ax.set_xticks([]); ax.set_yticks([])

    # Left: D strictly inside circumcircle(A,B,C) -> angle B + angle D > 180 deg
    pts1 = np.array([[-1.4, 0.0], [0.0, -0.75], [1.4, 0.0], [0.0, 0.95]])
    plot_quad(ax1, pts1, "BD", r"(a) $\angle B + \angle D > 180^\circ$ ($D$ inside circle)",
              EMERALD, "{B, D} can be the 2 closest;  {A, C} NEVER closest")
    ax1.set_xlim(-2.25, 2.25); ax1.set_ylim(-2.1, 2.85)

    # Right: D strictly outside circumcircle(A,B,C) -> angle A + angle C > 180 deg
    pts2 = np.array([[-0.7, 0.0], [0.0, -1.35], [0.7, 0.0], [0.0, 1.55]])
    plot_quad(ax2, pts2, "AC", r"(b) $\angle A + \angle C > 180^\circ$ ($D$ outside circle)",
              EMERALD, "{A, C} can be the 2 closest;  {B, D} NEVER closest")
    ax2.set_xlim(-2.2, 2.2); ax2.set_ylim(-2.2, 2.3)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig11_n4_delaunay_flip")


# ===========================================================================
# FIGURE 12: Exact Worked n=3 Overlay A_LF(3) — Step 3 Color Coding
# ===========================================================================
def fig12_overlay_n3_worked():
    A = np.array([0.0, 0.0])
    B = np.array([4.0, 0.0])
    C = np.array([1.0, 3.0])
    O = circumcenter(A, B, C)
    pts = [A, B, C]
    names = ["A", "B", "C"]
    xlim, ylim = (-2.8, 7.2), (-2.9, 7.6)
    nx = 540
    xg = np.linspace(xlim[0], xlim[1], nx)
    yg = np.linspace(ylim[0], ylim[1], nx)
    X, Y = np.meshgrid(xg, yg)

    code = compute_arrangement_code(X, Y, pts)
    out = is_outside_convex_hull_mask(X, Y, pts)

    confirmed_set = {
        ("ACB", "ABC"), ("ACB", "BAC"),
        ("ABC", "BAC"), ("ABC", "BCA"),
        ("BAC", "BCA"), ("BAC", "CBA"),
        ("BCA", "CBA"), ("BCA", "CAB"),
    }
    inferred_set = {
        ("CBA", "CAB"), ("CBA", "ACB"),
        ("CAB", "ACB"), ("CAB", "ABC"),
    }

    # Categories: 0=inner (unobs), 1=confirmed (8), 2=inferred cert (4), 3=hypothetical (3)
    cat = np.zeros(X.shape, dtype=int)
    seen_outer = {}
    for c in np.unique(code):
        mask = (code == c)
        iy, ix = np.unravel_index(np.argmax(mask), X.shape)
        # Use median coordinate inside cell for robust label
        cx = float(np.median(X[mask]))
        cy = float(np.median(Y[mask]))
        if not out[iy, ix]:
            cat[mask] = 0
            continue
        pL = get_perm_left(np.array([cx, cy]), pts, names)
        pF = get_perm_front(np.array([cx, cy]), pts, names)
        key = (pL, pF)
        seen_outer[key] = (cx, cy)
        if key in confirmed_set:
            cat[mask] = 1
        elif key in inferred_set:
            cat[mask] = 2
        else:
            cat[mask] = 3

    n_conf = sum(1 for k in seen_outer if k in confirmed_set)
    n_cert = sum(1 for k in seen_outer if k in inferred_set)
    n_hyp = sum(1 for k in seen_outer if k not in confirmed_set and k not in inferred_set)
    print(f"fig12 outer cells: conf={n_conf}, cert={n_cert}, hyp={n_hyp}, total_outer={len(seen_outer)}")
    assert n_conf == 8 and n_cert == 4 and n_hyp == 3, f"Unexpected counts: {n_conf}, {n_cert}, {n_hyp}"

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#E2E8F0", "#93C5FD", "#86EFAC", "#FDE68A"])

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.pcolormesh(X, Y, cat, cmap=cmap, vmin=0, vmax=3, shading="auto", alpha=0.88, zorder=0)

    for i in range(3):
        for j in range(i + 1, 3):
            draw_extended_line(ax, pts[i], pts[j], xlim, ylim, color=NAVY, lw=1.6, zorder=3)
            draw_bisector_line(ax, pts[i], pts[j], xlim, ylim, color=TEAL, lw=1.5, ls="--", zorder=3)

    # Fast Tour path z1 -> z8 (around B -> BC -> C) — verified cell-by-cell
    tour = np.array([
        [0.8, -1.55],   # z1: side AB, (A,B,C)
        [3.2, -1.55],   # z2: side AB, (B,A,C)
        [4.95, -0.85],  # z3: vertex B, (B,A,C)
        [6.05, -0.25],  # z4: vertex B, (B,C,A)
        [5.25, 2.25],   # z5: side BC, (B,C,A)
        [3.55, 4.35],   # z6: side BC, (C,B,A)
        [2.20, 6.85],   # z7: vertex C, (C,B,A)
        [0.85, 6.25],   # z8: vertex C, (C,A,B)
    ])
    expected_tour = [
        ("ACB", "ABC"), ("ACB", "BAC"), ("ABC", "BAC"), ("ABC", "BCA"),
        ("BAC", "BCA"), ("BAC", "CBA"), ("BCA", "CBA"), ("BCA", "CAB"),
    ]
    for idx, (pt, exp) in enumerate(zip(tour, expected_tour), start=1):
        got = (get_perm_left(pt, pts, names), get_perm_front(pt, pts, names))
        assert got == exp, f"z{idx} at {pt} got {got}, expected {exp}"
    ax.plot(tour[:, 0], tour[:, 1], color=CRIMSON, lw=2.3, ls="-", zorder=6)
    ax.scatter(tour[:, 0], tour[:, 1], s=48, color=CRIMSON, edgecolor="white", lw=0.8, zorder=7)
    for idx, (tx, ty) in enumerate(tour, start=1):
        if idx in (1, 2):
            ox, oy = 0.0, -0.42
        elif idx in (3, 4, 5):
            ox, oy = 0.44, 0.0
        elif idx == 6:
            ox, oy = 0.42, 0.25
        else:
            ox, oy = 0.0, 0.44
        ax.text(tx + ox, ty + oy, f"z{idx}", ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=CRIMSON,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=CRIMSON, lw=0.6), zorder=8)

    ax.scatter([A[0], B[0], C[0]], [A[1], B[1], C[1]], s=140, color="#0F172A", edgecolor="white", lw=1.4, zorder=9)
    ax.text(A[0] - 0.35, A[1] - 0.28, "A", fontsize=9.8, fontweight="bold", zorder=10)
    ax.text(B[0] + 0.30, B[1] - 0.32, "B", fontsize=9.8, fontweight="bold", zorder=10)
    ax.text(C[0] - 0.05, C[1] + 0.36, "C", fontsize=9.8, fontweight="bold", zorder=10)
    ax.scatter([O[0]], [O[1]], s=110, color="#0F172A", marker="*", edgecolor="white", lw=0.6, zorder=9)
    ax.text(O[0] + 0.22, O[1] - 0.22, "O", fontsize=8.2, fontweight="bold", zorder=10)

    # Mark unvisited inferred sectors
    label_box(ax, -1.65, 2.35, "Side AC\n(inferred 100%)", fc="#DCFCE7", ec=EMERALD, fontsize=7.6)
    label_box(ax, -1.55, -1.65, "Vertex A\n(inferred 100%)", fc="#DCFCE7", ec=EMERALD, fontsize=7.6)

    handles = [
        patches.Patch(facecolor="#93C5FD", edgecolor=STEEL, label="Confirmed: 8 outer cells (z1–z8)"),
        patches.Patch(facecolor="#86EFAC", edgecolor=EMERALD, label="Inferred Certain: 4 outer cells (AC & vertex A)"),
        patches.Patch(facecolor="#FDE68A", edgecolor=AMBER, label="Hypothetical: 3 bounded middle-depth cells"),
        patches.Patch(facecolor="#E2E8F0", edgecolor=SLATE, label="Interior (unobservable with cone): 6 cells"),
        Line2D([0], [0], color=NAVY, lw=1.6, label=r"Lines $h_{ab}^L=0$"),
        Line2D([0], [0], color=TEAL, lw=1.5, ls="--", label=r"Bisectors $h_{ab}^F=0$"),
        Line2D([0], [0], color=CRIMSON, lw=2.2, marker="o", markersize=4, label="Fast Tour (half-arc B -> C)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=True, edgecolor="#CBD5E1", fontsize=7.9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"Worked $n=3$ Overlay $\mathcal{A}_{LF}(3)$ at Step 3 (A=(0,0), B=(4,0), C=(1,3))")
    save_fig(fig, "fig12_overlay_n3_worked")


# ===========================================================================
# FIGURE 13: Exact n=5 Combined Overlay Complexity (186 cells)
# ===========================================================================
def fig13_n5_overlay_complexity():
    pts = np.array([
        [-1.8, -0.9],
        [1.7, -1.1],
        [2.1, 0.9],
        [0.1, 1.9],
        [-1.5, 1.1],
    ])
    names = ["A", "B", "C", "D", "E"]
    xlim, ylim = (-4.0, 4.2), (-3.8, 4.0)
    xg = np.linspace(xlim[0], xlim[1], 420)
    yg = np.linspace(ylim[0], ylim[1], 420)
    X, Y = np.meshgrid(xg, yg)

    code = compute_arrangement_code(X, Y, pts)
    out = is_outside_convex_hull_mask(X, Y, pts)
    ax_img = (~out).astype(int)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.pcolormesh(X, Y, ax_img, cmap=matplotlib.colors.ListedColormap(["#F8FAFC", "#E2E8F0"]),
                  shading="auto", zorder=0)

    for i in range(5):
        for j in range(i + 1, 5):
            draw_extended_line(ax, pts[i], pts[j], xlim, ylim, color=NAVY, lw=0.85, alpha=0.68, zorder=2)
            draw_bisector_line(ax, pts[i], pts[j], xlim, ylim, color=TEAL, lw=0.8, ls="--", alpha=0.62, zorder=2)

    ax.scatter(pts[:, 0], pts[:, 1], s=130, color=CRIMSON, edgecolor="white", lw=1.4, zorder=6)
    for p, nm in zip(pts, names):
        ax.text(p[0], p[1] + 0.25, nm, ha="center", fontsize=8.8, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=CRIMSON, lw=0.7), zorder=7)

    handles = [
        Line2D([0], [0], color=NAVY, lw=1.2, label=r"10 lines $h_{ab}^L = 0$"),
        Line2D([0], [0], color=TEAL, lw=1.2, ls="--", label=r"10 bisectors $h_{ab}^F = 0$"),
        patches.Patch(facecolor="#E2E8F0", edgecolor=SLATE, label="Interior of conv(P)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"Exact $\mathcal{A}_{LF}(5)$: 20 Lines Creating up to 186 Base Cells" + "\n"
                 r"(Motivates QSR Inference & Stratified Salience)")
    save_fig(fig, "fig13_n5_overlay_complexity")


# ===========================================================================
# FIGURE 14: Combinatorial Growth Curves & Super-Exponential Compression
# ===========================================================================
def fig14_combinatorial_growth_curves():
    ns = np.array([2, 3, 4, 5, 6])
    F_L = np.array([2, 7, 18, 41, 85])
    F_F = np.array([2, 6, 18, 46, 101])
    F_LF = np.array([4, 21, 71, 186, 410])
    import math
    synt = np.array([math.factorial(int(n)) ** 2 for n in ns], dtype=float)
    frac = 100.0 * F_LF / synt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax1.plot(ns, F_LF, color=CRIMSON, lw=2.3, marker="o", markersize=6.5, label=r"$F_{LF}(n)$ overlay ($\sim \frac{1}{2}n^4$)")
    ax1.plot(ns, F_F, color=TEAL, lw=2.0, ls="--", marker="s", markersize=5.8, label=r"$F_F(n)$ Voronoi ($\sim \frac{1}{8}n^4$)")
    ax1.plot(ns, F_L, color=NAVY, lw=2.0, ls=":", marker="^", markersize=6.2, label=r"$F_L(n)$ chirotope ($\sim \frac{1}{8}n^4$)")
    for n, y in zip(ns, F_LF):
        ax1.text(n - 0.05, y + 16, str(y), ha="center", fontsize=8.0, color=CRIMSON, fontweight="bold")
    ax1.set_xticks(ns)
    ax1.set_xlabel("Number of landmarks n")
    ax1.set_ylabel(r"Realizable base cells in $\mathbb{R}^2$")
    ax1.set_ylim(0, 470)
    ax1.set_title(r"(a) Exact Cell Counts ($n = 2 \ldots 6$)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.0)

    ax2.semilogy(ns, frac, color=NAVY, lw=2.4, marker="o", markersize=7.0, label=r"$F_{LF}(n)\, /\, (n!)^2$ [%]")
    ax2.fill_between(ns, frac, 1e-2, color="#BFDBFE", alpha=0.35)
    for n, p in zip(ns, frac):
        lbl = f"{p:.1f}%" if p >= 1.0 else f"{p:.3f}%"
        ax2.text(n, p * 1.48, lbl, ha="center", fontsize=8.0, color=NAVY, fontweight="bold")
    ax2.set_xticks(ns)
    ax2.set_xlabel("Number of landmarks n")
    ax2.set_ylabel("Realizable fraction (log scale) [%]")
    ax2.set_ylim(0.02, 260)
    ax2.set_title("(b) Compression vs Syntactic Space (n!)^2")
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.2)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig14_combinatorial_growth_curves")


# ===========================================================================
# FIGURE 15: Cross-Constraint Theorems 2.1 & 2.2 Schematics
# ===========================================================================
def fig15_cross_constraints_theorems():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6))

    # --- Panel A: Theorem 2.1 (Vertex Sector Convexity Barrier) ---
    q = np.array([0.0, 0.0])
    X = np.array([-1.7, 2.9])
    Y = np.array([1.9, 3.2])
    M = np.array([0.15, 2.05])
    Rmax = max(np.linalg.norm(X - q), np.linalg.norm(Y - q))

    tri = MplPolygon([q, X, Y], closed=True, facecolor="#EFF6FF", edgecolor=NAVY, lw=1.6, zorder=1)
    ax1.add_patch(tri)
    arc = patches.Arc(q, 2 * Rmax, 2 * Rmax, theta1=52, theta2=128, color=CRIMSON, lw=1.6, ls="--", zorder=2)
    ax1.add_patch(arc)
    ax1.plot([q[0], M[0]], [q[1], M[1]], color=EMERALD, lw=1.6, ls="-.", zorder=3)

    for p, nm, col in [(q, "q (robot)", STEEL), (X, "X", "#0F172A"), (Y, "Y", "#0F172A"), (M, "M", CRIMSON)]:
        ax1.scatter([p[0]], [p[1]], s=125, color=col, edgecolor="white", lw=1.3, zorder=6)
    ax1.text(q[0], q[1] - 0.32, "q (robot)", ha="center", fontsize=8.8, fontweight="bold", color=STEEL)
    ax1.text(X[0] - 0.25, X[1] + 0.12, "X", ha="center", fontsize=9.5, fontweight="bold")
    ax1.text(Y[0] + 0.25, Y[1] + 0.12, "Y", ha="center", fontsize=9.5, fontweight="bold")
    ax1.text(M[0] + 0.24, M[1] - 0.02, "M\n(inside qXY)", ha="left", va="center", fontsize=8.0,
            color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax1.text(0.0, 4.02, r"arc radius = $\max(\|X-q\|, \|Y-q\|)$", ha="center", fontsize=8.0, color=CRIMSON)
    ax1.text(0.0, -0.92, r"$\|M - q\| < \max(\|X-q\|, \|Y-q\|)$" + "\nM can NEVER be farthest!",
             ha="center", va="center", fontsize=8.2, color=NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, lw=0.8))
    ax1.set_xlim(-2.4, 2.7); ax1.set_ylim(-1.45, 4.5)
    ax1.set_aspect("equal"); ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title(r"(a) Theorem 2.1: Vertex Sector ($\chi(X,Y,M)=-1$)")

    # --- Panel B: Theorem 2.2 (Side Sector Obtuse-Angle Rule) ---
    X2 = np.array([-1.5, 0.0])
    Y2 = np.array([1.5, 0.0])
    P0 = np.array([0.0, 0.0])
    M_obt = np.array([0.25, 0.92])   # inside Thales circle -> obtuse (>90 deg)
    M_acu = np.array([0.55, 2.05])   # outside Thales circle -> acute (<90 deg)
    q2 = np.array([-0.15, -1.25])

    thales = patches.Circle(P0, 1.5, fill=False, edgecolor=TEAL, lw=1.7, ls="--", zorder=2,
                            label=r"Thales circle (diameter XY, $90^\circ$)")
    ax2.add_patch(thales)
    ax2.fill_between([-1.5, 1.5], [0, 0], [-1.7, -1.7], color="#F0FDF4", alpha=0.55, zorder=0)
    ax2.plot([X2[0], Y2[0]], [X2[1], Y2[1]], color=NAVY, lw=2.2, zorder=3)
    ax2.plot([X2[0], M_obt[0], Y2[0]], [X2[1], M_obt[1], Y2[1]], color=EMERALD, lw=1.4, zorder=3)
    ax2.plot([X2[0], M_acu[0], Y2[0]], [X2[1], M_acu[1], Y2[1]], color=CRIMSON, lw=1.3, ls=":", zorder=3)

    ax2.scatter([X2[0], Y2[0], P0[0]], [X2[1], Y2[1], P0[1]], s=110, color="#0F172A", edgecolor="white", lw=1.1, zorder=6)
    ax2.scatter([M_obt[0]], [M_obt[1]], s=120, color=EMERALD, edgecolor="white", lw=1.2, zorder=7)
    ax2.scatter([M_acu[0]], [M_acu[1]], s=120, color=CRIMSON, edgecolor="white", lw=1.2, zorder=7)
    ax2.scatter([q2[0]], [q2[1]], s=105, color=STEEL, edgecolor="white", lw=1.2, zorder=7)

    ax2.text(X2[0] - 0.25, -0.06, "X", fontsize=9.5, fontweight="bold", ha="center")
    ax2.text(Y2[0] + 0.25, -0.06, "Y", fontsize=9.5, fontweight="bold", ha="center")
    ax2.text(P0[0], -0.25, r"$P_0$", fontsize=8.3, ha="center", color=SLATE)
    ax2.text(M_obt[0] + 0.24, M_obt[1] + 0.14, r"$M_{\mathrm{obt}}$ (>90°)" + "\ncloser to $P_0$!",
             fontsize=7.7, color=EMERALD, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86))
    ax2.text(M_acu[0] + 0.22, M_acu[1] + 0.02, r"$M_{\mathrm{ac}}$ (<90°)" + "\nnever closest!",
             fontsize=7.7, color=CRIMSON, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86))
    ax2.text(q2[0] + 0.22, q2[1], "q (side sector)", fontsize=8.0, color=STEEL, fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86))

    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.6)
    ax2.set_xlim(-2.3, 2.5); ax2.set_ylim(-1.85, 2.7)
    ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title(r"(b) Theorem 2.2: Side Sector ($\chi(X,Y,M)=+1$)")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig15_cross_constraints_theorems")


# ===========================================================================
# FIGURE 16: Hypothesis Collapse |H_t| & Entropy H(H_t) on Worked n=3
# ===========================================================================
def fig16_hypothesis_collapse_n3():
    stages = ["0.\nPrior", "1.\nFrame z1", "2.\nArc B", "3.\nArc C", "4.\nProbe e1", "5.\nProbe e2/e3"]
    H_size = np.array([24, 12, 8, 6, 3, 1])
    H_ent = np.log2(H_size)
    x = np.arange(len(stages))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    ax1.step(x, H_size, where="post", color=NAVY, lw=2.3, zorder=3)
    ax1.scatter(x, H_size, s=80, color=CRIMSON, edgecolor="white", lw=1.2, zorder=5)
    for xi, yi in zip(x, H_size):
        ox = 0.0 if xi == 0 else 0.18
        ax1.text(xi + ox, yi + 0.95, str(yi), ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.3)
    ax1.set_ylabel(r"Compatible hypotheses $|\mathcal{H}_t|$")
    ax1.set_ylim(0, 28)
    ax1.set_title(r"(a) Version Space Size $|\mathcal{H}_t|$")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    ax2.plot(x, H_ent, color=TEAL, lw=2.4, marker="o", markersize=7.5, zorder=4)
    ax2.fill_between(x, H_ent, 0, color="#CCFBF1", alpha=0.55, zorder=1)
    for xi, hi in zip(x, H_ent):
        ax2.text(xi, hi + 0.20, f"{hi:.2f}", ha="center", fontsize=8.4, fontweight="bold", color=TEAL)
    drops = ["-1.00", "-0.58", "-0.42", "-1.00", "-1.58*"]
    for i, dr in enumerate(drops):
        xm = i + 0.56
        ym = 0.5 * (H_ent[i] + H_ent[i + 1]) + 0.28
        ax2.text(xm, ym, dr, ha="center", fontsize=7.5, color=CRIMSON, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=8.3)
    ax2.set_ylabel(r"Shannon entropy $\mathbb{H}(\mathcal{H}_t)$ [bits]")
    ax2.set_ylim(0, 5.4)
    ax2.set_title(r"(b) Entropy Collapse (Total: $\log_2 24 = 4.585$ bits)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.text(0.98, 0.94, "*Expected remaining:\n0.918 + (2/3)(1.000) = 1.585 bits",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.3, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1"))

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig16_hypothesis_collapse_n3")


# ===========================================================================
# FIGURE 17: BALD vs Raw Predictive Entropy Under VLM Noise
# ===========================================================================
def fig17_bald_vs_raw_entropy():
    cats = ["Noisy Bisector\n(50/50 VLM depth jitter;\nall hypotheses agree it is noisy)",
            "True Epistemic Disagreement\n(half predict v1, half predict v2;\nclean observation)"]
    raw_H = np.array([0.95, 0.99])
    noise_H = np.array([0.88, 0.15])
    bald = raw_H - noise_H

    x = np.arange(len(cats))
    w = 0.24
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    b1 = ax.bar(x - w, raw_H, width=w, color=SLATE, edgecolor="white", label=r"Raw predictive entropy $\mathbb{H}(Z_e)$")
    b2 = ax.bar(x, noise_H, width=w, color=AMBER, edgecolor="white", label=r"Aleatoric sensor noise $\mathbb{E}[\mathbb{H}(Z_e \mid H)]$")
    b3 = ax.bar(x + w, bald, width=w, color=EMERALD, edgecolor="white", label=r"Epistemic gain $\mathrm{EIG}_{\mathrm{BALD}}(e)$")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax.annotate("Ignored by BALD!", xy=(0 + w, bald[0] + 0.09), xytext=(0 + 0.28, 0.42),
                arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.3),
                fontsize=8.2, color=CRIMSON, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FEE2E2", ec=CRIMSON, lw=0.7))
    ax.annotate("Selected probe!", xy=(1 + w, bald[1] + 0.09), xytext=(1 + 0.23, 1.13),
                arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=1.3),
                fontsize=8.2, color=EMERALD, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#DCFCE7", ec=EMERALD, lw=0.7))

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Information [bits]")
    ax.set_ylim(0, 1.28)
    ax.set_title("BALD vs Raw Entropy on Noisy VLM Boundaries (Illustrative)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.0)
    save_fig(fig, "fig17_bald_vs_raw_entropy")


# ===========================================================================
# FIGURE 18: Phase 4 End-to-End Architecture Diagram
# ===========================================================================
def fig18_phase4_architecture():
    fig, ax = plt.subplots(figsize=(11.6, 5.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col="white", header_fc=None, lw=1.5, ls="-"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                              facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2)
        ax.add_patch(rect)
        if header_fc:
            hdr = FancyBboxPatch((x, y + h - 0.44), w, 0.44,
                                 boxstyle="round,pad=0.08,rounding_size=0.10",
                                 facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=3)
            ax.add_patch(hdr)
            ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center",
                    fontsize=8.3, fontweight="bold", color=title_col, zorder=4)
            ax.text(x + w / 2, y + (h - 0.44) / 2 - 0.02, body, ha="center", va="center",
                    fontsize=7.3, color="#1E293B", linespacing=1.28, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2 + 0.18, title, ha="center", va="center",
                    fontsize=8.1, fontweight="bold", color=title_col, zorder=4)
            ax.text(x + w / 2, y + h / 2 - 0.20, body, ha="center", va="center",
                    fontsize=7.1, color="#334155", linespacing=1.24, zorder=4)

    def arrow(x1, y1, x2, y2, color=NAVY, lw=1.6, ls="-", label=None, lx=None, ly=None, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=6,head_width=3.8",
                              color=color, linewidth=lw, linestyle=ls, zorder=5)
        ax.add_patch(arr)
        if label:
            ax.text(lx if lx is not None else 0.5 * (x1 + x2),
                    ly if ly is not None else 0.5 * (y1 + y2) + 0.16,
                    label, ha="center", va="center", fontsize=6.9, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=6)

    # Top main pipeline row (y = 3.25..4.95)
    box(0.25, 3.25, 1.85, 1.65, "1. Fast Tour", "Short perimeter arc\n+ 360° Sweeps\n(R1/R2/R3 events)\nO_0:t",
        "#EFF6FF", NAVY, header_fc=NAVY)
    box(2.50, 3.25, 1.75, 1.65, "2. Sweep Lifting", "Group R1 clusters\nPartial signatures\nomega_r = (sig, tau)\n+ cyclic order",
        "#F0FDFA", TEAL, header_fc=TEAL)
    box(4.65, 3.25, 2.30, 1.65, "3. Two-Engine QSR", "Engine A: QCN V1–V5\nO(n^4) no false neg.\nEngine B: SMC in C_n\n(R^(2n-4), eps_L<<eps_F)",
        "#EFF6FF", NAVY, header_fc=NAVY)
    box(7.35, 3.25, 2.05, 1.65, "4. Classify + L2", "CONF / CERT / HYP\nIMP (pruned) / BLK\nLevel-2 Nyquist r_in\n+ d_min, r_max filter",
        "#F0FDF4", EMERALD, header_fc=EMERALD)

    # Decision diamond
    dm = MplPolygon([(10.80, 4.86), (11.82, 4.07), (10.80, 3.28), (9.78, 4.07)],
                    closed=True, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.7, zorder=3)
    ax.add_patch(dm)
    ax.text(10.80, 4.07, "Ambiguous\n& budget\nleft?", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#92400E", zorder=4)

    # Forward arrows
    arrow(2.18, 4.07, 2.42, 4.07, NAVY)
    arrow(4.33, 4.07, 4.57, 4.07, TEAL)
    arrow(7.03, 4.07, 7.27, 4.07, NAVY)
    arrow(9.48, 4.07, 9.76, 4.07, EMERALD)

    # Bottom action row (y = 0.45..1.85) — generous vertical gap!
    box(0.25, 0.45, 3.85, 1.40, "Perception Layer & v3.2 Upgrade",
        "YOLOE / VLM -> SemanticTemporalFilter\nFuture v3.2: Temporal-Stereo / Motion Parallax\n(ephemeral 20–40 cm baseline lowers eps_F!)",
        "#F8FAFC", SLATE, title_col=NAVY, lw=1.3, ls="--")

    box(4.85, 0.45, 2.95, 1.40, "5. Active Probe (Max U(e))",
        "e* = argmax w_L2 * BALD(e) / Cost\nPush across w with current image\n(Zero persistent centroids!)",
        "#FFFBEB", AMBER, header_fc=AMBER)

    box(8.75, 0.45, 3.00, 1.40, "6. Lazy On-Demand Nav",
        "Dijkstra on CONF U CERT \\ BLK\nEgocentricImageController\nConfirm / Mark BLK / Update L1",
        "#F0FDF4", EMERALD, header_fc=EMERALD)

    # Vertical & clean feedback arrows (zero text-box collisions)
    arrow(1.18, 1.93, 1.18, 3.17, SLATE, ls="--", label="filtered z_k", lx=1.18, ly=2.55)
    arrow(10.80, 3.20, 10.80, 1.93, EMERALD, label="No", lx=11.12, ly=2.55)
    arrow(10.22, 3.60, 7.88, 1.65, AMBER, label="Yes (probe)", lx=9.22, ly=2.62)

    # Feedback: Probe -> Sweep Lifting
    arrow(5.10, 1.93, 3.55, 3.17, CRIMSON, ls="--", label="outcome (v / w' / blk)", lx=4.05, ly=2.55, rad=-0.08)
    # Feedback: Lazy Nav -> Two-Engine QSR (clean orthogonal route through gap at y=2.15..3.15!)
    arrow(8.95, 1.93, 6.10, 3.17, EMERALD, ls=":", label="unexpected z'", lx=7.55, ly=2.50, rad=0.06)

    ax.text(6.1, 5.45, "Phase 4 Closed-Loop Architecture: Fast Tour -> QSR Inference -> Active Probe -> Lazy Verification",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY)
    save_fig(fig, "fig18_phase4_architecture")


# ===========================================================================
# Main Runner
# ===========================================================================
def main():
    generators = [
        fig01_sensor_cone_and_relations,
        fig02_se2_slice_and_twist,
        fig03_fiber_s1_wheel,
        fig04_softmin_cell_barrier,
        fig05_gradient_funnel,
        fig06_exploration_bottleneck,
        fig07_nyquist_sliver_cells,
        fig08_left_of_n3_chirotope,
        fig09_in_front_of_n3_bisectors,
        fig10_n4_order_types,
        fig11_n4_delaunay_flip,
        fig12_overlay_n3_worked,
        fig13_n5_overlay_complexity,
        fig14_combinatorial_growth_curves,
        fig15_cross_constraints_theorems,
        fig16_hypothesis_collapse_n3,
        fig17_bald_vs_raw_entropy,
        fig18_phase4_architecture,
    ]
    for fn in generators:
        fn()
    print(f"\nGenerated {len(generators)} figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
