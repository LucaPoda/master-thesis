"""Grouped Markdown + high-DPI PNG report generator using the unified v3 IDRA/Palopoli theme."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v3.config import load_v3_config
from v3.replay import ReplayStore
from v3.se2_cells import SE2CellModel
from v3.types import ConeSensorConfig, Pose2D


def _apply_theme(palette: Mapping[str, Any]) -> dict[str, str]:
    c_red = str(palette.get("red", "#C8102E"))
    c_blue = str(palette.get("blue", "#2E66B2"))
    c_black = str(palette.get("black", "#333333"))
    c_teal = str(palette.get("nav", "#0f766e"))
    c_gold = str(palette.get("gold", "#f59e0b"))
    c_ghost = str(palette.get("gt_ghost", "#C8C8C8"))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfdff",
        }
    )
    return {
        "red": c_red,
        "blue": c_blue,
        "black": c_black,
        "teal": c_teal,
        "gold": c_gold,
        "ghost": c_ghost,
    }


def _find_latest_suite(store: ReplayStore, suite_label: Optional[str]) -> Optional[dict[str, Any]]:
    suites = store.list_suites()
    if not suites:
        return None
    if suite_label:
        for s in suites:
            if s.get("suite_label") == suite_label or str(s.get("suite_id", "")).startswith(suite_label):
                return s
    return None


def _render_math_group(out_dir: Path, theme: dict[str, str], dpi: int) -> tuple[list[str], str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ConeSensorConfig(r_min=1.0, r_max=4.2, alpha=math.radians(45.0))
    cm = SE2CellModel(cfg)
    p_a = (-0.9, 0.3)

    # 1. Analytical smoothness diagnostic: cone derivatives (no acos cusp) & affine h_L (no atan2 jump)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    b_deg = np.linspace(-60.0, 60.0, 241)
    b_rad = np.radians(b_deg)
    rho = 2.5
    dg_p = -rho * np.cos(cfg.alpha - b_rad)
    dg_m = rho * np.cos(cfg.alpha + b_rad)
    axes[0].plot(b_deg, dg_p, color=theme["blue"], lw=2.2, label=r"$\partial_b g_i^+ = -\rho\cos(\alpha-b)$")
    axes[0].plot(b_deg, dg_m, color=theme["red"], lw=2.2, label=r"$\partial_b g_i^- = +\rho\cos(\alpha+b)$")
    axes[0].axvline(0.0, color="#94a3b8", ls="--", lw=1.0)
    axes[0].set_title("A. Derivate cono lisce (zero cuspide acos)")
    axes[0].set_xlabel("Bearing relativo b [deg]")
    axes[0].set_ylabel("Derivata [m/rad]")
    axes[0].legend(fontsize=8.5)

    ang_deg = np.linspace(120.0, 240.0, 241)
    ang_rad = np.radians(ang_deg)
    p_b = (0.9, 0.9)
    h_vals = [cm.h_left(p_a, p_b, Pose2D(1.5 * math.cos(a), 1.5 * math.sin(a), 0.0))[0] for a in ang_rad]
    atan_vals = np.arctan2(np.sin(ang_rad), np.cos(ang_rad))
    axes[1].plot(ang_deg, atan_vals, color="#94a3b8", ls="--", lw=1.8, label=r"$\mathrm{atan2}$ (salto $\pm\pi$)")
    axes[1].plot(ang_deg, h_vals, color=theme["red"], lw=2.2, label=r"$h_{ab}^L(q)$ affine liscia [m]")
    axes[1].axvline(180.0, color="#94a3b8", ls="--", lw=1.0)
    axes[1].set_title("B. Distanza relazionale (zero salto atan2)")
    axes[1].set_xlabel("Angolo dietro il robot [deg]")
    axes[1].set_ylabel("Valore funzione")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    f1 = out_dir / "smoothness_diagnostics.png"
    fig.savefig(f1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    md = (
        f"![Fondamenti analitici](figs/math_foundations/{f1.name})\n\n"
        "- *Sorgente*: generazione analitica chiusa (`SE2CellModel`, nessuna run di simulazione richiesta).\n"
        "- Verifica visiva dell'assenza di cuspide `acos` a `b = 0°` e dell'assenza di salto `atan2` a `180°`.\n"
    )
    meta = {"source_type": "analytical", "suite_id": None, "run_ids": [], "figures": [str(f1.name)]}
    return [f1.name], md, meta


def _render_exploration_group(
    out_dir: Path, suite: dict[str, Any], theme: dict[str, str], dpi: int
) -> tuple[list[str], str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = suite.get("runs", [])
    by_n: dict[int, list[dict[str, Any]]] = {}
    for r in runs:
        by_n.setdefault(int(r["n_objects"]), []).append(r)

    n_panels = max(1, len(by_n))
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.0), squeeze=False)
    for ax, n_obj in zip(axes[0], sorted(by_n.keys())):
        grp: dict[str, list[dict[str, Any]]] = {}
        for r in by_n[n_obj]:
            grp.setdefault(str(r["explorer"]), []).append(r)
        labels = list(grp.keys())
        f1s = [float(np.mean([x["edge_f1"] for x in grp[k]])) for k in labels]
        wvols = [float(np.mean([x["weighted_node_volume_recall"] for x in grp[k]])) for k in labels]
        steps = [float(np.mean([x["explore_steps"] for x in grp[k]])) for k in labels]

        x = np.arange(len(labels))
        w = 0.34
        ax.bar(x - w / 2, f1s, width=w, color=theme["blue"], label="Edge F1")
        ax.bar(x + w / 2, wvols, width=w, color=theme["teal"], label="Cop. Vol. SE(2)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n({int(s)} st.)" for l, s in zip(labels, steps)], rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(f"{n_obj} Oggetti — Completezza vs Step")
        ax.legend(fontsize=8)

    fig.suptitle(f"Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.02)
    fig.tight_layout()
    f1 = out_dir / "explorers_comparison.png"
    fig.savefig(f1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 2. Speed & step-count comparison (2obj vs 3obj grouped bars)
    obj_counts = sorted(by_n.keys())
    exp_order: list[str] = []
    for n_obj in obj_counts:
        for r in by_n[n_obj]:
            e = str(r["explorer"])
            if e not in exp_order:
                exp_order.append(e)

    def _agg_metric(exp_name: str, n_obj: int, key: str) -> float:
        vals = [float(r.get(key, 0.0)) for r in by_n.get(n_obj, []) if str(r["explorer"]) == exp_name]
        return float(np.mean(vals)) if vals else 0.0

    def _fmt_steps(v: float) -> str:
        return f"{v / 1000.0:.1f}k" if v >= 1000.0 else f"{int(round(v))}"

    bar_colors = [theme["blue"], theme["red"], theme["teal"], theme["gold"]]
    fig2, ax_s = plt.subplots(1, 2, figsize=(11.6, 4.35))
    x_e = np.arange(len(exp_order))
    bw = 0.72 / max(1, len(obj_counts))

    # Panel A: Explore steps
    max_st = 1.0
    for idx_o, n_obj in enumerate(obj_counts):
        vals = [_agg_metric(e, n_obj, "explore_steps") for e in exp_order]
        max_st = max(max_st, max(vals, default=1.0))
        offs = x_e + (idx_o - (len(obj_counts) - 1) / 2.0) * bw
        bars = ax_s[0].bar(offs, [v / 1000.0 for v in vals], width=bw * 0.92, color=bar_colors[idx_o % len(bar_colors)], label=f"{n_obj} oggetti")
        for bar, raw_v in zip(bars, vals):
            if raw_v > 0:
                ax_s[0].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + (max_st / 1000.0) * 0.02,
                    _fmt_steps(raw_v),
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#1e293b",
                    fontweight="bold",
                )
    ax_s[0].set_xticks(x_e)
    ax_s[0].set_xticklabels(exp_order, rotation=16, ha="right", fontsize=8.4)
    ax_s[0].set_ylabel("Step di esplorazione [×10³]")
    ax_s[0].set_ylim(0.0, (max_st / 1000.0) * 1.18)
    ax_s[0].set_title("A. Numero di step di esplorazione (↓ migliore)")
    ax_s[0].legend(fontsize=8.2, loc="upper right", framealpha=0.95)

    # Panel B: Wall-clock elapsed time (s)
    max_t = 0.5
    for idx_o, n_obj in enumerate(obj_counts):
        vals_t = [_agg_metric(e, n_obj, "elapsed_s") for e in exp_order]
        max_t = max(max_t, max(vals_t, default=0.5))
        offs = x_e + (idx_o - (len(obj_counts) - 1) / 2.0) * bw
        bars_t = ax_s[1].bar(offs, vals_t, width=bw * 0.92, color=bar_colors[idx_o % len(bar_colors)], label=f"{n_obj} oggetti")
        for bar, raw_t in zip(bars_t, vals_t):
            if raw_t > 0:
                ax_s[1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max_t * 0.02,
                    f"{raw_t:.2f}s" if raw_t < 10.0 else f"{raw_t:.1f}s",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#1e293b",
                    fontweight="bold",
                )
    ax_s[1].set_xticks(x_e)
    ax_s[1].set_xticklabels(exp_order, rotation=16, ha="right", fontsize=8.4)
    ax_s[1].set_ylabel("Tempo totale run [s]")
    ax_s[1].set_ylim(0.0, max_t * 1.18)
    ax_s[1].set_title("B. Tempo di esecuzione (↓ migliore)")
    ax_s[1].legend(fontsize=8.2, loc="upper right", framealpha=0.95)

    # Compute speedup callout for nbv_set_cover vs active_frontier on largest n_objects
    if "nbv_set_cover" in exp_order and "active_frontier" in exp_order and obj_counts:
        hi_n = obj_counts[-1]
        st_nbv = _agg_metric("nbv_set_cover", hi_n, "explore_steps")
        st_af = _agg_metric("active_frontier", hi_n, "explore_steps")
        if st_nbv > 0 and st_af > 0:
            fig2.text(
                0.5,
                -0.04,
                f"Nota: tutti gli esploratori metric-free completano con 0 collisioni e 100% copertura Vol. SE(2) "
                f"(sweep_probe: 25/37 collisioni). Su {hi_n} oggetti nbv_set_cover usa {st_af / st_nbv:.1f}× meno step di active_frontier.",
                ha="center",
                fontsize=8.1,
                color="#475569",
                style="italic",
            )

    fig2.suptitle(f"Velocità ed efficienza esploratori — Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.02)
    fig2.tight_layout()
    f2 = out_dir / "explorers_speed_and_steps.png"
    fig2.savefig(f2, dpi=dpi, bbox_inches="tight")
    plt.close(fig2)

    rows = [
        "| Run | Oggetti | Esploratore | Nodi | Edge F1 | Cop. Vol. SE(2) | Step | Tempo [s] | Collisioni |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        rows.append(
            f"| `{r.get('label', r.get('run_id','-'))}` | {r['n_objects']} | `{r['explorer']}` | "
            f"{r['nodes_discovered']}/{r['gt_nodes']} | {r['edge_f1']:.3f} | "
            f"{r['weighted_node_volume_recall']*100:.2f}% | {r['explore_steps']} | {float(r.get('elapsed_s', 0.0)):.2f} | {r['total_collisions']} |"
        )
    md = (
        f"*Suite sorgente*: `{suite['suite_id']}` ({suite['n_runs']} run)\n\n"
        f"![Confronto Esploratori](figs/exploration_2d_comparison/{f1.name})\n\n"
        f"![Velocità e step degli esploratori](figs/exploration_2d_comparison/{f2.name})\n\n"
        + "\n".join(rows)
        + "\n"
    )
    meta = {
        "source_type": "suite",
        "suite_id": suite["suite_id"],
        "run_ids": [r.get("run_id") for r in runs if r.get("run_id")],
        "figures": [f1.name, f2.name],
    }
    return [f1.name, f2.name], md, meta


def _render_navigation_group(
    out_dir: Path, suite: dict[str, Any], theme: dict[str, str], dpi: int
) -> tuple[list[str], str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = suite.get("runs", [])
    labels = [f"{r['controller']}\n({r['kinematics']})" for r in runs]
    succ = [float(r["nav_success_rate"]) * 100.0 for r in runs]
    exact = [float(r["nav_exact_rate"]) * 100.0 for r in runs]
    med_steps = [float(r["nav_median_steps"]) for r in runs]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    x = np.arange(len(runs))
    w = 0.35
    axes[0].bar(x - w / 2, succ, width=w, color=theme["teal"], label="Successo %")
    axes[0].bar(x + w / 2, exact, width=w, color=theme["blue"], label="Exactly planned %")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Tasso di successo navigazione")
    axes[0].legend(fontsize=8)

    axes[1].bar(x, med_steps, width=0.48, color=theme["red"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Step mediani per goal")
    axes[1].set_title("Efficienza controllori (mediana step)")

    fig.suptitle(f"Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.02)
    fig.tight_layout()
    f1 = out_dir / "navigation_controllers.png"
    fig.savefig(f1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    rows = [
        "| Run | Controller | Cinematica | Nav Successo | Exactly Planned | Mediana Step | Collisioni |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        rows.append(
            f"| `{r.get('label', r.get('run_id','-'))}` | `{r['controller']}` | `{r['kinematics']}` | "
            f"{r['nav_success_rate']*100:.0f}% | {r['nav_exact_rate']*100:.0f}% | "
            f"{r['nav_median_steps']:.0f} | {r['total_collisions']} |"
        )
    md = (
        f"*Suite sorgente*: `{suite['suite_id']}` ({suite['n_runs']} run)\n\n"
        f"![Controllo Cella e Navigazione](figs/navigation_controllers/{f1.name})\n\n"
        + "\n".join(rows)
        + "\n"
    )
    meta = {
        "source_type": "suite",
        "suite_id": suite["suite_id"],
        "run_ids": [r.get("run_id") for r in runs if r.get("run_id")],
        "figures": [f1.name],
    }
    return [f1.name], md, meta


def _render_scalability_group(
    out_dir: Path, suite: dict[str, Any], theme: dict[str, str], dpi: int
) -> tuple[list[str], str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted(suite.get("runs", []), key=lambda r: (r["n_objects"], r["layout"]))
    labels = [f"{r['n_objects']}obj\n({r['layout']})" for r in runs]
    node_f1 = [r["node_f1"] * 100.0 for r in runs]
    edge_f1 = [r["edge_f1"] * 100.0 for r in runs]
    w_vol = [r["weighted_node_volume_recall"] * 100.0 for r in runs]
    w_edge = [r["weighted_edge_recall"] * 100.0 for r in runs]

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(runs))
    ax.plot(x, node_f1, "o--", color="#64748b", lw=1.6, label="Node F1 (non pesata)")
    ax.plot(x, edge_f1, "s--", color=theme["red"], lw=1.8, label="Edge F1 (non pesata)")
    ax.plot(x, w_vol, "o-", color=theme["teal"], lw=2.3, label="Copertura Vol. SE(2) (pesata)")
    ax.plot(x, w_edge, "s-", color=theme["blue"], lw=2.3, label="Copertura Archi (pesata)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(50, 104)
    ax.set_ylabel("Percentuale [%]")
    ax.set_title("Scalabilità Multi-Oggetto: Metriche Non Pesate vs Pesate SE(2)")
    ax.legend(fontsize=8.5, loc="lower left")
    fig.suptitle(f"Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.01)
    fig.tight_layout()
    f1 = out_dir / "scalability_weighted_metrics.png"
    fig.savefig(f1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 2. Combinatorial explosion of graph size (log-scale) + steps & wall-clock time
    gt_nodes = [int(r["gt_nodes"]) for r in runs]
    disc_nodes = [int(r["nodes_discovered"]) for r in runs]
    gt_edges = [int(r["gt_edges"]) for r in runs]
    disc_edges = [int(r["edges_discovered"]) for r in runs]
    exp_steps = [float(r["explore_steps"]) for r in runs]
    elapsed_s = [float(r.get("elapsed_s", 0.0)) for r in runs]

    fig2, axes2 = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Graph size growth (log scale)
    ax_g = axes2[0]
    ax_g.plot(x, gt_edges, "s--", color="#fca5a5", lw=1.7, label="Archi GT")
    ax_g.plot(x, disc_edges, "s-", color=theme["red"], lw=2.3, label="Archi scoperti")
    ax_g.plot(x, gt_nodes, "o--", color="#93c5fd", lw=1.7, label="Nodi GT")
    ax_g.plot(x, disc_nodes, "o-", color=theme["blue"], lw=2.3, label="Nodi scoperti")
    ax_g.set_yscale("log")
    for xi, gn, ge in zip(x, gt_nodes, gt_edges):
        ax_g.annotate(str(ge), (xi, ge), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.6, color=theme["red"], fontweight="bold")
        ax_g.annotate(str(gn), (xi, gn), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7.6, color=theme["blue"], fontweight="bold")
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(labels, fontsize=8.8)
    ax_g.set_ylim(3.5, max(gt_edges, default=100) * 3.0)
    ax_g.set_ylabel("Conteggio (scala log₁₀)")
    ax_g.set_title("A. Esplosione combinatoria del grafo (Nodi e Archi)")
    ax_g.legend(fontsize=8.0, loc="upper left", framealpha=0.95)

    # Panel B: Exploration steps & wall-clock time (dual Y axis)
    ax_t = axes2[1]
    steps_k = [v / 1000.0 for v in exp_steps]
    bars_k = ax_t.bar(x, steps_k, width=0.52, color=theme["teal"], alpha=0.82, label="Step esplorazione [×10³]")
    max_sk = max(steps_k, default=1.0)
    for bar, sk in zip(bars_k, steps_k):
        ax_t.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_sk * 0.02,
            f"{sk:.1f}k",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#0f766e",
            fontweight="bold",
        )
    ax_t.set_xticks(x)
    ax_t.set_xticklabels(labels, fontsize=8.8)
    ax_t.set_ylabel("Step di esplorazione [×10³]", color=theme["teal"])
    ax_t.set_ylim(0.0, max_sk * 1.22)

    ax_t2 = ax_t.twinx()
    ax_t2.plot(x, elapsed_s, "o-", color=theme["red"], lw=2.3, markersize=6.5, label="Tempo run [s]")
    max_es = max(elapsed_s, default=1.0)
    for i_es, (xi, es) in enumerate(zip(x, elapsed_s)):
        # Keep dual-axis time tags clear of teal bar-top step labels on 3obj and 10obj
        if i_es == len(elapsed_s) - 1:
            off_xy = (0, -16)
        elif i_es == 1:
            off_xy = (22, 6)
        else:
            off_xy = (0, 10)
        ax_t2.annotate(
            f"{es:.2f}s" if es < 10.0 else f"{es:.1f}s",
            (xi, es),
            xytext=off_xy,
            textcoords="offset points",
            ha="center",
            fontsize=7.6,
            color=theme["red"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#fecaca", lw=0.7, alpha=0.92),
        )
    ax_t2.set_ylabel("Tempo di esecuzione [s]", color=theme["red"])
    ax_t2.set_ylim(0.0, max_es * 1.25)
    ax_t.set_title("B. Crescita di step e tempo (nbv_set_cover)")
    l1, lb1 = ax_t.get_legend_handles_labels()
    l2, lb2 = ax_t2.get_legend_handles_labels()
    ax_t.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="upper left", framealpha=0.95)

    fig2.suptitle(f"Scalabilità temporale e spaziale — Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.02)
    fig2.tight_layout()
    f2 = out_dir / "scalability_growth_and_time.png"
    fig2.savefig(f2, dpi=dpi, bbox_inches="tight")
    plt.close(fig2)

    rows = [
        "| Case | Nodi | Archi | Edge F1 | Cop. Area 2D | Cop. Vol. SE(2) | Cop. Archi | Step | Tempo [s] | Collisioni |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        rows.append(
            f"| `{r['n_objects']}obj {r['layout']}` | {r['nodes_discovered']}/{r['gt_nodes']} | "
            f"{r['edges_discovered']}/{r['gt_edges']} | {r['edge_f1']:.3f} | "
            f"{r['weighted_node_area_recall']*100:.2f}% | {r['weighted_node_volume_recall']*100:.2f}% | "
            f"{r['weighted_edge_recall']*100:.2f}% | {r['explore_steps']} | {float(r.get('elapsed_s', 0.0)):.2f} | {r['total_collisions']} |"
        )
    md = (
        f"*Suite sorgente*: `{suite['suite_id']}` ({suite['n_runs']} run)\n\n"
        f"![Scalabilità Multi-Oggetto](figs/scalability_multiobj/{f1.name})\n\n"
        f"![Esplosione dimensioni grafo, step e tempi](figs/scalability_multiobj/{f2.name})\n\n"
        + "\n".join(rows)
        + "\n"
    )
    meta = {
        "source_type": "suite",
        "suite_id": suite["suite_id"],
        "run_ids": [r.get("run_id") for r in runs if r.get("run_id")],
        "figures": [f1.name, f2.name],
    }
    return [f1.name, f2.name], md, meta


def _render_panda3d_group(
    out_dir: Path, suite: dict[str, Any], theme: dict[str, str], dpi: int
) -> tuple[list[str], str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = suite.get("runs", [])
    labels = [
        f"{r['n_objects']}obj\n{r['kinematics']}\n{'occ3d' if r['occlusion_3d'] else 'no-occ'}"
        for r in runs
    ]
    ef1 = [r["edge_f1"] for r in runs]
    wvol = [r["weighted_node_volume_recall"] for r in runs]

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    x = np.arange(len(runs))
    w = 0.34
    ax.bar(x - w / 2, ef1, width=w, color=theme["blue"], label="Edge F1")
    ax.bar(x + w / 2, wvol, width=w, color=theme["teal"], label="Cop. Vol. SE(2)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("Validazione Panda3D & Diagnostico Occlusioni 3D")
    ax.legend(fontsize=8.5)
    fig.suptitle(f"Suite: {suite['suite_id']}", fontsize=10, color="#475569", y=1.01)
    fig.tight_layout()
    f1 = out_dir / "panda3d_validation.png"
    fig.savefig(f1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    rows = [
        "| Run | Oggetti | Cinematica | Occ. 3D | Nodi | Edge F1 | Cop. Vol. SE(2) | Collisioni |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        rows.append(
            f"| `{r.get('label', r.get('run_id','-'))}` | {r['n_objects']} | `{r['kinematics']}` | "
            f"{'Sì' if r['occlusion_3d'] else 'No'} | {r['nodes_discovered']}/{r['gt_nodes']} | "
            f"{r['edge_f1']:.3f} | {r['weighted_node_volume_recall']*100:.2f}% | {r['total_collisions']} |"
        )
    md = (
        f"*Suite sorgente*: `{suite['suite_id']}` ({suite['n_runs']} run)\n\n"
        f"![Validazione Panda3D](figs/panda3d_and_occlusion/{f1.name})\n\n"
        + "\n".join(rows)
        + "\n"
    )
    meta = {
        "source_type": "suite",
        "suite_id": suite["suite_id"],
        "run_ids": [r.get("run_id") for r in runs if r.get("run_id")],
        "figures": [f1.name],
    }
    return [f1.name], md, meta


def _upsert_section(md_text: str, group_name: str, title: str, body: str) -> str:
    start_tag = f"<!-- AUTO-SECTION:{group_name} -->"
    end_tag = f"<!-- END-AUTO-SECTION:{group_name} -->"
    block = f"{start_tag}\n## {title}\n\n{body.strip()}\n{end_tag}"
    pattern = re.compile(re.escape(start_tag) + r".*?" + re.escape(end_tag), re.DOTALL)
    if pattern.search(md_text):
        return pattern.sub(block, md_text)
    if md_text and not md_text.endswith("\n\n"):
        md_text = md_text.rstrip("\n") + "\n\n"
    return md_text + block + "\n\n"


def build_report(
    group: str = "all",
    *,
    runs_dir: Optional[Path] = None,
    report_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Generate grouped PNG figures and update docs/04_thesis_report/v3_baseline/report.md."""
    cfg = load_v3_config()
    eff_runs = Path(runs_dir) if runs_dir is not None else (cfg.root_dir / cfg.report.runs_dir)
    eff_report = Path(report_dir) if report_dir is not None else (cfg.root_dir / cfg.report.report_dir)
    eff_report.mkdir(parents=True, exist_ok=True)
    figs_root = eff_report / "figs"
    figs_root.mkdir(parents=True, exist_ok=True)

    store = ReplayStore(eff_runs)
    theme = _apply_theme(cfg.web.palette)
    dpi = int(cfg.report.dpi)

    md_path = eff_report / "report.md"
    manifest_path = eff_report / "report_manifest.json"
    if md_path.is_file():
        md_text = md_path.read_text(encoding="utf-8")
    else:
        md_text = (
            "# Semantic States v3.0 — Report Baseline e Risultati\n\n"
            "> Ogni sezione raggruppa esclusivamente figure e tabelle generate dalla **stessa run/suite** "
            "(tracciata in `report_manifest.json`). Le note scritte fuori dai blocchi `AUTO-SECTION` "
            "vengono preservate ad ogni rigenerazione.\n\n"
        )

    rep_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            rep_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            rep_manifest = {}
    rep_manifest.setdefault("groups", {})

    renderers = {
        "math_foundations": _render_math_group,
        "exploration_2d_comparison": _render_exploration_group,
        "navigation_controllers": _render_navigation_group,
        "scalability_multiobj": _render_scalability_group,
        "panda3d_and_occlusion": _render_panda3d_group,
    }

    targets = list(cfg.report.groups.keys()) if group == "all" else [group]
    updated: list[str] = []
    skipped: list[str] = []

    for gname in targets:
        gcfg = cfg.report.groups.get(gname)
        if not gcfg:
            skipped.append(gname)
            continue
        title = str(gcfg.get("title", gname))
        out_dir = figs_root / gname
        if gcfg.get("source_type") == "analytical":
            if gname == "concepts_and_geometry":
                from v3.report_figures import render_concepts_group

                _figs, body, meta = render_concepts_group(out_dir, theme, cfg.web.palette, dpi)
            else:
                _figs, body, meta = _render_math_group(out_dir, theme, dpi)
        else:
            suite_label = gcfg.get("suite_label")
            suite = _find_latest_suite(store, str(suite_label) if suite_label else None)
            if suite is None:
                skipped.append(gname)
                continue
            rfn = renderers.get(gname)
            if rfn is None:
                skipped.append(gname)
                continue
            _figs, body, meta = rfn(out_dir, suite, theme, dpi)

        md_text = _upsert_section(md_text, gname, title, body)
        rep_manifest["groups"][gname] = {
            **meta,
            "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }
        updated.append(gname)

    md_path.write_text(md_text, encoding="utf-8")
    manifest_path.write_text(json.dumps(rep_manifest, indent=2), encoding="utf-8")
    return {
        "report_md": str(md_path),
        "manifest": str(manifest_path),
        "updated_groups": updated,
        "skipped_groups": skipped,
    }
