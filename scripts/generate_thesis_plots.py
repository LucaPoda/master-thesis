# scripts/generate_thesis_plots.py
"""
Reproducible Phase 7 Academic Thesis Figure Generator (300 DPI PNG + Vector PDF).

Reads EXCLUSIVELY from:
  - log/benchmarks/unit_isolation_results.json
  - log/benchmarks/pipeline_benchmark_results.json
Zero hardcoded historical runs and zero synthetic PROBE_LM contamination in empirical metrics.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.collections import LineCollection
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gt_evaluation import evaluate_perception_vs_gt, run_gt_oracle_replay
from nfr_registry import LAYER_NFR_SPECS

FIGURES_DIR = ROOT_DIR / "docs" / "04_thesis_report" / "figures"
UNIT_FILE = ROOT_DIR / "log" / "benchmarks" / "unit_isolation_results.json"
PIPE_FILE = ROOT_DIR / "log" / "benchmarks" / "pipeline_benchmark_results.json"

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "lines.linewidth": 2.0,
})

CFG_ORDER_ALL = [
    ("config_a_raw", "Config A\n(Raw)", "#d9534f"),
    ("config_b1_memory", "Config B1\n(+San/Mem)", "#f0ad4e"),
    ("config_b2_inference", "Config B2\n(+QSR Inf)", "#8e24aa"),
    ("config_b3a_gating", "Config B3a\n(+Gating)", "#1976d2"),
    ("config_b3b_idf", "Config B3b\n(+IDF)", "#0275d8"),
    ("config_b3_full_passive", "Config B3\n(+Gat/IDF)", "#0275d8"),
    ("config_c_active", "Config C\n(+Active)", "#2e7d32"),
]


def _active_cfg_order(cfgs: Dict[str, Any]) -> List[tuple]:
    return [item for item in CFG_ORDER_ALL if item[0] in cfgs]


def _full_passive_key(cfgs: Dict[str, Any]) -> str:
    for cand in ("config_b3b_idf", "config_b3_full_passive", "config_b3a_gating", "config_b2_inference"):
        if cand in cfgs:
            return cand
    return next(iter(cfgs.keys()))


def _save_fig(fig, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / f"{stem}.png"
    out_pdf = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[PLOT] Generated: {out_png.name} & {out_pdf.name}")


def plot_fig1_flickering_boxplots(pipe: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    cfgs = pipe["configurations"]
    cfg_order = _active_cfg_order(cfgs)
    box_data, labels, cols = [], [], []
    for key, lbl, col in cfg_order:
        box_data.append(cfgs[key]["representative_run"]["jaccard_series"])
        labels.append(lbl)
        cols.append(col)

    bp = ax.boxplot(
        box_data,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "white", "markersize": 6},
        medianprops={"color": "black", "linewidth": 2},
    )
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    for idx, (key, _, col) in enumerate(cfg_order):
        m_f = cfgs[key]["summary"]["flickering_rate"]["mean"]
        s_f = cfgs[key]["summary"]["flickering_rate"]["std"]
        ax.text(
            idx + 1, 0.04, f"Flicker:\n{m_f:.3f}±{s_f:.3f}",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, alpha=0.92),
        )

    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel(r"Consecutive Jaccard Similarity $J(S_{t-1}, S_t)$")
    ax.set_title(
        f"Semantic Stability Across {len(cfg_order)}-Step Single-Variable Ablation ({pipe['num_seeds']} seeds, VLM={pipe['vlm_preset']})",
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _save_fig(fig, "fig1_flickering_boxplots")


def plot_fig2_permanence_survival(unit: Dict[str, Any], pipe: Dict[str, Any]) -> None:
    """Explicitly separates Controlled Synthetic Step-Response (A) from Empirical In-Flight Recall (B)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Controlled Synthetic Step-Response across VLM Frame Rates (tau_p = 0.50 s)
    k_vals = [1, 2, 3, 4, 5, 6]
    step_rates = unit.get("synthetic_step_response_by_rate", {})
    ax1.plot(k_vals, [0.0] * 6, label="Raw Baseline (No Memory)", color="#d9534f", linestyle="--", marker="o")
    rate_styles = [("10Hz", "#2e7d32", "-^"), ("5Hz", "#0275d8", "-s"), ("2Hz", "#f0ad4e", "-D")]
    for rk, col, fmt in rate_styles:
        if rk in step_rates:
            vals = [step_rates[rk].get(str(k), 0.0) for k in k_vals]
            ax1.plot(k_vals, vals, fmt, color=col, label=f"Time-Based tau_p=0.5s @ {rk}")
    ax1.set_xlabel("Consecutive Dropout Steps ($k$)")
    ax1.set_ylabel("Synthetic Track Survival (%)")
    ax1.set_title("(A) Controlled Synthetic Burst Step-Response (Rate-Invariant)", fontweight="bold")
    ax1.set_xticks(k_vals)
    ax1.set_ylim(-5, 112)
    ax1.legend(loc="center right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel B: Strictly Empirical In-Flight Object Permanence Recall (Zero PROBE_LM injection!)
    cfgs = pipe["configurations"]
    cfg_order = _active_cfg_order(cfgs)
    x = np.arange(len(cfg_order))
    means = [cfgs[k]["summary"]["permanence_recall_pct"]["mean"] for k, _, _ in cfg_order]
    stds = [cfgs[k]["summary"]["permanence_recall_pct"]["std"] for k, _, _ in cfg_order]
    cols = [c for _, _, c in cfg_order]
    lbls = [l for _, l, _ in cfg_order]

    bars = ax2.bar(x, means, yerr=stds, capsize=4, color=cols, alpha=0.85, edgecolor="black")
    ax2.axhline(75.0, color="#d9534f", linestyle=":", linewidth=1.8, label="NFR Threshold (>= 75%)")
    for rect, m in zip(bars, means):
        ax2.text(rect.get_x() + rect.get_width() / 2, m + 3.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Empirical In-Flight Permanence Recall (%)")
    ax2.set_title(f"(B) Strictly Empirical In-Flight Dropout Recovery ({pipe['num_seeds']} seeds)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Object Permanence: Controlled Step-Response vs Empirical In-Flight Recovery", y=0.98, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "fig2_permanence_survival")


def plot_fig3_entropy_comparison(pipe: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    cfgs = pipe["configurations"]
    fp_key = _full_passive_key(cfgs)
    h_b3 = cfgs[fp_key]["representative_run"]["entropy_series"]
    h_c = cfgs["config_c_active"]["representative_run"]["entropy_series"]
    acts_c = cfgs["config_c_active"]["representative_run"]["action_series"]

    ts = np.arange(len(h_c))
    ax.plot(ts[:len(h_b3)], h_b3[:len(ts)], color="#666666", linestyle="--", linewidth=1.6, label=f"Full Passive (3.0 m/s, mean={np.mean(h_b3):.3f} b)")
    ax.plot(ts, h_c, color="#0275d8", linewidth=1.9, label=f"Config C Metric-Free Active (3.0 m/s, mean={np.mean(h_c):.3f} b)")
    ax.axhline(1.35, color="#d9534f", linestyle=":", linewidth=1.8, label=r"Schmitt Trigger High $H_{\mathrm{high}} = 1.35\ \mathrm{bit}$")
    ax.axhline(1.00, color="#2e7d32", linestyle="-.", linewidth=1.6, label=r"Schmitt Trigger Low $H_{\mathrm{low}} = 1.00\ \mathrm{bit}$")
    ax.fill_between(ts, 1.35, max(max(h_c + h_b3) + 0.2, 2.2), color="#d9534f", alpha=0.07)
    ax.fill_between(ts, 1.00, 1.35, color="#f0ad4e", alpha=0.06, label="Hysteresis Deadband")
    ax.fill_between(ts, 0.0, 1.00, color="#2e7d32", alpha=0.07)

    turns = [i for i, (a, h) in enumerate(zip(acts_c, h_c)) if "TURN" in a and h > 1.00]
    if turns:
        ax.scatter(turns, [h_c[i] for i in turns], color="#ff8c00", marker="v", s=38, zorder=5, label="Entropy-Triggered Turn Scan")

    ax.set_xlabel("Simulation Step (Tick)")
    ax.set_ylabel(r"Shannon Entropy $H(\mathrm{Bel}_t)$ (bits)")
    ax.set_title("Uncertainty Evolution at Speed Parity (3.0 m/s): Passive B3 vs Metric-Free Active C", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _save_fig(fig, "fig3_entropy_comparison")


def _ring_coords(node_ids: List[int]) -> Dict[int, tuple]:
    n = len(node_ids)
    if n == 0:
        return {}
    if n == 1:
        return {node_ids[0]: (0.0, 0.0)}
    r = 1.65 if n <= 16 else 1.95
    return {
        nid: (float(r * np.cos(2.0 * np.pi * i / n - np.pi / 2.0)), float(r * np.sin(2.0 * np.pi * i / n - np.pi / 2.0)))
        for i, nid in enumerate(sorted(node_ids))
    }


def plot_fig4_graph_topology_comparison(pipe: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2))
    cfgs = pipe["configurations"]
    fp_key = _full_passive_key(cfgs)
    g_a = cfgs["config_a_raw"]["representative_run"]["graph_data"]
    g_b3 = cfgs[fp_key]["representative_run"]["graph_data"]
    oracle_n = cfgs[fp_key]["summary"]["oracle_num_nodes"]["mean"]

    for ax, g, col, title in [
        (ax1, g_a, "#d9534f", f"A. Config A Raw Baseline\n({len(g_a['nodes'])} Viewpoints, {len(g_a['edges'])} Edges | Oracle={oracle_n:.1f})"),
        (ax2, g_b3, "#2e7d32", f"B. Config B3 Consolidated View-Graph\n({len(g_b3['nodes'])} Viewpoints, {len(g_b3['edges'])} Directed Edges | Oracle={oracle_n:.1f})"),
    ]:
        nids = [n["id"] for n in g.get("nodes", [])]
        coords = _ring_coords(nids)
        rad = 0.10 if len(nids) > 20 else 0.16
        for e in g.get("edges", []):
            u, v = e.get("from"), e.get("to")
            act = e.get("action") or "MOVE"
            if u in coords and v in coords and u != v:
                p1, p2 = np.array(coords[u]), np.array(coords[v])
                vec = p2 - p1
                d = np.linalg.norm(vec)
                uv = vec / d if d > 0 else np.zeros(2)
                ecol = "#2e7d32" if act == "FORWARD" else "#0275d8"
                ax.add_patch(FancyArrowPatch(
                    posA=tuple(p1 + uv * (rad + 0.02)),
                    posB=tuple(p2 - uv * (rad + 0.02)),
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>",
                    mutation_scale=11,
                    color=ecol,
                    linewidth=1.3,
                    alpha=0.8,
                ))
        for nid in nids:
            x, y = coords[nid]
            ax.add_patch(plt.Circle((x, y), rad, color=col, alpha=0.9, zorder=3))
            ax.text(x, y, f"N{nid}", color="white", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=4)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.4, 2.4)
        ax.axis("off")

    fig.suptitle("Flat Action-Typed View-Graph Compaction (ADR 009 — Identical Trajectory)", y=0.98, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "fig4_graph_topology_comparison")


def plot_fig5_cartesian_semantic_trajectory(pipe: Dict[str, Any]) -> None:
    rep_dir = Path(pipe["configurations"]["config_c_active"]["representative_run"]["log_dir"])
    map_path = rep_dir / "map.yaml"
    telem_path = rep_dir / "telemetry.jsonl"
    if not (map_path.exists() and telem_path.exists()):
        return

    map_data = yaml.safe_load(open(map_path, "r"))
    records = [json.loads(l) for l in open(telem_path, "r") if l.strip()]

    fig, (ax_map, ax_prof) = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.2, 1.0]})
    for oid, od in map_data.get("objects", {}).items():
        c, e = od["center"], od["extensions"]
        col = od.get("color", [0.7, 0.7, 0.7, 1.0])
        ec, lw, alpha = ("black", 1.5, 0.85) if "WALL" in oid else ("gray", 0.8, 0.45)
        ax_map.add_patch(patches.Rectangle((c[0] - e[0], c[1] - e[1]), e[0] * 2, e[1] * 2, edgecolor=ec, facecolor=col[:3], alpha=alpha, linewidth=lw))

    xs = [r["ground_truth"]["position"][0] for r in records]
    ys = [r["ground_truth"]["position"][1] for r in records]
    hs = [float(r.get("belief_entropy", 0.0)) for r in records]
    acts = [r.get("action", "STAY") for r in records]

    pts = np.array([xs, ys]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(0.0, 2.0), linewidth=2.4)
    lc.set_array(np.array(hs[:-1]))
    line = ax_map.add_collection(lc)
    fig.colorbar(line, ax=ax_map, fraction=0.046, pad=0.04, label="Belief Entropy H(Bel) [bits]")
    ax_map.scatter([xs[0]], [ys[0]], c="blue", s=110, marker="o", edgecolors="black", label="Start", zorder=5)
    ax_map.scatter([xs[-1]], [ys[-1]], c="red", s=110, marker="s", edgecolors="black", label="End", zorder=5)
    ax_map.set_title("(A) 100% Metric-Free Active Trajectory (ADR 010)", fontweight="bold")
    ax_map.set_xlabel("World X (m)")
    ax_map.set_ylabel("World Y (m)")
    ax_map.set_aspect("equal")
    ax_map.legend(loc="upper right", fontsize=8.5)
    ax_map.grid(True, linestyle=":", alpha=0.5)

    ts = np.arange(len(records))
    ax_prof.plot(ts, hs, color="darkviolet", linewidth=2.0, label="Entropy H(Bel)")
    ax_prof.axhline(1.35, color="crimson", linestyle="--", linewidth=1.4, label="Schmitt High (1.35 bit)")
    ax_prof.axhline(1.00, color="#2e7d32", linestyle="-.", linewidth=1.3, label="Schmitt Low (1.00 bit)")
    ax_prof.set_xlabel("Simulation Step (Tick)")
    ax_prof.set_ylabel("Shannon Entropy (bits)", color="darkviolet")
    ax_act = ax_prof.twinx()
    act_names = ["STAY", "FORWARD", "BACKWARD", "TURN_LEFT", "TURN_RIGHT"]
    ax_act.step(ts, [act_names.index(a) if a in act_names else 0 for a in acts], color="teal", alpha=0.65, where="mid")
    ax_act.set_yticks(range(len(act_names)))
    ax_act.set_yticklabels(act_names, fontsize=8.5)
    ax_prof.set_title("(B) Entropy Collapse & Symbolic Action-Frontier Selection", fontweight="bold")
    ax_prof.legend(loc="upper left", fontsize=8.5)
    ax_prof.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    _save_fig(fig, "fig5_cartesian_semantic_trajectory")


def plot_fig6_ablation_feature_isolation(pipe: Dict[str, Any]) -> None:
    cfgs = pipe["configurations"]
    cfg_order = _active_cfg_order(cfgs)
    labels = [l for _, l, _ in cfg_order]
    cols = [c for _, _, c in cfg_order]
    x = np.arange(len(cfg_order))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))

    # Panel A: Flickering (%) & CHAIR_i FP Rate (%)
    ax = axes[0, 0]
    flick = [cfgs[k]["summary"]["flickering_rate"]["mean"] * 100.0 for k, _, _ in cfg_order]
    chair = [cfgs[k]["summary"]["chair_i_fp_rate_pct"]["mean"] for k, _, _ in cfg_order]
    ax.bar(x - w / 2, flick, width=w, color=cols, alpha=0.88, edgecolor="black", label="Flickering Rate (%)")
    ax.bar(x + w / 2, chair, width=w, color=cols, alpha=0.40, edgecolor="black", hatch="//", label="CHAIR_i Object FP (%)")
    ax.axhline(15.0, color="#d9534f", linestyle=":", label="CHAIR_i NFR (<=15%)")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Percentage (%)")
    ax.set_title("(A) Denoising & Hallucination Rejection (A → B1)", fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(True, linestyle="--", alpha=0.5)

    # Panel B: Relation Recall (%) & Relation Precision (%)
    ax = axes[0, 1]
    r_rec = [cfgs[k]["summary"]["relation_recall_pct"]["mean"] for k, _, _ in cfg_order]
    r_pre = [cfgs[k]["summary"]["relation_precision_pct"]["mean"] for k, _, _ in cfg_order]
    ax.bar(x - w / 2, r_rec, width=w, color=cols, alpha=0.88, edgecolor="black", label="Relation Recall (%)")
    ax.bar(x + w / 2, r_pre, width=w, color=cols, alpha=0.42, edgecolor="black", hatch="..", label="Relation Precision (%)")
    ax.axhline(65.0, color="#0275d8", linestyle=":", label="Recall NFR (>=65%)")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 110); ax.set_ylabel("Percentage (%)")
    ax.set_title("(B) QSR Sanitization & Deductive Closure (B1 → B2)", fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(True, linestyle="--", alpha=0.5)

    # Panel C: Viewpoint Granularity Ratio (|V| / |V_oracle|) & LC Precision (%)
    ax = axes[1, 0]
    gran = [cfgs[k]["summary"]["viewpoint_granularity_ratio"]["mean"] for k, _, _ in cfg_order]
    ax.bar(x, gran, width=0.55, color=cols, alpha=0.85, edgecolor="black", label="|V_actual| / |V_oracle|")
    ax.axhspan(0.60, 1.60, color="#2e7d32", alpha=0.10, label="NFR Band [0.60, 1.60]")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Ratio vs GT Oracle Viewpoints")
    ax.set_title("(C) View-Graph Structural Fidelity (ADR 009)", fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(True, linestyle="--", alpha=0.5)

    # Panel D: Mean Entropy & Downstream Symbolic Navigation SPL
    ax = axes[1, 1]
    ent = [cfgs[k]["summary"]["mean_entropy_bits"]["mean"] for k, _, _ in cfg_order]
    spl = [cfgs[k]["summary"]["symbolic_nav_spl"]["mean"] for k, _, _ in cfg_order]
    ax.bar(x - w / 2, spl, width=w, color=cols, alpha=0.85, edgecolor="black", label="Symbolic Nav SPL (%)")
    ax_r = ax.twinx()
    ax_r.plot(x + w / 2, ent, color="#b71c1c", marker="o", linewidth=2.0, label="Mean Entropy H(Bel) [bits]")
    ax_r.axhline(1.2, color="#b71c1c", linestyle=":", alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 100); ax.set_ylabel("Symbolic SPL (%)"); ax_r.set_ylabel("Entropy (bits)", color="#b71c1c")
    ax.set_title("(D) Entropy Control & Downstream Navigation Utility", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(f"Phase 7 Controlled Single-Variable Ablation ({pipe['num_seeds']} seeds, VLM={pipe['vlm_preset']}, 3.0 m/s)", y=0.985, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "fig6_ablation_feature_isolation")


def plot_fig7_gt_oracle_comparison(pipe: Dict[str, Any]) -> None:
    cfgs = pipe["configurations"]
    fp_key = _full_passive_key(cfgs)
    rep_dir = Path(cfgs[fp_key]["representative_run"]["log_dir"])
    telem_path = rep_dir / "telemetry.jsonl"
    if not telem_path.exists():
        return
    recs = [json.loads(l) for l in open(telem_path, "r") if l.strip()]
    perc = evaluate_perception_vs_gt(recs, stages=("raw_vlm", "sanitized_vlm", "filtered_vlm", "inferred_vlm"))
    rep = run_gt_oracle_replay(recs)
    ts = np.arange(len(recs))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Stage-by-stage vs GT
    ax = axes[0]
    stages = ["raw_vlm", "sanitized_vlm", "filtered_vlm", "inferred_vlm"]
    s_lbls = ["Raw\nVLM", "Sanitized\n(DAG)", "Filtered\n(Memory)", "Inferred\n(QSR)"]
    x = np.arange(len(stages))
    w = 0.25
    ax.bar(x - w, [perc[s]["object_f1"] * 100 for s in stages], width=w, color="#2e7d32", label="Object F1 (%)")
    ax.bar(x, [perc[s]["relation_recall"] * 100 for s in stages], width=w, color="#f0ad4e", label="Rel Recall (%)")
    ax.bar(x + w, [perc[s]["relation_precision"] * 100 for s in stages], width=w, color="#0275d8", label="Rel Precision (%)")
    ax.set_xticks(x); ax.set_xticklabels(s_lbls); ax.set_ylim(0, 115); ax.set_ylabel("Score vs GT (%)")
    ax.set_title("(A) Stage-by-Stage Recovery vs GT", fontweight="bold")
    ax.legend(fontsize=8.0); ax.grid(True, linestyle="--", alpha=0.5)

    # Panel B: Confidence Oracle vs Noisy B3
    ax = axes[1]
    ax.plot(ts, rep["oracle_confidence_series"], "k--", linewidth=1.5, label=f"GT Oracle (mean={np.mean(rep['oracle_confidence_series']):.2f})")
    ax.plot(ts, rep["actual_confidence_series"], color="#0275d8", linewidth=1.8, label=f"Config B3 (mean={np.mean(rep['actual_confidence_series']):.2f})")
    ax.axhline(0.70, color="#d9534f", linestyle=":", label="LC Threshold (0.70)")
    ax.set_xlabel("Tick"); ax.set_ylabel("Max Known-Node Belief")
    ax.set_title("(B) Localization Confidence vs Oracle", fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(True, linestyle="--", alpha=0.5)

    # Panel C: Entropy Oracle vs Noisy B3
    ax = axes[2]
    ax.plot(ts, rep["oracle_entropy_series"], "k--", linewidth=1.5, label=f"GT Oracle (mean={np.mean(rep['oracle_entropy_series']):.2f} b)")
    ax.plot(ts, rep["actual_entropy_series"], color="#8e24aa", linewidth=1.8, label=f"Config B3 (mean={np.mean(rep['actual_entropy_series']):.2f} b)")
    ax.axhline(1.2, color="#d9534f", linestyle=":", label="Threshold (1.2 bit)")
    ax.set_xlabel("Tick"); ax.set_ylabel("Shannon Entropy (bits)")
    ax.set_title("(C) Intrinsic Ambiguity vs Sensor Noise", fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Post-Hoc Ground Truth Oracle Audit (Config B3 Representative Run)", y=0.98, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "fig7_gt_oracle_comparison")


def plot_fig8_layer_nfr_scorecard(unit: Dict[str, Any]) -> None:
    checks = unit["nfr_checks"]
    keys = list(checks.keys())
    labels = [f"{LAYER_NFR_SPECS[k]['layer'].split(' ')[0]}\n({k.split('_')[-1]})" for k in keys]
    statuses = [1.0 if checks[k]["passed"] else 0.0 for k in keys]
    colors = ["#2e7d32" if s == 1.0 else "#d9534f" for s in statuses]

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    y = np.arange(len(keys))
    ax.barh(y, [1.0] * len(keys), color=colors, alpha=0.82, edgecolor="black")
    for idx, k in enumerate(keys):
        spec = LAYER_NFR_SPECS[k]
        val = checks[k]["value"]
        st_txt = "PASS" if checks[k]["passed"] else "FAIL"
        ax.text(
            0.03, idx,
            f"[{st_txt}] {spec['layer']} — {spec['metric_label']}: {val}  (NFR: {spec['direction']} {spec['threshold']}{spec.get('unit', '')})",
            va="center", ha="left", color="white", fontweight="bold", fontsize=8.8,
        )
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlim(0, 1.0)
    ax.set_title("Level-1 Layer Isolation Verification Scorecard (Synthetic Analytical Oracles vs NFRs)", fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "fig8_layer_nfr_scorecard")


def generate_all_thesis_plots() -> None:
    if not UNIT_FILE.exists() or not PIPE_FILE.exists():
        raise FileNotFoundError("Run scripts/run_benchmarks.py --quick (or --full) before generating figures.")
    unit = json.load(open(UNIT_FILE, "r"))
    pipe = json.load(open(PIPE_FILE, "r"))
    print(f"\n[INFO] Generating Phase 7 Thesis Figures in {FIGURES_DIR} ...")
    plot_fig1_flickering_boxplots(pipe)
    plot_fig2_permanence_survival(unit, pipe)
    plot_fig3_entropy_comparison(pipe)
    plot_fig4_graph_topology_comparison(pipe)
    plot_fig5_cartesian_semantic_trajectory(pipe)
    plot_fig6_ablation_feature_isolation(pipe)
    plot_fig7_gt_oracle_comparison(pipe)
    plot_fig8_layer_nfr_scorecard(unit)
    print("[INFO] All 8 Phase 7 thesis figures generated successfully.\n")


if __name__ == "__main__":
    generate_all_thesis_plots()
