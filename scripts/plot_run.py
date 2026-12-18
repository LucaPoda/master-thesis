#!/usr/bin/env python3
"""
Interactive on-screen visualizer for a single simulation run in log/<run_name>/.
Displays trajectory, Shannon entropy & actions, stage-by-stage perception vs GT,
consecutive semantic stability, GT Oracle audit, and reconstructed View-Graph
using Matplotlib without writing any image files to disk.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch

ROOT_DIR = Path(__file__).resolve().parent.parent
LOG_ROOT = ROOT_DIR / "log"
sys.path.insert(0, str(ROOT_DIR / "src"))

from gt_evaluation import (  # noqa: E402
    evaluate_perception_vs_gt,
    evaluate_symbolic_navigation_spl,
    run_gt_oracle_replay,
)
from topological_filter import GraphSimilarityMetric  # noqa: E402
from gt_evaluation import state_from_telemetry_dict  # noqa: E402


def _resolve_run_dir(run_arg: str) -> Path:
    """Resolves a run name under log/ or a direct directory path."""
    direct = Path(run_arg)
    if direct.is_dir() and (direct / "telemetry.jsonl").exists():
        return direct
    under_log = LOG_ROOT / run_arg
    if under_log.is_dir() and (under_log / "telemetry.jsonl").exists():
        return under_log
    available = sorted(
        p.name for p in LOG_ROOT.iterdir() if p.is_dir() and (p / "telemetry.jsonl").exists()
    ) if LOG_ROOT.exists() else []
    raise FileNotFoundError(
        f"Run '{run_arg}' not found (expected telemetry.jsonl in '{under_log}'). "
        f"Available runs: {available[:15]}"
    )


def _list_available_runs() -> List[str]:
    if not LOG_ROOT.exists():
        return []
    return sorted(
        p.name for p in LOG_ROOT.iterdir() if p.is_dir() and (p / "telemetry.jsonl").exists()
    )


def _ring_coords(node_ids: List[int]) -> Dict[int, tuple]:
    n = len(node_ids)
    if n == 0:
        return {}
    if n == 1:
        return {node_ids[0]: (0.0, 0.0)}
    r = 1.65 if n <= 18 else 2.05
    return {
        nid: (
            float(r * np.cos(2.0 * np.pi * i / n - np.pi / 2.0)),
            float(r * np.sin(2.0 * np.pi * i / n - np.pi / 2.0)),
        )
        for i, nid in enumerate(sorted(node_ids))
    }


def _consecutive_jaccards(telemetry: List[Dict[str, Any]], stage_key: str) -> List[float]:
    if len(telemetry) < 2:
        return []
    states = [state_from_telemetry_dict(t.get(stage_key)) for t in telemetry]
    return [GraphSimilarityMetric.jaccard(states[i - 1], states[i]) for i in range(1, len(states))]


def _permanence_recall(telemetry: List[Dict[str, Any]], stage_key: str) -> float:
    tot_drops, rec_drops = 0, 0
    for step in telemetry:
        gt_o = set(step.get("gt_semantic", {}).get("visible_objects", []))
        raw_o = set(step.get("raw_vlm", {}).get("visible_objects", []))
        bel_o = set(step.get(stage_key, {}).get("visible_objects", []))
        drops = gt_o - raw_o
        tot_drops += len(drops)
        rec_drops += len(drops & bel_o)
    return (rec_drops / tot_drops * 100.0) if tot_drops > 0 else 100.0


def _pick_eval_stage(telemetry: List[Dict[str, Any]]) -> str:
    if not telemetry:
        return "raw_vlm"
    for candidate in ("deduced_vlm", "inferred_vlm", "filtered_vlm", "raw_vlm"):
        if candidate in telemetry[0]:
            return candidate
    return "raw_vlm"


def _plot_trajectory(ax: plt.Axes, map_data: Optional[Dict[str, Any]], telemetry: List[Dict[str, Any]], run_name: str, fig: plt.Figure) -> None:
    if map_data:
        for oid, od in map_data.get("objects", {}).items():
            c, e = od["center"], od["extensions"]
            col = od.get("color", [0.7, 0.7, 0.7, 1.0])
            ec, lw, alpha = ("black", 1.4, 0.85) if "WALL" in oid else ("gray", 0.75, 0.45)
            ax.add_patch(
                patches.Rectangle(
                    (c[0] - e[0], c[1] - e[1]),
                    e[0] * 2.0,
                    e[1] * 2.0,
                    edgecolor=ec,
                    facecolor=col[:3],
                    alpha=alpha,
                    linewidth=lw,
                )
            )

    xs = [float(r["ground_truth"]["position"][0]) for r in telemetry]
    ys = [float(r["ground_truth"]["position"][1]) for r in telemetry]
    hs = [float(r.get("belief_entropy", 0.0)) for r in telemetry]

    if len(xs) >= 2:
        pts = np.array([xs, ys]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(0.0, max(2.0, max(hs))), linewidth=2.2)
        lc.set_array(np.array(hs[:-1]))
        line = ax.add_collection(lc)
        fig.colorbar(line, ax=ax, fraction=0.046, pad=0.04, label="H(Bel) [bits]")

    ax.scatter([xs[0]], [ys[0]], c="blue", s=95, marker="o", edgecolors="black", label="Start", zorder=5)
    ax.scatter([xs[-1]], [ys[-1]], c="red", s=95, marker="s", edgecolors="black", label="End", zorder=5)
    ax.autoscale_view()
    ax.set_title(f"(A) 2D Physical Trajectory — {run_name}", fontweight="bold")
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)


def _plot_entropy_and_actions(ax: plt.Axes, telemetry: List[Dict[str, Any]]) -> None:
    ts = np.arange(len(telemetry))
    hs = [float(r.get("belief_entropy", 0.0)) for r in telemetry]
    acts = [r.get("action", "STAY") for r in telemetry]

    ax.plot(ts, hs, color="darkviolet", linewidth=1.8, label="Shannon Entropy H(Bel)")
    ax.axhline(1.35, color="crimson", linestyle=":", linewidth=1.5, label="Schmitt High (1.35 bit)")
    ax.axhline(1.00, color="#2e7d32", linestyle="-.", linewidth=1.4, label="Schmitt Low (1.00 bit)")
    ax.set_xlabel("Simulation Step (Tick)")
    ax.set_ylabel("Entropy (bits)", color="darkviolet")
    ax.set_title("(B) Entropy Evolution & Qualitative Actions", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.45)

    ax_r = ax.twinx()
    act_names = ["STAY", "FORWARD", "BACKWARD", "TURN_LEFT", "TURN_RIGHT"]
    ax_r.step(ts, [act_names.index(a) if a in act_names else 0 for a in acts], color="teal", alpha=0.55, where="mid")
    ax_r.set_yticks(range(len(act_names)))
    ax_r.set_yticklabels(act_names, fontsize=8.0)


def _plot_stage_comparison(ax: plt.Axes, telemetry: List[Dict[str, Any]]) -> None:
    stages = [s for s in ("raw_vlm", "sanitized_vlm", "filtered_vlm", "deduced_vlm", "inferred_vlm") if s in telemetry[0]]
    perc = evaluate_perception_vs_gt(telemetry, stages=tuple(stages))
    x = np.arange(len(stages))
    w = 0.25
    ax.bar(x - w, [perc[s]["object_f1"] * 100.0 for s in stages], width=w, color="#2e7d32", label="Object F1 (%)")
    ax.bar(x, [perc[s]["relation_recall"] * 100.0 for s in stages], width=w, color="#f0ad4e", label="Rel Recall (%)")
    ax.bar(x + w, [perc[s]["relation_precision"] * 100.0 for s in stages], width=w, color="#0275d8", label="Rel Precision (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_vlm", "") for s in stages])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score vs GT (%)")
    ax.set_title("(C) Stage-by-Stage Perception vs GT", fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.45)


def _plot_flickering_series(ax: plt.Axes, telemetry: List[Dict[str, Any]], eval_stage: str) -> None:
    j_raw = _consecutive_jaccards(telemetry, "raw_vlm")
    j_eval = _consecutive_jaccards(telemetry, eval_stage)
    ts = np.arange(1, len(telemetry))
    if j_raw:
        ax.plot(ts, j_raw, color="#d9534f", alpha=0.45, linewidth=1.1, label=f"Raw (flicker={1.0 - np.mean(j_raw):.3f})")
    if j_eval and eval_stage != "raw_vlm":
        ax.plot(ts, j_eval, color="#0275d8", linewidth=1.6, label=f"{eval_stage} (flicker={1.0 - np.mean(j_eval):.3f})")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Simulation Step (Tick)")
    ax.set_ylabel("Consecutive Jaccard J(S_{t-1}, S_t)")
    ax.set_title("(D) Frame-to-Frame Semantic Stability", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.45)


def _plot_view_graph(ax: plt.Axes, graph_data: Dict[str, Any], oracle_nodes: int) -> None:
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    nids = [int(n["id"]) for n in nodes]
    coords = _ring_coords(nids)
    rad = 0.07 if len(nids) > 45 else (0.10 if len(nids) > 20 else 0.16)

    for e in edges:
        u, v = int(e["from"]), int(e["to"])
        act = e.get("action") or "MOVE"
        if u in coords and v in coords and u != v:
            p1, p2 = np.array(coords[u]), np.array(coords[v])
            vec = p2 - p1
            d = np.linalg.norm(vec)
            uv = vec / d if d > 0 else np.zeros(2)
            ecol = "#2e7d32" if act == "FORWARD" else "#0275d8"
            ax.add_patch(
                FancyArrowPatch(
                    posA=tuple(p1 + uv * (rad + 0.02)),
                    posB=tuple(p2 - uv * (rad + 0.02)),
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>",
                    mutation_scale=9 if len(nids) > 40 else 11,
                    color=ecol,
                    linewidth=1.1,
                    alpha=0.75,
                )
            )

    curr_ids = {int(n["id"]) for n in nodes if n.get("is_current")}
    for nid in nids:
        x, y = coords[nid]
        col = "#ff8c00" if nid in curr_ids else "#2e7d32"
        ax.add_patch(plt.Circle((x, y), rad, color=col, alpha=0.9, zorder=3))
        if len(nids) <= 75:
            ax.text(x, y, f"N{nid}", color="white", ha="center", va="center", fontsize=6.0 if len(nids) > 35 else 7.2, fontweight="bold", zorder=4)

    ax.set_title(
        f"Reconstructed View-Graph ({len(nodes)} Nodes, {len(edges)} Directed Edges | Oracle={oracle_nodes})",
        fontweight="bold",
    )
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-2.45, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")


def _plot_oracle_audit(ax: plt.Axes, telemetry: List[Dict[str, Any]], oracle_rep: Dict[str, Any]) -> None:
    ts = np.arange(len(telemetry))
    ax.plot(
        ts,
        oracle_rep["oracle_confidence_series"],
        "k--",
        linewidth=1.4,
        label=f"GT Oracle Max Bel (mean={np.mean(oracle_rep['oracle_confidence_series']):.2f})",
    )
    ax.plot(
        ts,
        oracle_rep["actual_confidence_series"],
        color="#0275d8",
        linewidth=1.7,
        label=f"Run Max Bel (mean={np.mean(oracle_rep['actual_confidence_series']):.2f})",
    )
    ax.axhline(0.70, color="#d9534f", linestyle=":", linewidth=1.6, label="LC Threshold (0.70)")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Simulation Step (Tick)")
    ax.set_ylabel("Max Known-Node Belief")
    ax.set_title(
        f"GT Oracle Localization Audit (valid_LC={oracle_rep['valid_loop_closures_count']}, "
        f"LC_Prec={oracle_rep['loop_closure_precision_pct']:.1f}%, ratio={oracle_rep['viewpoint_granularity_ratio']:.2f}x)",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.45)


def visualize_run(run_dir: Path) -> None:
    telemetry = [json.loads(line) for line in open(run_dir / "telemetry.jsonl", "r") if line.strip()]
    if not telemetry:
        raise ValueError(f"No telemetry records found in {run_dir / 'telemetry.jsonl'}")

    graph_path = run_dir / "final_graph.json"
    graph_data = json.load(open(graph_path, "r")) if graph_path.exists() else {"nodes": [], "edges": []}
    map_path = run_dir / "map.yaml"
    map_data = yaml.safe_load(open(map_path, "r")) if map_path.exists() else None

    eval_stage = _pick_eval_stage(telemetry)
    perc = evaluate_perception_vs_gt(telemetry, stages=(eval_stage,))[eval_stage]
    oracle_rep = run_gt_oracle_replay(telemetry)
    nav_eval = evaluate_symbolic_navigation_spl(graph_data)

    xs = [float(r["ground_truth"]["position"][0]) for r in telemetry]
    ys = [float(r["ground_truth"]["position"][1]) for r in telemetry]
    hs = [float(r.get("belief_entropy", 0.0)) for r in telemetry]
    j_eval = _consecutive_jaccards(telemetry, eval_stage)
    flicker = (1.0 - float(np.mean(j_eval))) if j_eval else 0.0
    perm_rec = _permanence_recall(telemetry, eval_stage)

    print(f"\n{'='*72}")
    print(f"RUN SUMMARY: {run_dir.name} ({len(telemetry)} ticks, stage='{eval_stage}')")
    print(f"{'='*72}")
    print(f"  Spatial bounds   : X=[{min(xs):.2f}, {max(xs):.2f}] m, Y=[{min(ys):.2f}, {max(ys):.2f}] m")
    print(f"  Perception       : Flicker={flicker:.3f} | PermRec={perm_rec:.1f}% | CHAIR_i={perc['chair_i_fp_rate_pct']:.1f}%")
    print(f"  Relations vs GT  : RelRec={perc['relation_recall']*100:.1f}% | RelPrec={perc['relation_precision']*100:.1f}% | ObjF1={perc['object_f1']*100:.1f}%")
    print(f"  View-Graph       : {len(graph_data.get('nodes', []))} nodes (Oracle={oracle_rep['oracle_num_nodes']}, ratio={oracle_rep['viewpoint_granularity_ratio']:.2f}x), {len(graph_data.get('edges', []))} edges")
    print(f"  Loop Closures    : valid_LC={oracle_rep['valid_loop_closures_count']} (Precision={oracle_rep['loop_closure_precision_pct']:.1f}%)")
    print(f"  Navigation & H   : Symbolic SR={nav_eval['sr']*100:.1f}% | SPL={nav_eval['spl']*100:.1f}% | Mean Entropy={np.mean(hs):.3f} bit")
    print(f"{'='*72}\n")

    # Figure 1: Trajectory, Entropy/Actions, Stage-by-Stage GT, Semantic Stability
    fig1, axes1 = plt.subplots(2, 2, figsize=(15.5, 9.8))
    _plot_trajectory(axes1[0, 0], map_data, telemetry, run_dir.name, fig1)
    _plot_entropy_and_actions(axes1[0, 1], telemetry)
    _plot_stage_comparison(axes1[1, 0], telemetry)
    _plot_flickering_series(axes1[1, 1], telemetry, eval_stage)
    fig1.suptitle(f"Run Diagnostics & Trajectory — {run_dir.name}", fontweight="bold", fontsize=13)
    fig1.tight_layout()

    # Figure 2: View-Graph Topology & GT Oracle Audit
    fig2, axes2 = plt.subplots(1, 2, figsize=(15.5, 6.2))
    _plot_view_graph(axes2[0], graph_data, oracle_rep["oracle_num_nodes"])
    _plot_oracle_audit(axes2[1], telemetry, oracle_rep)
    fig2.suptitle(f"View-Graph & Localization Audit — {run_dir.name}", fontweight="bold", fontsize=13)
    fig2.tight_layout()

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot trajectory and telemetry diagnostics for a run on screen (no disk output)."
    )
    parser.add_argument("run", nargs="?", help="Run name inside log/ (e.g. long_c_r4_s42) or directory path.")
    parser.add_argument("--list", action="store_true", help="List available runs inside log/ and exit.")
    args = parser.parse_args()

    if args.list or not args.run:
        runs = _list_available_runs()
        print("Available runs in log/:")
        for r in runs:
            print(f"  - {r}")
        if not args.run and not args.list:
            parser.print_help()
        return

    run_dir = _resolve_run_dir(args.run)
    visualize_run(run_dir)


if __name__ == "__main__":
    main()
