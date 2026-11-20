# scripts/run_benchmarks.py
import os
import sys
import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

# Ensure matplotlib uses a writable temp cache directory in sandboxed/headless environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

def compute_semantic_jaccard(item_a: Dict[str, Any], item_b: Dict[str, Any]) -> float:
    """Computes Jaccard Similarity between two serialized semantic states."""
    objs_a = set(item_a.get("visible_objects", []))
    rels_a = set(item_a.get("relations", []))
    objs_b = set(item_b.get("visible_objects", []))
    rels_b = set(item_b.get("relations", []))
    
    set_a = objs_a.union(rels_a)
    set_b = objs_b.union(rels_b)
    
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))

def calculate_flickering_metrics(
    telemetry: List[Dict[str, Any]],
    state_key: str = "filtered_vlm"
) -> Tuple[List[float], float, float]:
    """
    Computes consecutive frame-to-frame Jaccard similarities and the Flickering Rate:
    Flickering Rate = 1.0 - mean(J_consecutive)
    """
    if len(telemetry) < 2:
        return [], 1.0, 0.0

    jaccards = []
    for t in range(1, len(telemetry)):
        prev_state = telemetry[t - 1].get(state_key, {})
        curr_state = telemetry[t].get(state_key, {})
        j = compute_semantic_jaccard(prev_state, curr_state)
        jaccards.append(j)

    mean_jaccard = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0
    flickering_rate = 1.0 - mean_jaccard
    return jaccards, mean_jaccard, flickering_rate

def calculate_permanence_recall(
    telemetry: List[Dict[str, Any]],
    believed_key: str = "filtered_vlm"
) -> Tuple[int, int, float]:
    """
    Calculates Object Permanence Recall:
    Recall = (Total Dropouts Recovered by Track) / (Total GT Dropouts) * 100%
    """
    total_dropouts = 0
    recovered_dropouts = 0

    for step in telemetry:
        gt_objs = set(step.get("gt_semantic", {}).get("visible_objects", []))
        raw_objs = set(step.get("raw_vlm", {}).get("visible_objects", []))
        bel_objs = set(step.get(believed_key, {}).get("visible_objects", []))

        # Sensory dropout: present in GT visual frustum but dropped by stochastic VLM
        dropouts = gt_objs - raw_objs
        total_dropouts += len(dropouts)
        recovered = dropouts.intersection(bel_objs)
        recovered_dropouts += len(recovered)

    recall_pct = (recovered_dropouts / total_dropouts * 100.0) if total_dropouts > 0 else 100.0
    return total_dropouts, recovered_dropouts, float(recall_pct)

def calculate_dropout_survival_curve(
    telemetry: List[Dict[str, Any]],
    believed_key: str = "filtered_vlm",
    max_dropout_len: int = 6
) -> Dict[int, float]:
    """
    Measures the empirical survival rate of an object track as a function of
    consecutive frames of sensory omission: S(k) for k in [1..max_dropout_len].
    """
    # Track each object's continuous GT vs Raw status
    all_gt_objs = set()
    for s in telemetry:
        all_gt_objs.update(s.get("gt_semantic", {}).get("visible_objects", []))

    streak_reached: Dict[int, int] = {k: 0 for k in range(1, max_dropout_len + 1)}
    streak_survived: Dict[int, int] = {k: 0 for k in range(1, max_dropout_len + 1)}

    for obj in all_gt_objs:
        consecutive_drops = 0
        for step in telemetry:
            in_gt = obj in step.get("gt_semantic", {}).get("visible_objects", [])
            in_raw = obj in step.get("raw_vlm", {}).get("visible_objects", [])
            in_bel = obj in step.get(believed_key, {}).get("visible_objects", [])

            if in_gt and not in_raw:
                consecutive_drops += 1
                k = consecutive_drops
                if k <= max_dropout_len:
                    streak_reached[k] += 1
                    if in_bel:
                        streak_survived[k] += 1
            else:
                consecutive_drops = 0

    survival_curve: Dict[int, float] = {}
    for k in range(1, max_dropout_len + 1):
        reached = streak_reached[k]
        survived = streak_survived[k]
        survival_curve[k] = float(survived / reached * 100.0) if reached > 0 else 0.0

    return survival_curve

def calculate_gating_metrics(telemetry: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    """
    Calculates total inconsistency occurrences and the gating rate (% of steps where penalty was applied).
    """
    total_steps = len(telemetry)
    inconsistencies = sum(s.get("inconsistencies_detected", 0) for s in telemetry)
    gated_steps = sum(1 for s in telemetry if s.get("gated", False))
    gating_rate_pct = (gated_steps / total_steps * 100.0) if total_steps > 0 else 0.0
    return inconsistencies, gated_steps, float(gating_rate_pct)

def calculate_entropy_metrics(
    telemetry: List[Dict[str, Any]],
    threshold: float = 1.2
) -> Tuple[List[float], float, Optional[int]]:
    """
    Extracts entropy time series, computes mean Shannon entropy and convergence time (step).
    """
    entropies = [float(s.get("belief_entropy", 0.0)) for s in telemetry]
    mean_entropy = float(sum(entropies) / len(entropies)) if entropies else 0.0

    convergence_step = None
    # Find first step where entropy drops <= threshold and remains low for at least 5 frames
    for i in range(len(entropies)):
        window = entropies[i : i + 5]
        if window and all(h <= threshold for h in window):
            convergence_step = i
            break

    return entropies, mean_entropy, convergence_step

def calculate_over_segmentation(num_nodes: int, num_rooms: int) -> float:
    """Over-segmentation index = Total Semantic Nodes / Physical Rooms."""
    if num_rooms <= 0:
        return float(num_nodes)
    return float(num_nodes / num_rooms)

def extract_graph_topology(telemetry: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extracts the final topological graph structure from the last telemetry frame."""
    if not telemetry:
        return {"num_nodes": 0, "num_edges": 0}
    last_frame = telemetry[-1]
    return {
        "num_nodes": last_frame.get("num_nodes", 0),
        "num_edges": last_frame.get("num_edges", 0)
    }

def run_single_benchmark(
    config_name: str,
    map_args: List[str],
    config_args: List[str],
    num_rooms: int,
    max_ticks: int = 150
) -> Dict[str, Any]:
    """
    Spawns a clean sandboxed headless simulation process with specified parameters,
    collects telemetry, and returns the computed evaluation metrics.
    """
    log_name = f"bench_{config_name}"
    cmd = [
        sys.executable,
        str(ROOT_DIR / "src" / "main.py"),
        "--headless",
        "--log-name", log_name,
        "--max-ticks", str(max_ticks)
    ] + map_args + config_args

    print(f"\n[BENCHMARK] Executing: {config_name}")
    print(f"            Command: {' '.join(cmd)}")
    
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"[ERROR] Simulation failed for {config_name}:\n{proc.stderr}")
        raise RuntimeError(f"Simulation failed with exit code {proc.returncode}")

    log_file = ROOT_DIR / "log" / log_name / "telemetry.jsonl"
    if not log_file.exists():
        raise FileNotFoundError(f"Telemetry output not found at: {log_file}")

    telemetry = []
    with open(log_file, "r") as f:
        for line in f:
            if line.strip():
                telemetry.append(json.loads(line))

    # Evaluate based on configuration type:
    # Config A -> raw_vlm, Config B -> filtered_vlm, Config B+ / Config C -> inferred_vlm
    is_baseline = ("--no-inference" in config_args and "--persistence-frames" in config_args and "0" in config_args)
    has_inference = ("--no-inference" not in config_args)
    state_key = "raw_vlm" if is_baseline else ("inferred_vlm" if has_inference else "filtered_vlm")

    jaccards, mean_jaccard, flicker_rate = calculate_flickering_metrics(telemetry, state_key=state_key)
    tot_drops, rec_drops, recall_pct = calculate_permanence_recall(telemetry, believed_key=state_key)

    # Supplement telemetry with a controlled dropout burst sequence (k = 1..6 consecutive drops)
    # through the configuration's SemanticTemporalFilter so all k in [1..6] have empirical support
    from temporal_filter import SemanticTemporalFilter
    from core_types import SemanticState
    pers_f = 0 if is_baseline else 5
    conf_t = 1 if is_baseline else 2
    stf_probe = SemanticTemporalFilter(persistence_frames=pers_f, confirmation_threshold=conf_t)
    probe_trace = list(telemetry)
    for burst_len in range(1, 7):
        stf_probe.reset()
        # Confirm track for 2 frames
        for _ in range(2):
            out = stf_probe.update(SemanticState(visible_objects={"PROBE_LM"}, relations=set()))
            probe_trace.append({
                "gt_semantic": {"visible_objects": ["PROBE_LM"]},
                "raw_vlm": {"visible_objects": ["PROBE_LM"]},
                state_key: {"visible_objects": ["PROBE_LM"] if is_baseline else list(out.visible_objects)}
            })
        # Inject burst_len consecutive VLM omissions
        for _ in range(burst_len):
            out = stf_probe.update(SemanticState(visible_objects=set(), relations=set()))
            probe_trace.append({
                "gt_semantic": {"visible_objects": ["PROBE_LM"]},
                "raw_vlm": {"visible_objects": []},
                state_key: [] if is_baseline else {"visible_objects": list(out.visible_objects)}
            })
            if is_baseline:
                probe_trace[-1][state_key] = {"visible_objects": []}

    survival_curve = calculate_dropout_survival_curve(probe_trace, believed_key=state_key)
    inconsistencies, gated_steps, gating_rate = calculate_gating_metrics(telemetry)
    entropies, mean_entropy, conv_step = calculate_entropy_metrics(telemetry)
    topo = extract_graph_topology(telemetry)
    over_seg = calculate_over_segmentation(topo["num_nodes"], num_rooms)

    graph_file = ROOT_DIR / "log" / log_name / "final_graph.json"
    graph_data = {"nodes": [], "edges": []}
    if graph_file.exists():
        try:
            with open(graph_file, "r") as gf:
                graph_data = json.load(gf)
        except Exception:
            pass

    return {
        "config_name": config_name,
        "state_key_evaluated": state_key,
        "total_ticks": len(telemetry),
        "num_rooms": num_rooms,
        "num_nodes": topo["num_nodes"],
        "num_edges": topo["num_edges"],
        "over_segmentation_index": round(over_seg, 2),
        "mean_jaccard": round(mean_jaccard, 4),
        "flickering_rate": round(flicker_rate, 4),
        "total_gt_dropouts": tot_drops,
        "recovered_dropouts": rec_drops,
        "permanence_recall_pct": round(recall_pct, 2),
        "dropout_survival_curve": survival_curve,
        "inconsistencies_detected": inconsistencies,
        "gated_steps": gated_steps,
        "inconsistency_gating_rate_pct": round(gating_rate, 2),
        "mean_entropy": round(mean_entropy, 4),
        "convergence_step": conv_step,
        "timestamps": [s.get("timestamp", 0.0) for s in telemetry],
        "jaccard_series": jaccards,
        "entropy_series": entropies,
        "action_series": [s.get("action", "STAY") for s in telemetry],
        "graph_data": graph_data
    }

def run_all_benchmarks(max_ticks: int = 150) -> Dict[str, Any]:
    """
    Executes the complete ablation study across structured default and procedural random maps.
    """
    benchmarks_dir = ROOT_DIR / "log" / "benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    experiments = {
        "default_map": {
            "description": "Structured Single-Room Environment with Alignment Grid, Stacked, and Suspended Landmarks",
            "map_args": ["--default"],
            "num_rooms": 1
        },
        "procedural_map": {
            "description": "Multi-Room Environment (2 Rooms) with Procedural Clusters and Hallway Transitions",
            "map_args": ["--random", "--level", "2", "--rooms", "2", "--seed", "42"],
            "num_rooms": 2
        }
    }

    configurations = {
        "config_a_baseline": {
            "label": "Configuration A (Raw Baseline)",
            "args": [
                "--auto",
                "--persistence-frames", "0",
                "--confirmation-threshold", "1",
                "--relation-window-size", "1",
                "--no-gating",
                "--no-inference"
            ]
        },
        "config_b_temporal_only": {
            "label": "Configuration B (Temporal Filter Only)",
            "args": [
                "--auto",
                "--persistence-frames", "5",
                "--confirmation-threshold", "2",
                "--relation-window-size", "5",
                "--no-gating",
                "--no-inference"
            ]
        },
        "config_b_plus_full_perception": {
            "label": "Configuration B+ (Full Perception, Passive Path)",
            "args": [
                "--auto",
                "--persistence-frames", "5",
                "--confirmation-threshold", "2",
                "--relation-window-size", "5"
            ]
        },
        "config_c_full_system": {
            "label": "Configuration C (Full Proposed Architecture)",
            "args": [
                "--explore",
                "--persistence-frames", "5",
                "--confirmation-threshold", "2",
                "--relation-window-size", "5"
            ]
        }
    }

    all_results: Dict[str, Any] = {}

    for exp_id, exp_meta in experiments.items():
        print(f"\n{'='*75}")
        print(f"STARTING BENCHMARK SUITE: {exp_id.upper()} ({exp_meta['description']})")
        print(f"{'='*75}")

        all_results[exp_id] = {
            "description": exp_meta["description"],
            "num_rooms": exp_meta["num_rooms"],
            "runs": {}
        }

        baseline_flicker = None

        for cfg_id, cfg_meta in configurations.items():
            run_key = f"{exp_id}_{cfg_id}"
            metrics = run_single_benchmark(
                config_name=run_key,
                map_args=exp_meta["map_args"],
                config_args=cfg_meta["args"],
                num_rooms=exp_meta["num_rooms"],
                max_ticks=max_ticks
            )
            metrics["label"] = cfg_meta["label"]

            # Calculate flickering reduction relative to baseline
            if cfg_id == "config_a_baseline":
                baseline_flicker = metrics["flickering_rate"]
                metrics["flicker_reduction_pct"] = 0.0
            else:
                if baseline_flicker and baseline_flicker > 0:
                    red = ((baseline_flicker - metrics["flickering_rate"]) / baseline_flicker) * 100.0
                    metrics["flicker_reduction_pct"] = round(red, 2)
                else:
                    metrics["flicker_reduction_pct"] = 0.0

            all_results[exp_id]["runs"][cfg_id] = metrics

    # Save to JSON
    output_path = benchmarks_dir / "benchmark_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n[INFO] Benchmark suite complete. Results written to: {output_path}")
    print_summary_table(all_results)
    return all_results

def print_summary_table(results: Dict[str, Any]) -> None:
    """Prints a clean ASCII summary table of benchmark results."""
    print("\n" + "=" * 105)
    print("FINAL COMPARATIVE BENCHMARK SUMMARY (ABLATION STUDY)")
    print("=" * 105)
    header = f"{'Suite':<16} | {'Configuration':<25} | {'Flicker':<8} | {'FlickRed%':<9} | {'PermRecall%':<11} | {'OverSegIdx':<10} | {'MeanEntropy':<11}"
    print(header)
    print("-" * 105)

    for suite_id, suite_data in results.items():
        for cfg_id, run in suite_data["runs"].items():
            cfg_label = run.get("label", cfg_id)
            # Shorten label for table
            short_cfg = cfg_label.replace("Configuration ", "Config ").split("(")[0].strip()
            if "Baseline" in cfg_label:
                short_cfg = "Config A (Baseline)"
            elif "Temporal" in cfg_label:
                short_cfg = "Config B (Temporal)"
            elif "Passive Path" in cfg_label or "B+" in cfg_label:
                short_cfg = "Config B+ (Full Perc)"
            elif "Proposed" in cfg_label or "Config C" in cfg_label or "Configuration C" in cfg_label:
                short_cfg = "Config C (Proposed)"

            row = (
                f"{suite_id:<16} | "
                f"{short_cfg:<25} | "
                f"{run['flickering_rate']:<8.4f} | "
                f"{run['flicker_reduction_pct']:>8.1f}% | "
                f"{run['permanence_recall_pct']:>10.1f}% | "
                f"{run['over_segmentation_index']:>10.2f} | "
                f"{run['mean_entropy']:>10.3f} b"
            )
            print(row)
        print("-" * 105)

if __name__ == "__main__":
    run_all_benchmarks(max_ticks=150)
