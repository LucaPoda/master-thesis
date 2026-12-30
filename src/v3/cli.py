"""Unified headless CLI for Semantic States v3 (run, benchmark, runs list/rename, report)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from v3.config import load_v3_config
from v3.experiment import ExperimentRunner
from v3.replay import ReplayStore
from v3.runtime import RunSpec


def _parse_seeds(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_nav_pairs(raw: Optional[str]) -> list[tuple[str, str]]:
    if not raw:
        return []
    out: list[tuple[str, str]] = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.append((a.strip(), b.strip()))
        elif ":" in part:
            a, b = part.split(":", 1)
            out.append((a.strip(), b.strip()))
    return out


def build_parser() -> argparse.ArgumentParser:
    cfg = load_v3_config()
    parser = argparse.ArgumentParser(prog="v3-cli", description="Semantic States v3 Unified Headless CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run single or multi-seed exploration + chained navigation with Replay log")
    p_run.add_argument("--label", type=str, default=None)
    p_run.add_argument("--backend", choices=("2d", "panda3d"), default="2d")
    p_run.add_argument("--n-objects", type=int, default=2)
    p_run.add_argument("--layout", choices=("default", "random", "touching_cluster"), default="default")
    p_run.add_argument("--seeds", type=str, default="0")
    p_run.add_argument("--attempts", type=int, default=1)
    p_run.add_argument("--explorer", choices=cfg.benchmarks.explorers, default=cfg.benchmarks.defaults.get("explorer", "active_frontier"))
    p_run.add_argument("--controller", choices=("clf_cbf", "funnel"), default=cfg.benchmarks.defaults.get("controller", "clf_cbf"))
    p_run.add_argument("--kinematics", choices=("holonomic", "diff_drive"), default=cfg.benchmarks.defaults.get("kinematics", "holonomic"))
    p_run.add_argument("--occlusion-3d", action="store_true", default=False)
    p_run.add_argument("--pose-source", choices=("oracle", "odom"), default="oracle")
    p_run.add_argument("--geometry-source", choices=("oracle", "egocentric_image"), default="oracle")
    p_run.add_argument("--odom-profile", choices=("zero", "realistic", "stress"), default="zero")
    p_run.add_argument("--noise-profile", choices=("none", "layer1_cv", "layer2_vlm"), default="none")
    p_run.add_argument("--filter-mode", choices=("none", "hysteresis", "full_hmm"), default="none")
    p_run.add_argument("--max-visible-objects", "--k-max", dest="max_visible_objects", type=int, default=None, help="Top-K nearest objects in FOV (0=unlimited; omit=YAML default)")
    p_run.add_argument("--local-mode", action="store_true", default=False, help="Shortcut for --pose-source odom --geometry-source egocentric_image --explorer egocentric_frontier")
    p_run.add_argument("--nav-mode", choices=("chained", "explicit", "all_pairs", "none"), default="chained")
    p_run.add_argument("--nav-k", type=int, default=int(cfg.benchmarks.defaults.get("nav_k", 4)))
    p_run.add_argument("--nav-pairs", type=str, default=None, help="Explicit pairs e.g. a-d,d-b")
    p_run.add_argument("--runs-dir", type=str, default=None)
    p_run.add_argument("--no-replay", action="store_true", default=False)

    p_bench = sub.add_parser("benchmark", help="Execute a multi-seed benchmark suite from config/v3_benchmarks.yaml")
    p_bench.add_argument("--suite", type=str, default="all", help="all or suite name from config/v3_benchmarks.yaml")
    p_bench.add_argument("--label", type=str, default=None)
    p_bench.add_argument("--seeds", type=str, default=None)
    p_bench.add_argument("--attempts", type=int, default=None)
    p_bench.add_argument("--max-visible-objects", "--k-max", dest="max_visible_objects", type=int, default=None, help="Override Top-K nearest objects in FOV (0=unlimited)")
    p_bench.add_argument("--runs-dir", type=str, default=None)
    p_bench.add_argument("--no-replay", action="store_true", default=False)

    p_runs = sub.add_parser("runs", help="List or rename saved Replay runs")
    rs_sub = p_runs.add_subparsers(dest="runs_cmd", required=True)
    p_list = rs_sub.add_parser("list", help="List saved Replay runs")
    p_list.add_argument("--runs-dir", type=str, default=None)
    p_ren = rs_sub.add_parser("rename", help="Rename a Replay run label while preserving its timestamp")
    p_ren.add_argument("run_id", type=str)
    p_ren.add_argument("new_label", type=str)
    p_ren.add_argument("--runs-dir", type=str, default=None)

    p_rep = sub.add_parser("report", help="Regenerate grouped figures and Markdown report")
    p_rep.add_argument("--group", type=str, default="all")
    p_rep.add_argument("--runs-dir", type=str, default=None)
    p_rep.add_argument("--report-dir", type=str, default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_v3_config()

    if args.command == "run":
        runner = ExperimentRunner(runs_dir=args.runs_dir, cfg=cfg)
        seeds = _parse_seeds(args.seeds)
        nav_pairs = _parse_nav_pairs(args.nav_pairs)
        eff_nav_mode = "explicit" if nav_pairs else args.nav_mode
        results = []
        for s in seeds:
            for att in range(max(1, int(args.attempts))):
                lbl = args.label
                if lbl and (len(seeds) > 1 or args.attempts > 1):
                    lbl = f"{lbl}_s{s}" + (f"_a{att}" if args.attempts > 1 else "")
                eff_explorer = "egocentric_frontier" if (args.local_mode and args.explorer == cfg.benchmarks.defaults.get("explorer", "active_frontier")) else args.explorer
                eff_kmax = cfg.sensor.max_visible_objects if args.max_visible_objects is None else (None if args.max_visible_objects <= 0 else args.max_visible_objects)
                sp = RunSpec(
                    backend=args.backend,
                    n_objects=args.n_objects,
                    layout=args.layout,
                    seed=s,
                    attempt=att,
                    explorer=eff_explorer,
                    controller=args.controller,
                    kinematics=args.kinematics,
                    occlusion_3d=bool(args.occlusion_3d),
                    pose_source="odom" if args.local_mode else args.pose_source,
                    geometry_source="egocentric_image" if args.local_mode else args.geometry_source,
                    odom_profile=args.odom_profile,
                    noise_profile=args.noise_profile,
                    filter_mode=args.filter_mode,
                    max_visible_objects=eff_kmax,
                    nav_mode=eff_nav_mode,
                    nav_k=args.nav_k,
                    nav_pairs=nav_pairs,
                    label=lbl,
                )
                res = runner.run_single(sp, save_replay=not args.no_replay)
                results.append(res)
                print(
                    f"[RUN] {res.get('run_id', '-')} | {res['nodes_discovered']}/{res['gt_nodes']}N "
                    f"F1={res['edge_f1']:.3f} wVol={res['weighted_node_volume_recall']*100:.1f}% "
                    f"steps={res['explore_steps']} col={res['total_collisions']} "
                    f"nav={res['nav_success_rate']*100:.0f}% ({res['elapsed_s']}s)"
                )
        print(json.dumps({"n_runs": len(results), "runs": [r.get("run_id") for r in results]}))
        return 0

    if args.command == "benchmark":
        runner = ExperimentRunner(runs_dir=args.runs_dir, cfg=cfg)
        suites = list(cfg.benchmarks.suites.keys()) if args.suite == "all" else [args.suite]
        seeds_ov = _parse_seeds(args.seeds) if args.seeds else None
        for sn in suites:
            sm = runner.run_suite(
                sn,
                label_override=args.label if len(suites) == 1 else None,
                seeds_override=seeds_ov,
                attempts_override=args.attempts,
                max_visible_objects_override=args.max_visible_objects,
                save_replay=not args.no_replay,
            )
            agg = sm["aggregates"]
            print(
                f"[SUITE] {sm['suite_id']} ({sm['n_runs']} run) | "
                f"Edge F1 med={agg['edge_f1']['median']:.3f} | "
                f"wVol med={agg['weighted_node_volume_recall']['median']*100:.1f}% | "
                f"col sum_mean={agg['total_collisions']['mean']:.2f}"
            )
        return 0

    if args.command == "runs":
        store = ReplayStore(runs_dir=args.runs_dir)
        if args.runs_cmd == "list":
            rows = store.list_runs()
            for r in rows:
                sp = r.get("spec", {})
                sm = r.get("summary", {})
                print(
                    f"{r['run_id']:52s} | {r['label']:32s} | "
                    f"{sp.get('backend','?')}/{sp.get('n_objects','?')}obj/{sp.get('explorer','?')} | "
                    f"F1={sm.get('edge_f1',0):.3f} | {r['subtasks_count']} task | {r['size_kb']:.1f} KB"
                )
            return 0
        if args.runs_cmd == "rename":
            info = store.rename_run(args.run_id, args.new_label)
            print(json.dumps(info, indent=2))
            return 0

    if args.command == "report":
        from v3.reporting import build_report

        out = build_report(
            group=args.group,
            runs_dir=Path(args.runs_dir) if args.runs_dir else None,
            report_dir=Path(args.report_dir) if args.report_dir else None,
        )
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
