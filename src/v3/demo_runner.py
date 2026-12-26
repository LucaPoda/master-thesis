"""CLI demo runner for Semantic States v3 (delegates to unified v3.runtime + ExperimentRunner)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from v3.config import load_v3_config
from v3.gt_graph import build_reachable_gt_graph, compare_state_graphs
from v3.agent import SemanticAgent
from v3.graph import TelemetryJSONLWriter
from v3.planner import SymbolicNavigator
from v3.runtime import RunSpec, build_controller, build_env, build_explorer
from v3.sensors.oracle import OracleQualitativeSensor


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    cfg = load_v3_config()
    parser = argparse.ArgumentParser(description="Semantic States v3 Demo Runner")
    parser.add_argument("--backend", choices=("2d", "panda3d"), default="2d")
    parser.add_argument("--scenario", choices=("2obj", "3obj"), default="2obj")
    parser.add_argument("--map-config", type=str, default=None)
    parser.add_argument("--explorer", choices=cfg.benchmarks.explorers, default="active_frontier")
    parser.add_argument("--controller", choices=("funnel", "clf_cbf"), default="clf_cbf")
    parser.add_argument("--kinematics", choices=("holonomic", "diff_drive"), default="holonomic")
    parser.add_argument("--occlusion-3d", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--windowed", action="store_true", default=False)
    parser.add_argument("--visualizer", action="store_true", default=False)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-goals", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default="log/v3_demo")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_v3_config()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_obj = 2 if args.scenario == "2obj" else 3
    spec = RunSpec(
        backend=args.backend,
        n_objects=n_obj,
        layout="default",
        explorer=args.explorer,
        controller=args.controller,
        kinematics=args.kinematics,
        occlusion_3d=bool(args.occlusion_3d),
    )

    if args.map_config and args.backend == "panda3d":
        from v3.adapters.panda3d_env import Panda3DEnv

        env = Panda3DEnv(
            map_path=Path(args.map_config),
            kinematics=args.kinematics,
            headless=not args.windowed,
            use_graphics=True,
        )
        start_pose = env.start_pose
        sq_box = True
    else:
        env, start_pose, sq_box = build_env(
            spec,
            cfg,
            headless=not args.windowed,
            use_graphics=(args.backend == "panda3d"),
        )

    try:
        sc = env.get_sensor_config()
        bounds = env.get_room_bounds()
        gt_bounds = (bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y) if bounds else None
        sensor = OracleQualitativeSensor(env, occlusion_3d=args.occlusion_3d)
        with TelemetryJSONLWriter(out_dir / "telemetry.jsonl") as writer:
            agent = SemanticAgent(env, sensor, telemetry=writer)
            if args.visualizer:
                from v3.visualizer_bridge import V3VisualizerBridge

                V3VisualizerBridge(
                    agent.graph,
                    agent=agent,
                    object_ids=list(env.get_object_positions().keys()),
                    port=args.port,
                    start_server=True,
                )

            explorer = build_explorer(args.explorer, sc, env, n_objects=n_obj)
            exp_report = explorer.explore(agent)

            gt = build_reachable_gt_graph(
                env.get_object_positions(),
                sc,
                start_pose,
                bounds=gt_bounds,
                obstacles=env.get_obstacles() if hasattr(env, "get_obstacles") else None,
                robot_radius=float(getattr(env, "robot_radius", cfg.sensor.robot_radius)),
                square_box_clearance=sq_box,
                method="exact" if not args.occlusion_3d else "grid",
            )
            gt_cmp = compare_state_graphs(gt.graph, agent.graph, gt_meta=gt)

            ctrl = build_controller(args.controller, args.kinematics, sc, float(env.robot_radius), cfg)
            nav = SymbolicNavigator(agent, ctrl, env, dt=cfg.sensor.dt, max_edge_steps=cfg.controllers.max_edge_steps)
            goal_ids = agent.graph.node_ids()[: max(0, args.max_goals)]
            nav_results = []
            for nid in goal_ids:
                if nid == agent.current_node:
                    continue
                res = nav.go(lambda cand, _v, tgt=nid: cand == tgt)
                nav_results.append(
                    {
                        "goal_node": nid,
                        "success": res.success,
                        "exactly_planned": res.exactly_planned,
                        "steps": res.steps,
                        "collisions": res.collisions,
                        "planned": res.planned,
                        "visited": res.visited,
                    }
                )

        (out_dir / "state_graph.json").write_text(
            json.dumps(agent.graph.to_dict(), indent=2), encoding="utf-8"
        )
        (out_dir / "gt_comparison.json").write_text(
            json.dumps(gt_cmp.to_dict(), indent=2), encoding="utf-8"
        )
        summary = {
            "backend": args.backend,
            "scenario": args.scenario,
            "explorer": args.explorer,
            "controller": args.controller,
            "kinematics": args.kinematics,
            "occlusion_3d": bool(args.occlusion_3d),
            "nodes_discovered": exp_report.nodes_discovered,
            "edges_discovered": exp_report.edges_discovered,
            "stations_visited": exp_report.stations_visited,
            "node_f1": gt_cmp.node_f1,
            "edge_f1": gt_cmp.edge_f1,
            "vis_edge_f1": gt_cmp.vis_edge_f1,
            "rel_edge_f1": gt_cmp.rel_edge_f1,
            "weighted_node_volume_recall": gt_cmp.weighted_node_volume_recall,
            "weighted_node_area_recall": gt_cmp.weighted_node_area_recall,
            "weighted_edge_recall": gt_cmp.weighted_edge_recall,
            "collisions": agent.collision_count,
            "invariance_violations": len(agent.violations),
            "navigation": nav_results,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
