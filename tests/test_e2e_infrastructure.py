"""
Level 4 — Full-Infrastructure End-to-End Headless Tests:
Executes full SimulationCoordinator in --headless mode (Panda3D, AABB collisions,
Tick-1 CollisionTraverser sync, cross-doorway visibility, telemetry.jsonl, final_graph.json,
parallel edge serialization, and underscore ID parsing).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from agent_state import GraphTracker
from core_types import SemanticState, SpatialRelation
from gt_evaluation import parse_relation_string
from perception_system import VLMPerceptionSystem
from topological_filter import TopologicalBayesFilter
from visualizer_server import GraphVisualizerBridge
from world_state import WorldState


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_e2e_headless_simulation_tick1_visibility_and_no_collisions(tmp_path):
    """Runs full SimulationCoordinator in headless subprocess and verifies E2E infrastructure invariants."""
    log_name = "test_e2e_level4_run"
    cmd = [
        sys.executable,
        str(ROOT_DIR / "src" / "main.py"),
        "--headless",
        "--random",
        "--level", "2",
        "--rooms", "2",
        "--seed", "42",
        "--explore",
        "--max-ticks", "25",
        "--log-name", log_name,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT_DIR))
    assert proc.returncode == 0, f"Headless E2E failed:\n{proc.stderr}"

    run_dir = ROOT_DIR / "log" / log_name
    telem_path = run_dir / "telemetry.jsonl"
    graph_path = run_dir / "final_graph.json"
    map_path = run_dir / "map.yaml"

    assert telem_path.exists()
    assert graph_path.exists()
    assert map_path.exists()

    records = [json.loads(line) for line in open(telem_path, "r") if line.strip()]
    assert len(records) == 25

    # Verify required Phase 7 telemetry fields exist
    for r in records:
        assert "sanitized_vlm" in r
        assert "kappa" in r
        assert "sanitizer_stats" in r
        assert "blocked_slots_count" in r
        assert "recalled_objects" in r["inferred_vlm"]

    # Verify zero physical penetrations into solid obstacles along the entire trajectory
    map_cfg = yaml.safe_load(open(map_path, "r"))
    ws = WorldState(map_cfg, sensor_config=None)
    for r in records:
        pos = r["ground_truth"]["position"]
        assert not ws.collides_2d(pos[0], pos[1], radius=0.25), f"Physical penetration at {pos}"

    # Verify Tick-1 broad-phase sync: on default map facing objects directly, Tick 1 must NOT be blind
    cmd_def = [
        sys.executable,
        str(ROOT_DIR / "src" / "main.py"),
        "--headless",
        "--default",
        "--auto",
        "--max-ticks", "5",
        "--seed", "42",
        "--log-name", "test_e2e_tick1_default",
    ]
    proc_def = subprocess.run(cmd_def, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT_DIR))
    assert proc_def.returncode == 0, proc_def.stderr
    def_recs = [json.loads(line) for line in open(ROOT_DIR / "log" / "test_e2e_tick1_default" / "telemetry.jsonl", "r") if line.strip()]
    assert len(def_recs[0]["gt_semantic"]["visible_objects"]) > 0, "Tick-1 blindness detected: CollisionTraverser lagged!"


def test_cross_doorway_visibility_without_hardcoded_20m_cut():
    """An object in an adjacent room visible through an open doorway must NOT be clipped by a hardcoded 20m cut."""
    vlm = VLMPerceptionSystem({"fov_horizontal": 90.0, "fov_vertical": 60.0, "vlm_simulation": {"occlusion_3d": True}})
    # Wall along y=20 with a 3m open doorway between x=8.5 and x=11.5
    occluders_3d = [
        ("WALL_H_0_0_A", (0.0, 19.75, 0.0), (8.5, 20.25, 3.0)),
        ("WALL_H_0_0_B", (11.5, 19.75, 0.0), (20.0, 20.25, 3.0)),
    ]
    cam_pos = np.array([10.0, 15.0, 2.0])
    # Object at (10, 24, 1) is in the next room (y > 20) directly through the open door
    obj_through_door = {"center": [10.0, 24.0, 1.0], "extensions": [0.8, 0.8, 0.8]}
    vis_open = vlm._compute_visibility_fraction_3d(cam_pos, "TABLE_NEXT", obj_through_door, occluders_3d)
    assert vis_open > 0.5

    # Object at (3, 24, 1) is behind the solid wall segment -> strictly occluded (0.0)
    obj_behind_wall = {"center": [3.0, 24.0, 1.0], "extensions": [0.8, 0.8, 0.8]}
    vis_blocked = vlm._compute_visibility_fraction_3d(cam_pos, "TABLE_HIDDEN", obj_behind_wall, occluders_3d)
    assert vis_blocked == 0.0


def test_parallel_edges_and_underscore_ids_in_visualizer_payload():
    """Verifies parallel directed edges keep unique IDs and underscore object IDs parse cleanly."""
    tracker = GraphTracker(consolidate_turns=False)
    s1 = SemanticState({"WALL_OBJ_12", "ONTOP_3", "TABLE_2"}, {SpatialRelation("ONTOP_3", "on-top", "TABLE_2")})
    s2 = SemanticState({"WALL_OBJ_12", "TABLE_2"}, set())
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, s1)
    tracker.update_state({TopologicalBayesFilter.NEW_NODE: 1.0}, s2, action="FORWARD")
    tracker.update_state({1: 0.9, -1: 0.1}, s1, action="BACKWARD")
    # Add a second parallel transition (1 -> 2, TURN_LEFT)
    tracker.update_state({2: 0.9, -1: 0.1}, s2, action="TURN_LEFT")

    bridge = GraphVisualizerBridge(tracker=tracker, config_colors={})
    payload = json.loads(bridge._serialize_graph())

    edge_ids = [e["id"] for e in payload["edges"]]
    assert len(edge_ids) == len(set(edge_ids)), "Parallel edge IDs collided!"
    assert "1-2-FORWARD" in edge_ids
    assert "1-2-TURN_LEFT" in edge_ids

    # Verify underscore relation string parses cleanly back to exact SpatialRelation
    n1 = next(n for n in payload["nodes"] if n["id"] == 1)
    rel_str = n1["relations"][0]
    parsed = parse_relation_string(rel_str)
    assert parsed == SpatialRelation("ONTOP_3", "on-top", "TABLE_2")


def test_symbolic_navigation_spl_penalizes_one_way_fragmented_chain():
    """A fragmented 1-way chain without loop closures cannot return to earlier nodes (SPL ~ 50% < loop-closed)."""
    from gt_evaluation import evaluate_symbolic_navigation_spl

    chain_graph = {
        "nodes": [{"id": i, "objects": [f"OBJ_{i}"]} for i in range(1, 7)],
        "edges": [{"from": i, "to": i + 1, "action": "FORWARD"} for i in range(1, 6)],
    }
    closed_graph = {
        "nodes": [{"id": i, "objects": [f"OBJ_{i}"]} for i in range(1, 7)],
        "edges": [{"from": i, "to": i + 1, "action": "FORWARD"} for i in range(1, 6)] + [
            {"from": 6, "to": 1, "action": "FORWARD"}
        ],
    }
    res_chain = evaluate_symbolic_navigation_spl(chain_graph)
    res_closed = evaluate_symbolic_navigation_spl(closed_graph)
    assert res_chain["sr"] < 0.65
    assert res_closed["sr"] == pytest.approx(1.0)
    assert res_closed["spl"] > res_chain["spl"]


def test_camera_height_stays_below_wall_height_preventing_over_wall_peek():
    """Camera height at agent spawn z=1.50 must stay below 3.0 m walls so 3D rays cannot peek over walls."""
    from core_types import AgentState
    vlm = VLMPerceptionSystem({"fov_horizontal": 90.0, "fov_vertical": 60.0, "vlm_simulation": {"occlusion_3d": True}})
    agent = AgentState(position=np.array([10.0, 17.0, 1.50]), yaw=0.0, pitch=0.0)
    cam_pos, _, _, _ = vlm._camera_basis(agent)
    assert 1.50 <= float(cam_pos[2]) <= 1.80
    wall_occluders = [("WALL_H_0_0", (0.0, 19.75, 0.0), (20.0, 20.25, 3.0))]
    tall_obj_next_room = {"center": [10.0, 30.0, 2.2], "extensions": [0.5, 0.5, 0.5]}
    assert vlm._compute_visibility_fraction_3d(cam_pos, "WALL_OBJ_NEXT", tall_obj_next_room, wall_occluders) == 0.0


def test_async_low_rate_vlm_does_not_confirm_single_frame_fp():
    """At low VLM rate (2 Hz on 10 Hz physics), repeated stale frames must NOT re-trigger temporal confirmation."""
    cmd = [
        sys.executable,
        str(ROOT_DIR / "src" / "main.py"),
        "--headless",
        "--default",
        "--auto",
        "--max-ticks", "20",
        "--seed", "42",
        "--vlm-preset", "nominal",
        "--vlm-rate-hz", "2.0",
        "--vlm-latency-ms", "100.0",
        "--log-name", "test_e2e_async_vlm",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT_DIR))
    assert proc.returncode == 0, f"Async VLM E2E failed:\n{proc.stderr}"
    recs = [json.loads(line) for line in open(ROOT_DIR / "log" / "test_e2e_async_vlm" / "telemetry.jsonl", "r") if line.strip()]
    assert len(recs) == 20
    # At 2 Hz with 100ms latency, the very first tick (t=0.1s) has not yet delivered the t=0.0s frame
    # and transient GHOST_TRANSIENT_* single-capture FPs must never leak into filtered_vlm!
    for r in recs:
        for obj in r["filtered_vlm"]["visible_objects"]:
            assert not obj.startswith("GHOST_TRANSIENT_"), f"Single-frame async FP leaked: {obj}"
