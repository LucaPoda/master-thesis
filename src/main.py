# src/main.py
import sys
import yaml
import argparse
import time
import jsonlines
import json
import numpy as np
from pathlib import Path
from direct.task import Task

from core_types import PerceptionInput, RoomBounds
from world_state import WorldState
from perception_system import VLMPerceptionSystem
from spatial_reasoner import GroundTruthSpatialReasoner
from topological_filter import TopologicalBayesFilter
from temporal_filter import SemanticTemporalFilter
from action_model import QualitativeActionModel
from relational_inference import RelationalInferenceEngine
from visualizer_server import GraphVisualizerBridge
from graphic_engine import GraphicEngine
from agent_state import GraphTracker
from map_generator import MapGenerator, save_generated_map, generate_room_coverage
from controllers import (
    KeyboardController,
    RecordingKeyboardController,
    ReplayController,
    TrajectoryController,
    ActiveExplorationController
)

def parse_arguments_and_setup(custom_args=None):
    parser = argparse.ArgumentParser(description="Pure Topological Semantic SLAM")
    parser.add_argument("--random", "--procedural", action="store_true", dest="random", help="Generate procedural map")
    parser.add_argument("--level", "--complexity", type=int, default=1, dest="level", help="Complexity level (1 to 3)")
    parser.add_argument("--rooms", "--num-rooms", type=int, default=1, dest="rooms", help="Number of rooms")
    parser.add_argument("--run", type=str, help="Load a specific run")
    parser.add_argument("--default", action="store_true", help="Force config_map.yaml")
    parser.add_argument("--record", action="store_true", help="Record trajectory")
    parser.add_argument("--replay", type=str, help="Path to JSON replay")
    parser.add_argument("--auto", action="store_true", help="Auto trajectory")
    parser.add_argument("--explore", action="store_true", help="Active exploration controller based on Shannon entropy")
    parser.add_argument("--serve", action="store_true", help="Start Vis.js web visualizer server")
    parser.add_argument("--max-ticks", type=int, default=None, help="Maximum number of simulation ticks before auto-exit")
    parser.add_argument("--headless", action="store_true", help="Run without screen rendering")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable experiments")
    parser.add_argument("--map", type=str, default=None, help="Explicit path to an existing map.yaml file")
    parser.add_argument("--log-name", type=str, default=None, help="Explicit log directory name")
    parser.add_argument("--persistence-frames", type=int, default=None, help="Override persistence_frames")
    parser.add_argument("--confirmation-threshold", type=int, default=None, help="Override confirmation_threshold")
    parser.add_argument("--relation-window-size", type=int, default=None, help="Override relation_window_size")
    parser.add_argument("--no-gating", action="store_true", help="Disable Freksa consistency likelihood gating")
    parser.add_argument("--no-inference", action="store_true", help="Disable deductive relational inference engine")
    
    args = parser.parse_args(custom_args) if custom_args is not None else parser.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)

    root_path = Path(__file__).parent.parent
    config_path = root_path / "config"
    log_path = root_path / "log"
    log_path.mkdir(parents=True, exist_ok=True)
    last_run_file = log_path / "last_run.txt"
    
    current_run = "default"
    map_file_path = config_path / "config_map.yaml"

    if args.map:
        import shutil
        src_map = Path(args.map)
        current_run = args.log_name if args.log_name else current_run
        dst_dir = log_path / current_run
        dst_dir.mkdir(parents=True, exist_ok=True)
        map_file_path = dst_dir / "map.yaml"
        if src_map.resolve() != map_file_path.resolve():
            shutil.copy(src_map, map_file_path)
    elif args.log_name:
        current_run = args.log_name
        if args.random:
            gen_config = yaml.safe_load(open(config_path / "config_generator.yaml", "r")) if (config_path / "config_generator.yaml").exists() else {}
            generator = MapGenerator(level=args.level, num_rooms=args.rooms, config=gen_config)
            save_generated_map(generator.generate(), root_path, run_id=current_run)
            map_file_path = log_path / current_run / "map.yaml"
    elif args.replay:
        with open(args.replay, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict) and "map_file" in data:
                map_file_path = Path(data["map_file"])
                current_run = map_file_path.parent.name
    elif args.random:
        gen_config = yaml.safe_load(open(config_path / "config_generator.yaml", "r")) if (config_path / "config_generator.yaml").exists() else {}
        generator = MapGenerator(level=args.level, num_rooms=args.rooms, config=gen_config)
        current_run = save_generated_map(generator.generate(), root_path)
        map_file_path = log_path / current_run / "map.yaml"
    elif args.run:
        current_run = args.run
        map_file_path = log_path / current_run / "map.yaml"
    elif not args.default and last_run_file.exists():
        saved_run = open(last_run_file, "r").read().strip()
        if saved_run != "default" and (log_path / saved_run / "map.yaml").exists():
            current_run = saved_run
            map_file_path = log_path / saved_run / "map.yaml"

    with open(last_run_file, "w") as f:
        f.write(current_run)
        
    run_log_dir = log_path / current_run
    run_log_dir.mkdir(parents=True, exist_ok=True)
    return args, map_file_path, run_log_dir

class TelemetryLogger:
    def __init__(self, log_dir, rate_hz=10.0):
        self.interval = (1.0 / rate_hz) if rate_hz > 0 else 0.0
        self.last_log_time = 0.0
        self.file = jsonlines.open(Path(log_dir) / "telemetry.jsonl", mode='w')

    def tick(self, payload):
        now = time.time()
        if self.interval <= 0.0 or (now - self.last_log_time >= self.interval):
            payload["timestamp"] = now
            self.file.write(payload)
            self.last_log_time = now

class SimulationCoordinator:
    def __init__(self, args, map_file, log_dir):
        self.args = args
        self.log_dir = Path(log_dir)
        self.headless = args.headless
        self.simulation_done = False
        
        config_load = lambda x: yaml.safe_load(open(Path(__file__).parent.parent / "config" / x, "r"))
        map_config = yaml.safe_load(open(map_file, "r"))
        sensor_config = config_load("config_sensors.yaml")

        self.world = WorldState(map_config)
        update_freq = float(sensor_config.get("update_frequency_hz", 10.0))
        self.fixed_dt = 1.0 / update_freq if update_freq > 0 else 0.1
        log_rate = 0.0 if self.headless else sensor_config.get('telemetry', {}).get('logging_rate_hz', 10.0)
        self.logger = TelemetryLogger(log_dir, rate_hz=log_rate)
        
        # Pure Topological Pipeline Components
        filter_config = config_load("config_filters.yaml") if (Path(__file__).parent.parent / "config" / "config_filters.yaml").exists() else {}
        tbf_config = filter_config.get("topological_bayes_filter", {})
        stf_config = filter_config.get("semantic_temporal_filter", {})
        
        pers_frames = args.persistence_frames if getattr(args, 'persistence_frames', None) is not None else stf_config.get("persistence_frames", 5)
        conf_thresh = args.confirmation_threshold if getattr(args, 'confirmation_threshold', None) is not None else stf_config.get("confirmation_threshold", 2)
        rel_win = args.relation_window_size if getattr(args, 'relation_window_size', None) is not None else stf_config.get("relation_window_size", 5)

        self.perception = VLMPerceptionSystem(sensor_config)
        self.semantic_filter = SemanticTemporalFilter(
            persistence_frames=pers_frames,
            confirmation_threshold=conf_thresh,
            relation_window_size=rel_win
        )
        self.gt_reasoner = GroundTruthSpatialReasoner()
        self.inference_engine = RelationalInferenceEngine()
        self.enable_inference = not getattr(args, 'no_inference', False)
        
        self.action_model = QualitativeActionModel()
        self.prev_filtered_vlm = None

        enable_gating = not getattr(args, 'no_gating', False)
        is_raw_baseline = (pers_frames == 0 and not enable_gating and not self.enable_inference)
        self.bayes_filter = TopologicalBayesFilter(
            new_node_prior=tbf_config.get("new_node_prior", 0.1),
            stay_prob=tbf_config.get("stay_prob", 0.6),
            move_prob=tbf_config.get("move_prob", 0.4),
            enable_gating=enable_gating
        )
        self.tracker = GraphTracker(
            consensus_threshold=0.0 if is_raw_baseline else 0.30,
            consolidate_turns=False
        )
        if "loop_closure_threshold" in tbf_config:
            self.tracker.loop_closure_threshold = tbf_config["loop_closure_threshold"]
        
        self.graphics = GraphicEngine(config_load("config_view.yaml"), sensor_config, headless=args.headless)
        
        # Controller Selection
        if args.replay:
            self.controller = ReplayController(args.replay)
        elif args.auto:
            self.controller = TrajectoryController(generate_room_coverage(map_config), map_config=map_config)
        elif getattr(args, 'explore', False):
            self.controller = ActiveExplorationController(
                bayes_filter=self.bayes_filter,
                entropy_threshold=1.2,
                max_steps=args.max_ticks,
                map_config=map_config
            )
        else:
            base_ctrl = KeyboardController(config_load("config_controllers.yaml"))
            self.controller = RecordingKeyboardController(base_ctrl, log_dir, map_file) if args.record else base_ctrl

        # Web Visualizer Bridge (Vis.js Real-Time Server)
        self.visualizer = None
        if not self.headless or getattr(args, 'serve', False):
            colors = {}
            for obj_id, obj_data in map_config.get("objects", {}).items():
                c = obj_data.get("color", [0.5, 0.5, 0.5])
                if isinstance(c, (list, tuple)) and len(c) >= 3:
                    colors[obj_id] = f"#{int(c[0]*255):02x}{int(c[1]*255):02x}{int(c[2]*255):02x}"
                elif isinstance(c, str):
                    colors[obj_id] = c
            self.visualizer = GraphVisualizerBridge(
                tracker=self.tracker,
                config_colors=colors,
                bayes_filter=self.bayes_filter
            )
            self.visualizer.start()

        self.graphics.initialize_world_graphics(self.world.get_objects())
        self.graphics.taskMgr.add(self.tick, "main_simulation_loop")

    def tick(self, task):
        dt = self.fixed_dt if self.headless else min(self.graphics.taskMgr.globalClock.getDt(), 0.1)
        inputs = PerceptionInput(
            raw_inputs=self.graphics.poll_inputs(), 
            agent_state=self.world.get_agent_state(),
            world_objects=self.world.get_objects(), 
            collision_queue=self.graphics.cHandler, 
            timestamp=time.time()
        )
        
        # 1. Apply commands and discretize qualitative action
        command = self.controller.get_command(inputs, dt, belief=self.bayes_filter.belief)
        executed_action = self.action_model.discretize_command(
            command,
            agent_state=self.world.get_agent_state()
        )
        self.world.apply_command(command, dt)
        gt_state = self.world.get_agent_state()
        
        # 2. Ground Truth Semantic Baseline (Frustum oracle for telemetry/metrics)
        gt_visible = self.perception.get_frustum_objects(inputs)
        gt_semantic = self.gt_reasoner.compute_relations(gt_visible, inputs)
        
        # 3. VLM Perception (Stochastic Raw Output) & Temporal Denoising Filter
        raw_vlm = self.perception.scan_environment(inputs)
        filtered_vlm = self.semantic_filter.update(raw_vlm)
        
        # 3.1 Relational Deductive Inference (pure frame deduction prior to Bayesian localization)
        if self.enable_inference:
            deduced_vlm = self.inference_engine.infer_relations(filtered_vlm)
        else:
            deduced_vlm = filtered_vlm
        
        # 4. Discrete Bayesian Filter & Topological Graph Tracking
        # Wait until at least one landmark is confirmed in working memory to prevent empty phantom nodes
        if deduced_vlm.visible_objects:
            self.bayes_filter.predict(list(self.tracker.edges), executed_action=executed_action)
            prob_distribution = self.bayes_filter.update(
                deduced_vlm,
                self.tracker.node_states,
                previous_observation=self.prev_filtered_vlm,
                executed_action=executed_action
            )
            self.prev_filtered_vlm = deduced_vlm

            # 5. Update the Graph and trigger Loop Closures if confident
            self.tracker.update_state(prob_distribution, deduced_vlm, action=executed_action)
            self.bayes_filter.sync_nodes(self.tracker.node_states)
            prob_distribution = dict(self.bayes_filter.belief)
        else:
            prob_distribution = dict(self.bayes_filter.belief)

        # 5.1 Out-of-Sight Node Memory Composition (post-localization enrichment)
        if (
            self.enable_inference
            and self.tracker.current_node_id is not None
            and self.tracker.current_node_id in self.tracker.node_states
        ):
            inferred_vlm = self.inference_engine.enrich_with_node_memory(
                deduced_vlm,
                self.tracker.get_consensus_state(self.tracker.current_node_id)
            )
        else:
            inferred_vlm = deduced_vlm
        
        current_entropy = ActiveExplorationController.compute_shannon_entropy(prob_distribution)

        self.logger.tick({
            "ground_truth": gt_state.to_dict() if hasattr(gt_state, 'to_dict') else gt_state.__dict__,
            "action": executed_action,
            "current_node_id": self.tracker.current_node_id,
            "belief_distribution": prob_distribution,
            "belief_entropy": current_entropy,
            "inconsistencies_detected": getattr(self.bayes_filter, 'last_inconsistencies', 0),
            "gated": bool(getattr(self.bayes_filter, 'last_inconsistencies', 0) > 0 and getattr(self.bayes_filter, 'enable_gating', True)),
            "num_nodes": len(self.tracker.node_states),
            "num_edges": len(self.tracker.edges),
            "gt_semantic": {
                "visible_objects": list(gt_semantic.visible_objects),
                "relations": [f"{r.subject}_{r.relation}_{r.target}" for r in gt_semantic.relations]
            },
            "raw_vlm": {
                "visible_objects": list(raw_vlm.visible_objects),
                "relations": [f"{r.subject}_{r.relation}_{r.target}" for r in raw_vlm.relations]
            },
            "filtered_vlm": {
                "visible_objects": list(filtered_vlm.visible_objects),
                "relations": [f"{r.subject}_{r.relation}_{r.target}" for r in filtered_vlm.relations]
            },
            "inferred_vlm": {
                "visible_objects": list(inferred_vlm.visible_objects),
                "relations": [f"{r.subject}_{r.relation}_{r.target}" for r in inferred_vlm.relations]
            }
        })

        # Update Live Web Visualizer Telemetry
        if self.visualizer is not None:
            active_objs = (
                list(self.semantic_filter.active_tracks.keys())
                if hasattr(self.semantic_filter, 'active_tracks')
                else list(filtered_vlm.visible_objects)
            )
            self.visualizer.update_telemetry(
                current_action=executed_action,
                belief_entropy=current_entropy,
                permanence_objects=active_objs
            )
        
        # 3D Visual Layer
        visible_render_dict = {}
        if not self.headless:
            world_objs = self.world.get_objects()
            for obj_id in filtered_vlm.visible_objects:
                if obj_id in world_objs:
                    visible_render_dict[obj_id] = {
                        "center": world_objs[obj_id]["center"],
                        "extensions": world_objs[obj_id]["extensions"]
                    }
                    
        # Graphic engine render update 
        self.graphics.update_render(gt_state, visible_render_dict)
        
        # --- Progress Bar & Auto-Exit Logic ---
        if self.headless and not self.simulation_done:
            current = 0
            total = 1
            is_auto = False
            
            max_ticks = getattr(self.args, "max_ticks", None)
            self.tick_counter = getattr(self, "tick_counter", 0) + 1
            
            # Check if tick-bounded, trajectory, or replay
            if max_ticks is not None:
                current = self.tick_counter
                total = max_ticks
                is_auto = True
            elif hasattr(self.controller, 'current_wp_idx') and hasattr(self.controller, 'waypoints'):
                current = self.controller.current_wp_idx
                total = len(self.controller.waypoints)
                is_auto = True
            elif hasattr(self.controller, 'frame') and hasattr(self.controller, 'history'):
                current = self.controller.frame
                total = len(self.controller.history)
                is_auto = True
                
            if is_auto:
                progress = current / float(total) if total > 0 else 1.0
                bar_len = 40
                filled = int(round(bar_len * progress))
                bar = '=' * filled + '-' * (bar_len - filled)
                sys.stdout.write(f'\r[INFO] Headless Simulation: [{bar}] {progress*100:.1f}% ({current}/{total}) Action: {executed_action} H: {current_entropy:.3f} bit')
                sys.stdout.flush()
                
                # Exit when progress is completed
                if current >= total:
                    sys.stdout.write('\n[INFO] Simulation goal reached. Exiting gracefully.\n')
                    self.simulation_done = True
                    self.graphics.taskMgr.stop()
                    return Task.done
                    
        return Task.cont

    def run(self):
        try:
            self.graphics.run()
        finally:
            if hasattr(self.controller, 'save'): self.controller.save()
            try:
                graph_path = self.log_dir / "final_graph.json"
                with open(graph_path, "w") as gf:
                    json.dump(self.tracker.get_graph_data(), gf, indent=2)
            except Exception:
                pass
            if hasattr(self.logger, 'file'):
                self.logger.file.close()

def run_simulation(custom_args=None):
    args, map_f, log_d = parse_arguments_and_setup(custom_args)
    SimulationCoordinator(args, map_f, log_d).run()

if __name__ == "__main__":
    run_simulation()
