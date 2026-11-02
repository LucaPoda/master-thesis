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
from graphic_engine import GraphicEngine
from agent_state import GraphTracker
from map_generator import MapGenerator, save_generated_map, generate_room_coverage
from controllers import KeyboardController, RecordingKeyboardController, ReplayController, TrajectoryController

def parse_arguments_and_setup(custom_args=None):
    parser = argparse.ArgumentParser(description="Pure Topological Semantic SLAM")
    parser.add_argument("--random", action="store_true", help="Generate procedural map")
    parser.add_argument("--level", type=int, default=1, help="Complexity level")
    parser.add_argument("--rooms", type=int, default=1, help="Number of rooms")
    parser.add_argument("--run", type=str, help="Load a specific run")
    parser.add_argument("--default", action="store_true", help="Force config_map.yaml")
    parser.add_argument("--record", action="store_true", help="Record trajectory")
    parser.add_argument("--replay", type=str, help="Path to JSON replay")
    parser.add_argument("--auto", action="store_true", help="Auto trajectory")
    parser.add_argument("--headless", action="store_true", help="Run without screen rendering")
    
    args = parser.parse_args(custom_args) if custom_args is not None else parser.parse_args()

    root_path = Path(__file__).parent.parent
    config_path = root_path / "config"
    log_path = root_path / "log"
    log_path.mkdir(parents=True, exist_ok=True)
    last_run_file = log_path / "last_run.txt"
    
    current_run = "default"
    map_file_path = config_path / "config_map.yaml"

    if args.replay:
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
        self.interval = 1.0 / rate_hz
        self.last_log_time = time.time()
        self.file = jsonlines.open(Path(log_dir) / "telemetry.jsonl", mode='w')

    def tick(self, payload):
        now = time.time()
        if now - self.last_log_time >= self.interval:
            payload["timestamp"] = now
            self.file.write(payload)
            self.last_log_time = now

class SimulationCoordinator:
    def __init__(self, args, map_file, log_dir):
        self.headless = args.headless
        self.simulation_done = False
        
        config_load = lambda x: yaml.safe_load(open(Path(__file__).parent.parent / "config" / x, "r"))
        map_config = yaml.safe_load(open(map_file, "r"))
        sensor_config = config_load("config_sensors.yaml")

        self.world = WorldState(map_config)
        self.logger = TelemetryLogger(log_dir, rate_hz=sensor_config.get('telemetry', {}).get('logging_rate_hz', 10.0))
        
        # New Pure Topological Pipeline
        filter_config = config_load("config_filters.yaml") if (Path(__file__).parent.parent / "config" / "config_filters.yaml").exists() else {}
        tbf_config = filter_config.get("topological_bayes_filter", {})
        stf_config = filter_config.get("semantic_temporal_filter", {})
        
        self.perception = VLMPerceptionSystem(sensor_config)
        self.semantic_filter = SemanticTemporalFilter(
            persistence_frames=stf_config.get("persistence_frames", 5),
            confirmation_threshold=stf_config.get("confirmation_threshold", 2),
            relation_window_size=stf_config.get("relation_window_size", 5)
        )
        self.gt_reasoner = GroundTruthSpatialReasoner()
        
        self.action_model = QualitativeActionModel()
        self.prev_filtered_vlm = None

        self.bayes_filter = TopologicalBayesFilter(
            new_node_prior=tbf_config.get("new_node_prior", 0.1),
            stay_prob=tbf_config.get("stay_prob", 0.6),
            move_prob=tbf_config.get("move_prob", 0.4)
        )
        self.tracker = GraphTracker()
        if "loop_closure_threshold" in tbf_config:
            self.tracker.loop_closure_threshold = tbf_config["loop_closure_threshold"]
        
        self.graphics = GraphicEngine(config_load("config_view.yaml"), sensor_config, headless=args.headless)
        
        if args.replay:
            self.controller = ReplayController(args.replay)
        elif args.auto:
            self.controller = TrajectoryController(generate_room_coverage(map_config))        
        else:
            base_ctrl = KeyboardController(config_load("config_controllers.yaml"))
            self.controller = RecordingKeyboardController(base_ctrl, log_dir, map_file) if args.record else base_ctrl

        self.graphics.initialize_world_graphics(self.world.get_objects())
        self.graphics.taskMgr.add(self.tick, "main_simulation_loop")

    def tick(self, task):
        dt = self.graphics.taskMgr.globalClock.getDt()
        inputs = PerceptionInput(
            raw_inputs=self.graphics.poll_inputs(), 
            agent_state=self.world.get_agent_state(),
            world_objects=self.world.get_objects(), 
            collision_queue=self.graphics.cHandler, 
            timestamp=time.time()
        )
        
        # 1. Apply commands and discretize qualitative action
        command = self.controller.get_command(inputs, dt)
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
        
        # 4. Discrete Bayesian Filter (Action-Conditioned Prediction & Gated Emission Update)
        self.bayes_filter.predict(list(self.tracker.edges), executed_action=executed_action)
            
        prob_distribution = self.bayes_filter.update(
            filtered_vlm,
            self.tracker.node_states,
            previous_observation=self.prev_filtered_vlm,
            executed_action=executed_action
        )
        self.prev_filtered_vlm = filtered_vlm
        
        # 5. Update the Graph and trigger Loop Closures if confident
        self.tracker.update_state(prob_distribution, filtered_vlm, action=executed_action)
        
        self.logger.tick({
            "ground_truth": gt_state.to_dict() if hasattr(gt_state, 'to_dict') else gt_state.__dict__,
            "action": executed_action,
            "belief_distribution": prob_distribution,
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
            }
        })
        
        # --- FIX: Ricostruiamo un layer visivo puramente per il rendering 3D ---
        visible_render_dict = {}
        # Se non siamo in headless, generiamo la grafica
        if not self.headless:
            world_objs = self.world.get_objects()
            for obj_id in filtered_vlm.visible_objects:
                if obj_id in world_objs:
                    # Iniettiamo i dati della GT solo per il display a schermo degli oggetti confermati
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
            
            # Controlla se il controller in uso è a traiettoria definita o in replay
            if hasattr(self.controller, 'current_wp_idx') and hasattr(self.controller, 'waypoints'):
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
                sys.stdout.write(f'\r[INFO] Headless Simulation Progress: [{bar}] {progress*100:.1f}% ({current}/{total})')
                sys.stdout.flush()
                
                # Chiude la simulazione quando la traiettoria è completata
                if current >= total:
                    sys.stdout.write('\n[INFO] Trajectory completed. Exiting simulation gracefully.\n')
                    self.simulation_done = True
                    self.graphics.taskMgr.stop()
                    return Task.done
                    
        return Task.cont

    def run(self):
        try:
            self.graphics.run()
        finally:
            if hasattr(self.controller, 'save'): self.controller.save()
            if hasattr(self.logger, 'file'): self.logger.file.close()

def run_simulation(custom_args=None):
    args, map_f, log_d = parse_arguments_and_setup(custom_args)
    SimulationCoordinator(args, map_f, log_d).run()

if __name__ == "__main__":
    run_simulation()
