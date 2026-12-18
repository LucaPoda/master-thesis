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

from core_types import PerceptionInput, SemanticState
from world_state import WorldState
from perception_system import VLMPerceptionSystem
from spatial_reasoner import GroundTruthSpatialReasoner
from qsr_sanitizer import IntraFrameQSRSanitizer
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
    ActiveExplorationController,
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
    parser.add_argument("--auto", action="store_true", help="Auto trajectory (deterministic benchmark rail)")
    parser.add_argument("--explore", action="store_true", help="Metric-free active exploration controller")
    parser.add_argument("--serve", action="store_true", help="Start Vis.js web visualizer server")
    parser.add_argument("--max-ticks", type=int, default=None, help="Maximum number of simulation ticks before auto-exit")
    parser.add_argument("--headless", action="store_true", help="Run without screen rendering")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable experiments")
    parser.add_argument("--map", type=str, default=None, help="Explicit path to an existing map.yaml file")
    parser.add_argument("--log-name", type=str, default=None, help="Explicit log directory name")

    # Independent Single-Variable Ablation & VLM Simulation Flags (Phase 7)
    parser.add_argument("--persistence-frames", type=int, default=None, help="Override persistence_frames")
    parser.add_argument("--persistence-seconds", type=float, default=None, help="Override persistence_seconds")
    parser.add_argument("--confirmation-threshold", type=int, default=None, help="Override confirmation_threshold")
    parser.add_argument("--relation-window-size", type=int, default=None, help="Override relation_window_size")
    parser.add_argument("--no-sanitizer", action="store_true", help="Disable IntraFrameQSRSanitizer")
    parser.add_argument("--no-temporal", action="store_true", help="Disable SemanticTemporalFilter (raw pass-through)")
    parser.add_argument("--no-gating", action="store_true", help="Disable Tempered Freksa consistency likelihood gating")
    parser.add_argument("--no-inference", action="store_true", help="Disable deductive relational inference engine")
    parser.add_argument("--no-idf", action="store_true", help="Disable Weighted IDF-Jaccard (use unweighted Jaccard)")
    parser.add_argument("--no-confidences", action="store_true", help="Confidence-blind mode: disable VLM confidence scores across perception, sanitizer, and temporal filter")
    parser.add_argument("--enforce-ontology", action="store_true", help="Opt-in physical support-rank ontology in IntraFrameQSRSanitizer")
    parser.add_argument("--enable-wake-boost", action="store_true", help="Opt-in legacy sensor-resetting wake_boost heuristic in Bayes filter")
    parser.add_argument("--vlm-preset", type=str, choices=["ideal", "nominal", "harsh"], default=None, help="Override VLM noise preset")
    parser.add_argument("--vlm-rate-hz", type=float, default=None, help="Override VLM inference frequency (Hz)")
    parser.add_argument("--vlm-latency-ms", type=float, default=None, help="Override VLM delivery latency (ms)")
    parser.add_argument("--motion-mode", type=str, choices=["continuous", "discrete"], default="continuous", help="Kinematics & consistency model")
    parser.add_argument("--no-motion-noise", action="store_true", help="Disable actuator slip & proprioceptive odometry/IMU noise")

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
        with open(args.replay, "r") as f:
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
        self.file = jsonlines.open(Path(log_dir) / "telemetry.jsonl", mode="w")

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
        self.sim_time: float = 0.0
        self.tick_counter: int = 0

        config_dir = Path(__file__).parent.parent / "config"
        config_load = lambda x: yaml.safe_load(open(config_dir / x, "r"))
        map_config = yaml.safe_load(open(map_file, "r"))
        sensor_config = config_load("config_sensors.yaml")
        ctrl_config = config_load("config_controllers.yaml")
        filter_config = config_load("config_filters.yaml") if (config_dir / "config_filters.yaml").exists() else {}

        self.motion_mode = getattr(args, "motion_mode", "continuous")
        no_motion_noise = getattr(args, "no_motion_noise", False)
        self.world = WorldState(map_config, sensor_config=None if no_motion_noise else sensor_config)

        update_freq = float(sensor_config.get("update_frequency_hz", 10.0))
        self.fixed_dt = 1.0 / update_freq if update_freq > 0 else 0.1
        # Fixed: read telemetry logging rate from config_controllers.yaml (where telemetry: lives)
        log_rate = 0.0 if self.headless else float(ctrl_config.get("telemetry", {}).get("logging_rate_hz", 10.0))
        self.logger = TelemetryLogger(log_dir, rate_hz=log_rate)

        # Pure Topological Pipeline Components
        tbf_config = filter_config.get("topological_bayes_filter", {})
        stf_config = filter_config.get("semantic_temporal_filter", {})
        san_config = filter_config.get("qsr_sanitizer", {})
        inf_config = filter_config.get("relational_inference", {})

        self.enable_sanitizer = (not getattr(args, "no_sanitizer", False)) and bool(san_config.get("enabled", True))
        self.enable_temporal = not getattr(args, "no_temporal", False)
        self.enable_inference = not getattr(args, "no_inference", False)
        self.enable_gating = not getattr(args, "no_gating", False)
        self.use_idf_weighting = (not getattr(args, "no_idf", False)) and bool(tbf_config.get("use_idf_weighting", True))
        self.use_confidences = (not getattr(args, "no_confidences", False)) and bool(stf_config.get("use_confidences", True))
        enforce_ontology = bool(getattr(args, "enforce_ontology", False)) or bool(san_config.get("enforce_ontology", False))
        require_near_trans = bool(inf_config.get("require_near_for_directional", True))
        enable_wake_boost = bool(getattr(args, "enable_wake_boost", False)) or bool(tbf_config.get("enable_wake_boost", False))

        vlm_cfg = sensor_config.get("vlm_simulation", {})
        deadzone_deg = float(vlm_cfg.get("deadzone_deg", 2.5))
        deadzone_dist = float(vlm_cfg.get("deadzone_dist", 0.15))

        self.perception = VLMPerceptionSystem(
            sensor_config,
            preset_override=getattr(args, "vlm_preset", None),
            vlm_rate_hz_override=getattr(args, "vlm_rate_hz", None),
            latency_ms_override=getattr(args, "vlm_latency_ms", None),
            emit_confidences_override=False if not self.use_confidences else None,
        )
        self.gt_reasoner = GroundTruthSpatialReasoner(deadzone_deg=deadzone_deg, deadzone_dist=deadzone_dist)
        self.sanitizer = IntraFrameQSRSanitizer(
            enforce_ontology=enforce_ontology,
            resolve_conflicts=bool(san_config.get("resolve_conflicts", True)),
            break_cycles=bool(san_config.get("break_cycles", True)),
            use_confidences=self.use_confidences,
        )

        pers_frames = getattr(args, "persistence_frames", None)
        pers_secs = getattr(args, "persistence_seconds", None)
        if not self.enable_temporal:
            pers_frames = 0
            conf_thresh = 1
            rel_win = 1
            rel_conf = 1
        else:
            conf_thresh = getattr(args, "confirmation_threshold", None)
            if conf_thresh is None:
                conf_thresh = int(stf_config.get("confirmation_threshold", 2))
            rel_win = getattr(args, "relation_window_size", None)
            if rel_win is None:
                rel_win = int(stf_config.get("relation_window_size", 5))
            rel_conf = int(stf_config.get("relation_confirmation_threshold", 2)) if conf_thresh >= 2 else 1
            if pers_secs is None and pers_frames is None:
                pers_secs = float(stf_config.get("persistence_seconds", 0.65))

        self.semantic_filter = SemanticTemporalFilter(
            persistence_frames=pers_frames,
            persistence_seconds=pers_secs if pers_secs is not None else 0.65,
            confirmation_threshold=conf_thresh,
            relation_confirmation_threshold=rel_conf,
            relation_window_size=rel_win,
            confidence_temperature=float(stf_config.get("confidence_temperature", 1.8)),
            min_confirm_confidence=float(stf_config.get("min_confirm_confidence", 0.56)),
            egomotion_decay_factor=float(stf_config.get("egomotion_decay_factor", 2.8)),
            nominal_dt=self.fixed_dt,
            use_confidences=self.use_confidences,
        )

        self.inference_engine = RelationalInferenceEngine(
            enforce_ontology=enforce_ontology,
            require_near_for_directional=require_near_trans,
            use_confidences=self.use_confidences,
        )
        self.action_model = QualitativeActionModel()
        self.prev_filtered_vlm = None
        # Async VLM frame tracking (prevents re-feeding repeated frames at low VLM Hz)
        self._last_vlm_capture_ts = None
        self._vlm_dt_accum: float = 0.0
        self._vlm_yaw_accum: float = 0.0
        self._last_sanitized_vlm: SemanticState = SemanticState()
        self._last_filtered_vlm: SemanticState = SemanticState()

        is_raw_baseline = (not self.enable_temporal or pers_frames == 0) and (not self.enable_sanitizer) and (not self.enable_gating) and (not self.enable_inference)
        self.bayes_filter = TopologicalBayesFilter(
            new_node_prior=float(tbf_config.get("new_node_prior", 0.10)),
            stay_prob=float(tbf_config.get("stay_prob", 0.60)),
            move_prob=float(tbf_config.get("move_prob", 0.40)),
            enable_gating=self.enable_gating,
            relocalization_mix=float(tbf_config.get("relocalization_mix", 0.03)),
            use_idf_weighting=self.use_idf_weighting,
            enable_wake_boost=enable_wake_boost,
            unexplored_lc_share=float(tbf_config.get("unexplored_lc_share", 0.40)),
        )
        ema_alpha = tbf_config.get("consensus_ema_alpha", 0.20)
        self.tracker = GraphTracker(
            consensus_threshold=0.0 if is_raw_baseline else 0.30,
            consolidate_turns=False,
            consensus_ema_alpha=None if is_raw_baseline else (float(ema_alpha) if ema_alpha is not None else None),
        )
        if "loop_closure_threshold" in tbf_config:
            self.tracker.loop_closure_threshold = float(tbf_config["loop_closure_threshold"])

        self.graphics = GraphicEngine(config_load("config_view.yaml"), sensor_config, headless=args.headless)

        # Shared Autonomous Speed Parity (3.0 m/s, 90.0 deg/s — ADR 010)
        shared_move_speed = float(ctrl_config.get("move_speed", 3.0))
        shared_turn_speed = float(ctrl_config.get("turn_speed", 90.0))

        if args.replay:
            self.controller = ReplayController(args.replay)
        elif args.auto:
            self.controller = TrajectoryController(
                generate_room_coverage(map_config),
                map_config=map_config,
                move_speed=shared_move_speed,
                turn_speed=shared_turn_speed,
            )
        elif getattr(args, "explore", False):
            # 100% Metric-Free & Environment-Agnostic Active Controller (ADR 010: ZERO map_config!)
            self.controller = ActiveExplorationController(
                bayes_filter=self.bayes_filter,
                tracker=self.tracker,
                entropy_threshold=1.2,
                move_speed=shared_move_speed,
                turn_speed=shared_turn_speed,
            )
        else:
            base_ctrl = KeyboardController(ctrl_config)
            self.controller = RecordingKeyboardController(base_ctrl, log_dir, map_file) if args.record else base_ctrl

        # Web Visualizer Bridge (Vis.js Real-Time Server)
        self.visualizer = None
        if not self.headless or getattr(args, "serve", False):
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
                bayes_filter=self.bayes_filter,
            )
            self.visualizer.start()

        self.graphics.initialize_world_graphics(self.world.get_objects())
        self.graphics.taskMgr.add(self.tick, "main_simulation_loop")

    def tick(self, task):
        dt = self.fixed_dt if self.headless else min(self.graphics.taskMgr.globalClock.getDt(), 0.1)
        self.sim_time += dt

        # 1. Obtain control command (ActiveExplorationController receives only local proximity + belief)
        pre_step_state = self.world.get_agent_state()
        ctrl_inputs = PerceptionInput(
            raw_inputs=self.graphics.poll_inputs(),
            agent_state=pre_step_state,
            local_proximity=self.world.get_local_proximity_signal(),
            belief_distribution=self.bayes_filter.belief,
            timestamp=time.time(),
        )
        command = self.controller.get_command(ctrl_inputs, dt, belief=self.bayes_filter.belief)
        is_active_scanning = bool(getattr(self.controller, "is_active_scanning", False))
        executed_action = self.action_model.discretize_command(command, agent_state=pre_step_state)
        multi_axis_actions = self.action_model.discretize_multi_axis(command, agent_state=pre_step_state)
        true_motion, measured_motion = self.world.step_motion(command, dt)
        gt_state = self.world.get_agent_state()

        # 2. Synchronize Panda3D CollisionTraverser BEFORE perception (eliminates Tick-1 blindness & 1-tick frame lag!)
        self.graphics.sync_collision_traverser(gt_state)

        perc_inputs = PerceptionInput(
            agent_state=gt_state,
            world_objects=self.world.get_objects(),
            collision_queue=self.graphics.cHandler,
            dt=dt,
            sim_time=self.sim_time,
            angular_speed_deg_s=abs(true_motion.dyaw) / max(dt, 1e-4),
            timestamp=time.time(),
        )

        # 3. Ground Truth Semantic Baseline (Frustum oracle with 3D occlusion + QSR deadzone cones)
        gt_visible = self.perception.get_frustum_objects(perc_inputs)
        gt_semantic = self.gt_reasoner.compute_relations(gt_visible, perc_inputs)

        # 4. VLM Perception -> IntraFrameQSRSanitizer -> SemanticTemporalFilter -> RelationalInferenceEngine
        raw_vlm = self.perception.scan_environment(perc_inputs)
        self._vlm_dt_accum += dt
        self._vlm_yaw_accum += measured_motion.dyaw

        is_new_vlm_frame = (
            raw_vlm.capture_timestamp is not None
            and raw_vlm.capture_timestamp != self._last_vlm_capture_ts
        )

        if is_new_vlm_frame:
            if self.enable_sanitizer:
                sanitized_vlm = self.sanitizer.sanitize(raw_vlm)
                san_stats = dict(self.sanitizer.last_stats)
            else:
                sanitized_vlm = raw_vlm
                san_stats = {"ontology_drops": 0, "conflict_drops": 0, "cycle_breaks": 0}

            if self.enable_temporal:
                filtered_vlm = self.semantic_filter.update(
                    sanitized_vlm,
                    dt=self._vlm_dt_accum,
                    angular_delta_deg=self._vlm_yaw_accum,
                )
            else:
                filtered_vlm = sanitized_vlm

            self._last_vlm_capture_ts = raw_vlm.capture_timestamp
            self._vlm_dt_accum = 0.0
            self._vlm_yaw_accum = 0.0
            self._last_sanitized_vlm = sanitized_vlm
            self._last_filtered_vlm = filtered_vlm
        else:
            # Repeated frame between async VLM inferences (or waiting for initial latency):
            # hold previous filtered state without re-running hysteresis on duplicate observations.
            sanitized_vlm = self._last_sanitized_vlm
            filtered_vlm = self._last_filtered_vlm
            san_stats = {"ontology_drops": 0, "conflict_drops": 0, "cycle_breaks": 0}

        if self.enable_inference:
            deduced_vlm = self.inference_engine.infer_relations(filtered_vlm)
        else:
            deduced_vlm = filtered_vlm

        # 5. Discrete Bayesian Filter (Tempered Gating + Weighted IDF-Jaccard) & Flat View-Graph Tracker
        if deduced_vlm.visible_objects:
            prev_node_id = self.tracker.current_node_id
            prev_known_count = len(self.tracker.node_states)
            cont_m = measured_motion if self.motion_mode == "continuous" else None
            disc_act_for_gating = executed_action if self.motion_mode == "continuous" else multi_axis_actions

            self.bayes_filter.predict(
                list(self.tracker.edges),
                executed_action=executed_action,
                continuous_motion=cont_m,
                active_scanning=is_active_scanning,
            )
            prob_distribution = self.bayes_filter.update(
                deduced_vlm,
                self.tracker.node_states,
                previous_observation=self.prev_filtered_vlm,
                executed_action=disc_act_for_gating,
                continuous_motion=cont_m,
                active_scanning=is_active_scanning,
            )
            self.prev_filtered_vlm = deduced_vlm

            self.tracker.update_state(prob_distribution, deduced_vlm, action=executed_action, active_scanning=is_active_scanning)
            new_node_id = self.tracker.current_node_id
            if prev_node_id is not None and new_node_id is not None and prev_node_id != new_node_id:
                if len(self.tracker.node_states) > prev_known_count:
                    self.bayes_filter.record_edge_transition(prev_node_id, new_node_id, measured_motion)
                elif prob_distribution.get(new_node_id, 0.0) >= self.tracker.loop_closure_threshold:
                    self.bayes_filter.calibrate_drift(prev_node_id, new_node_id, measured_motion)
                    self.bayes_filter.record_edge_transition(prev_node_id, new_node_id, measured_motion)

            self.bayes_filter.sync_nodes(self.tracker.node_states)
            prob_distribution = dict(self.bayes_filter.belief)
        else:
            prob_distribution = dict(self.bayes_filter.belief)

        # 5.1 Post-Localization Out-of-Sight Node Memory (strictly isolated in recalled_objects)
        if (
            self.enable_inference
            and self.tracker.current_node_id is not None
            and self.tracker.current_node_id in self.tracker.node_states
        ):
            inferred_vlm = self.inference_engine.enrich_with_node_memory(
                deduced_vlm,
                self.tracker.get_consensus_state(self.tracker.current_node_id),
            )
        else:
            inferred_vlm = deduced_vlm

        current_entropy = ActiveExplorationController.compute_shannon_entropy(prob_distribution)
        blocked_total = sum(len(s) for s in self.tracker.blocked_actions.values())

        self.logger.tick({
            "ground_truth": gt_state.to_dict(),
            "action": executed_action,
            "multi_axis_action": list(multi_axis_actions),
            "motion_mode": self.motion_mode,
            "true_motion": true_motion.to_dict(),
            "measured_motion": measured_motion.to_dict(),
            "drift_bias_norm": round(float(np.linalg.norm(self.bayes_filter.estimated_drift_bias)), 5),
            "current_node_id": self.tracker.current_node_id,
            "belief_distribution": prob_distribution,
            "belief_entropy": current_entropy,
            "inconsistencies_detected": float(getattr(self.bayes_filter, "last_inconsistencies", 0.0)),
            "kappa": round(float(getattr(self.bayes_filter, "last_kappa", 1.0)), 4),
            "gated": bool(getattr(self.bayes_filter, "last_inconsistencies", 0.0) > 0 and self.enable_gating),
            "sanitizer_stats": san_stats,
            "num_nodes": len(self.tracker.node_states),
            "num_edges": len(self.tracker.edges),
            "blocked_slots_count": blocked_total,
            "gt_semantic": {
                "visible_objects": sorted(list(gt_semantic.visible_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in gt_semantic.relations]),
            },
            "raw_vlm": {
                "visible_objects": sorted(list(raw_vlm.visible_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in raw_vlm.relations]),
            },
            "sanitized_vlm": {
                "visible_objects": sorted(list(sanitized_vlm.visible_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in sanitized_vlm.relations]),
            },
            "filtered_vlm": {
                "visible_objects": sorted(list(filtered_vlm.visible_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in filtered_vlm.relations]),
            },
            "deduced_vlm": {
                "visible_objects": sorted(list(deduced_vlm.visible_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in deduced_vlm.relations]),
            },
            "inferred_vlm": {
                "visible_objects": sorted(list(inferred_vlm.visible_objects)),
                "recalled_objects": sorted(list(inferred_vlm.recalled_objects)),
                "relations": sorted([f"{r.subject}_{r.relation}_{r.target}" for r in inferred_vlm.relations]),
            },
        })

        # Update Live Web Visualizer Telemetry
        if self.visualizer is not None:
            self.visualizer.update_telemetry(
                current_action=executed_action,
                belief_entropy=current_entropy,
                permanence_objects=sorted(list(filtered_vlm.visible_objects)),
                kappa=float(getattr(self.bayes_filter, "last_kappa", 1.0)),
                blocked_slots=blocked_total,
            )

        # 3D Visual Layer
        visible_render_dict = {}
        if not self.headless:
            world_objs = self.world.get_objects()
            for obj_id in filtered_vlm.visible_objects:
                if obj_id in world_objs:
                    visible_render_dict[obj_id] = {
                        "center": world_objs[obj_id]["center"],
                        "extensions": world_objs[obj_id]["extensions"],
                    }

        self.graphics.update_render(gt_state, visible_render_dict)

        # Progress Bar & Auto-Exit Logic
        if self.headless and not self.simulation_done:
            current = 0
            total = 1
            is_auto = False

            max_ticks = getattr(self.args, "max_ticks", None)
            self.tick_counter += 1

            if max_ticks is not None:
                current = self.tick_counter
                total = max_ticks
                is_auto = True
            elif hasattr(self.controller, "current_wp_idx") and hasattr(self.controller, "waypoints"):
                current = self.controller.current_wp_idx
                total = len(self.controller.waypoints)
                is_auto = True
            elif hasattr(self.controller, "frame") and hasattr(self.controller, "history"):
                current = self.controller.frame
                total = len(self.controller.history)
                is_auto = True

            if is_auto:
                progress = current / float(total) if total > 0 else 1.0
                bar_len = 40
                filled = int(round(bar_len * progress))
                bar = "=" * filled + "-" * (bar_len - filled)
                sys.stdout.write(f"\r[INFO] Headless Simulation: [{bar}] {progress*100:.1f}% ({current}/{total}) Action: {executed_action} H: {current_entropy:.3f} bit")
                sys.stdout.flush()

                if current >= total:
                    sys.stdout.write("\n[INFO] Simulation goal reached. Exiting gracefully.\n")
                    self.simulation_done = True
                    self.graphics.taskMgr.stop()
                    return Task.done

        return Task.cont

    def run(self):
        try:
            self.graphics.run()
        finally:
            if hasattr(self.controller, "save"):
                self.controller.save()
            try:
                graph_path = self.log_dir / "final_graph.json"
                with open(graph_path, "w") as gf:
                    json.dump(self.tracker.get_graph_data(), gf, indent=2)
            except Exception:
                pass
            if hasattr(self.logger, "file"):
                self.logger.file.close()


def run_simulation(custom_args=None):
    args, map_f, log_d = parse_arguments_and_setup(custom_args)
    SimulationCoordinator(args, map_f, log_d).run()


if __name__ == "__main__":
    run_simulation()
