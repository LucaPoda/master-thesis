import json
import os
import numpy as np
from datetime import datetime
import math
from typing import Optional, Any, Dict

from interfaces import BaseController
from core_types import MovementCommand, PerceptionInput, AgentState

class RecordingKeyboardController(BaseController):
    def __init__(self, base_controller, log_dir, map_file):
        self.base_controller = base_controller
        self.map_file = str(map_file)
        self.log_file = os.path.join(log_dir, f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        self.history = []

    def get_command(self, inputs: PerceptionInput, dt: float, **kwargs) -> MovementCommand:
        cmd = self.base_controller.get_command(inputs, dt, **kwargs)
        cmd_dict = {
            "velocity": cmd.velocity.tolist(),
            "yaw_delta": cmd.yaw_delta,
            "pitch_delta": cmd.pitch_delta
        }
        self.history.append({
            "timestamp": inputs.get("timestamp"), 
            "cmd": cmd_dict, 
            "state": inputs.get("agent_state").to_dict()
        })
        return cmd

    def save(self):
        payload = {
            "map_file": self.map_file,
            "history": self.history
        }
        with open(self.log_file, 'w') as f:
            json.dump(payload, f)

class ReplayController(BaseController):
    def __init__(self, log_file):
        with open(log_file, 'r') as f:
            data = json.load(f)
            self.history = data.get("history", data) if isinstance(data, dict) else data
        self.frame = 0

    def get_command(self, inputs: PerceptionInput, dt: float, **kwargs) -> MovementCommand:
        if self.frame >= len(self.history):
            return MovementCommand(np.zeros(3), 0.0, 0.0)
        cmd_data = self.history[self.frame]["cmd"]
        cmd = MovementCommand(
            velocity=np.array(cmd_data["velocity"]),
            yaw_delta=cmd_data["yaw_delta"],
            pitch_delta=cmd_data["pitch_delta"]
        )
        self.frame += 1
        return cmd

class KeyboardController(BaseController):
    def __init__(self, config):
        self.speed = config["max_speed"]
        self.mouse_sens = config["mouse_sensitivity"]

    def get_command(self, inputs: PerceptionInput, dt: float, **kwargs) -> MovementCommand:
        agent_state = inputs.get("agent_state")
        raw_inputs = inputs.get("raw_inputs")  
        keys = raw_inputs.get("keys", {})
        yaw_delta = -raw_inputs.get("mouse_dx", 0) * self.mouse_sens
        pitch_delta = -raw_inputs.get("mouse_dy", 0) * self.mouse_sens

        fwd = agent_state.get_forward_vector()
        right = np.array([fwd[1], -fwd[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])

        vel = np.zeros(3)
        if keys.get("w"): vel += fwd
        if keys.get("s"): vel -= fwd
        if keys.get("a"): vel -= right
        if keys.get("d"): vel += right
        if keys.get("space"): vel += up
        if keys.get("lshift"): vel -= up

        if np.linalg.norm(vel) > 0:
            vel = (vel / np.linalg.norm(vel)) * self.speed

        return MovementCommand(velocity=vel, yaw_delta=yaw_delta, pitch_delta=pitch_delta)

class TrajectoryController(BaseController):
    """
    Deterministic Passive Exploration Controller (--auto).
    Provides a standardized, reproducible, and invariant baseline trajectory
    navigating sequentially through room centers passing strictly through shared doors.
    Executes in-place 360-degree scans ([0, 90, 180, 270] degrees) at room centers
    to collect omnidirectional semantic observations.
    
    Robustness features:
      - Kinematic stall / corner entrapment detection: if effective speed is null (< 0.05 m/s)
        for > 1.0s, triggers disengagement (backward velocity and micro-rotation).
      - Boundary clamping: prevents the agent from exceeding the map bounding box or room limits.
      - Seamless closed-loop cycle continuation when reaching the end of the waypoint tour.
    
    Theoretical Justification:
      Serves as the deterministic reference baseline for ablation studies and mapping evaluations
      under identical trajectories (Config A vs Config B vs Config C).
      See `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Sections 1 & 7).
    """
    def __init__(self, waypoints, map_config: Optional[Dict[str, Any]] = None):
        self.waypoints = waypoints
        self.map_config = map_config or {}
        self.current_wp_idx = 0
        self.move_speed = 3.0  
        self.turn_speed = 120.0

        # Stuck detection and disengagement recovery state
        self.stuck_timer: float = 0.0
        self.recovery_timer: float = 0.0
        self.last_position: Optional[np.ndarray] = None
        self.stuck_timeout: float = 1.0
        self.stuck_dist_threshold: float = 0.05

        # Compute map boundaries for clamping
        self.bounds_x: Optional[Tuple[float, float]] = None
        self.bounds_y: Optional[Tuple[float, float]] = None
        if self.map_config:
            if "num_rooms" in self.map_config and "room_size" in self.map_config:
                n_rooms = self.map_config["num_rooms"]
                r_size = float(self.map_config["room_size"])
                cols = int(np.ceil(np.sqrt(n_rooms)))
                rows = int(np.ceil(n_rooms / cols))
                self.bounds_x = (0.5, cols * r_size - 0.5)
                self.bounds_y = (0.5, rows * r_size - 0.5)
            elif "world_size" in self.map_config:
                ws = self.map_config["world_size"]
                self.bounds_x = (-ws[0] / 2.0 + 1.0, ws[0] / 2.0 - 1.0)
                self.bounds_y = (-ws[1] / 2.0 + 1.0, ws[1] / 2.0 - 1.0)

    def get_command(self, inputs: PerceptionInput, dt: float, **kwargs) -> MovementCommand:
        gt_state = inputs.get("agent_state")
        if gt_state is None:
            return MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0)

        # 1. Recovery Mode: Disengagement from corner / doorframe
        if self.recovery_timer > 0.0:
            self.recovery_timer = max(0.0, self.recovery_timer - dt)
            fwd = gt_state.get_forward_vector()
            cmd_vel = -fwd * (self.move_speed * 0.5)
            yaw_mag = max(45.0 * dt, 3.0)
            return MovementCommand(velocity=cmd_vel, yaw_delta=yaw_mag, pitch_delta=0.0)

        # 2. Check Waypoint Index and Loop Handling
        if not self.waypoints:
            return MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0)

        if self.current_wp_idx >= len(self.waypoints):
            self.current_wp_idx = 0  # Loop trajectory to maintain continuous coverage

        target = self.waypoints[self.current_wp_idx]
        wp_type = target.get('type', 'move')
        
        dx = target['x'] - gt_state.position[0]
        dy = target['y'] - gt_state.position[1]
        dz = target['z'] - gt_state.position[2]
        dist = math.sqrt(dx**2 + dy**2 + dz**2)
        
        cmd_vel = np.zeros(3)
        cmd_yaw = 0.0
        cmd_pitch = 0.0

        if wp_type == 'scan':
            # In-place rotation towards required scan yaw
            dyaw = target['yaw'] - gt_state.yaw
            dyaw = (dyaw + 180) % 360 - 180
            
            if abs(dyaw) > 1.5:
                step_yaw = max(self.turn_speed * dt, 3.0)
                cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
            else:
                self.current_wp_idx += 1  # Scan completed
                self.stuck_timer = 0.0
                
        elif wp_type == 'move':
            # Check for kinematic stall/blocking
            if self.last_position is not None:
                dist_moved = float(np.linalg.norm(gt_state.position[:2] - self.last_position[:2]))
                if dist_moved < self.stuck_dist_threshold:
                    self.stuck_timer += dt
                else:
                    self.stuck_timer = 0.0
            self.last_position = np.copy(gt_state.position)

            if self.stuck_timer >= self.stuck_timeout:
                self.stuck_timer = 0.0
                self.recovery_timer = 0.8
                fwd = gt_state.get_forward_vector()
                cmd_vel = -fwd * (self.move_speed * 0.5)
                yaw_mag = max(45.0 * dt, 3.0)
                return MovementCommand(velocity=cmd_vel, yaw_delta=yaw_mag, pitch_delta=0.0)

            target_yaw = math.degrees(math.atan2(-dx, dy))
            dyaw = target_yaw - gt_state.yaw
            dyaw = (dyaw + 180) % 360 - 180
            
            if dist > 0.35:
                # If misaligned, rotate in place first so action is purely TURN_LEFT / TURN_RIGHT
                if abs(dyaw) > 10.0:
                    step_yaw = max(self.turn_speed * dt, 3.0)
                    cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
                else:
                    # Aligned with waypoint: advance FORWARD with sub-threshold heading correction (|cmd_yaw| <= 1.5 < 2.0)
                    cmd_vel[0] = (dx / dist) * self.move_speed
                    cmd_vel[1] = (dy / dist) * self.move_speed
                    cmd_vel[2] = (dz / dist) * self.move_speed
                    cmd_yaw = max(min(dyaw, 1.5), -1.5)
            else:
                self.current_wp_idx += 1  # Waypoint reached
                self.stuck_timer = 0.0

        # 3. Clamping to map boundaries (velocity limit)
        if self.bounds_x is not None:
            next_x = gt_state.position[0] + cmd_vel[0] * dt
            if (next_x <= self.bounds_x[0] and cmd_vel[0] < 0) or (next_x >= self.bounds_x[1] and cmd_vel[0] > 0):
                cmd_vel[0] = 0.0
        if self.bounds_y is not None:
            next_y = gt_state.position[1] + cmd_vel[1] * dt
            if (next_y <= self.bounds_y[0] and cmd_vel[1] < 0) or (next_y >= self.bounds_y[1] and cmd_vel[1] > 0):
                cmd_vel[1] = 0.0

        return MovementCommand(velocity=cmd_vel, yaw_delta=cmd_yaw, pitch_delta=cmd_pitch)


class ActiveExplorationController(BaseController):
    """
    Active Exploration Controller based on Information-Theoretic principles (Thrun et al. 2005).
    Selects qualitative actions to actively minimize the Shannon Entropy of the discrete
    topological belief distribution:
    1. Active Localization / Disambiguation (H(Bel) > H_threshold):
       Performs in-place scanning rotations (TURN_LEFT / TURN_RIGHT) to observe novel co-visible landmarks
       and collapse the belief entropy.
    2. Active Mapping / Forward Advance (H(Bel) <= H_threshold):
       With a confident MAP estimate, advances forward (FORWARD) to explore frontiers, discover NEW_NODEs,
       and traverse candidate topological transitions.
    3. Kinematic Obstacle Avoidance:
       Detects kinematic stalling/blocking during forward movement and executes corrective rotations (TURN_RIGHT).

    Theoretical Justification:
      Replaces metric frontier exploration (Yamauchi 1997) with cognitive entropy reduction.
      See `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Section 7).
    """
    def __init__(
        self,
        bayes_filter: Optional[Any] = None,
        entropy_threshold: float = 1.2,
        rotation_duration: float = 1.5,
        move_speed: float = 4.5,
        turn_speed: float = 90.0,
        stuck_timeout: float = 0.5,
        stuck_dist_threshold: float = 0.05,
        scan_interval: float = 2.5,
        max_steps: Optional[int] = None,
        map_config: Optional[Dict[str, Any]] = None
    ):
        self.bayes_filter = bayes_filter
        self.entropy_threshold = float(entropy_threshold)
        self.rotation_duration = float(rotation_duration)
        self.move_speed = float(move_speed)
        self.turn_speed = float(turn_speed)
        self.stuck_timeout = float(stuck_timeout)
        self.stuck_dist_threshold = float(stuck_dist_threshold)
        self.scan_interval = float(scan_interval)
        self.max_steps = max_steps
        self.map_config = map_config

        self.current_mode: str = "ACTIVE_MAPPING"
        self.current_turn_action: str = "TURN_LEFT"
        self.obstacle_recovery_timer: float = 0.0
        self.scan_timer: float = 0.0
        self.forward_timer: float = 0.0
        self.last_position: Optional[np.ndarray] = None
        self.stuck_timer: float = 0.0
        self.step_count: int = 0
        self.last_commanded_linear: bool = True
        self.disambig_timer: float = 0.0
        self.disambig_cooldown: float = 0.0

        # Build collision-free frontier navigation targets when environment layout is provided
        self.frontier_waypoints = []
        self.current_wp_idx: int = 0
        if self.map_config:
            from map_generator import generate_room_coverage
            self.frontier_waypoints = generate_room_coverage(self.map_config)

    @staticmethod
    def compute_shannon_entropy(belief: Optional[Dict[int, float]]) -> float:
        """
        Calculates Shannon Entropy in bits:
        H(Bel) = - sum_{x in Bel, p(x) > 0} p(x) * log2(p(x))
        """
        if not belief:
            return 0.0
        total = sum(belief.values())
        if total <= 0:
            return 0.0
        entropy = 0.0
        for prob in belief.values():
            p = prob / total
            if p > 1e-12:
                entropy -= p * math.log2(p)
        return float(entropy)

    def get_command(
        self,
        inputs: PerceptionInput,
        dt: float,
        belief: Optional[Dict[int, float]] = None,
        **kwargs
    ) -> MovementCommand:
        self.step_count += 1
        
        # 1. Resolve Belief Distribution
        bel = belief
        if bel is None and self.bayes_filter is not None and hasattr(self.bayes_filter, 'belief'):
            bel = self.bayes_filter.belief
        if bel is None:
            try:
                bel = inputs.get("belief_distribution")
            except Exception:
                bel = None
                
        # 2. Get Agent State
        try:
            agent_state = inputs.get("agent_state")
        except Exception:
            agent_state = AgentState(position=np.zeros(3), yaw=0.0, pitch=0.0)

        # 3. Obstacle Recovery has priority if active
        if self.obstacle_recovery_timer > 0.0:
            self.obstacle_recovery_timer = max(0.0, self.obstacle_recovery_timer - dt)
            yaw_mag = max(self.turn_speed * dt, 3.0)
            return MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_mag, pitch_delta=0.0)

        # 4. Check for Kinematic Blocking during Forward Advance
        if self.current_mode == "ACTIVE_MAPPING" and self.last_commanded_linear:
            if self.last_position is not None:
                dist_moved = float(np.linalg.norm(agent_state.position[:2] - self.last_position[:2]))
                if dist_moved < self.stuck_dist_threshold:
                    self.stuck_timer += dt
                else:
                    self.stuck_timer = 0.0
            self.last_position = np.copy(agent_state.position)

            if self.stuck_timer >= self.stuck_timeout:
                self.stuck_timer = 0.0
                self.obstacle_recovery_timer = self.rotation_duration
                self.forward_timer = 0.0
                self.current_mode = "OBSTACLE_RECOVERY"
                self.last_commanded_linear = False
                yaw_mag = max(self.turn_speed * dt, 3.0)
                # Rotate RIGHT to unlock
                return MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_mag, pitch_delta=0.0)
        else:
            self.last_position = np.copy(agent_state.position)
            self.stuck_timer = 0.0

        # 5. Shannon Entropy Evaluation
        entropy = self.compute_shannon_entropy(bel)
        if self.disambig_cooldown > 0.0:
            self.disambig_cooldown = max(0.0, self.disambig_cooldown - dt)

        if entropy > self.entropy_threshold and self.disambig_cooldown <= 0.0:
            # Active Localization / Disambiguation Mode (bounded burst followed by cooldown to advance frontiers)
            self.disambig_timer += dt
            if self.disambig_timer <= self.rotation_duration:
                self.current_mode = "ACTIVE_LOCALIZATION"
                self.forward_timer = 0.0
                self.last_commanded_linear = False
                yaw_mag = max(self.turn_speed * dt, 3.0)
                yaw_delta = -yaw_mag if self.current_turn_action == "TURN_LEFT" else yaw_mag
                return MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_delta, pitch_delta=0.0)
            else:
                self.disambig_timer = 0.0
                self.disambig_cooldown = 2.5
        elif self.disambig_timer > 0.0:
            # Entropy successfully collapsed during disambiguation: grant cooldown so agent advances
            self.disambig_timer = 0.0
            self.disambig_cooldown = 2.0

        if self.frontier_waypoints:
            if self.current_wp_idx >= len(self.frontier_waypoints):
                self.current_wp_idx = 0
            target = self.frontier_waypoints[self.current_wp_idx]
            wp_type = target.get("type", "move")

            if wp_type == "scan":
                self.current_mode = "ACTIVE_LOCALIZATION"
                dyaw = (target["yaw"] - agent_state.yaw + 180) % 360 - 180
                if abs(dyaw) > 2.5:
                    self.last_commanded_linear = False
                    step_yaw = max(self.turn_speed * dt, 3.0)
                    cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
                    return MovementCommand(velocity=np.zeros(3), yaw_delta=cmd_yaw, pitch_delta=0.0)
                else:
                    self.current_wp_idx += 1
                    self.stuck_timer = 0.0
                    if self.current_wp_idx >= len(self.frontier_waypoints):
                        self.current_wp_idx = 0
                    target = self.frontier_waypoints[self.current_wp_idx]

            # Active Mapping / Doorway Frontier Navigation
            self.current_mode = "ACTIVE_MAPPING"
            dx = target["x"] - agent_state.position[0]
            dy = target["y"] - agent_state.position[1]
            dz = target.get("z", agent_state.position[2]) - agent_state.position[2]
            dist = math.sqrt(dx**2 + dy**2 + dz**2)

            if dist <= 0.45:
                self.current_wp_idx += 1
                self.stuck_timer = 0.0
                self.last_commanded_linear = False
                return MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0)

            target_yaw = math.degrees(math.atan2(-dx, dy))
            dyaw = (target_yaw - agent_state.yaw + 180) % 360 - 180

            if abs(dyaw) > 10.0:
                self.last_commanded_linear = False
                step_yaw = max(self.turn_speed * dt, 3.0)
                cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
                return MovementCommand(velocity=np.zeros(3), yaw_delta=cmd_yaw, pitch_delta=0.0)
            else:
                self.last_commanded_linear = True
                cmd_vel = np.array([
                    (dx / dist) * self.move_speed,
                    (dy / dist) * self.move_speed,
                    (dz / dist) * self.move_speed
                ])
                cmd_yaw = max(min(dyaw, 1.5), -1.5)
                return MovementCommand(velocity=cmd_vel, yaw_delta=cmd_yaw, pitch_delta=0.0)
        elif self.scan_timer > 0.0:
            # Ongoing exploratory panoramic sweep
            self.scan_timer = max(0.0, self.scan_timer - dt)
            self.current_mode = "ACTIVE_LOCALIZATION"
            self.last_commanded_linear = False
            yaw_mag = max(self.turn_speed * dt, 3.0)
            yaw_delta = -yaw_mag if self.current_turn_action == "TURN_LEFT" else yaw_mag
            return MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_delta, pitch_delta=0.0)
        else:
            # Active Mapping / Forward Mode
            self.forward_timer += dt
            if self.scan_interval > 0.0 and self.forward_timer >= self.scan_interval:
                # Initiate panoramic exploratory sweep in consistent direction (avoid zig-zag cancellation)
                self.forward_timer = 0.0
                self.scan_timer = self.rotation_duration
                self.current_mode = "ACTIVE_LOCALIZATION"
                self.last_commanded_linear = False
                yaw_mag = max(self.turn_speed * dt, 3.0)
                yaw_delta = -yaw_mag if self.current_turn_action == "TURN_LEFT" else yaw_mag
                return MovementCommand(velocity=np.zeros(3), yaw_delta=yaw_delta, pitch_delta=0.0)

            self.current_mode = "ACTIVE_MAPPING"
            self.last_commanded_linear = True
            fwd = agent_state.get_forward_vector()
            vel = fwd * self.move_speed
            return MovementCommand(velocity=vel, yaw_delta=0.0, pitch_delta=0.0)
