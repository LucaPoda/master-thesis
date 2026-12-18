import json
import os
import math
from datetime import datetime
from typing import Optional, Any, Dict, Tuple
import numpy as np

from interfaces import BaseController
from core_types import MovementCommand, PerceptionInput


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
            "pitch_delta": cmd.pitch_delta,
            "body_frame": getattr(cmd, "body_frame", False),
        }
        self.history.append({
            "timestamp": inputs.get("timestamp"),
            "cmd": cmd_dict,
            "state": inputs.get("agent_state").to_dict(),
        })
        return cmd

    def save(self):
        payload = {"map_file": self.map_file, "history": self.history}
        with open(self.log_file, "w") as f:
            json.dump(payload, f)


class ReplayController(BaseController):
    def __init__(self, log_file):
        with open(log_file, "r") as f:
            data = json.load(f)
            self.history = data.get("history", data) if isinstance(data, dict) else data
        self.frame = 0

    def get_command(self, inputs: PerceptionInput, dt: float, **kwargs) -> MovementCommand:
        if self.frame >= len(self.history):
            return MovementCommand(np.zeros(3), 0.0, 0.0)
        cmd_data = self.history[self.frame]["cmd"]
        cmd = MovementCommand(
            velocity=np.array(cmd_data["velocity"], dtype=float),
            yaw_delta=float(cmd_data["yaw_delta"]),
            pitch_delta=float(cmd_data["pitch_delta"]),
            body_frame=bool(cmd_data.get("body_frame", False)),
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
        # Panda3D Z-up: mouse_dx > 0 (right) -> yaw_delta < 0 (CW / TURN_RIGHT)
        yaw_delta = -raw_inputs.get("mouse_dx", 0) * self.mouse_sens
        pitch_delta = -raw_inputs.get("mouse_dy", 0) * self.mouse_sens

        fwd = agent_state.get_forward_vector()
        right = np.array([fwd[1], -fwd[0], 0.0], dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float)

        vel = np.zeros(3)
        if keys.get("w"):
            vel += fwd
        if keys.get("s"):
            vel -= fwd
        if keys.get("a"):
            vel -= right
        if keys.get("d"):
            vel += right
        if keys.get("space"):
            vel += up
        if keys.get("lshift"):
            vel -= up

        if np.linalg.norm(vel) > 0:
            vel = (vel / np.linalg.norm(vel)) * self.speed

        return MovementCommand(velocity=vel, yaw_delta=yaw_delta, pitch_delta=pitch_delta)


class TrajectoryController(BaseController):
    """
    Deterministic Passive Exploration Benchmark Rail (--auto, ADR 010).
    Provides an invariant, reproducible trajectory at move_speed=3.0 m/s for ceteris paribus
    perception/SLAM ablations (Configs A, B1, B2, B3).
    """

    def __init__(
        self,
        waypoints,
        map_config: Optional[Dict[str, Any]] = None,
        move_speed: float = 3.0,
        turn_speed: float = 90.0,
    ):
        self.waypoints = waypoints
        self.map_config = map_config or {}
        self.current_wp_idx = 0
        self.move_speed = float(move_speed)
        self.turn_speed = float(turn_speed)

        self.stuck_timer: float = 0.0
        self.recovery_timer: float = 0.0
        self.last_position: Optional[np.ndarray] = None
        self.stuck_timeout: float = 1.0
        self.stuck_dist_threshold: float = 0.05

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

        if self.recovery_timer > 0.0:
            self.recovery_timer = max(0.0, self.recovery_timer - dt)
            fwd = gt_state.get_forward_vector()
            cmd_vel = -fwd * (self.move_speed * 0.5)
            yaw_mag = max(45.0 * dt, 3.0)
            # Negative yaw_delta = TURN_RIGHT (CW)
            return MovementCommand(velocity=cmd_vel, yaw_delta=-yaw_mag, pitch_delta=0.0)

        if not self.waypoints:
            return MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0)

        if self.current_wp_idx >= len(self.waypoints):
            self.current_wp_idx = 0

        target = self.waypoints[self.current_wp_idx]
        wp_type = target.get("type", "move")

        dx = target["x"] - gt_state.position[0]
        dy = target["y"] - gt_state.position[1]
        dz = target["z"] - gt_state.position[2]
        dist = math.sqrt(dx**2 + dy**2 + dz**2)

        cmd_vel = np.zeros(3)
        cmd_yaw = 0.0
        cmd_pitch = 0.0

        if wp_type == "scan":
            dyaw = target["yaw"] - gt_state.yaw
            dyaw = (dyaw + 180) % 360 - 180
            if abs(dyaw) > 1.5:
                step_yaw = max(self.turn_speed * dt, 3.0)
                cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
            else:
                self.current_wp_idx += 1
                self.stuck_timer = 0.0

        elif wp_type == "move":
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
                return MovementCommand(velocity=cmd_vel, yaw_delta=-yaw_mag, pitch_delta=0.0)

            target_yaw = math.degrees(math.atan2(-dx, dy))
            dyaw = target_yaw - gt_state.yaw
            dyaw = (dyaw + 180) % 360 - 180

            if dist > 0.35:
                if abs(dyaw) > 10.0:
                    step_yaw = max(self.turn_speed * dt, 3.0)
                    cmd_yaw = max(min(dyaw, step_yaw), -step_yaw)
                else:
                    cmd_vel[0] = (dx / dist) * self.move_speed
                    cmd_vel[1] = (dy / dist) * self.move_speed
                    cmd_vel[2] = (dz / dist) * self.move_speed
                    cmd_yaw = max(min(dyaw, 1.5), -1.5)
            else:
                self.current_wp_idx += 1
                self.stuck_timer = 0.0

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
    100% Metric-Free, Environment-Agnostic Active Exploration Controller (--explore, ADR 010).

    Strict Isolation Guarantees:
      - ZERO access to map_config, global Cartesian coordinates (agent_state.position/yaw),
        doorways, or precomputed trajectories.
      - Emits purely body-frame MovementCommands (body_frame=True) at speed parity (3.0 m/s).

    Dual-Mode Policy with Schmitt-Trigger Hysteresis & Visit-Count Novelty:
      1. High Uncertainty (Schmitt Trigger: enter at H > 1.35 bit, exit at H < 1.00 bit, min cooldown):
         Active Localization via bounded in-place scanning rotations to collapse entropy without
         micro-oscillation around a single threshold.
      2. Low Uncertainty:
         Topological Action-Frontier Expansion with Visit-Count Penalty & Target Novelty Bonus
         (Dudek et al., IEEE T-RA 1991; Kuipers, AIJ 2000; Thrun 1992) + Local Bouncer reflex:
         - Queries GraphTracker frontier scores penalizing over-visited corridor transitions so
           the robot escapes local loops and pushes into unvisited room branches.
         - Uses purely local proximity/bumper signals to mark (N_curr, FORWARD) as BLOCKED and
           deflect cleanly toward open directions.
    """

    def __init__(
        self,
        bayes_filter: Optional[Any] = None,
        tracker: Optional[Any] = None,
        entropy_threshold: float = 1.2,
        entropy_high_threshold: Optional[float] = None,
        entropy_low_threshold: Optional[float] = None,
        min_scan_cooldown: float = 3.0,
        rotation_duration: float = 0.80,
        move_speed: float = 3.0,
        turn_speed: float = 90.0,
        frontier_turn_duration: float = 0.65,
        frontier_forward_duration: float = 1.4,
    ):
        self.bayes_filter = bayes_filter
        self.tracker = tracker
        self.entropy_threshold = float(entropy_threshold)
        if entropy_high_threshold is not None:
            self.entropy_high_threshold = float(entropy_high_threshold)
        else:
            self.entropy_high_threshold = 1.35 if abs(self.entropy_threshold - 1.2) < 1e-6 else (self.entropy_threshold + 0.15)
        if entropy_low_threshold is not None:
            self.entropy_low_threshold = float(entropy_low_threshold)
        else:
            self.entropy_low_threshold = 1.00 if abs(self.entropy_threshold - 1.2) < 1e-6 else max(0.2, self.entropy_threshold - 0.20)

        self.min_scan_cooldown = float(min_scan_cooldown)
        self.rotation_duration = float(rotation_duration)
        self.move_speed = float(move_speed)
        self.turn_speed = float(turn_speed)
        self.frontier_turn_duration = float(frontier_turn_duration)
        self.frontier_forward_duration = float(frontier_forward_duration)

        self.current_mode: str = "ACTIVE_MAPPING"
        self.current_turn_action: str = "TURN_LEFT"
        self.recovery_turn_action: str = "TURN_RIGHT"
        self.obstacle_recovery_timer: float = 0.0
        self.disambig_timer: float = 0.0
        self.disambig_cooldown: float = 0.0
        self._is_scanning: bool = False

        # Active action commitment & local anti-ping-pong tracking
        self._committed_action: Optional[str] = None
        self._commit_timer: float = 0.0
        self._last_frontier_turn: Optional[str] = None
        self._local_action_visits: Dict[Tuple[Optional[int], str], int] = {}
        self._bounce_count: int = 0
        self._consecutive_bumps: int = 0
        self._backup_timer: float = 0.0
        self._turned_since_block: bool = False
        self.step_count: int = 0

    @property
    def is_active_scanning(self) -> bool:
        """True when executing an explicit Entropy-Triggered Turn Scan in place."""
        return bool(self._is_scanning or self.current_mode == "ACTIVE_LOCALIZATION")

    @staticmethod
    def compute_shannon_entropy(belief: Optional[Dict[int, float]]) -> float:
        """Calculates Shannon Entropy in bits: H(Bel) = -sum p * log2(p)."""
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

    def _make_action_command(self, action_name: str, dt: float) -> MovementCommand:
        """Converts symbolic action to a purely body-frame MovementCommand (zero global coordinates)."""
        yaw_mag = max(self.turn_speed * dt, 3.0)
        if action_name == "TURN_LEFT":
            # Panda3D Z-up: +yaw = CCW = TURN_LEFT
            return MovementCommand(velocity=np.zeros(3), yaw_delta=+yaw_mag, pitch_delta=0.0, body_frame=True)
        if action_name == "TURN_RIGHT":
            # Panda3D Z-up: -yaw = CW = TURN_RIGHT
            return MovementCommand(velocity=np.zeros(3), yaw_delta=-yaw_mag, pitch_delta=0.0, body_frame=True)
        if action_name == "BACKWARD":
            return MovementCommand(velocity=np.array([0.0, -self.move_speed * 0.5, 0.0]), yaw_delta=0.0, pitch_delta=0.0, body_frame=True)
        if action_name == "STAY":
            return MovementCommand(velocity=np.zeros(3), yaw_delta=0.0, pitch_delta=0.0, body_frame=True)
        # Default: FORWARD along body +Y
        return MovementCommand(velocity=np.array([0.0, self.move_speed, 0.0]), yaw_delta=0.0, pitch_delta=0.0, body_frame=True)

    def get_command(
        self,
        inputs: PerceptionInput,
        dt: float,
        belief: Optional[Dict[int, float]] = None,
        **kwargs,
    ) -> MovementCommand:
        self.step_count += 1

        # 1. Resolve Discrete Belief Distribution (NO agent_state / position / yaw read!)
        bel = belief
        if bel is None and self.bayes_filter is not None and hasattr(self.bayes_filter, "belief"):
            bel = self.bayes_filter.belief
        if bel is None and inputs.has("belief_distribution"):
            bel = inputs.get("belief_distribution")

        # 2. Read Purely Local Proximity / Bumper Signal (if provided by simulator/hardware)
        prox = inputs.get("local_proximity") if inputs.has("local_proximity") else {}
        bumper_hit = bool(prox.get("bumper_hit", False))
        front_blocked = bool(prox.get("front_blocked", False))
        left_blocked = bool(prox.get("left_blocked", False))
        right_blocked = bool(prox.get("right_blocked", False))

        curr_node = self.tracker.current_node_id if (self.tracker is not None and hasattr(self.tracker, "current_node_id")) else None

        # 3. Ongoing Local Bouncer Obstacle Recovery (optional short BACKWARD pull-back + consistent turn sweep)
        if self._backup_timer > 0.0:
            self._backup_timer = max(0.0, self._backup_timer - dt)
            self.current_mode = "OBSTACLE_RECOVERY"
            return self._make_action_command("BACKWARD", dt)

        if self.obstacle_recovery_timer > 0.0:
            self.obstacle_recovery_timer = max(0.0, self.obstacle_recovery_timer - dt)
            self.current_mode = "OBSTACLE_RECOVERY"
            self._turned_since_block = True
            return self._make_action_command(self.recovery_turn_action, dt)

        # 4. Trigger Local Bouncer & Mark Terminal BLOCKED Slot on Physical Obstacle
        if bumper_hit or (front_blocked and self._committed_action in (None, "FORWARD")):
            if self.tracker is not None and curr_node is not None and hasattr(self.tracker, "mark_action_blocked"):
                self.tracker.mark_action_blocked(curr_node, "FORWARD")
            self._is_scanning = False
            self.disambig_timer = 0.0
            self._committed_action = None
            self._commit_timer = 0.0
            self._turned_since_block = False
            self._bounce_count += 1
            self._consecutive_bumps += 1

            # Choose turn direction on fresh impact, but HOLD consistent direction if still blocked
            # so the robot completes a full compass sweep out of corners instead of ping-ponging inside walls!
            if self._consecutive_bumps == 1:
                if left_blocked and not right_blocked:
                    self.recovery_turn_action = "TURN_RIGHT"
                elif right_blocked and not left_blocked:
                    self.recovery_turn_action = "TURN_LEFT"
                else:
                    self.recovery_turn_action = "TURN_RIGHT" if (self._bounce_count % 2 == 1) else "TURN_LEFT"

            self.obstacle_recovery_timer = 1.15
            self.current_mode = "OBSTACLE_RECOVERY"
            if bumper_hit and self._consecutive_bumps >= 2:
                # Wedge escape: back off ~0.6m before completing the committed turn
                self._backup_timer = 0.40
                return self._make_action_command("BACKWARD", dt)
            return self._make_action_command(self.recovery_turn_action, dt)

        if not front_blocked and not bumper_hit:
            self._consecutive_bumps = 0

        # If we just rotated out of a wall/obstacle and path ahead is clear, advance physically
        # to exit the corner before re-entering in-place entropy scans!
        if self._turned_since_block and not front_blocked and not self._is_scanning:
            self._turned_since_block = False
            self._committed_action = "FORWARD"
            self._commit_timer = min(0.8, self.frontier_forward_duration)
            self.current_mode = "ACTIVE_MAPPING"
            return self._make_action_command("FORWARD", dt)

        # 5. Schmitt-Trigger Shannon Entropy Active Localization (enter > H_high, exit < H_low or timeout)
        entropy = self.compute_shannon_entropy(bel)
        if self.disambig_cooldown > 0.0:
            self.disambig_cooldown = max(0.0, self.disambig_cooldown - dt)

        if not self._is_scanning:
            if entropy > self.entropy_high_threshold and self.disambig_cooldown <= 0.0:
                self._is_scanning = True
                self.disambig_timer = 0.0

        if self._is_scanning:
            self.disambig_timer += dt
            if entropy < self.entropy_low_threshold or self.disambig_timer > self.rotation_duration:
                self._is_scanning = False
                self.disambig_timer = 0.0
                self.disambig_cooldown = self.min_scan_cooldown
                self.current_turn_action = "TURN_RIGHT" if self.current_turn_action == "TURN_LEFT" else "TURN_LEFT"
            else:
                self.current_mode = "ACTIVE_LOCALIZATION"
                self._committed_action = None
                self._commit_timer = 0.0
                return self._make_action_command(self.current_turn_action, dt)

        # 6. Low Entropy: Visit-Count Penalized Topological Action-Frontier Expansion + Local Bouncer
        if self._commit_timer > 0.0 and self._committed_action is not None:
            self._commit_timer = max(0.0, self._commit_timer - dt)
            self.current_mode = "ACTIVE_MAPPING" if self._committed_action == "FORWARD" else "FRONTIER_SCAN"
            return self._make_action_command(self._committed_action, dt)

        # Note: after rotating away from a blocked wall, local front_blocked==False supersedes stale
        # node-level BLOCKED FORWARD marks on the same current node so the robot actually advances!
        if self._turned_since_block and not front_blocked:
            chosen_action = "FORWARD"
            self._turned_since_block = False
        else:
            blocked_local: set = set()
            if front_blocked:
                blocked_local.add("FORWARD")
            if left_blocked:
                blocked_local.add("TURN_LEFT")
            if right_blocked:
                blocked_local.add("TURN_RIGHT")

            chosen_action = "FORWARD"
            if self.tracker is not None and curr_node is not None and hasattr(self.tracker, "get_frontier_action_scores"):
                scored = self.tracker.get_frontier_action_scores(
                    curr_node,
                    candidate_actions=("FORWARD", "TURN_LEFT", "TURN_RIGHT"),
                    blocked_local=blocked_local,
                )
                if scored:
                    # Apply local anti-oscillation & repeat-action decay so corridor loops naturally break
                    adjusted = []
                    for act, sc in scored:
                        local_v = self._local_action_visits.get((curr_node, act), 0)
                        sc_adj = sc - 1.25 * local_v
                        if (
                            self._last_frontier_turn in ("TURN_LEFT", "TURN_RIGHT")
                            and act in ("TURN_LEFT", "TURN_RIGHT")
                            and act != self._last_frontier_turn
                        ):
                            # Prevent back-and-forth TURN_LEFT <-> TURN_RIGHT oscillation at the same junction
                            sc_adj -= 1.5
                        adjusted.append((act, sc_adj))
                    adjusted.sort(key=lambda kv: kv[1], reverse=True)
                    chosen_action = adjusted[0][0]
                elif not front_blocked:
                    # If all actions were marked blocked historically on curr_node but path ahead is clear, advance!
                    chosen_action = "FORWARD"
                else:
                    chosen_action = "TURN_RIGHT" if not right_blocked else "TURN_LEFT"
            elif self.tracker is not None and curr_node is not None and hasattr(self.tracker, "get_unexplored_actions"):
                unexplored = self.tracker.get_unexplored_actions(curr_node, ("FORWARD", "TURN_LEFT", "TURN_RIGHT"))
                viable = [a for a in unexplored if a not in blocked_local]
                if viable:
                    chosen_action = "FORWARD" if "FORWARD" in viable else viable[0]
                elif "FORWARD" not in blocked_local and not self.tracker.is_action_blocked(curr_node, "FORWARD"):
                    chosen_action = "FORWARD"
                elif not front_blocked:
                    chosen_action = "FORWARD"
                else:
                    chosen_action = "TURN_RIGHT" if not right_blocked else "TURN_LEFT"
            else:
                chosen_action = "FORWARD" if not front_blocked else ("TURN_RIGHT" if not right_blocked else "TURN_LEFT")

        self._local_action_visits[(curr_node, chosen_action)] = self._local_action_visits.get((curr_node, chosen_action), 0) + 1
        if chosen_action in ("TURN_LEFT", "TURN_RIGHT"):
            self._last_frontier_turn = chosen_action
            self._turned_since_block = True
        elif chosen_action == "FORWARD":
            self._last_frontier_turn = None
            self._turned_since_block = False

        self._committed_action = chosen_action
        self._commit_timer = (
            self.frontier_forward_duration if chosen_action == "FORWARD" else self.frontier_turn_duration
        )
        self.current_mode = "ACTIVE_MAPPING" if chosen_action == "FORWARD" else "FRONTIER_SCAN"
        return self._make_action_command(chosen_action, dt)
