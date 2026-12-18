import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from core_types import AgentState, MovementCommand, ContinuousMotion


class WorldState:
    def __init__(self, map_config: Dict[str, Any], sensor_config: Optional[Dict[str, Any]] = None):
        self.map_config = map_config
        self.objects = map_config["objects"]
        self.agent = AgentState(
            position=np.array(map_config["agent_start_pos"], dtype=float),
            yaw=float(map_config["agent_start_yaw"]),
            pitch=0.0,
        )

        # Actuator & Proprioceptive Motion Noise configuration (default disabled unless configured)
        mn = (sensor_config or {}).get("motion_noise", {})
        self.motion_noise_enabled = bool(mn.get("enabled", False))
        self.act_scale_std = float(mn.get("actuator_scale_std", 0.0))
        self.act_lin_std = float(mn.get("actuator_lin_noise_std", 0.0))
        self.act_ang_std = float(mn.get("actuator_ang_noise_std", 0.0))
        self.act_bias_lin = np.array(mn.get("actuator_bias_lin", [0.0, 0.0, 0.0]), dtype=float)
        self.act_bias_yaw = float(mn.get("actuator_bias_yaw", 0.0))

        self.odom_lin_std = float(mn.get("odom_lin_noise_std", 0.0))
        self.odom_ang_std = float(mn.get("odom_ang_noise_std", 0.0))
        self.odom_bias = np.array([
            float(mn.get("odom_bias_dx", 0.0)),
            float(mn.get("odom_bias_dy", 0.0)),
            float(mn.get("odom_bias_dz", 0.0)),
            float(mn.get("odom_bias_droll", 0.0)),
            float(mn.get("odom_bias_dpitch", 0.0)),
            float(mn.get("odom_bias_dyaw", 0.0)),
        ], dtype=float)
        self.last_true_motion: ContinuousMotion = ContinuousMotion()
        self.last_measured_motion: ContinuousMotion = ContinuousMotion()
        self.last_collision: bool = False

        # Calculate world boundaries for physical position clamping
        self.bounds_x: Optional[Tuple[float, float]] = None
        self.bounds_y: Optional[Tuple[float, float]] = None
        if "num_rooms" in map_config and "room_size" in map_config:
            n_rooms = map_config["num_rooms"]
            r_size = float(map_config["room_size"])
            cols = int(np.ceil(np.sqrt(n_rooms)))
            rows = int(np.ceil(n_rooms / cols))
            self.bounds_x = (0.3, cols * r_size - 0.3)
            self.bounds_y = (0.3, rows * r_size - 0.3)
        elif "world_size" in map_config:
            ws = map_config["world_size"]
            self.bounds_x = (-ws[0] / 2.0 + 0.5, ws[0] / 2.0 - 0.5)
            self.bounds_y = (-ws[1] / 2.0 + 0.5, ws[1] / 2.0 - 0.5)

        self.collision_boxes: List[Tuple[float, float, float, float]] = []
        self._rebuild_geometry_caches()

    def _rebuild_geometry_caches(self) -> None:
        """Pre-computes 8 AABB vertices per object and 2D collision boxes for solid obstacles."""
        self.collision_boxes = []
        for obj_id, data in self.objects.items():
            cx, cy, cz = data["center"]
            hx, hy, hz = data["extensions"]
            data["vertices"] = [
                np.array([cx + dx, cy + dy, cz + dz], dtype=float)
                for dx in (-hx, hx)
                for dy in (-hy, hy)
                for dz in (-hz, hz)
            ]
            # Solid physical obstacles intersecting agent vertical body envelope [0.1m, 1.8m]
            if not obj_id.startswith("ONTOP_") and not obj_id.startswith("WALL_OBJ_"):
                z_min, z_max = cz - hz, cz + hz
                if z_min < 1.8 and z_max > 0.1:
                    self.collision_boxes.append((cx - hx, cx + hx, cy - hy, cy + hy))

    def relocate_object(self, obj_id: str, new_center: List[float]) -> bool:
        """Relocates a dynamic/semi-static object and refreshes AABB caches (for dynamic-scene stress tests)."""
        if obj_id not in self.objects:
            return False
        self.objects[obj_id]["center"] = [float(c) for c in new_center]
        self._rebuild_geometry_caches()
        return True

    def teleport_agent(self, new_pos: List[float], new_yaw: float) -> None:
        """Instantly teleports the agent (for Kidnapped Robot stress tests)."""
        self.agent.position = np.array(new_pos, dtype=float)
        self.agent.yaw = float(new_yaw)
        self.last_collision = False

    def get_agent_state(self) -> AgentState:
        return self.agent

    def get_objects(self) -> dict:
        return self.objects

    def collides_2d(self, x: float, y: float, radius: float = 0.35) -> bool:
        """Checks if planar position (x, y) with agent radius collides with any wall or furniture AABB."""
        if self.bounds_x is not None:
            if x < self.bounds_x[0] or x > self.bounds_x[1]:
                return True
        if self.bounds_y is not None:
            if y < self.bounds_y[0] or y > self.bounds_y[1]:
                return True
        for min_x, max_x, min_y, max_y in self.collision_boxes:
            if (min_x - radius) <= x <= (max_x + radius) and (min_y - radius) <= y <= (max_y + radius):
                return True
        return False

    def get_local_proximity_signal(self, probe_dist: float = 1.15) -> Dict[str, bool]:
        """
        Purely local ego-body proximity / bumper signal (zero global coordinates exposed).
        Models 3 short-range ToF/bumper sensors (front, left, right) plus contact collision flag.
        """
        fwd = self.agent.get_forward_vector()
        right = np.array([fwd[1], -fwd[0], 0.0], dtype=float)
        px, py = float(self.agent.position[0]), float(self.agent.position[1])

        def _ray_blocked(direction: np.ndarray) -> bool:
            for frac in (0.45, 0.75, 1.0):
                tx = px + float(direction[0]) * probe_dist * frac
                ty = py + float(direction[1]) * probe_dist * frac
                if self.collides_2d(tx, ty, radius=0.30):
                    return True
            return False

        return {
            "bumper_hit": bool(self.last_collision),
            "front_blocked": _ray_blocked(fwd),
            "left_blocked": _ray_blocked(-right),
            "right_blocked": _ray_blocked(right),
        }

    def step_motion(self, cmd: MovementCommand, dt: float) -> Tuple[ContinuousMotion, ContinuousMotion]:
        """
        Applies cmd over dt with solid obstacle collisions plus optional actuator & sensor noise.
        Supports both world-frame commands (body_frame=False) and metric-free body-frame commands (body_frame=True).
        Returns (true_motion, measured_motion) in the robot's body frame.
        """
        old_x = float(self.agent.position[0])
        old_y = float(self.agent.position[1])
        old_z = float(self.agent.position[2])
        old_yaw = float(self.agent.yaw)
        old_pitch = float(self.agent.pitch)
        old_roll = float(getattr(self.agent, "roll", 0.0))

        # Pre-step heading basis for converting between world and robot body frames
        fwd = self.agent.get_forward_vector()
        right = np.array([fwd[1], -fwd[0], 0.0], dtype=float)

        raw_vel = np.array(cmd.velocity, dtype=float)
        if getattr(cmd, "body_frame", False):
            # Body-frame convention: [v_sway_right, v_surge_fwd, v_heave_up] -> world [vx, vy, vz]
            vel_cmd = right * raw_vel[0] + fwd * raw_vel[1] + np.array([0.0, 0.0, raw_vel[2]], dtype=float)
        else:
            vel_cmd = raw_vel

        yaw_cmd = float(cmd.yaw_delta)
        pitch_cmd = float(cmd.pitch_delta)
        roll_cmd = float(getattr(cmd, "roll_delta", 0.0))

        # 1. Inject Actuator Errors (wheel slip, wind bias, motor jitter)
        if self.motion_noise_enabled:
            lin_norm = float(np.linalg.norm(vel_cmd))
            slip_vel = np.random.normal(0.0, self.act_scale_std * lin_norm, size=3) if lin_norm > 1e-6 else np.zeros(3)
            jitter_vel = (
                np.random.normal(0.0, self.act_lin_std, size=3)
                if (lin_norm > 1e-6 or np.linalg.norm(self.act_bias_lin) > 0)
                else np.zeros(3)
            )
            vel_exec = vel_cmd + slip_vel + jitter_vel + self.act_bias_lin

            yaw_slip = float(np.random.normal(0.0, self.act_scale_std * abs(yaw_cmd))) if abs(yaw_cmd) > 1e-6 else 0.0
            yaw_exec = (
                yaw_cmd
                + yaw_slip
                + (float(np.random.normal(0.0, self.act_ang_std)) if (abs(yaw_cmd) > 1e-6 or abs(self.act_bias_yaw) > 0) else 0.0)
                + self.act_bias_yaw
            )
            pitch_exec = pitch_cmd + (float(np.random.normal(0.0, self.act_ang_std * 0.5)) if abs(pitch_cmd) > 1e-6 else 0.0)
            roll_exec = roll_cmd + (float(np.random.normal(0.0, self.act_ang_std * 0.5)) if abs(roll_cmd) > 1e-6 else 0.0)
        else:
            vel_exec = vel_cmd
            yaw_exec = yaw_cmd
            pitch_exec = pitch_cmd
            roll_exec = roll_cmd

        new_x = old_x + float(vel_exec[0]) * dt
        new_y = old_y + float(vel_exec[1]) * dt

        # Enforce solid obstacle collision if agent is not currently embedded in an obstacle
        collided = False
        if not self.collides_2d(old_x, old_y, radius=0.30):
            if self.collides_2d(new_x, new_y, radius=0.30):
                new_x, new_y = old_x, old_y
                collided = True

        self.agent.position[0] = new_x
        self.agent.position[1] = new_y
        self.agent.position[2] = old_z + float(vel_exec[2]) * dt

        if self.bounds_x is not None:
            clipped_x = float(np.clip(self.agent.position[0], self.bounds_x[0], self.bounds_x[1]))
            if abs(clipped_x - self.agent.position[0]) > 1e-6:
                collided = True
            self.agent.position[0] = clipped_x
        if self.bounds_y is not None:
            clipped_y = float(np.clip(self.agent.position[1], self.bounds_y[0], self.bounds_y[1]))
            if abs(clipped_y - self.agent.position[1]) > 1e-6:
                collided = True
            self.agent.position[1] = clipped_y

        self.last_collision = collided
        self.agent.yaw = old_yaw + yaw_exec
        self.agent.pitch = float(np.clip(old_pitch + pitch_exec, -80.0, 80.0))
        self.agent.roll = float(np.clip(old_roll + roll_exec, -80.0, 80.0))

        # True body-frame displacement realized by physics
        delta_world = np.array([float(self.agent.position[0]) - old_x, float(self.agent.position[1]) - old_y], dtype=float)
        true_dx = float(np.dot(delta_world, fwd[:2]))
        true_dy = float(np.dot(delta_world, right[:2]))
        true_dz = float(self.agent.position[2]) - old_z
        true_droll = float(self.agent.roll) - old_roll
        true_dpitch = float(self.agent.pitch) - old_pitch
        true_dyaw = float(self.agent.yaw) - old_yaw

        true_motion = ContinuousMotion(
            dx=true_dx,
            dy=true_dy,
            dz=true_dz,
            droll=true_droll,
            dpitch=true_dpitch,
            dyaw=true_dyaw,
        )

        # 2. Proprioceptive Sensor Measurement (Odometry / IMU noise + drift bias)
        if self.motion_noise_enabled:
            cmd_lin_body = np.array([
                float(np.dot(vel_cmd[:2], fwd[:2])) * dt,
                float(np.dot(vel_cmd[:2], right[:2])) * dt,
                float(vel_cmd[2]) * dt,
            ])
            act_lin_s = float(np.hypot(self.act_lin_std * dt, self.act_scale_std * float(np.linalg.norm(cmd_lin_body))))
            std_lin = float(np.hypot(act_lin_s, self.odom_lin_std))
            std_ang = float(np.hypot(self.act_ang_std, self.odom_ang_std))
            meas_vec = true_motion.as_vector() + self.odom_bias + np.array([
                np.random.normal(0.0, self.odom_lin_std),
                np.random.normal(0.0, self.odom_lin_std),
                np.random.normal(0.0, self.odom_lin_std * 0.5),
                np.random.normal(0.0, self.odom_ang_std * 0.5),
                np.random.normal(0.0, self.odom_ang_std * 0.5),
                np.random.normal(0.0, self.odom_ang_std),
            ], dtype=float)
            if collided:
                meas_vec[:2] = 0.5 * cmd_lin_body[:2] + self.odom_bias[:2]
            measured_motion = ContinuousMotion(
                dx=float(meas_vec[0]),
                dy=float(meas_vec[1]),
                dz=float(meas_vec[2]),
                droll=float(meas_vec[3]),
                dpitch=float(meas_vec[4]),
                dyaw=float(meas_vec[5]),
                std=(std_lin, std_lin, std_lin, std_ang * 0.5, std_ang * 0.5, std_ang),
            )
        else:
            measured_motion = ContinuousMotion(
                dx=true_dx, dy=true_dy, dz=true_dz, droll=true_droll, dpitch=true_dpitch, dyaw=true_dyaw
            )

        self.last_true_motion = true_motion
        self.last_measured_motion = measured_motion
        return true_motion, measured_motion

    def apply_command(self, cmd: MovementCommand, dt: float):
        """Applies the movement command to the agent state with solid obstacle collision & boundary clamping."""
        self.step_motion(cmd, dt)
