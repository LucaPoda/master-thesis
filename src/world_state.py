import numpy as np
from core_types import AgentState, MovementCommand

class WorldState:
    def __init__(self, map_config):
        self.objects = map_config["objects"]
        self.agent = AgentState(
            position=np.array(map_config["agent_start_pos"], dtype=float),
            yaw=map_config["agent_start_yaw"],
            pitch=0.0
        )
        
        # Calculate world boundaries for physical position clamping
        self.bounds_x = None
        self.bounds_y = None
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

        # Pre-compute the 8 vertices for the optical perception system
        # and 2D physical collision boxes for solid obstacles (walls & floor furniture)
        self.collision_boxes = []
        for obj_id, data in self.objects.items():
            cx, cy, cz = data["center"]
            hx, hy, hz = data["extensions"]
            data["vertices"] = [
                np.array([cx + dx, cy + dy, cz + dz])
                for dx in (-hx, hx)
                for dy in (-hy, hy)
                for dz in (-hz, hz)
            ]
            # Solid physical obstacles intersecting agent vertical body envelope [0.1m, 1.8m]
            # Excludes small tabletop items (ONTOP_*) and wall-hung frames (WALL_OBJ_*)
            if not obj_id.startswith("ONTOP_") and not obj_id.startswith("WALL_OBJ_"):
                z_min, z_max = cz - hz, cz + hz
                if z_min < 1.8 and z_max > 0.1:
                    self.collision_boxes.append((cx - hx, cx + hx, cy - hy, cy + hy))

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

    def apply_command(self, cmd: MovementCommand, dt: float):
        """Applies the movement command to the agent state with solid obstacle collision & boundary clamping."""
        old_x = float(self.agent.position[0])
        old_y = float(self.agent.position[1])
        new_x = old_x + float(cmd.velocity[0]) * dt
        new_y = old_y + float(cmd.velocity[1]) * dt

        # Enforce solid obstacle collision if agent is not currently embedded in an obstacle
        if not self.collides_2d(old_x, old_y, radius=0.30):
            if self.collides_2d(new_x, new_y, radius=0.30):
                # Stop planar advancement on collision so kinematic stall detection triggers cleanly
                new_x, new_y = old_x, old_y

        self.agent.position[0] = new_x
        self.agent.position[1] = new_y
        self.agent.position[2] += float(cmd.velocity[2]) * dt

        if self.bounds_x is not None:
            self.agent.position[0] = np.clip(self.agent.position[0], self.bounds_x[0], self.bounds_x[1])
        if self.bounds_y is not None:
            self.agent.position[1] = np.clip(self.agent.position[1], self.bounds_y[0], self.bounds_y[1])
        self.agent.yaw += cmd.yaw_delta
        self.agent.pitch = np.clip(self.agent.pitch + cmd.pitch_delta, -80.0, 80.0)