"""Internalized Panda3D runtime (AgentState, MovementCommand, ContinuousMotion, WorldState, GraphicEngine).

Replaces legacy src/core_types.py, src/world_state.py, and src/graphic_engine.py
so Panda3DBackend has zero dependency on legacy v2 modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AgentState:
    position: np.ndarray  # [x, y, z]
    yaw: float            # Rotation around Z axis in degrees (+CCW / LEFT in Panda3D Z-up frame)
    pitch: float          # Rotation around local X axis in degrees (+UP, -DOWN)
    roll: float = 0.0     # Rotation around local Y (forward) axis in degrees (+CW, -CCW)

    def get_forward_vector(self) -> np.ndarray:
        """Forward unit vector in Panda3D Z-up right-handed frame (+Y at yaw=0, -X at yaw=+90)."""
        rad = np.radians(self.yaw)
        return np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=float)

    def to_dict(self) -> dict:
        return {
            "position": self.position.tolist() if isinstance(self.position, np.ndarray) else list(self.position),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
        }


@dataclass
class MovementCommand:
    velocity: np.ndarray      # [vx, vy, vz] world or [v_sway_right, v_surge_fwd, v_heave_up] body
    yaw_delta: float          # Delta yaw in degrees (+CCW / TURN_LEFT)
    pitch_delta: float        # Delta pitch in degrees (+TILT_UP)
    roll_delta: float = 0.0   # Delta roll in degrees (+ROLL_CW)
    body_frame: bool = False


@dataclass
class ContinuousMotion:
    """6-DOF continuous proprioceptive motion increment in the Panda3D body frame."""

    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    droll: float = 0.0
    dpitch: float = 0.0
    dyaw: float = 0.0
    std: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def as_vector(self) -> np.ndarray:
        return np.array([self.dx, self.dy, self.dz, self.droll, self.dpitch, self.dyaw], dtype=float)


class WorldState:
    """3D AABB world model and collision integrator for Panda3DBackend."""

    def __init__(self, map_config: Dict[str, Any], sensor_config: Optional[Dict[str, Any]] = None):
        self.map_config = map_config
        self.objects = map_config["objects"]
        self.agent = AgentState(
            position=np.array(map_config["agent_start_pos"], dtype=float),
            yaw=float(map_config["agent_start_yaw"]),
            pitch=0.0,
        )

        mn = (sensor_config or {}).get("motion_noise", {})
        self.motion_noise_enabled = bool(mn.get("enabled", False))
        self.act_scale_std = float(mn.get("actuator_scale_std", 0.0))
        self.act_lin_std = float(mn.get("actuator_lin_noise_std", 0.0))
        self.act_ang_std = float(mn.get("actuator_ang_noise_std", 0.0))
        self.act_bias_lin = np.array(mn.get("actuator_bias_lin", [0.0, 0.0, 0.0]), dtype=float)
        self.act_bias_yaw = float(mn.get("actuator_bias_yaw", 0.0))

        self.odom_lin_std = float(mn.get("odom_lin_noise_std", 0.0))
        self.odom_ang_std = float(mn.get("odom_ang_noise_std", 0.0))
        self.odom_bias = np.array(
            [
                float(mn.get("odom_bias_dx", 0.0)),
                float(mn.get("odom_bias_dy", 0.0)),
                float(mn.get("odom_bias_dz", 0.0)),
                float(mn.get("odom_bias_droll", 0.0)),
                float(mn.get("odom_bias_dpitch", 0.0)),
                float(mn.get("odom_bias_dyaw", 0.0)),
            ],
            dtype=float,
        )
        self.last_true_motion: ContinuousMotion = ContinuousMotion()
        self.last_measured_motion: ContinuousMotion = ContinuousMotion()
        self.last_collision: bool = False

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
            if not obj_id.startswith("ONTOP_") and not obj_id.startswith("WALL_OBJ_"):
                z_min, z_max = cz - hz, cz + hz
                if z_min < 1.8 and z_max > 0.1:
                    self.collision_boxes.append((cx - hx, cx + hx, cy - hy, cy + hy))

    def relocate_object(self, obj_id: str, new_center: List[float]) -> bool:
        if obj_id not in self.objects:
            return False
        self.objects[obj_id]["center"] = [float(c) for c in new_center]
        self._rebuild_geometry_caches()
        return True

    def teleport_agent(self, new_pos: List[float], new_yaw: float) -> None:
        self.agent.position = np.array(new_pos, dtype=float)
        self.agent.yaw = float(new_yaw)
        self.last_collision = False

    def get_agent_state(self) -> AgentState:
        return self.agent

    def get_objects(self) -> dict:
        return self.objects

    def collides_2d(self, x: float, y: float, radius: float = 0.35) -> bool:
        if self.bounds_x is not None and (x < self.bounds_x[0] or x > self.bounds_x[1]):
            return True
        if self.bounds_y is not None and (y < self.bounds_y[0] or y > self.bounds_y[1]):
            return True
        for min_x, max_x, min_y, max_y in self.collision_boxes:
            if (min_x - radius) <= x <= (max_x + radius) and (min_y - radius) <= y <= (max_y + radius):
                return True
        return False

    def get_local_proximity_signal(self, probe_dist: float = 1.15) -> Dict[str, bool]:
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
        old_x = float(self.agent.position[0])
        old_y = float(self.agent.position[1])
        old_z = float(self.agent.position[2])
        old_yaw = float(self.agent.yaw)
        old_pitch = float(self.agent.pitch)
        old_roll = float(getattr(self.agent, "roll", 0.0))

        fwd = self.agent.get_forward_vector()
        right = np.array([fwd[1], -fwd[0], 0.0], dtype=float)

        raw_vel = np.array(cmd.velocity, dtype=float)
        if getattr(cmd, "body_frame", False):
            vel_cmd = right * raw_vel[0] + fwd * raw_vel[1] + np.array([0.0, 0.0, raw_vel[2]], dtype=float)
        else:
            vel_cmd = raw_vel

        yaw_cmd = float(cmd.yaw_delta)
        pitch_cmd = float(cmd.pitch_delta)
        roll_cmd = float(getattr(cmd, "roll_delta", 0.0))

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

        collided = False
        if not self.collides_2d(old_x, old_y, radius=0.30) and self.collides_2d(new_x, new_y, radius=0.30):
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

    def apply_command(self, cmd: MovementCommand, dt: float) -> None:
        self.step_motion(cmd, dt)


def make_graphic_engine(view_config: dict[str, Any], sensor_config: dict[str, Any], headless: bool = False):
    """Lazily instantiate Panda3D GraphicEngine so non-graphics usage avoids ShowBase overhead."""
    from panda3d.core import loadPrcFileData

    loadPrcFileData("", "audio-library-name null")

    from direct.showbase.ShowBase import ShowBase
    from panda3d.core import (
        BitMask32,
        CollisionBox,
        CollisionHandlerQueue,
        CollisionNode,
        CollisionSphere,
        CollisionTraverser,
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
        LColor,
        NodePath,
        Point3,
        TransparencyAttrib,
        WindowProperties,
    )

    class GraphicEngine(ShowBase):
        def __init__(self, vcfg: dict[str, Any], scfg: dict[str, Any], hl: bool = False):
            if hl:
                loadPrcFileData("", "window-type none")
                super().__init__(windowType="none")
            else:
                super().__init__()
            self.show_gt = True
            self.show_perception = True
            self.headless = hl

            props = WindowProperties()
            props.setTitle(vcfg.get("window_title", "Semantic States v4"))
            if not hl:
                self.win.requestProperties(props)
                self.disableMouse()
                if getattr(self, "camLens", None) is not None:
                    self.camLens.setFov(vcfg.get("global_fov", 120.0))

            self.render_nodes: dict[str, dict[str, Any]] = {}
            self.agent_node = NodePath("AgentVisual")
            self.agent_node.reparentTo(self.render)
            if getattr(self, "camera", None) is None or self.camera.isEmpty():
                self.camera = self.agent_node.attachNewNode("camera")
            else:
                self.camera.reparentTo(self.agent_node)

            self.cTrav = CollisionTraverser()
            self.cHandler = CollisionHandlerQueue()
            self.setup_fov_sensor(scfg)
            self.setup_fov_visual(scfg)

        def setup_fov_sensor(self, scfg: dict[str, Any]) -> None:
            max_range = scfg.get("max_range", 0.0)
            collider_radius = max_range if max_range > 0 else 100000.0
            fov_solid = CollisionSphere(0, 0, 0, collider_radius)
            fov_node = CollisionNode("agent_fov_sensor")
            fov_node.addSolid(fov_solid)
            fov_node.setFromCollideMask(BitMask32.bit(1))
            fov_node.setIntoCollideMask(BitMask32.allOff())
            self.fov_path = self.camera.attachNewNode(fov_node)
            self.cTrav.addCollider(self.fov_path, self.cHandler)

        def setup_fov_visual(self, scfg: dict[str, Any]) -> None:
            fov_h_rad = np.radians(scfg.get("fov_horizontal", 90.0))
            fov_v_rad = np.radians(scfg.get("fov_vertical", 60.0))
            max_range = scfg.get("max_range", 0.0)
            visual_range = max_range if max_range > 0 else 1000.0
            y_far = visual_range
            x_far = visual_range * np.tan(fov_h_rad / 2.0)
            z_far = visual_range * np.tan(fov_v_rad / 2.0)

            fmt = GeomVertexFormat.getV3()
            vdata = GeomVertexData("frustum", fmt, GeomVertexData.UHStatic)
            vertex = GeomVertexWriter(vdata, "vertex")
            vertex.addData3f(0, 0, 0)
            vertex.addData3f(-x_far, y_far, z_far)
            vertex.addData3f(x_far, y_far, z_far)
            vertex.addData3f(x_far, y_far, -z_far)
            vertex.addData3f(-x_far, y_far, -z_far)

            tris = GeomTriangles(GeomVertexData.UHStatic)
            for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (1, 4, 3), (1, 3, 2)):
                tris.addVertices(a, b, c)
            geom = Geom(vdata)
            geom.addPrimitive(tris)
            visual_node = GeomNode("fov_visual")
            visual_node.addGeom(geom)
            self.fov_visual_path = self.camera.attachNewNode(visual_node)
            self.fov_visual_path.setColor(1.0, 1.0, 0.0, 0.15)
            self.fov_visual_path.setTransparency(TransparencyAttrib.MAlpha)
            self.fov_visual_path.setTwoSided(True)
            self.fov_visual_path.setLightOff(True)

        def initialize_world_graphics(self, world_objects: dict) -> None:
            for obj_id, data in world_objects.items():
                center = data["center"]
                hx, hy, hz = data["extensions"]
                color = data["color"]

                obj_root = NodePath(f"root_{obj_id}")
                obj_root.reparentTo(self.render)
                obj_root.setPos(*center)

                ghost_model = self.loader.loadModel("models/box")
                ghost_model.reparentTo(obj_root)
                ghost_model.setScale(hx * 2, hy * 2, hz * 2)
                ghost_model.setPos(-hx, -hy, -hz)
                ghost_model.setColor(LColor(0.5, 0.5, 0.5, 0.28))
                ghost_model.setTransparency(TransparencyAttrib.MAlpha)
                ghost_model.setTextureOff(1)

                solid_model = self.loader.loadModel("models/box")
                solid_model.reparentTo(self.render)
                solid_model.setColor(LColor(*color))
                solid_model.setTextureOff(1)
                solid_model.hide()

                c_box = CollisionBox(Point3(0, 0, 0), hx, hy, hz)
                c_node = CollisionNode(f"physics_{obj_id}")
                c_node.addSolid(c_box)
                c_node.setIntoCollideMask(BitMask32.bit(1))
                c_node.setFromCollideMask(BitMask32.allOff())
                c_path = obj_root.attachNewNode(c_node)
                c_path.setTag("obj_id", obj_id)

                self.render_nodes[obj_id] = {"ghost": ghost_model, "solid": solid_model}

        def sync_collision_traverser(self, agent_state: AgentState) -> None:
            self.agent_node.setPos(*agent_state.position)
            self.agent_node.setH(agent_state.yaw)
            self.camera.setP(agent_state.pitch)
            self.camera.setR(getattr(agent_state, "roll", 0.0))
            self.camera.setPos(0, 0, 0.10)
            self.cTrav.traverse(self.render)

        def update_render(self, agent_state: AgentState, confirmed_objects: dict) -> None:
            self.agent_node.setPos(*agent_state.position)
            self.agent_node.setH(agent_state.yaw)
            self.camera.setP(agent_state.pitch)
            self.camera.setR(getattr(agent_state, "roll", 0.0))
            self.camera.setPos(0, 0, 0.10)
            pad = 0.015
            for obj_id, nodes in self.render_nodes.items():
                if self.show_gt:
                    nodes["ghost"].show()
                else:
                    nodes["ghost"].hide()
                if obj_id in confirmed_objects and self.show_perception:
                    nodes["solid"].show()
                    cx, cy, cz = confirmed_objects[obj_id]["center"]
                    px, py, pz = confirmed_objects[obj_id]["extensions"]
                    nodes["solid"].setScale((px + pad) * 2, (py + pad) * 2, (pz + pad) * 2)
                    nodes["solid"].setPos(cx - px - pad, cy - py - pad, cz - pz - pad)
                else:
                    nodes["solid"].hide()

    return GraphicEngine(view_config, sensor_config, hl=headless)


class GraphicEngine:
    """Thin proxy exposing the same constructor signature as legacy GraphicEngine."""

    def __new__(cls, view_config: dict[str, Any], sensor_config: dict[str, Any], headless: bool = False):
        return make_graphic_engine(view_config, sensor_config, headless=headless)


__all__ = [
    "AgentState",
    "ContinuousMotion",
    "GraphicEngine",
    "MovementCommand",
    "WorldState",
    "make_graphic_engine",
]
