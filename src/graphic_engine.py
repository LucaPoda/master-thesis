from panda3d.core import loadPrcFileData
loadPrcFileData("", "audio-library-name null")

import numpy as np
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    WindowProperties, LColor, NodePath, Point3,
    CollisionTraverser, CollisionHandlerQueue, CollisionNode,
    CollisionSphere, CollisionBox, BitMask32,
    TransparencyAttrib, GeomVertexFormat, GeomVertexData,
    GeomVertexWriter, GeomTriangles, Geom, GeomNode,
)


class GraphicEngine(ShowBase):
    def __init__(self, view_config, sensor_config, headless=False):
        if headless:
            loadPrcFileData("", "window-type none")
            super().__init__(windowType="none")
        else:
            super().__init__()

        self.show_gt = True
        self.show_perception = True

        props = WindowProperties()
        props.setTitle(view_config.get("window_title", "Pure Topological Semantic SLAM"))
        if not headless:
            self.win.requestProperties(props)
            self.accept("mouse1", self.lock_mouse)
            self.accept("escape", self.unlock_mouse)
            self.accept("g", self.toggle_gt)
            self.accept("p", self.toggle_perception)
            self.disableMouse()
            if getattr(self, "camLens", None) is not None:
                self.camLens.setFov(view_config.get("global_fov", 120.0))

        self.mouse_locked = False
        self.headless = headless

        self.raw_inputs = {"keys": {k: False for k in ["w", "a", "s", "d", "space", "lshift"]}, "mouse_dx": 0, "mouse_dy": 0}
        if not headless:
            self.setup_input_listeners()

        self.render_nodes = {}
        self.agent_node = NodePath("AgentVisual")
        self.agent_node.reparentTo(self.render)
        if getattr(self, "camera", None) is None or self.camera.isEmpty():
            self.camera = self.agent_node.attachNewNode("camera")
        else:
            self.camera.reparentTo(self.agent_node)

        self.cTrav = CollisionTraverser()
        self.cHandler = CollisionHandlerQueue()

        self.setup_fov_sensor(sensor_config)
        self.setup_fov_visual(sensor_config)

    def toggle_gt(self):
        self.show_gt = not self.show_gt

    def toggle_perception(self):
        self.show_perception = not self.show_perception

    def setup_fov_sensor(self, sensor_config):
        """Spherical broad-phase sensor whose radius matches max_range (or world-wide when 0)."""
        max_range = sensor_config.get("max_range", 0.0)
        collider_radius = max_range if max_range > 0 else 100000.0

        fov_solid = CollisionSphere(0, 0, 0, collider_radius)
        fov_node = CollisionNode("agent_fov_sensor")
        fov_node.addSolid(fov_solid)

        fov_node.setFromCollideMask(BitMask32.bit(1))
        fov_node.setIntoCollideMask(BitMask32.allOff())

        self.fov_path = self.camera.attachNewNode(fov_node)
        self.cTrav.addCollider(self.fov_path, self.cHandler)

    def setup_fov_visual(self, sensor_config):
        """Draws the translucent 3D frustum cone attached to the agent camera."""
        fov_h_rad = np.radians(sensor_config.get("fov_horizontal", 90.0))
        fov_v_rad = np.radians(sensor_config.get("fov_vertical", 60.0))
        max_range = sensor_config.get("max_range", 0.0)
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
        tris.addVertices(0, 1, 2)
        tris.addVertices(0, 2, 3)
        tris.addVertices(0, 3, 4)
        tris.addVertices(0, 4, 1)
        tris.addVertices(1, 4, 3)
        tris.addVertices(1, 3, 2)

        geom = Geom(vdata)
        geom.addPrimitive(tris)
        visual_node = GeomNode("fov_visual")
        visual_node.addGeom(geom)

        self.fov_visual_path = self.camera.attachNewNode(visual_node)
        self.fov_visual_path.setColor(1.0, 1.0, 0.0, 0.15)
        self.fov_visual_path.setTransparency(TransparencyAttrib.MAlpha)
        self.fov_visual_path.setTwoSided(True)
        self.fov_visual_path.setLightOff(True)

    def initialize_world_graphics(self, world_objects: dict):
        for obj_id, data in world_objects.items():
            center = data["center"]
            hx, hy, hz = data["extensions"]
            color = data["color"]

            obj_root = NodePath(f"root_{obj_id}")
            obj_root.reparentTo(self.render)
            obj_root.setPos(*center)

            # 1. Ground Truth Ghost Model (semi-transparent)
            ghost_model = self.loader.loadModel("models/box")
            ghost_model.reparentTo(obj_root)
            ghost_model.setScale(hx * 2, hy * 2, hz * 2)
            ghost_model.setPos(-hx, -hy, -hz)
            ghost_model.setColor(LColor(0.5, 0.5, 0.5, 0.28))
            ghost_model.setTransparency(TransparencyAttrib.MAlpha)
            ghost_model.setTextureOff(1)

            # 2. Confirmed Working Memory Highlight Model (slightly expanded by +0.015m to avoid Z-fighting)
            solid_model = self.loader.loadModel("models/box")
            solid_model.reparentTo(self.render)
            solid_model.setColor(LColor(*color))
            solid_model.setTextureOff(1)
            solid_model.hide()

            # 3. Broad-Phase Collision Box
            c_box = CollisionBox(Point3(0, 0, 0), hx, hy, hz)
            c_node = CollisionNode(f"physics_{obj_id}")
            c_node.addSolid(c_box)
            c_node.setIntoCollideMask(BitMask32.bit(1))
            c_node.setFromCollideMask(BitMask32.allOff())

            c_path = obj_root.attachNewNode(c_node)
            c_path.setTag("obj_id", obj_id)

            self.render_nodes[obj_id] = {"ghost": ghost_model, "solid": solid_model}

    def sync_collision_traverser(self, agent_state) -> None:
        """
        Synchronizes camera pose and traverses broad-phase collision graph BEFORE
        perception runs on the current tick (eliminates Tick-1 blindness and 1-tick frame lag).
        """
        self.agent_node.setPos(*agent_state.position)
        self.agent_node.setH(agent_state.yaw)
        self.camera.setP(agent_state.pitch)
        self.camera.setR(getattr(agent_state, "roll", 0.0))
        self.camera.setPos(0, 0, 0.10)
        self.cTrav.traverse(self.render)

    def update_render(self, agent_state, confirmed_objects):
        """Updates visual layers for Ground Truth ghosts and Working-Memory confirmed landmarks."""
        self.agent_node.setPos(*agent_state.position)
        self.agent_node.setH(agent_state.yaw)
        self.camera.setP(agent_state.pitch)
        self.camera.setR(getattr(agent_state, "roll", 0.0))
        self.camera.setPos(0, 0, 0.10)

        pad = 0.015  # Slight expansion prevents Z-fighting with the transparent GT box
        for obj_id, nodes in self.render_nodes.items():
            ghost_node = nodes["ghost"]
            solid_node = nodes["solid"]

            if self.show_gt:
                ghost_node.show()
            else:
                ghost_node.hide()

            if obj_id in confirmed_objects and self.show_perception:
                solid_node.show()
                p_data = confirmed_objects[obj_id]
                cx, cy, cz = p_data["center"]
                px, py, pz = p_data["extensions"]
                solid_node.setScale((px + pad) * 2, (py + pad) * 2, (pz + pad) * 2)
                solid_node.setPos(cx - px - pad, cy - py - pad, cz - pz - pad)
            else:
                solid_node.hide()

    def setup_input_listeners(self):
        for key in self.raw_inputs["keys"].keys():
            self.accept(key, self.raw_inputs["keys"].update, [{key: True}])
            self.accept(f"{key}-up", self.raw_inputs["keys"].update, [{key: False}])

    def lock_mouse(self):
        props = WindowProperties()
        props.setCursorHidden(True)
        props.setMouseMode(WindowProperties.M_absolute)
        self.win.requestProperties(props)
        self.mouse_locked = True
        cx, cy = self.win.getXSize() // 2, self.win.getYSize() // 2
        self.win.movePointer(0, cx, cy)

    def unlock_mouse(self):
        props = WindowProperties()
        props.setCursorHidden(False)
        props.setMouseMode(WindowProperties.M_absolute)
        self.win.requestProperties(props)
        self.mouse_locked = False

    def poll_inputs(self) -> dict:
        dx, dy = 0, 0
        if self.mouse_locked and self.mouseWatcherNode.hasMouse():
            md = self.win.getPointer(0)
            x, y = md.getX(), md.getY()
            cx = self.win.getXSize() // 2
            cy = self.win.getYSize() // 2
            dx = x - cx
            dy = y - cy
            self.win.movePointer(0, cx, cy)
        if abs(dx) > 150 or abs(dy) > 150:
            dx, dy = 0, 0
        self.raw_inputs["mouse_dx"] = dx
        self.raw_inputs["mouse_dy"] = dy
        return self.raw_inputs
