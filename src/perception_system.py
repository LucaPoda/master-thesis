import numpy as np
import random
import copy
from interfaces import BasePerceptionSystem
from core_types import PerceptionInput, SemanticState, SpatialRelation
from spatial_reasoner import GroundTruthSpatialReasoner

class VLMPerceptionSystem(BasePerceptionSystem):
    """
    VLMPerceptionSystem emulates a Vision Language Model (VLM).
    It extracts the raw Ground Truth objects/relations using the GroundTruthSpatialReasoner,
    and then injects stochastic noise (false negatives, hallucinated relations, swapped semantics).
    Crucially: NO Cartesian metrics are outputted from this pipeline.
    """
    def __init__(self, sensor_config):
        fov_h_rad = np.radians(sensor_config.get("fov_horizontal", 90.0))
        fov_v_rad = np.radians(sensor_config.get("fov_vertical", 60.0))
        self.tan_half_fov_h = np.tan(fov_h_rad / 2.0)
        self.tan_half_fov_v = np.tan(fov_v_rad / 2.0)
        self.max_range = sensor_config.get("max_range", 0.0)
        
        # VLM Noise Parameters (configurable via config_sensors.yaml)
        self.object_drop_prob = float(sensor_config.get("object_drop_prob", 0.10))
        self.relation_drop_prob = float(sensor_config.get("relation_drop_prob", 0.15))
        self.relation_swap_prob = float(sensor_config.get("relation_swap_prob", 0.05))

        self.gt_reasoner = GroundTruthSpatialReasoner()

    @staticmethod
    def _is_structural_wall(obj_id: str) -> bool:
        """Identifies structural room wall segments (occluders, not semantic furniture landmarks)."""
        return obj_id.startswith("WALL_H_") or obj_id.startswith("WALL_V_")

    @staticmethod
    def _segment_intersects_aabb_2d(
        p0: np.ndarray,
        p1: np.ndarray,
        min_x: float,
        max_x: float,
        min_y: float,
        max_y: float
    ) -> bool:
        """
        2D Liang-Barsky / Slab intersection test between line-of-sight segment p0->p1
        and a wall's 2D bounding box [min_x, max_x] x [min_y, max_y].
        """
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        t_min = 0.02
        t_max = 0.98

        for p, q_min, q_max in (
            (dx, min_x - float(p0[0]), max_x - float(p0[0])),
            (dy, min_y - float(p0[1]), max_y - float(p0[1]))
        ):
            if abs(p) < 1e-9:
                if q_min > 0.0 or q_max < 0.0:
                    return False
            else:
                t1 = q_min / p
                t2 = q_max / p
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False
        return True

    def _is_occluded_by_walls(self, agent_xy: np.ndarray, target_xy: np.ndarray, wall_boxes: list) -> bool:
        """Returns True if any structural wall blocks the 2D line of sight from agent_xy to target_xy."""
        for min_x, max_x, min_y, max_y in wall_boxes:
            if self._segment_intersects_aabb_2d(agent_xy, target_xy, min_x, max_x, min_y, max_y):
                return True
        return False

    def _is_aabb_in_frustum(self, vertices: list, agent_pos: np.ndarray, 
                            agent_fwd: np.ndarray, agent_right: np.ndarray, agent_up: np.ndarray) -> bool:
        local_vertices = []
        for v in vertices:
            vec = v - agent_pos
            y = np.dot(vec, agent_fwd)
            x = np.dot(vec, agent_right)
            z = np.dot(vec, agent_up)
            local_vertices.append((x, y, z))

        if all(y <= 0 for x, y, z in local_vertices): return False
        if self.max_range > 0 and all(y > self.max_range for x, y, z in local_vertices): return False
        if all(x > y * self.tan_half_fov_h for x, y, z in local_vertices): return False
        if all(x < -y * self.tan_half_fov_h for x, y, z in local_vertices): return False
        if all(z > y * self.tan_half_fov_v for x, y, z in local_vertices): return False
        if all(z < -y * self.tan_half_fov_v for x, y, z in local_vertices): return False
        return True

    def get_frustum_objects(self, inputs: PerceptionInput) -> list:
        """
        Determines which nearby objects are strictly inside the camera frustum without noise.
        """
        collision_queue = inputs.get("collision_queue")
        agent = inputs.get("agent_state")
        world_objects = inputs.get("world_objects")

        nearby_objects = set()
        for i in range(collision_queue.getNumEntries()):
            hit_node = collision_queue.getEntry(i).getIntoNodePath()
            if hit_node.hasTag("obj_id"):
                nearby_objects.add(hit_node.getTag("obj_id"))

        if not nearby_objects:
            return []
            
        agent_pos = agent.position + np.array([0, 0, 2])
        pitch_rad = np.radians(agent.pitch)
        yaw_rad = np.radians(agent.yaw)
        
        fwd_x = -np.sin(yaw_rad) * np.cos(pitch_rad)
        fwd_y = np.cos(yaw_rad) * np.cos(pitch_rad)
        fwd_z = np.sin(pitch_rad)
        
        agent_fwd = np.array([fwd_x, fwd_y, fwd_z])
        agent_fwd = agent_fwd / np.linalg.norm(agent_fwd)
        
        global_up = np.array([0.0, 0.0, 1.0])
        agent_right = np.cross(agent_fwd, global_up)
        if np.linalg.norm(agent_right) > 0.001:
            agent_right = agent_right / np.linalg.norm(agent_right)
        else:
            agent_right = np.array([1.0, 0.0, 0.0]) 
            
        agent_up = np.cross(agent_right, agent_fwd)
        agent_up = agent_up / np.linalg.norm(agent_up)

        # Extract 2D AABBs of structural wall segments for line-of-sight occlusion checking
        wall_boxes = []
        for wid, wdata in world_objects.items():
            if self._is_structural_wall(wid):
                wc = wdata["center"]
                we = wdata["extensions"]
                wall_boxes.append((wc[0] - we[0], wc[0] + we[0], wc[1] - we[1], wc[1] + we[1]))

        frustum_objects = []
        for obj_id in nearby_objects:
            # Structural walls act as physical/optical occluders, not semantic furniture items
            if self._is_structural_wall(obj_id):
                continue
            obj_data = world_objects[obj_id]
            vertices = obj_data["vertices"]
            if self._is_aabb_in_frustum(vertices, agent_pos, agent_fwd, agent_right, agent_up):
                if wall_boxes:
                    obj_xy = np.array(obj_data["center"][:2])
                    # Prevent cross-room doorway leakage across 20m room partitions
                    if (int(agent_pos[0] // 20.0), int(agent_pos[1] // 20.0)) != (int(obj_xy[0] // 20.0), int(obj_xy[1] // 20.0)):
                        continue
                    if self._is_occluded_by_walls(agent_pos[:2], obj_xy, wall_boxes):
                        continue
                frustum_objects.append(obj_id)
        return frustum_objects

    def scan_environment(self, inputs: PerceptionInput) -> SemanticState:
        """
        Scans the environment and outputs a stochastic SemanticState.
        """
        frustum_objects = self.get_frustum_objects(inputs)
        if not frustum_objects:
            return SemanticState(visible_objects=set(), relations=set())

        visible_objects = []
        for obj_id in frustum_objects:
            # VLM Stochastic Object Drop
            if random.random() > self.object_drop_prob:
                visible_objects.append(obj_id)

        # 2. Extract Ground Truth Semantic Relations
        gt_semantic_state = self.gt_reasoner.compute_relations(visible_objects, inputs)

        # 3. Apply VLM Stochastic Noise to Relations
        noisy_relations = set()
        swap_map = {
            "left": "right",
            "right": "left",
            "on-top": "on-bottom",
            "on-bottom": "on-top",
            "over": "under",
            "under": "over",
            "front": "back",
            "back": "front"
        }

        for rel in gt_semantic_state.relations:
            # Random Relation Drop
            if random.random() < self.relation_drop_prob:
                continue
                
            # Random Relation Swap
            if random.random() < self.relation_swap_prob and rel.relation in swap_map:
                noisy_relations.add(SpatialRelation(rel.subject, swap_map[rel.relation], rel.target))
            else:
                noisy_relations.add(rel)

        return SemanticState(visible_objects=set(visible_objects), relations=noisy_relations)