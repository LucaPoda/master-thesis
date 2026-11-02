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
        
        # VLM Noise Parameters
        self.object_drop_prob = 0.1  # 10% chance to drop a visible object
        self.relation_drop_prob = 0.15 # 15% chance to drop a valid spatial relation
        self.relation_swap_prob = 0.05 # 5% chance to swap left/right or over/under

        self.gt_reasoner = GroundTruthSpatialReasoner()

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

        frustum_objects = []
        for obj_id in nearby_objects:
            obj_data = world_objects[obj_id]
            vertices = obj_data["vertices"]
            if self._is_aabb_in_frustum(vertices, agent_pos, agent_fwd, agent_right, agent_up):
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
            "on-top": "under",
            "under": "on-top",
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