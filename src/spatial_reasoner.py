import numpy as np
from typing import List
from interfaces import BaseSpatialReasoner
from core_types import PerceptionInput, SemanticState, SpatialRelation, AgentState


class GroundTruthSpatialReasoner(BaseSpatialReasoner):
    """
    Computes exact qualitative spatial relations based on ground-truth Cartesian geometry
    using directional QSR cones with angular/metric deadzones (Frank 1996; Freksa 1992).
    Acts strictly as the hidden oracle feeding VLMPerceptionSystem and post-hoc evaluation.
    """

    def __init__(self, near_threshold: float = 8.0, deadzone_deg: float = 2.5, deadzone_dist: float = 0.15):
        self.near_threshold = float(near_threshold)
        self.deadzone_deg = float(deadzone_deg)
        self.deadzone_dist = float(deadzone_dist)
        self._tan_deadzone = float(np.tan(np.radians(self.deadzone_deg)))

    def compute_relations(self, visible_objects: List[str], inputs: PerceptionInput) -> SemanticState:
        world_objects = inputs.get("world_objects")
        agent_state = inputs.get("agent_state")

        relations = set()

        for i in range(len(visible_objects)):
            for j in range(i + 1, len(visible_objects)):
                obj_a = visible_objects[i]
                obj_b = visible_objects[j]

                self._extract_relations(obj_a, obj_b, world_objects[obj_a], world_objects[obj_b], agent_state, relations)
                self._extract_relations(obj_b, obj_a, world_objects[obj_b], world_objects[obj_a], agent_state, relations)

        return SemanticState(visible_objects=set(visible_objects), relations=relations)

    def _extract_relations(
        self,
        a_id: str,
        b_id: str,
        data_a: dict,
        data_b: dict,
        agent: AgentState,
        relations: set,
    ):
        c_a = np.array(data_a["center"], dtype=float)
        e_a = np.array(data_a["extensions"], dtype=float)

        c_b = np.array(data_b["center"], dtype=float)
        e_b = np.array(data_b["extensions"], dtype=float)

        a_min, a_max = c_a - e_a, c_a + e_a
        b_min, b_max = c_b - e_b, c_b + e_b

        # 1. Proximity
        dist = float(np.linalg.norm(c_a - c_b))
        is_near = dist < self.near_threshold

        if is_near:
            relations.add(SpatialRelation(a_id, "near", b_id))

        # 2. Vertical Relations (gravity-aligned, view-invariant)
        overlap_x = bool((a_min[0] < b_max[0]) and (a_max[0] > b_min[0]))
        overlap_y = bool((a_min[1] < b_max[1]) and (a_max[1] > b_min[1]))

        z_tolerance = 0.1
        if overlap_x and overlap_y:
            if abs(a_min[2] - b_max[2]) <= z_tolerance:
                relations.add(SpatialRelation(a_id, "on-top", b_id))
            elif a_min[2] > b_max[2] + z_tolerance:
                relations.add(SpatialRelation(a_id, "over", b_id))

            if abs(a_max[2] - b_min[2]) <= z_tolerance:
                relations.add(SpatialRelation(a_id, "on-bottom", b_id))
            elif a_max[2] < b_min[2] - z_tolerance:
                relations.add(SpatialRelation(a_id, "under", b_id))

        # 3. Horizontal & Depth Egocentric Relations with QSR Cone Deadzone (full 6-DOF yaw/pitch/roll basis)
        if is_near:
            yaw_rad = np.radians(agent.yaw)
            pitch_rad = np.radians(getattr(agent, "pitch", 0.0))
            roll_rad = np.radians(getattr(agent, "roll", 0.0))

            if abs(pitch_rad) < 1e-9 and abs(roll_rad) < 1e-9:
                fwd = np.array([-np.sin(yaw_rad), np.cos(yaw_rad), 0.0], dtype=float)
                right = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=float)
            else:
                fwd = np.array([
                    -np.sin(yaw_rad) * np.cos(pitch_rad),
                    np.cos(yaw_rad) * np.cos(pitch_rad),
                    np.sin(pitch_rad),
                ], dtype=float)
                fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-9)
                global_up = np.array([0.0, 0.0, 1.0], dtype=float)
                right = np.cross(fwd, global_up)
                right = (right / np.linalg.norm(right)) if np.linalg.norm(right) > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=float)
                up = np.cross(right, fwd)
                up = up / max(float(np.linalg.norm(up)), 1e-9)
                if abs(roll_rad) > 1e-9:
                    cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))
                    right = right * cr - up * sr

            v_a = c_a - agent.position
            v_b = c_b - agent.position

            local_x_a = float(np.dot(v_a, right))
            local_y_a = float(np.dot(v_a, fwd))

            local_x_b = float(np.dot(v_b, right))
            local_y_b = float(np.dot(v_b, fwd))

            avg_depth = max(0.5 * (abs(local_y_a) + abs(local_y_b)), 1.0)
            horiz_deadzone = max(self.deadzone_dist, avg_depth * self._tan_deadzone)
            depth_deadzone = max(self.deadzone_dist, 0.5 * avg_depth * self._tan_deadzone)

            dx = local_x_a - local_x_b
            if dx < -horiz_deadzone:
                relations.add(SpatialRelation(a_id, "left", b_id))
            elif dx > horiz_deadzone:
                relations.add(SpatialRelation(a_id, "right", b_id))

            # Deictic occlusive depth convention: smaller forward distance = closer = "front"
            dy = local_y_a - local_y_b
            if dy < -depth_deadzone:
                relations.add(SpatialRelation(a_id, "front", b_id))
            elif dy > depth_deadzone:
                relations.add(SpatialRelation(a_id, "back", b_id))
