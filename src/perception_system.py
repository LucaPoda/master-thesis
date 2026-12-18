import math
import random
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import numpy as np

from interfaces import BasePerceptionSystem
from core_types import PerceptionInput, SemanticState, SpatialRelation
from qsr_ontology import ANTIPODAL_SWAP_MAP
from spatial_reasoner import GroundTruthSpatialReasoner


_SWAP_MAP = ANTIPODAL_SWAP_MAP

# Vertical offset from agent.position.z (1.50 m spawn) to optical camera center (1.60 m total, < 3.0 m wall height)
CAMERA_Z_OFFSET = 0.10

_PERSPECTIVE_2D_CONFUSION = {
    "back": "over",
    "front": "under",
}

_CONTACT_SUSPENSION_CONFUSION = {
    "on-top": "over",
    "over": "on-top",
    "on-bottom": "under",
    "under": "on-bottom",
}

_COOCCURRENCE_PRIORS: Dict[str, str] = {
    "TABLE": "GHOST_CUP",
    "FLOOR": "GHOST_CHAIR",
    "WALL_OBJ": "GHOST_LAMP",
    "P": "GHOST_BOX",
    "DESK": "GHOST_LAPTOP",
}


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, p))
    return math.log(p / (1.0 - p))


def _category_prefix(obj_id: str) -> str:
    if "_" in obj_id:
        parts = obj_id.split("_")
        if parts[0] == "WALL" and len(parts) > 1 and parts[1] == "OBJ":
            return "WALL_OBJ"
        return parts[0]
    return "".join(ch for ch in obj_id if ch.isalpha()) or obj_id


class VLMPerceptionSystem(BasePerceptionSystem):
    """
    Scientifically grounded symbolic-spatial Vision-Language Model (VLM) simulator.

    Capabilities:
      1. 6-plane optical frustum culling + 3D ray-AABB occlusion against walls AND solid furniture
         (no hardcoded 20m room-grid cut: open doorways allow natural cross-room visibility).
      2. Heteroscedastic geometric dropout (angular area, FOV eccentricity, visibility fraction, motion blur)
         and Gaussian collinearity relation swap (Liu et al., TACL 2023).
      3. False Positive object hallucinations: transient i.i.d. + Markovian co-occurrence bursts
         (Gilbert-Elliott chain; Rohrbach et al. 2018 CHAIR, Li et al. 2023 POPE, Zhou et al. 2024 LURE).
      4. Full relational hallucinations: spurious 2D projection edges (R-Bench / HallusionBench),
         subject-object role-binding swaps (ARO / Winoground), 2D/3D perspective confusion (back <-> over),
         contact/suspension confusion (on-top <-> over), and intra-frame conflicts/cycles.
      5. Post-occlusion ID switches, overconfident Beta confidence scores, and asynchronous
         inference rate (1-10 Hz) + delivery latency queue.
    """

    def __init__(
        self,
        sensor_config: Optional[Dict[str, Any]] = None,
        preset_override: Optional[str] = None,
        vlm_rate_hz_override: Optional[float] = None,
        latency_ms_override: Optional[float] = None,
        emit_confidences_override: Optional[bool] = None,
    ):
        cfg = sensor_config or {}
        self.fov_h_deg = float(cfg.get("fov_horizontal", 90.0))
        self.fov_v_deg = float(cfg.get("fov_vertical", 60.0))
        self.half_fov_h_deg = self.fov_h_deg / 2.0
        self.tan_half_fov_h = float(np.tan(np.radians(self.fov_h_deg) / 2.0))
        self.tan_half_fov_v = float(np.tan(np.radians(self.fov_v_deg) / 2.0))
        self.max_range = float(cfg.get("max_range", 0.0))

        vlm_cfg = cfg.get("vlm_simulation", {})
        self.preset_name = preset_override or vlm_cfg.get("preset", "nominal")
        presets = vlm_cfg.get("presets", {})
        default_zero = (self.preset_name == "ideal")
        p_cfg = dict(presets.get(self.preset_name, {}))

        # Backward compatibility if legacy flat keys are provided in sensor_config
        self.object_drop_base = float(p_cfg.get("object_drop_base", 0.0 if default_zero else cfg.get("object_drop_prob", 0.06)))
        self.fov_edge_drop_gain = float(p_cfg.get("fov_edge_drop_gain", 0.0 if default_zero else (0.18 if "vlm_simulation" in cfg else 0.0)))
        self.angular_area_decay = float(p_cfg.get("angular_area_decay", 0.0 if default_zero else (0.008 if "vlm_simulation" in cfg else 0.0)))
        self.motion_blur_gain = float(p_cfg.get("motion_blur_gain", 0.0 if default_zero else (0.0012 if "vlm_simulation" in cfg else 0.0)))

        self.relation_drop_prob = float(p_cfg.get("relation_drop_prob", 0.0 if default_zero else cfg.get("relation_drop_prob", 0.12)))
        self.relation_swap_base = float(p_cfg.get("relation_swap_base", 0.0 if default_zero else cfg.get("relation_swap_prob", 0.03)))
        self.collinear_sigma_deg = float(p_cfg.get("collinear_sigma_deg", 0.0 if default_zero else (4.0 if "vlm_simulation" in cfg else 0.0)))

        self.fp_iid_prob = float(p_cfg.get("fp_iid_prob", 0.0 if default_zero else (0.04 if "vlm_simulation" in cfg else 0.0)))
        self.fp_cooccur_enter = float(p_cfg.get("fp_cooccur_enter", 0.0 if default_zero else (0.05 if "vlm_simulation" in cfg else 0.0)))
        self.fp_cooccur_stay = float(p_cfg.get("fp_cooccur_stay", 0.0 if default_zero else (0.60 if "vlm_simulation" in cfg else 0.0)))

        self.relation_fp_prob = float(p_cfg.get("relation_fp_prob", 0.0 if default_zero else (0.05 if "vlm_simulation" in cfg else 0.0)))
        self.role_swap_prob = float(p_cfg.get("role_swap_prob", 0.0 if default_zero else (0.04 if "vlm_simulation" in cfg else 0.0)))
        self.perspective_2d_confusion_prob = float(p_cfg.get("perspective_2d_confusion_prob", 0.0 if default_zero else (0.04 if "vlm_simulation" in cfg else 0.0)))
        self.contact_suspension_confusion_prob = float(p_cfg.get("contact_suspension_confusion_prob", 0.0 if default_zero else (0.05 if "vlm_simulation" in cfg else 0.0)))
        self.intra_frame_conflict_prob = float(p_cfg.get("intra_frame_conflict_prob", 0.0 if default_zero else (0.04 if "vlm_simulation" in cfg else 0.0)))
        self.id_switch_prob = float(p_cfg.get("id_switch_prob", 0.0 if default_zero else (0.02 if "vlm_simulation" in cfg else 0.0)))
        self.overconfidence_temp = float(p_cfg.get("overconfidence_temp", 1.0 if default_zero else (1.8 if "vlm_simulation" in cfg else 1.0)))

        # Keep legacy attribute aliases for compatibility
        self.object_drop_prob = self.object_drop_base
        self.relation_swap_prob = self.relation_swap_base

        self.vlm_rate_hz = float(vlm_rate_hz_override if vlm_rate_hz_override is not None else vlm_cfg.get("vlm_rate_hz", 10.0))
        self.latency_ms = float(latency_ms_override if latency_ms_override is not None else vlm_cfg.get("latency_ms", 0.0))
        self.occlusion_3d = bool(vlm_cfg.get("occlusion_3d", True))
        self.emit_confidences = bool(
            emit_confidences_override if emit_confidences_override is not None else vlm_cfg.get("emit_confidences", True)
        )
        tp_b = p_cfg.get("tp_beta", vlm_cfg.get("tp_beta", (8.0, 2.0)))
        fp_b = p_cfg.get("fp_beta", vlm_cfg.get("fp_beta", (3.2, 4.5)))
        self.tp_beta = (float(tp_b[0]), float(tp_b[1]))
        self.fp_beta = (float(fp_b[0]), float(fp_b[1]))

        deadzone_deg = float(vlm_cfg.get("deadzone_deg", 2.5))
        deadzone_dist = float(vlm_cfg.get("deadzone_dist", 0.15))
        self.gt_reasoner = GroundTruthSpatialReasoner(deadzone_deg=deadzone_deg, deadzone_dist=deadzone_dist)

        # Stateful Markovian / temporal simulation buffers
        self._cooccur_active: Dict[str, str] = {}
        self._prev_visible: Set[str] = set()
        self._ever_seen: Set[str] = set()
        self._fp_counter: int = 0
        self._sim_clock: float = 0.0
        self._last_sample_time: float = -1e9
        self._latency_queue: Deque[Tuple[float, SemanticState]] = deque()
        self._last_delivered_state: SemanticState = SemanticState()

    def reset(self) -> None:
        self._cooccur_active.clear()
        self._prev_visible.clear()
        self._ever_seen.clear()
        self._fp_counter = 0
        self._sim_clock = 0.0
        self._last_sample_time = -1e9
        self._latency_queue.clear()
        self._last_delivered_state = SemanticState()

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
        max_y: float,
    ) -> bool:
        """2D Liang-Barsky slab intersection test between p0->p1 and [min_x, max_x] x [min_y, max_y]."""
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        t_min, t_max = 0.02, 0.98
        for p, q_min, q_max in (
            (dx, min_x - float(p0[0]), max_x - float(p0[0])),
            (dy, min_y - float(p0[1]), max_y - float(p0[1])),
        ):
            if abs(p) < 1e-9:
                if q_min > 0.0 or q_max < 0.0:
                    return False
            else:
                t1, t2 = q_min / p, q_max / p
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False
        return True

    @staticmethod
    def _segment_intersects_aabb_3d(
        p0: np.ndarray,
        p1: np.ndarray,
        min_xyz: Tuple[float, float, float],
        max_xyz: Tuple[float, float, float],
    ) -> bool:
        """3D Kay-Kajiya / Liang-Barsky slab intersection test between segment p0->p1 and 3D AABB."""
        t_min, t_max = 0.02, 0.98
        for axis in range(3):
            d = float(p1[axis] - p0[axis])
            o = float(p0[axis])
            if abs(d) < 1e-9:
                if o < min_xyz[axis] or o > max_xyz[axis]:
                    return False
            else:
                t1 = (min_xyz[axis] - o) / d
                t2 = (max_xyz[axis] - o) / d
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

    def _compute_visibility_fraction_3d(
        self,
        cam_pos: np.ndarray,
        obj_id: str,
        obj_data: Dict[str, Any],
        occluder_aabbs_3d: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]],
    ) -> float:
        """
        Casts 5 3D visibility rays (center + 4 spread sample points) from camera to object
        against walls and solid furniture AABBs. Returns visibility fraction in [0.0, 1.0].
        """
        c = np.array(obj_data["center"], dtype=float)
        e = np.array(obj_data["extensions"], dtype=float)
        sample_points = [
            c,
            c + np.array([0.75 * e[0], 0.0, 0.5 * e[2]]),
            c + np.array([-0.75 * e[0], 0.0, 0.5 * e[2]]),
            c + np.array([0.0, 0.75 * e[1], 0.5 * e[2]]),
            c + np.array([0.0, -0.75 * e[1], -0.4 * e[2]]),
        ]
        unblocked = 0
        for pt in sample_points:
            blocked = False
            for occ_id, mn, mx in occluder_aabbs_3d:
                if occ_id == obj_id:
                    continue
                if self._segment_intersects_aabb_3d(cam_pos, pt, mn, mx):
                    blocked = True
                    break
            if not blocked:
                unblocked += 1
        return unblocked / float(len(sample_points))

    def _is_aabb_in_frustum(
        self,
        vertices: list,
        agent_pos: np.ndarray,
        agent_fwd: np.ndarray,
        agent_right: np.ndarray,
        agent_up: np.ndarray,
    ) -> bool:
        local_vertices = []
        for v in vertices:
            vec = v - agent_pos
            y = float(np.dot(vec, agent_fwd))
            x = float(np.dot(vec, agent_right))
            z = float(np.dot(vec, agent_up))
            local_vertices.append((x, y, z))

        if all(y <= 0 for x, y, z in local_vertices):
            return False
        if self.max_range > 0 and all(y > self.max_range for x, y, z in local_vertices):
            return False
        if all(x > y * self.tan_half_fov_h for x, y, z in local_vertices):
            return False
        if all(x < -y * self.tan_half_fov_h for x, y, z in local_vertices):
            return False
        if all(z > y * self.tan_half_fov_v for x, y, z in local_vertices):
            return False
        if all(z < -y * self.tan_half_fov_v for x, y, z in local_vertices):
            return False
        return True

    def _camera_basis(self, agent) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cam_pos = agent.position + np.array([0.0, 0.0, CAMERA_Z_OFFSET], dtype=float)
        pitch_rad = np.radians(agent.pitch)
        yaw_rad = np.radians(agent.yaw)

        fwd = np.array([
            -np.sin(yaw_rad) * np.cos(pitch_rad),
            np.cos(yaw_rad) * np.cos(pitch_rad),
            np.sin(pitch_rad),
        ], dtype=float)
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-9)

        global_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(fwd, global_up)
        if np.linalg.norm(right) > 0.001:
            right = right / np.linalg.norm(right)
        else:
            right = np.array([1.0, 0.0, 0.0], dtype=float)

        up = np.cross(right, fwd)
        up = up / max(float(np.linalg.norm(up)), 1e-9)

        roll_rad = np.radians(getattr(agent, "roll", 0.0))
        if abs(roll_rad) > 1e-9:
            cr, sr = math.cos(roll_rad), math.sin(roll_rad)
            right_r = right * cr - up * sr
            up_r = right * sr + up * cr
            right, up = right_r, up_r

        return cam_pos, fwd, right, up

    def get_frustum_objects_with_visibility(self, inputs: PerceptionInput) -> Dict[str, float]:
        """
        Determines which nearby objects are visible inside the 3D camera frustum with
        realistic 3D wall + solid furniture occlusion (NO hardcoded 20m room-grid cut).
        Returns {obj_id: visibility_fraction in (0, 1]}.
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
            return {}

        cam_pos, agent_fwd, agent_right, agent_up = self._camera_basis(agent)

        # Build 3D occluders: all structural walls + solid furniture volumes
        occluders_3d: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]] = []
        for oid, odata in world_objects.items():
            oc = odata["center"]
            oe = odata["extensions"]
            is_wall = self._is_structural_wall(oid)
            is_solid_furniture = (not is_wall) and (not oid.startswith("ONTOP_")) and (not oid.startswith("WALL_OBJ_"))
            if is_wall or (self.occlusion_3d and is_solid_furniture):
                mn = (float(oc[0] - oe[0]), float(oc[1] - oe[1]), float(oc[2] - oe[2]))
                mx = (float(oc[0] + oe[0]), float(oc[1] + oe[1]), float(oc[2] + oe[2]))
                occluders_3d.append((oid, mn, mx))

        visible_vis: Dict[str, float] = {}
        for obj_id in nearby_objects:
            if self._is_structural_wall(obj_id):
                continue
            obj_data = world_objects[obj_id]
            vertices = obj_data["vertices"]
            if self._is_aabb_in_frustum(vertices, cam_pos, agent_fwd, agent_right, agent_up):
                if occluders_3d:
                    vis_frac = self._compute_visibility_fraction_3d(cam_pos, obj_id, obj_data, occluders_3d)
                    if vis_frac <= 0.0:
                        continue
                else:
                    vis_frac = 1.0
                visible_vis[obj_id] = vis_frac
        return visible_vis

    def get_frustum_objects(self, inputs: PerceptionInput) -> List[str]:
        """Returns the list of strictly visible frustum objects without VLM noise."""
        return list(self.get_frustum_objects_with_visibility(inputs).keys())

    def compute_object_drop_prob(
        self,
        dist: float,
        area: float,
        abs_angle_deg: float,
        visibility_frac: float = 1.0,
        ang_speed_deg_s: float = 0.0,
    ) -> float:
        """
        Heteroscedastic object dropout probability depending on inverse angular diameter
        (dist / sqrt(area)), FOV edge eccentricity, partial 3D occlusion, and rotational motion blur.
        """
        if self.object_drop_base <= 0.0 and self.fov_edge_drop_gain <= 0.0 and self.angular_area_decay <= 0.0:
            return 0.0
        ecc = min(1.0, abs_angle_deg / max(self.half_fov_h_deg, 1.0))
        inv_ang_diameter = dist / math.sqrt(max(area, 0.25))
        area_factor = math.exp(-self.angular_area_decay * inv_ang_diameter)
        edge_factor = max(0.05, 1.0 - self.fov_edge_drop_gain * (ecc ** 4))
        blur_factor = math.exp(-self.motion_blur_gain * abs(ang_speed_deg_s))
        vis_factor = max(0.20, math.sqrt(max(0.0, visibility_frac)))
        p_detect = (1.0 - self.object_drop_base) * vis_factor * area_factor * edge_factor * blur_factor
        return float(max(0.0, min(0.95, 1.0 - p_detect)))

    def compute_collinear_swap_prob(self, delta_angle_deg: float) -> float:
        """Gaussian collinearity swap probability (peaks near 0 deg separation, decays to base rate)."""
        if self.relation_swap_base <= 0.0 and self.collinear_sigma_deg <= 0.0:
            return 0.0
        if self.collinear_sigma_deg <= 1e-6:
            return self.relation_swap_base
        gauss = math.exp(-0.5 * (delta_angle_deg / self.collinear_sigma_deg) ** 2)
        return float(min(0.50, self.relation_swap_base + (0.50 - self.relation_swap_base) * gauss))

    def _sample_confidence(self, is_true_positive: bool) -> float:
        """Samples a realistic VLM confidence distorted by overconfidence temperature."""
        if is_true_positive:
            base = random.betavariate(self.tp_beta[0], self.tp_beta[1])
        else:
            base = random.betavariate(self.fp_beta[0], self.fp_beta[1])
        if self.overconfidence_temp == 1.0:
            return float(round(base, 4))
        overconf = _sigmoid(_logit(base) * self.overconfidence_temp)
        return float(round(max(0.05, min(0.99, overconf)), 4))

    def _scan_instantaneous(self, inputs: PerceptionInput, capture_time: float) -> SemanticState:
        """Generates one instantaneous stochastic VLM SemanticState with full symbolic-spatial errors."""
        vis_map = self.get_frustum_objects_with_visibility(inputs)
        if not vis_map:
            self._cooccur_active.clear()
            self._prev_visible.clear()
            return SemanticState(visible_objects=set(), relations=set(), capture_timestamp=capture_time)

        agent = inputs.get("agent_state")
        world_objects = inputs.get("world_objects")
        cam_pos, agent_fwd, agent_right, _ = self._camera_basis(agent)
        ang_speed = float(inputs.get("angular_speed_deg_s")) if inputs.has("angular_speed_deg_s") else 0.0

        # Precompute horizontal bearing angles & distances for heteroscedastic noise
        bearings_deg: Dict[str, float] = {}
        distances: Dict[str, float] = {}
        areas: Dict[str, float] = {}
        for oid in vis_map:
            c = np.array(world_objects[oid]["center"], dtype=float)
            e = np.array(world_objects[oid]["extensions"], dtype=float)
            vec = c - cam_pos
            lx = float(np.dot(vec, agent_right))
            ly = max(float(np.dot(vec, agent_fwd)), 0.1)
            bearings_deg[oid] = float(np.degrees(math.atan2(lx, ly)))
            distances[oid] = float(np.linalg.norm(vec))
            areas[oid] = float(4.0 * max(e[0] * e[2], e[1] * e[2], e[0] * e[1], 0.1))

        # 1. Heteroscedastic Object Dropout
        surviving_true: List[str] = []
        obj_confs: Dict[str, float] = {}
        for oid, vis_frac in vis_map.items():
            p_drop = self.compute_object_drop_prob(
                dist=distances[oid],
                area=areas[oid],
                abs_angle_deg=abs(bearings_deg[oid]),
                visibility_frac=vis_frac,
                ang_speed_deg_s=ang_speed,
            )
            if random.random() >= p_drop:
                surviving_true.append(oid)
                obj_confs[oid] = self._sample_confidence(is_true_positive=True)

        # 2. Post-Occlusion ID Switch (same category prefix re-entering view)
        id_remap: Dict[str, str] = {}
        if self.id_switch_prob > 0.0 and len(surviving_true) >= 2:
            for oid in list(surviving_true):
                reappeared = (oid in self._ever_seen) and (oid not in self._prev_visible)
                if reappeared and random.random() < self.id_switch_prob:
                    pref = _category_prefix(oid)
                    same_cat = [other for other in surviving_true if other != oid and _category_prefix(other) == pref]
                    if same_cat:
                        partner = random.choice(same_cat)
                        id_remap[oid] = partner
                        id_remap[partner] = oid

        emitted_objects: Set[str] = set()
        for oid in surviving_true:
            mapped = id_remap.get(oid, oid)
            emitted_objects.add(mapped)
            obj_confs[mapped] = obj_confs.get(oid, self._sample_confidence(True))

        # 3. Ground Truth Relations on Surviving Objects (mapped through any ID switch)
        gt_sub_state = self.gt_reasoner.compute_relations(surviving_true, inputs)

        noisy_relations: Set[SpatialRelation] = set()
        rel_confs: Dict[SpatialRelation, float] = {}

        for rel in gt_sub_state.relations:
            # 3a. Relation Dropout
            if random.random() < self.relation_drop_prob:
                continue

            sub = id_remap.get(rel.subject, rel.subject)
            tgt = id_remap.get(rel.target, rel.target)
            pred = rel.relation
            is_tp = True

            # 3b. Heteroscedastic Collinear Swap (for horizontal/depth) or base swap
            if pred in ("left", "right", "front", "back"):
                d_ang = abs(bearings_deg.get(rel.subject, 0.0) - bearings_deg.get(rel.target, 0.0))
                p_swap = self.compute_collinear_swap_prob(d_ang)
            else:
                p_swap = self.relation_swap_base

            if random.random() < p_swap and pred in _SWAP_MAP:
                pred = _SWAP_MAP[pred]
                is_tp = False
            elif random.random() < self.role_swap_prob and pred != "near":
                # 3c. ARO/Winoground Subject-Object Role-Binding Swap: (A, r, B) -> (B, r, A)
                sub, tgt = tgt, sub
                is_tp = False
            elif pred in _PERSPECTIVE_2D_CONFUSION and random.random() < self.perspective_2d_confusion_prob:
                # 3d. 2D/3D Perspective Confusion (back -> over, front -> under)
                pred = _PERSPECTIVE_2D_CONFUSION[pred]
                is_tp = False
            elif pred in _CONTACT_SUSPENSION_CONFUSION and random.random() < self.contact_suspension_confusion_prob:
                # 3e. Contact vs Suspension Confusion (on-top <-> over)
                pred = _CONTACT_SUSPENSION_CONFUSION[pred]
                is_tp = False

            new_rel = SpatialRelation(sub, pred, tgt)
            noisy_relations.add(new_rel)
            rel_confs[new_rel] = self._sample_confidence(is_true_positive=is_tp)

            # 3f. Intra-Frame Self-Contradiction Injection
            if self.intra_frame_conflict_prob > 0.0 and pred in _SWAP_MAP and random.random() < self.intra_frame_conflict_prob:
                contra_rel = SpatialRelation(sub, _SWAP_MAP[pred], tgt)
                noisy_relations.add(contra_rel)
                rel_confs[contra_rel] = self._sample_confidence(is_true_positive=False)

        # 4. Spurious 2D Projection Relations (R-Bench / HallusionBench)
        if self.relation_fp_prob > 0.0 and len(surviving_true) >= 2:
            for i in range(len(surviving_true)):
                for j in range(i + 1, len(surviving_true)):
                    oa, ob = surviving_true[i], surviving_true[j]
                    if abs(bearings_deg[oa] - bearings_deg[ob]) < 8.0 and random.random() < self.relation_fp_prob:
                        sa, sb = id_remap.get(oa, oa), id_remap.get(ob, ob)
                        spurious_pred = random.choice(("near", "on-top"))
                        sp_rel = SpatialRelation(sa, spurious_pred, sb)
                        if sp_rel not in noisy_relations:
                            noisy_relations.add(sp_rel)
                            rel_confs[sp_rel] = self._sample_confidence(is_true_positive=False)

        # 5. False Positive Object Hallucinations: i.i.d. Transient + Markovian Co-Occurrence (POPE/LURE)
        # 5a. Transient i.i.d. FP
        if self.fp_iid_prob > 0.0 and random.random() < self.fp_iid_prob:
            self._fp_counter += 1
            ghost_id = f"GHOST_TRANSIENT_{self._fp_counter}"
            emitted_objects.add(ghost_id)
            obj_confs[ghost_id] = self._sample_confidence(is_true_positive=False)

        # 5b. Markovian Co-Occurrence FP (Gilbert-Elliott chain tied to visible trigger objects)
        if self.fp_cooccur_enter > 0.0 or self.fp_cooccur_stay > 0.0:
            # Prune triggers that left the frustum
            for trig in list(self._cooccur_active.keys()):
                if trig not in emitted_objects:
                    del self._cooccur_active[trig]

            for oid in list(emitted_objects):
                if oid.startswith("GHOST_"):
                    continue
                pref = _category_prefix(oid)
                ghost_prefix = _COOCCURRENCE_PRIORS.get(pref)
                if not ghost_prefix:
                    continue
                if oid in self._cooccur_active:
                    if random.random() < self.fp_cooccur_stay:
                        gid = self._cooccur_active[oid]
                        emitted_objects.add(gid)
                        obj_confs[gid] = self._sample_confidence(is_true_positive=False)
                        grel = SpatialRelation(gid, "near", oid)
                        noisy_relations.add(grel)
                        rel_confs[grel] = self._sample_confidence(is_true_positive=False)
                    else:
                        del self._cooccur_active[oid]
                else:
                    if random.random() < self.fp_cooccur_enter:
                        gid = f"{ghost_prefix}_{oid}"
                        self._cooccur_active[oid] = gid
                        emitted_objects.add(gid)
                        obj_confs[gid] = self._sample_confidence(is_true_positive=False)
                        grel = SpatialRelation(gid, "near", oid)
                        noisy_relations.add(grel)
                        rel_confs[grel] = self._sample_confidence(is_true_positive=False)

        self._ever_seen.update(surviving_true)
        self._prev_visible = set(surviving_true)

        return SemanticState(
            visible_objects=emitted_objects,
            relations=noisy_relations,
            object_confidences=obj_confs if self.emit_confidences else {},
            relation_confidences=rel_confs if self.emit_confidences else {},
            capture_timestamp=capture_time,
        )

    def scan_environment(self, inputs: PerceptionInput) -> SemanticState:
        """
        Scans the environment respecting configured VLM inference frequency (vlm_rate_hz)
        and asynchronous delivery latency (latency_ms).
        """
        dt = float(inputs.get("dt")) if inputs.has("dt") else 0.1
        if inputs.has("sim_time"):
            now = float(inputs.get("sim_time"))
            self._sim_clock = now
        else:
            now = self._sim_clock
            self._sim_clock += dt

        sample_period = (1.0 / self.vlm_rate_hz) if self.vlm_rate_hz > 0 else 0.0
        latency_s = max(0.0, self.latency_ms / 1000.0)

        # Synchronous zero-latency 10 Hz fast path
        if latency_s <= 1e-6 and sample_period <= dt + 1e-6:
            state = self._scan_instantaneous(inputs, capture_time=now)
            self._last_sample_time = now
            self._last_delivered_state = state
            return state

        # Asynchronous sampling + latency queue
        if (now - self._last_sample_time) >= sample_period - 1e-6:
            sampled = self._scan_instantaneous(inputs, capture_time=now)
            self._last_sample_time = now
            self._latency_queue.append((now + latency_s, sampled))

        while self._latency_queue and self._latency_queue[0][0] <= now + 1e-6:
            _, ready_state = self._latency_queue.popleft()
            self._last_delivered_state = ready_state

        return self._last_delivered_state
