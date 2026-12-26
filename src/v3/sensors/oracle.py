"""Ground-truth qualitative cone sensor (v3.0) with optional 3D ray-AABB occlusion."""

from __future__ import annotations

import math

from v3.ports import OracleGeometryProvider, RobotEnv
from v3.types import IN_FRONT_OF, LEFT_OF, ConeSensorConfig, Relation, View


def segment_intersects_aabb_3d(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    min_xyz: tuple[float, float, float],
    max_xyz: tuple[float, float, float],
    t_lo: float = 0.02,
    t_hi: float = 0.98,
) -> bool:
    """3D Kay-Kajiya slab intersection test between segment p0->p1 and an AABB."""
    t_min, t_max = t_lo, t_hi
    for axis in range(3):
        d = p1[axis] - p0[axis]
        o = p0[axis]
        if abs(d) < 1e-12:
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


class OracleQualitativeSensor:
    """Exact qualitative sensor matching sslam.tex slide 22 with optional 3D occlusion."""

    def __init__(
        self,
        geometry: OracleGeometryProvider,
        occlusion_3d: bool = False,
    ) -> None:
        self._geometry = geometry
        self.occlusion_3d = bool(occlusion_3d)

    @property
    def sensor_config(self) -> ConeSensorConfig:
        return self._geometry.get_sensor_config()

    def _is_occluded(
        self,
        obj_id: str,
        cam_pos: tuple[float, float, float],
        obj_xy: tuple[float, float],
        occluders: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    ) -> bool:
        target_z = cam_pos[2]
        for occ_id, mn, mx in occluders:
            if occ_id == obj_id:
                target_z = 0.5 * (mn[2] + mx[2])
                break
        target = (obj_xy[0], obj_xy[1], target_z)
        for occ_id, mn, mx in occluders:
            if occ_id == obj_id:
                continue
            if segment_intersects_aabb_3d(cam_pos, target, mn, mx):
                return True
        return False

    def observe(self, env: RobotEnv) -> View:
        pose = env.get_pose()
        objects = self._geometry.get_object_positions()
        cfg = self._geometry.get_sensor_config()
        sin_a = math.sin(cfg.alpha)
        cos_a = math.cos(cfg.alpha)
        use_linear_cone = cfg.alpha < (math.pi / 2.0 - 1e-9)

        occluders = list(self._geometry.get_occluder_aabbs_3d()) if self.occlusion_3d else []
        cam_pos = (pose.x, pose.y, self._geometry.get_camera_z())

        vis: list[str] = []
        for obj_id in sorted(objects):
            p = objects[obj_id]
            xb, yb = pose.to_body(p)
            rho = math.hypot(xb, yb)
            if not (cfg.r_min <= rho <= cfg.r_max):
                continue
            if cfg.alpha < math.pi - 1e-6:
                if use_linear_cone:
                    if (xb * sin_a - yb * cos_a) < 0.0 or (xb * sin_a + yb * cos_a) < 0.0:
                        continue
                else:
                    if abs(math.atan2(yb, xb)) > cfg.alpha:
                        continue
            if self.occlusion_3d and occluders and self._is_occluded(obj_id, cam_pos, p, occluders):
                continue
            vis.append(obj_id)

        rels: set[Relation] = set()
        qx, qy = pose.x, pose.y
        for i, a in enumerate(vis):
            pa = objects[a]
            da2 = (qx - pa[0]) ** 2 + (qy - pa[1]) ** 2
            for b in vis[i + 1 :]:
                pb = objects[b]
                db2 = (qx - pb[0]) ** 2 + (qy - pb[1]) ** 2
                cross = (pb[0] - pa[0]) * (qy - pa[1]) - (pb[1] - pa[1]) * (qx - pa[0])
                if cross < 0.0:
                    rels.add(Relation(LEFT_OF, a, b))
                elif cross > 0.0:
                    rels.add(Relation(LEFT_OF, b, a))
                if db2 > da2:
                    rels.add(Relation(IN_FRONT_OF, a, b))
                elif da2 > db2:
                    rels.add(Relation(IN_FRONT_OF, b, a))

        return View(frozenset(vis), frozenset(rels))
