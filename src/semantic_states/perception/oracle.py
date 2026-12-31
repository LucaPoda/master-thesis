"""Exact ground-truth qualitative cone sensor with optional 3D ray-AABB occlusion."""

from __future__ import annotations

import math
from typing import Any, Optional

from semantic_states.core.ports import OracleGeometryProvider
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    ImageDetection,
    Pose2D,
    Relation,
    View,
    VisualObservation,
)
from semantic_states.math.cone import make_image_detection, segment_intersects_aabb_3d


def _extract_gt_pose(backend_or_env: Any) -> Pose2D:
    if hasattr(backend_or_env, "get_gt_pose"):
        p = backend_or_env.get_gt_pose()
        if p is not None:
            return p
    if hasattr(backend_or_env, "get_pose"):
        return backend_or_env.get_pose()
    raise TypeError(f"Unsupported backend/env without pose getter: {type(backend_or_env)!r}")


class OracleQualitativeSensor:
    """Exact qualitative sensor matching the truncated-cone model with optional 3D occlusion."""

    def __init__(
        self,
        geometry: OracleGeometryProvider,
        occlusion_3d: bool = False,
        max_visible_objects: Optional[int] = None,
    ) -> None:
        self._geometry = geometry
        self.occlusion_3d = bool(occlusion_3d)
        self.max_visible_objects: Optional[int] = (
            max(2, int(max_visible_objects))
            if (max_visible_objects is not None and int(max_visible_objects) > 0)
            else None
        )
        self.last_visual: Optional[VisualObservation] = None
        self._vis_seq: int = 0

    @property
    def sensor_config(self) -> ConeSensorConfig:
        return self._geometry.get_sensor_config()

    @property
    def is_noisy(self) -> bool:
        return False

    def reset(self) -> None:
        self.last_visual = None
        self._vis_seq = 0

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

    def observe(self, backend: Any) -> View:
        pose = _extract_gt_pose(backend)
        objects = self._geometry.get_object_positions()
        cfg = self._geometry.get_sensor_config()
        sin_a = math.sin(cfg.alpha)
        cos_a = math.cos(cfg.alpha)
        use_linear_cone = cfg.alpha < (math.pi / 2.0 - 1e-9)

        occluders = list(self._geometry.get_occluder_aabbs_3d()) if self.occlusion_3d else []
        cam_pos = (pose.x, pose.y, self._geometry.get_camera_z())

        vis: list[str] = []
        dets: list[ImageDetection] = []
        for obj_id in sorted(objects):
            p = objects[obj_id]
            xb, yb = pose.to_body(p)
            rho = math.hypot(xb, yb)
            if not (cfg.r_min <= rho <= cfg.r_max):
                continue
            bearing = math.atan2(yb, xb)
            if cfg.alpha < math.pi - 1e-6:
                if use_linear_cone:
                    if (xb * sin_a - yb * cos_a) < 0.0 or (xb * sin_a + yb * cos_a) < 0.0:
                        continue
                else:
                    if abs(bearing) > cfg.alpha:
                        continue
            if self.occlusion_3d and occluders and self._is_occluded(obj_id, cam_pos, p, occluders):
                continue
            vis.append(obj_id)
            dets.append(make_image_detection(obj_id, bearing, rho, cfg))

        if self.max_visible_objects is not None and len(dets) > self.max_visible_objects:
            dets = sorted(dets, key=lambda d: (d.depth, d.obj_id))[: self.max_visible_objects]
            dets.sort(key=lambda d: d.obj_id)
            vis = [d.obj_id for d in dets]

        self._vis_seq += 1
        self.last_visual = VisualObservation(
            detections=tuple(dets),
            alpha=float(cfg.alpha),
            r_min=float(cfg.r_min),
            r_max=float(cfg.r_max),
            seq=self._vis_seq,
        )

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

    def observe_visual(self, backend: Any) -> VisualObservation:
        if self.last_visual is None:
            self.observe(backend)
        assert self.last_visual is not None
        return self.last_visual


__all__ = ["OracleQualitativeSensor"]
