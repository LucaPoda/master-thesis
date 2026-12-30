"""Configurable wall-distance-aware noisy QualitativeSensor wrapper (v3.1-B).

Lives strictly in the sensor layer (alongside OracleQualitativeSensor). Core metric-free
modules and agents never read ground-truth views or diagnostic counters from this wrapper.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np

from v3.config import NoiseProfileCfg
from v3.ports import OracleGeometryProvider, RobotEnv
from v3.sensors.oracle import OracleQualitativeSensor, make_image_detection
from v3.types import IN_FRONT_OF, LEFT_OF, ImageDetection, Relation, View, VisualObservation


class NoisyQualitativeSensor:
    """Wraps OracleQualitativeSensor with wall-distance-dependent perception noise.

    Models:
      - FOV-edge visibility dropout/flickering near g_max, g_min, g_+, g_-,
      - false-positive object hallucinations outside FOV,
      - relation flips concentrated near h_L=0 and h_F=0,
      - dropped pairwise relations,
      - reduced frame rate (sample-and-hold) & FIFO observation latency.
    """

    def __init__(
        self,
        geometry: OracleGeometryProvider,
        profile: NoiseProfileCfg,
        *,
        occlusion_3d: bool = False,
        seed: int = 0,
        max_visible_objects: Optional[int] = None,
    ) -> None:
        self._geometry = geometry
        self.max_visible_objects: Optional[int] = (
            max(2, int(max_visible_objects))
            if (max_visible_objects is not None and int(max_visible_objects) > 0)
            else None
        )
        self._oracle = OracleQualitativeSensor(
            geometry, occlusion_3d=occlusion_3d, max_visible_objects=self.max_visible_objects
        )
        self.profile = profile
        self.is_noisy: bool = not profile.is_exact
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        self._step = 0
        self.sample_seq: int = 0
        self._last_sampled: Optional[View] = None
        self._queue: deque[View] = deque()
        self._last_sampled_visual: Optional[VisualObservation] = None
        self._vis_queue: deque[VisualObservation] = deque()
        self.last_visual: Optional[VisualObservation] = None
        self.last_gt_view: Optional[View] = None
        self.last_raw_view: Optional[View] = None
        if self.profile.depth_scale_bias_std > 0.0:
            self._depth_scale = float(np.clip(1.0 + self._rng.normal(0.0, self.profile.depth_scale_bias_std), 0.70, 1.35))
        else:
            self._depth_scale = 1.0

        # Telemetry / ablation diagnostics (never consumed by agent logic)
        self.n_obs: int = 0
        self.n_misses: int = 0
        self.n_fp: int = 0
        self.n_flips_left: int = 0
        self.n_flips_front: int = 0
        self.n_rel_drops: int = 0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._step = 0
        self.sample_seq = 0
        self._last_sampled = None
        self._queue.clear()
        self._last_sampled_visual = None
        self._vis_queue.clear()
        self.last_visual = None
        self.last_gt_view = None
        self.last_raw_view = None
        if self.profile.depth_scale_bias_std > 0.0:
            self._depth_scale = float(np.clip(1.0 + self._rng.normal(0.0, self.profile.depth_scale_bias_std), 0.70, 1.35))
        else:
            self._depth_scale = 1.0
        self.n_obs = 0
        self.n_misses = 0
        self.n_fp = 0
        self.n_flips_left = 0
        self.n_flips_front = 0
        self.n_rel_drops = 0

    def _fov_miss_prob(self, pose: Any, obj_xy: tuple[float, float]) -> float:
        cfg = self._geometry.get_sensor_config()
        xb, yb = pose.to_body(obj_xy)
        rho = math.hypot(xb, yb)
        d_rmin = max(0.0, rho - cfg.r_min)
        d_rmax = max(0.0, cfg.r_max - rho)
        margin_m = max(self.profile.fov_margin_m, 1e-6)
        min_norm = min(d_rmin / margin_m, d_rmax / margin_m)
        if cfg.alpha < math.pi - 1e-6:
            bearing = abs(math.atan2(yb, xb))
            d_ang = max(0.0, cfg.alpha - bearing)
            margin_rad = max(self.profile.fov_margin_rad, 1e-6)
            min_norm = min(min_norm, d_ang / margin_rad)
        p_b = float(self.profile.p_miss_base)
        p_e = float(self.profile.p_miss_edge)
        p = p_b + (p_e - p_b) * math.exp(-min_norm)
        return max(0.0, min(1.0, p))

    def _pair_wall_distances(
        self,
        pose: Any,
        pa: tuple[float, float],
        pb: tuple[float, float],
    ) -> tuple[float, float]:
        ux = pb[0] - pa[0]
        uy = pb[1] - pa[1]
        norm_ab = max(math.hypot(ux, uy), 1e-9)
        qax = pose.x - pa[0]
        qay = pose.y - pa[1]
        qbx = pose.x - pb[0]
        qby = pose.y - pb[1]
        h_l = abs(ux * qay - uy * qax) / norm_ab
        da2 = qax * qax + qay * qay
        db2 = qbx * qbx + qby * qby
        h_f = abs(db2 - da2) * (0.5 / norm_ab)
        return h_l, h_f

    def _fov_fp_prob(
        self,
        pose: Any,
        obj_xy: tuple[float, float],
        *,
        has_real_visible: bool,
    ) -> float:
        cfg = self._geometry.get_sensor_config()
        xb, yb = pose.to_body(obj_xy)
        if xb <= 0.0:
            return 0.0
        rho = math.hypot(xb, yb)
        bearing = abs(math.atan2(yb, xb))
        out_ang = max(0.0, bearing - cfg.alpha) if cfg.alpha < math.pi - 1e-6 else 0.0
        out_r = max(0.0, cfg.r_min - rho, rho - cfg.r_max)
        margin_m = max(self.profile.fov_margin_m * 2.5, 0.40)
        margin_rad = max(self.profile.fov_margin_rad * 3.0, 0.25)
        if bearing <= min(math.pi, cfg.alpha + 0.50):
            p_fringe = self.profile.p_fp_object * math.exp(-(out_r / margin_m + out_ang / margin_rad))
        else:
            p_fringe = 0.0
        if self.profile.p_fp_object >= 0.01 and has_real_visible and rho <= cfg.r_max * 1.4:
            p_hall = 0.15 * self.profile.p_fp_object
        else:
            p_hall = 0.0
        return max(0.0, min(1.0, max(p_fringe, p_hall)))

    def _corrupt_view(self, z_gt: View, env: RobotEnv) -> View:
        p = self.profile
        pose = env.get_pose()
        objects = self._geometry.get_object_positions()

        # 1. Object dropout near FOV boundaries
        kept_vis: list[str] = []
        for oid in sorted(z_gt.visible):
            pos = objects.get(oid)
            p_miss = self._fov_miss_prob(pose, pos) if pos is not None else p.p_miss_base
            if self._rng.random() < p_miss:
                self.n_misses += 1
            else:
                kept_vis.append(oid)

        # 2. False-positive object hallucinations restricted to FOV fringe (never behind camera)
        fp_objs: list[str] = []
        if p.p_fp_object > 0.0:
            has_real_vis = bool(z_gt.visible)
            for oid in sorted(objects):
                if oid in z_gt.visible:
                    continue
                pos = objects.get(oid)
                p_fp = self._fov_fp_prob(pose, pos, has_real_visible=has_real_vis) if pos is not None else 0.0
                if p_fp > 0.0 and self._rng.random() < p_fp:
                    fp_objs.append(oid)
                    self.n_fp += 1

        vis_all = sorted(set(kept_vis) | set(fp_objs))
        if self.max_visible_objects is not None and len(vis_all) > self.max_visible_objects:
            cfg = self._geometry.get_sensor_config()
            r_fb = float(cfg.r_max)
            def _dist_key(oid: str) -> tuple[float, str]:
                p_o = objects.get(oid)
                if p_o is None:
                    return (r_fb, oid)
                return (math.hypot(pose.x - p_o[0], pose.y - p_o[1]), oid)
            vis_all = sorted(sorted(vis_all, key=_dist_key)[: self.max_visible_objects])
        gt_rel_map: dict[tuple[str, str, str], bool] = {}
        for r in z_gt.relations:
            gt_rel_map[(r.kind, r.a, r.b)] = True

        # 3. Pairwise relations: flip near h_L/h_F=0, random drops
        rels: set[Relation] = set()
        for i in range(len(vis_all)):
            a = vis_all[i]
            pa = objects.get(a)
            for j in range(i + 1, len(vis_all)):
                b = vis_all[j]
                pb = objects.get(b)
                if pa is not None and pb is not None:
                    h_l, h_f = self._pair_wall_distances(pose, pa, pb)
                else:
                    h_l, h_f = 1.0, 1.0

                # Determine base geometric sign (including for FP objects)
                if (LEFT_OF, a, b) in gt_rel_map:
                    l_a_first = True
                elif (LEFT_OF, b, a) in gt_rel_map:
                    l_a_first = False
                elif pa is not None and pb is not None:
                    cross = (pb[0] - pa[0]) * (pose.y - pa[1]) - (pb[1] - pa[1]) * (pose.x - pa[0])
                    l_a_first = cross <= 0.0
                else:
                    l_a_first = bool(self._rng.random() < 0.5)

                if (IN_FRONT_OF, a, b) in gt_rel_map:
                    f_a_first = True
                elif (IN_FRONT_OF, b, a) in gt_rel_map:
                    f_a_first = False
                elif pa is not None and pb is not None:
                    da2 = (pose.x - pa[0]) ** 2 + (pose.y - pa[1]) ** 2
                    db2 = (pose.x - pb[0]) ** 2 + (pose.y - pb[1]) ** 2
                    f_a_first = db2 >= da2
                else:
                    f_a_first = bool(self._rng.random() < 0.5)

                # LEFT_OF corruption
                if p.p_rel_drop > 0.0 and self._rng.random() < p.p_rel_drop:
                    self.n_rel_drops += 1
                else:
                    p_l = (
                        p.p_left_flip_max * math.exp(-h_l / max(p.left_flip_band_m, 1e-6))
                        if p.p_left_flip_max > 0.0 and p.left_flip_band_m > 0.0
                        else 0.0
                    )
                    if p_l > 0.0 and self._rng.random() < p_l:
                        l_a_first = not l_a_first
                        self.n_flips_left += 1
                    rels.add(Relation(LEFT_OF, a, b) if l_a_first else Relation(LEFT_OF, b, a))

                # IN_FRONT_OF corruption
                if p.p_rel_drop > 0.0 and self._rng.random() < p.p_rel_drop:
                    self.n_rel_drops += 1
                else:
                    p_f = (
                        p.p_front_flip_max * math.exp(-h_f / max(p.front_flip_band_m, 1e-6))
                        if p.p_front_flip_max > 0.0 and p.front_flip_band_m > 0.0
                        else 0.0
                    )
                    if p_f > 0.0 and self._rng.random() < p_f:
                        f_a_first = not f_a_first
                        self.n_flips_front += 1
                    rels.add(Relation(IN_FRONT_OF, a, b) if f_a_first else Relation(IN_FRONT_OF, b, a))

        return View(frozenset(vis_all), frozenset(rels))

    def _corrupt_visual(self, z_noisy: View, env: Optional[RobotEnv] = None) -> VisualObservation:
        cfg = self._geometry.get_sensor_config()
        gt_vis = self._oracle.last_visual
        gt_map = gt_vis.by_id() if gt_vis is not None else {}
        objects = self._geometry.get_object_positions() if env is not None else {}
        pose = env.get_pose() if env is not None else None
        p = self.profile
        dets: list[ImageDetection] = []
        a_lim = max(1e-3, float(cfg.alpha) - 1e-3)
        for oid in sorted(z_noisy.visible):
            gt_d = gt_map.get(oid)
            if gt_d is not None:
                b_n = gt_d.bearing + (float(self._rng.normal(0.0, p.bearing_noise_std_rad)) if p.bearing_noise_std_rad > 0.0 else 0.0)
                b_n = max(-a_lim, min(a_lim, b_n))
                rel_jitter = float(self._rng.normal(0.0, p.depth_rel_noise_std)) if p.depth_rel_noise_std > 0.0 else 0.0
                r_n = gt_d.depth * self._depth_scale * (1.0 + rel_jitter)
                r_n = max(0.15, min(float(cfg.r_max) * 1.5, r_n))
            elif pose is not None and oid in objects:
                xb, yb = pose.to_body(objects[oid])
                b_raw = max(-a_lim, min(a_lim, math.atan2(yb, xb)))
                r_lo = float(cfg.r_min) + 0.05
                r_hi = max(r_lo + 0.05, float(cfg.r_max) - 0.05)
                r_raw = max(r_lo, min(r_hi, math.hypot(xb, yb)))
                b_n = b_raw + (float(self._rng.normal(0.0, p.bearing_noise_std_rad)) if p.bearing_noise_std_rad > 0.0 else 0.0)
                b_n = max(-a_lim, min(a_lim, b_n))
                rel_jitter = float(self._rng.normal(0.0, p.depth_rel_noise_std)) if p.depth_rel_noise_std > 0.0 else 0.0
                r_n = max(0.15, min(float(cfg.r_max) * 1.5, r_raw * self._depth_scale * (1.0 + rel_jitter)))
            else:
                b_n = float(self._rng.uniform(-0.8 * a_lim, 0.8 * a_lim))
                r_lo = min(float(cfg.r_min) + 0.2, float(cfg.r_max) - 0.1)
                r_hi = max(r_lo + 0.05, float(cfg.r_max) - 0.2)
                r_n = float(self._rng.uniform(r_lo, r_hi))
            dets.append(make_image_detection(oid, b_n, r_n, cfg))
        return VisualObservation(
            detections=tuple(dets),
            alpha=float(cfg.alpha),
            r_min=float(cfg.r_min),
            r_max=float(cfg.r_max),
            seq=int(self.sample_seq),
        )

    @property
    def observation_seq(self) -> int:
        return int(self.sample_seq)

    @property
    def sensor_config(self) -> Any:
        return self._geometry.get_sensor_config()

    def observe(self, env: RobotEnv) -> View:
        z_gt = self._oracle.observe(env)
        self.last_gt_view = z_gt
        self.n_obs += 1

        if self.profile.is_exact:
            self.last_raw_view = z_gt
            self.last_visual = self._oracle.last_visual
            self._step += 1
            self.sample_seq += 1
            return z_gt

        period = max(1, int(self.profile.obs_period_steps))
        if self._last_sampled is None or (self._step % period) == 0:
            sampled = self._corrupt_view(z_gt, env)
            self._last_sampled = sampled
            self.sample_seq += 1
            sampled_vis = self._corrupt_visual(sampled, env)
            self._last_sampled_visual = sampled_vis
        else:
            sampled = self._last_sampled
            sampled_vis = self._last_sampled_visual
        self._step += 1

        lat = max(0, int(self.profile.latency_steps))
        if lat <= 0:
            self.last_raw_view = sampled
            self.last_visual = sampled_vis
            return sampled

        self._queue.append(sampled)
        if len(self._queue) > lat + 1:
            self._queue.popleft()
        if sampled_vis is not None:
            self._vis_queue.append(sampled_vis)
            if len(self._vis_queue) > lat + 1:
                self._vis_queue.popleft()
            self.last_visual = self._vis_queue[0]
        out = self._queue[0]
        self.last_raw_view = out
        return out

    def observe_visual(self, env: RobotEnv) -> VisualObservation:
        if self.last_visual is None:
            self.observe(env)
        assert self.last_visual is not None
        return self.last_visual

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "noise_profile": self.profile.name,
            "n_obs": int(self.n_obs),
            "n_misses": int(self.n_misses),
            "n_fp": int(self.n_fp),
            "n_flips_left": int(self.n_flips_left),
            "n_flips_front": int(self.n_flips_front),
            "n_rel_drops": int(self.n_rel_drops),
        }
