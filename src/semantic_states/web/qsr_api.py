"""Thin cached FastAPI router for QSR combinatorial geometry, Nyquist & salience (Tab 3)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from semantic_states.core.config import AppConfig, load_config
from semantic_states.core.types import ConeSensorConfig, IN_FRONT_OF, LEFT_OF, Pose2D, VisualObservation
from semantic_states.math.combinatorics import (
    analyze_qsr_geometry,
    build_arrangement,
    build_clipped_arrangement_lines,
    reclassify_arrangement_nyquist,
    theoretical_F_F,
    theoretical_F_L,
    theoretical_F_LF,
    theoretical_fiber_bound,
    theoretical_realizable_fraction,
    theoretical_scaling_table,
    theoretical_syntactic_pairs,
    theoretical_total_walls,
)
from semantic_states.math.cone import default_scene_bounds, observe_at_pose
from semantic_states.qsr.salience import StratifiedSalienceResult, apply_stratified_salience
from semantic_states.web.cache import arrangement_cache_key, filtered_arrangement_cache_key, qsr_caches
from semantic_states.web.schemas import QSRArrangementsRequest, QSRSalienceRequest, parse_landmarks

router = APIRouter(prefix="/api/lab/qsr", tags=["qsr"])

_SCALING_CURVE_CACHE = theoretical_scaling_table(2, 10)


def _resolve_bounds(
    req_bounds: Optional[list[float]],
    objects: dict[str, tuple[float, float]],
    cfg: ConeSensorConfig,
) -> tuple[float, float, float, float]:
    if (
        req_bounds
        and len(req_bounds) == 4
        and float(req_bounds[1]) > float(req_bounds[0])
        and float(req_bounds[3]) > float(req_bounds[2])
    ):
        return (float(req_bounds[0]), float(req_bounds[1]), float(req_bounds[2]), float(req_bounds[3]))
    return default_scene_bounds(objects, cfg)


def _theoretical_summary(n: int) -> dict[str, Any]:
    return {
        "n": n,
        "F_L": theoretical_F_L(n),
        "F_F": theoretical_F_F(n),
        "F_LF": theoretical_F_LF(n),
        "syntactic_pairs": theoretical_syntactic_pairs(n),
        "realizable_fraction": theoretical_realizable_fraction(n),
        "fiber_bound_o_n5": theoretical_fiber_bound(n),
        "total_walls": theoretical_total_walls(n),
    }


def _compute_salience_result(
    objects: dict[str, tuple[float, float]],
    sal_cone: ConeSensorConfig,
    qx: float,
    qy: float,
    theta_deg: float,
    k_left: Optional[int],
    k_front: Optional[int],
    min_depth_margin_m: float,
    app_cfg: AppConfig,
) -> tuple[StratifiedSalienceResult, dict[str, Any]]:
    pose = Pose2D(float(qx), float(qy), math.radians(float(theta_deg)))
    view, dets = observe_at_pose(objects, pose, sal_cone)
    vis_obs = VisualObservation(
        detections=dets,
        alpha=sal_cone.alpha,
        r_min=sal_cone.r_min,
        r_max=sal_cone.r_max,
    )
    policy = replace(
        app_cfg.qsr.salience,
        keep_all_presence=True,
        k_left=k_left,
        k_front=k_front,
        min_depth_margin_m=float(min_depth_margin_m),
    )
    sal_res = apply_stratified_salience(view, visual_obs=vis_obs, config=policy)
    payload = sal_res.to_dict()
    payload["pose"] = [round(pose.x, 4), round(pose.y, 4), round(float(theta_deg), 2)]
    payload["policy"] = {
        "keep_all_presence": policy.keep_all_presence,
        "k_left": policy.k_left,
        "k_front": policy.k_front,
        "min_depth_margin_m": policy.min_depth_margin_m,
    }
    return sal_res, payload


@router.post("/arrangements")
def post_qsr_arrangements(req: QSRArrangementsRequest) -> dict[str, Any]:
    app_cfg = load_config()
    objects = parse_landmarks(req.landmarks)
    n = len(objects)
    max_n = int(app_cfg.qsr.max_arrangement_landmarks)
    if n < 2 or n > max_n:
        raise HTTPException(status_code=422, detail=f"Expected 2..{max_n} landmarks, got {n}")

    mode = req.mode.upper()
    if mode not in ("L", "F", "LF"):
        raise HTTPException(status_code=422, detail=f"Invalid arrangement mode {req.mode!r}; expected L, F, or LF")

    cone_cfg = req.cone.to_config()
    bounds = _resolve_bounds(req.bounds, objects, cone_cfg)

    suppressed_lines: list[dict[str, Any]] = []
    full_nyquist: Optional[dict[str, Any]] = None
    sal_payload: Optional[dict[str, Any]] = None

    if req.apply_salience:
        sal_cone = (req.salience_cone or req.cone).to_config()
        sal_res, sal_payload = _compute_salience_result(
            objects=objects,
            sal_cone=sal_cone,
            qx=req.qx,
            qy=req.qy,
            theta_deg=req.theta_deg,
            k_left=req.k_left,
            k_front=req.k_front,
            min_depth_margin_m=req.min_depth_margin_m,
            app_cfg=app_cfg,
        )
        kept_set = {(r.kind, min(r.a, r.b), max(r.a, r.b)) for r in sal_res.filtered_view.relations}
        tier1_set = set(sal_res.tier1_objects)
        tier2_set = set(sal_res.tier2_objects)

        f_key = filtered_arrangement_cache_key(objects, bounds, mode, kept_set, req.degeneracy_tol)
        filt_base = qsr_caches.filtered_arrangement.get_or_compute(
            f_key,
            lambda: build_arrangement(
                objects,
                mode=mode,
                bounds=bounds,
                r_nyquist=app_cfg.qsr.r_nyquist,
                degeneracy_tol=req.degeneracy_tol,
                allowed_relations=kept_set,
            ),
        )
        arr_reclassified = reclassify_arrangement_nyquist(filt_base, req.r_nyquist)

        if req.include_full_diagnostics:
            key = arrangement_cache_key(objects, bounds, req.degeneracy_tol)
            base = qsr_caches.arrangement.get_or_compute(
                key,
                lambda: analyze_qsr_geometry(
                    objects,
                    bounds=bounds,
                    r_nyquist=app_cfg.qsr.r_nyquist,
                    degeneracy_tol=req.degeneracy_tol,
                    collinear_tol=app_cfg.qsr.collinear_tol,
                    cocircular_tol_m=app_cfg.qsr.cocircular_tol_m,
                    cocircular_angle_tol_deg=app_cfg.qsr.cocircular_angle_tol_deg,
                ),
            )
            full_arr = reclassify_arrangement_nyquist(base["arrangements"][mode], req.r_nyquist)
            full_nyquist = full_arr.nyquist_summary()
            full_lines = full_arr.lines
            theoretical = base["theoretical"]
            actual: Optional[dict[str, Any]] = base["actual"]
            chirotopes = base["chirotopes"]
            degeneracies = base["degeneracies"]
            n4_diagnostics = base["n4_diagnostics"]
        else:
            # Fast drag path: skip expensive full analyze_qsr_geometry() LP cascade
            full_lines = tuple(build_clipped_arrangement_lines(objects, mode=mode, bounds=bounds))
            theoretical = _theoretical_summary(n)
            actual = None
            chirotopes = {}
            degeneracies = {}
            n4_diagnostics = None

        for ln in full_lines:
            lk = (ln.kind, min(ln.a, ln.b), max(ln.a, ln.b))
            if lk not in kept_set:
                d = ln.to_dict()
                if ln.kind == IN_FRONT_OF and ln.a in tier2_set and ln.b in tier2_set:
                    d["reason"] = "depth_margin"
                elif ln.kind == LEFT_OF and ln.a in tier1_set and ln.b in tier1_set:
                    d["reason"] = "bearing_margin"
                else:
                    d["reason"] = "tier"
                suppressed_lines.append(d)
    else:
        key = arrangement_cache_key(objects, bounds, req.degeneracy_tol)
        base = qsr_caches.arrangement.get_or_compute(
            key,
            lambda: analyze_qsr_geometry(
                objects,
                bounds=bounds,
                r_nyquist=app_cfg.qsr.r_nyquist,
                degeneracy_tol=req.degeneracy_tol,
                collinear_tol=app_cfg.qsr.collinear_tol,
                cocircular_tol_m=app_cfg.qsr.cocircular_tol_m,
                cocircular_angle_tol_deg=app_cfg.qsr.cocircular_angle_tol_deg,
            ),
        )
        arr_reclassified = reclassify_arrangement_nyquist(base["arrangements"][mode], req.r_nyquist)
        theoretical = base["theoretical"]
        actual = base["actual"]
        chirotopes = base["chirotopes"]
        degeneracies = base["degeneracies"]
        n4_diagnostics = base["n4_diagnostics"]

    return {
        "mode": mode,
        "apply_salience": bool(req.apply_salience),
        "include_full_diagnostics": bool(req.include_full_diagnostics),
        "n_objects": n,
        "bounds": list(arr_reclassified.bounds),
        "r_nyquist": round(float(req.r_nyquist), 4),
        "degeneracy_tol": float(req.degeneracy_tol),
        "lines": [ln.to_dict() for ln in arr_reclassified.lines],
        "suppressed_lines": suppressed_lines,
        "cells": [cell.to_dict() for cell in arr_reclassified.cells],
        "theoretical": theoretical,
        "actual": actual,
        "nyquist": arr_reclassified.nyquist_summary(),
        "full_nyquist": full_nyquist,
        "salience": sal_payload,
        "chirotopes": chirotopes,
        "degeneracies": degeneracies,
        "n4_diagnostics": n4_diagnostics,
        "scaling_curve": _SCALING_CURVE_CACHE,
    }


@router.post("/salience")
def post_qsr_salience(req: QSRSalienceRequest) -> dict[str, Any]:
    app_cfg = load_config()
    objects = parse_landmarks(req.landmarks)
    if not objects:
        raise HTTPException(status_code=422, detail="At least one landmark is required")

    cone_cfg = req.cone.to_config()
    _sal_res, payload = _compute_salience_result(
        objects=objects,
        sal_cone=cone_cfg,
        qx=req.qx,
        qy=req.qy,
        theta_deg=req.theta_deg,
        k_left=req.k_left,
        k_front=req.k_front,
        min_depth_margin_m=req.min_depth_margin_m,
        app_cfg=app_cfg,
    )
    return payload


__all__ = ["router"]
