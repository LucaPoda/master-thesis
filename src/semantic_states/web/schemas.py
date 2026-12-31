"""Shared Pydantic request schemas for Semantic States v4 Web API routers."""

from __future__ import annotations

import math
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from semantic_states.core.config import load_config
from semantic_states.core.types import ConeSensorConfig

_CFG = load_config()


class ConeModel(BaseModel):
    r_min: float = Field(_CFG.sensor.r_min, gt=0.05)
    r_max: float = Field(_CFG.sensor.r_max, gt=0.1)
    alpha_deg: float = Field(_CFG.sensor.alpha_deg, gt=1.0, le=180.0)

    def to_config(self) -> ConeSensorConfig:
        if self.r_min >= self.r_max:
            raise HTTPException(status_code=422, detail="r_min must be strictly less than r_max")
        return ConeSensorConfig(
            r_min=float(self.r_min),
            r_max=float(self.r_max),
            alpha=math.radians(float(self.alpha_deg)),
        )


class SceneRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    qx: float = 0.0
    qy: float = -1.6
    theta_deg: float = 90.0
    bounds: Optional[list[float]] = None


class SliceRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    theta_deg: float = 90.0
    qx: Optional[float] = None
    qy: Optional[float] = None
    bounds: Optional[list[float]] = None
    nx: int = Field(_CFG.web.partition_nx, ge=24, le=320)
    ny: int = Field(_CFG.web.partition_ny, ge=24, le=320)


class FiberRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    qx: float = 0.0
    qy: float = -1.6
    theta_deg: float = 90.0


class BarrierCellRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    node_id: int = 0
    theta_deg: float = 90.0
    beta: float = Field(_CFG.controllers.beta, ge=1.0, le=60.0)
    beta_excl: float = Field(_CFG.controllers.beta_excl, ge=1.0, le=60.0)
    bounds: Optional[list[float]] = None
    nx: int = Field(_CFG.web.barrier_grid_nx, ge=24, le=180)
    ny: int = Field(_CFG.web.barrier_grid_ny, ge=24, le=180)


class GradientFieldRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    src_node: int = 0
    dst_node: Optional[int] = None
    stage: str = "auto"  # "auto" | "centre" | "open_gate"
    grad_theta_mode: str = "fixed"  # "fixed" | "s1_opt"
    theta_deg: float = 90.0
    beta: float = Field(_CFG.controllers.beta, ge=1.0, le=60.0)
    beta_excl: float = Field(_CFG.controllers.beta_excl, ge=1.0, le=60.0)
    bounds: Optional[list[float]] = None
    grid_n: int = Field(_CFG.web.lab_gradient_grid_n, ge=7, le=64)
    include_areas: bool = True


class TestHopRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    src_node: int = 0
    dst_node: int = 1
    controller: str = "clf_cbf"  # "funnel" | "clf_cbf" | "egocentric"
    kinematics: str = "holonomic"  # "holonomic" | "diff_drive"
    start_pose: Optional[list[float]] = None
    theta_deg: float = 90.0
    beta: float = Field(_CFG.controllers.beta, ge=1.0, le=60.0)
    max_steps: int = Field(260, ge=20, le=600)
    center_at_goal: bool = True


class QSRArrangementsRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    mode: str = "LF"  # "L" | "F" | "LF"
    bounds: Optional[list[float]] = None
    r_nyquist: float = Field(_CFG.qsr.r_nyquist, gt=0.0, le=5.0)
    degeneracy_tol: float = Field(_CFG.qsr.degeneracy_tol, ge=1.0e-9, le=0.05)
    apply_salience: bool = False
    salience_cone: Optional[ConeModel] = None
    qx: float = 0.0
    qy: float = -3.0
    theta_deg: float = 90.0
    k_left: Optional[int] = Field(_CFG.qsr.salience.k_left, ge=0, le=20)
    k_front: Optional[int] = Field(_CFG.qsr.salience.k_front, ge=0, le=20)
    min_depth_margin_m: float = Field(_CFG.qsr.salience.min_depth_margin_m, ge=0.0, le=10.0)
    include_full_diagnostics: bool = True


class QSRSalienceRequest(BaseModel):
    landmarks: dict[str, list[float]]
    cone: ConeModel = Field(default_factory=ConeModel)
    qx: float = 0.0
    qy: float = -3.0
    theta_deg: float = 90.0
    k_left: Optional[int] = Field(_CFG.qsr.salience.k_left, ge=0, le=20)
    k_front: Optional[int] = Field(_CFG.qsr.salience.k_front, ge=0, le=20)
    min_depth_margin_m: float = Field(_CFG.qsr.salience.min_depth_margin_m, ge=0.0, le=10.0)


def parse_landmarks(raw: dict[str, list[float]]) -> dict[str, tuple[float, float]]:
    """Validate and normalize landmark coordinate dict."""
    out: dict[str, tuple[float, float]] = {}
    for k, v in sorted(raw.items()):
        if not isinstance(v, list) or len(v) < 2:
            raise HTTPException(status_code=422, detail=f"Invalid landmark coordinate for {k!r}")
        out[str(k)] = (float(v[0]), float(v[1]))
    return out


__all__ = [
    "BarrierCellRequest",
    "ConeModel",
    "FiberRequest",
    "GradientFieldRequest",
    "QSRArrangementsRequest",
    "QSRSalienceRequest",
    "SceneRequest",
    "SliceRequest",
    "TestHopRequest",
    "parse_landmarks",
]
