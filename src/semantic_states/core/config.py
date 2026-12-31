"""Typed YAML configuration loader for Semantic States v4 (zero simulator/ROS imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from semantic_states.core.types import SalienceConfig

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_CONFIG_DIR = _DEFAULT_ROOT / "config"


@dataclass(frozen=True)
class SensorCfg:
    r_min: float = 1.0
    r_max: float = 4.2
    alpha_deg: float = 45.0
    d_min: float = 0.45
    r_nyquist: float = 0.30
    occlusion_3d_default: bool = False
    max_visible_objects: Optional[int] = None
    robot_radius: float = 0.30
    dt: float = 0.05
    kinematics_default: str = "holonomic"


@dataclass(frozen=True)
class ControllerCfg:
    se2_L: float = 1.0
    beta: float = 8.0
    beta_excl: float = 14.0
    v_max: float = 1.2
    omega_max: float = 2.4
    align_tol: float = 0.08
    max_align_steps: int = 180
    vortex_gain: float = 0.9
    safety_margin: float = 0.12
    clf_rate: float = 1.6
    cbf_rate: float = 3.0
    max_edge_steps: int = 320
    max_attempts: int = 60
    rot_cost: float = 1.0
    trans_cost: float = 3.0


@dataclass(frozen=True)
class SaliencePolicyCfg:
    """Typed stratified salience policy loaded from config/qsr.yaml (zero hard Top-K drop)."""

    keep_all_presence: bool = True
    k_left: Optional[int] = 6
    k_front: Optional[int] = 4
    min_depth_margin_m: float = 0.15
    min_bearing_margin_rad: float = 0.02
    weight_proximity: float = 0.55
    weight_centrality: float = 0.25
    weight_clearance: float = 0.20
    tier1_score_threshold: float = 0.0
    tier2_score_threshold: float = 0.0

    def to_salience_config(self) -> SalienceConfig:
        return SalienceConfig(
            keep_all_presence=self.keep_all_presence,
            k_left=self.k_left,
            k_front=self.k_front,
            min_depth_margin_m=self.min_depth_margin_m,
        )


@dataclass(frozen=True)
class QSRCfg:
    r_nyquist: float = 0.30
    degeneracy_tol: float = 1.0e-4
    collinear_tol: float = 1.0e-6
    cocircular_tol_m: float = 0.02
    cocircular_angle_tol_deg: float = 1.0
    arrangement_cache_max: int = 48
    salience_cache_max: int = 64
    num_particles: int = 400
    n_eff_ratio: float = 0.35
    eps_left: float = 0.03
    eps_front: float = 0.15
    tau_stop: float = 0.02
    rho_cert: float = 0.5
    rho_fail: float = 3.0
    max_arrangement_landmarks: int = 10
    keep_all_presence: bool = True
    k_left: Optional[int] = 6
    k_front: Optional[int] = 4
    salience: SaliencePolicyCfg = field(default_factory=SaliencePolicyCfg)


@dataclass(frozen=True)
class ScenariosCfg:
    default_obstacle_radius: float = 0.22
    extra_wall_margin: float = 0.50
    wall_margin_frac: float = 0.72
    ensure_visible_360: bool = True
    start_margin: float = 0.80
    min_cell_area_m2: float = 0.15
    min_cell_volume_m2rad: float = 0.05
    default_procedural: Mapping[str, Any] = field(default_factory=dict)
    panda3d_maps: Mapping[str, str] = field(default_factory=dict)
    presets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class WebCfg:
    protocol_version: str = "v4.0-ros-ready"
    host: str = "127.0.0.1"
    port: int = 8765
    tick_hz: int = 20
    partition_nx: int = 320
    partition_ny: int = 320
    node_area_nx: int = 160
    node_area_ny: int = 160
    node_area_n_theta: int = 72
    barrier_grid_nx: int = 96
    barrier_grid_ny: int = 96
    s1_opt_n_theta: int = 36
    lab_gradient_grid_n: int = 34
    gradient_grid_n: int = 31
    sandbox_gradient_grid_n: int = 31
    gt_cache_max: int = 16
    area_cache_max: int = 48
    partition_cache_max: int = 24
    scene_cache_max: int = 24
    slice_cache_max: int = 64
    s1_union_cache_max: int = 96
    barrier_grid_cache_max: int = 96
    replay_pos_delta_m: float = 0.06
    replay_angle_delta_deg: float = 4.0
    replay_max_step_gap: int = 20
    max_reasoning_log: int = 220
    palette: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OdomProfileCfg:
    name: str = "zero"
    lin_std_per_sqrt_m: float = 0.0
    ang_std_per_sqrt_rad: float = 0.0
    ang_from_trans_std: float = 0.0
    lin_bias_scale: float = 0.0
    ang_bias_scale: float = 0.0

    @property
    def is_zero(self) -> bool:
        return (
            self.lin_std_per_sqrt_m == 0.0
            and self.ang_std_per_sqrt_rad == 0.0
            and self.ang_from_trans_std == 0.0
            and self.lin_bias_scale == 0.0
            and self.ang_bias_scale == 0.0
        )


@dataclass(frozen=True)
class RangeSensorCfg:
    num_beams: int = 72
    max_range: float = 2.5
    min_range: float = 0.05
    noise_std: float = 0.0
    cbf_activation_margin: float = 0.85
    sector_deg: float = 15.0


@dataclass(frozen=True)
class OdometryCfg:
    default_profile: str = "zero"
    profiles: Mapping[str, OdomProfileCfg] = field(default_factory=dict)
    range_sensor: RangeSensorCfg = field(default_factory=RangeSensorCfg)

    def get_profile(self, name: Optional[str] = None) -> OdomProfileCfg:
        key = str(name or self.default_profile)
        if key in self.profiles:
            return self.profiles[key]
        if key == "zero":
            return OdomProfileCfg(name="zero")
        raise KeyError(f"Unknown odometry profile: {key!r}")


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path
    config_dir: Path
    sensor: SensorCfg
    controllers: ControllerCfg
    scenarios: ScenariosCfg
    web: WebCfg
    qsr: QSRCfg = field(default_factory=QSRCfg)
    range_sensor: RangeSensorCfg = field(default_factory=RangeSensorCfg)
    odometry: OdometryCfg = field(default_factory=OdometryCfg)

    @property
    def obstacle_clearance(self) -> float:
        return float(self.sensor.robot_radius + self.controllers.safety_margin)

    def ui_payload(self) -> dict[str, Any]:
        return {
            "protocol_version": self.web.protocol_version,
            "server": {"host": self.web.host, "port": self.web.port, "tick_hz": self.web.tick_hz},
            "grid": {
                "partition_nx": self.web.partition_nx,
                "partition_ny": self.web.partition_ny,
                "node_area_nx": self.web.node_area_nx,
                "node_area_ny": self.web.node_area_ny,
                "node_area_n_theta": self.web.node_area_n_theta,
                "gradient_grid_n": self.web.gradient_grid_n,
            },
            "palette": dict(self.web.palette),
            "defaults": {
                "r_min": self.sensor.r_min,
                "r_max": self.sensor.r_max,
                "alpha_deg": self.sensor.alpha_deg,
                "d_min": self.sensor.d_min,
                "r_nyquist": self.qsr.r_nyquist,
                "degeneracy_tol": self.qsr.degeneracy_tol,
                "k_left": self.qsr.salience.k_left,
                "k_front": self.qsr.salience.k_front,
                "min_depth_margin_m": self.qsr.salience.min_depth_margin_m,
                "robot_radius": self.sensor.robot_radius,
            },
        }


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=4)
def load_config(config_dir: Optional[str] = None) -> AppConfig:
    """Load typed YAML configuration files (cached; graceful defaults for optional files)."""
    cdir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR
    root = cdir.parent

    s_raw = _read_yaml(cdir / "sensor.yaml")
    s_sec = s_raw.get("sensor", {})
    r_sec = s_raw.get("robot", {})
    sensor = SensorCfg(
        r_min=float(s_sec.get("r_min", 1.0)),
        r_max=float(s_sec.get("r_max", 4.2)),
        alpha_deg=float(s_sec.get("alpha_deg", 45.0)),
        d_min=float(s_sec.get("d_min", 0.45)),
        r_nyquist=float(s_sec.get("r_nyquist", 0.30)),
        occlusion_3d_default=bool(s_sec.get("occlusion_3d_default", False)),
        max_visible_objects=int(s_sec["max_visible_objects"]) if s_sec.get("max_visible_objects") else None,
        robot_radius=float(r_sec.get("radius", 0.30)),
        dt=float(r_sec.get("dt", 0.05)),
        kinematics_default=str(r_sec.get("kinematics_default", "holonomic")),
    )

    c_raw = _read_yaml(cdir / "controllers.yaml")
    se2 = c_raw.get("se2", {})
    clf = c_raw.get("clf_cbf", {})
    fun = c_raw.get("funnel", {})
    pln = c_raw.get("planner", {})
    controllers = ControllerCfg(
        se2_L=float(se2.get("L", 1.0)),
        beta=float(se2.get("beta", 8.0)),
        beta_excl=float(se2.get("beta_excl", 14.0)),
        v_max=float(clf.get("v_max", fun.get("v_max", 1.2))),
        omega_max=float(clf.get("omega_max", fun.get("omega_max", 2.4))),
        align_tol=float(clf.get("align_tol", fun.get("align_tol", 0.08))),
        max_align_steps=int(clf.get("max_align_steps", fun.get("max_align_steps", 180))),
        vortex_gain=float(fun.get("vortex_gain", 0.9)),
        safety_margin=float(clf.get("safety_margin", 0.12)),
        clf_rate=float(clf.get("clf_rate", 1.6)),
        cbf_rate=float(clf.get("cbf_rate", 3.0)),
        max_edge_steps=int(pln.get("max_edge_steps", 320)),
        max_attempts=int(pln.get("max_attempts", 60)),
        rot_cost=float(pln.get("rot_cost", 1.0)),
        trans_cost=float(pln.get("trans_cost", 3.0)),
    )

    sc_raw = _read_yaml(cdir / "scenarios.yaml")
    gt_f = sc_raw.get("gt_filter", {})
    scenarios = ScenariosCfg(
        default_obstacle_radius=float(sc_raw.get("default_obstacle_radius", 0.22)),
        extra_wall_margin=float(sc_raw.get("extra_wall_margin", 0.50)),
        wall_margin_frac=float(sc_raw.get("wall_margin_frac", 0.72)),
        ensure_visible_360=bool(sc_raw.get("ensure_visible_360", True)),
        start_margin=float(sc_raw.get("start_margin", 0.80)),
        min_cell_area_m2=float(gt_f.get("min_cell_area_m2", 0.15)),
        min_cell_volume_m2rad=float(gt_f.get("min_cell_volume_m2rad", 0.05)),
        default_procedural=sc_raw.get("default_procedural", {}),
        panda3d_maps=sc_raw.get("panda3d_maps", {}),
        presets=sc_raw.get("presets", {}),
    )

    w_raw = _read_yaml(cdir / "web.yaml")
    srv = w_raw.get("server", {})
    grd = w_raw.get("grid", {})
    cch = w_raw.get("cache", {})
    rep = w_raw.get("replay", {})
    web = WebCfg(
        protocol_version=str(w_raw.get("protocol_version", "v4.0-ros-ready")),
        host=str(srv.get("host", "127.0.0.1")),
        port=int(srv.get("port", 8765)),
        tick_hz=int(srv.get("tick_hz", 20)),
        partition_nx=int(grd.get("partition_nx", 320)),
        partition_ny=int(grd.get("partition_ny", 320)),
        node_area_nx=int(grd.get("node_area_nx", 160)),
        node_area_ny=int(grd.get("node_area_ny", 160)),
        node_area_n_theta=int(grd.get("node_area_n_theta", 72)),
        barrier_grid_nx=int(grd.get("barrier_grid_nx", 96)),
        barrier_grid_ny=int(grd.get("barrier_grid_ny", 96)),
        s1_opt_n_theta=int(grd.get("s1_opt_n_theta", 36)),
        lab_gradient_grid_n=int(grd.get("lab_gradient_grid_n", 34)),
        gradient_grid_n=int(grd.get("gradient_grid_n", 31)),
        sandbox_gradient_grid_n=int(grd.get("sandbox_gradient_grid_n", 31)),
        gt_cache_max=int(cch.get("gt_cache_max", 16)),
        area_cache_max=int(cch.get("area_cache_max", 48)),
        partition_cache_max=int(cch.get("partition_cache_max", 24)),
        scene_cache_max=int(cch.get("scene_cache_max", 24)),
        slice_cache_max=int(cch.get("slice_cache_max", 64)),
        s1_union_cache_max=int(cch.get("s1_union_cache_max", 96)),
        barrier_grid_cache_max=int(cch.get("barrier_grid_cache_max", 96)),
        replay_pos_delta_m=float(rep.get("pos_delta_m", 0.06)),
        replay_angle_delta_deg=float(rep.get("angle_delta_deg", 4.0)),
        replay_max_step_gap=int(rep.get("max_step_gap", 20)),
        max_reasoning_log=int(rep.get("max_reasoning_log", 220)),
        palette=w_raw.get("palette", {}),
    )

    q_raw = _read_yaml(cdir / "qsr.yaml")
    nyq = q_raw.get("nyquist", {})
    qcch = q_raw.get("cache", {})
    smc = q_raw.get("smc", {})
    prb = q_raw.get("probing", {})
    sal = q_raw.get("salience", {})
    k_left_val = None if ("k_left" in sal and sal["k_left"] is None) else int(sal.get("k_left", 6))
    k_front_val = None if ("k_front" in sal and sal["k_front"] is None) else int(sal.get("k_front", 4))
    sal_policy = SaliencePolicyCfg(
        keep_all_presence=bool(sal.get("keep_all_presence", True)),
        k_left=k_left_val,
        k_front=k_front_val,
        min_depth_margin_m=float(sal.get("min_depth_margin_m", 0.15)),
        min_bearing_margin_rad=float(sal.get("min_bearing_margin_rad", 0.02)),
        weight_proximity=float(sal.get("weight_proximity", 0.55)),
        weight_centrality=float(sal.get("weight_centrality", 0.25)),
        weight_clearance=float(sal.get("weight_clearance", 0.20)),
        tier1_score_threshold=float(sal.get("tier1_score_threshold", 0.0)),
        tier2_score_threshold=float(sal.get("tier2_score_threshold", 0.0)),
    )
    qsr = QSRCfg(
        r_nyquist=float(nyq.get("r_nyquist", sensor.r_nyquist)),
        degeneracy_tol=float(nyq.get("degeneracy_tol", 1.0e-4)),
        collinear_tol=float(nyq.get("collinear_tol", 1.0e-6)),
        cocircular_tol_m=float(nyq.get("cocircular_tol_m", 0.02)),
        cocircular_angle_tol_deg=float(nyq.get("cocircular_angle_tol_deg", 1.0)),
        arrangement_cache_max=int(qcch.get("arrangement_max", 48)),
        salience_cache_max=int(qcch.get("salience_max", 64)),
        max_arrangement_landmarks=int(qcch.get("max_arrangement_landmarks", 10)),
        num_particles=int(smc.get("num_particles", 400)),
        n_eff_ratio=float(smc.get("n_eff_ratio", 0.35)),
        eps_left=float(smc.get("eps_left", 0.03)),
        eps_front=float(smc.get("eps_front", 0.15)),
        tau_stop=float(prb.get("tau_stop", 0.02)),
        rho_cert=float(prb.get("rho_cert", 0.5)),
        rho_fail=float(prb.get("rho_fail", 3.0)),
        keep_all_presence=sal_policy.keep_all_presence,
        k_left=sal_policy.k_left,
        k_front=sal_policy.k_front,
        salience=sal_policy,
    )

    o_raw = _read_yaml(cdir / "odometry.yaml")
    rs = o_raw.get("range_sensor", {})
    range_sensor = RangeSensorCfg(
        num_beams=int(rs.get("num_beams", 72)),
        max_range=float(rs.get("max_range", 2.5)),
        min_range=float(rs.get("min_range", 0.05)),
        noise_std=float(rs.get("noise_std", 0.0)),
        cbf_activation_margin=float(rs.get("cbf_activation_margin", 0.85)),
        sector_deg=float(rs.get("sector_deg", 15.0)),
    )
    od_sec = o_raw.get("odometry", {})
    odom_profiles: dict[str, OdomProfileCfg] = {}
    for pname, pvals in (od_sec.get("profiles") or {}).items():
        if isinstance(pvals, dict):
            odom_profiles[str(pname)] = OdomProfileCfg(
                name=str(pname),
                lin_std_per_sqrt_m=float(pvals.get("lin_std_per_sqrt_m", 0.0)),
                ang_std_per_sqrt_rad=float(pvals.get("ang_std_per_sqrt_rad", 0.0)),
                ang_from_trans_std=float(pvals.get("ang_from_trans_std", 0.0)),
                lin_bias_scale=float(pvals.get("lin_bias_scale", 0.0)),
                ang_bias_scale=float(pvals.get("ang_bias_scale", 0.0)),
            )
    odometry = OdometryCfg(
        default_profile=str(od_sec.get("default_profile", "zero")),
        profiles=odom_profiles,
        range_sensor=range_sensor,
    )

    return AppConfig(
        root_dir=root,
        config_dir=cdir,
        sensor=sensor,
        controllers=controllers,
        scenarios=scenarios,
        web=web,
        qsr=qsr,
        range_sensor=range_sensor,
        odometry=odometry,
    )
