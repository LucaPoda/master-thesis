"""Typed YAML configuration loader for Semantic States v3 (zero simulator/ROS imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG_DIR = _DEFAULT_ROOT / "config"


@dataclass(frozen=True)
class SensorCfg:
    r_min: float = 1.0
    r_max: float = 4.2
    alpha_deg: float = 45.0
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
class ScenariosCfg:
    extra_wall_margin: float = 0.50
    wall_margin_frac: float = 0.65
    ensure_visible_360: bool = True
    start_margin: float = 0.80
    min_cell_area_m2: float = 0.15
    min_cell_volume_m2rad: float = 0.05
    default_procedural: Mapping[str, Any] = field(default_factory=dict)
    panda3d_maps: Mapping[str, str] = field(default_factory=dict)
    presets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarksCfg:
    runs_dir: str = "log/v3_runs"
    defaults: Mapping[str, Any] = field(default_factory=dict)
    explorers: tuple[str, ...] = (
        "active_frontier",
        "sweep_probe",
        "orbit_port",
        "unexplored_port",
        "nbv_set_cover",
        "oracle_upper_bound",
    )
    suites: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class WebCfg:
    protocol_version: str = "v3.1-ros-ready"
    partition_nx: int = 320
    partition_ny: int = 320
    node_area_nx: int = 160
    node_area_ny: int = 160
    node_area_n_theta: int = 72
    gradient_grid_n: int = 31
    sandbox_gradient_grid_n: int = 31
    gt_cache_max: int = 16
    area_cache_max: int = 48
    partition_cache_max: int = 24
    replay_pos_delta_m: float = 0.06
    replay_angle_delta_deg: float = 4.0
    replay_max_step_gap: int = 20
    max_reasoning_log: int = 220
    palette: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportCfg:
    report_dir: str = "docs/04_thesis_report/v3_baseline"
    runs_dir: str = "log/v3_runs"
    dpi: int = 180
    groups: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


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
class NoiseProfileCfg:
    name: str = "none"
    fov_margin_m: float = 0.0
    fov_margin_rad: float = 0.0
    p_miss_base: float = 0.0
    p_miss_edge: float = 0.0
    p_fp_object: float = 0.0
    left_flip_band_m: float = 0.0
    p_left_flip_max: float = 0.0
    front_flip_band_m: float = 0.0
    p_front_flip_max: float = 0.0
    p_rel_drop: float = 0.0
    latency_steps: int = 0
    obs_period_steps: int = 1
    bearing_noise_std_rad: float = 0.0
    depth_rel_noise_std: float = 0.0
    depth_scale_bias_std: float = 0.0

    @property
    def is_exact(self) -> bool:
        return (
            self.p_miss_base == 0.0
            and self.p_miss_edge == 0.0
            and self.p_fp_object == 0.0
            and self.p_left_flip_max == 0.0
            and self.p_front_flip_max == 0.0
            and self.p_rel_drop == 0.0
            and self.latency_steps == 0
            and self.obs_period_steps <= 1
            and self.bearing_noise_std_rad == 0.0
            and self.depth_rel_noise_std == 0.0
            and self.depth_scale_bias_std == 0.0
        )


@dataclass(frozen=True)
class HMMResolverCfg:
    p_obj_miss: float = 0.08
    p_obj_fp: float = 0.03
    p_rel_flip: float = 0.12
    stay_prob: float = 0.72
    neighbor_prob: float = 0.23
    reloc_prob: float = 0.02
    new_node_prior: float = 0.03
    new_node_confirm_steps: int = 3
    min_edge_evidence_keep: int = 1
    switch_threshold: float = 0.55
    new_node_belief_threshold: float = 0.50
    tempering_penalty_rate: float = 0.35
    tempering_min_kappa: float = 0.15
    unexplored_lc_share: float = 0.25


@dataclass(frozen=True)
class FilteringCfg:
    confirm_frames: int = 2
    coast_frames: int = 4
    egomotion_decay_rot: int = 1
    rel_window: int = 5
    rel_confirm_ratio: float = 0.60
    r1_r3_motion_gating: bool = True
    hmm: HMMResolverCfg = field(default_factory=HMMResolverCfg)


@dataclass(frozen=True)
class PerceptionNoiseCfg:
    default_noise_profile: str = "none"
    default_filter_mode: str = "none"
    profiles: Mapping[str, NoiseProfileCfg] = field(default_factory=dict)
    filtering: FilteringCfg = field(default_factory=FilteringCfg)

    def get_profile(self, name: Optional[str] = None) -> NoiseProfileCfg:
        key = str(name or self.default_noise_profile)
        if key in self.profiles:
            return self.profiles[key]
        if key == "none":
            return NoiseProfileCfg(name="none")
        raise KeyError(f"Unknown noise profile: {key!r}")


@dataclass(frozen=True)
class V3Config:
    root_dir: Path
    config_dir: Path
    sensor: SensorCfg
    controllers: ControllerCfg
    scenarios: ScenariosCfg
    benchmarks: BenchmarksCfg
    web: WebCfg
    report: ReportCfg
    odometry: OdometryCfg = field(default_factory=OdometryCfg)
    perception: PerceptionNoiseCfg = field(default_factory=PerceptionNoiseCfg)

    def ui_payload(self) -> dict[str, Any]:
        """Serializable UI/theme configuration served by GET /api/ui_config."""
        return {
            "protocol_version": self.web.protocol_version,
            "grid": {
                "partition_nx": self.web.partition_nx,
                "partition_ny": self.web.partition_ny,
                "node_area_nx": self.web.node_area_nx,
                "node_area_ny": self.web.node_area_ny,
                "gradient_grid_n": self.web.gradient_grid_n,
            },
            "explorers": list(self.benchmarks.explorers),
            "defaults": dict(self.benchmarks.defaults),
            "palette": dict(self.web.palette),
            "odometry": {
                "default_profile": self.odometry.default_profile,
                "profiles": list(self.odometry.profiles.keys()),
                "cbf_activation_margin": float(self.odometry.range_sensor.cbf_activation_margin),
                "range_max": float(self.odometry.range_sensor.max_range),
            },
            "perception": {
                "default_noise_profile": self.perception.default_noise_profile,
                "default_filter_mode": self.perception.default_filter_mode,
                "noise_profiles": list(self.perception.profiles.keys()) or ["none", "layer1_cv", "layer2_vlm"],
                "filter_modes": ["none", "hysteresis", "full_hmm"],
            },
            "sensor": {
                "max_visible_objects": self.sensor.max_visible_objects,
            },
        }


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _build_config(config_dir: Path) -> V3Config:
    root_dir = config_dir.parent

    s_raw = _read_yaml(config_dir / "v3_sensor.yaml")
    s_sec = s_raw.get("sensor", {}) if isinstance(s_raw.get("sensor"), dict) else {}
    r_sec = s_raw.get("robot", {}) if isinstance(s_raw.get("robot"), dict) else {}
    raw_kmax = s_sec.get("max_visible_objects", None)
    kmax_val: Optional[int] = None
    if raw_kmax is not None and str(raw_kmax).strip().lower() not in ("", "none", "null"):
        ki = int(raw_kmax)
        if ki > 0:
            kmax_val = max(2, ki)
    sensor = SensorCfg(
        r_min=float(s_sec.get("r_min", 1.0)),
        r_max=float(s_sec.get("r_max", 4.2)),
        alpha_deg=float(s_sec.get("alpha_deg", 45.0)),
        occlusion_3d_default=bool(s_sec.get("occlusion_3d_default", False)),
        max_visible_objects=kmax_val,
        robot_radius=float(r_sec.get("radius", 0.30)),
        dt=float(r_sec.get("dt", 0.05)),
        kinematics_default=str(r_sec.get("kinematics_default", "holonomic")),
    )

    c_raw = _read_yaml(config_dir / "v3_controllers.yaml")
    se2_sec = c_raw.get("se2", {}) if isinstance(c_raw.get("se2"), dict) else {}
    fun_sec = c_raw.get("funnel", {}) if isinstance(c_raw.get("funnel"), dict) else {}
    cbf_sec = c_raw.get("clf_cbf", {}) if isinstance(c_raw.get("clf_cbf"), dict) else {}
    pln_sec = c_raw.get("planner", {}) if isinstance(c_raw.get("planner"), dict) else {}
    controllers = ControllerCfg(
        se2_L=float(se2_sec.get("L", 1.0)),
        beta=float(se2_sec.get("beta", 8.0)),
        beta_excl=float(se2_sec.get("beta_excl", 14.0)),
        v_max=float(cbf_sec.get("v_max", fun_sec.get("v_max", 1.2))),
        omega_max=float(cbf_sec.get("omega_max", fun_sec.get("omega_max", 2.4))),
        align_tol=float(cbf_sec.get("align_tol", fun_sec.get("align_tol", 0.08))),
        max_align_steps=int(cbf_sec.get("max_align_steps", fun_sec.get("max_align_steps", 180))),
        vortex_gain=float(fun_sec.get("vortex_gain", 0.9)),
        safety_margin=float(cbf_sec.get("safety_margin", fun_sec.get("safety_margin", 0.12))),
        clf_rate=float(cbf_sec.get("clf_rate", 1.6)),
        cbf_rate=float(cbf_sec.get("cbf_rate", 3.0)),
        max_edge_steps=int(pln_sec.get("max_edge_steps", 320)),
        max_attempts=int(pln_sec.get("max_attempts", 60)),
        rot_cost=float(pln_sec.get("rot_cost", 1.0)),
        trans_cost=float(pln_sec.get("trans_cost", 3.0)),
    )

    sc_raw = _read_yaml(config_dir / "v3_scenarios.yaml")
    gtf_sec = sc_raw.get("gt_filter", {}) if isinstance(sc_raw.get("gt_filter"), dict) else {}
    scenarios = ScenariosCfg(
        extra_wall_margin=float(sc_raw.get("extra_wall_margin", 0.50)),
        wall_margin_frac=float(sc_raw.get("wall_margin_frac", 0.65)),
        ensure_visible_360=bool(sc_raw.get("ensure_visible_360", True)),
        start_margin=float(sc_raw.get("start_margin", 0.80)),
        min_cell_area_m2=float(gtf_sec.get("min_cell_area_m2", 0.15)),
        min_cell_volume_m2rad=float(gtf_sec.get("min_cell_volume_m2rad", 0.05)),
        default_procedural=dict(sc_raw.get("default_procedural", {})),
        panda3d_maps=dict(sc_raw.get("panda3d_maps", {})),
        presets=dict(sc_raw.get("presets", {})),
    )

    b_raw = _read_yaml(config_dir / "v3_benchmarks.yaml")
    benchmarks = BenchmarksCfg(
        runs_dir=str(b_raw.get("runs_dir", "log/v3_runs")),
        defaults=dict(b_raw.get("defaults", {})),
        explorers=tuple(str(x) for x in b_raw.get("explorers", BenchmarksCfg.explorers)),
        suites=dict(b_raw.get("suites", {})),
    )

    w_raw = _read_yaml(config_dir / "v3_web.yaml")
    g_sec = w_raw.get("grid", {}) if isinstance(w_raw.get("grid"), dict) else {}
    ca_sec = w_raw.get("cache", {}) if isinstance(w_raw.get("cache"), dict) else {}
    rp_sec = w_raw.get("replay", {}) if isinstance(w_raw.get("replay"), dict) else {}
    web = WebCfg(
        protocol_version=str(w_raw.get("protocol_version", "v3.1-ros-ready")),
        partition_nx=int(g_sec.get("partition_nx", 320)),
        partition_ny=int(g_sec.get("partition_ny", 320)),
        node_area_nx=int(g_sec.get("node_area_nx", 160)),
        node_area_ny=int(g_sec.get("node_area_ny", 160)),
        node_area_n_theta=int(g_sec.get("node_area_n_theta", 72)),
        gradient_grid_n=int(g_sec.get("gradient_grid_n", 31)),
        sandbox_gradient_grid_n=int(g_sec.get("sandbox_gradient_grid_n", 31)),
        gt_cache_max=int(ca_sec.get("gt_cache_max", 16)),
        area_cache_max=int(ca_sec.get("area_cache_max", 48)),
        partition_cache_max=int(ca_sec.get("partition_cache_max", 24)),
        replay_pos_delta_m=float(rp_sec.get("pos_delta_m", 0.06)),
        replay_angle_delta_deg=float(rp_sec.get("angle_delta_deg", 4.0)),
        replay_max_step_gap=int(rp_sec.get("max_step_gap", 20)),
        max_reasoning_log=int(rp_sec.get("max_reasoning_log", 220)),
        palette=dict(w_raw.get("palette", {})),
    )

    rep_raw = _read_yaml(config_dir / "v3_report.yaml")
    report = ReportCfg(
        report_dir=str(rep_raw.get("report_dir", "docs/04_thesis_report/v3_baseline")),
        runs_dir=str(rep_raw.get("runs_dir", b_raw.get("runs_dir", "log/v3_runs"))),
        dpi=int(rep_raw.get("dpi", 180)),
        groups=dict(rep_raw.get("groups", {})),
    )

    od_raw = _read_yaml(config_dir / "v3_odometry.yaml")
    od_sec = od_raw.get("odometry", {}) if isinstance(od_raw.get("odometry"), dict) else {}
    profs_raw = od_sec.get("profiles", {}) if isinstance(od_sec.get("profiles"), dict) else {}
    profiles: dict[str, OdomProfileCfg] = {}
    for pname, pdata in profs_raw.items():
        if not isinstance(pdata, dict):
            continue
        profiles[str(pname)] = OdomProfileCfg(
            name=str(pname),
            lin_std_per_sqrt_m=float(pdata.get("lin_std_per_sqrt_m", 0.0)),
            ang_std_per_sqrt_rad=float(pdata.get("ang_std_per_sqrt_rad", 0.0)),
            ang_from_trans_std=float(pdata.get("ang_from_trans_std", 0.0)),
            lin_bias_scale=float(pdata.get("lin_bias_scale", 0.0)),
            ang_bias_scale=float(pdata.get("ang_bias_scale", 0.0)),
        )
    if "zero" not in profiles:
        profiles["zero"] = OdomProfileCfg(name="zero")

    rs_sec = od_raw.get("range_sensor", {}) if isinstance(od_raw.get("range_sensor"), dict) else {}
    range_sensor = RangeSensorCfg(
        num_beams=int(rs_sec.get("num_beams", 72)),
        max_range=float(rs_sec.get("max_range", 2.5)),
        min_range=float(rs_sec.get("min_range", 0.05)),
        noise_std=float(rs_sec.get("noise_std", 0.0)),
        cbf_activation_margin=float(rs_sec.get("cbf_activation_margin", 0.85)),
        sector_deg=float(rs_sec.get("sector_deg", 15.0)),
    )

    odometry = OdometryCfg(
        default_profile=str(od_sec.get("default_profile", "zero")),
        profiles=profiles,
        range_sensor=range_sensor,
    )

    ns_raw = _read_yaml(config_dir / "v3_noise.yaml")
    ns_profs_raw = ns_raw.get("noise_profiles", {}) if isinstance(ns_raw.get("noise_profiles"), dict) else {}
    ns_profiles: dict[str, NoiseProfileCfg] = {}
    for pname, pdata in ns_profs_raw.items():
        if not isinstance(pdata, dict):
            continue
        ns_profiles[str(pname)] = NoiseProfileCfg(
            name=str(pname),
            fov_margin_m=float(pdata.get("fov_margin_m", 0.0)),
            fov_margin_rad=float(pdata.get("fov_margin_rad", 0.0)),
            p_miss_base=float(pdata.get("p_miss_base", 0.0)),
            p_miss_edge=float(pdata.get("p_miss_edge", 0.0)),
            p_fp_object=float(pdata.get("p_fp_object", 0.0)),
            left_flip_band_m=float(pdata.get("left_flip_band_m", 0.0)),
            p_left_flip_max=float(pdata.get("p_left_flip_max", 0.0)),
            front_flip_band_m=float(pdata.get("front_flip_band_m", 0.0)),
            p_front_flip_max=float(pdata.get("p_front_flip_max", 0.0)),
            p_rel_drop=float(pdata.get("p_rel_drop", 0.0)),
            latency_steps=int(pdata.get("latency_steps", 0)),
            obs_period_steps=max(1, int(pdata.get("obs_period_steps", 1))),
            bearing_noise_std_rad=float(pdata.get("bearing_noise_std_rad", 0.0)),
            depth_rel_noise_std=float(pdata.get("depth_rel_noise_std", 0.0)),
            depth_scale_bias_std=float(pdata.get("depth_scale_bias_std", 0.0)),
        )
    if "none" not in ns_profiles:
        ns_profiles["none"] = NoiseProfileCfg(name="none")

    flt_sec = ns_raw.get("filtering", {}) if isinstance(ns_raw.get("filtering"), dict) else {}
    hmm_sec = flt_sec.get("hmm", {}) if isinstance(flt_sec.get("hmm"), dict) else {}
    hmm_cfg = HMMResolverCfg(
        p_obj_miss=float(hmm_sec.get("p_obj_miss", 0.08)),
        p_obj_fp=float(hmm_sec.get("p_obj_fp", 0.03)),
        p_rel_flip=float(hmm_sec.get("p_rel_flip", 0.12)),
        stay_prob=float(hmm_sec.get("stay_prob", 0.72)),
        neighbor_prob=float(hmm_sec.get("neighbor_prob", 0.23)),
        reloc_prob=float(hmm_sec.get("reloc_prob", 0.02)),
        new_node_prior=float(hmm_sec.get("new_node_prior", 0.03)),
        new_node_confirm_steps=max(1, int(hmm_sec.get("new_node_confirm_steps", 3))),
        min_edge_evidence_keep=max(1, int(hmm_sec.get("min_edge_evidence_keep", 1))),
        switch_threshold=float(hmm_sec.get("switch_threshold", 0.55)),
        new_node_belief_threshold=float(hmm_sec.get("new_node_belief_threshold", 0.50)),
        tempering_penalty_rate=float(hmm_sec.get("tempering_penalty_rate", 0.35)),
        tempering_min_kappa=float(hmm_sec.get("tempering_min_kappa", 0.15)),
        unexplored_lc_share=float(hmm_sec.get("unexplored_lc_share", 0.25)),
    )
    filtering_cfg = FilteringCfg(
        confirm_frames=max(1, int(flt_sec.get("confirm_frames", 2))),
        coast_frames=max(0, int(flt_sec.get("coast_frames", 4))),
        egomotion_decay_rot=max(0, int(flt_sec.get("egomotion_decay_rot", 1))),
        rel_window=max(1, int(flt_sec.get("rel_window", 5))),
        rel_confirm_ratio=float(flt_sec.get("rel_confirm_ratio", 0.60)),
        r1_r3_motion_gating=bool(flt_sec.get("r1_r3_motion_gating", True)),
        hmm=hmm_cfg,
    )
    perception = PerceptionNoiseCfg(
        default_noise_profile=str(ns_raw.get("default_noise_profile", "none")),
        default_filter_mode=str(ns_raw.get("default_filter_mode", "none")),
        profiles=ns_profiles,
        filtering=filtering_cfg,
    )

    return V3Config(
        root_dir=root_dir,
        config_dir=config_dir,
        sensor=sensor,
        controllers=controllers,
        scenarios=scenarios,
        benchmarks=benchmarks,
        web=web,
        report=report,
        odometry=odometry,
        perception=perception,
    )


@lru_cache(maxsize=4)
def _load_cached(config_dir_str: str) -> V3Config:
    return _build_config(Path(config_dir_str))


def load_v3_config(config_dir: Optional[str | Path] = None) -> V3Config:
    """Load and cache Semantic States v3 YAML configuration files."""
    cdir = Path(config_dir) if config_dir is not None else _DEFAULT_CONFIG_DIR
    return _load_cached(str(cdir.resolve()))


def clear_v3_config_cache() -> None:
    _load_cached.cache_clear()
