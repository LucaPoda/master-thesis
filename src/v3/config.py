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
    start_margin: float = 0.80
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
class V3Config:
    root_dir: Path
    config_dir: Path
    sensor: SensorCfg
    controllers: ControllerCfg
    scenarios: ScenariosCfg
    benchmarks: BenchmarksCfg
    web: WebCfg
    report: ReportCfg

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
    sensor = SensorCfg(
        r_min=float(s_sec.get("r_min", 1.0)),
        r_max=float(s_sec.get("r_max", 4.2)),
        alpha_deg=float(s_sec.get("alpha_deg", 45.0)),
        occlusion_3d_default=bool(s_sec.get("occlusion_3d_default", False)),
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
    scenarios = ScenariosCfg(
        extra_wall_margin=float(sc_raw.get("extra_wall_margin", 0.50)),
        start_margin=float(sc_raw.get("start_margin", 0.80)),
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

    return V3Config(
        root_dir=root_dir,
        config_dir=config_dir,
        sensor=sensor,
        controllers=controllers,
        scenarios=scenarios,
        benchmarks=benchmarks,
        web=web,
        report=report,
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
