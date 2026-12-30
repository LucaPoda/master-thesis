"""Level 1 — Static architectural isolation and hexagonal port checks for src/v3."""

from __future__ import annotations

import ast
from pathlib import Path

from v3 import ports

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
V3_DIR = ROOT_DIR / "src" / "v3"

FORBIDDEN_SIM_IMPORTS = {"panda3d", "graphic_engine", "world_state", "rclpy", "rospy", "fastapi", "uvicorn"}
METRIC_FREE_MODULES = (
    "walls.py",
    "graph.py",
    "planner.py",
    "explorer.py",
    "exploration_utils.py",
    "explorers_advanced.py",
    "explorers_egocentric.py",
    "image_controller.py",
    "scenarios.py",
    "config.py",
    "agent.py",
    "odometry.py",
    "range_sensor.py",
    "filtering.py",
)
CORE_NO_SIM_MODULES = (
    "__init__.py",
    "config.py",
    "scenarios.py",
    "types.py",
    "ports.py",
    "walls.py",
    "graph.py",
    "se2_cells.py",
    "exact_gt.py",
    "gt_graph.py",
    "controllers.py",
    "image_controller.py",
    "planner.py",
    "explorer.py",
    "exploration_utils.py",
    "explorers_advanced.py",
    "explorers_egocentric.py",
    "oracle_explorer.py",
    "agent.py",
    "odometry.py",
    "range_sensor.py",
    "filtering.py",
)
NO_ENV_GET_POSE_MODULES = (
    "agent.py",
    "explorer.py",
    "explorers_advanced.py",
    "explorers_egocentric.py",
    "image_controller.py",
    "exploration_utils.py",
    "planner.py",
    "range_sensor.py",
    "filtering.py",
)


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module.split(".")[0])
            found.add(node.module)
    return found


def _collect_imported_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.name)
    return names


def test_required_hexagonal_ports_exported():
    required = {
        "RobotEnv",
        "LocalPoseProvider",
        "LocalRangeSensor",
        "LocalGeometryProvider",
        "OracleGeometryProvider",
        "QualitativeSensor",
        "StateResolver",
        "CellController",
        "Explorer",
    }
    for name in required:
        assert hasattr(ports, name), f"Missing protocol {name} in v3.ports"


def test_core_modules_never_import_simulators_or_ros():
    for rel in CORE_NO_SIM_MODULES:
        path = V3_DIR / rel
        if not path.exists():
            continue
        imports = _collect_imports(path)
        bad = imports & FORBIDDEN_SIM_IMPORTS
        assert not bad, f"{rel} illegally imports simulator/ROS module(s): {sorted(bad)}"
        assert not any(imp.startswith("v3.adapters") for imp in imports), (
            f"{rel} illegally imports v3.adapters"
        )
        assert not any(imp.startswith("v3.web") for imp in imports), (
            f"{rel} illegally imports v3.web"
        )


def test_metric_free_modules_do_not_depend_on_oracle_geometry():
    for rel in METRIC_FREE_MODULES:
        path = V3_DIR / rel
        assert path.exists(), f"Expected metric-free module src/v3/{rel} to exist"
        imports = _collect_imports(path)
        names = _collect_imported_names(path)
        assert "OracleGeometryProvider" not in names, (
            f"{rel} must stay metric-free and not import OracleGeometryProvider"
        )
        assert not any(imp.startswith("v3.adapters") for imp in imports), (
            f"{rel} must not import adapters"
        )
        assert not any(imp.startswith("v3.sensors.oracle") for imp in imports), (
            f"{rel} must not import oracle sensor"
        )
        assert not any(imp.startswith("v3.oracle_explorer") for imp in imports), (
            f"{rel} must not import benchmark-only oracle_explorer"
        )


def _has_env_get_pose_call(tree: ast.AST) -> bool:
    """Return True if AST contains `env.get_pose()` or `<x>.env.get_pose()`."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "get_pose":
            continue
        val = func.value
        if isinstance(val, ast.Name) and val.id == "env":
            return True
        if isinstance(val, ast.Attribute) and val.attr == "env":
            return True
    return False


def test_local_pipeline_never_calls_env_get_pose():
    for rel in NO_ENV_GET_POSE_MODULES:
        path = V3_DIR / rel
        assert path.exists(), f"Expected module src/v3/{rel} to exist"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert not _has_env_get_pose_call(tree), (
            f"{rel} must use LocalPoseProvider / agent.get_pose() instead of env.get_pose()"
        )

    odom_path = V3_DIR / "odometry.py"
    assert odom_path.exists(), "Expected src/v3/odometry.py to exist"
    odom_tree = ast.parse(odom_path.read_text(encoding="utf-8"), filename=str(odom_path))
    for node in ast.walk(odom_tree):
        if isinstance(node, ast.ClassDef) and node.name in ("LocalOdometry", "ExternalOdometry"):
            assert not _has_env_get_pose_call(node), (
                f"{node.name} must never call env.get_pose()"
            )


def test_cells_and_controllers_use_local_geometry_provider_not_oracle():
    for rel in ("se2_cells.py", "controllers.py"):
        path = V3_DIR / rel
        names = _collect_imported_names(path)
        assert "OracleGeometryProvider" not in names, (
            f"{rel} should depend on LocalGeometryProvider, not OracleGeometryProvider"
        )
        assert "LocalGeometryProvider" in names, (
            f"{rel} must import LocalGeometryProvider"
        )


def test_local_estimator_completely_removed():
    assert not (V3_DIR / "local_estimator.py").exists(), "src/v3/local_estimator.py must be deleted"
    forbidden = {"LocalLandmarkEstimator", "EstimatedGeometryProvider"}
    for path in sorted(V3_DIR.rglob("*.py")):
        imports = _collect_imports(path)
        names = _collect_imported_names(path)
        rel = path.relative_to(V3_DIR)
        assert not (names & forbidden), (
            f"{rel} must NOT import centroid estimator classes: {sorted(names & forbidden)}"
        )
        assert "v3.local_estimator" not in imports, (
            f"{rel} must NOT import v3.local_estimator"
        )


def test_egocentric_explorer_never_uses_range_sensor_for_planning():
    path = V3_DIR / "explorers_egocentric.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "scan", (
                "explorers_egocentric.py must NOT call range_sensor.scan() — "
                "the distance sensor is strictly for local anti-collision CBF!"
            )
    assert "_widest_lidar_angle" not in src
    assert "_lidar_corridor_clearance" not in src
