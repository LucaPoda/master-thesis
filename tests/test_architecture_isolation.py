"""Static AST isolation tests enforcing the 5 non-negotiable architectural rules."""

from __future__ import annotations

import ast
from pathlib import Path

from semantic_states.core import ports

ROOT_DIR = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT_DIR / "src" / "semantic_states"
MATH_DIR = PKG_DIR / "math"
ADAPTERS_DIR = PKG_DIR / "adapters"

ALLOWED_MATH_TOP_IMPORTS = {
    "__future__",
    "math",
    "itertools",
    "functools",
    "typing",
    "dataclasses",
    "numpy",
    "scipy",
}

FORBIDDEN_SIM_ROS_TOP = {"panda3d", "direct", "rclpy", "rospy", "fastapi", "uvicorn"}
FORBIDDEN_CENTROID_NAMES = {"LocalLandmarkEstimator", "EstimatedGeometryProvider", "LandmarkEstimate"}


def _collect_imports(py_file: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (top_level_modules, full_module_names, imported_symbols)."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    tops: set[str] = set()
    fulls: set[str] = set()
    syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
                fulls.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            tops.add(node.module.split(".")[0])
            fulls.add(node.module)
            for alias in node.names:
                syms.add(alias.name)
    return tops, fulls, syms


def test_required_hexagonal_ports_exported():
    required = {
        "RobotEnv",
        "RobotBackend",
        "CommandBus",
        "LocalPoseProvider",
        "LocalRangeSensor",
        "LocalGeometryProvider",
        "OracleGeometryProvider",
        "QualitativeSensor",
        "EgocentricVisualSensor",
        "DepthOrderEstimator",
        "StateResolver",
        "CellController",
        "QSRInferenceEngine",
        "ProbeSelector",
        "Navigator",
        "Explorer",
    }
    for name in required:
        assert hasattr(ports, name), f"Missing protocol {name} in semantic_states.core.ports"


def test_rule1_math_modules_are_pure_stateless():
    math_files = sorted(MATH_DIR.glob("*.py"))
    assert math_files, "Expected files inside src/semantic_states/math/"
    assert (MATH_DIR / "fields.py").exists(), "Expected math/fields.py to be checked under Rule 1"
    assert (MATH_DIR / "combinatorics.py").exists(), "Expected math/combinatorics.py to be checked under Rule 1"
    for py_file in math_files:
        if py_file.name == "__init__.py":
            continue
        tops, fulls, _syms = _collect_imports(py_file)
        for mod in fulls:
            top = mod.split(".")[0]
            if top in ALLOWED_MATH_TOP_IMPORTS:
                continue
            if mod.startswith("semantic_states.core.types") or mod.startswith("semantic_states.math"):
                continue
            raise AssertionError(f"Rule 1 violated: {py_file.name} illegally imports {mod!r}")
        assert not (tops & FORBIDDEN_SIM_ROS_TOP), f"Rule 1 violated in {py_file.name}: {tops & FORBIDDEN_SIM_ROS_TOP}"


def test_rule2_metric_free_isolation():
    metric_free_dirs = [PKG_DIR / "qsr", PKG_DIR / "planning", PKG_DIR / "exploration"]
    metric_free_files = [
        PKG_DIR / "control" / "egocentric.py",
        PKG_DIR / "perception" / "odometry.py",
        PKG_DIR / "perception" / "range_sensor.py",
    ]
    targets: list[Path] = []
    for d in metric_free_dirs:
        if d.exists():
            targets.extend(sorted(d.rglob("*.py")))
    for f in metric_free_files:
        if f.exists():
            targets.append(f)
    assert (PKG_DIR / "planning" / "hop_runner.py").exists(), "Expected planning/hop_runner.py under Rule 2"
    assert (PKG_DIR / "qsr" / "salience.py").exists(), "Expected qsr/salience.py under Rule 2"

    for py_file in targets:
        tops, fulls, syms = _collect_imports(py_file)
        rel = py_file.relative_to(PKG_DIR)
        assert not (tops & FORBIDDEN_SIM_ROS_TOP), f"Rule 2 violated in {rel}: {tops & FORBIDDEN_SIM_ROS_TOP}"
        assert "OracleGeometryProvider" not in syms, f"Rule 2 violated in {rel}: imports OracleGeometryProvider"
        assert not any(m.startswith("semantic_states.adapters") for m in fulls), f"Rule 2 violated in {rel}: imports adapters"
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("get_pose", "get_gt_pose"):
                    val = node.func.value
                    if isinstance(val, ast.Name) and val.id in ("env", "backend"):
                        raise AssertionError(f"Rule 2 violated: {rel} calls {val.id}.{node.func.attr}()")
                if py_file.is_relative_to(PKG_DIR / "planning") and node.func.attr == "scan":
                    raise AssertionError(f"Rule 2 violated: planning module {rel} calls .scan()")


def test_rule3_shape_committee_confined_to_qsr():
    forbidden_consumers = [PKG_DIR / "control", PKG_DIR / "planning", PKG_DIR / "core" / "graph.py", PKG_DIR / "exploration" / "fast_tour.py"]
    for item in forbidden_consumers:
        if not item.exists():
            continue
        files = [item] if item.is_file() else sorted(item.rglob("*.py"))
        for py_file in files:
            _tops, fulls, _syms = _collect_imports(py_file)
            assert not any("shape_committee" in m for m in fulls), (
                f"Rule 3 violated: {py_file.relative_to(PKG_DIR)} imports shape_committee"
            )


def test_rule4_zero_persistent_centroids_anywhere():
    for py_file in sorted(PKG_DIR.rglob("*.py")):
        _tops, fulls, syms = _collect_imports(py_file)
        rel = py_file.relative_to(PKG_DIR)
        assert not (syms & FORBIDDEN_CENTROID_NAMES), f"Rule 4 violated in {rel}: {syms & FORBIDDEN_CENTROID_NAMES}"
        assert not any("local_estimator" in m for m in fulls), f"Rule 4 violated in {rel}: imports local_estimator"
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in FORBIDDEN_CENTROID_NAMES:
                raise AssertionError(f"Rule 4 violated: {rel} defines forbidden class {node.name}")


def test_rule5_simulators_and_ros_confined_to_adapters_and_rclpy_lazy():
    for py_file in sorted(PKG_DIR.rglob("*.py")):
        rel = py_file.relative_to(PKG_DIR)
        tops, fulls, _syms = _collect_imports(py_file)
        in_adapters = py_file.is_relative_to(ADAPTERS_DIR)
        if not in_adapters:
            bad = tops & {"panda3d", "direct", "rclpy", "rospy"}
            assert not bad, f"Rule 5 violated: {rel} imports {sorted(bad)} outside adapters/"
            assert not any(m in ("world_state", "graphic_engine", "core_types") for m in fulls), (
                f"Rule 5 violated: {rel} imports legacy v2 module"
            )

    # Specifically verify rclpy is NEVER imported at module level in ros2_bridge.py
    ros_bridge = ADAPTERS_DIR / "ros2_bridge.py"
    tree = ast.parse(ros_bridge.read_text(encoding="utf-8"), filename=str(ros_bridge))
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert alias.name.split(".")[0] not in ("rclpy", "rospy", "geometry_msgs"), (
                    f"Rule 5 violated: top-level ROS import {alias.name!r} in ros2_bridge.py"
                )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
            assert stmt.module.split(".")[0] not in ("rclpy", "rospy", "geometry_msgs"), (
                f"Rule 5 violated: top-level ROS import from {stmt.module!r} in ros2_bridge.py"
            )
