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
    "scenarios.py",
    "config.py",
    "agent.py",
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
    "planner.py",
    "explorer.py",
    "exploration_utils.py",
    "explorers_advanced.py",
    "oracle_explorer.py",
    "agent.py",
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
