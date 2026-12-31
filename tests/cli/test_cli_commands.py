"""Smoke tests for Fase 0 CLI subcommands."""

from __future__ import annotations

import json

from semantic_states.cli.app import main as cli_main


def test_cli_inspect_cone(capsys):
    rc = cli_main(["inspect-cone", "--r-min", "1.0", "--r-max", "4.2", "--alpha-deg", "45"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["command"] == "inspect-cone"
    assert len(data["samples"]) == 5


def test_cli_inspect_fiber(capsys):
    rc = cli_main(["inspect-fiber", "--preset", "2obj", "--qx", "0.0", "--qy", "-1.6"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["preset"] == "2obj"
    assert data["num_distinct_states"] >= 3


def test_cli_sim_smoke_all_backends(capsys):
    for backend in ("sim2d", "panda3d", "ros2_mock"):
        rc = cli_main(["sim-smoke", "--backend", backend, "--preset", "2obj", "--steps", "3"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["backend"] == backend
        assert data["estop_active"] is True


def test_cli_inspect_barriers(capsys):
    rc = cli_main(["inspect-barriers", "--preset", "2obj", "--beta", "10"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["command"] == "inspect-barriers"
    assert data["preset"] == "2obj"
    assert data["beta"] == 10.0
    assert data["max_grad_error"] < 1e-4


def test_cli_test_hop_sim2d_and_panda3d(capsys):
    for backend, ctrl, kin in (
        ("sim2d", "egocentric", "holonomic"),
        ("panda3d", "clf_cbf", "diff_drive"),
    ):
        rc = cli_main(["test-hop", "--backend", backend, "--controller", ctrl, "--kinematics", kin, "--preset", "2obj"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["command"] == "test-hop"
        assert data["backend"] == backend
        assert data["controller"] == ctrl
        assert data["kinematics"] == kin
        assert data["collisions"] == 0
        assert data["ok"] is True


def test_cli_qsr_geometry_presets(capsys):
    for preset, exp_fl, exp_ff, exp_flf in (
        ("worked_n3", 7, 6, 21),
        ("equilateral_3", 7, 6, 18),
        ("convex_4", 18, 18, None),
        ("interior_4", 18, 18, None),
        ("cocircular_4", 18, 18, 71),
        ("random_5", 41, 46, 186),
    ):
        rc = cli_main(["qsr-geometry", "--preset", preset, "--r-nyquist", "0.30"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["command"] == "qsr-geometry"
        assert data["preset"] == preset
        assert data["F_L"] == exp_fl
        assert data["F_F"] == exp_ff
        if exp_flf is not None:
            assert data["F_LF"] == exp_flf
        assert data["nyquist"]["stable_count"] + data["nyquist"]["sliver_count"] == data["nyquist"]["total_clipped_cells"]
        if preset == "convex_4":
            assert data["n4_diagnostics"]["order_type"] == "convex_quad"
            assert data["n4_diagnostics"]["actual_outer_orders"] == 14
        elif preset == "interior_4":
            assert data["n4_diagnostics"]["order_type"] == "interior_point"
            assert data["n4_diagnostics"]["actual_outer_orders"] == 12
        elif preset == "cocircular_4":
            assert data["n4_diagnostics"]["delaunay"]["is_near_cocircular"] is True
