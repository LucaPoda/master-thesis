"""External simulator and ROS 2 backend adapters for Semantic States v4."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from semantic_states.adapters.panda3d_env import (
    Panda3DBackend,
    panda_to_rep103_pose,
    rep103_to_panda_yaw_deg,
    rep103_vel_to_panda_cmd,
)
from semantic_states.adapters.ros2_bridge import MockROS2Backend, ROS2Backend, ROS2TopicContract
from semantic_states.adapters.sim2d import Sim2DBackend
from semantic_states.core.config import load_config
from semantic_states.core.scenarios import load_scenario_preset
from semantic_states.core.types import BackendKind, KinematicsMode


def create_backend(
    backend: BackendKind = "sim2d",
    preset: str = "2obj",
    kinematics: KinematicsMode = "holonomic",
    headless: bool = True,
    use_graphics: bool = False,
    occlusion_3d: bool = False,
    map_path: Optional[str | Path] = None,
):
    """Instantiate a RobotBackend adapter by kind."""
    cfg = load_config()
    if backend == "sim2d":
        sc = load_scenario_preset(preset)
        return Sim2DBackend(
            world=sc["world"],
            sensor_config=sc["sensor_config"],
            start_pose=sc["start_pose"],
            kinematics=kinematics,
            obstacles=sc["obstacles"],
            room_bounds=sc["room_bounds"],
            robot_radius=cfg.sensor.robot_radius,
        )
    if backend == "panda3d":
        if map_path is None:
            rel = cfg.scenarios.panda3d_maps.get(preset, "config/maps/room_2obj.yaml")
            map_path = cfg.root_dir / rel
        return Panda3DBackend(
            map_path=map_path,
            kinematics=kinematics,
            headless=headless,
            use_graphics=use_graphics,
            occlusion_3d=occlusion_3d,
            robot_radius=cfg.sensor.robot_radius,
        )
    if backend == "ros2_mock":
        sc = load_scenario_preset(preset)
        return MockROS2Backend(
            sensor_config=sc["sensor_config"],
            kinematics=kinematics,
            robot_radius=cfg.sensor.robot_radius,
        )
    if backend == "ros2":
        sc = load_scenario_preset(preset)
        return ROS2Backend(
            sensor_config=sc["sensor_config"],
            kinematics=kinematics,
            robot_radius=cfg.sensor.robot_radius,
        )
    raise ValueError(f"Unsupported backend: {backend!r}")


__all__ = [
    "MockROS2Backend",
    "Panda3DBackend",
    "ROS2Backend",
    "ROS2TopicContract",
    "Sim2DBackend",
    "create_backend",
    "panda_to_rep103_pose",
    "rep103_to_panda_yaw_deg",
    "rep103_vel_to_panda_cmd",
]
