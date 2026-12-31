"""Contract tests for MockROS2Backend and lazy-rclpy ROS2Backend."""

from __future__ import annotations

import math

import pytest

from semantic_states.adapters import MockROS2Backend, ROS2Backend, ROS2TopicContract
from semantic_states.core.ports import RobotBackend
from semantic_states.core.types import VelocityCmd


def test_mock_ros2_backend_contract_and_estop():
    topics = ROS2TopicContract()
    assert topics.cmd_vel == "/cmd_vel"
    assert topics.command == "/semantic_states/command"
    assert topics.snapshot == "/semantic_states/snapshot"

    mock = MockROS2Backend(kinematics="diff_drive", topics=topics)
    assert isinstance(mock, RobotBackend)
    assert mock.capabilities.backend_kind == "ros2_mock"
    assert mock.capabilities.supports_gt_pose is False
    assert mock.get_gt_pose() is None

    st = mock.step_velocity(VelocityCmd(0.5, 0.9, 0.2), dt=0.1)
    # diff_drive zeros vy
    assert mock.published_cmd_vel[-1] == (0.5, 0.0, 0.2)
    assert math.isclose(st.odom_pose.x, 0.05, abs_tol=1e-9)

    es = mock.emergency_stop()
    assert es.estop_active is True
    assert mock.published_cmd_vel[-1] == (0.0, 0.0, 0.0)


def test_ros2_backend_imports_without_rclpy():
    stub = ROS2Backend(kinematics="diff_drive")
    assert isinstance(stub, RobotBackend)
    assert stub.capabilities.backend_kind == "ros2"
    assert stub.get_gt_pose() is None
    assert stub.emergency_stop().estop_active is True
    with pytest.raises(NotImplementedError):
        stub.set_gt_pose(stub.get_odometry())
