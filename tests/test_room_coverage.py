import pytest
import numpy as np
import yaml
from pathlib import Path

from map_generator import MapGenerator, generate_room_coverage
from controllers import TrajectoryController
from core_types import PerceptionInput, AgentState, MovementCommand

def test_room_coverage_single_room():
    cfg = {"num_rooms": 1, "room_size": 20.0, "doors": {}}
    wps = generate_room_coverage(cfg)
    assert len(wps) > 0
    # Must have scan at center (10, 10)
    scans = [w for w in wps if w.get("type") == "scan"]
    assert len(scans) >= 4
    for s in scans:
        assert s["x"] == 10.0 and s["y"] == 10.0
        assert s["yaw"] in [0, 90, 180, 270]
        
    # Check that movement waypoints are >= 2.0m away from walls (walls at 0 and 20)
    moves = [w for w in wps if w.get("type") == "move"]
    for m in moves:
        assert m["x"] >= 2.0 and m["x"] <= 18.0
        assert m["y"] >= 2.0 and m["y"] <= 18.0

def test_room_coverage_default_map():
    cfg = {"world_size": [200, 200, 1], "objects": {}}
    wps = generate_room_coverage(cfg)
    assert len(wps) > 0
    scans = [w for w in wps if w.get("type") == "scan"]
    assert len(scans) >= 4
    for s in scans:
        assert s["x"] == 0.0 and s["y"] == 0.0

def test_room_coverage_multi_room():
    root_path = Path(__file__).resolve().parent.parent
    gen_cfg = yaml.safe_load(open(root_path / "config" / "config_generator.yaml", "r"))
    
    for n in [2, 3, 4, 6]:
        generator = MapGenerator(level=1, num_rooms=n, config=gen_cfg)
        map_data = generator.generate()
        wps = generate_room_coverage(map_data)
        
        assert len(wps) > 0
        grid_cols = int(np.ceil(np.sqrt(n)))
        valid_rooms = {(i % grid_cols, i // grid_cols) for i in range(n)}
        room_size = map_data["room_size"]
        
        # Center of room (0,0) must be visited first
        assert wps[0]["x"] == room_size / 2.0
        assert wps[0]["y"] == room_size / 2.0
        
        # Room centers must have 4 scan waypoints
        visited_room_centers = set()
        for w in wps:
            if w.get("type") == "scan":
                c = int(w["x"] // room_size)
                r = int(w["y"] // room_size)
                assert (c, r) in valid_rooms
                visited_room_centers.add((c, r))
                
        # All valid rooms must be visited with scans
        assert visited_room_centers == valid_rooms

def test_trajectory_controller_stuck_recovery():
    wps = [
        {"x": 10.0, "y": 10.0, "z": 1.5, "type": "move"},
        {"x": 20.0, "y": 10.0, "z": 1.5, "type": "move"}
    ]
    ctrl = TrajectoryController(wps)
    state = AgentState(position=np.array([5.0, 5.0, 1.5]), yaw=0.0, pitch=0.0)
    inp = PerceptionInput(agent_state=state)
    
    # Run stationary for > 1.0s (stuck timeout)
    for _ in range(12):
        cmd = ctrl.get_command(inp, dt=0.1)
        
    # Recovery should trigger: backward motion + CW right turn (-yaw in Panda3D Z-up)
    cmd_rec = ctrl.get_command(inp, dt=0.1)
    assert ctrl.recovery_timer > 0.0
    assert cmd_rec.yaw_delta < 0.0

def test_trajectory_controller_boundary_clamping():
    map_cfg = {"world_size": [10.0, 10.0, 1.0]}
    wps = [{"x": 100.0, "y": 100.0, "z": 1.5, "type": "move"}]
    ctrl = TrajectoryController(wps, map_config=map_cfg)
    
    # Position right at positive boundary (max_x = 4.0)
    state = AgentState(position=np.array([4.0, 4.0, 1.5]), yaw=0.0, pitch=0.0)
    inp = PerceptionInput(agent_state=state)
    cmd = ctrl.get_command(inp, dt=0.1)
    
    # Velocity towards +x and +y should be clamped to 0.0
    assert cmd.velocity[0] <= 0.0
    assert cmd.velocity[1] <= 0.0

def test_world_state_solid_obstacle_collision():
    from world_state import WorldState
    map_cfg = {
        "world_size": [40.0, 40.0, 1.0],
        "agent_start_pos": [5.0, 5.0, 1.5],
        "agent_start_yaw": 0.0,
        "objects": {
            "TABLE_1": {"center": [5.0, 7.0, 0.5], "extensions": [1.0, 1.0, 0.5], "color": [0.6, 0.3, 0.1, 1.0]}
        }
    }
    ws = WorldState(map_cfg)
    # Attempt to walk straight into TABLE_1 at (5.0, 7.0)
    for _ in range(15):
        ws.apply_command(MovementCommand(velocity=np.array([0.0, 2.0, 0.0]), yaw_delta=0.0, pitch_delta=0.0), dt=0.1)
    # Agent must be stopped before penetrating TABLE_1's front edge (7.0 - 1.0 - 0.30 = 5.70)
    assert ws.get_agent_state().position[1] <= 5.71

def test_wall_line_of_sight_occlusion():
    from perception_system import VLMPerceptionSystem
    vlm = VLMPerceptionSystem({"fov_horizontal": 90.0, "fov_vertical": 60.0})
    wall_boxes = [(0.0, 20.0, 19.75, 20.25)]  # Horizontal wall at y=20
    # Target behind wall at (10, 25) from agent at (10, 10) must be occluded
    assert vlm._is_occluded_by_walls(np.array([10.0, 10.0]), np.array([10.0, 25.0]), wall_boxes) is True
    # Target in same room at (10, 15) must not be occluded
    assert vlm._is_occluded_by_walls(np.array([10.0, 10.0]), np.array([10.0, 15.0]), wall_boxes) is False
