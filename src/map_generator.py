import yaml
import random
import numpy as np
from pathlib import Path
from datetime import datetime

class MapGenerator:
    def __init__(self, level: int, num_rooms: int, config: dict):
        self.level = level
        self.num_rooms = num_rooms
        
        gen_cfg = config.get("generator", {})
        self.room_size = gen_cfg.get("room_size", 20.0)
        self.wall_thick = gen_cfg.get("wall_thickness", 0.5)
        self.wall_height = gen_cfg.get("wall_height", 3.0)
        self.density = gen_cfg.get("density", 1.0)
        self.margin = gen_cfg.get("margin", 0.2)
        
        self.objects = {}
        self.doors = {}
        self.path_segments = []
        self.obj_counter = 0

    def _dist_to_segment(self, p, a, b):
        """Calcola la distanza minima tra un punto 2D 'p' e un segmento definito dai punti 'a' e 'b'."""
        p = np.array(p[:2])
        a = np.array(a)
        b = np.array(b)
        ab = b - a
        ap = p - a
        
        if np.dot(ab, ab) == 0:
            return np.linalg.norm(ap)
            
        t = max(0, min(1, np.dot(ap, ab) / np.dot(ab, ab)))
        closest = a + t * ab
        return np.linalg.norm(p - closest)

    def _is_on_path(self, center, extents):
        """
        Verifica se un oggetto blocca la traiettoria dell'agente. 
        Mantiene liberi i segmenti di linea che uniscono il centro della stanza 
        alle sue porte (o il perimetro interno) con un raggio di tolleranza calcolato sugli ingombri.
        Garantisce una clearance di sicurezza >= 1.5m da qualsiasi ostacolo.
        """
        clearance = max(extents[0], extents[1]) + 1.5 # Ingombro oggetto + >= 1.5m di passaggio sicuro
        for seg in self.path_segments:
            if self._dist_to_segment(center, seg[0], seg[1]) < clearance:
                return True
        return False

    def _check_overlap(self, center, extents):
        # 1. Controlla che non ostruisca i percorsi di transito
        if self._is_on_path(center, extents):
            return True
            
        # 2. Controlla collisioni geometriche con altri oggetti
        c1 = np.array(center)
        e1 = np.array(extents)
        for obj_data in self.objects.values():
            c2 = np.array(obj_data["center"])
            e2 = np.array(obj_data["extensions"])
            
            overlap = True
            for i in range(3):
                if abs(c1[i] - c2[i]) >= (e1[i] + e2[i] + self.margin):
                    overlap = False
                    break
            if overlap:
                return True
        return False

    def _add_object(self, prefix, center, extents, color):
        name = f"{prefix}_{self.obj_counter}"
        self.objects[name] = {
            "center": [round(float(c), 2) for c in center],
            "extensions": [round(float(e), 2) for e in extents],
            "color": [round(float(c), 2) for c in color]
        }
        self.obj_counter += 1
        return name

    def generate(self) -> dict:
        self.objects = {}
        self.doors = {}
        self.path_segments = []
        self.obj_counter = 0
        
        grid_cols = int(np.ceil(np.sqrt(self.num_rooms)))
        self.world_dim = grid_cols * self.room_size + 50
        world_size = [self.world_dim, self.world_dim, 1]
        
        if self.level == 0:
            self._generate_level_0()
        else:
            self._generate_rooms()
            if self.level >= 1:
                self._generate_level_1()
            if self.level >= 2:
                self._generate_level_2()
            if self.level >= 3:
                self._generate_level_3()

        # FIX: Allinea lo spawn (Z=1.50) al primo waypoint della traiettoria generata
        agent_spawn_z = 1.50

        return {
            "world_size": world_size,
            "num_rooms": self.num_rooms,
            "room_size": self.room_size,
            "ground_color": [0.2, 0.2, 0.2, 1.0],
            "agent_start_pos": [self.room_size/2, self.room_size/2, agent_spawn_z],
            "agent_start_yaw": 0.0,
            "objects": self.objects,
            "doors": self.doors
        }

    def _generate_level_0(self):
        num_objects = int(15 * self.num_rooms * self.density)
        for _ in range(num_objects):
            extents = [random.uniform(0.5, 2.0) for _ in range(3)]
            for _ in range(50): 
                center = [
                    random.uniform(-self.world_dim/2, self.world_dim/2), 
                    random.uniform(-self.world_dim/2, self.world_dim/2), 
                    extents[2] + random.uniform(0, 5)
                ]
                if not self._check_overlap(center, extents):
                    color = [random.random(), random.random(), random.random(), 1.0]
                    self._add_object("RND", center, extents, color)
                    break

    def _create_wall_with_door(self, prefix, center, extents, is_horizontal, color, wall_id):
        door_width = 3.0
        door_height = 2.0
        
        axis_idx = 0 if is_horizontal else 1
        wall_length = extents[axis_idx] * 2
        start = center[axis_idx] - extents[axis_idx]
        
        # Le porte sono piazzate casualmente lungo il muro
        door_center_1d = random.uniform(
            start + door_width/2 + 1.0, 
            start + wall_length - door_width/2 - 1.0
        )
        
        if is_horizontal:
            door_x = door_center_1d
            door_y = center[1]
        else:
            door_x = center[0]
            door_y = door_center_1d
            
        # Salva le coordinate esatte della porta per i waypoint successivi
        door_key = f"{wall_id[0]}_{wall_id[1]}_{wall_id[2]}"
        self.doors[door_key] = {'x': door_x, 'y': door_y}
        
        # Definisci i segmenti di linea chiari per il passaggio dalla porta ai centri delle stanze adiacenti
        grid_cols = int(np.ceil(np.sqrt(self.num_rooms)))
        c, r = wall_id[1], wall_id[2]
        
        # Segmento verso Stanza 1 (sempre c, r se valida)
        if 0 <= c < grid_cols and 0 <= r < grid_cols and (c + r * grid_cols) < self.num_rooms:
            cx1 = c * self.room_size + self.room_size / 2.0
            cy1 = r * self.room_size + self.room_size / 2.0
            self.path_segments.append(((cx1, cy1), (door_x, door_y)))
            
        # Segmento verso Stanza 2 (se c'è una stanza adiacente valida)
        r2 = r - 1 if is_horizontal else r
        c2 = c if is_horizontal else c - 1
            
        if 0 <= c2 < grid_cols and 0 <= r2 < grid_cols and (c2 + r2 * grid_cols) < self.num_rooms:
            cx2 = c2 * self.room_size + self.room_size / 2.0
            cy2 = r2 * self.room_size + self.room_size / 2.0
            self.path_segments.append(((cx2, cy2), (door_x, door_y)))
        
        # Creazione dei blocchi del muro fisici
        len_1 = door_center_1d - (door_width / 2) - start
        if len_1 > 0.1:
            c1 = list(center)
            c1[axis_idx] = start + len_1 / 2
            e1 = list(extents)
            e1[axis_idx] = len_1 / 2
            self._add_object(f"{prefix}_A", c1, e1, color)
            
        end = start + wall_length
        len_2 = end - (door_center_1d + door_width / 2)
        if len_2 > 0.1:
            c2 = list(center)
            c2[axis_idx] = end - len_2 / 2
            e2 = list(extents)
            e2[axis_idx] = len_2 / 2
            self._add_object(f"{prefix}_B", c2, e2, color)

    def _generate_rooms(self):
        grid_cols = int(np.ceil(np.sqrt(self.num_rooms)))
        built_walls = set()
        
        for i in range(self.num_rooms):
            col = i % grid_cols
            row = i // grid_cols
            color = [0.85, 0.85, 0.85, 1.0]
            
            walls_to_build = [
                ("H", col, row),     
                ("H", col, row - 1), 
                ("V", col, row),     
                ("V", col - 1, row)  
            ]
            
            for wall_id in walls_to_build:
                if wall_id in built_walls:
                    continue
                
                orientation, c, r = wall_id
                prefix = f"WALL_{orientation}_{c}_{r}"
                
                if orientation == "H":
                    center = [c * self.room_size + self.room_size/2, r * self.room_size + self.room_size, self.wall_height/2]
                    extents = [self.room_size/2, self.wall_thick/2, self.wall_height/2]
                    self._create_wall_with_door(prefix, center, extents, True, color, wall_id)
                else:
                    center = [c * self.room_size + self.room_size, r * self.room_size + self.room_size/2, self.wall_height/2]
                    extents = [self.wall_thick/2, self.room_size/2, self.wall_height/2]
                    self._create_wall_with_door(prefix, center, extents, False, color, wall_id)
                
                built_walls.add(wall_id)

        # Se c'è una sola stanza, proteggi il percorso perimetrale interno e il centro da ostacoli
        if self.num_rooms == 1:
            margin = 3.0
            cx = self.room_size / 2.0
            cy = self.room_size / 2.0
            min_x, max_x = margin, self.room_size - margin
            min_y, max_y = margin, self.room_size - margin
            self.path_segments.append(((cx, cy), (min_x, min_y)))
            self.path_segments.append(((min_x, min_y), (max_x, min_y)))
            self.path_segments.append(((max_x, min_y), (max_x, max_y)))
            self.path_segments.append(((max_x, max_y), (min_x, max_y)))
            self.path_segments.append(((min_x, max_y), (min_x, min_y)))
            self.path_segments.append(((min_x, min_y), (cx, cy)))

    def _generate_level_1(self):
        inner_size = self.room_size - (self.wall_thick * 2) - 1.0
        grid_cols = int(np.ceil(np.sqrt(self.num_rooms)))
        num_items = int(5 * self.density)
        
        for i in range(self.num_rooms):
            col = i % grid_cols
            row = i // grid_cols
            offset_x = col * self.room_size + self.room_size/2
            offset_y = row * self.room_size + self.room_size/2
            
            for _ in range(num_items):
                ext = [random.uniform(0.5, 1.5), random.uniform(0.5, 1.5), random.uniform(0.5, 1.5)]
                for _ in range(20):
                    center = [
                        offset_x + random.uniform(-inner_size/2, inner_size/2),
                        offset_y + random.uniform(-inner_size/2, inner_size/2),
                        ext[2]
                    ]
                    if not self._check_overlap(center, ext):
                        self._add_object("FLOOR", center, ext, [0.3, 0.5, 0.8, 1.0])
                        break

    def _generate_level_2(self):
        inner_size = self.room_size - (self.wall_thick * 2) - 1.0
        grid_cols = int(np.ceil(np.sqrt(self.num_rooms)))
        num_tables = max(1, int(3 * self.density))
        
        for i in range(self.num_rooms):
            col = i % grid_cols
            row = i // grid_cols
            offset_x = col * self.room_size + self.room_size/2
            offset_y = row * self.room_size + self.room_size/2
            
            for _ in range(num_tables):
                t_ext = [random.uniform(1.0, 2.0), random.uniform(1.0, 2.0), 0.5]
                t_center = [0, 0, 0]
                placed = False
                
                for _ in range(20):
                    t_center = [
                        offset_x + random.uniform(-inner_size/2, inner_size/2),
                        offset_y + random.uniform(-inner_size/2, inner_size/2),
                        t_ext[2]
                    ]
                    if not self._check_overlap(t_center, t_ext):
                        self._add_object("TABLE", t_center, t_ext, [0.6, 0.3, 0.1, 1.0])
                        placed = True
                        break
                
                if placed:
                    for _ in range(max(1, int(1 * self.density))):
                        o_ext = [random.uniform(0.2, 0.4), random.uniform(0.2, 0.4), random.uniform(0.2, 0.5)]
                        o_center = [
                            t_center[0] + random.uniform(-t_ext[0]*0.5, t_ext[0]*0.5),
                            t_center[1] + random.uniform(-t_ext[1]*0.5, t_ext[1]*0.5),
                            (t_center[2] + t_ext[2]) + o_ext[2] 
                        ]
                        self._add_object("ONTOP", o_center, o_ext, [0.9, 0.1, 0.1, 1.0])

    def _generate_level_3(self):
        wall_pieces = [(k, v) for k, v in self.objects.items() if "WALL_" in k and not k.endswith("_TOP")]
        num_wall_objs = int(len(wall_pieces) * 0.4 * self.density)
        
        for _ in range(num_wall_objs):
            w_name, w_data = random.choice(wall_pieces)
            c_w = w_data["center"]
            e_w = w_data["extensions"]
            is_horizontal = e_w[0] > e_w[1]
            p_ext = [random.uniform(0.4, 1.2), random.uniform(0.4, 1.2), random.uniform(0.4, 1.0)]
            side = random.choice([1, -1]) 
            offset_from_wall = self.margin + 0.02
            
            if is_horizontal:
                p_ext[1] = 0.05 
                c_p = [
                    c_w[0] + random.uniform(-e_w[0]*0.4, e_w[0]*0.4),
                    c_w[1] + side * (e_w[1] + p_ext[1] + offset_from_wall),
                    random.uniform(1.5, self.wall_height - p_ext[2] - 0.2)
                ]
            else:
                p_ext[0] = 0.05 
                c_p = [
                    c_w[0] + side * (e_w[0] + p_ext[0] + offset_from_wall),
                    c_w[1] + random.uniform(-e_w[1]*0.4, e_w[1]*0.4),
                    random.uniform(1.5, self.wall_height - p_ext[2] - 0.2)
                ]
                
            if not self._check_overlap(c_p, p_ext):
                self._add_object("WALL_OBJ", c_p, p_ext, [0.1, 0.1, 0.8, 1.0])

def save_generated_map(config_dict: dict, root_path: Path, run_id: str | None = None) -> str:
    if run_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{timestamp}"
    run_folder = root_path / "log" / run_id
    run_folder.mkdir(parents=True, exist_ok=True)
    file_path = run_folder / "map.yaml"
    with open(file_path, "w") as f:
        yaml.dump(config_dict, f, sort_keys=False)
    return run_id

def _segment_intersects_box_2d(p0, p1, min_x, max_x, min_y, max_y) -> bool:
    """Checks if 2D segment p0 -> p1 intersects AABB [min_x, max_x] x [min_y, max_y]."""
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    t_min, t_max = 0.0, 1.0
    for p, q_min, q_max in (
        (dx, min_x - float(p0[0]), max_x - float(p0[0])),
        (dy, min_y - float(p0[1]), max_y - float(p0[1]))
    ):
        if abs(p) < 1e-9:
            if q_min > 0.0 or q_max < 0.0:
                return False
        else:
            t1, t2 = q_min / p, q_max / p
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True

def _plan_collision_free_segment(p0, p1, furniture_boxes, z_height, depth=0):
    """
    Checks if segment p0 -> p1 intersects any floor furniture AABB.
    If obstructed, inserts a smooth detour waypoint around the obstacle corner.
    """
    if depth >= 2:
        return [{'x': float(p1[0]), 'y': float(p1[1]), 'z': z_height, 'type': 'move'}]

    blocking_box = None
    for box in furniture_boxes:
        min_x, max_x, min_y, max_y = box
        # Ignore if p0 or p1 is already inside the inflated margin
        if (min_x <= p0[0] <= max_x and min_y <= p0[1] <= max_y) or (min_x <= p1[0] <= max_x and min_y <= p1[1] <= max_y):
            continue
        if _segment_intersects_box_2d(p0, p1, min_x, max_x, min_y, max_y):
            blocking_box = box
            break

    if blocking_box is None:
        return [{'x': float(p1[0]), 'y': float(p1[1]), 'z': z_height, 'type': 'move'}]

    min_x, max_x, min_y, max_y = blocking_box
    pad = 0.25
    corners = [
        (min_x - pad, min_y - pad),
        (min_x - pad, max_y + pad),
        (max_x + pad, min_y - pad),
        (max_x + pad, max_y + pad),
    ]
    # Filter out corners that lie inside another furniture box or whose legs still cut through blocking_box
    inner_min_x, inner_max_x = min_x + 0.05, max_x - 0.05
    inner_min_y, inner_max_y = min_y + 0.05, max_y - 0.05
    valid_corners = []
    for cx, cy in corners:
        inside_other = any(
            (b is not blocking_box and b[0] <= cx <= b[1] and b[2] <= cy <= b[3])
            for b in furniture_boxes
        )
        cuts_self = (
            _segment_intersects_box_2d(p0, (cx, cy), inner_min_x, inner_max_x, inner_min_y, inner_max_y)
            or _segment_intersects_box_2d((cx, cy), p1, inner_min_x, inner_max_x, inner_min_y, inner_max_y)
        )
        if not inside_other and not cuts_self:
            valid_corners.append((cx, cy))
    if not valid_corners:
        valid_corners = [
            (cx, cy) for cx, cy in corners
            if not _segment_intersects_box_2d(p0, (cx, cy), inner_min_x, inner_max_x, inner_min_y, inner_max_y)
            and not _segment_intersects_box_2d((cx, cy), p1, inner_min_x, inner_max_x, inner_min_y, inner_max_y)
        ] or corners

    best_corner = min(
        valid_corners,
        key=lambda c: np.hypot(c[0] - p0[0], c[1] - p0[1]) + np.hypot(p1[0] - c[0], p1[1] - c[1])
    )
    first_leg = _plan_collision_free_segment(p0, best_corner, furniture_boxes, z_height, depth + 1)
    second_leg = _plan_collision_free_segment(best_corner, p1, furniture_boxes, z_height, depth + 1)
    return first_leg + second_leg

def generate_room_coverage(map_config):
    """
    Generates a deterministic passive exploration trajectory:
    - If num_rooms == 1 or single-room/default map (e.g. config_map.yaml):
      Generates an inner perimeter square around the center with safe clearance (>= 2.0m from walls),
      performing 360° scans (at [0, 90, 180, 270] degrees) at the center.
    - If num_rooms > 1:
      Analyzes the grid layout and actual shared door connectivity (map_config["doors"]).
      Constructs a topological cycle (Hamiltonian cycle if available, or Eulerian/DFS tour) starting
      at room (0, 0), traversing all generated rooms strictly through shared doors, and returning to (0, 0).
      Performs 4 scan orientations [0, 90, 180, 270] at the exact center of each room.
    
    See theoretical justification in docs/04_thesis_report/theoretical_foundations_and_qa.md.
    """
    if not isinstance(map_config, dict):
        map_config = {}

    num_rooms = map_config.get("num_rooms", 1)
    room_size = map_config.get("room_size", 20.0)
    doors = map_config.get("doors", {})
    agent_start_pos = map_config.get("agent_start_pos", [room_size / 2.0, room_size / 2.0, 1.50])
    z_height = agent_start_pos[2] if len(agent_start_pos) > 2 else 1.50

    waypoints = []

    # --------------------------------------------------------------------------
    # Case 1: Single Room / Default Map (num_rooms <= 1 or no shared doors)
    # --------------------------------------------------------------------------
    if num_rooms <= 1 or not doors:
        if "room_size" in map_config:
            cx = room_size / 2.0
            cy = room_size / 2.0
            margin = max(2.5, min(room_size * 0.15, 3.5))  # >= 2.0m clearance
            half_w = cx - margin
            half_h = cy - margin
        else:
            # Default unstructured map (e.g., config_map.yaml)
            cx = 0.0
            cy = 0.0
            half_w = 25.0
            half_h = 25.0

        # Move to center
        waypoints.append({'x': cx, 'y': cy, 'z': z_height, 'type': 'move'})
        # 360-degree scan at room center
        for yaw in [0, 90, 180, 270]:
            waypoints.append({'x': cx, 'y': cy, 'z': z_height, 'yaw': yaw, 'type': 'scan'})

        # Inner square perimeter path
        perimeter_corners = [
            (cx - half_w, cy - half_h),
            (cx + half_w, cy - half_h),
            (cx + half_w, cy + half_h),
            (cx - half_w, cy + half_h),
            (cx - half_w, cy - half_h)
        ]
        for px, py in perimeter_corners:
            waypoints.append({'x': px, 'y': py, 'z': z_height, 'type': 'move'})

        # Return to center and close loop with another 360 scan
        waypoints.append({'x': cx, 'y': cy, 'z': z_height, 'type': 'move'})
        for yaw in [0, 90, 180, 270]:
            waypoints.append({'x': cx, 'y': cy, 'z': z_height, 'yaw': yaw, 'type': 'scan'})

        return waypoints

    # --------------------------------------------------------------------------
    # Case 2: Multi-room Procedural Map (num_rooms > 1)
    # --------------------------------------------------------------------------
    grid_cols = int(np.ceil(np.sqrt(num_rooms)))
    valid_rooms = [(i % grid_cols, i // grid_cols) for i in range(num_rooms)]
    room_set = set(valid_rooms)

    # Build adjacency dictionary based strictly on shared doors
    adj = {r: [] for r in valid_rooms}
    for (c, r) in valid_rooms:
        candidates = [
            ((c + 1, r), f"V_{c}_{r}"),
            ((c - 1, r), f"V_{c-1}_{r}"),
            ((c, r + 1), f"H_{c}_{r}"),
            ((c, r - 1), f"H_{c}_{r-1}")
        ]
        for nbr, dkey in candidates:
            if nbr in room_set and dkey in doors:
                adj[(c, r)].append((nbr, dkey))

    # 1. Attempt to find a Hamiltonian Cycle (visits every room once, returns to (0,0))
    def find_hamiltonian(start_room):
        n_target = len(valid_rooms)
        visited_seq = [start_room]
        visited_nodes = {start_room}

        def backtrack(curr):
            if len(visited_seq) == n_target:
                for nxt, _ in adj[curr]:
                    if nxt == start_room:
                        return visited_seq + [start_room]
                return None
            for nxt, _ in sorted(adj[curr]):
                if nxt not in visited_nodes:
                    visited_nodes.add(nxt)
                    visited_seq.append(nxt)
                    res = backtrack(nxt)
                    if res is not None:
                        return res
                    visited_seq.pop()
                    visited_nodes.remove(nxt)
            return None

        return backtrack(start_room)

    room_sequence = find_hamiltonian((0, 0))

    # 2. Fallback: DFS traversal with backtracking (Eulerian tour over spanning tree)
    if room_sequence is None:
        visited = set()
        dfs_path = [(0, 0)]

        def dfs(curr):
            visited.add(curr)
            for nxt, _ in sorted(adj[curr]):
                if nxt not in visited:
                    dfs_path.append(nxt)
                    dfs(nxt)
                    dfs_path.append(curr)

        dfs((0, 0))
        room_sequence = dfs_path

    # Extract 2D AABBs of floor furniture (inflated by 0.55m clearance) for obstacle-free pathing
    furniture_boxes = []
    for obj_id, obj_data in map_config.get("objects", {}).items():
        if obj_id.startswith("WALL_") or obj_id.startswith("ONTOP_"):
            continue
        c = obj_data.get("center", [0, 0, 0])
        e = obj_data.get("extensions", [0, 0, 0])
        if (c[2] - e[2]) < 1.8 and (c[2] + e[2]) > 0.1:
            furniture_boxes.append((c[0] - e[0] - 0.55, c[0] + e[0] + 0.55, c[1] - e[1] - 0.55, c[1] + e[1] + 0.55))

    # 3. Construct Waypoints from room sequence passing through door coordinates
    curr_pos = (room_sequence[0][0] * room_size + room_size / 2.0, room_sequence[0][1] * room_size + room_size / 2.0)
    for i in range(len(room_sequence)):
        col, row = room_sequence[i]
        room_cx = col * room_size + room_size / 2.0
        room_cy = row * room_size + room_size / 2.0

        # Move to Room Center (routing smoothly around any intervening floor furniture)
        if i == 0:
            waypoints.append({'x': room_cx, 'y': room_cy, 'z': z_height, 'type': 'move'})
        else:
            waypoints.extend(_plan_collision_free_segment(curr_pos, (room_cx, room_cy), furniture_boxes, z_height))
        curr_pos = (room_cx, room_cy)

        # Execute 360-degree scan at Room Center
        for yaw in [0, 90, 180, 270]:
            waypoints.append({'x': room_cx, 'y': room_cy, 'z': z_height, 'yaw': yaw, 'type': 'scan'})

        # If not the last room in sequence, transition via the shared door
        if i < len(room_sequence) - 1:
            next_col, next_row = room_sequence[i + 1]
            if row != next_row:
                door_key = f"H_{col}_{min(row, next_row)}"
            else:
                door_key = f"V_{min(col, next_col)}_{row}"

            if door_key in doors:
                door_cx = doors[door_key]['x']
                door_cy = doors[door_key]['y']
                waypoints.extend(_plan_collision_free_segment(curr_pos, (door_cx, door_cy), furniture_boxes, z_height))
                curr_pos = (door_cx, door_cy)

    return waypoints