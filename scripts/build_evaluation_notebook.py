# scripts/build_evaluation_notebook.py
import json
from pathlib import Path

def create_notebook():
    cells = []

    def add_md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        })

    # Header Markdown
    add_md("""# Semantic SLAM: Full Automated Pipeline & Topological Evaluation

This notebook provides an interactive evaluation suite for **Pure Topological & Metric-Free Semantic SLAM**.
You can either:
1. **Analyze an Existing Run (`RUN_MODE = "EXISTING"`):** Inspect telemetry and dynamically generate thesis plots for any previous simulation run stored in `log/`.
2. **Execute a New Run (`RUN_MODE = "NEW"`):** Procedurally generate a new multi-room map, launch the headless simulation with Active Shannon Exploration or planned sweeping, and immediately evaluate the results.

All generated academic plots are displayed dynamically within the notebook and automatically persisted in the run's directory (`log/<RUN_ID>/`).
""")

    # Configuration Cell
    add_code("""# ==============================================================================
# EVALUATION PIPELINE CONFIGURATION
# ==============================================================================
# Select RUN_MODE:
#   - "EXISTING": Load and analyze telemetry from a previous run.
#   - "NEW": Generate a procedural/default map and execute a new simulation run.
RUN_MODE = "EXISTING"  # Options: "EXISTING" or "NEW"

# When RUN_MODE == "EXISTING":
# Specify target run folder in `log/`. Set to None to automatically read `log/last_run.txt`.
TARGET_RUN_ID = None  # e.g., "bench_procedural_map_config_c_full_system" or None

# When RUN_MODE == "NEW":
MAP_TYPE = "procedural"       # Options: "procedural" or "default"
NUM_ROOMS = 3                 # Number of rooms for procedural generator
COMPLEXITY_LEVEL = 2          # Complexity level (1 to 3)
CONTROLLER_TYPE = "explore"   # Options: "explore" (Active Shannon Exploration) or "auto" (Waypoints sweep)
MAX_TICKS = 150               # Number of simulation steps (ticks)
RANDOM_SEED = 42              # Seed for reproducibility
HEADLESS = True               # Headless execution (recommended for notebook)""")

    # Execution / Data Loading Cell
    add_code("""import sys
import os
import json
import yaml
import math
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch

# Ensure src is in Python path
src_path = Path.cwd().parent / "src" if (Path.cwd().parent / "src").exists() else Path("src")
if str(src_path.resolve()) not in sys.path:
    sys.path.insert(0, str(src_path.resolve()))

root_path = src_path.parent
log_path = root_path / "log"
config_path = root_path / "config"

# Setup Academic Plot Styling
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 13,
    "figure.dpi": 150,
})

# ==============================================================================
# 1. RUN EXECUTION OR RUN RESOLUTION
# ==============================================================================
if RUN_MODE.upper() == "NEW":
    from map_generator import MapGenerator, save_generated_map
    from main import run_simulation
    
    if MAP_TYPE == "procedural":
        gen_config_file = config_path / "config_generator.yaml"
        gen_config = yaml.safe_load(open(gen_config_file, "r")) if gen_config_file.exists() else {}
        generator = MapGenerator(level=COMPLEXITY_LEVEL, num_rooms=NUM_ROOMS, config=gen_config)
        map_data = generator.generate()
        RUN_ID = save_generated_map(map_data, root_path)
        print(f"[NEW RUN] Generated procedural map with RUN_ID: {RUN_ID}")
        
        sim_args = ["--run", RUN_ID, "--max-ticks", str(MAX_TICKS)]
        if HEADLESS:
            sim_args.append("--headless")
        if RANDOM_SEED is not None:
            sim_args.extend(["--seed", str(RANDOM_SEED)])
        if CONTROLLER_TYPE == "explore":
            sim_args.append("--explore")
        else:
            sim_args.append("--auto")
            
        print(f"[NEW RUN] Executing simulation with arguments: {' '.join(sim_args)}")
        run_simulation(sim_args)
    else:
        RUN_ID = "default"
        sim_args = ["--default", "--max-ticks", str(MAX_TICKS)]
        if HEADLESS:
            sim_args.append("--headless")
        if CONTROLLER_TYPE == "explore":
            sim_args.append("--explore")
        else:
            sim_args.append("--auto")
        print(f"[NEW RUN] Executing default map simulation...")
        run_simulation(sim_args)
else:
    # EXISTING RUN
    if TARGET_RUN_ID is not None and (log_path / TARGET_RUN_ID).exists():
        RUN_ID = TARGET_RUN_ID
    else:
        last_run_file = log_path / "last_run.txt"
        if last_run_file.exists():
            RUN_ID = open(last_run_file, "r").read().strip()
        else:
            runs = [d.name for d in log_path.iterdir() if d.is_dir() and (d / "telemetry.jsonl").exists()]
            if not runs:
                raise FileNotFoundError("No run telemetry found in log/ directory.")
            RUN_ID = sorted(runs)[-1]

print(f"[SELECTED RUN] Active Evaluation Directory: log/{RUN_ID}")
run_dir = log_path / RUN_ID

# Load Map
map_file = run_dir / "map.yaml"
if not map_file.exists():
    map_file = config_path / "config_map.yaml"
map_data = yaml.safe_load(open(map_file, "r")) if map_file.exists() else {}

# Load Telemetry (JSONL)
telem_file = run_dir / "telemetry.jsonl"
if not telem_file.exists():
    telem_file = run_dir / "telemetry.json"
if not telem_file.exists():
    raise FileNotFoundError(f"Telemetry not found in {run_dir}")

records = []
with open(telem_file, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

print(f"[DATA LOADED] Loaded {len(records)} telemetry ticks from {telem_file.name}")""")

    # Quantitative Summary Cell
    add_md("""## 1. Quantitative Metrics & Summary Report
Computes the core metric-free topological indicators:
- **Consecutive Jaccard Similarity & Flickering Reduction:** Measures stability against VLM perceptual noise.
- **Sensory Dropout & Object Permanence Recall:** Percentage of optical dropouts recovered by working memory hysteresis.
- **Shannon Localization Entropy:** Mean, maximum, and minimum topological state uncertainty.
- **Topological Scene Graph Properties:** Nodes discovered, action-typed directed edges, and consistency gating events.
""")

    add_code("""# Quantitative Metric Computation
raw_jaccards = []
filtered_jaccards = []
total_gt_dropouts = 0
recovered_dropouts = 0
entropies = []
actions = []
inconsistency_counts = 0
gated_steps = 0

for t in range(len(records)):
    rec = records[t]
    actions.append(rec.get("action", "STAY"))
    
    # Inconsistency Gating
    if rec.get("inconsistencies_detected", 0) > 0:
        inconsistency_counts += rec["inconsistencies_detected"]
    if rec.get("gated", False):
        gated_steps += 1
        
    # Frame-to-frame Jaccard stability
    if t > 0:
        prev_raw = set(records[t-1]["raw_vlm"]["visible_objects"]).union(set(records[t-1]["raw_vlm"]["relations"]))
        curr_raw = set(rec["raw_vlm"]["visible_objects"]).union(set(rec["raw_vlm"]["relations"]))
        u_raw = prev_raw.union(curr_raw)
        j_raw = (len(prev_raw.intersection(curr_raw)) / len(u_raw)) if u_raw else 1.0
        raw_jaccards.append(j_raw)
        
        prev_f = set(records[t-1]["filtered_vlm"]["visible_objects"]).union(set(records[t-1]["filtered_vlm"]["relations"]))
        curr_f = set(rec["filtered_vlm"]["visible_objects"]).union(set(rec["filtered_vlm"]["relations"]))
        u_f = prev_f.union(curr_f)
        j_f = (len(prev_f.intersection(curr_f)) / len(u_f)) if u_f else 1.0
        filtered_jaccards.append(j_f)
        
    # Object Permanence Tracking
    gt_objs = set(rec["gt_semantic"]["visible_objects"])
    raw_objs = set(rec["raw_vlm"]["visible_objects"])
    filt_objs = set(rec["filtered_vlm"]["visible_objects"])
    dropouts = gt_objs - raw_objs
    total_gt_dropouts += len(dropouts)
    recovered_dropouts += len(dropouts.intersection(filt_objs))
    
    # Shannon Entropy H(Bel)
    b_dict = rec.get("belief_distribution", {})
    h = 0.0
    for nid, p in b_dict.items():
        if p > 1e-12:
            h -= p * math.log2(p)
    entropies.append(h)

mean_raw_j = float(np.mean(raw_jaccards)) if raw_jaccards else 1.0
mean_filt_j = float(np.mean(filtered_jaccards)) if filtered_jaccards else 1.0
raw_flicker = 1.0 - mean_raw_j
filt_flicker = 1.0 - mean_filt_j
flicker_reduct = ((raw_flicker - filt_flicker) / raw_flicker * 100.0) if raw_flicker > 0 else 0.0
permanence_recall = (recovered_dropouts / total_gt_dropouts * 100.0) if total_gt_dropouts > 0 else 100.0
mean_entropy = float(np.mean(entropies)) if entropies else 0.0
max_entropy = float(np.max(entropies)) if entropies else 0.0

final_nodes = records[-1].get("num_nodes", 0) if records else 0
final_edges = records[-1].get("num_edges", 0) if records else 0

print("=" * 70)
print(f"QUANTITATIVE EVALUATION REPORT: {RUN_ID}")
print("=" * 70)
print(f"Total Simulation Steps (Ticks):          {len(records)}")
print(f"Raw VLM Mean Consecutive Jaccard:       {mean_raw_j:.4f} (Flickering: {raw_flicker:.4f})")
print(f"Filtered VLM Mean Consecutive Jaccard:    {mean_filt_j:.4f} (Flickering: {filt_flicker:.4f})")
print(f"Semantic Flickering Reduction:           {flicker_reduct:.2f}%")
print(f"Total Ground-Truth Sensory Dropouts:     {total_gt_dropouts}")
print(f"Dropouts Recovered by Working Memory:    {recovered_dropouts}")
print(f"Object Permanence Recall:                {permanence_recall:.2f}%")
print(f"Mean Belief Shannon Entropy:             {mean_entropy:.4f} bits (Max: {max_entropy:.4f} bits)")
print(f"Discovered Topological Nodes:            {final_nodes}")
print(f"Action-Typed Directed Edges:             {final_edges}")
print(f"Consistency Violations Detected:         {inconsistency_counts} (Gated ticks: {gated_steps})")
print("=" * 70)""")

    # Plot 1: Map and Trajectory
    add_md("""## 2. Floorplan & Physical Trajectory Visualization
Draws the 2D environmental layout and overlays the robot's physical movement path.
Saved dynamically to `log/<RUN_ID>/map_and_trajectory.png`.
""")

    add_code("""fig, ax = plt.subplots(figsize=(8.5, 7.5))

# Draw obstacles and walls
for obj_id, obj_data in map_data.get('objects', {}).items():
    center = obj_data['center']
    ext = obj_data['extensions']
    color = obj_data.get('color', [0.7, 0.7, 0.7, 1.0])
    bl_x = center[0] - ext[0]
    bl_y = center[1] - ext[1]
    w = ext[0] * 2
    h = ext[1] * 2
    
    if 'WALL' in obj_id:
        ec, lw, alpha = 'black', 1.5, 0.8
    else:
        ec, lw, alpha = 'gray', 0.8, 0.4
    rect = patches.Rectangle((bl_x, bl_y), w, h, edgecolor=ec, facecolor=color[:3], alpha=alpha, linewidth=lw)
    ax.add_patch(rect)
    if 'WALL' not in obj_id and 'FLOOR' not in obj_id:
        ax.text(center[0], center[1], obj_id.split('_')[0], fontsize=6, ha='center', va='center', weight='bold')

# Plot Trajectory
xs = [r['ground_truth']['position'][0] for r in records]
ys = [r['ground_truth']['position'][1] for r in records]
ax.plot(xs, ys, color="dodgerblue", linewidth=2.0, label="Agent Trajectory", zorder=4)
ax.scatter([xs[0]], [ys[0]], c="green", s=100, marker="o", edgecolors="black", label="Start", zorder=5)
ax.scatter([xs[-1]], [ys[-1]], c="red", s=100, marker="s", edgecolors="black", label="End", zorder=5)

ax.set_title(f"Environment Map & Physical Path ({RUN_ID})", fontweight="bold")
ax.set_xlabel("World X (m)")
ax.set_ylabel("World Y (m)")
ax.set_aspect("equal")
ax.legend(loc="upper right", frameon=True)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
out_plot1 = run_dir / "map_and_trajectory.png"
plt.savefig(out_plot1, dpi=200)
print(f"[SAVED] {out_plot1.name}")
plt.show()""")

    # Plot 2: Filter Confidence & Loop Closures
    add_md("""## 3. Discrete Bayesian Filter: Belief Distribution & Loop Closures
Tracks posterior state probabilities $\\text{Bel}_t(N_k)$ over time.
A Loop Closure is confirmed whenever an established node reaches $\\text{Bel}_t(N_k) \\ge 0.70$.
Saved dynamically to `log/<RUN_ID>/filter_confidence.png`.
""")

    add_code("""fig, ax = plt.subplots(figsize=(12, 5.5))

# Collect all distinct node IDs (excluding -1)
all_nodes = set()
for r in records:
    for k in r.get("belief_distribution", {}):
        if k != "-1":
            all_nodes.add(k)
sorted_nodes = sorted(list(all_nodes), key=lambda x: int(x))

steps = np.arange(len(records))
colors = plt.cm.tab10(np.linspace(0, 1, max(len(sorted_nodes), 1)))

for idx, nid in enumerate(sorted_nodes):
    prob_series = [r.get("belief_distribution", {}).get(nid, 0.0) for r in records]
    ax.plot(steps, prob_series, label=f"Node {nid}", color=colors[idx % 10], linewidth=1.8)

# Plot NEW_NODE probability
p_new_series = [r.get("belief_distribution", {}).get("-1", 0.0) for r in records]
ax.plot(steps, p_new_series, label="N_new (Frontier)", color="gray", linestyle="--", linewidth=1.2, alpha=0.7)

# Loop closure threshold line
ax.axhline(0.70, color="crimson", linestyle=":", linewidth=1.5, label="Loop Closure Threshold (0.70)")

# Annotate Loop Closure events
for i, r in enumerate(records):
    b = r.get("belief_distribution", {})
    for nid in sorted_nodes:
        if b.get(nid, 0.0) >= 0.70 and i > 20:
            if i % 25 == 0:  # avoid text clutter
                ax.scatter([i], [b[nid]], c="gold", s=80, marker="*", edgecolors="black", zorder=5)

ax.set_title("Discrete Bayesian Filter: Node Probability Evolution & Loop Closures", fontweight="bold")
ax.set_xlabel("Simulation Step (Tick)")
ax.set_ylabel(r"Posterior Belief $\\mathrm{Bel}_t(N_k)$")
ax.set_ylim(-0.05, 1.05)
ax.legend(loc="center right", bbox_to_anchor=(1.18, 0.5), frameon=True)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
out_plot2 = run_dir / "filter_confidence.png"
plt.savefig(out_plot2, dpi=200, bbox_inches="tight")
print(f"[SAVED] {out_plot2.name}")
plt.show()""")

    # Plot 3: 3-Panel Quantitative Analysis
    add_md("""## 4. Semantic Stability, Uncertainty & Action Dynamics
Visualizes the 3-panel synchronization:
1. **Frame-to-Frame Jaccard Similarity:** Raw noisy VLM vs Filtered stabilized scene graph.
2. **Belief Shannon Entropy:** Information-theoretic uncertainty quantification.
3. **Discretized Qualitative Actions:** Motor decisions produced by the action model.
Saved dynamically to `log/<RUN_ID>/phase3_quantitative_analysis.png`.
""")

    add_code("""fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

# Panel 1: Jaccard stability
t_j = steps[1:]
ax1.plot(t_j, raw_jaccards, label="Raw VLM Jaccard", color="coral", alpha=0.6, linewidth=1.2)
ax1.plot(t_j, filtered_jaccards, label="Filtered VLM Jaccard", color="forestgreen", linewidth=1.8)
ax1.set_ylabel("Consecutive Jaccard")
ax1.set_title("Semantic Stability & Flickering Denoising", fontweight="bold")
ax1.legend(loc="lower right")
ax1.grid(True, linestyle=":", alpha=0.5)

# Panel 2: Shannon Entropy
ax2.plot(steps, entropies, label=r"Belief Shannon Entropy $H(\\mathrm{Bel}_t)$", color="darkviolet", linewidth=1.8)
ax2.axhline(1.2, color="crimson", linestyle="--", linewidth=1.2, label="Disambiguation Threshold (1.2 bit)")
ax2.set_ylabel("Entropy (bits)")
ax2.set_title("Topological Localization Uncertainty", fontweight="bold")
ax2.legend(loc="upper right")
ax2.grid(True, linestyle=":", alpha=0.5)

# Panel 3: Discrete Qualitative Actions
unique_acts = ['STAY', 'FORWARD', 'BACKWARD', 'TURN_LEFT', 'TURN_RIGHT']
act_to_idx = {a: i for i, a in enumerate(unique_acts)}
act_indices = [act_to_idx.get(a, 0) for a in actions]

ax3.step(steps, act_indices, where="mid", color="navy", linewidth=1.5, label="Executed Qualitative Action")
ax3.set_yticks(range(len(unique_acts)))
ax3.set_yticklabels(unique_acts)
ax3.set_ylabel("Qualitative Action")
ax3.set_xlabel("Simulation Step (Tick)")
ax3.set_title("Discretized Motor Commands (QualitativeActionModel)", fontweight="bold")
ax3.legend(loc="upper right")
ax3.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
out_plot3 = run_dir / "phase3_quantitative_analysis.png"
plt.savefig(out_plot3, dpi=200)
print(f"[SAVED] {out_plot3.name}")
plt.show()""")

    # Plot 4: Hybrid Cartesian-Semantic Trajectory
    add_md("""## 5. Cartesian Trajectory & Cognitive State Evolution (Figure 5)
Provides an intuitive bridge between physical world navigation and discrete cognitive reasoning:
- **Left Panel (A):** 2D floorplan trajectory continuously colored by Shannon Entropy $H(\\text{Bel}_t)$ with gold stars marking the exact locations where topological nodes were spawned.
- **Right Panel (B):** Dual profile correlating entropy collapse with active disambiguation rotations (`TURN_LEFT` / `TURN_RIGHT`).
Saved dynamically to `log/<RUN_ID>/cartesian_semantic_trajectory.png`.
""")

    add_code("""fig, (ax_map, ax_profile) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.2, 1.0]})

# Left: 2D Floorplan with Trajectory colored by Entropy
for obj_id, obj_data in map_data.get('objects', {}).items():
    center = obj_data['center']
    ext = obj_data['extensions']
    color = obj_data.get('color', [0.7, 0.7, 0.7, 1.0])
    bl_x = center[0] - ext[0]
    bl_y = center[1] - ext[1]
    w = ext[0] * 2
    h = ext[1] * 2
    
    if 'WALL' in obj_id:
        ec, lw, alpha = 'black', 1.5, 0.8
    else:
        ec, lw, alpha = 'gray', 0.8, 0.4
    rect = patches.Rectangle((bl_x, bl_y), w, h, edgecolor=ec, facecolor=color[:3], alpha=alpha, linewidth=lw)
    ax_map.add_patch(rect)
    if 'WALL' not in obj_id and 'FLOOR' not in obj_id:
        ax_map.text(center[0], center[1], obj_id.split('_')[0], fontsize=6, ha='center', va='center', weight='bold')

points = np.array([xs, ys]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
norm = plt.Normalize(0.0, 2.0)
lc = LineCollection(segments, cmap='viridis', norm=norm, linewidth=2.5, alpha=0.9)
lc.set_array(np.array(entropies[:-1]))
line = ax_map.add_collection(lc)
cbar = fig.colorbar(line, ax=ax_map, fraction=0.046, pad=0.04)
cbar.set_label('Shannon Entropy H(Bel) [bits]', rotation=270, labelpad=15, weight='bold')

ax_map.scatter([xs[0]], [ys[0]], c='blue', s=120, marker='o', edgecolors='black', label='Start (Spawn)', zorder=5)
ax_map.scatter([xs[-1]], [ys[-1]], c='red', s=120, marker='s', edgecolors='black', label='End', zorder=5)

# Detect Node Spawns
prev_nodes = set()
spawn_points = []
for i, r in enumerate(records):
    b = r.get('belief_distribution', {})
    known = {k for k in b if k != '-1'}
    new_in_step = known - prev_nodes
    if new_in_step:
        for nid in sorted(new_in_step):
            spawn_points.append((xs[i], ys[i], nid, entropies[i]))
        prev_nodes.update(new_in_step)

for sx, sy, nid, sh in spawn_points:
    ax_map.scatter([sx], [sy], c='gold', s=160, marker='*', edgecolors='black', zorder=6)
    ax_map.annotate(f'N_{nid}', (sx, sy), textcoords='offset points', xytext=(8, 8),
                    fontsize=9, weight='bold', color='darkred',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.8, edgecolor='black', lw=0.5))

ax_map.scatter([], [], c='gold', s=160, marker='*', edgecolors='black', label='Topological Node Spawn')
ax_map.set_title('(A) Physical Trajectory & Cognitive State Evolution\\n(Color = Shannon Entropy, Stars = Node Spawns)', fontsize=11, weight='bold')
ax_map.set_xlabel('World X (m)')
ax_map.set_ylabel('World Y (m)')
ax_map.legend(loc='upper right', fontsize=8)
ax_map.set_aspect('equal')
ax_map.grid(True, linestyle=':', alpha=0.5)

# Right: Dual Profile: Shannon Entropy vs Qualitative Actions
ts = np.arange(len(records))
ax_profile.plot(ts, entropies, color='darkviolet', linewidth=2.0, label='Entropy H(Bel)')
ax_profile.axhline(1.2, color='crimson', linestyle='--', linewidth=1.5, label='Disambiguation Threshold (1.2 bit)')
ax_profile.fill_between(ts, 0, entropies, color='darkviolet', alpha=0.15)

ax_profile.set_xlabel('Simulation Step (Tick)')
ax_profile.set_ylabel('Shannon Entropy (bits)', color='darkviolet', weight='bold')
ax_profile.tick_params(axis='y', labelcolor='darkviolet')
ax_profile.set_ylim(-0.05, max(max(entropies) + 0.3, 2.2))
ax_profile.grid(True, linestyle=':', alpha=0.5)

# Secondary axis for actions
ax_act = ax_profile.twinx()
ax_act.step(ts, act_indices, color='teal', linewidth=1.2, alpha=0.7, where='mid', label='Action')
ax_act.set_yticks(range(len(unique_acts)))
ax_act.set_yticklabels(unique_acts, fontsize=8)
ax_act.set_ylabel('Executed Qualitative Action', color='teal', weight='bold')
ax_act.tick_params(axis='y', labelcolor='teal')
ax_act.set_ylim(-0.5, 4.5)

ax_profile.set_title('(B) Uncertainty Collapse vs Information-Theoretic Action Selection', fontsize=11, weight='bold')

lines_1, labels_1 = ax_profile.get_legend_handles_labels()
lines_2, labels_2 = ax_act.get_legend_handles_labels()
ax_profile.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=8)

plt.tight_layout()
out_plot4 = run_dir / "cartesian_semantic_trajectory.png"
plt.savefig(out_plot4, dpi=200)
print(f"[SAVED] {out_plot4.name}")
plt.show()""")

    # Plot 5: Topological Graph Visualization
    add_md("""## 6. Discovered Topological Scene Graph
Renders the learned semantic topological graph with directed edges and qualitative action annotations.
Saved dynamically to `log/<RUN_ID>/topological_graph.png`.
""")

    add_code("""# Load final graph data
final_graph_file = run_dir / "final_graph.json"
graph_data = {}
if final_graph_file.exists():
    try:
        graph_data = json.load(open(final_graph_file, "r"))
    except Exception:
        graph_data = {}

# Reconstruct nodes and edges
nodes_dict = graph_data.get("nodes", {})
edges_list = graph_data.get("edges", [])

# Fallback: if final_graph.json was empty, infer from spawn_points and actions
if not nodes_dict and spawn_points:
    for _, _, nid, _ in spawn_points:
        nodes_dict[str(nid)] = {"id": nid}

fig, ax = plt.subplots(figsize=(8.5, 6))
ax.set_title(f"Reconstructed Topological Scene Graph ({RUN_ID})", fontweight="bold")
ax.axis("off")

if nodes_dict:
    num_n = len(nodes_dict)
    angles = np.linspace(0, 2 * np.pi, num_n, endpoint=False)
    node_coords = {}
    radius = 1.8
    for idx, nid in enumerate(sorted(nodes_dict.keys(), key=lambda x: int(x))):
        nx = radius * np.cos(angles[idx])
        ny = radius * np.sin(angles[idx])
        node_coords[int(nid)] = (nx, ny)

    # Draw edges
    for edge in edges_list:
        if len(edge) >= 2:
            u, v = int(edge[0]), int(edge[1])
            act = edge[2] if len(edge) >= 3 else "MOVE"
            if u in node_coords and v in node_coords and u != v:
                p1 = np.array(node_coords[u])
                p2 = np.array(node_coords[v])
                arrow = FancyArrowPatch(
                    posA=(p1[0], p1[1]),
                    posB=(p2[0], p2[1]),
                    connectionstyle="arc3,rad=0.15",
                    arrowstyle="-|>",
                    mutation_scale=15,
                    color="#2e7d32",
                    linewidth=1.8,
                    zorder=2
                )
                ax.add_patch(arrow)
                mid = (p1 + p2) / 2.0 + np.array([-0.05, 0.1])
                ax.text(mid[0], mid[1], act, fontsize=7, color="#1b5e20", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="#e8f5e9", edgecolor="#2e7d32", lw=0.5))

    # Draw nodes
    for nid, (nx, ny) in node_coords.items():
        circle = plt.Circle((nx, ny), 0.3, color="#2e7d32", alpha=0.9, zorder=3)
        ax.add_patch(circle)
        ring = plt.Circle((nx, ny), 0.35, fill=False, edgecolor="#00e676", linewidth=2.0, zorder=3)
        ax.add_patch(ring)
        ax.text(nx, ny, f"N_{nid}", color="white", ha="center", va="center", weight="bold", fontsize=10, zorder=4)

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
else:
    ax.text(0.5, 0.5, "No topological nodes recorded in this run.", ha="center", va="center", fontsize=12)

plt.tight_layout()
out_plot5 = run_dir / "topological_graph.png"
plt.savefig(out_plot5, dpi=200)
print(f"[SAVED] {out_plot5.name}")
plt.show()""")

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": ".venv (Python 3.14)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbformat_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.14.2"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out_file = Path(__file__).resolve().parent.parent / "notebooks" / "evaluation.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"[SUCCESS] Built notebook: {out_file}")

if __name__ == "__main__":
    create_notebook()
