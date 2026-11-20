# Semantic Scene Graph - Simulator & Visualizer

This project is a simulated system capable of converting an agent's dynamic visual perception into a **Semantic Spatial Graph (Semantic Scene Graph)**. It serves as a study in translating pure geometric 3D vision into topological and relational semantic data.

## 🧪 Local Unit & Integration Test Suite

The project includes an exhaustive, fast, and 100% headless test suite executing via `pytest` without invoking any 3D graphics or Web Servers (126 tests total, completing in ~0.3s).

**Test Coverage Areas:**

1. **Core Data Structures:** Hashability, Immutability, `SemanticState` frozen keys.
2. **Graph Topology:** Node creation, idempotency (no duplicate states), cyclic traversal (reusing undirected and action-typed edges).
3. **Ego-Centric Reasoning:** Negative coordinate boundaries, intersection limits, and perspective shifts (verifying that 180-degree Yaw inversions successfully alter horizontal relations).
4. **Relational Inference Engine:** Symmetric inversion (RCC-8 / Freksa), directional transitive closures, idempotence, and out-of-sight node memory enrichment.
5. **Information-Theoretic Active Exploration:** Shannon entropy computation, modal switching between active localization (scanning rotation) and active mapping (forward advance), and kinematic stall recovery.
6. **Passive Deterministic Exploration & Room Coverage:** Dynamic multi-room graph traversal (Hamiltonian cycle & DFS tour), 360° scans at room centers, door alignment, clearance protection ($\ge 1.5\text{ m}$), and boundary clamping.
7. **Benchmark & Evaluation Metrics:** Semantic Jaccard similarity, flickering rate, object permanence dropout survival curves, inconsistency gating rate, and topological over-segmentation.
8. **Edge Cases & Integration:** Headless pipeline integration, falsy inputs, empty map arrays, missing topics, WebSocket serialization.

To execute tests instantly:

```bash
.venv/bin/pytest tests/ -v
```

## 📁 Project Structure

The project structure is organized as follows:

```plaintext
.
├── config/
│   ├── config_map.yaml          # Ground-truth: Stacked zones, alignment grids, clusters
│   └── ...                      # Dynamic configurations (controllers, view, sensors, filters)
├── docs/
│   ├── 01_system_architecture/  # High-level architecture and subsystem designs
│   ├── 02_status_reports/       # Phase-by-phase implementation logs
│   ├── 03_decisions/            # Architectural Decision Records (ADRs)
│   ├── 04_thesis_report/        # Methodology, formal proofs, and thesis chapter
│   │   ├── figures/             # 300 DPI publication plots and vector PDFs
│   │   └── methodology_and_results.md
│   └── TODO.md                  # Development roadmap and completed milestones
├── scripts/
│   ├── run_benchmarks.py        # Automated 3-way comparative benchmark runner
│   └── generate_thesis_plots.py # Publication-quality thesis plot generator
├── src/
│   ├── action_model.py          # Qualitative action model (Discretization & Flow)
│   ├── agent_state.py           # Pure Graph logic, Action-typed edges & Dynamic Consensus
│   ├── controllers.py           # Keyboard, Replay, Trajectory & ActiveExplorationController
│   ├── core_types.py            # Interfaces, PerceptionInput, SpatialRelation, SemanticState
│   ├── graphic_engine.py
│   ├── index.html               # Vis.js Web UI with Edge diffs, Action labels, & Live Telemetry
│   ├── interfaces.py            # Base abstract classes for SLAM components
│   ├── main.py                  # Simulation orchestration and Pipeline IO
│   ├── map_generator.py         # Procedural map generation
│   ├── perception_system.py     # Stochastic VLM perception & frustum oracle
│   ├── relational_inference.py  # QSR Deductive Engine (RCC-8 / Freksa composition tables)
│   ├── spatial_consistency.py   # Egocentric spatial consistency validator & gating
│   ├── spatial_reasoner.py      # Ego-centric Transformation Logic
│   ├── temporal_filter.py       # Object permanence & relational majority voting
│   ├── topological_filter.py    # Discrete Topological Bayes Filter (HMM)
│   ├── visualizer_server.py     # FastAPI / WebSocket Vis.js bridge
│   └── world_state.py
├── tests/                       # Headless Pytest suite (121 tests)
│   ├── test_action_model.py
│   ├── test_active_exploration.py
│   ├── test_agent_state.py
│   ├── test_benchmarks.py
│   ├── test_core_types.py
│   ├── test_edge_cases.py
│   ├── test_perception_input.py
│   ├── test_relational_inference.py
│   ├── test_spatial_consistency.py
│   ├── test_spatial_reasoner.py
│   ├── test_temporal_filter.py
│   ├── test_topological_filter.py
│   └── test_visualizer_server.py
├── pytest.ini                   # Pytest configuration
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Requirements & Installation

Ensure you have **Python >= 3.10** installed. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Running the Simulation

Execute the main entry point from the project root directory:

```bash
python src/main.py
```

**Simulation CLI Arguments**
The script supports arguments to orchestrate map loading, active perception, controllers, and deterministic execution:

**Map Selection & Generation:**
*   `--default`: Force loading of the base `config_map.yaml`.
*   `--procedural` (or `--random`): Generate a new procedural multi-room map.
    *   `--complexity <int>` (or `--level <int>`): Set complexity level for procedural generation (1 to 3, default: 1).
    *   `--num-rooms <int>` (or `--rooms <int>`): Set the number of rooms to generate (default: 1).
*   `--run <string>`: Load a specific historical run (e.g., `--run run_20261102_192121`).
*   *Note: Running without any map arguments will automatically resume the most recently executed run.*

**Movement Controllers & Execution Modes:**
*   `--explore`: Engage the autonomous **ActiveExplorationController**, selecting qualitative actions driven by Shannon Entropy minimization ($H(\mathrm{Bel}_t)$): in-place scanning rotations for active disambiguation when $H > 1.2\ \mathrm{bit}$, and forward advancements for active frontier mapping when $H \le 1.2\ \mathrm{bit}$.
*   `--auto`: Engage the **TrajectoryController** for **Passive Deterministic Exploration**. Navigates a strictly structured path through room centers via shared doors, performing 360° scans (`[0, 90, 180, 270]` degrees) at room centers with automatic kinematic stall recovery and map boundary clamping. Serves as an invariant baseline for mapping comparisons.
*   `Manual WASD`: Default interactive keyboard/mouse mode for first-person 3D exploration.
*   `--record`: Log manual keyboard/mouse inputs into a trajectory JSON file inside the active run's log directory.
*   `--replay <path>`: Load a JSON trajectory file to drive the agent deterministically frame-by-frame for reproducible debugging.
*   `--headless`: Run in headless mode without 3D screen rendering (high performance for batch simulations and tests).
*   `--serve`: Run the FastAPI Vis.js web visualizer server (automatically enabled when not in `--headless`).
*   `--max-ticks <int>`: Terminate the simulation deterministically after a specified number of ticks.
*   `--seed <int>`: Set a random seed for reproducible stochastic perception and procedural map generation.

**Telemetry Pipeline:**
During execution, the simulation automatically writes a decoupled data stream containing both the engine ground truth and the agent's internal noisy state. This data is exported at a fixed frequency to `telemetry.jsonl` in the active log directory, containing `belief_distribution`, `belief_entropy`, `action`, `gt_semantic`, `raw_vlm`, `filtered_vlm`, and `inferred_vlm`.

### 3. Opening the Web Visualizer

When running without `--headless` or with `--serve`, the integrated web server listens on http://127.0.0.1:8000.

Open your browser and navigate to http://127.0.0.1:8000 to observe:
- **Topology Expansion:** Nodes and directed edges streaming live via WebSockets.
- **Action Labels & Arrows:** Directed edges labeled with the qualitative action that produced the transition (`FORWARD`, `TURN_LEFT`, etc.).
- **MAP Estimate Glowing Border:** The most probable node according to the `TopologicalBayesFilter` highlighted with a cyan luminous glow.
- **Live Telemetry Panel:** Real-time stream of `Current Action`, `Belief Entropy` (in bits), and `Permanence Objects`.

### 4. Automated Comparative Benchmarks & Scientific Evaluation

The repository includes an end-to-end benchmarking and plotting pipeline designed for academic evaluation (Ablation study across Configuration A: Raw Baseline, Configuration B: Temporal Filter Only, Configuration C: Full Proposed System):

```bash
# 1. Execute the 3-way comparative benchmark suite across environments
.venv/bin/python scripts/run_benchmarks.py

# 2. Generate publication figures (300 DPI PNG & vector PDF)
.venv/bin/python scripts/generate_thesis_plots.py
```

Generated plots are placed in `docs/04_thesis_report/figures/`:
*   `fig1_flickering_boxplots.png`: Jaccard consecutive semantic stability distributions.
*   `fig2_permanence_survival.png`: Object permanence empirical track survival under consecutive VLM dropouts.
*   `fig3_entropy_comparison.png`: Shannon belief entropy trajectory: Passive Sweep vs. Active Information-Theoretic Exploration.
*   `fig4_graph_topology_comparison.png`: Topological graph compaction: Raw Baseline over-segmentation vs. Proposed System structure.
*   `fig5_cartesian_semantic_trajectory.png`: Hybrid Cartesian-Semantic Trajectory & Shannon Entropy Action Profile.

### 5. Interactive Jupyter Evaluation Notebook (`notebooks/evaluation.ipynb`)

An interactive notebook is provided for fast exploration, metric extraction, and on-demand visualization:

1. Launch Jupyter Lab or Notebook:
   ```bash
   jupyter notebook notebooks/evaluation.ipynb
   ```
2. In the top configuration cell, select between two operational modes:
   *   **`RUN_MODE = "EXISTING"`**: Specify `TARGET_RUN_ID` (or leave `None` to automatically inspect the most recent run from `log/last_run.txt`).
   *   **`RUN_MODE = "NEW"`**: Configure parameters (`MAP_TYPE = "procedural"`, `NUM_ROOMS = 3`, `COMPLEXITY_LEVEL = 1`, `CONTROLLER_TYPE = "explore"` or `"auto"`, `MAX_TICKS = 150`, `HEADLESS = True`). Running the cell executes the headless simulation dynamically.
3. **Dynamic Plotting & Persistence:**
   The notebook calculates all metrics and dynamically outputs and saves all academic figures directly into the specific run folder (`log/<RUN_ID>/`) and `docs/04_thesis_report/figures/`:
   - Single-Run Analysis: `map_and_trajectory.png`, `filter_confidence.png`, `phase3_quantitative_analysis.png`, `topological_graph.png`.
   - Figure 5: `cartesian_semantic_trajectory.png` (Hybrid Cartesian-Semantic Trajectory colored by Shannon Entropy).
   - Global Thesis Benchmarks (Section 7): Loads `log/benchmarks/benchmark_results.json` to render Figures 1, 2, 3, and 4 inline, saving them at 300 DPI.

## 📚 Academic Documentation & Research Foundations

- [Thesis Methodology & Results Report](file:///Users/lucapodavini/Projects/master-thesis/docs/04_thesis_report/methodology_and_results.md): Complete research paper draft with empirical benchmark results, ablation tables, and oral defense guides.
- [Theoretical Foundations & Deep Q&A](file:///Users/lucapodavini/Projects/master-thesis/docs/04_thesis_report/theoretical_foundations_and_qa.md): In-depth mathematical justifications:
  - Subsumption of continuous camera noise into discrete VLM error modes.
  - Analytical and cognitive proof of $N_p = 5$ frames ($500\text{ ms}$) permanence window.
  - Generalization of egocentric qualitative reasoning to full 6-DOF motion.
  - Recursive Discrete Topological Bayes Filter formalization.
  - Mathematical proof why Jaccard $\ge 0.70$ demands $>82.4\%$ scene overlap for loop closures.
  - Information-theoretic active perception via Shannon entropy.

## 🎮 Simulation Controls

| **Key / Input** | **Action** |
| --- | --- |
| **Left Mouse Click** | Lock mouse cursor and enable 3D camera look (Look Around) |
| **ESC** | Unlock mouse cursor |
| **W, A, S, D** | Planar movement (Forward, Left, Backward, Right) |
| **SPACE / LSHIFT** | Vertical elevation (Up / Down) |
