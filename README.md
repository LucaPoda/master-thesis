# Semantic Scene Graph - Simulator & Visualizer

This project is a simulated system capable of converting an agent's dynamic visual perception into a **Semantic Spatial Graph (Semantic Scene Graph)**. It serves as a study in translating pure geometric 3D vision into topological and relational semantic data.

## 🧪 Local Unit & Integration Test Suite

The project includes an exhaustive, fast, and 100% headless 4-level test suite executing via `pytest` without invoking any 3D graphics or Web Servers (177 tests total, including `hypothesis` property-based verification, completing in ~3s).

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
│   ├── 01_overview/             # Project goals & glossary (v1/v2)
│   ├── 02_design/               # Architecture & roadmap (v1/v2)
│   ├── 03_decisions/            # Architectural Decision Records (ADR 001–010)
│   ├── 04_thesis_report/        # Methodology, formal proofs, and thesis chapter
│   │   ├── figures/             # 300 DPI publication plots and vector PDFs (fig1–fig8)
│   │   └── methodology_and_results.md
│   ├── nfr_specs.md             # Phase 7 Non-Functional Requirements & SOTA registry
│   └── TODO.md                  # Development roadmap and completed milestones
├── scripts/
│   ├── run_benchmarks.py        # Phase 7 5-config ablation & Level-1 unit benchmark runner (--quick / --full)
│   └── generate_thesis_plots.py # Reproducible 8-figure thesis plot generator
├── src/
│   ├── action_model.py          # 6-DOF qualitative action model (Panda3D +yaw=TURN_LEFT)
│   ├── agent_state.py           # Flat Action-Typed View-Graph (ADR 009) & BLOCKED slots (ADR 010)
│   ├── controllers.py           # Keyboard, Replay, Trajectory (3.0 m/s) & 100% Metric-Free ActiveExplorationController
│   ├── core_types.py            # SemanticState (+recalled_objects/confidences), ContinuousMotion, PerceptionInput
│   ├── graphic_engine.py        # Panda3D renderer with pre-perception CollisionTraverser sync
│   ├── gt_evaluation.py         # Post-hoc GT Oracle replay, CHAIR_i, LC Precision/Recall, Symbolic SPL
│   ├── index.html               # Vis.js Web UI with robust underscore parsing, parallel edges & live telemetry
│   ├── interfaces.py            # Base abstract classes for SLAM components
│   ├── main.py                  # Simulation orchestration and single-variable ablation CLI flags
│   ├── map_generator.py         # Procedural map generation
│   ├── nfr_registry.py          # Shared NFR & SOTA verification registry
│   ├── perception_system.py     # Full symbolic-spatial VLM simulator (3D occlusion, presets, latency)
│   ├── qsr_ontology.py          # Centralized QSR domains, inverses, predicate parser & support-rank hierarchy
│   ├── qsr_sanitizer.py         # IntraFrameQSRSanitizer (support-rank ontology + Weighted MFAS DAG)
│   ├── relational_inference.py  # Sound QSR deductive closure over sanitized DAGs
│   ├── spatial_consistency.py   # 6-DOF egocentric Freksa consistency validator (per-domain)
│   ├── spatial_reasoner.py      # Ego-centric QSR directional cones with angular deadzone
│   ├── temporal_filter.py       # Time-based Working Memory (tau_p=0.65s, dual hysteresis, Temp-Scaled voting)
│   ├── topological_filter.py    # Discrete Bayes Filter with Tempered Likelihood L^kappa & Weighted IDF-Jaccard
│   ├── visualizer_server.py     # FastAPI / WebSocket Vis.js bridge
│   └── world_state.py           # Solid AABB physics, 6-DOF motion noise & local proximity bumper
├── tests/                       # 4-level headless Pytest suite (177 tests, incl. Hypothesis)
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
*   `--explore`: Engage the autonomous **ActiveExplorationController**, selecting qualitative actions driven by Shannon Entropy minimization ($H(\mathrm{Bel}_t)$) with Schmitt-Trigger hysteresis: in-place scanning rotations for active disambiguation when $H > 1.35\ \mathrm{bit}$ (exiting below $1.00\ \mathrm{bit}$), and action-frontier expansion when uncertain entropy is resolved.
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

The repository includes an end-to-end benchmarking and plotting pipeline designed for academic evaluation (5-config ablation study across `A`: Raw Baseline, `B1`: +Temporal Memory, `B2`: +Sanitizer & Inference, `B3`: +Freksa Gating & IDF, and `C`: Full Active Exploration):

```bash
# 1. Execute the 5-config comparative benchmark suite (--quick for 3 seeds, --full for 30 seeds + Wilcoxon)
.venv/bin/python scripts/run_benchmarks.py --quick

# 2. Generate all 8 publication figures (300 DPI PNG & vector PDF)
.venv/bin/python scripts/generate_thesis_plots.py
```

Generated plots are placed in `docs/04_thesis_report/figures/`:
*   `fig1_flickering_boxplots.png`: Jaccard consecutive semantic stability distributions.
*   `fig2_permanence_survival.png`: Object permanence empirical track survival under consecutive VLM dropouts.
*   `fig3_entropy_comparison.png`: Shannon belief entropy trajectory: Passive Sweep vs. Active Information-Theoretic Exploration.
*   `fig4_graph_topology_comparison.png`: Topological graph compaction: Raw Baseline over-segmentation vs. Proposed System structure.
*   `fig5_cartesian_semantic_trajectory.png`: Hybrid Cartesian-Semantic Trajectory & Shannon Entropy Action Profile.
*   `fig6_ablation_feature_isolation.png`: Phase 7 controlled 5-config single-variable ablation scorecard.
*   `fig7_gt_oracle_comparison.png`: Post-hoc Ground Truth Oracle perceptual & localization audit.
*   `fig8_layer_nfr_scorecard.png`: Level-1 isolated layer verification scorecard against NFRs (`docs/nfr_specs.md`).

### 5. Interactive Jupyter Evaluation Notebooks (`notebooks/evaluation.ipynb`, `notebooks/presentation_demo.ipynb`)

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
   - Global Thesis Benchmarks: Loads `log/benchmarks/unit_isolation_results.json` and `log/benchmarks/pipeline_benchmark_results.json` to render Figures 1–8 inline and populate automated NFR/SOTA tables (`notebooks/presentation_demo.ipynb` provides the walkthrough presentation view).

## 📚 Academic Documentation & Research Foundations

- [Thesis Methodology & Results Report](file:///Users/lucapodavini/Projects/master-thesis/docs/04_thesis_report/methodology_and_results.md): Complete research paper draft with empirical benchmark results, ablation tables, and oral defense guides.
- [Theoretical Foundations & Deep Q&A](file:///Users/lucapodavini/Projects/master-thesis/docs/04_thesis_report/theoretical_foundations_and_qa.md): In-depth mathematical justifications:
  - Subsumption of continuous camera noise into discrete VLM error modes.
  - Analytical and cognitive proof of the rate-invariant permanence window ($\tau_p = 0.65\text{ s}$, generalized from the $N_p = 5$ frames / $500\text{ ms}$ baseline).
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
