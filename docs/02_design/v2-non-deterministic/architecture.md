# Architecture (v2 Pure Topological & Metric-Free Semantic SLAM)

The system is decoupled using the **Single Responsibility Principle (SRP)** and **Dependency Inversion**. Components communicate via an untyped generic data buffer (`PerceptionInput`), mimicking ROS 2 publisher/subscriber mechanics.

## `SimulationCoordinator` (`src/main.py`)
The centralized root composer. It handles dependency injection, loads YAML configurations dynamically (`config/`), and orchestrates the sequential execution of physical kinematics, stochastic VLM perception, working memory filtering, deductive spatial reasoning, discrete Bayesian localization, and graph tracking during each simulation tick.

## Core Pipeline Modules
1. **`MapGenerator` (`src/map_generator.py`)**: Procedurally generates multi-room indoor environments (Levels 0–3) with shared doorways, obstacle-free doorway routing (`_plan_collision_free_segment`), and closed-loop room coverage tours (`generate_room_coverage`).
2. **`WorldState` (`src/world_state.py`)**: Ground-truth 3D physical simulator enforcing 2D solid AABB collision detection against walls and furniture (`collides_2d`) and boundary clamping.
3. **`Controllers` (`src/controllers.py`)**:
   * `ActiveExplorationController` (`--explore`): Information-theoretic controller minimizing Shannon Entropy $H(\text{Bel}_t)$ via dual-mode switching (`ACTIVE_LOCALIZATION` turn scans when $H > 1.2\text{ bit}$, `ACTIVE_MAPPING` doorway frontier advances when $H \le 1.2\text{ bit}$).
   * `TrajectoryController` (`--auto`): Deterministic passive exploration baseline with kinematic stall recovery.
   * `KeyboardController`, `RecordingKeyboardController`, `ReplayController`: Interactive and deterministic replay controllers.
4. **`VLMPerceptionSystem` (`src/perception_system.py`)**:
   * *Optical Frustum & Wall Occlusion*: 6-plane frustum culling coupled with 2D Liang-Barsky line-of-sight wall occlusion (`_is_occluded_by_walls`).
   * *Stochastic VLM Perturbation*: Emits purely symbolic `SemanticState` observations corrupted by discrete object dropouts ($10\%$), relation dropouts ($15\%$), and antipodal relation swaps ($5\%$).
5. **`SemanticTemporalFilter` (`src/temporal_filter.py`)**: Short-term working memory with 4-state track hysteresis (*Tentative, Confirmed, Coasting, Deleted*, $N_p = 5$, $N_c = 2$) and domain-partitioned relational majority voting ($W = 5$).
6. **`RelationalInferenceEngine` (`src/relational_inference.py`)**: Computes the RCC-8 / Freksa deductive closure (symmetric inversions and directional transitivity) and enriches localized states with out-of-sight node consensus memory.
7. **`QualitativeActionModel` (`src/action_model.py`) & `SpatialConsistencyValidator` (`src/spatial_consistency.py`)**: Discretizes motor commands into qualitative symbolic actions (`STAY`, `FORWARD`, `BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`) and validates frame-to-frame relational transitions against Freksa's conceptual neighborhood rules, computing the likelihood gating factor $\kappa \in [0.1, 1.0]$.
8. **`TopologicalBayesFilter` (`src/topological_filter.py`)**: Action-conditioned discrete Hidden Markov Model maintaining $\text{Bel}_t$ over $\{N_1, \dots, N_K, N_{\text{new}}\}$ via action-congruent probability flow ($80\%/20\%$) and gated Jaccard / frustum sub-graph emission likelihoods.
9. **`GraphTracker` (`src/agent_state.py`)**: Manages topological node expansion, action-typed directed edges $(u, v, a_t)$, dynamic co-visibility consensus signatures, in-place turn consolidation, and posterior Loop Closure detection ($\text{Bel}_t(N_k) \ge 0.70$).
10. **`GraphVisualizerBridge` (`src/visualizer_server.py`, `src/index.html`)**: Real-time FastAPI / WebSocket / Vis.js dashboard streaming live topological graph growth, MAP node highlight, directed action edges, and Shannon entropy telemetry.
