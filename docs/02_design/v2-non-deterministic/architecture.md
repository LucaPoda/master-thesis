# Architecture (v2 Pure Topological & Metric-Free Semantic SLAM)

The system is decoupled using the **Single Responsibility Principle (SRP)** and **Dependency Inversion**. Components communicate via an untyped generic data buffer (`PerceptionInput`), mimicking ROS 2 publisher/subscriber mechanics.

## `SimulationCoordinator` (`src/main.py`)
The centralized root composer. It handles dependency injection, loads YAML configurations dynamically (`config/`), and orchestrates the sequential execution of physical kinematics, stochastic VLM perception, working memory filtering, deductive spatial reasoning, discrete Bayesian localization, and graph tracking during each simulation tick.

## Core Pipeline Modules
1. **`MapGenerator` (`src/map_generator.py`)**: Procedurally generates multi-room indoor environments (Levels 0–3) with shared doorways, obstacle-free doorway routing (`_plan_collision_free_segment`), and closed-loop room coverage tours (`generate_room_coverage`).
2. **`WorldState` (`src/world_state.py`)**: Ground-truth 3D physical simulator enforcing 2D solid AABB collision detection against walls and furniture (`collides_2d`), boundary clamping, realistic 6-DOF actuator slip/bias + proprioceptive odometry/IMU sensor noise (`step_motion`), body-frame command support (`body_frame=True`), and purely local ego-proximity/bumper sensing (`get_local_proximity_signal`).
3. **`Controllers` (`src/controllers.py`)**:
   * `ActiveExplorationController` (`--explore`, ADR 010): 100% metric-free, environment-agnostic controller (zero `map_config` or Cartesian coordinate access, speed parity `3.0 m/s`) driven by **Schmitt-trigger Shannon Entropy hysteresis** ($H_{\text{high}} = 1.35\text{ bit}$, $H_{\text{low}} = 1.00\text{ bit}$, $3.0\text{ s}$ cooldown for *Active Localization*) and **Visit-Count Penalized Topological Action-Frontier Expansion** with terminal `BLOCKED` slots + *Local Bouncer* reflex to prevent corridor oscillations.
   * `TrajectoryController` (`--auto`): Deterministic passive exploration benchmark rail (`3.0 m/s`) for *ceteris paribus* ablations.
   * `KeyboardController`, `RecordingKeyboardController`, `ReplayController`: Interactive and deterministic replay controllers.
4. **`VLMPerceptionSystem` (`src/perception_system.py`)**:
   * *Optical Frustum & 3D Occlusion*: 6-plane frustum culling coupled with 3D ray-AABB occlusion against walls and solid furniture (no hardcoded 20m room-grid cut: open doorways permit cross-room visibility) and QSR directional cones with $2.5^\circ$ angular deadzone.
   * *Complete Symbolic-Spatial VLM Error Suite (`ideal` / `nominal` / `harsh`)*: Heteroscedastic geometric dropout (area/distance/edge/blur), Gaussian collinearity swaps, i.i.d. + Markovian co-occurrence object FPs (POPE/LURE), spurious 2D projection edges, ARO/Winoground role-binding swaps, 2D/3D perspective & contact/suspension confusions, intra-frame conflicts, post-occlusion ID switches, overconfident confidences, and configurable rate ($1-10\text{ Hz}$) + async latency queue.
5. **`IntraFrameQSRSanitizer` (`src/qsr_sanitizer.py`)**: Enforces irreflexivity, intra-domain/reversed-pair conflict resolution, and strict-order DAG cycle elimination via Weighted Minimum Feedback Arc Set prior to memory and deduction (with `enforce_ontology: false` as the domain-agnostic default, and opt-in physical support-rank priors).
6. **`SemanticTemporalFilter` (`src/temporal_filter.py`)**: Time-based working memory with **asymmetric hysteresis** (strict calibrated admission `min_confirm_confidence = 0.56` + $N_c = 2$ consecutive hits on objects and new relations; patient retention $\tau_p = 0.65\text{ s}$, rate-invariant across $1-10\text{ Hz}$, accelerated by `egomotion_decay_factor = 2.8` on fast turns $>5^\circ/\text{tick}$) and Temperature-Scaled ($T = 1.8$) confidence-weighted relational voting ($W = 5$).
7. **`RelationalInferenceEngine` (`src/relational_inference.py`)**: Computes sound RCC-8/Freksa deductive closure over sanitized DAGs (with `require_near_for_directional: true` proximity gating for directional transitivity) and stores out-of-sight recalled objects strictly in `recalled_objects` without polluting `visible_objects`.
8. **`QualitativeActionModel` (`src/action_model.py`) & `SpatialConsistencyValidator` (`src/spatial_consistency.py`)**: Aligned with Panda3D right-handed Z-up kinematics (`+yaw = CCW = TURN_LEFT`), supporting 6-DOF discrete multi-axis and continuous body-frame optical flows evaluated independently per orthogonal domain.
9. **`TopologicalBayesFilter` (`src/topological_filter.py`)**: Flat View-Graph HMM (ADR 009) using **Tempered / Power Likelihood** $\mathcal{L}(Z_t \mid x)^\kappa$, decoupled uniform global relocalization prior (`relocalization_mix = 0.03`, Kidnapped Robot), `unexplored_lc_share = 0.40` (routing a share of unexplored transition mass to existing nodes for loop closure), active-scan `NEW_NODE` suppression (`active_scanning=True`, `NEW_NODE` likelihood `0.105` vs `0.30`), and FAB-MAP-inspired **Weighted IDF-Jaccard**.
10. **`GraphTracker` (`src/agent_state.py`)**: Flat Action-Typed View-Graph maintaining adaptive EMA viewpoint consensus signatures (`consensus_ema_alpha = 0.20`, `consensus_threshold = 0.30`), strictly directed action edges `(u, v, action)` with visit counts (`edge_visit_counts`) and unique parallel IDs, terminal `BLOCKED` action slots, `active_scanning` spawn suppression (`0.60` vs `0.35`), and posterior Loop Closure detection ($\text{Bel}_t(N_k) \ge 0.70$).
11. **`GraphVisualizerBridge` (`src/visualizer_server.py`, `src/index.html`)**: Real-time FastAPI / WebSocket / Vis.js dashboard with robust underscore relation parsing, parallel curved action edges, MAP highlight, tempered $\kappa$, and blocked frontier telemetry.

## Coordinate Convention (Panda3D Z-Up Right-Handed)
Across `core_types.py`, `world_state.py`, `action_model.py`, and `spatial_consistency.py`:
* $+Y$: **forward** (*surge*, $\Delta x$ in `ContinuousMotion` body frame)
* $+X$: **right** (*sway*, $\Delta y$ in `ContinuousMotion` body frame)
* $+Z$: **up** (*heave*, $\Delta z$ in `ContinuousMotion` body frame)
* $+\Delta\psi$ (`yaw_delta > 0`): **counter-clockwise (CCW)** rotation about $+Z$ $\implies$ `TURN_LEFT` (stationary objects drift rightward in FOV, $+\Phi_{\text{horiz}}$)
* $+\Delta\theta$ (`pitch_delta > 0`): camera pitched upward $\implies$ `TILT_UP` (stationary objects drift downward in FOV, $-\Phi_{\text{vert}}$)

## Final Tuned Parameters (Phase 7 Reference Table)
Consolidated from `config/config_filters.yaml`, `config/config_sensors.yaml`, and `src/controllers.py`:

| Component | Parameter | Value |
| :--- | :--- | :---: |
| `ActiveExplorationController` | `entropy_high_threshold` / `entropy_low_threshold` | `1.35` / `1.00` bit |
| `ActiveExplorationController` | `rotation_duration` / `min_scan_cooldown` / `obstacle_recovery_timer` | `0.80 s` / `3.0 s` / `1.15 s` |
| `ActiveExplorationController` | `frontier_turn_duration` / `frontier_forward_duration` | `0.65 s` / `1.40 s` |
| `SemanticTemporalFilter` | `persistence_seconds` / `egomotion_decay_factor` | `0.65 s` / `2.8` |
| `SemanticTemporalFilter` | `confirmation_threshold` / `relation_confirmation_threshold` / `relation_window_size` | `2` / `2` / `5` |
| `SemanticTemporalFilter` | `confidence_temperature` / `min_confirm_confidence` | `1.8` / `0.56` |
| `TopologicalBayesFilter` & `GraphTracker` | `unexplored_lc_share` / `consensus_ema_alpha` / `loop_closure_threshold` | `0.40` / `0.20` / `0.70` |
| `VLMPerceptionSystem` (`nominal`) | `object_drop_base` / `fov_edge_drop_gain` / `angular_area_decay` / `motion_blur_gain` | `0.06` / `0.18` / `0.008` / `0.0012` |
