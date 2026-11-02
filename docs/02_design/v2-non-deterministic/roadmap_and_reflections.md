# Roadmap & Architectural Reflections

We have successfully transitioned the architecture from its initial deterministic state (`v1`) through an intermediate metric-probabilistic exploration, to a fully decoupled **Pure Topological & Metric-Free Semantic SLAM** system (`v2`).

## Recent Achievements
1. **Procedural Generation:** We moved away from static configurations. The `MapGenerator` allows us to instantly create and persist dynamic environments, ensuring our topological reasoning handles edge cases and unpredictable clutter.
2. **Pure Topological Representation:** The agent maintains zero Cartesian metric state. Instead of tracking global $(x, y, z, \text{yaw})$ coordinates, the agent's state is modeled as a discrete probability distribution over nodes in a Semantic Scene Graph (`TopologicalBayesFilter`).
3. **Decoupled Simulation vs Agent:** The 3D engine (Panda3D) and `WorldState` manage true 3D physics and ground truth. The agent interacts with the world solely via stochastic semantic observations emitted by `VLMPerceptionSystem`.
4. **Autonomous Graph Tracking & Loop Closure:** `GraphTracker` manages graph growth dynamically. Node expansion occurs when probability concentrates on a hypothetical `NEW_NODE`, and loop closures occur autonomously when belief surpasses the confidence threshold without requiring geometric metric reconciliation.
5. **Deterministic Replay & Telemetry:** We decoupled kinematic controllers from the agent's internal belief. The `TelemetryLogger` and `ReplayController` enable deterministic trajectory replays while logging ground truth poses, belief distributions, and raw VLM observations.

---

## Architectural Evolution: From Metric Filters to Pure Topological SLAM

### The Metric Exploration & Its Supersedence (October 2026)
In earlier iterations, we experimented with metric filtering pipelines (EMA, Weighted Least Squares, Kalman Filter, Extended Kalman Filter) operating on Cartesian coordinates and considered range/bearing egocentric Jacobians. Telemetry revealed that fitting metric filters to qualitative semantic abstractions introduced unnecessary fragility:
- Estimating continuous Cartesian coordinates is orthogonal to the goal of high-level semantic navigation and scene graph reasoning.
- Metric Kalman filters require precise geometric models and are brittle when faced with semantic misclassifications and perceptual aliasing.

### The Pure Topological Paradigm (Current Architecture)
We replaced all metric filters with a discrete Hidden Markov Model / Bayesian Filter (`TopologicalBayesFilter`):
1. **Belief Distribution:** The state is a categorical distribution over discrete topological nodes $\{1, \dots, N\}$ plus a discovery state $\text{NEW\_NODE} (-1)$:
   $$P(\text{State}_t = s) \quad \text{for } s \in \{\text{nodes}\} \cup \{\text{NEW\_NODE}\}$$
2. **Topological Prediction:** As the agent moves, probability mass diffuses along existing graph edges (`edges`), with residual probability flowing toward $\text{NEW\_NODE}$.
3. **Semantic Emission / Update:** Likelihoods are computed via graph-theoretic similarity (Jaccard index over visible object sets and egocentric qualitative spatial relations like `left`, `right`, `near`, `on-top`).
4. **Zero Metric Knowledge:** The agent has no access to global Cartesian coordinates or metric distances; all spatial relationships are qualitative and egocentric.

---

## Next Steps: Phase 2 (Object Permanence & VLM Denoising)

With noisy semantic perception actively subject to stochastic false negatives and visual flickering (dropout of visible objects frame-to-frame):
1. **Temporal Filtering (`SemanticTemporalFilter`):** Implement sliding-window persistence and hysteresis for detected objects to provide object permanence before feeding states to the topological filter.
2. **Spatial Relation Consistency:** Stabilize egocentric qualitative relations across frames to prevent spurious topological node transitions caused by marginal bounding box jitters.
3. **Ground Truth Validation:** Benchmark the filtered VLM observations against geometric frustum ground truth (`GroundTruthSpatialReasoner`) to quantify perceptual accuracy and graph fidelity.
