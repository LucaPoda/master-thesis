# Roadmap & Architectural Reflections

We have completed the full architectural evolution from the initial deterministic prototype (`v1`), through an intermediate metric-probabilistic exploration, to a fully validated **Pure Topological & Metric-Free Semantic SLAM** system (`v2`, Phases 1–6 completed).

## Completed Milestones (Phases 1 to 6)
1. **Phase 1 — Pure Topological Foundation:** Removed all continuous Cartesian state estimators (EMA, WLS, KF, EKF). The agent's cognitive state is strictly a discrete probability distribution ($\text{Bel}_t$) over a dynamic Semantic Scene Graph (`TopologicalBayesFilter` & `GraphTracker`).
2. **Phase 2 — Working Memory & VLM Denoising:** Implemented `SemanticTemporalFilter` (`src/temporal_filter.py`) with 4-state hysteresis track management ($N_p = 5$ frames = $500\text{ ms}$ object permanence, $N_c = 2$ anti-hallucination confirmation) and sliding-window majority voting ($W = 5$) for spatial relations.
3. **Phase 3 — Qualitative Action Model, Freksa Consistency Gating & Dynamic Consensus:** Implemented `QualitativeActionModel` (`src/action_model.py`), action-typed directed edges $(u, v, a_t)$, dynamic node consensus signatures (`src/agent_state.py`), action-conditioned Markov prediction (`src/topological_filter.py`), and Freksa egocentric consistency likelihood gating (`src/spatial_consistency.py`).
4. **Phase 4 — Deductive QSR Inference, Active Entropy Exploration & Live Web UI:** Implemented `RelationalInferenceEngine` (`src/relational_inference.py`) with RCC-8/Freksa transitive closures, `ActiveExplorationController` (`src/controllers.py`) driven by Shannon Entropy minimization ($H_{\text{threshold}} = 1.2\text{ bit}$), and the real-time FastAPI/Vis.js visualizer (`src/visualizer_server.py`).
5. **Phase 5 — Comparative Ablation Benchmarks & Publication Figures:** Built the automated 3-way ablation benchmark runner (`scripts/run_benchmarks.py`), publication figure generator (`scripts/generate_thesis_plots.py`), and comprehensive thesis reports (`docs/04_thesis_report/`).
6. **Phase 6 — Physical Collision Integrity, Wall Line-of-Sight Occlusion & Interactive Evaluation:** Added 2D solid AABB collision enforcement in `WorldState`, 2D Liang-Barsky wall occlusion raycasting in `VLMPerceptionSystem`, obstacle-detour doorway pathing in `generate_room_coverage`, action-conditioned turn consolidation, and the interactive evaluation notebook (`notebooks/evaluation.ipynb`).

---

## Future Roadmap (Next Thesis Phases)
1. **Phase 7 (Step 2) — Video-Stream VLM & Relational Scene Graph Extraction:** Train/integrate a visual-semantic front-end operating on live RGB video streams ($5-10\text{ Hz}$) with local multi-object tracking / instance Re-ID and qualitative spatial predicate prediction outputting `SemanticState` payloads into the existing topological SLAM backend.
2. **Phase 8 (Step 3) — Real-World Embodied Deployment (Mobile Rover / Drone):** Couple topological graph planning (BFS/Dijkstra over action-typed edges) with low-level Image-Based Visual Servoing (IBVS) and reactive obstacle avoidance on physical hardware.
