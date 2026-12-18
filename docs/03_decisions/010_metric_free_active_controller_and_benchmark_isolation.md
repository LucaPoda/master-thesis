# ADR 010: Metric-Free Active Exploration Controller Separation & Benchmark Isolation

**Date:** 2026-11-28  
**Status:** Accepted

## Context

An architectural audit of `src/controllers.py` and `src/main.py` identified two methodological flaws in how `ActiveExplorationController` (`--explore`) currently operates:
1. **Cartesian Data Leakage:** `SimulationCoordinator` passes `map_config` to `ActiveExplorationController`, which pre-computes `generate_room_coverage(map_config)` — the exact same global Cartesian `(x, y, z)` waypoint tour used by `TrajectoryController` — making the metric-free exploration branch unreachable and contradicting the pure metric-free claim.
2. **Speed Confounding Variable:** `ActiveExplorationController` moved at `4.5 m/s` while `TrajectoryController` moved at `3.0 m/s`, confounding ablation comparisons on fixed-tick benchmarks.

At the same time, the controller is not the core scientific contribution of this phase (which focuses on stochastic VLM simulation, post-processing, and metric-free topological SLAM). It should remain lightweight and demonstrative rather than over-engineered, while strictly respecting the metric-free boundary.

## Decision

We decouple the controllers cleanly by role and enforce strict metric-free isolation on active exploration:

1. **`TrajectoryController` (`--auto`) — Deterministic Perception/SLAM Benchmark Rail:**
   - Retained explicitly as the invariant, pre-computed trajectory baseline to validate and compare different perception, filtering, gating, and inference configurations *ceteris paribus* (identical environment, identical physical path, identical speed).
   - Optionally paired with an explicit `EntropyGatedTrajectoryController` (same speed and path) whenever isolating solely the effect of entropy-triggered pause/scan events.

2. **`ActiveExplorationController` (`--explore`) — Pure Metric-Free Demonstrative Explorer (Environment-Agnostic):**
   - **Zero global map access:** Remove `map_config`, `generate_room_coverage`, and any reliance on global Cartesian pose (`agent_state.position`, `yaw`, or `doors` coordinates) from `ActiveExplorationController`.
   - **No hardcoded doorway channel:** Explicitly reject adding a dedicated vertical perception channel for doors/openings (`visible_openings`). Hardcoding doorway detection violates the environment-agnostic principle established in ADR 009 (*Flat Action-Typed View-Graph*). Any future traversability cue (e.g., `traversable`, `openable`) must emerge uniformly as a generic **object affordance property** (`objects`, `properties`, `relations`) extracted by the real VLM, not as a specialized controller hack.
   - **Speed parity:** Align linear speed (`move_speed = 3.0 m/s`) with `TrajectoryController` to eliminate velocity confounding.
   - **Dual-mode control policy:**
     - **High Uncertainty (Schmitt-Trigger Hysteresis: enter $H > 1.35\text{ bit}$, exit $H < 1.00\text{ bit}$, cooldown $3.0\text{ s}$):** Execute bounded in-place scanning rotations (*Active Localization*) while temporarily attenuating `NEW_NODE` spawning in `TopologicalBayesFilter` so panoramic scans disambiguate the current node without over-segmenting the view-graph.
     - **Low Uncertainty:** Navigate autonomously via **Visit-Count Penalized Topological Action-Frontier Expansion + Local Bouncer**:
       1. **Unexplored Action Slots & Visit-Count Novelty** (*Dudek et al., IEEE T-RA 1991; Kuipers, AIJ 2000 SSH; Thrun 1992*): Score candidate actions `(N_curr, action)` using edge traversal visit counts, target node visit penalties, and downstream unexplored-frontier bonuses so the agent systematically leaves consolidated corridors and explores unvisited branches.
       2. **Terminal Boundaries (`BLOCKED`) & Local Proximity Reflex:** Use a purely local collision/bumper signal (no global coordinates) to deflect around obstacles and mark `(N_curr, FORWARD)` as a **terminal/closed boundary (`BLOCKED`)**, preventing redundant collisions and letting the agent systematically pivot toward open directions.

3. **Deferred Future Research — Graph-Level Relational Planner & Open-World Exploration (To Discuss with Thesis Advisor):**
   - Once the real VLM front-end (Step 2) clarifies which semantic attributes, affordances, and predicates can be extracted reliably from live video, a dedicated **Graph-Level Relational Planner** will be designed on top of `GraphTracker`:
     - **Object Affordance Properties:** Represent passages, support surfaces, and interactive elements uniformly as ordinary graph objects carrying VLM-inferred properties (e.g., `traversable`, `movable`, `support_surface`) rather than hardcoded classes.
     - **Open-World Relational Slots & Occlusion Frontiers** (*Connolly, ICRA 1985 Next-Best-View; Open-World Assumption*): Explore representing unobserved directional neighborhoods around perceived landmarks (e.g., `UNKNOWN` slot behind an object vs. physically closed terminal boundary such as a wall, ceiling, or confirmed empty space) to actively plan views that complete missing relational knowledge. Note to evaluate with the advisor: transitioning per-object `back`/occlusion slots from purely egocentric predicates to object-centric/allocentric tracking introduces viewpoint-invariance and scalability trade-offs in cluttered rooms, so it is deliberately deferred until after real VLM capabilities are characterized.
     - **Multi-Hop Topological Frontier Routing:** Plan multi-step trajectories via BFS/Dijkstra over action-typed edges `(u, v, action)` to revisit nodes with open action/relational frontiers and reach full environment coverage.

## Consequences

* **Pros:**
  * Restores 100% epistemological integrity of the metric-free claim (zero Cartesian leakage into the agent's autonomous controller).
  * Fully preserves environment-agnosticism (no hardcoded door/room assumptions, fully consistent with ADR 009).
  * Keeps `ActiveExplorationController` clean, minimal, and scientifically grounded (entropy + topological action frontiers + `BLOCKED` terminal slots + local bouncer) without premature planner over-engineering.
  * Preserves `TrajectoryController` as a clean, reproducible scientific benchmark rail at equal velocity (`3.0 m/s`).
  * Captures a clear, literature-backed research agenda (affordance properties + Open-World relational slots / occlusion frontiers) for discussion with the thesis advisor before Step 2/3.
* **Cons:**
  * Requires exposing a purely local bumper/proximity signal from `WorldState` and tracking terminal `BLOCKED` action slots per node.
  * Until the future multi-hop graph-level frontier planner is added, autonomous multi-room coverage relies on local action-frontier expansion rather than global multi-hop BFS planning.
