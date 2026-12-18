# Architectural Decision Record (ADR) 009: Flat Action-Typed View-Graph over Hierarchical Room/Place Super-Nodes

**Date:** 2026-11-28  
**Status:** Accepted

---

## 1. Context and Motivation
In our Pure Topological & Metric-Free Semantic SLAM architecture, each node stores an **egocentric** semantic signature (`visible_objects` plus directional relations such as `left`, `right`, `front`, `back`). Because egocentric predicates depend on the observer's heading, looking at the same physical area from different orientations produces distinct, mutually incompatible relational configurations (`consolidate_turns=False` in `GraphTracker`).

Consequently, a single physical room or area is represented by multiple viewpoint-dependent nodes connected by rotational directed edges (`TURN_LEFT`, `TURN_RIGHT`, `TILT_*`), while physical displacements between areas are encoded by translational edges (`FORWARD`, `BACKWARD`, `STRAFE_*`).

During architectural review, we evaluated whether to introduce a **second hierarchical graph layer** (aggregating viewpoint nodes into higher-level super-nodes) to achieve a 1-to-1 structural correspondence with physical rooms, or to retain a **single-layer flat View-Graph** in the core SLAM engine.

---

## 2. Options Considered

| Option | Paradigm & Literature Reference | Evaluation & Trade-Offs | Verdict |
| :--- | :--- | :--- | :---: |
| **Option 1: Hierarchical Room Super-Nodes** | 2-layer scene graph (`Viewpoints -> Rooms`), inspired by **Hughes et al. (RSS 2022, Hydra)** and **Werby et al. (RSS 2024, HOV-SG)**. | **Rejected:** Imposes a strong architectural assumption that the environment is partitioned into bounded indoor rooms separated by walls and doorways. Fails or degrades arbitrarily in open spaces, large halls/warehouses, long corridors, open-plan offices, or outdoor environments. Furthermore, segmenting rooms reliably without metric geometry (ESDF/GVD) or a room-level semantic classifier introduces brittle heuristics. | **Rejected** |
| **Option 2: Hierarchical Place Super-Nodes (View $\to$ Place)** | Environment-agnostic equivalence classes of Views connected solely by pure in-place rotations (`TURN_*`, `TILT_*`, `STAY`), grounded in **Kuipers (2000, Spatial Semantic Hierarchy)**. | **Deferred to optional post-analysis:** Unlike "Rooms", "Places" make no wall/door assumptions and hold universally in $SE(3)$ (rotating in place changes orientation $SO(3)$, not position $\mathbb{R}^3$). However, embedding hard Place clustering inside the live Bayesian SLAM state introduces **irreversible merge errors** whenever actuator slip or IMU/odometry noise misclassifies a mixed translational-rotational motion as a pure rotation, corrupting the topology. | **Not in Core SLAM** *(Optional post-hoc view)* |
| **Option 3: Flat Action-Typed View-Graph** | Single-layer directed graph of viewpoint-dependent semantic states labeled by qualitative/continuous motor actions, grounded in **Franz et al. (Autonomous Robots 1998, View-Graphs)**, **Cummins & Newman (IJRR 2008, FAB-MAP)**, and **Shah et al. (CoRL 2022, LM-Nav / ViNG)**. | **Selected:** Completely environment-agnostic (works identically in rooms, corridors, large open halls, and outdoor spaces). Preserves exact egocentric relational consistency inside every node, keeps the discrete HMM belief space minimal and mathematically clean (Occam's Razor), and avoids irreversible clustering bugs. Because every edge already carries its motor transition type (`TURN_*` vs `FORWARD`), rotational vs. translational structure remains implicitly encoded and queryable at any time. | **Accepted** |

---

## 3. Decision
1. **Retain a Flat Action-Typed View-Graph in Core SLAM:** Both `TopologicalBayesFilter` and `GraphTracker` operate exclusively on a single-layer graph of viewpoint-dependent semantic nodes connected by directed action-typed edges `(u, v, action)`. No `Room` or `Place` super-node hierarchy is maintained inside the online probabilistic estimator.
2. **Environment-Agnostic Generality:** The SLAM backend makes zero assumptions about indoor room partitioning, walls, or doorways.
3. **Derived Rotational Clustering Only On-Demand:** Whenever higher-level omnidirectional summaries are desired (e.g., for thesis visualization, debugging, or downstream planning heuristics), connected components over purely rotational edges (`TURN_LEFT`, `TURN_RIGHT`, `TILT_UP`, `TILT_DOWN`, `STAY`) can be computed **post-hoc / on-demand** without mutating the core belief state or graph topology.
4. **Metric Alignment:** Structural compactness and over-segmentation evaluations must compare reconstructed node cardinality against **Ground-Truth Oracle Viewpoint Nodes** (rather than `num_nodes / num_rooms`, which conflates viewpoint granularity with room count).

---

## 4. Consequences

### Pros
* **Universal Applicability:** Valid across structured multi-room indoor maps, single large halls, unstructured open spaces, and outdoor scenarios without architectural changes.
* **No Irreversible Merging Errors:** Eliminates false place-merging caused by noisy proprioception or misclassified turn-vs-advance transitions.
* **Simpler, Exact Bayesian Formulation:** The discrete HMM belief $\text{Bel}_t$ remains defined over a single flat state space $\mathcal{X}_t = \{N_1, \dots, N_K, N_{\text{new}}\}$ with zero extra clustering hyperparameters.
* **Preserved Implicit Structure:** Action-typed edges already distinguish zero-translation orientation changes from physical displacements, supporting both directional navigation and optional post-hoc Place extraction.

### Cons
* **Higher Node Cardinality per Physical Area:** Turning $360^\circ$ in place generates multiple viewpoint nodes rather than a single room node; documentation and thesis reports must explicitly state that nodes correspond to *semantic viewpoints* (view-cones), not rooms.
* **Omnidirectional Out-of-Sight Queries Require 1-Hop Graph Traversal:** Determining what lies behind the agent requires traversing outgoing `TURN_*` edges from the current viewpoint node rather than reading a single room-level container.
