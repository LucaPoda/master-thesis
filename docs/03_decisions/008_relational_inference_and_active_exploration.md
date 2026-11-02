# Architectural Decision Record (ADR) 008: Relational Inference Engine, Information-Theoretic Active Exploration, and Real-Time Web Visualizer

## 1. Context and Motivation
In Phase 3 (ADR 007), we implemented the `QualitativeActionModel`, action-conditioned belief transitions in `TopologicalBayesFilter`, and egocentric consistency gating via `SpatialConsistencyValidator`.

However, the topological semantic SLAM agent still exhibited critical limitations:
1. **Deductive Relational Incompleteness:** The agent could only reason about explicitly perceived spatial relations. Implicit relations resulting from symmetric inverses (e.g. $A \text{ left } B \iff B \text{ right } A$) or directional transitive chains ($A \text{ left } B \land B \text{ left } C \implies A \text{ left } C$) remained uncomputed. Furthermore, when landmark $A$ passed out of the optical field of view while landmark $B$ remained visible, the spatial relationship between $A$ and $B$ was lost from immediate working memory.
2. **Passive / Scripted Navigation:** Agent motion was constrained to open-loop manual teleoperation or fixed geometric sweeping (`TrajectoryController`), lacking information-seeking autonomy to resolve topological ambiguities.
3. **Disrupted Web Visualization:** The FastAPI/Vis.js visualization bridge contained method duplications and lacked real-time rendering of Bayesian belief probabilities, action-typed directed edges, and live SLAM telemetry.

Phase 4 solves these challenges by endowing the agent with qualitative spatial inference, Shannon entropy-guided active exploration, and a restored live web dashboard.

---

## 2. Theoretical Foundations
The architecture is grounded in qualitative spatial reasoning and active perception literature:
- **Randell, Cui, & Cohn (1992):** *A Spatial Logic Based on Regions and Connection (RCC-8)*. Composition tables, transitivity closures, and topological relation networks.
- **Freksa & Zimmermann (1992):** *On the Equality and Ordering of Spatial Directions*. Directional calculi, reference frame transformations, and inverse directional symmetries.
- **Thrun, Burgard, & Fox (2005):** *Probabilistic Robotics* (Chapter 17: Exploration and Active Localization). Information-theoretic action selection targeting maximal expected reduction in state uncertainty.
- **Mor & Indelman (2023):** *Probabilistic Qualitative Localization and Mapping*. Qualitative spatial constraints on landmark triplets and action-conditioned topology.

---

## 3. Architecture & Implementation

```mermaid
flowchart TD
    RawVLM["VLM Perception"] --> TempFilter["SemanticTemporalFilter (Working Memory)"]
    TempFilter -->|filtered_vlm| InferenceEngine["RelationalInferenceEngine (RCC-8 / Freksa)"]
    NodeMemory["Node Consensus Memory"] -.->|enrich_with_node_memory| InferenceEngine
    
    InferenceEngine -->|inferred_vlm| BayesFilter["TopologicalBayesFilter (HMM)"]
    BayesFilter -->|Belief Distribution Bel| ActiveCtrl["ActiveExplorationController"]
    
    ActiveCtrl -->|H > 1.2 bit| Disambiguate["Active Localization (TURN_LEFT / TURN_RIGHT)"]
    ActiveCtrl -->|H <= 1.2 bit| Advance["Active Mapping (FORWARD)"]
    
    Disambiguate --> ActionModel["QualitativeActionModel"]
    Advance --> ActionModel
    ActionModel -->|executed_action| BayesFilter
    
    BayesFilter -->|Belief Distribution| Tracker["GraphTracker"]
    Tracker --> Visualizer["GraphVisualizerBridge (FastAPI / Vis.js)"]
    ActiveCtrl -->|Telemetry| Visualizer
```

### 3.1 Relational Inference Engine (`src/relational_inference.py`)
Implements `RelationalInferenceEngine` computing the deductive closure over the qualitative spatial graph:
1. **Symmetric Inversion Rules:**
   $$\begin{aligned}
   (A, \text{left}, B) &\iff (B, \text{right}, A) \\
   (A, \text{front}, B) &\iff (B, \text{back}, A) \\
   (A, \text{on-top}, B) &\iff (B, \text{on-bottom}, A) \\
   (A, \text{over}, B) &\iff (B, \text{under}, A) \\
   (A, \text{near}, B) &\iff (B, \text{near}, A)
   \end{aligned}$$
2. **Directional Transitive Composition:**
   - Horizontal: $(A, \text{left}, B) \land (B, \text{left}, C) \implies (A, \text{left}, C)$
   - Depth: $(A, \text{front}, B) \land (B, \text{front}, C) \implies (A, \text{front}, C)$
   - Vertical: $(A, \text{on-top}, B) \land (B, \text{on-top}, C) \implies (A, \text{over}, C)$
   - Compositions for `over`, `under`, `right`, and `back` are iteratively resolved until fixpoint ($f(f(x)) = f(x)$).
3. **Out-of-Sight Node Memory Composition (`enrich_with_node_memory`):**
   When landmark $B \in V_{\text{visible}} \cap V_{\text{node}}$ and landmark $A \in V_{\text{node}} \setminus V_{\text{visible}}$, topological relations $(A, r, B)$ stored in node consensus are preserved in the current scene context, bridging immediate perception with topological memory.

### 3.2 Information-Theoretic Active Exploration (`src/controllers.py`)
Implements `ActiveExplorationController(BaseController)`:
1. **Shannon Entropy of Belief:**
   $$H(\text{Bel}) = - \sum_{x \in \text{Bel}, p(x) > 0} p(x) \log_2 p(x)$$
2. **Two-Mode Policy ($H_{\text{threshold}} = 1.2\text{ bit}$):**
   - **Active Localization / Disambiguation ($H(\text{Bel}) > 1.2\text{ bit}$):** High uncertainty across multiple nodes. The agent executes in-place egocentric rotation (`TURN_LEFT` or `TURN_RIGHT`) with fixed rotational duration (1.5s, ~90°) to scan co-visible landmarks, collapsing belief entropy.
   - **Active Mapping / Advance ($H(\text{Bel}) \le 1.2\text{ bit}$):** Confident MAP localization ($\hat{x}$). The agent drives forward (`FORWARD`) along its heading vector to explore unknown regions and traverse unconfirmed topological frontiers toward `NEW_NODE`.
   - **Kinematic Obstacle Avoidance:** If forward advancement experiences prolonged kinematic stall ($\|\Delta \mathbf{x}\| < 0.05\text{ m}$ over 2.0s), the controller switches to `TURN_RIGHT` recovery.

### 3.3 Web Visualizer Server (`src/visualizer_server.py` & `src/index.html`)
1. Fixed method duplication in `GraphVisualizerBridge` using modern FastAPI `lifespan`.
2. `_serialize_graph()` augmented with:
   - Node belief probabilities `belief_prob` calculated by `TopologicalBayesFilter`.
   - Active MAP node indicator `is_current = (nid == best_node)`.
   - Directed edge labels with qualitative actions (`label: edge[2]`, `arrows: 'to'`).
   - Live telemetry payload (`current_action`, `belief_entropy`, `permanence_objects`).
3. `src/index.html`:
   - Luminous glowing cyan border and shadow on the active MAP node.
   - Directed arrowheads with middle-aligned action typography on topological edges.
   - Real-time sidebar dashboard streaming action, entropy in bits, and active permanence tracks.

---

## 4. Consequences & Verification
- **Test Suite Completeness:** All 111 unit and integration tests passing (`pytest tests/ -v`, 0 failures, 0 errors).
- **Autonomous Headless Validation:** Tested with `python src/main.py --headless --explore --default --max-ticks 200`:
  - Successfully observed initial forward expansion ($H = 0.0$ bit).
  - Entropy elevation upon multi-hypothesis branching ($H = 1.585$ bit) triggered autonomous `TURN_LEFT` scanning rotations.
  - Scan collapsed entropy to $< 1.0$ bit, smoothly resuming `FORWARD` advancement.
- **Metric-Free Integrity:** No Cartesian coordinates or continuous state estimators reintroduced into the agent's decision logic; the state representation remains strictly discrete probability over the Semantic Scene Graph.
