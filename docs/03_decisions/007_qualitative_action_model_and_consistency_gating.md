# Architectural Decision Record (ADR) 007: Qualitative Action Model, Action-Conditioned State Transitions, and Egocentric Consistency Gating

## 1. Context and Motivation
In Phase 2 (ADR 006), we introduced `SemanticTemporalFilter` to provide short-term working memory and hysteresis-based track management (object permanence and majority-voting relational consensus).

However, the Discrete Bayesian Filter (`TopologicalBayesFilter`) and the topological mapper (`GraphTracker`) remained open-loop and "blind" with respect to the agent's actual motor commands:
1. **Unconditioned Belief Diffusion:** During the prediction step (`predict()`), transition probabilities diffused uniformly to all topological neighbors, regardless of whether the robot drove forward, turned, or stood still.
2. **Untyped Topo-Edges:** Edges stored in `GraphTracker` were undirected pairs `(u, v)` lacking information about which motor decision produced the transition.
3. **Monolithic Node Signatures:** Node signatures were fixed permanently upon initial discovery (`self.node_states[nid] = current_observation`), retaining any initial sensory noise and preventing long-term semantic consolidation.
4. **Perceptual Contradiction Blindness:** When stochastic VLM output violated physical kinematics (e.g., the agent rotates clockwise by 45°, but a known landmark jumps to the right instead of drifting leftward in the egocentric field), the system possessed no qualitative validation mechanism to detect the inconsistency and down-weight the observation.

---

## 2. Theoretical Foundations
The qualitative motion and consistency architecture is grounded in foundational robotic and spatial reasoning literature:
- **Mor & Indelman (IROS 2023 / arXiv:2302.08735):** *Probabilistic Qualitative Localization and Mapping*. Formalizes qualitative constraints between pose and landmarks and action-conditioned qualitative transition models in metric-free SLAM.
- **Freksa (1992):** *Qualitative Spatial Reasoning using Orientation and Distance*. Defines qualitative orientation calculus and reference frame transformations under observer translation and rotation.
- **Thrun, Burgard, Fox (2005):** *Probabilistic Robotics* (Chapter 8: Action-Conditioned Discrete Markov State Transitions). Specifies discrete state transition equations $P(s_t \mid a_{t-1}, s_{t-1})$ conditioned on action $a_{t-1}$.

---

## 3. Decision & Architecture

```mermaid
flowchart TD
    Cmd["MovementCommand (Continuous)"] --> ActionModel["QualitativeActionModel (Discretizer)"]
    ActionModel -->|executed_action| BayesPredict["TopologicalBayesFilter.predict(edges, action)"]
    ActionModel -->|executed_action| Validator["SpatialConsistencyValidator (Freksa 1992)"]
    
    RawVLM["VLM Perception"] --> TempFilter["SemanticTemporalFilter (Working Memory)"]
    TempFilter -->|filtered_vlm| Validator
    Validator -->|kappa factor| BayesUpdate["TopologicalBayesFilter.update(gated likelihood)"]
    
    BayesUpdate -->|Belief Distribution| Tracker["GraphTracker (Consensus Signature & Action Edges)"]
```

### 3.1 Qualitative Action Model (`src/action_model.py`)
Continuous kinematics $u_t = (\mathbf{v}, \Delta \psi, \Delta \theta)$ are mapped into discrete symbolic actions $a_t \in \{\text{STAY}, \text{FORWARD}, \text{BACKWARD}, \text{TURN\_LEFT}, \text{TURN\_RIGHT}\}$:
```python
def discretize_command(cmd: MovementCommand, lin_threshold=0.1, ang_threshold=2.0, agent_state=None) -> str:
    # 1. Angular motion takes precedence
    if abs(cmd.yaw_delta) > ang_threshold:
        return Action.TURN_LEFT if cmd.yaw_delta < 0 else Action.TURN_RIGHT
    # 2. Linear motion along the agent's heading
    if norm(cmd.velocity) > lin_threshold:
        return Action.FORWARD if is_forward(cmd.velocity, agent_state) else Action.BACKWARD
    # 3. Default to resting state
    return Action.STAY
```

### 3.2 Action-Typed Topological Graph & Dynamic Consensus (`src/agent_state.py`)
1. **Action-Typed Directed Edges:** Transitions are stored as oriented, action-labeled tuples $(u, v, a)$. Backward-compatible queries `(u, v) in edges` are maintained through a custom `EdgeSet` container, ensuring seamless interoperability with legacy interfaces and Vis.js serialization.
2. **Dynamic Consensus Signature:** Rather than freezing the initial noisy VLM detection, each topological node accumulates co-visibility statistics across all visits:
   $$\text{Consensus}(s) = \left\{ o \in \mathcal{O} \;\middle|\; \frac{\text{hits}(o, s)}{\text{visits}(s)} \ge \theta_{\text{covis}} \right\} \cup \left\{ r \in \mathcal{R} \;\middle|\; \frac{\text{hits}(r, s)}{\text{visits}(s)} \ge \theta_{\text{covis}} \right\}$$
   Transient hallucinations and flickering artifacts are naturally purged once their frequency drops below $\theta_{\text{covis}} = 0.30$.

### 3.3 Action-Conditioned Discrete Bayesian Transitions (`src/topological_filter.py`)
The discrete prediction step $P(s_t \mid a_{t-1}, s_{t-1})$ is conditioned on $a_{t-1}$:
- **If $a_{t-1} = \text{STAY}$:** Quasi-total probability remains at the current node ($\text{stay\_prob} = 0.95$). No diffusion occurs to neighboring nodes.
- **If $a_{t-1} \ne \text{STAY}$:**
  - Outgoing edges matching $a_{t-1}$ receive the aligned fraction ($\alpha = 0.80$) of the transition mass $\text{move\_prob} \cdot P(s_{t-1})$.
  - Non-matching outgoing edges receive residual diffusion ($0.20 / |\text{other\_neighbors}|$).
  - If no congruent edges exist in the direction of $a_{t-1}$, the probability mass naturally diverts into the $\text{NEW\_NODE}$ discovery hypothesis.

### 3.4 Egocentric Spatial Consistency Gating (`src/spatial_consistency.py`)
Following Freksa's (1992) egocentric orientation calculus:
1. **Rotation Rules:**
   - Under `TURN_RIGHT`, objects in the field of view undergo an apparent leftward visual drift. Transitions such as $(A, \text{front}, B) \to (A, \text{left}, B)$ are physically consistent, whereas jumping to $\text{right}$ is an acute kinematic contradiction.
   - Under `TURN_LEFT`, objects undergo apparent rightward drift; jumping to $\text{left}$ is flagged as inconsistent.
2. **Stationary & Linear Rules:**
   - Under `STAY`, relative horizontal (`left` $\leftrightarrow$ `right`) and depth (`front` $\leftrightarrow$ `back`) relations between static landmarks cannot invert spontaneously.
   - Under `FORWARD`/`BACKWARD`, sudden lateral inversions (`left` $\leftrightarrow$ `right`) without rotation indicate perceptual corruption.
3. **Likelihood Gating Factor:**
   Given $k$ detected inconsistencies, a penalty factor $\kappa(k) = \max(\kappa_{\min}, 1.0 - \lambda \cdot k)$ gates the emission likelihood:
   $$P(z_t \mid s) = \kappa \cdot \text{Jaccard}(z_t, S(s))$$
   This prevents the filter from affirming hallucinated transitions or collapsing belief into incorrect nodes.

---

## 4. Consequences

### Positive
- **Kinematic Grounding:** The discrete filter is no longer decoupled from motor commands; belief flows selectively along edges corresponding to the executed action.
- **Robustness to Perceptual Hallucinations:** Inconsistency gating suppresses spurious transitions when VLM predicates invert contrary to ego-motion.
- **Progressive Map Refinement:** Dynamic consensus signatures filter out transient noise from node definitions over time.
- **Strict Metric-Free Purity:** All operations rely exclusively on symbolic actions, discrete graph topologies, and qualitative relational calculus.

### Negative / Trade-Offs
- **Sensitivity to Misclassified Actions:** If a control command is borderline between turn and translation, an edge may be labeled with a slightly mismatched action tag until confirmed by repeated visits.
