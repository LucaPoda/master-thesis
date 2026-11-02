# Architectural Decision Record (ADR) 006: Working Memory via SemanticTemporalFilter & Object Permanence

## 1. Context and Motivation
With the transition to **Pure Topological & Metric-Free Semantic SLAM** (ADR 005), the agent's internal state relies entirely on discrete probability distributions over nodes whose semantic signatures are defined by visible objects and qualitative spatial predicates (`SemanticState`).

However, realistic Vision-Language Models (VLMs), simulated here via `VLMPerceptionSystem`, suffer from severe high-frequency stochastic noise:
1. **Object Dropouts (False Negatives):** Objects spontaneously vanish from frame to frame (`object_drop_prob = 0.10`).
2. **Predicate Flickering:** Spatial relations drop intermittently (`relation_drop_prob = 0.15`).
3. **Semantic Swaps:** Egocentric relations occasionally flip due to perceptual ambiguity or bounding box jitter (`relation_swap_prob = 0.05`, e.g., `left` $\leftrightarrow$ `right`).

Without a temporal memory layer, this frame-rate flickering causes the Jaccard similarity metric in `TopologicalBayesFilter` to collapse, artificially splitting single physical rooms into dozens of spurious topological nodes and preventing robust loop closures.

---

## 2. Decision
We introduce `SemanticTemporalFilter` (`src/temporal_filter.py`) as the agent's **Semantic Working Memory** (Short-Term Memory). It is positioned between `VLMPerceptionSystem` and `TopologicalBayesFilter`.

```mermaid
flowchart LR
    A["VLMPerceptionSystem (Noisy Raw)"] --> B["SemanticTemporalFilter (Working Memory)"]
    B --> C["TopologicalBayesFilter (Discrete Belief)"]
    C --> D["GraphTracker (Scene Graph)"]
```

### 2.1 Track Management with Hysteresis (Object Permanence)
Inspired by multi-object tracking architectures (Wojke et al., *DeepSORT*), each detected object `obj_id` is tracked via a discrete state machine:

```mermaid
stateDiagram-v2
    [*] --> Tentative: First detection (hits=1)
    Tentative --> Confirmed: hits >= confirmation_threshold
    Tentative --> Deleted: missed (misses > 0)
    Confirmed --> Coasting: missed (misses <= persistence_frames)
    Coasting --> Confirmed: detected again (misses=0)
    Coasting --> Deleted: misses > persistence_frames
    Deleted --> [*]
```

- **Tentative (Anti-Hallucination):** An object is not emitted until detected for $\ge \text{confirmation\_threshold}$ consecutive frames (default: 2). Instantaneous VLM false positives are dropped immediately.
- **Confirmed:** The object is confirmed as active and emitted into the filtered state.
- **Coasting (Object Permanence):** If an object temporarily drops out of the VLM output, its `misses` counter increments. If $\text{misses} \le \text{persistence\_frames}$ (default: 5), the object is maintained in `filtered_state.visible_objects`.
- **Deleted (Expiration):** If $\text{misses} > \text{persistence\_frames}$, the track expires and is purged from working memory along with its associated relation buffers.

### 2.2 Relational Consensus (Majority Voting across Sliding Window)
To filter out relation flickering and stochastic relation swaps without losing true topological transitions:
1. **Domain Categorization:** Qualitative relations are partitioned into orthogonal geometric domains:
   - **Horizontal:** `{"left", "right"}`
   - **Depth:** `{"front", "back"}`
   - **Vertical:** `{"on-top", "under", "over", "on-bottom"}`
   - **Proximity:** `{"near"}`
   - **Custom:** Fallback domain for arbitrary symbolic predicates.
2. **Sliding Window:** For each active pair $(A, B)$ and domain, a circular FIFO queue of size `relation_window_size` (default: 5) records instantaneous detections.
3. **Majority Voting:** The relation with the plurality of votes in the window is selected, provided its count meets or exceeds the disappearance count (`None`). Ties are broken by the most recent observation.
4. **Active Pair Constraint:** Relations are emitted if and only if both subject and target are currently confirmed/active objects.

---

## 3. Configuration
The parameters are exposed in `config/config_filters.yaml`:
```yaml
semantic_temporal_filter:
  persistence_frames: 5       # Max coasting grace frames before considering object vanished
  confirmation_threshold: 2   # Consecutive frames required to confirm an object (anti-hallucination)
  relation_window_size: 5     # Sliding window size for majority voting on relations
```

---

## 4. Consequences

### Positive
- **Drastic Reduction in Node Splitting:** Node creation in `GraphTracker` is driven by stable, denoised semantic signatures rather than frame-rate noise.
- **Zero Metric Contamination:** The working memory operates strictly on symbolic object identifiers (`str`) and qualitative predicates (`SpatialRelation`).
- **Telemetry Benchmarking:** Telemetry logs now preserve `gt_semantic` (geometric frustum oracle), `raw_vlm` (noisy perception), and `filtered_vlm` (stabilized state) for rigorous offline quantitative comparison.

### Negative / Trade-Offs
- **Detection Latency:** A delay of $\text{confirmation\_threshold} - 1$ frames is introduced before newly visible objects are recognized by the agent.
- **Exit Latency:** Coasting causes an object to linger for $\text{persistence\_frames}$ after the agent has genuinely navigated away from it.
