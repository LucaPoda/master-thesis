# TODO / Next Steps - Pure Topological Semantic SLAM

## 1. Phase 1: Architectural Cleanup & Pure Topological Foundation (Completed)
- [x] **Ripristino e Bonifica `main.py`:** Rimosso il blocco di codice bozza spurio da `SimulationCoordinator.__init__`, ripristinato il corretto ciclo `tick()` con percezione VLM, filtro bayesiano discreto e tracking del grafo.
- [x] **Adattamento Test Suite Storica:** Aggiornate le chiamate a `tracker.update_state(prob_distribution, current_observation)` e i controlli su `tracker.node_states` in `test_agent_state.py`, `test_edge_cases.py` e `test_spatial_reasoner.py` (27/27 test storici passanti).
- [x] **Test Suite per `TopologicalBayesFilter`:** Creato `tests/test_topological_filter.py` con test esaustivi per inizializzazione (`NEW_NODE: 1.0`), predizione (diffusione di probabilità e conservazione $\sum P = 1.0$), emissione/update (Jaccard similarity su nodi e osservazioni semantiche) e sincronizzazione dinamica (travaso di probabilità da `NEW_NODE` al nuovo ID nodo).
- [x] **Deprecazione Filtri Metrico-Cartesiani:** Deprecati i filtri metrici (EMA, WLS, KF, EKF) in `config/config_filters.yaml` e introdotta la configurazione attiva per `topological_bayes_filter`.
- [x] **Zero Misure Metriche per l'Agente:** Confermato il vincolo architetturale: l'agente non stima coordinate cartesiane (X, Y, Z, yaw) globali né usa Jacobiane metriche; lo stato dell'agente è unicamente una distribuzione di credenza discreta sui nodi del Semantic Scene Graph.

## 2. Phase 2: Object Permanence & Denoising VLM (Completed)
- [x] **Implementazione `SemanticTemporalFilter`:** Creato `src/temporal_filter.py` con macchina a stati finiti ad isteresi ispirata a DeepSORT (*Tentative*, *Confirmed*, *Coasting*, *Deleted*), garantendo tolleranza alle omissioni stocastiche del VLM (`object_drop_prob`) e resistenza alle allucinazioni istantanee.
- [x] **Stabilizzazione e Consensus Relazionale:** Implementato buffer FIFO circolare (`relation_window_size`) con voto a maggioranza per dominio qualitativo (orizzontale, profondità, verticale, prossimità) per sopprimere scambi spuri (`relation_swap_prob`) e flickering di predicati.
- [x] **Integrazione nella Pipeline `SimulationCoordinator`:** Inserito `SemanticTemporalFilter` tra la scansione raw del VLM e il `TopologicalBayesFilter`. Il rendering grafico visualizza ora gli oggetti stabili.
- [x] **Benchmarking VLM vs Ground Truth Visiva:** Estratto oracolo visivo dal frustum di Panda3D (`get_frustum_objects`) per calcolare `gt_semantic` e serializzare in `telemetry.jsonl` la tripla di confronto: `gt_semantic`, `raw_vlm`, `filtered_vlm`.
- [x] **Suite di Test Esaustiva per `SemanticTemporalFilter`:** Creato `tests/test_temporal_filter.py` (10 test passanti: tolleranza ai drop, decadimento coasting, anti-allucinazione, consensus relazionale e test di integrazione headless).

## 3. Phase 3: Esplorazione Topologica & Ragionamento Spaziale Avanzato (Next Steps)
- [ ] **Active Topological Exploration:** Sostituire il controller di navigazione manuale/casuale con una politica che massimizza il guadagno informativo semantico (riduzione dell'entropia di Shannon della distribuzione di credenza bayesiana).
- [ ] **Inference Engine Relazionale:** Motore di inferenza per relazioni implicite e proprietà qualitative (transitività, riflessività, permanenza di oggetti fuori dal campo visivo).
- [ ] **Valutazione Quantitativa Denoising:** Notebook di analisi statistica su divergenza Jaccard tra `gt_semantic` e `raw_vlm` vs `filtered_vlm`.
