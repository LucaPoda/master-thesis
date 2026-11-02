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

## 3. Phase 3: Modello di Azione Qualitativo, Risoluzione delle Incongruenze e Consolidamento Topologico (Completed)
- [x] **Discretizzazione dell'Azione (`QualitativeActionModel`):** Creato `src/action_model.py` per mappare comandi continui `MovementCommand` in azioni simboliche discrete (`STAY`, `FORWARD`, `BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`) secondo soglie cinematiche e convenzioni di heading egocentrico.
- [x] **Archi Tipizzati per Azione in `GraphTracker`:** Archi orientati registrati come `(from_node, to_node, action)` con contenitore retrocompatibile `EdgeSet` e serializzazione Vis.js (`{"from": u, "to": v, "action": act}`).
- [x] **Firma Semantica Dinamica del Nodo (Consensus Signature):** Implementato accumulatore di evidenze (conteggio di co-visibilità di oggetti e relazioni sul totale delle visite, soglia 30%) in `GraphTracker.get_consensus_state(node_id)` per consolidare nel tempo la firma semantica dei nodi e spurgare allucinazioni passeggere.
- [x] **Transizioni di Moto Condizionate dall'Azione nel `TopologicalBayesFilter`:** Esteso `predict(edges_with_actions, executed_action)` (Mor & Indelman 2023, Thrun et al. 2005) convogliando l'80% della probabilità di transizione lungo gli archi congruenti con l'azione, diffusione residuale del 20% su altri archi, e flusso verso `NEW_NODE` in assenza di archi congruenti. Per l'azione `STAY`, permanenza al 95% sul nodo corrente senza dispersione sui vicini.
- [x] **Risoluzione Incongruenze Egocentriche (`SpatialConsistencyValidator`):** Implementato modulo qualitativo basato sull'algebra di Freksa (1992) in `src/spatial_consistency.py` con regole di trasformazione (drift ottico coerente sotto rotazione, divieto di inversione relazionale sotto `STAY` o traslazione pura) e penalizzazione $\kappa \in (0, 1.0]$ sull'emission likelihood in `update()`.
- [x] **Integrazione Completa Pipeline & Telemetria:** Integrato `executed_action` in `main.py` (passato a `predict`, `update` e `tracker.update_state`), registrato in `telemetry.jsonl`.
- [x] **Notebook di Valutazione Quantitativa (`notebooks/evaluation.ipynb`):** Aggiunta sezione per calcolo di Flickering Reduction (+37.5%), Permanence Recall (99.5%) ed evoluzione temporale dell'Entropia di Shannon della credenza bayesiana.
- [x] **Documentazione ADR 007:** Redatto `docs/03_decisions/007_qualitative_action_model_and_consistency_gating.md`.

## 4. Phase 4: Esplorazione Attiva e Navigazione Guidata dall'Entropia (Next Steps)
- [ ] **Active Topological Exploration:** Sostituire il controller a traiettoria fissa con una politica che seleziona l'azione qualitativa che massimizza il guadagno informativo (massima riduzione attesa dell'entropia di Shannon della credenza).
- [ ] **Relational Inference Engine:** Motore deduttivo per proprietà e relazioni implicite (transitività, simmetria, mantenimento di relazioni tra landmark non simultaneamente visibili).
