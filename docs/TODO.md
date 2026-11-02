# TODO / Next Steps - Pure Topological Semantic SLAM

## 1. Phase 1: Architectural Cleanup & Pure Topological Foundation (Completed)
- [x] **Ripristino e Bonifica `main.py`:** Rimosso il blocco di codice bozza spurio da `SimulationCoordinator.__init__`, ripristinato il corretto ciclo `tick()` con percezione VLM, filtro bayesiano discreto e tracking del grafo.
- [x] **Adattamento Test Suite Storica:** Aggiornate le chiamate a `tracker.update_state(prob_distribution, current_observation)` e i controlli su `tracker.node_states` in `test_agent_state.py`, `test_edge_cases.py` e `test_spatial_reasoner.py` (27/27 test storici passanti).
- [x] **Test Suite per `TopologicalBayesFilter`:** Creato `tests/test_topological_filter.py` con test esaustivi per inizializzazione (`NEW_NODE: 1.0`), predizione (diffusione di probabilità e conservazione $\sum P = 1.0$), emissione/update (Jaccard similarity su nodi e osservazioni semantiche) e sincronizzazione dinamica (travaso di probabilità da `NEW_NODE` al nuovo ID nodo).
- [x] **Deprecazione Filtri Metrico-Cartesiani:** Deprecati i filtri metrici (EMA, WLS, KF, EKF) in `config/config_filters.yaml` e introdotta la configurazione attiva per `topological_bayes_filter`.
- [x] **Zero Misure Metriche per l'Agente:** Confermato il vincolo architetturale: l'agente non stima coordinate cartesiane (X, Y, Z, yaw) globali né usa Jacobiane metriche; lo stato dell'agente è unicamente una distribuzione di credenza discreta sui nodi del Semantic Scene Graph.

## 2. Phase 2: Object Permanence & Denoising VLM (Current Focus)
- [ ] **Implementazione `SemanticTemporalFilter`:** Creare un filtro temporale per ovviare al flickering e ai dropout stocastici del VLM (False Negatives), introducendo un buffer a finestra temporale / persistenza su $N$ frame per stabilizzare gli oggetti rilevati.
- [ ] **Stabilizzazione Relazioni Spaziali:** Gestire l'isteresi sulle relazioni spaziali qualitative (`left`, `right`, `near`, `on-top`) per evitare oscillazioni rapide dei nodi topologici dovute a fluttuazioni di confidenza.
- [ ] **Benchmarking VLM vs Ground Truth Visiva:** Fondere `GroundTruthSpatialReasoner` con il frustum visivo reale di Panda3D come oracolo di validazione nei log di telemetria, per calcolare precisione, richiamo e latenza di divergenza del grafo semantico.

## 3. Phase 3: Esplorazione Topologica & Ragionamento Spaziale Avanzato
- [ ] **Active Topological Exploration:** Sostituire il controller di navigazione manuale/casuale con una politica che massimizza il guadagno informativo semantico (riduzione dell'entropia di Shannon della distribuzione di credenza bayesiana).
- [ ] **Inference Engine Relazionale:** Motore di inferenza per relazioni implicite e proprietà qualitative (transitività, riflessività, permanenza di oggetti fuori dal campo visivo).
