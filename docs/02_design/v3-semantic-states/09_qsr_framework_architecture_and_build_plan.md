# Blueprint Architetturale del Framework `semantic_states` e Piano di Sviluppo a 8 Fasi

> **Stato:** Blueprint pre-implementazione (nessun codice applicativo modificato).  
> **Branch di lavoro:** `feat/v3-qsr-active-exploration` (partita dal commit di freeze `0736fc5` su `feat/v3-semantic-states`; `v2` congelata su `study/non-deterministic-demo`).  
> **Documenti e codice di riferimento:**
> - [`07_qsr_geometric_foundations_and_hypothesis.md`](07_qsr_geometric_foundations_and_hypothesis.md) — Tappe 1–4 complete ($H_{\text{QSR}}$, architettura a due livelli, `V1–V5`, Teoremi 2.1–2.3, tassonomia a 5 classi, $U(e)$, QCN + SMC in $\mathcal{C}_n$, BALD, pseudocodice Fase 4, protocollo `A0–A3`).
> - [`../../04_thesis_report/qsr_active_exploration_report/main.tex`](../../04_thesis_report/qsr_active_exploration_report/main.tex) e `sections/01..08_*.tex` — Struttura del report scientifico che la Web UI rispecchia 1-a-1.
> - [`02_perception_and_vlm_strategy.md`](02_perception_and_vlm_strategy.md) — Strategia percettiva `YOLOE`/VLM e Sezione 5 (*stereo temporale / motion parallax*).
> - [`03_software_architecture_and_roadmap.md`](03_software_architecture_and_roadmap.md) — Principi esagonali, portabilità ROS 2 e roadmap incrementale.
> - Codice ispezionato: `src/v3/{ports,types,cli,graph,image_controller,filtering,sensors/oracle,sensors/noisy,adapters/sim2d_env,adapters/panda3d_env,web/server,web/protocol}.py`.

---

## 1. Visione Architetturale, Layering e Contratto di Isolamento AST

### 1.1 Consolidamento in-place in un solo package (`src/semantic_states/`)

Poiché `v2` e `v3.1` sono già congelate sulle rispettive branch Git, questo blueprint consolida il codebase in-place in un unico package pulito, modulare e *version-agnostic*: **`src/semantic_states/`**.  
L'architettura segue il pattern **Ports & Adapters (esagonale)** con separazione rigorosa tra:
- **tipi, porte e runtime condiviso** (`core/`);
- **matematica pura e stateless** (`math/`);
- **algoritmi metric-free** (`qsr/`, `planning/`, `exploration/`, `control/egocentric.py`, pipeline filtri `perception/`);
- **controllo analitico legacy/confronto** (`control/{funnel,clf_cbf}.py`);
- **adattatori esterni** (`adapters/{sim2d,panda3d_env,ros2_bridge}.py`);
- **valutazione, GT esatto, replay e benchmark** (`evaluation/`);
- **interfacce sottili** (`cli/` e `web/`).

```mermaid
flowchart TD
    subgraph UI["Interfacce (CLI & Web UI ES Modules)"]
        CLI["cli/app.py"]
        WEB["web/server.py + 7 Tab JS"]
    end

    subgraph RT["Orchestrazione Runtime (core/)"]
        BUS["core/command_bus.py"]
        RUN["core/runtime.py"]
        SNAP["core/snapshot.py"]
        GRAPH["core/graph.py (StateGraph 5 classi)"]
        PORTS["core/ports.py (Protocol)"]
        TYPES["core/types.py (immutabili)"]
    end

    subgraph ALGO["Strato Algoritmico Metric-Free"]
        QSR["qsr/ (QCN V1-V5, SMC C_n, 5 classi, Salienza, Backbone)"]
        PLAN["planning/ (Dijkstra, LazyNavigator)"]
        EXPL["exploration/ (IG/BALD, FastTour, ActiveQSR, Baselines)"]
        EGO["control/egocentric.py (zero centroidi)"]
        FILT["perception/ (Sanitizer, Temporal, Bayes, MotionParallax)"]
    end

    subgraph MATH["Matematica Pura Stateless"]
        MP["math/ (se2, cone, barriers, combinatorics)"]
    end

    subgraph CTRL["Controllo Analitico (LocalGeometryProvider)"]
        AN["control/funnel.py & control/clf_cbf.py"]
    end

    subgraph ADAPT["Adattatori Esterni (adapters/)"]
        S2D["Sim2DBackend"]
        P3D["Panda3DBackend (occ3d=False/True)"]
        ROS["ROS2Backend (stub lazy rclpy / Mock)"]
        ORC["perception/oracle.py & noisy.py"]
    end

    subgraph EVAL["Valutazione & Replay (evaluation/)"]
        EV["exact_gt, gt_grid, metrics, benchmarks, replay"]
    end

    CLI --> BUS
    WEB --> BUS
    BUS --> RUN
    RUN --> SNAP
    SNAP --> WEB
    RUN --> GRAPH
    RUN --> QSR
    RUN --> PLAN
    RUN --> EXPL
    RUN --> EGO
    RUN --> FILT
    RUN --> PORTS
    QSR --> GRAPH
    QSR --> MP
    PLAN --> GRAPH
    EXPL --> QSR
    EXPL --> PLAN
    EGO --> MP
    AN --> MP
    AN --> PORTS
    MP --> TYPES
    ADAPT -. implementa .-> PORTS
    ORC -. implementa .-> PORTS
    RUN --> EV
    EV --> ADAPT
```

### 1.2 Le 5 Regole di Isolamento AST Non Negoziabili (`tests/test_architecture_isolation.py`)

Un test statico basato sul modulo `ast` di Python viene eseguito a ogni fase in `pytest` per impedire regressioni strutturali:

1. **Purezza matematica (`math/`):** i file in `src/semantic_states/math/*.py` possono importare **esclusivamente** stdlib numerica/tipologica (`math`, `itertools`, `functools`, `typing`, `dataclasses`), `numpy`, `scipy` e `semantic_states.core.types`. Vietati import da `graph`, `ports`, `qsr`, `perception`, `control`, `planning`, `exploration`, `adapters`, `web`, `evaluation`, `config`, `runtime`.
2. **Isolamento *metric-free*:** `qsr/`, `planning/`, `exploration/`, `control/egocentric.py` e i moduli non-oracolo di `perception/` (`sanitizer.py`, `temporal_filter.py`, `bayesian_resolver.py`, `odometry.py`, `range_sensor.py`, `motion_parallax.py`) **non possono mai**:
   - importare `OracleGeometryProvider`, `adapters/`, `perception/oracle.py`, `panda3d`, `rclpy`, `rospy`, `fastapi`, `uvicorn`;
   - contenere chiamate AST `env.get_pose()` o `backend.get_gt_pose()`.
3. **Confinamento delle particelle in $\mathcal{C}_n$:** le forme astratte `ShapeParticle` ($p_1 = (0,0), p_2 = (1,0)$, invarianti sotto $\mathrm{Sim}^+(2)$) in `qsr/shape_committee.py` **non escono mai da `qsr/` come coordinate mondo**. L'AST vieta a `control/`, `planning/`, `core/graph.py` e `exploration/fast_tour.py` di importare `shape_committee`. La facciata `QSRInferenceEngine.update()` restituisce soltanto un `InferenceResult` qualitativo (etichette a 5 classi, $p_t(z)$, $w_{\text{L2}}$, entropia, $N_{\text{eff}}$ e anteprima normalizzata opzionale in $\mathcal{C}_n$ destinata alla sola diagnostica visuale del Tab 5).
4. **Zero centroidi persistenti e separazione LiDAR:** le classi `LocalLandmarkEstimator` ed `EstimatedGeometryProvider` restano bandite permanentemente da tutto il repository. `perception/motion_parallax.py` deve scartare ogni stima effimera di distanza $\hat{\rho}_i$ subito dopo aver emesso la relazione $\tau_{ab}$ (nessuno stato persistente di posizione landmark). I moduli `exploration/` e `planning/` non possono mai chiamare `range_sensor.scan()` (il sensore range è confinato alla sola barriera CBF anti-collisione in `control/`).
5. **Zero dipendenze simulatore/ROS nel core:** `panda3d`, `rclpy` e `rospy` sono confinati esclusivamente dentro `adapters/`. Inoltre `rclpy` viene importato in modo *lazy* dentro i metodi di `ROS2Backend` (mai a livello di modulo), così l'import di `semantic_states.adapters.ros2_bridge` funziona in ambienti privi di ROS 2 (macOS M2, CI).

### 1.3 Ordine di Priorità Percezione e Simulazione

1. **Priorità 1 — Validazione completa in simulazione (`Sim2D` & `Panda3D`):** validare `QSRInferenceEngine`, `ActiveQSRProbeExplorer`, `LazyOnDemandNavigator`, salienza stratificata, minimal navigable backbone e tutti i 7 Tab Web usando:
   - `OracleQualitativeSensor` (`occlusion_3d=False` e `occlusion_3d=True` in Panda3D);
   - `NoisyQualitativeSensor` (flip asimmetrici $\epsilon_L \ll \epsilon_F$, bias sistematico correlato di profondità, dropout ai bordi FOV, latenza sample-and-hold);
   - simulazione *motion parallax* effimera (`perception/motion_parallax.py`).
2. **Priorità 2 — Integrazione percezione reale e ROS 2 (post-Fase 7):** agganciare `YOLOE-11s` + `Depth-Anything-V2-Small` / VLM compatto (`Qwen3-VL-2B` / `FastVLM-1.5B`) dietro `QualitativeSensor`/`EgocentricVisualSensor` e attivare il nodo reale `ROS2Backend` (Gazebo Harmonic / rover LIMO) **senza modificare una singola riga** di `core/`, `math/`, `qsr/`, `control/`, `planning/`, `exploration/`, `cli/` o `web/`.

---

## 2. Albero Completo dei File (`src/semantic_states/`, `tests/`, `config/`, `scripts/`)

### 2.1 Package `src/semantic_states/`

```text
src/semantic_states/
├── __init__.py                         # Esporta metadati di package e versioni dei protocolli.
│
├── core/
│   ├── __init__.py                     # Re-export compatto dei tipi e protocolli fondamentali.
│   ├── types.py                        # Dataclass/NamedTuple/Enum immutabili: Pose2D, VelocityCmd, ConeSensorConfig, Relation, View, Wall, StateClass, ObservationEvent, SweepCluster, SalienceConfig, Level2Feasibility, ImageDetection, VisualObservation, RangeScan, EdgeVisualSignature, NavResult, ExplorationReport.
│   ├── ports.py                        # Contratti typing.Protocol (@runtime_checkable) per backend, sensori, QSR, probing, navigazione e bus comandi.
│   ├── config.py                       # Loader tipizzato dei YAML in config/ (sensor, controllers, qsr, noise, odometry, scenarios, benchmarks, web).
│   ├── graph.py                        # StateGraph O(1) con NodeID disaccoppiato da View, annotato con 5 classi (CONF/CERT/HYP/IMP/BLK), p_exist, w_L2 e EdgeInfo.
│   ├── walls.py                        # Deduzione puramente simbolica dei muri attraversati da z0 Δ z1 e verifica non distruttiva R1–R3 / E2.
│   ├── command_bus.py                  # Implementazione thread-safe/async di CommandBus (coda comandi, ack immediato, risultato, cancellazione E-Stop).
│   ├── snapshot.py                     # Strutture StateSnapshot e StateDelta serializzabili JSON per WebSocket, Replay e futuro bridge ROS 2.
│   ├── scenarios.py                    # Preset e generatore procedurale 2D (n=2..10, acuto/ottuso/equilatero, convesso/punto interno/quasi cocircolare).
│   └── runtime.py                      # Orchestratore DI che collega RobotBackend, CommandBus, StateGraph, QSRInferenceEngine, Navigator, Explorer e ReplayRecorder.
│
├── math/                               # 100% PURO E STATELESS (solo stdlib, numpy, scipy, core.types)
│   ├── __init__.py                     # Re-export delle primitive matematiche pure.
│   ├── se2.py                          # Trasformazioni REP-103, wrap_angle, metrica Riemanniana su SE(2), prodotto vettore 2D e distanze al quadrato.
│   ├── cone.py                         # Appartenenza al cono troncato, distanze firmate g_max/g_min/g_+/g_-, proiezione bearing->u_x e archi analitici fibra S^1.
│   ├── barriers.py                     # Esclusione shiftata soft-max e_j, potenziale soft-min saturato Phi_beta, gradienti analitici, Open-the-Gate Phi_{u->v} e SDF ostacoli/pareti.
│   └── combinatorics.py                # Chirotopi chi, rette A_L, bisettrici/circocentri A_F, overlay A_LF, formule esatte F_L/F_F/F_LF, clipping poligoni, raggio inscritto Chebyshev r_in (Nyquist), order type n=4 e test in-circle di Delaunay.
│
├── qsr/                                # Motore QSR metric-free (particelle C_n confinate qui)
│   ├── __init__.py                     # Re-export pubblico della facciata e dei tipi QSR.
│   ├── sweep_lifting.py                # Raggruppa stati collegati da soli archi R1 in SweepCluster (firme parziali omega_r) e adiacenze traslazionali.
│   ├── constraints.py                  # Valutatori dei vincoli V1–V5 e verifiche esatte dei Teoremi 2.1, 2.2, 2.3 e Corollario 2.1 sulle terne.
│   ├── exact_n3.py                     # Catalogo esatto delle 24 classi generiche H_0^(3) = 2x6x2 (scaleni non rettangoli) + gestione/fallback per caso degenere equilatero (18 celle base, 28 stati).
│   ├── qcn.py                          # Motore A: propagazione vincoli locali QCN V1–V5 in O(n^4) su terne e quadruple (zero falsi negativi, ignora blocked).
│   ├── shape_committee.py              # Motore B: comitato SMC/QBC di M forme astratte P^(m) in C_n = R^(2n-4) (p1=(0,0), p2=(1,0)), likelihood asimmetrica eps_L << eps_F, resampling sistematico su N_eff + jitter MCMC guidato da V1–V5.
│   ├── classifier.py                   # Tassonomia a 5 classi (CONF/CERT/HYP/IMP/BLK) e filtro Livello 2 (d_min, r_min, r_max, r_Nyquist, blocked).
│   ├── salience.py                     # Salienza dinamica stratificata a 3 livelli senza tagli Top-K (Liv.0 presenza V, Liv.1 left_of, Liv.2 in_front_of).
│   ├── backbone.py                     # Euristica Connected Dominating Set + potatura progressiva per soglia Nyquist lambda e salienza (breakdown curve).
│   └── engine.py                       # Facciata TwoEngineQSRInference che implementa il protocollo QSRInferenceEngine unificando exact_n3 / QCN / SMC / classifier.
│
├── perception/
│   ├── __init__.py                     # Re-export sensori, filtri e stimatori locali.
│   ├── oracle.py                       # OracleQualitativeSensor esatto con occlusion_3d=False/True (test Kay-Kajiya ray-AABB 3D).
│   ├── noisy.py                        # NoisyQualitativeSensor: flip asimmetrici eps_L << eps_F wall-distance-aware, bias persistente correlato di profondità, dropout FOV, allucinazioni e latenza sample-and-hold.
│   ├── motion_parallax.py              # Stereo temporale effimero su baseline locale 20–40 cm / 0.5–1.5 s: parallasse bearing compensata per Delta_theta -> segno tau_ab e scarto immediato di rho_hat.
│   ├── sanitizer.py                    # QSRSanitizer (rimozione self-loop, conflitti antipodali, cicli) e TransitiveClosure locale su view.visible.
│   ├── temporal_filter.py              # Isteresi a 4 stati (Schmitt trigger), consensus window sulle relazioni, gating R1–R3 e wrapper FilteredQualitativeSensor.
│   ├── bayesian_resolver.py            # StateResolver pluggable: ExactViewResolver, AliasingAwareResolver e BayesianStateResolver (temperamento cinematico).
│   ├── odometry.py                     # LocalOdometry ed ExternalOdometry nel frame locale REP-103 odom (zero env.get_pose()).
│   └── range_sensor.py                 # Raycasting 2D body-frame, ExternalRangeSensor e helper di clearance/sicurezza per barriere LiDAR CBF.
│
├── control/
│   ├── __init__.py                     # Re-export dei controllori intra-cella.
│   ├── funnel.py                       # FaceTargetedFunnel bifase analitico (Phase 1 Centre + Phase 2 Open the Gate).
│   ├── clf_cbf.py                      # CLFCBFCellController (QP SLSQP olonomo e differential-drive con CBF dure su ostacoli e pareti).
│   └── egocentric.py                   # EgocentricImageController: Jacobiani esatti in image space, QP duale Hildreth, compute_wall_push e zero centroidi persistenti.
│
├── planning/
│   ├── __init__.py                     # Re-export pianificatore e navigatore.
│   ├── dijkstra.py                     # DijkstraPlanner su StateGraph (pesi 1 rot / 3 trans, maschera CONF U CERT \ BLK, penalità rho_cert e rho_fail).
│   └── lazy_navigator.py               # LazyOnDemandNavigator (Procedura 4): conferma CERT on-demand, marca BLK al Livello 2 o aggiorna Livello 1 + ripianifica su transizioni inattese.
│
├── exploration/
│   ├── __init__.py                     # Re-export strategie di esplorazione e selezione sonde.
│   ├── information.py                  # Shannon IG, Expected Version Space Shrinkage, EMC navigazionale, EIG_BALD e utilità U(e) = w_L2(e) * EIG / Cost.
│   ├── fast_tour.py                    # FastInitialTour (Procedura 1): arco perimetrale iniziale con Sweep 360° su ogni nuovo cluster relazionale.
│   ├── active_qsr.py                   # ActiveQSRProbeExplorer (Procedura 3) e BALDProbeSelector (con lookahead mini-TSP opzionale sulle top 3–4 sonde).
│   └── baselines.py                    # Utility metric-free condivise + baseline EgocentricFrontierExplorer, TopometricNBVExplorer, LandmarkOrbitExplorer e SweepAndProbe.
│
├── adapters/
│   ├── __init__.py                     # Re-export dei backend e factory di selezione.
│   ├── _panda3d_runtime.py             # Internalizzazione pulita di WorldState, GraphicEngine e MovementCommand (rimuove la dipendenza da legacy src/*.py).
│   ├── sim2d.py                        # Sim2DBackend (RobotBackend + OracleGeometryProvider) e Sim2DRangeSensor.
│   ├── panda3d_env.py                  # Panda3DBackend (conversioni REP-103 <-> Panda3D, occlusion_3d=False/True) e Panda3DRangeSensor.
│   └── ros2_bridge.py                  # ROS2TopicContract, MockROS2Backend (CI/Web) e stub lazy-rclpy ROS2Backend (/cmd_vel, /odom, /scan, /camera/image_raw, /semantic_states/*).
│
├── evaluation/
│   ├── __init__.py                     # Re-export moduli di valutazione, replay e benchmark.
│   ├── exact_gt.py                     # Ground-Truth analitico esatto (arrangiamento planare + fibra S^1) con misure pesate area 2D e volume SE(2).
│   ├── gt_grid.py                      # Fallback su griglia SE(2) raggiungibile per scenari con occlusion_3d=True.
│   ├── oracle_baseline.py              # OracleUpperBoundExplorer isolato (usato solo nei benchmark per stimare il limite superiore metrico).
│   ├── metrics.py                      # Precision/Recall/F1, weighted SE(2) recall, False-Impossible Rate, curve H(H_t)/N_eff, Nav Success %, Detour Ratio ed errori muro.
│   ├── benchmarks.py                   # Runner Stadio 1 (esatto) e Stadio 2 (rumoroso), matrice di ablation A0–A3 e breakdown curve Nyquist/salienza.
│   ├── replay.py                       # ReplayRecorder e ReplayStore (manifest.json + events.jsonl.gz con graph_delta e checkpoint tour/probe/nav_k).
│   └── report_export.py                # Esportazione CSV, JSON e figure PNG/PDF ad alta risoluzione compatibili con la palette del report LaTeX.
│
├── cli/
│   ├── __init__.py                     # Esporta main() e build_parser().
│   ├── __main__.py                     # Consente l'esecuzione via `python -m semantic_states.cli`.
│   └── app.py                          # CLI unificata: inspect-cone, inspect-barriers, test-hop, qsr-geometry, qsr-infer, probe-eval, run, benchmark, ablation, breakdown-curve, runs, report, web.
│
└── web/
    ├── __init__.py                     # Esporta create_app().
    ├── server.py                       # App FastAPI + WebSocket hub + mount static ES Modules + lifecycle runtime.
    ├── protocol.py                     # Schema JSON versionato v4.0-ros-ready (snapshot, tick, graph_delta, qsr_update, reasoning, status, batch_progress, command).
    ├── session_manager.py              # Gestore thread-safe Live | Replay connesso a CommandBus (compatibile con Sim2D, Panda3D e Mock/Real ROS2).
    ├── lab_api.py                      # Endpoint REST stateless/sandbox per i laboratori interattivi dei Tab 1–5.
    ├── batch_api.py                    # Job manager asincrono per suite benchmark, ablation A0–A3 e breakdown curve (Tab 7).
    └── static/
        ├── index.html                  # Shell SPA a 7 tab progressivi con header comune e toggle tema/backend.
        ├── styles.css                  # Design system coerente con la palette accademica IDRA del report LaTeX.
        └── js/
            ├── main.js                 # Bootstrap ES Module, router tab, binding scorciatoie tastiera (teleop/E-Stop) e stato globale.
            ├── core/
            │   ├── palette.js          # Palette unificata (#1B365D, #007A87, #C8102E, #16803C, #D97706, #475569) e colori delle 5 classi QSR.
            │   ├── store.js            # Store reattivo condiviso cross-tab (parametri cono, landmark attivi, stato QSR, backend, run replay).
            │   ├── ws_client.js        # Client WebSocket con auto-reconnect, ack CommandBus e dispatch eventi verso i tab.
            │   ├── canvas_2d.js        # Renderer 2D condiviso (zoom/pan, drag landmark, cono sensore, robot REP-103, overlay muri/poligoni).
            │   ├── graph_renderer.js   # Renderer grafo semantico con colori CONF/CERT/HYP/IMP/BLK, frecce R1/R2/R3 e selezione nodi/archi.
            │   └── chart_utils.js      # Primitive SVG/Canvas leggere per curve |H_t|, H(H_t), BALD bars, ablation bars e breakdown curve.
            └── tabs/
                ├── tab1_se2_fiber.js       # Tab 1: Modello SE(2), cono troncato, slice a theta variabile e ruota fibra S^1.
                ├── tab2_walls_control.js   # Tab 2: Muri analitici, curve Phi_beta, campo vettoriale Centre/Gate e test singolo hop.
                ├── tab3_combinatorics.js   # Tab 3: Arrangiamenti A_L, A_F, A_LF, celle Nyquist sliver, n=4 order types e Delaunay flip.
                ├── tab4_inference.js       # Tab 4: Inferenza V1–V5, collasso H_t, 5 classi CONF/CERT/HYP/IMP/BLK e toggle Livello 1/2.
                ├── tab5_active_bald.js     # Tab 5: Ranking sonde U(e), particelle SMC in C_n, confronto BALD vs entropia grezza e controlli rumore.
                ├── tab6_simulator.js       # Tab 6: Simulatore end-to-end Live|Replay, selettore backend, teleop, Sweep, Fast Tour, Probe, Lazy Nav ed E-Stop.
                └── tab7_benchmarks.js      # Tab 7: Batch runner asincrono, ablation A0–A3, grafici comparativi e breakdown curve.
```

### 2.2 Packaging Root, `tests/`, `config/` e `scripts/`

```text
pyproject.toml                          # Packaging installabile (setuptools, package-dir={"": "src"}, script `semantic-states = "semantic_states.cli.app:main"`, `pip install -e .`).
pytest.ini                              # Configurazione pytest (`pythonpath = src`) coerente con CLI, Web e script.

tests/
├── test_architecture_isolation.py      # Verifica statica AST delle 5 regole di isolamento (math puro, metric-free, particelle C_n, zero centroidi, zero sim/ROS).
├── math/
│   ├── test_se2_cone_barriers.py       # Unit test su SE(2), cono troncato, archi fibra S^1, soft-min/soft-max e gradienti finiti vs analitici.
│   └── test_combinatorics.py           # Test esatti F_L/F_F/F_LF (n=2..6), chirotopi, 14 vs 12 ordini (n=4), Delaunay flip e raggio Nyquist r_in.
├── qsr/
│   ├── test_sweep_and_constraints.py   # Sweep Lifting R1, vincoli V1–V5 e dimostrazioni numeriche dei Teoremi 2.1, 2.2, 2.3 e Corollario 2.1.
│   ├── test_exact_n3.py                # Catalogo 24 classi scalene acute/ottuse (24 -> 12 -> 8 -> 6 -> 1, False-Impossible=0%) + caso degenere equilatero 3obj (18 celle base, 28 stati) via fallback QCN+SMC/tolleranza dedicata.
│   ├── test_qcn_and_committee.py       # Motore A O(n^4), coerenza SMC vs exact_n3, resampling N_eff/MCMC, scaling n=4..6 e isolamento blocked Livello 2.
│   └── test_salience_and_backbone.py   # Preservazione V(x) senza Top-K, attivazione stratificata Liv.0/1/2 e potatura backbone/breakdown curve.
├── perception/
│   ├── test_oracle_and_range.py        # OracleQualitativeSensor (2D + occlusion_3d) e raycasting body-frame RangeSensor.
│   ├── test_noisy_and_filters.py       # Flip asimmetrici eps_L << eps_F, bias correlato, sanitizer, isteresi R1–R3 e BayesianStateResolver.
│   └── test_motion_parallax.py         # Stereo temporale effimero su baseline 20–40 cm: riduzione eps_F e assenza di stato metrico persistente.
├── control/
│   ├── test_funnel_and_clf_cbf.py      # Test bifase Centre/Gate e QP CLF-CBF (holonomic & diff_drive, 0 collisioni).
│   └── test_egocentric_controller.py   # Test Jacobiani image-space, Hildreth QP, single-hop senza centroidi e parity 2D/Panda3D.
├── planning/
│   └── test_dijkstra_and_lazy_nav.py   # Pesi 1/3, maschera CONF U CERT \ BLK, conferma lazy on-demand, gestione BLK e replan su transizioni inattese.
├── exploration/
│   ├── test_information_and_bald.py    # Conservazione bit n=3 (1.000 + 0.918 + 2/3 = 2.585), VSS, EMC e BALD che ignora muri puramente rumorosi.
│   └── test_active_qsr_e2e.py          # Integrazione Stadio 1 (esatto) e Stadio 2 (rumoroso): FastTour + ActiveQSR vs Frontier su n=3,4,5.
├── adapters/
│   ├── test_sim2d_and_panda3d.py       # Conformità protocollo RobotBackend, conversioni REP-103 <-> Panda3D e test occlusion_3d=False/True.
│   └── test_ros2_bridge_mock.py        # Test di contratto MockROS2Backend, mapping topic e import lazy senza rclpy installato.
├── evaluation/
│   ├── test_exact_gt_and_metrics.py    # GT analitico esatto vs griglia, misure pesate e calcolo False-Impossible / Detour Ratio.
│   └── test_replay_and_ablation.py     # Determinismo Replay (graph_delta), runner A0–A3 e breakdown curve.
├── web/
│   └── test_web_api_and_ws.py          # Smoke/integration test FastAPI REST (Tab 1–7) e protocollo WebSocket / CommandBus.
└── cli/
    └── test_cli_commands.py            # Verifica parsing ed esecuzione headless di tutti i sottocomandi CLI.

config/
├── sensor.yaml                         # Parametri cono (r_min, r_max, alpha), d_min e soglia Nyquist r_in.
├── controllers.yaml                    # Parametri funnel, CLF-CBF-QP, egocentric Hildreth QP e vincoli cinematici.
├── qsr.yaml                            # Parametri QCN, comitato SMC (M, N_eff, MCMC), delta, tau_stop, eps_H, rho_cert, rho_fail e salienza stratificata.
├── noise.yaml                          # Profili rumore (exact, layer1_cv, layer2_vlm, correlated_bias, parallax_assisted) con eps_L, eps_F e dropout.
├── odometry.yaml                       # Profili odometria locale (zero, realistic, stress).
├── scenarios.yaml                      # Preset geometrici (n=2..6, acuto/ottuso/equilatero, convesso/interno/cocircolare, cluster, ostacoli).
├── benchmarks.yaml                     # Suite Stadio 1/2, configurazioni ablation A0–A3 e soglie breakdown curve lambda.
├── web.yaml                            # Configurazione server Web, palette UI, framerate tick e limiti batch.
└── maps/
    ├── room_2obj.yaml                  # Scena 3D Panda3D con 2 landmark.
    ├── room_3obj.yaml                  # Scena 3D Panda3D con 3 landmark.
    └── room_4obj.yaml                  # Scena 3D Panda3D con 4 landmark e occluder per test occlusion_3d.

scripts/
├── cli.py                              # Entrypoint sottile che invoca semantic_states.cli.app.main().
├── web_server.py                       # Avvia uvicorn su semantic_states.web.server.create_app().
├── run_ablation.py                     # Shortcut per lanciare ablation A0–A3 (Stadio 1 e 2) e salvare output strutturati.
└── export_report_figures.py            # Genera CSV/JSON e figure PNG/PDF per il report LaTeX a partire da una suite salvata.
```

---

## 3. Contratti di Interfaccia (`core/types.py` & `core/ports.py`)

### 3.1 Tipi QSR e Runtime Fondamentali (`core/types.py`)

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Optional, Sequence

NodeID = int
KinematicsMode = Literal["holonomic", "diff_drive"]
EventKind = Literal["start", "rot", "trans", "blocked"]
WallKind = Literal["rmax", "rmin", "cone_plus", "cone_minus", "left_of", "in_front_of"]
BackendKind = Literal["sim2d", "panda3d", "ros2_mock", "ros2"]


class StateClass(str, Enum):
    """Tassonomia formale a 5 classi (Livello 1 + Livello 2)."""
    CONF = "CONF"  # Osservato fisicamente in O_{0:t}
    CERT = "CERT"  # Presente in tutti gli h in H_t (pronto per Lazy Nav)
    HYP  = "HYP"   # Presente solo in parte di H_t (bersaglio Active Probe)
    IMP  = "IMP"   # Assente in tutti gli h in H_t (potato a Livello 1)
    BLK  = "BLK"   # Bloccato o fuori portata fisica (solo Livello 2)


@dataclass(frozen=True)
class ObservationEvent:
    """Singolo evento consolidato nel diario O_{0:t} (post TemporalFilter)."""
    seq: int
    kind: EventKind
    src: NodeID
    wall: Optional[Wall]
    dst: Optional[NodeID]
    obs: Optional[View]
    raw_sign: int = 0
    ts: float = 0.0


@dataclass(frozen=True)
class SweepCluster:
    """Componente connessa per soli archi R1 (stessa posizione base q_r)."""
    cluster_id: int
    node_ids: tuple[NodeID, ...]
    partial_sigma: tuple[tuple[str, str, int], ...]   # (a, b, +1|-1) con a < b
    partial_tau: tuple[tuple[str, str, int], ...]     # (a, b, +1|-1) con a < b
    covisible_sets: tuple[frozenset[str], ...]
    cyclic_bearing_order: tuple[str, ...]


@dataclass(frozen=True)
class SalienceConfig:
    """Configurazione della salienza dinamica stratificata (zero tagli Top-K)."""
    keep_all_presence: bool = True    # Livello 0: V(x) sempre completo
    k_left: Optional[int] = 6         # Livello 1: left_of (None = tutti)
    k_front: Optional[int] = 4        # Livello 2: in_front_of (<= k_left)
    min_depth_margin_m: float = 0.15  # Soppressione coppie con |rho_a - rho_b| marginale


@dataclass(frozen=True)
class Level2Feasibility:
    """Fattibilità fisica di Livello 2 (stanza reale, mai propagata a H_t)."""
    inscribed_radius_est: Optional[float]
    in_range_prob: float
    nyquist_prob: float
    physically_blocked: bool
    weight: float  # w_L2 in [0.0, 1.0]; 0.0 se bloccato
```

### 3.2 `RobotBackend`, `CommandBus` e `StateSnapshot`

```python
from typing import Protocol, runtime_checkable

CommandType = Literal[
    "teleop", "estop", "single_hop", "sweep_360",
    "fast_tour", "active_probe_step", "run_active_qsr",
    "lazy_navigate", "pause", "resume", "step", "set_speed", "reset",
]


@dataclass(frozen=True)
class BackendCapabilities:
    backend_kind: BackendKind
    kinematics: KinematicsMode
    supports_teleport: bool
    supports_gt_pose: bool
    supports_occlusion_3d: bool
    supports_camera_rgb: bool
    supports_real_time_estop: bool


@dataclass(frozen=True)
class BackendState:
    connected: bool
    estop_active: bool
    collided: bool
    odom_pose: Pose2D
    range_scan: Optional[RangeScan]
    visual_obs: Optional[VisualObservation]
    gt_pose: Optional[Pose2D] = None  # Popolato solo se supports_gt_pose=True (mai letto da core metric-free)


@runtime_checkable
class RobotBackend(Protocol):
    """Contratto unico tra core/runtime e Sim2DBackend, Panda3DBackend, ROS2Backend."""
    @property
    def capabilities(self) -> BackendCapabilities: ...
    @property
    def robot_radius(self) -> float: ...
    @property
    def sensor_config(self) -> ConeSensorConfig: ...
    def step_velocity(self, cmd: VelocityCmd, dt: float) -> BackendState: ...
    def emergency_stop(self) -> BackendState: ...
    def get_odometry(self) -> Pose2D: ...
    def get_range_scan(self) -> Optional[RangeScan]: ...
    def observe_visual(self) -> Optional[VisualObservation]: ...
    def get_gt_pose(self) -> Optional[Pose2D]: ...  # Solo valutazione / Web overlay
    def set_gt_pose(self, pose: Pose2D) -> None: ...  # No-op/NotImplemented su robot reale
    def close(self) -> None: ...


@dataclass(frozen=True)
class RobotCommand:
    cmd_id: str
    cmd_type: CommandType
    params: Mapping[str, Any] = field(default_factory=dict)
    source: Literal["web", "cli", "script", "ros2"] = "web"
    ts: float = 0.0


@dataclass(frozen=True)
class CommandAck:
    cmd_id: str
    accepted: bool
    status: Literal["queued", "running", "rejected"]
    reason: str = ""


@dataclass(frozen=True)
class CommandResult:
    cmd_id: str
    ok: bool
    status: Literal["done", "cancelled", "estop", "failed"]
    payload: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""


@runtime_checkable
class CommandBus(Protocol):
    """Bus unificato comandi da CLI/Web/ROS2 verso runtime e backend."""
    def submit(self, cmd: RobotCommand) -> CommandAck: ...
    def cancel_active(self, reason: str = "estop") -> None: ...
    def poll_next(self) -> Optional[RobotCommand]: ...
    def complete(self, result: CommandResult) -> None: ...
    def get_result(self, cmd_id: str) -> Optional[CommandResult]: ...


@dataclass(frozen=True)
class QSRBeliefSummary:
    """Riassunto metric-free della credenza QSR esportabile in snapshot."""
    engine_mode: Literal["exact_n3", "qcn_smc"]
    num_hypotheses_exact: Optional[int]
    entropy_bits: float
    n_eff: float
    class_counts: Mapping[str, int]
    active_constraints_stats: Mapping[str, int]
    top_probes: tuple[Mapping[str, Any], ...] = ()
    # Solo per plot diagnostico Tab 5 (coordinate in C_n normalizzate p1=(0,0), p2=(1,0), zero frame mondo)
    shape_preview_cn: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class StateSnapshot:
    """Snapshot completo versionato per late-joiner WS, Replay e monitoraggio ROS 2."""
    protocol_version: str
    seq: int
    run_id: str
    mode: Literal["live", "replay"]
    backend_kind: BackendKind
    status: Literal["idle", "running", "paused", "estop", "done", "error"]
    step: int
    odom_pose: tuple[float, float, float]
    gt_pose: Optional[tuple[float, float, float]]
    current_node: Optional[NodeID]
    current_class: Optional[StateClass]
    phase: str
    collisions: int
    min_clearance: Optional[float]
    graph: Mapping[str, Any]            # Nodi/archi annotati con {CONF, CERT, HYP, IMP, BLK}
    qsr_belief: Optional[QSRBeliefSummary]
    visual_obs: Optional[Mapping[str, Any]]
    range_scan: Optional[Mapping[str, Any]]
    planned_path: tuple[NodeID, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StateDelta:
    """Payload incrementale a bassa latenza per aggiornamenti tick/graph_delta."""
    protocol_version: str
    seq: int
    run_id: str
    step: int
    added_nodes: tuple[Mapping[str, Any], ...] = ()
    updated_nodes: tuple[Mapping[str, Any], ...] = ()
    added_edges: tuple[Mapping[str, Any], ...] = ()
    updated_edges: tuple[Mapping[str, Any], ...] = ()
    trajectory_delta: tuple[Mapping[str, Any], ...] = ()
    qsr_belief: Optional[QSRBeliefSummary] = None
```

### 3.3 `QualitativeSensor`, `QSRInferenceEngine`, `ProbeSelector` e `Navigator`

```python
@runtime_checkable
class QualitativeSensor(Protocol):
    @property
    def sensor_config(self) -> ConeSensorConfig: ...
    @property
    def is_noisy(self) -> bool: ...
    def observe(self, backend: RobotBackend) -> View: ...
    def observe_visual(self, backend: RobotBackend) -> Optional[VisualObservation]: ...
    def reset(self) -> None: ...


@runtime_checkable
class DepthOrderEstimator(Protocol):
    """Contratto per stime effimere di profondità relativa (es. motion parallax)."""
    def update(self, odom_pose: Pose2D, vis_obs: VisualObservation, dt: float) -> dict[tuple[str, str], int]:
        """Restituisce solo segni qualitativi tau_ab (+1/-1) e scarta ogni rho_hat interno."""
        ...
    def reset(self) -> None: ...


@dataclass(frozen=True)
class CandidateStateClassification:
    view_key: tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]
    state_class: StateClass
    p_exist: float
    level2: Level2Feasibility


@dataclass(frozen=True)
class CandidateEdgeClassification:
    src: NodeID
    wall: Wall
    dst_key: Optional[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]]
    state_class: StateClass
    p_exist: float
    level2: Level2Feasibility


@dataclass(frozen=True)
class InferenceResult:
    clusters: tuple[SweepCluster, ...]
    state_labels: Mapping[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]], CandidateStateClassification]
    edge_labels: tuple[CandidateEdgeClassification, ...]
    summary: QSRBeliefSummary
    v1_v5_violations: tuple[str, ...] = ()


@runtime_checkable
class QSRInferenceEngine(Protocol):
    """Motore metric-free che trasforma O_{0:t} nella tassonomia a 5 classi."""
    def reset(self, landmark_ids: Sequence[str], cone_cfg: ConeSensorConfig) -> None: ...
    def update(
        self,
        history: Sequence[ObservationEvent],
        confirmed_views: Mapping[NodeID, View],
        blocked_edges: set[tuple[NodeID, Wall]],
        salience_cfg: SalienceConfig,
    ) -> InferenceResult: ...
    def belief_summary(self) -> QSRBeliefSummary: ...


@dataclass(frozen=True)
class ProbeCandidate:
    u_src: NodeID
    wall: Wall
    target_key: Optional[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]]
    cost_dijkstra: float
    n_cert_hops: int
    n_fail: int
    w_l2: float


@dataclass(frozen=True)
class ProbeScore:
    candidate: ProbeCandidate
    ig_bits: float
    vs_shrinkage: float
    emc_nav: float
    eig_bald: float
    total_cost: float
    utility: float  # w_L2 * criterion / total_cost


@runtime_checkable
class ProbeSelector(Protocol):
    """Seleziona la prossima sonda informativa e* = argmax U(e)."""
    def rank_probes(
        self,
        u_cur: NodeID,
        graph: Any,  # StateGraph
        inference: QSRInferenceEngine,
        criterion: Literal["ig", "vss", "emc", "bald"] = "bald",
    ) -> list[ProbeScore]: ...
    def select_best(
        self,
        u_cur: NodeID,
        graph: Any,
        inference: QSRInferenceEngine,
        tau_stop: float,
        criterion: Literal["ig", "vss", "emc", "bald"] = "bald",
    ) -> Optional[ProbeScore]: ...


@dataclass(frozen=True)
class NavPlan:
    nodes: tuple[NodeID, ...]
    walls: tuple[Wall, ...]
    estimated_cost: float
    uses_cert_edges: int


@dataclass(frozen=True)
class NavOutcome:
    status: Literal["SUCCESS", "UNREACHABLE", "MAX_REPLANS", "ESTOP"]
    final_node: NodeID
    steps: int
    replans: int
    collisions: int
    visited: tuple[NodeID, ...]
    newly_confirmed: tuple[NodeID, ...]
    newly_blocked: tuple[tuple[NodeID, Wall], ...]
    unexpected_events: tuple[ObservationEvent, ...]


@runtime_checkable
class Navigator(Protocol):
    """Pianificatore/esecutore simbolico su CONF U CERT (verifica lazy on-demand)."""
    def plan(self, u_cur: NodeID, goal_nodes: set[NodeID], graph: Any) -> Optional[NavPlan]: ...
    def navigate(
        self,
        u_cur: NodeID,
        goal_nodes: set[NodeID],
        history: list[ObservationEvent],
        graph: Any,
        inference: Optional[QSRInferenceEngine] = None,
        max_replans: int = 10,
    ) -> NavOutcome: ...
```

### 3.4 Implementazione Uniforme di `Sim2DBackend`, `Panda3DBackend` e `ROS2Backend`

| Metodo / Canale | `Sim2DBackend` (`adapters/sim2d.py`) | `Panda3DBackend` (`adapters/panda3d_env.py`) | `ROS2Backend` (`adapters/ros2_bridge.py`) |
| :--- | :--- | :--- | :--- |
| `step_velocity(cmd, dt)` | Integra cinematica REP-103 in NumPy con check collisioni SDF | Converte REP-103 → Panda3D e chiama `_panda3d_runtime.WorldState.step_motion()` | Pubblica `geometry_msgs/Twist` su **`/cmd_vel`** |
| `emergency_stop()` | Azzeramento immediato velocità + flag `estop_active` | Azzeramento immediato velocità + stop `taskMgr` | Pubblica Twist nullo su **`/cmd_vel`** + latch `estop_active` |
| `get_odometry()` | `LocalOdometry` integrata da `(cmd, dt, collided)` | `LocalOdometry` integrata da `(cmd, dt, collided)` | Ultimo msg `nav_msgs/Odometry` su **`/odom`** |
| `get_range_scan()` | `Sim2DRangeSensor` (raycast 2D su ostacoli/pareti) | `Panda3DRangeSensor` (raycast 2D su `collision_boxes`) | Ultimo msg `sensor_msgs/LaserScan` su **`/scan`** |
| `observe_visual()` | `Oracle` / `Noisy` / `FilteredQualitativeSensor` | `Oracle` (`occlusion_3d=False/True`) / `Noisy` / `Filtered` | Ultimo frame **`/camera/image_raw`** → detector `YOLOE`/VLM futuro |
| `get_gt_pose()` | Posa esatta simulatore (solo eval/UI) | Posa Panda3D convertita in REP-103 (solo eval/UI) | `None` (o topic Gazebo `/ground_truth/odom` solo in sim) |
| `CommandBus` | `InProcessCommandBus` locale nel runtime Python | `InProcessCommandBus` locale nel runtime Python | Bridge bidirezionale su **`/semantic_states/command`** |
| `StateSnapshot` | Broadcast diretto su WebSocket `/ws` + `ReplayRecorder` | Broadcast diretto su WebSocket `/ws` + `ReplayRecorder` | Pubblica/sottoscrive **`/semantic_states/snapshot`** → `/ws` |
| `rclpy` richiesto? | No | No | Import *lazy* solo in `ROS2Backend` (`MockROS2Backend` zero-ROS) |

CLI (`cli/app.py`) e Web UI (`web/server.py` + `tab6_simulator.js`) parlano **unicamente** tramite `CommandBus` e `StateSnapshot`, quindi il passaggio da `Sim2D` a `Panda3D` fino a `ROS2/Gazebo` o robot fisico cambia soltanto la factory del backend da flag `--backend` o dropdown UI.

---

## 4. Matrice di Migrazione da `src/` (v2) e `src/v3/`

### 4.1 Tutti i Moduli `src/v3/`

| File sorgente in `src/v3/` | Destino | Target in `src/semantic_states/` | Fase | Note tecniche |
| :--- | :--- | :--- | :---: | :--- |
| `types.py` | Portato & Pulito | `core/types.py` | 0 | Aggiunge `StateClass`, `ObservationEvent`, `SweepCluster`, `SalienceConfig`, `Level2Feasibility`. |
| `ports.py` | Rifattorizzato | `core/ports.py` | 0 | Aggiunge `RobotBackend`, `CommandBus`, `QSRInferenceEngine`, `ProbeSelector`, `Navigator`, `DepthOrderEstimator`. |
| `config.py` | Portato & Pulito | `core/config.py` | 0 | Rimuove prefisso `v3_`, aggiunge `QSRCfg` (QCN, SMC, Nyquist, BALD, salienza). |
| `scenarios.py` | Portato & Pulito | `core/scenarios.py` | 0 | Aggiunge preset QSR (`acute`, `obtuse`, `equilateral`, `convex_4`, `interior_4`, `cocircular_4`). |
| `adapters/sim2d_env.py` | Portato & Pulito | `adapters/sim2d.py` | 0 | Adeguato a `RobotBackend` + `emergency_stop()`. |
| `adapters/panda3d_env.py` | Rifattorizzato | `adapters/panda3d_env.py` | 0 | Stacca import da legacy `src/` usando `adapters/_panda3d_runtime.py`; espone `occlusion_3d=False/True`. |
| `se2_cells.py` | Rifattorizzato | `math/{se2,cone,barriers}.py` | 0–1 | Spezzato in primitive 100% pure stateless (zero dipendenza da `LocalGeometryProvider`). |
| `walls.py` | Portato & Pulito | `core/walls.py` | 1 | Invariato nella logica simbolica `R1–R3`; usa `core.types`. |
| `graph.py` | Rifattorizzato | `core/graph.py` | 1 | Esteso con attributi per le 5 classi (`CONF/CERT/HYP/IMP/BLK`), `p_exist`, `w_L2`, `blocked_edges`. |
| `controllers.py` | Rifattorizzato | `control/{funnel,clf_cbf}.py` | 1 | Separazione netta `FaceTargetedFunnel` vs `CLFCBFCellController`. |
| `image_controller.py` | Portato & Pulito | `control/egocentric.py` | 1 | Mantenuto 100% egocentrico (zero centroidi, QP duale Hildreth, `compute_wall_push`). |
| `sensors/oracle.py` | Portato & Pulito | `perception/oracle.py` | 1 | Mantiene ray-AABB 3D Kay-Kajiya (`occlusion_3d=False/True`). |
| `odometry.py` | Portato & Pulito | `perception/odometry.py` | 1 | Zero `env.get_pose()`, solo `LocalOdometry` / `ExternalOdometry`. |
| `range_sensor.py` | Portato & Pulito | `perception/range_sensor.py` | 1 | Raycasting body-frame e helper clearance CBF. |
| `planner.py` | Rifattorizzato | `planning/dijkstra.py` + `lazy_navigator.py` | 1, 4 | `DijkstraPlanner` in Fase 1; `LazyOnDemandNavigator` con verifica on-demand in Fase 4. |
| `exact_gt.py` | Portato & Pulito | `evaluation/exact_gt.py` | 1 | Mantiene calcolo analitico exact GT planare + fibra $S^1$; riusa `math/cone.py`. |
| `gt_graph.py` | Rifattorizzato | `evaluation/gt_grid.py` + `evaluation/metrics.py` | 1, 7 | Fallback griglia per `occlusion_3d=True` separato dalle metriche P/R/F1. |
| `exploration_utils.py` | Portato & Pulito | `exploration/baselines.py` (utility condivise) | 4 | Funzioni sweep/push metric-free condivise tra baseline e `fast_tour.py`. |
| `explorer.py` | Rifattorizzato | `exploration/baselines.py` | 4 | Mantiene `SweepAndProbe` (e assorbe utility); `ActiveFrontierExplorer` dismesso/sostituito da `active_qsr.py`. |
| `explorers_advanced.py` | Portato & Pulito | `exploration/baselines.py` | 4 | Mantiene `TopometricNBVExplorer` e `LandmarkOrbitExplorer` per confronto. |
| `explorers_egocentric.py` | Portato & Pulito | `exploration/baselines.py` | 4 | Baseline ufficiale **`A0`** (`EgocentricFrontierExplorer`). |
| `oracle_explorer.py` | Portato & Pulito | `evaluation/oracle_baseline.py` | 7 | Isolato in `evaluation/` solo come limite superiore benchmark. |
| `sensors/noisy.py` | Rifattorizzato | `perception/noisy.py` | 5 | Aggiunge parametri espliciti $\epsilon_L \ll \epsilon_F$ e bias correlato persistente di profondità. |
| `filtering.py` | Rifattorizzato | `perception/{sanitizer,temporal_filter,bayesian_resolver}.py` | 5 | Spezzato in 3 moduli coesi con responsabilità singola. |
| `agent.py` | Sostituito | `core/runtime.py` | 6 | Orchestrazione unificata guidata da `CommandBus` + `StateSnapshot`. |
| `runtime.py` | Rifattorizzato | `core/runtime.py` + `core/snapshot.py` | 0, 6 | Rimosse duplicazioni di factory/serializer legacy `v3`. |
| `replay.py` | Rifattorizzato | `evaluation/replay.py` | 6 | Esteso con checkpoint `tour`/`probe`/`nav_k` e delta `qsr_belief`. |
| `experiment.py` | Rifattorizzato | `evaluation/benchmarks.py` | 7 | Esteso con Stadio 1/2, ablation `A0–A3` e breakdown curve. |
| `analytics.py` | Rifattorizzato | `evaluation/metrics.py` + `evaluation/benchmarks.py` | 7 | Unifica curve di collasso $|\mathcal{H}_t|$, $\mathbb{H}(\mathcal{H}_t)$, $N_{\text{eff}}$ e `Nav Success`. |
| `reporting.py` + `report_figures.py` | Rifattorizzato | `evaluation/report_export.py` | 7 | Esporta CSV/JSON/figure coerenti con la palette del report LaTeX `qsr_active_exploration_report`. |
| `cli.py` | Rifattorizzato | `cli/app.py` + `cli/__main__.py` | 0–7 | Unico entrypoint capace di invocare singole feature, run, benchmark, ablation, replay e web. |
| `demo_runner.py` | Dismesso | — | 0 | Duplicato ridondante già assorbito dalla CLI unificata. |
| `visualizer_bridge.py` | Dismesso | — | 0 | Vecchio ponte Vis.js `v2` non più necessario con la Web UI a 7 tab. |
| `web/scenarios.py` | Dismesso | — | 0 | Wrapper di 5 righe obsoleto; sostituito da `core/scenarios.py`. |
| `web/protocol.py` | Rifattorizzato | `web/protocol.py` | 0 | Schema `v4.0-ros-ready` con `command`, `graph_delta`, `qsr_update`. |
| `web/server.py` | Rifattorizzato | `web/server.py` + `web/lab_api.py` | 0–7 | Separa endpoint REST dei laboratori Tab 1–5 da runtime/WS e batch Tab 7. |
| `web/session.py` | Rifattorizzato | `web/session_manager.py` | 6 | Eliminati i 1.881L monolitici delegando l'esecuzione a `core/runtime.py` + `CommandBus`. |
| `web/sandbox.py` | Rifattorizzato | `web/lab_api.py` | 1–5 | Ridotto a chiamate pulite su `math/`, `qsr/`, `control/` e `exploration/`. |
| `web/geometry_inspector.py` | Rifattorizzato | `math/{barriers,combinatorics}.py` + `web/lab_api.py` | 0–2 | Logica matematica estratta in `math/`; serializzazione JSON lasciata in `web/lab_api.py`. |
| `web/batch.py` | Rifattorizzato | `web/batch_api.py` | 7 | Esteso con job asincroni per ablation `A0–A3` e breakdown curve. |
| `web/static/app.js` (159 KB) | Dismesso / Spezzato | `web/static/js/{main.js,core/*,tabs/tab1..7_*.js}` | 0–7 | Scomposto in ES Modules vanilla JS (zero Node/npm), 1 file per tab. |
| `web/static/js/{batch_modal,charts_modal,config_palette}.js` | Rifattorizzato | `web/static/js/core/{palette,chart_utils}.js` + `tabs/tab7_benchmarks.js` | 0, 7 | Palette e chart utility condivise tra tutti i 7 tab. |
| `web/static/{index.html,styles.css}` | Rifattorizzato | `web/static/{index.html,styles.css}` | 0 | Shell moderna a 7 tab con CSS unificato alla palette del report. |

### 4.2 Legacy `src/*.py` (`v2`) — Internalizzazione Critica Panda3D e Dismissione

> **Dipendenza critica e audit transitivo verificato:** `src/v3/adapters/panda3d_env.py` importa `WorldState` (`src/world_state.py`), `GraphicEngine` (`src/graphic_engine.py`) e `MovementCommand` (`src/core_types.py`).  
> La verifica AST sugli import transitivi conferma che:
> - `src/world_state.py` importa solo `numpy`, `typing` e `AgentState`, `MovementCommand`, `ContinuousMotion` da `src/core_types.py`;
> - `src/graphic_engine.py` importa solo `numpy`, `panda3d.core` e `direct.showbase.ShowBase` (zero altri moduli `src/*.py`);
> - `src/core_types.py` importa solo stdlib (`dataclasses`, `typing`) e `numpy`.
>
> **Regola Fase 0:** prima di cancellare i file legacy `src/*.py`, internalizzare queste **5 classi** (`WorldState`, `GraphicEngine`, `AgentState`, `MovementCommand`, `ContinuousMotion`) in `src/semantic_states/adapters/_panda3d_runtime.py` rendendo il runtime Panda3D 100% autosufficiente, e poi pulire i bytecode residui (`find src tests -type d -name __pycache__ -exec rm -rf {} +`, eliminando vecchi `.pyc` in `src/__pycache__` ed eventuali residui come `local_estimator.cpython-*.pyc`).

- **Internalizzati in Fase 0:** `src/world_state.py` (`WorldState`), `src/graphic_engine.py` (`GraphicEngine`), `AgentState`, `MovementCommand` e `ContinuousMotion` da `src/core_types.py`.
- **Dismessi in Fase 0** (restano recuperabili su branch `study/non-deterministic-demo`): `action_model.py`, `agent_state.py`, `controllers.py`, `core_types.py` (resto), `gt_evaluation.py`, `index.html`, `interfaces.py`, `main.py`, `map_generator.py`, `nfr_registry.py`, `perception_system.py`, `qsr_ontology.py`, `qsr_sanitizer.py`, `relational_inference.py`, `spatial_consistency.py`, `spatial_reasoner.py`, `temporal_filter.py`, `topological_filter.py`, `visualizer_server.py`, i residui `__pycache__/*.pyc` e i test legacy `tests/test_*.py` (non `tests/v3/`).

### 4.3 `config/` e `scripts/`

- `config/v3_sensor.yaml` → `config/sensor.yaml` (+ `d_min`, `r_nyquist`).
- `config/v3_controllers.yaml` → `config/controllers.yaml`.
- `config/v3_noise.yaml` → `config/noise.yaml` (+ `correlated_bias`, `parallax_assisted`).
- `config/v3_odometry.yaml` → `config/odometry.yaml`.
- `config/v3_scenarios.yaml` → `config/scenarios.yaml` (+ preset geometrici QSR).
- `config/v3_benchmarks.yaml` → `config/benchmarks.yaml` (+ Stadio 1/2, `A0–A3`, $\lambda$ breakdown).
- `config/v3_web.yaml` → `config/web.yaml`.
- `config/v3_room_{2,3}obj.yaml` → `config/maps/room_{2,3}obj.yaml` (+ nuovo `room_4obj.yaml` in Fase 6).
- **Nuovo:** `config/qsr.yaml` (parametri `QCN`, `SMC`, `BALD`, `SalienceConfig`).
- **Dismessi:** `config/config_*.yaml`, `config/demo_rich_*.yaml`, `config/v3_report.yaml` (integrato in `benchmarks.yaml`).
- `scripts/run_v3_cli.py`, `scripts/run_v3_web_visualizer.py`, `scripts/run_benchmarks.py`, `scripts/build_v3_report.py`, `scripts/generate_thesis_plots.py`, `scripts/plot_run.py` → consolidati nei 4 entrypoint puliti `scripts/{cli,web_server,run_ablation,export_report_figures}.py`.

---

## 5. Specifica Esatta dei 7 Tab Web (Specchio 1-a-1 del Report LaTeX)

### 5.1 Architettura Frontend e Protocollo WebSocket (`v4.0-ros-ready`)

- **Stack:** FastAPI + WebSocket + **ES Modules vanilla JS** (zero Node.js, zero npm, zero build step).
- **Schema Visivo Unico (`createLabShell` + `styles.css` + `core/palette.js`):** tutte le schermate dei Tab 1–7 **devono** usare lo stesso layout a 3 pannelli generato da `createLabShell()` in `js/core/layout.js` (sidebar input sinistra richiudibile senza fullscreen, canvas centrale con fullscreen, pannello output destro richiudibile con card superiori dotate di fullscreen), gli stessi token CSS in `styles.css` e i renderer condivisi in `js/core/` (`palette.js`, `canvas_2d.js`, `fiber_wheel.js`, `graph_renderer.js`, `chart_utils.js`). Vietati layout o stili CSS duplicati per singolo tab, così che qualsiasi rifinitura estetica finale si propaghi automaticamente a tutta la Web UI.
- **Palette unificata (`core/palette.js`):** palette tonale `v3`/IDRA (`soft`/`vivid`/`dark` su 10 tinte + `empty_color`) sincronizzata tra mappa, fibra $S^1$ e grafo; palette canonica 5 classi QSR (`CONF` `#16803C`, `CERT` `#007A87`, `HYP` `#D97706`, `IMP` `#94A3B8`, `BLK` `#C8102E`) per Tab 4–6.
- **Stato condiviso (`core/store.js`):** `{ landmarks, cone, salience, qsrParams, noiseParams, backend, activeRunId, latestQSR, activeTab }` con bottoni di handoff esplicito tra tab (es. *"Invia scena a Tab 4/5/6"*, *"Apri Run in Replay Tab 6"*).
- **Envelope WebSocket (`web/protocol.py`):**
  - Client → Server: `{"protocol_version":"v4.0-ros-ready","type":"command","cmd_id":"...","cmd_type":"teleop|estop|single_hop|sweep_360|fast_tour|active_probe_step|run_active_qsr|lazy_navigate|pause|resume|step|set_speed|reset","params":{...}}`
  - Server → Client: `snapshot` (stato completo al connect/late-join), `command_ack`, `command_result`, `tick`, `graph_delta`, `qsr_update`, `reasoning`, `status`, `batch_progress`.

### 5.2 Specifica Dettagliata per Ogni Tab

| Tab | Titolo & Rif. Report | Endpoint REST / WS | Pannelli Visivi & Controlli Interattivi | Stato `store.js` (L=leggi, S=scrivi) |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Modello $SE(2)$, Cono & Fibra $S^1$** *(Sez. 2, Fig. 1–3)* | `POST /api/lab/cone/slice`, `POST /api/lab/cone/fiber`, `GET /api/lab/scenarios` | Canvas 2D con drag landmark, slider $r_{\min}, r_{\max}, \alpha, \theta$; slice $SE(2)$ a $\theta$ variabile con *twist* visibile; ruota analitica fibra $S^1$ sopra $q^*$ (archi `R1` larghi $2\alpha$); tabella osservazione $z=(\mathcal{V},\pi,\kappa)$. | L/S: `landmarks`, `cone`. Handoff → Tab 2, 3, 4. |
| **2** | **Muri Analitici, Barriere & Controllo** *(Sez. 3, Fig. 4–5)* | `POST /api/lab/barriers/cell`, `POST /api/lab/barriers/gradient`, `POST /api/lab/control/test_hop` | Contour `soft-min` $\Phi_\beta$ ($\beta \in [3,30]$) e `soft-max` esclusione $e_j$; campo vettoriale `Phase 1 (Centre)` vs `Phase 2 (Open the Gate)`; simulazione interattiva singolo hop `u -> v` con scelta `funnel / clf_cbf / egocentric` e `holonomic / diff_drive`, plot clearance/stallo. | L: `landmarks`, `cone`. S: parametri controller selezionati. |
| **3** | **Geometria Combinatoria QSR & Nyquist** *(Sez. 4–5, Fig. 6–14)* | `POST /api/lab/qsr/arrangements`, `POST /api/lab/qsr/salience` | Drag libero di $3..6$ landmark; toggle vista $\mathcal{A}_L$ / $\mathcal{A}_F$ / $\mathcal{A}_{LF}$; celle colorate per $r_{\text{in}} \gtrless r_{\text{Nyquist}}$ (sliver crimson vs stabili emerald); tabella conteggi live vs $F_L/F_F/F_{LF}$ vs $(n!)^2$; inspector order type $n=4$ ($14$ vs $12$) & Delaunay flip; simulatore salienza stratificata (Liv. 0/1/2 senza `Top-K`). | L/S: `landmarks`, `cone`, `salience`. Handoff → Tab 4. |
| **4** | **Inferenza Stati Non Visitati** *(Sez. 6, Fig. 12, 15)* | `POST /api/lab/qsr/infer_step`, `POST /api/lab/qsr/inject_blocked`, `GET /api/lab/qsr/exact_n3_catalog` | Iniezione passo-passo di osservazioni o preset *half-arc* $n=3$ ($24\to 12\to 8\to 6\to 1$); colorazione live celle/grafo per 5 classi `CONF/CERT/HYP/IMP/BLK`; inspector violazioni `V1–V5` e Teoremi 2.1–2.3; toggle Livello 1 vs Livello 2 (`d_min`, `r_max`, `r_Nyquist`, inject `blocked(w)` che non pota $\mathcal{H}_t$). | L: `landmarks`, `cone`, `salience`. S: `qsrParams`, `latestQSR`. Handoff → Tab 5. |
| **5** | **Active Probing, SMC in $\mathcal{C}_n$ & BALD** *(Sez. 7, Fig. 16–17)* | `POST /api/lab/qsr/rank_probes`, `POST /api/lab/qsr/simulate_probe`, `POST /api/lab/perception/noise_preview` | Tabella classificata sonde $e=(u_{\text{src}}, w)$ con `IG`, `VSS`, `EMC`, `EIG_BALD`, `Cost`, $w_{\text{L2}}$, $U(e)$; scatter particelle SMC in $\mathcal{C}_n$ normalizzate ($p_1=(0,0), p_2=(1,0)$) + $N_{\text{eff}}$; curve live $|\mathcal{H}_t|$ e $\mathbb{H}(\mathcal{H}_t)$; grafico comparativo `BALD` vs entropia grezza; toggle $\epsilon_L, \epsilon_F$, bias correlato e *motion parallax*. | L/S: `qsrParams`, `noiseParams`, `latestQSR`. |
| **6** | **Simulatore End-to-End & Controllo Robot** *(Sez. 8, Fig. 18)* | WS `/ws` (`CommandBus` + `snapshot`/`tick`/`graph_delta`/`qsr_update`); REST `GET /api/replay/runs`, `GET /api/replay/run/{id}/subtask/{sid}`, `POST /api/replay/rename`, `DELETE /api/replay/run/{id}` | Toggle **`Live \| Replay`**; selettore backend (`Sim2D` / `Panda3D occ3d=False\|True` / `ROS2-Mock` / futuro `ROS2`); tastiera/D-pad teleop `(vx, vy, omega)`; pulsanti atomici (`Sweep 360°`, `Single Hop u->v`, `Start Fast Tour`, `Step Active Probe`, `Run Active QSR`, `Lazy Nav to Goal`, `Emergency Stop`); vista scena 2D/camera + grafo 5 classi + telemetria (`odom`, `drift`, `LiDAR`, `N_eff`, `collisioni`, filtro raw vs filtered, log reasoning); scrubber Replay per sotto-task (`tour`, `probe`, `nav_k`). **TODO progettuale:** i Tab 1–5 restano laboratori locali indipendenti (senza player né replay); qui in Tab 6 andrà integrato il player completo (evoluzione del tab principale `v3`) e studiato un modo unificato per visualizzare **tutti** gli step del report (partizione/fibra, barriere/gradienti, arrangiamenti/Nyquist, inferenza V1–V5 a 5 classi, BALD/SMC) live durante simulazione e replay. | L/S: `backend`, `activeRunId`, `noiseParams`, `qsrParams`. |
| **7** | **Benchmark, Ablation & Breakdown Curve** *(Sez. 8)* | `POST /api/batch/start`, `GET /api/batch/status`, `POST /api/batch/stop`, `GET /api/batch/results/{id}`, `GET /api/batch/export/{id}?format=csv\|json` | Configuratore batch (Stadio 1 esatto / Stadio 2 rumoroso, `n=3..6`, seed, `A0–A3`, sweep $\lambda$ Nyquist); progress bar live via WS `batch_progress`; grafici comparativi step/tempo equiv. $1\times$, Precision/Recall/`False-Impossible`, `Nav Success %`, `Detour Ratio`, collisioni e **breakdown curve** del minimal navigable backbone; link diretto *"Apri run in Tab 6 Replay"*. | L: `backend`. S: `activeRunId` (click su run → Tab 6). |

---

## 6. Piano Dettagliato in 8 Fasi (Fasi 0–7)

| Fase | Titolo | Sezione Report | Deliverable Chiave | Tab Web |
| :---: | :--- | :---: | :--- | :---: |
| **0** | Scaffold Esagonale, Core, `math/` Base & Adattatori | Sez. 2 | `core/`, `math/{se2,cone,barriers}`, `adapters/{sim2d,panda3d,_panda3d_runtime,ros2_bridge}`, `cli/`, `web/` shell | **Tab 1** |
| **1** | Muri Analitici, Controllo & GT Esatto | Sez. 3 | `control/{funnel,clf_cbf,egocentric}`, `perception/{oracle,odometry,range_sensor}`, `planning/dijkstra`, `evaluation/exact_gt` | **Tab 2** |
| **2** | Geometria Combinatoria QSR, Nyquist & Salienza | Sez. 4–5 | `math/combinatorics.py`, `qsr/salience.py` | **Tab 3** |
| **3** | Motore di Inferenza QSR (`V1–V5`, `Exact-n3`, `QCN`, `SMC`) | Sez. 6 | `qsr/{sweep_lifting,constraints,exact_n3,qcn,shape_committee,classifier,engine}` | **Tab 4** |
| **4** | Active Probing (`U(e)`, `BALD`), `Fast Tour` & `Lazy Nav` | Sez. 7–8 | `exploration/{information,fast_tour,active_qsr,baselines}`, `planning/lazy_navigator.py` | **Tab 5** |
| **5** | Percezione Rumorosa, Filtri `v3.1` & *Motion Parallax* | Sez. 7.4–7.5 | `perception/{noisy,sanitizer,temporal_filter,bayesian_resolver,motion_parallax}` | **Agg. Tab 5 & 6** |
| **6** | Simulatore Completo End-to-End (`Live \| Replay`) & `CommandBus` | Sez. 8 | `core/runtime.py`, `evaluation/replay.py`, `web/session_manager.py` | **Tab 6** |
| **7** | Benchmark `A0–A3`, *Minimal Navigable Backbone* & Ponte ROS 2 | Sez. 4 & 8 | `qsr/backbone.py`, `evaluation/{metrics,benchmarks,oracle_baseline,report_export}`, `web/batch_api.py` | **Tab 7** |

### Fase 0 — Scaffold Esagonale, Core, `math/` Base, Adattatori & Tab 1
- **Obiettivo:** costruire lo scheletro pulito `src/semantic_states/`, internalizzare il runtime Panda3D, rimuovere il legacy `v2`, stabilire subito l'isolamento AST e abilitare Tab 1.
- **File creati/migrati/rimossi:**
  - *Creati/migrati:* `pyproject.toml`, `pytest.ini`, `core/{types,ports,config,command_bus,snapshot,scenarios}.py`, `math/{se2,cone,barriers}.py`, `adapters/{_panda3d_runtime,sim2d,panda3d_env,ros2_bridge}.py`, `cli/{app,__main__}.py`, `web/{server,protocol,lab_api}.py`, `web/static/{index.html,styles.css,js/main.js,js/core/*,js/tabs/tab1_se2_fiber.js}`, `config/{sensor,controllers,scenarios,web}.yaml`, `config/maps/room_{2,3}obj.yaml`, `scripts/{cli,web_server}.py`.
  - *Rimossi:* legacy `src/*.py` (`v2`, dopo aver internalizzato `WorldState`, `GraphicEngine`, `AgentState`, `MovementCommand`, `ContinuousMotion`), residui `__pycache__/*.pyc` (`find src tests -type d -name __pycache__ -exec rm -rf {} +`), `src/index.html`, `tests/test_*.py`, `src/v3/{demo_runner,visualizer_bridge}.py`, `config/config_*.yaml`, `config/demo_rich_*.yaml`.
- **Test isolati & di sistema:** `tests/test_architecture_isolation.py`, `tests/math/test_se2_cone_barriers.py`, `tests/adapters/{test_sim2d_and_panda3d,test_ros2_bridge_mock}.py`, `tests/cli/test_cli_commands.py` (smoke Fase 0), `tests/web/test_web_api_and_ws.py` (Tab 1 + `/ws`).
- **Comandi CLI:** `python scripts/cli.py inspect-cone --r-min 1.0 --r-max 4.2 --alpha-deg 45`, `python scripts/cli.py inspect-fiber --n-objects 2 --qx 0.0 --qy -1.6`, `python scripts/cli.py sim-smoke --backend sim2d|panda3d|ros2_mock`.
- **Tab Web:** **Tab 1 — Modello $SE(2)$, Cono & Fibra $S^1$**.
- **Definition of Done:** `pip install -e .` funzionante e import uniforme di `semantic_states` tra CLI, Web, script e `pytest` (`pythonpath = src`); zero import da legacy `src/*.py` e zero residui `.pyc` obsoleti; `pytest` verde con tutte le 5 regole AST verificate; `ROS2Backend` importabile senza `rclpy`; Tab 1 renderizza slice $SE(2)$ e ruota fibra $S^1$ con drag live; commit pulito su branch.

### Fase 1 — Muri Analitici, Controllo (`Funnel`, `CLF-CBF`, `Egocentric`), GT Esatto & Tab 2
- **Obiettivo:** migrare e isolare i controllori intra-cella, la percezione esatta, il grafo `StateGraph`, Dijkstra e il GT matematico esatto.
- **File creati/migrati:** `core/{graph,walls}.py`, `perception/{oracle,odometry,range_sensor}.py`, `control/{funnel,clf_cbf,egocentric}.py`, `planning/dijkstra.py`, `evaluation/{exact_gt,gt_grid}.py`, `config/odometry.yaml`, `web/static/js/tabs/tab2_walls_control.js`.
- **Test:** gradienti analitici vs differenze finite su `soft-min`/`soft-max` (`< 1e-5`); singolo hop `holonomic` e `diff_drive` con **`0` collisioni** su `Sim2D` e `Panda3D` (`occlusion_3d=False/True`); verifica zero `env.get_pose()` e zero centroidi in `egocentric.py`; coerenza `exact_gt` vs `gt_grid`.
- **Comandi CLI:** `python scripts/cli.py inspect-barriers --n-objects 2 --beta 10`, `python scripts/cli.py test-hop --controller egocentric --kinematics holonomic|diff_drive --backend sim2d|panda3d`.
- **Tab Web:** **Tab 2 — Muri Analitici, Barriere & Controllo**.
- **Definition of Done:** `pytest` + AST isolation verdi; parity verificata tra `Sim2D` e `Panda3D`; test singolo hop interattivo funzionante su Tab 2; commit pulito.

### Fase 2 — Geometria Combinatoria QSR, Analisi Nyquist, Salienza Stratificata & Tab 3
- **Obiettivo:** implementare la geometria combinatoria pura e la salienza stratificata senza tagli `Top-K`.
- **File creati:** `math/combinatorics.py`, `qsr/salience.py`, `config/qsr.yaml` (sezione `salience`), `web/static/js/tabs/tab3_combinatorics.js`.
- **Test:** `tests/math/test_combinatorics.py` verifica: formule esatte $F_L(n), F_F(n), F_{LF}(n)$ per $n=2..6$ (`n=2: 2/2/4`, `n=3: 7/6/21` e `18` equil., `n=4: 18/18/71`, `n=5: 41/46/186`, `n=6: 85/101/410`); $n=4$ quadrilatero convesso (`14` ordini esterni) vs punto interno (`12` ordini esterni); Delaunay flip ($\angle A + \angle C \gtrless 180^\circ$); raggio inscritto $r_{\text{in}}$ vs soglia Nyquist; `tests/qsr/test_salience_and_backbone.py` (parte salienza) verifica che $|\mathcal{V}(x)|$ conservi sempre tutti gli oggetti visibili.
- **Comandi CLI:** `python scripts/cli.py qsr-geometry --preset acute_3|convex_4|interior_4|random_5 --r-nyquist 0.30`.
- **Tab Web:** **Tab 3 — Geometria Combinatoria QSR & Nyquist**.
- **Definition of Done:** `combinatorics.py` supera la regola AST di purezza matematica; tutti i conteggi teorici di Tabella 3 del report verificati al 100%; Tab 3 interattivo fluido con drag di $3..5$ landmark; commit pulito.

### Fase 3 — Motore di Inferenza QSR (`V1–V5`, `Exact-n3`, `QCN`, `SMC`, 5 Classi) & Tab 4
- **Obiettivo:** implementare l'intero motore di inferenza di Livello 1 e Livello 2 con tassonomia a 5 classi.
- **File creati:** `qsr/{sweep_lifting,constraints,exact_n3,qcn,shape_committee,classifier,engine}.py`, `web/static/js/tabs/tab4_inference.js`.
- **Test:**
  - `tests/qsr/test_sweep_and_constraints.py`: verifica esatta di `V1–V5`, Teorema 2.1 (barriera settore vertice), Corollario 2.1 (identificazione $\chi$ da 1 frame), Teorema 2.2 (angolo ottuso $> 90^\circ$), Teorema 2.3 (Pasch).
  - `tests/qsr/test_exact_n3.py`: catalogo esatto $24$ classi su triangoli scaleni acuti/ottusi e replica precisa dell'esempio $n=3$ ($A=(0,0), B=(4,0), C=(1,3)$): $|\mathcal{H}_t|: 24 \to 12 \to 8 \to 6 \to 1$, **`False-Impossible Rate == 0%`**. Inoltre verifica esplicitamente il caso degenere equilatero della baseline `3obj` (`18` celle base, `28` stati, dove i 3 lati coincidono e 3 incroci misti collassano) tramite flag/tolleranza dedicata o fallback automatico a `QCN + SMC`, confermando ancora `False-Impossible Rate == 0%`.
  - `tests/qsr/test_qcn_and_committee.py`: accordo `shape_committee` (SMC in $\mathcal{C}_n$) vs `exact_n3`, attivazione resampling $N_{\text{eff}} < 0.35 M$ + jitter MCMC su $n=4, 5, 6$, latenza update `< 25 ms`, e prova che un evento `blocked(w)` aggiorna **solo** Livello 2 (`BLK`) senza potare $\mathcal{H}_t$.
- **Comandi CLI:** `python scripts/cli.py qsr-infer --preset worked_n3 --steps half_arc`, `python scripts/cli.py qsr-infer --preset equilateral_3 --engine qcn_smc`, `python scripts/cli.py qsr-infer --preset convex_4 --engine qcn_smc --particles 400`.
- **Tab Web:** **Tab 4 — Inferenza Stati Non Visitati**.
- **Definition of Done:** particelle $\mathcal{C}_n$ confinate in `qsr/` verificate da AST; `False-Impossible Rate == 0%` sia sui casi generici scaleni (acuto/ottuso) sia sul caso degenere equilatero `3obj`; Tab 4 visualizza dal vivo `CONF/CERT/HYP/IMP/BLK`, violazioni `V1–V5` e toggle Livello 1/2; commit pulito.

### Fase 4 — Active Probing (`U(e)`, `BALD`), `Fast Tour`, `Lazy Nav` & Tab 5
- **Obiettivo:** chiudere l'anello algoritmico della Fase 4 del report su percezione esatta (Stadio 1).
- **File creati:** `exploration/{information,fast_tour,active_qsr,baselines}.py`, `planning/lazy_navigator.py`, `web/static/js/tabs/tab5_active_bald.js`.
- **Test:**
  - `tests/exploration/test_information_and_bald.py`: verifica esatta conservazione bit su $n=3$ al Passo 3 (**`1.000 + 0.918 + (2/3)·1.000 = 2.585 == log2(6)`**), scelta ottima sonda $e_1$ (`U = 0.333`), e test sintetico BALD che scarta muri con rumore $50/50$ aleatorio privilegiando il disaccordo epistemico.
  - `tests/planning/test_dijkstra_and_lazy_nav.py`: navigazione su archi `CERT` mai visitati (`0` collisioni), conferma on-demand in `CONF`, gestione `BLK` con replan, aggiornamento Livello 1 su transizioni inattese.
  - `tests/exploration/test_active_qsr_e2e.py`: Stadio 1 esatto su `n=3, 4, 5` confrontando step di `ActiveQSRProbeExplorer` vs `EgocentricFrontierExplorer`.
- **Comandi CLI:** `python scripts/cli.py probe-eval --preset worked_n3 --criterion bald`, `python scripts/cli.py run --explorer active_qsr --n-objects 3 --backend sim2d`.
- **Tab Web:** **Tab 5 — Active Probing, Comitato SMC & BALD**.
- **Definition of Done:** conservazione bit verificata a `1e-3`; `ActiveQSRProbeExplorer` completa esplorazione + navigazione lazy con `0` collisioni e `False-Impossible == 0%` su Stadio 1; Tab 5 mostra tabella $U(e)$, scatter $\mathcal{C}_n$ e curve $|\mathcal{H}_t|$/$\mathbb{H}(\mathcal{H}_t)$; commit pulito.

### Fase 5 — Percezione Rumorosa, Filtri `v3.1` & *Motion Parallax* (Stadio 2)
- **Obiettivo:** rendere la pipeline robusta a rumore realistico `YOLOE`/VLM e simulare la tecnica futura di *stereo temporale / motion parallax* effimero.
- **File creati/aggiornati:** `perception/{noisy,sanitizer,temporal_filter,bayesian_resolver,motion_parallax}.py`, `config/noise.yaml`, aggiornamenti **Tab 5 & Tab 6** (toggle $\epsilon_L, \epsilon_F$, bias correlato, filtro temporale, *motion parallax*).
- **Test:** `tests/perception/test_noisy_and_filters.py` (anti-overconfidence sotto bias persistente correlato grazie ad update per eventi consolidati + tempering), `tests/perception/test_motion_parallax.py` (baseline `20–40 cm` trasversale abbatte $\epsilon_F$ e verifica zero centroidi persistenti / rilascio immediato di $\hat{\rho}_i$), stress test Stadio 2 su `n=3, 4` confrontando `BALD` vs raw entropy.
- **Comandi CLI:** `python scripts/cli.py run --explorer active_qsr --noise-profile layer2_vlm --filter-mode full_hmm --motion-parallax`.
- **Tab Web:** aggiornamento **Tab 5** (e predisposizione pannello rumore per **Tab 6**).
- **Definition of Done:** AST conferma zero stato metrico persistente in `motion_parallax.py`; `BALD` batte raw entropy sotto rumore asimmetrico; *motion parallax* riduce empiricamente $\epsilon_F$; `pytest` verde; commit pulito.

### Fase 6 — Simulatore Completo End-to-End (`Live | Replay`) & `CommandBus` (Tab 6)
- **Obiettivo:** unificare l'orchestratore runtime su `CommandBus` + `StateSnapshot`, completare il Replay incrementale e rilasciare il pannello di controllo robot unificato per `Sim2D`, `Panda3D` e futuro `ROS 2`.
- **TODO design UI (da affrontare in Fase 6):** mantenere i Tab 1–5 come laboratori locali indipendenti privi di player/replay, e progettare in Tab 6 (`LIVE | SIM | REPLAY`) una vista integrata che permetta di ispezionare dal vivo tutti gli step del report (Tab 1–5: partizione/fibra, barriere/gradienti, arrangiamenti/Nyquist, inferenza V1–V5 a 5 classi, comitato SMC e BALD) durante la simulazione e il replay.
- **File creati/aggiornati:** `core/runtime.py`, `evaluation/replay.py`, `web/session_manager.py`, `web/static/js/tabs/tab6_simulator.js`, `config/maps/room_4obj.yaml`.
- **Test:** E2E completi su `Sim2D` e `Panda3D` (`occlusion_3d=False/True`, `0` collisioni); test WebSocket end-to-end su tutti i comandi `CommandBus` (`teleop`, `single_hop`, `sweep_360`, `fast_tour`, `active_probe_step`, `lazy_navigate`, `estop`); test determinismo Replay per sotto-task (`tour`, `probe`, `nav_1..nav_k`).
- **Comandi CLI:** `python scripts/cli.py run --backend panda3d --n-objects 3 --occlusion-3d --save-replay`, `python scripts/cli.py runs list`, `python scripts/cli.py runs rename <run_id> <new_label>`, `python scripts/web_server.py`.
- **Tab Web:** **Tab 6 — Simulatore Completo & Controllo Robot (`Live | Replay`)**.
- **Definition of Done:** stessi identici comandi Web/CLI guidano `Sim2D`, `Panda3D` e `MockROS2Backend`; `E-Stop` interrompe il runtime entro 1 tick; Replay riproduce fedelmente grafi 5 classi e curve $\mathbb{H}(\mathcal{H}_t)$; commit pulito.

### Fase 7 — Benchmark, Ablation (`A0–A3`), *Minimal Navigable Backbone* & Ponte ROS 2 (Tab 7)
- **Obiettivo:** completare gli strumenti sperimentali della tesi (Stadio 1 & Stadio 2, `A0–A3`, breakdown curve Nyquist/salienza) e finalizzare la documentazione operativa di `ROS2Backend`.
- **File creati/aggiornati:** `qsr/backbone.py`, `evaluation/{metrics,benchmarks,oracle_baseline,report_export}.py`, `config/benchmarks.yaml`, `scripts/{run_ablation,export_report_figures}.py`, `web/batch_api.py`, `web/static/js/tabs/tab7_benchmarks.js`, docstring/guida topic in `adapters/ros2_bridge.py`.
- **Test:** `tests/qsr/test_salience_and_backbone.py` (potatura $\lambda \in \{0.0, 0.15, 0.25, 0.35, 0.50, 0.70\}\,\text{m}$ e monotonicità connettività backbone), `tests/evaluation/{test_exact_gt_and_metrics,test_replay_and_ablation}.py`, suite E2E `A0–A3` smoke (Stadio 1 & Stadio 2), verifica export CSV/JSON/figure e regressione completa `pytest`.
- **Comandi CLI:** `python scripts/cli.py benchmark --ablation all --stage 1 --n-objects 3,4,5`, `python scripts/cli.py benchmark --ablation all --stage 2 --n-objects 3,4`, `python scripts/cli.py breakdown-curve --n-objects 4 --lambdas 0,0.15,0.25,0.35,0.5,0.7`, `python scripts/cli.py report --suite <id> --export-latex-figs`.
- **Tab Web:** **Tab 7 — Benchmark, Ablation (`A0–A3`) & Breakdown Curve**.
- **Definition of Done:** intera suite `A0–A3` riproducibile sia da CLI che da Tab 7 asincrono; export CSV/JSON/PDF compatibili con il report LaTeX; `pytest` + AST isolation verdi al 100%; guida `ROS2Backend` pronta per Gazebo Harmonic / robot LIMO; commit finale di release su branch.

---

## 7. Rischi Architetturali, Mitigazioni e Aggancio Futuro (`YOLOE`/VLM + ROS 2)

| Rischio | Impatto | Mitigazione integrata nel blueprint |
| :--- | :--- | :--- |
| **Rimozione prematura di `src/*.py` legacy** | Rottura di `Panda3DBackend` | Audit AST transitivo completato: Fase 0 internalizza `WorldState`, `GraphicEngine`, `AgentState`, `MovementCommand` e `ContinuousMotion` in `adapters/_panda3d_runtime.py` prima di rimuovere `src/*.py` e `__pycache__/*.pyc`. |
| **Configurazioni degeneri / simmetriche** *(es. `3obj` equilatero, triangoli rettangoli/isosceli, punti cocircolari)* | Incompatibilità del catalogo generico a 24 classi (`exact_n3.py`) | Gestione dedicata dei pareggi di lunghezza / tolleranza di degenerazione o fallback automatico a `QCN + SMC`, con test esplicito sul caso equilatero `3obj` (`18` celle base, `28` stati) e target `False-Impossible Rate == 0%`. |
| **Degenerazione particelle SMC per $n \ge 5$** | Collasso falso di $\mathrm{EIG} \approx 0$ in 6D–8D | Monitoraggio continuo di $N_{\text{eff}} = 1 / \sum (w^{(m)})^2$ con resampling sistematico + jitter MCMC guidato da `V1–V5` in `qsr/shape_committee.py`. |
| **Overconfidence da bias VLM correlato** | Schiacciamento a 0 di $h^*$ sotto errori persistenti | Update bayesiano solo su eventi/cluster consolidati (mai tick-by-tick), tempering, floor rumore e riduzione alla radice via `motion_parallax.py`. |
| **Confusione tra ostacolo fisico e geometria** | Potatura erronea di $\mathcal{H}_t$ su pareti reali | Separazione strutturale Livello 1 vs Livello 2 in `qsr/qcn.py` e `qsr/classifier.py` (eventi `blocked(w)` esclusi da $\mathcal{O}_{0:t}^{(1)}$). |
| **Celle sliver sotto soglia Nyquist** | Tempo sprecato e falsi fallimenti del controllore | Peso $w_{\text{L2}}(e)$ stimato da $r_{\text{in}}$ in `math/combinatorics.py` e `qsr/classifier.py` + breakdown curve in `qsr/backbone.py`. |
| **Perceptual aliasing (rottura `E3`)** | Fusione indebita di regioni topologiche disconnesse | Disaccoppiamento `NodeID` vs `View` in `core/graph.py` e `BayesianStateResolver` in `perception/bayesian_resolver.py`. |

### Aggancio Post-Fase 7 (Zero modifiche al Core)
1. **Percezione reale (`YOLOE`/VLM):** implementare `YoloDepthSensor` e `SimpleVLMSensor` (cfr. [`02_perception_and_vlm_strategy.md`](02_perception_and_vlm_strategy.md)) rispettando `QualitativeSensor` ed `EgocentricVisualSensor`, collegandoli a `FilteredQualitativeSensor` e `motion_parallax.py`.
2. **ROS 2 / Gazebo Harmonic / Robot reale (LIMO):** completare il thin wrapper `rclpy` dentro `ROS2Backend` (`adapters/ros2_bridge.py`) mappando `/cmd_vel`, `/odom`, `/scan`, `/camera/image_raw`, `/semantic_states/command` e `/semantic_states/snapshot` (con conversione non-olonomica `(vx, vy) -> (v, omega)` confinata nell'adapter se la piattaforma non è mecanum).
