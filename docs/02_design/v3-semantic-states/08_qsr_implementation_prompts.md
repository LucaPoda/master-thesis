# Prompt di Progettazione e Implementazione a Fasi — `semantic_states` (QSR Active Exploration)

> **Branch di lavoro:** `feat/v3-qsr-active-exploration` (partita dal commit di freeze `0736fc5` su `feat/v3-semantic-states`)  
> **Documento teorico di riferimento:** [`07_qsr_geometric_foundations_and_hypothesis.md`](07_qsr_geometric_foundations_and_hypothesis.md)  
> **Report scientifico Overleaf:** [`../../04_thesis_report/qsr_active_exploration_report/main.tex`](../../04_thesis_report/qsr_active_exploration_report/main.tex)  
> **Blueprint architetturale target (generato dal Prompt Master):** `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`

## Decisioni Architetturali Concordate

1. **Un solo package pulito in-place (`src/semantic_states/`):** poiché `v2` (`study/non-deterministic-demo`) e `v3.1` (`feat/v3-semantic-states`) sono già congelate sulle rispettive branch, si riorganizza tutto in-place in un framework modularizzato e *version-agnostic*, separando rigidamente utility/matematica pura dagli algoritmi.
2. **Web UI specchio 1-a-1 del report:** **FastAPI + WebSocket + ES Modules vanilla** (zero Node/npm), con 1 file JS per tab + renderer/WS condivisi, pronta a inviare comandi sia ai simulatori sia a un futuro robot reale/Gazebo in ROS 2 tramite un `CommandBus` comune.
3. **Priorità percezione e simulazione:** prima validare l'intera pipeline (`QSR Inference + Active Probe + Lazy Nav + Salienza/Backbone + Web UI`) su **Sim2D** e **Panda3D** (`occlusion_3d=False/True`, Oracolo + rumore asimmetrico/correlato + simulazione *motion parallax*); successivamente agganciare `YOLOE`/VLM reali e `ROS 2 / Gazebo`.
4. **Sviluppo incrementale a 8 fasi:** ogni fase aggiunge uno strato verticale completo (matematica/algoritmo → test isolati → comandi CLI → Tab Web corrispondente). Al termine di ogni fase con test verdi si fa un commit pulito sulla branch.
5. **Schema visivo unico per tutta la Web UI:** tutte le schermate (Tab 1–7) riusano il factory `createLabShell()` (`js/core/layout.js`: sidebar input sinistra richiudibile senza fullscreen, canvas centrale con fullscreen, pannello output destro richiudibile con card dotate di fullscreen), i token centralizzati in `styles.css`, la palette `v3`/QSR in `js/core/palette.js` e i renderer condivisi in `js/core/`, così ogni futura modifica estetica si propaga istantaneamente a tutte le schermate. I Tab 1–5 restano laboratori locali indipendenti (senza player/replay/WS); player, replay e la vista integrata degli step del report live convergeranno in Tab 6 (`Live | Sim | Replay`).

---

## 1. Prompt Master — Progettazione Architetturale (da lanciare per primo)

Copia e incolla questo prompt per generare `09_qsr_framework_architecture_and_build_plan.md` prima di scrivere codice applicativo:

````markdown
# Task: Progettazione Architetturale Completa del Framework `semantic_states` (Branch `feat/v3-qsr-active-exploration`)

**NON scrivere ancora codice applicativo.** Questo task serve esclusivamente a progettare nel dettaglio l'architettura software, i contratti tra moduli, la migrazione pulita da `src/v3/` e il piano di sviluppo a fasi, salvando il blueprint in `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`.

## 1. Documenti e Codice di Riferimento da Leggere Prima
- `docs/02_design/v3-semantic-states/07_qsr_geometric_foundations_and_hypothesis.md` (Tappe 1–4 complete: $H_{\text{QSR}}$, modello a due livelli, `V1–V5`, Teoremi 2.1–2.3, tassonomia a 5 classi, $U(e)$, QCN + SMC in $\mathcal{C}_n$, BALD, pseudocodice Fase 4, protocollo `A0–A3`)
- `docs/04_thesis_report/qsr_active_exploration_report/main.tex` e `sections/01..08_*.tex` (struttura del report scientifico che la Web UI deve rispecchiare 1-a-1)
- `docs/02_design/v3-semantic-states/02_perception_and_vlm_strategy.md` (in particolare Sezione 5: stereo temporale / motion parallax)
- `docs/02_design/v3-semantic-states/03_software_architecture_and_roadmap.md`
- `src/v3/ports.py`, `src/v3/types.py`, `src/v3/adapters/sim2d_env.py`, `src/v3/adapters/panda3d_env.py`, `src/v3/image_controller.py`, `src/v3/filtering.py`, `src/v3/web/server.py`, `src/v3/cli.py`

## 2. Vincoli Architetturali Non Negoziabili
1. **Un solo package pulito in-place (`src/semantic_states/`):** poiché `v2` e `v3.1` sono già congelate su branch separate, riprogetta la struttura in-place dentro `src/semantic_states/` (rimuovendo in Fase 0 i vecchi file sparsi `v2` e migrando in modo ordinato i blocchi validati di `src/v3/`).
2. **Separazione rigorosa tra Utility/Matematica pura e Algoritmi:**
   - `core/`: tipi immutabili (`Pose2D`, `View`, `Wall`, `StateClass`, `ObservationEvent`), `StateGraph`, `config`, `ports` (`typing.Protocol`) e `CommandBus`/`StateSnapshot` per il runtime.
   - `math/`: funzioni matematiche **100% pure e stateless** (`se2.py`, `cone.py`, `barriers.py`, `combinatorics.py` per chirotopi $\chi$, bisettrici, circocentri, arrangiamenti $\mathcal{A}_L/\mathcal{A}_F/\mathcal{A}_{LF}$, raggio inscritto Nyquist $r_{\text{in}}$). Zero dipendenze da grafi, sensori o simulatori.
   - `qsr/`: `sweep_lifting.py`, `constraints.py` (`V1–V5` + Teoremi 2.1–2.3), `exact_n3.py` (24 classi esatte), `qcn.py` (Motore A, $O(n^4)$), `shape_committee.py` (Motore B, SMC in $\mathcal{C}_n = \mathbb{R}^{2n-4}$), `classifier.py` (5 classi + Livello 2), `salience.py` (salienza stratificata 3 livelli senza `Top-K`), `backbone.py` (minimal navigable backbone + breakdown pruning).
   - `perception/`: `oracle.py`, `noisy.py` (flip asimmetrici $\epsilon_L \ll \epsilon_F$, bias correlato, dropout), `motion_parallax.py` (stereo temporale effimero), `sanitizer.py`, `temporal_filter.py`, `bayesian_resolver.py`, `odometry.py`, `range_sensor.py`.
   - `control/`: `funnel.py`, `clf_cbf.py`, `egocentric.py` (zero centroidi persistenti).
   - `planning/`: `dijkstra.py`, `lazy_navigator.py`.
   - `exploration/`: `information.py` (`IG`, Version Space Shrinkage, EMC navigazionale, `EIG_BALD`, `U(e)`), `fast_tour.py`, `active_qsr.py`, `baselines.py` (`EgocentricFrontierExplorer`, `TopometricNBV`, `SweepAndProbe`).
   - `adapters/`: `sim2d.py`, `panda3d_env.py` (`occlusion_3d=False/True`), `ros2_bridge.py` (contratto + stub pronto per futuro Gazebo/robot reale via `/cmd_vel`, `/odom`, `/scan`, `/camera/image_raw` senza importare `rclpy` nel core).
   - `evaluation/`: `exact_gt.py`, `metrics.py`, `benchmarks.py` (Stadio 1, Stadio 2, ablation `A0–A3`, breakdown curve), `replay.py`.
   - `cli/`: entrypoint unico capace di invocare ogni singola feature isolata, singole run 2D/Panda3D, benchmark, ablation e replay.
   - `web/`: FastAPI + WebSocket + **ES Modules vanilla JS** (zero Node/npm), un file JS per tab + renderer/WS condivisi.
3. **Isolamento AST verificabile automaticamente:** un test statico AST (`tests/test_architecture_isolation.py`) deve garantire che: (a) `math/` non importi nulla fuori da `numpy/scipy/core.types`; (b) i moduli *metric-free* (`qsr/`, `planning/`, `exploration/`, `control/egocentric.py`) non importino mai `OracleGeometryProvider`, `adapters/`, `panda3d` o `rclpy`; (c) le particelle `shape_committee` non escano mai da `qsr/` come coordinate mondo.
4. **Web UI specchio 1-a-1 del report (7 Tab progressivi + Telecontrollo futuro ROS):**
   - **Tab 1:** Modello $SE(2)$, Cono & Fibra $S^1$ (Sez. 2 del report)
   - **Tab 2:** Muri Analitici, `soft-min`/`soft-max` & Controllo (`Centre+Gate`, CLF-CBF, Egocentric) (Sez. 3)
   - **Tab 3:** Geometria Combinatoria QSR ($\mathcal{A}_L, \mathcal{A}_F, \mathcal{A}_{LF}$, Nyquist sliver, $n=4$ order types & Delaunay) (Sez. 4–5)
   - **Tab 4:** Inferenza Stati Non Visitati (`V1–V5`, $\mathcal{H}_t$, 5 classi `CONF/CERT/HYP/IMP/BLK`, Livello 1 vs 2) (Sez. 6)
   - **Tab 5:** Active Probing, Comitato SMC in $\mathcal{C}_n$ & BALD (Sez. 7)
   - **Tab 6:** Simulatore Completo End-to-End & Controllo Robot (`Live | Replay`, Sim2D / Panda3D `occ3d=False|True` / futuro ROS2-Gazebo via `CommandBus`: teleop, single-hop, Sweep, Fast Tour, Active Probe, Lazy Nav, E-Stop) (Sez. 8)
   - **Tab 7:** Benchmark, Ablation (`A0–A3`) & Breakdown Curve (Sez. 8)
5. **Ordine di priorità percezione:** prima validare tutto su Sim2D & Panda3D (Oracolo + `NoisyQualitativeSensor` + simulazione *motion parallax*), poi agganciare `YOLOE`/VLM e `ROS2/Gazebo` nella fase finale dedicata.

## 3. Output Richiesto in `09_qsr_framework_architecture_and_build_plan.md`
1. **Albero completo dei file** (`src/semantic_states/`, `tests/`, `config/`, `scripts/`) con responsabilità di 1 riga per ogni file.
2. **Contratti di interfaccia (Python `Protocol` + dataclass)** per `RobotBackend`, `CommandBus`, `StateSnapshot`, `QualitativeSensor`, `QSRInferenceEngine`, `ProbeSelector`, `Navigator`, specificando esattamente come `Sim2DBackend`, `Panda3DBackend` e il futuro `ROS2Backend` implementano lo stesso contratto verso CLI e Web UI.
3. **Matrice di migrazione da `src/v3/`:** cosa viene portato e ripulito, cosa viene rifattorizzato e cosa viene dismesso.
4. **Specifica esatta dei 7 Tab Web** (endpoint REST/WS, comandi supportati, pannelli visivi, stato condiviso).
5. **Piano dettagliato in 8 Fasi (Fasi 0–7)** con per ogni fase: file creati/modificati, test isolati + test di sistema, comandi CLI, Tab Web abilitato e criteri oggettivi di completamento (*Definition of Done*).
````

---

## 2. Mappa delle 8 Fasi di Sviluppo

| Fase | Titolo | Sezione Report | Core Python aggiunto | Tab Web aggiunto | Test richiesti |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **0** | **Scaffold Esagonale, Core, `math/` & Adattatori 2D/Panda3D/ROS2-Stub** | Sez. 2 | `core/`, `math/{se2,cone,barriers}`, `adapters/{sim2d,panda3d,ros2_bridge}`, `web/` shell + `CommandBus`, `cli/` | **Tab 1:** $SE(2)$, Cono & Fibra $S^1$ | Isolamento AST, test matematici puri, test Sim2D & Panda3D (`occ3d=False/True`), smoke CLI/WS |
| **1** | **Muri Analitici, Controllo (`Funnel`, `CLF-CBF`, `Egocentric`) & Percezione Base** | Sez. 3 | `control/{funnel,clf_cbf,egocentric}`, `perception/{oracle,odometry,range_sensor}`, `planning/dijkstra`, `evaluation/exact_gt` | **Tab 2:** Muri, `soft-min` & Test singolo hop | Unit test barriere/gradienti, test singolo hop holonomic & diff-drive (`0` collisioni), parity 2D/Panda3D |
| **2** | **Geometria Combinatoria QSR & Analisi Nyquist** | Sez. 4–5 | `math/combinatorics.py` ($\chi$, $\mathcal{A}_L, \mathcal{A}_F, \mathcal{A}_{LF}$, $F_L/F_F/F_{LF}$, Nyquist $r_{\text{in}}$, Delaunay), `qsr/salience.py` | **Tab 3:** Laboratorio $\mathcal{A}_L, \mathcal{A}_F, \mathcal{A}_{LF}$, Nyquist & $n=4$ | Verifica esatta $F_L, F_F, F_{LF}$ su $n=2..6$, test order types $n=4$, test Delaunay flip & Nyquist |
| **3** | **Motore di Inferenza QSR (`V1–V5`, `Exact-n3`, `QCN`, `SMC`, 5 Classi & Liv. 1–2)** | Sez. 6 | `qsr/{sweep_lifting,constraints,exact_n3,qcn,shape_committee,classifier}` | **Tab 4:** Inferenza $\mathcal{H}_t$, `V1–V5` & 5 Classi | Test Teoremi 2.1–2.3, test esatto $n=3$ ($24\to 12\to 8\to 6\to 1$, `False-Impossible=0%`), coerenza SMC vs Exact-n3, test `blocked` non pota Livello 1 |
| **4** | **Active Information-Seeking (`U(e)`, `IG`, `BALD`), `Fast Tour` & `Lazy Nav`** | Sez. 7–8 | `exploration/{information,fast_tour,active_qsr,baselines}`, `planning/lazy_navigator.py` | **Tab 5:** Active Probing, Comitato SMC & BALD | Test conservazione bit $n=3$ ($1.000+0.918+\frac{2}{3}=2.585$), test BALD ignora muri rumorosi, E2E Stadio 1 esatto ($n=3,4,5$) |
| **5** | **Percezione Rumorosa, Filtri `v3.1` & Simulazione *Motion Parallax*** | Sez. 7.4–7.5 | `perception/{noisy,sanitizer,temporal_filter,bayesian_resolver,motion_parallax}` | Aggiornamento **Tab 5 & 6** (toggle rumore $\epsilon_L/\epsilon_F$, bias correlato, parallax) | Test overconfidence correlata, test `BALD` vs raw entropy con rumore, test riduzione $\epsilon_F$ via *motion parallax*, E2E Stadio 2 |
| **6** | **Simulatore Completo End-to-End (`Live \| Replay`, Panda3D, Teleop & Comandi Robot)** | Sez. 8 | `evaluation/replay.py`, runtime orchestrator completo su `CommandBus` (Sim2D + Panda3D + mock ROS2) | **Tab 6:** Simulatore Completo & Controllo Robot (Teleop, Sweep, Tour, Probe, Lazy Nav, E-Stop) | Test E2E completi 2D & Panda3D (`occ3d=False/True`), test WebSocket teleop & comandi, test Replay deterministico |
| **7** | **Suite Benchmark, Ablation (`A0–A3`), Minimal Navigable Backbone & Ponte ROS2/Gazebo** | Sez. 4 & 8 | `qsr/backbone.py`, `evaluation/{metrics,benchmarks}`, `adapters/ros2_bridge.py` (documentazione nodo ROS2/Gazebo + test mock) | **Tab 7:** Benchmark, Ablation `A0–A3` & Breakdown Curve | Suite `A0–A3` riproducibile da CLI e Web, generazione *breakdown curve*, export JSON/CSV/grafici, regressione completa |

---

## 3. Prompt Pronti per Ogni Fase (0 → 7)

### Prompt Fase 0 — Scaffold, Core, `math/` Base, Adattatori & Tab 1 Web

````markdown
Implementa la **Fase 0** secondo il blueprint `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`:
1. Crea lo scaffold pulito `src/semantic_states/` (`core/`, `math/`, `adapters/`, `cli/`, `web/`) e rimuovi i vecchi file sparsi `v2` e `src/v3/` man mano che porti i moduli base (`types`, `ports`, `config`, `se2`, `cone`, `barriers`, `sim2d`, `panda3d_env` con `occlusion_3d=False/True`, più lo stub `ros2_bridge.py` e il `CommandBus`/`StateSnapshot` asincrono).
2. Implementa il test statico AST `tests/test_architecture_isolation.py` e unit test isolati per `math/` e `adapters/` (Sim2D + Panda3D).
3. Esponi i primi sottocomandi in `scripts/cli.py` (es. `inspect-cone`, `inspect-fiber`, `sim-smoke`).
4. Implementa la shell Web FastAPI + ES Modules vanilla (`src/semantic_states/web/`) con **Tab 1 — Modello SE(2), Cono & Fibra S^1** (slice a $\theta$ variabile, ruota fibra $S^1$, drag landmark e parametri cono).
Verifica tutti i test con `pytest` e la UI prima di concludere.
````

### Prompt Fase 1 — Controllo (`Funnel`, `CLF-CBF`, `Egocentric`), GT Esatto & Tab 2 Web

````markdown
Implementa la **Fase 1** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`:
1. Porta e separa in modo pulito `control/{funnel.py, clf_cbf.py, egocentric.py}`, `perception/{oracle.py, odometry.py, range_sensor.py}`, `planning/dijkstra.py` ed `evaluation/exact_gt.py`, garantendo zero centroidi persistenti in `egocentric.py`.
2. Aggiungi unit test isolati sui gradienti `soft-min`/`soft-max`, test singolo hop (`holonomic` e `diff_drive`, `0` collisioni su 2D e Panda3D) e verifica dell'isolamento AST.
3. Aggiungi i sottocomandi CLI per test singolo hop e ispezione barriere.
4. Aggiungi **Tab 2 — Muri Analitici, Barriere & Controllo** nella Web UI (curve $\Phi_\beta$, campo vettoriale `Centre` vs `Open the Gate`, test interattivo di attraversamento di un singolo muro `u -> v` con scelta controller `funnel / clf_cbf / egocentric`).
````

### Prompt Fase 2 — Geometria Combinatoria QSR, Nyquist, Salienza & Tab 3 Web

````markdown
Implementa la **Fase 2** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md` e Sezioni 3–5 di `07_qsr_geometric_foundations_and_hypothesis.md`:
1. Implementa `math/combinatorics.py` (100% puro e stateless): chirotopi $\chi$, arrangiamenti $\mathcal{A}_L, \mathcal{A}_F, \mathcal{A}_{LF}$, calcolo esatto raggio inscritto Nyquist $r_{\text{in}}$, test order type & Delaunay flip su quadruple.
2. Implementa `qsr/salience.py` (salienza stratificata a 3 livelli senza tagli rigidi `Top-K`: Livello 0 presenza completa in $\mathcal{V}$, Livello 1 `left_of`, Livello 2 `in_front_of`).
3. Scrivi test matematici rigorosi che verifichino: conteggi esatti $F_L, F_F, F_{LF}$ su $n=2..6$, $14$ vs $12$ ordini su $n=4$, Delaunay flip, classificazione sliver vs Nyquist e preservazione di $\mathcal{V}(x)$ nella salienza stratificata.
4. Aggiungi comandi CLI (`qsr-geometry`) e **Tab 3 — Geometria QSR & Nyquist** nella Web UI (drag libero di $3, 4, 5$ landmark con aggiornamento live di $\mathcal{A}_L$, $\mathcal{A}_F$, $\mathcal{A}_{LF}$, celle sliver colorate per $r_{\text{in}} \gtrless r_{\text{Nyquist}}$ e diagnostica order type / Delaunay).
````

### Prompt Fase 3 — Motore di Inferenza QSR (`V1–V5`, `Exact-n3`, `QCN`, `SMC`) & Tab 4 Web

````markdown
Implementa la **Fase 3** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md` e Parte II di `07_qsr_geometric_foundations_and_hypothesis.md`:
1. Implementa `qsr/sweep_lifting.py`, `qsr/constraints.py` (`V1–V5` inclusi Teoremi 2.1, 2.2, 2.3), `qsr/exact_n3.py` (catalogo esatto delle 24 classi di $\mathcal{H}_0^{(3)}$), `qsr/qcn.py` (Motore A, $O(n^4)$), `qsr/shape_committee.py` (Motore B, comitato SMC in $\mathcal{C}_n = \mathbb{R}^{2n-4}$ con $N_{\text{eff}}$ resampling + MCMC jitter) e `qsr/classifier.py` (tassonomia a 5 classi `CONF/CERT/HYP/IMP/BLK` con separazione rigorosa Livello 1 vs Livello 2).
2. Scrivi test unitari esaustivi: verifica dei Teoremi 2.1–2.3 su triangoli acuti/ottusi/equilateri, replica esatta dell'esempio $n=3$ ($|\mathcal{H}_t|: 24\to 12\to 8\to 6\to 1$ con `False-Impossible Rate == 0%`), coerenza del Motore B contro `exact_n3`, scaling su $n=4, 5, 6$, e test che `blocked(w)` aggiorni solo Livello 2 senza potare $\mathcal{H}_t$.
3. Aggiungi comandi CLI (`qsr-infer`) e **Tab 4 — Inferenza Stati Non Visitati** nella Web UI (iniezione passo-passo di osservazioni o arco parziale, colorazione live delle celle `CONF/CERT/HYP/IMP/BLK`, ispettore violazioni `V1–V5`, toggle Livello 1 / Livello 2 `d_min, r_max, blocked`).
````

### Prompt Fase 4 — Active Probing (`U(e)`, `BALD`), `Fast Tour`, `Lazy Nav` & Tab 5 Web

````markdown
Implementa la **Fase 4** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md` e Parti III–IV di `07_qsr_geometric_foundations_and_hypothesis.md`:
1. Implementa `exploration/information.py` (`IG` Shannon, Version Space Shrinkage, EMC navigazionale, `EIG_BALD`, funzione di utilità $U(e) = w_{\text{L2}}(e)\,\mathrm{EIG}/\mathrm{Cost}$), `exploration/fast_tour.py`, `exploration/active_qsr.py`, `exploration/baselines.py` (`EgocentricFrontierExplorer`, `TopometricNBV`, `SweepAndProbe`) e `planning/lazy_navigator.py` (verifica *on-demand* con conferma, marcatura `BLK` o aggiornamento Livello 1 su transizioni inattese).
2. Scrivi test unitari e di integrazione (Stadio 1 esatto): verifica numerica esatta dei bit su $n=3$ ($1.000 + 0.918 + \frac{2}{3} = 2.585 = \log_2 6$), test E2E su `n=3, 4, 5` in Sim2D confrontando step di `ActiveQSRProbeExplorer` vs `EgocentricFrontierExplorer`, e verifica di `LazyOnDemandNavigate` su stati inferiti mai visitati (`0` collisioni).
3. Aggiungi comandi CLI (`run-qsr`, `probe-eval`) e **Tab 5 — Active Probing, Comitato SMC & BALD** nella Web UI (tabella classificata delle sonde candidate $U(e)$, visualizzazione particelle in $\mathcal{C}_n$, curve live di $|\mathcal{H}_t|$ e $\mathbb{H}(\mathcal{H}_t)$).
````

### Prompt Fase 5 — Rumore Asimmetrico/Correlato, Filtri `v3.1` & Simulazione *Motion Parallax*

````markdown
Implementa la **Fase 5** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`, Sezioni 16–17 di `07_qsr_geometric_foundations_and_hypothesis.md` e Sezione 5 di `02_perception_and_vlm_strategy.md`:
1. Porta e pulisci `perception/{noisy.py, sanitizer.py, temporal_filter.py, bayesian_resolver.py}` aggiungendo il supporto esplicito a flip asimmetrici ($\epsilon_L \ll \epsilon_F$), errori sistematici correlati di profondità e dropout transitori.
2. Implementa `perception/motion_parallax.py` (stereo temporale effimero su baseline locale $20$--$40\,\mathrm{cm}$: calcola il segno $\tau_{ab}$ da parallasse di bearing compensata per $\Delta\theta$ e scarta subito ogni stima metrica $\hat{\rho}_i$, garantendo zero centroidi persistenti).
3. Scrivi test di stress (Stadio 2 rumoroso): dimostra che `BALD` ignora i muri rumorosi rispetto a raw entropy, che l'aggiornamento per eventi consolidati evita *Bayesian overconfidence* sotto errori correlati, e che *motion parallax* abbatte $\epsilon_F$ e migliora la convergenza su $n=3, 4$.
4. Aggiorna CLI e **Tab 5 / Tab 6 Web** con controlli interattivi per $\epsilon_L, \epsilon_F$, bias correlato, filtro temporale e toggle *motion parallax*.
````

### Prompt Fase 6 — Simulatore Finale End-to-End (`Sim2D` + `Panda3D` + `CommandBus` ROS-Ready) & Tab 6 Web

````markdown
Implementa la **Fase 6** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md`:
1. Completa il runtime unificato basato su `CommandBus` e `StateSnapshot` + `evaluation/replay.py` (replay incrementale `graph_delta` per sotto-task `tour`, `probe`, `nav_1..nav_k`), collegando in modo identico `Sim2DBackend`, `Panda3DBackend` (`occlusion_3d=False/True`) e un `MockROS2Backend` conforme al contratto di `ros2_bridge.py`.
2. Costruisci **Tab 6 — Simulatore Completo & Controllo Robot** nella Web UI: toggle `Live | Replay`, selezione backend (`Sim2D` / `Panda3D` / `ROS2-Bridge`), teleop manuale (tastiera/bottoni), comandi atomici (`Sweep 360°`, `Singolo hop u->v`, `Start Fast Tour`, `Step Active Probe`, `Lazy Navigate to Goal`, `Emergency Stop`), vista camera/scena, grafo semantico colorato per le 5 classi e telemetria live.
3. Scrivi test E2E su Sim2D e Panda3D (`occlusion_3d=False/True`) + test WebSocket completi sui comandi del `CommandBus` e sul determinismo del Replay.
````

### Prompt Fase 7 — Benchmark `A0–A3`, *Minimal Navigable Backbone*, *Breakdown Curve* & Tab 7 Web

````markdown
Implementa la **Fase 7** secondo `docs/02_design/v3-semantic-states/09_qsr_framework_architecture_and_build_plan.md` e Sezioni 19–20 di `07_qsr_geometric_foundations_and_hypothesis.md`:
1. Implementa `qsr/backbone.py` (potatura progressiva per soglia Nyquist $\lambda$ e salienza stratificata per misurare la *breakdown curve* del minimal navigable backbone) ed `evaluation/{metrics.py, benchmarks.py}` con l'intera matrice di ablation **`A0` (Frontier), `A1` (Tour+QSR+Lazy), `A2` (+IG/Cost), `A3` (Full BALD+Nyquist+Salienza)** su Stadio 1 (esatto, $n=3..6$) e Stadio 2 (rumoroso, $n=3..5$).
2. Esponi la suite completa da CLI (`scripts/cli.py benchmark --ablation all --stage 1|2`, `breakdown-curve`, export CSV/JSON/figure per il report LaTeX).
3. Implementa **Tab 7 — Benchmark, Ablation & Breakdown Curve** nella Web UI (avvio batch asincrono, grafici comparativi live di step/tempo, Precision/Recall/False-Impossible, `Nav Success %`, `Detour Ratio` e *breakdown curve*).
4. Finalizza la documentazione operativa di `adapters/ros2_bridge.py` per il futuro collegamento a Gazebo Harmonic / robot reale ROS 2, ed esegui l'intera suite `pytest` + verifica AST finale.
````
