# Piano di Design `v3.1` — Distacco dal World Frame, Incertezza, Filtri `v2` e Strategia CV vs VLM

**Stato:** `v3.1-A`, `v3.1-B` e `v3.1-C` completate e validate (2026-12-26) · `v3.1-D` pianificata  
**Data:** 2026-12-26  
**Documenti correlati:** [02_perception_and_vlm_strategy.md](02_perception_and_vlm_strategy.md) · [03_software_architecture_and_roadmap.md](03_software_architecture_and_roadmap.md) · [ADR 011](../../03_decisions/011_v3_semantic_states_vs_sstates_prototype.md)

Questo documento consolida il piano operativo della release **`v3.1`**, definendo:
1. lo stato reale del distacco dal *world frame* ereditato da `v3.0`;
2. l'audit dei filtri non deterministici della `v2` (branch `study/non-deterministic-demo`) in chiave `v3`;
3. la gestione teorica e algoritmica di **bordi non deterministici**, stima locale dei muri e *loop closure*;
4. il confronto architetturale **Computer Vision leggera vs VLM** (inclusa la stima di profondità monoculare);
5. la sequenza di sviluppo incrementale **`v3.1-A → v3.1-D`**.

---

## 1. Stato Reale del Distacco dal World Frame (`v3.0` → `v3.1`)

In `v3.0` è stato costruito e verificato via AST il confine esagonale in `src/v3/ports.py`, ma il robot **non è ancora completamente privo di riferimenti al world frame**:

| Moduli in `src/v3/` | Dipendenza dal world frame in `v3.0` | Dettaglio |
| :--- | :---: | :--- |
| `walls.py`, `graph.py`, `planner.py` (`DijkstraPlanner`) | **Assente (100% puri)** | Operano solo su `View`, `NodeID`, `Wall` e tipo di primitiva (`rot` / `trans`). |
| `explorer.py`, `explorers_advanced.py`, `exploration_utils.py`, `agent.py` | **Parziale** | Non importano `OracleGeometryProvider` (non conoscono gli oggetti), ma leggono `agent.env.get_pose()` (posa globale esatta) per triangolare `est_pos`, tornare alle stazioni ed eseguire A* locale. |
| `se2_cells.py`, `controllers.py` | **Esplicita (GT `v3.0`)** | Usano `OracleGeometryProvider` (`get_object_positions()`, ostacoli, pareti) e `env.get_pose()` per valutare $g_k, h_L, h_F$ e risolvere il QP CLF-CBF. |

### Architettura Target Senza World Frame (`v3.1-A`)
L'agente e il controllore non devono mai leggere `get_pose()` globale né `OracleGeometryProvider`:
1. **`LocalOdometry` (frame `odom` relativo):** inizializzata a `(0, 0, 0)` allo start, integra i comandi `(vx, vy, omega) * dt` con deriva gaussiana configurabile. Non viola il principio *metric-free* perché la mappa globale resta esclusivamente il grafo topologico e non esiste alcuna coordinata assoluta.
2. **`LocalRangeSensor` (prossimità 2D nel body frame):** emula un LiDAR 2D / bumper a corto raggio nel frame del robot per alimentare le **CBF dure anti-collisione** di `CLFCBFCellController` senza conoscere la mappa globale di pareti e ostacoli.
3. **Stima locale dei landmark $(\hat{p}_i, \Sigma_i)$ nel frame `odom`:** ricavata dai soli eventi di *sweep* e attraversamento di muri/relazioni, ricalibrabile localmente quando la deriva cresce.

---

## 2. Audit della Pipeline di Filtri `v2` (`study/non-deterministic-demo`)

I moduli della `v2` in `src/*.py` erano progettati per stanze complesse 6-DOF con relazioni verticali e decine di oggetti. Per uno scenario `v3` con 2–6 oggetti distinti sul piano $SE(2)$ e percezione semplice (CV leggera o VLM compatto), la seguente tabella separa ciò che va **riutilizzato**, **snellito** o **scartato**:

| Modulo `v2` | Decisione per `v3.1` | Cosa tenere | Cosa scartare / sostituire |
| :--- | :---: | :--- | :--- |
| `src/temporal_filter.py` (`SemanticTemporalFilter`) | **Tenere (essenziale)** | Isteresi asimmetrica a 4 stati (*Tentative → Confirmed → Coasting → Deleted*), finestra scorrevole di consenso sulle relazioni, decadimento rapido su rotazioni (`egomotion_decay_factor`). Stabilizza il *chattering* vicino a $g_k \approx 0$ e attenua il paradosso delle occlusioni 3D $\sigma_{ab}=0$. | Modalità `use_confidences=False` di default (un VLM leggero non emette confidenze ben calibrate; il conteggio puro su finestra è più robusto). |
| `src/qsr_sanitizer.py` (`IntraFrameQSRSanitizer`) | **Tenere molto semplificato** | Rimozione self-loop `(A, r, A)`, risoluzione conflitti antipodali (`A left B` ∧ `B left A`), rottura cicli DAG sugli ordini `left_of` e `in_front_of` (i VLM leggeri generano spesso *role-binding swap*). | Ontologia fisica verticale (`on-top`, `over`, `support_rank` tavolo/pavimento), irrilevante nel piano $SE(2)$. |
| `src/relational_inference.py` (`RelationalInferenceEngine`) | **Tenere solo chiusura transitiva** | Completamento degli ordini totali (`A<L B ∧ B<L C ⇒ A<L C`, idem `in_front_of`) quando il sensore omette una coppia, evitando stati "monchi" spuri. | Regole verticali, `require_near_for_directional` e soprattutto `recalled_objects` (in `v3` gli oggetti fuori FOV **devono** uscire da $\mathcal{V}$). |
| `src/spatial_consistency.py` (`SpatialConsistencyValidator`) | **Scartare** | Concetto di *consistency gating* basato sulla primitiva eseguita. | Regole 6-DOF Freksa e flussi sferici: sostituiti dalle **invarianze geometriche esatte R1, R2, R3** di `src/v3/walls.py` (es. durante `rot` pura, una variazione relazionale tra oggetti co-visibili è rigettata come errore percettivo). |
| `src/topological_filter.py` (`TopologicalBayesFilter`) | **Ripensare e snellire** | Struttura HMM discreta sui nodi noti + `NEW_NODE` dietro il protocollo `StateResolver`, con prior di rilocazione uniforme. | Similarità *Weighted IDF-Jaccard* (FAB-MAP): con 2–5 oggetti, cambiare una sola relazione cambia completamente stato ma mantiene Jaccard ~0.8, confondendo celle adiacenti. Sostituita da **verosimiglianza su errori atomici** (miss/FP di oggetti e flip relazionali) + transizioni guidate dal grafo e da R1–R3. |

---

## 3. Bordi Non Deterministici, Stima Locale dei Muri e Loop Closure

Quando sia l'odometria sia la percezione diventano rumorose, anche i **bordi delle celle** smettono di essere superfici esatte. La strategia `v3.1` affronta il problema su tre livelli coerenti:

### 3.1 Fasce di Incertezza e Isteresi a Doppia Soglia (Schmitt Trigger)
Vicino a un muro ($g_k \approx 0$ o $h \approx 0$), la probabilità di osservare lo stato nuovo cresce in modo continuo anziché a gradino. L'isteresi temporale di `SemanticTemporalFilter` trasforma ogni lama $g_k = 0$ in una **fascia morta di spessore $\pm\delta$** ($\delta \approx v \cdot \tau_{\text{confirm}}$):
- previene oscillazioni e falsi eventi multipli attraversando lo stesso confine;
- rende fisicamente non osservabili solo le micro-celle più strette della fascia di incertezza, coerentemente con la **metrica di copertura pesata sul volume $SE(2)$** introdotta in `v3.0`.

### 3.2 Stima Locale $(\hat{p}_i, \Sigma_i)$ e Robust CLF-CBF
In linea con la roadmap teorica (*"Next: estimate the walls from the events, then noise"*):
- Uno **sweep di $360^\circ$** con odometria angolare locale stima con deriva trascurabile l'arco di visibilità di ogni oggetto e quindi il suo bearing $\hat{\varphi}_i$.
- Un piccolo **EKF / Gauss-Newton locale** aggiorna nel frame `odom` sia la posizione stimata $\hat{p}_i$ sia la sua **covarianza $\Sigma_i$** da stazioni consecutive.
- La deviazione standard di ciascun muro si propaga linearmente via gradiente:
  $$\sigma_{g_k}(x) = \sqrt{\nabla g_k(x)^\top \Sigma\,\nabla g_k(x)}$$
- `CLFCBFCellController` applica una formulazione **robusta**:
  - sui **muri di guardia** impone $\hat{g}_j(x) - \kappa\,\sigma_{g_j}(x) \ge 0$ (mantiene un margine più ampio dove il muro è più incerto);
  - sulla **porta $F_{uv}$** da aprire spinge oltre la fascia di incertezza $+\kappa\,\sigma$ finché il filtro temporale/HMM conferma la transizione;
  - sugli **ostacoli fisici** usa unicamente il `LocalRangeSensor` nel body frame.

### 3.3 Loop Closure e Pruning degli Archi Spuri
La *loop closure* in presenza di rumore richiede di separare due problemi distinti:
1. **Evitare falsi *split* da glitch:** il filtro temporale + gating R1–R3 + `BayesianStateResolver` (HMM discreto con matrice di transizione compatibile con gli archi del grafo) impediscono che un singolo frame corrotto generi un nodo fantasma. Un nuovo nodo nasce solo se `NEW_NODE` domina per più step consecutivi. Ogni arco accumula evidenza (numero di attraversamenti e coerenza); gli archi isolati a bassa confidenza sono penalizzati in Dijkstra e potati (*edge pruning*).
2. **Disambiguare il vero *perceptual aliasing* (stessa `View` in regioni disconnesse):** la sola osservazione istantanea non basta. La disambiguazione combina la **firma topologica locale a 1–2 hop** (sequenza di stati/eventi precedenti e vicini compatibili) con la **coerenza odometrica locale** nel frame `odom` a corto raggio.

---

## 4. Architettura Percettiva a 2 Layer: Layer 1 (CV Leggera) vs Layer 2 (VLM)

In continuità diretta con lo studio multi-rate di [02_perception_and_vlm_strategy.md](02_perception_and_vlm_strategy.md) (§3), questa scelta **non rinuncia al VLM**, ma separa nettamente la percezione in **due layer disaccoppiati e attivabili selettivamente** in base alla complessità della scena:

- **Layer 1 — Fast Perception (`YOLOE` + profondità relativa / bbox, 20–30 Hz):** svolge il compito geometrico rapido — rileva oggetti distinti e ordini `{left_of, in_front_of}` ad alta frequenza, regge *sweep* e rotazioni senza bloccare il robot e alimenta in modo fluido l'isteresi sui bordi delle celle. Nello scenario controllato di `v3` (oggetti unici e riconoscibili), **basta attivare solo il Layer 1**.
- **Layer 2 — Semantic Enrichment (`VLM` + `DINOv2`, 1–5 Hz asincrono, *on-demand*):** rimane spento finché non serve aggiungere semantica ricca — disambiguazione di istanze duplicate tramite `description`, relazioni complesse / *affordance* e query goal in linguaggio naturale.

| Criterio | Layer 1 — CV Leggera (`C2`: `YOLOE` + profondità relativa) | Layer 2 — VLM Compatto (`C3`: es. `Qwen3-VL-2B` / `FastVLM-1.5B`) |
| :--- | :--- | :--- |
| **Ruolo nell'architettura** | Always-on ad alta frequenza (attivo già nello scenario semplice) | On-demand asincrono per arricchimento semantico |
| **Frequenza tipica** | **20–30 Hz** (adatta a *Sweep* e isteresi fluida) | 2–5 Hz (ritardo percepito maggiore durante rotazioni) |
| **`left_of` (bearing)** | **Esatto per costruzione** dai centri orizzontali $u_x$ delle bounding box (zero *role-binding swap*) | Soggetto a *swap* sinistra/destra e omissioni |
| **`in_front_of` (profondità)** | **Ordinamento relativo** da `Depth-Anything-V2-Small` (non servono metri assoluti, solo $\rho_a < \rho_b$!) eventualmente rinforzato dal bordo inferiore della bbox sul piano pavimento ($y_{\text{bottom}}$) e dalle occlusioni | Buona intuizione qualitativa su scene con prospettiva/occlusioni chiare, ma rumorosa vicino a $h_{ab}^F \approx 0$ |
| **Oggetti identici / descrizioni** | Debole senza Re-ID / embedding testuali | **Punto di forza naturale** (descrizioni aperte, *affordance*, relazioni complesse, query goal in linguaggio naturale) |

**Conclusione progettuale (perché la profondità monoculare basta):** per valutare `in_front_of(A, B)` il framework matematico **non richiede distanze metriche assolute**, ma soltanto il *segno* del confronto tra profondità ($\tau_{ab} = \operatorname{sgn}(\rho_b - \rho_a)$). Una rete monoculare di profondità relativa (o l'euristica del punto di contatto a terra su piano orizzontale) fornisce questo ordinamento con buona stabilità lontano dall'asse mediano $h_{ab}^F = 0$, mentre le inevitabili inversioni dentro la fascia sottile attorno a $h_{ab}^F \approx 0$ vengono assorbite esattamente dall'isteresi di `v3.1-C`.

Grazie al protocollo **`QualitativeSensor`**, la tesi manterrà entrambi i layer sostituibili e componibili sullo stesso identico core, abilitando un **ablation diretto** `C0 (Oracle)` vs `C2 (solo Layer 1 CV)` vs `C3 (Layer 2 VLM)` descritto in [02_perception_and_vlm_strategy.md](02_perception_and_vlm_strategy.md).

---

## 5. Sequenza Operativa di Sviluppo `v3.1`

Per isolare chiaramente l'effetto di ogni componente (e produrre ablation pulite per la tesi), lo sviluppo procede in **4 sotto-fasi ordinate**:

1. **`v3.1-A` — Distacco completo dal World Frame (sensore ancora esatto) [COMPLETATA]:**
   - Implementati `config/v3_odometry.yaml`, `src/v3/odometry.py` (`LocalOdometry`, `ExternalOdometry`, `LegacyEnvPoseProvider`), `src/v3/range_sensor.py` (`raycast_2d_scan`, `ExternalRangeSensor`, helper CBF body-frame), adapter `Sim2DRangeSensor` / `Panda3DRangeSensor` e `src/v3/local_estimator.py` (`LocalLandmarkEstimator`, `EstimatedGeometryProvider` con propagazione analitica $\sigma_{g_k}(x)$ pronta per `v3.1-D`).
   - Interfacce pronte per wrapper ROS 2 leggeri: `nav_msgs/Odometry` → `ExternalOdometry.ingest_pose()`, `sensor_msgs/LaserScan` → `RangeScan.from_laser_scan()` + `ExternalRangeSensor.ingest_scan()`, `VelocityCmd` → `geometry_msgs/Twist`.
   - Rimossi `env.get_pose()` e `OracleGeometryProvider` da `agent.py`, `explorer.py`, `explorers_advanced.py`, `exploration_utils.py`, `planner.py`, `se2_cells.py`, `controllers.py` (verificato staticamente via AST in `tests/v3/test_architecture_isolation.py` e dinamicamente via `StrictNoGlobalPoseEnv`).
   - Aggiunti flag retrocompatibili in `RunSpec` / CLI: `--pose-source oracle|odom`, `--geometry-source oracle|local_estimated`, `--odom-profile zero|realistic|stress`, `--local-mode`.
   - **Benchmark `v3.0` vs `v3.1-A`** (`nbv_set_cover` + `clf_cbf` olonomo, `seed=0`, 4 task di navigazione concatenati):

     | Backend | N | `pose` / `geometry` / `profile` | VolRec | `Edge F1` | `wEdgeR` | Step Expl. | Col. | Nav Succ. | Deriva `odom` (m) | `LM_bRMSE` (m) |
     | :--- | :-: | :--- | :---: | :---: | :---: | :---: | :-: | :---: | :---: | :---: |
     | `2d` | 2 | `oracle` / `oracle` / `zero` | 100.0% | 1.000 | 1.000 | 4433 | **0** | 100% | 0.000 | 0.000 |
     | `2d` | 2 | `odom` / `local_estimated` / `zero` | 100.0% | 0.966 | 1.000 | 4946 | **0** | 100% | 0.000 | 0.004 |
     | `2d` | 2 | `odom` / `local_estimated` / `realistic` | 100.0% | 1.000 | 1.000 | 4964 | **0** | 100% | 0.152 | 0.024 |
     | `2d` | 3 | `oracle` / `oracle` / `zero` | 100.0% | 0.994 | 1.000 | 22013 | **0** | 100% | 0.000 | 0.000 |
     | `2d` | 3 | `odom` / `local_estimated` / `zero` | 100.0% | 0.884 | 0.996 | 24057 | **0** | 100% | 0.000 | 0.002 |
     | `2d` | 3 | `odom` / `local_estimated` / `realistic` | 100.0% | 0.861 | 0.967 | 35574 | **0** | 100% | 1.346 | 0.105 |
     | `panda3d` | 2 | `oracle` / `oracle` / `zero` | 100.0% | 1.000 | 1.000 | 4168 | **0** | 100% | 0.000 | 0.000 |
     | `panda3d` | 2 | `odom` / `local_estimated` / `zero` | 100.0% | 0.966 | 1.000 | 4946 | **0** | 100% | 0.000 | 0.004 |
     | `panda3d` | 2 | `odom` / `local_estimated` / `realistic` | 100.0% | 1.000 | 1.000 | 4964 | **0** | 100% | 0.168 | 0.016 |
     | `panda3d` | 3 | `oracle` / `oracle` / `zero` | 100.0% | 1.000 | 1.000 | 21252 | **0** | 100% | 0.000 | 0.000 |
     | `panda3d` | 3 | `odom` / `local_estimated` / `zero` | 100.0% | 0.884 | 0.996 | 24057 | **0** | 100% | 0.000 | 0.002 |
     | `panda3d` | 3 | `odom` / `local_estimated` / `realistic` | 100.0% | 0.872 | 0.984 | 31585 | **0** | 100% | 0.424 | 0.129 |

   - **Compromessi e casi limite emersi per `v3.1-B`:**
     - Su `3obj` anche con `drift=0`, disabilitare la bisezione teletrasportata (`allow_bisect=False`) e aggiungere il margine conservativo di prossimità `proximity_stop_margin=0.16 m` lascia non osservati pochi micro-archi di spessore minimo (`wEdgeR = 0.996`, `Edge F1 = 0.884` vs `1.000`).
     - Su esplorazioni lunghe `3obj` con deriva `realistic` (`~0.4–1.35 m`), `LocalLandmarkEstimator` mantiene l'errore *body-frame* basso (`0.10–0.13 m`) grazie agli update di sweep ed eventi (inclusi gli attraversamenti di cono accoppiati con `2 * sigma_bearing_event_rad`); in `v3.1-B`, l'introduzione di rumore su `left_of`/`in_front_of` e di *miss* richiederà il *gating* R1–R3 e il filtro temporale di `v3.1-C` prima di passare gli eventi allo stimatore EKF.
     - Per un uso futuro di *Replay* Web in modalità `odom`, `experiment.py` attualmente registra nel frame dell'agente (`odom`); in `v3.1-D` converrà salvare anche la posa `world` parallela e le ellissi di covarianza $\Sigma_i$ per l'overlay diagnostico.
     - `OracleQualitativeSensor.observe(env)` riceve ancora `RobotEnv` (non modificato in `v3.1-A`); in un wrapper ROS reale la percezione non interroga l'env ma sottoscrive il topic camera.
2. **`v3.1-B` — Modello di Rumore Configurabile (`NoisyQualitativeSensor`) [COMPLETATA]:**
   - Creati `config/v3_noise.yaml` e `src/v3/sensors/noisy.py` (`NoisyQualitativeSensor` sopra `OracleQualitativeSensor`), con profili `none`, `layer1_cv` (15–25 Hz, `left_of` quasi esatto, flip concentrati vicino a $h_F \approx 0$, *miss* ai bordi del cono) e `layer2_vlm` (2–5 Hz, latenza FIFO + sample-and-hold, *role-binding swap* su `left_of`, omissioni e *hallucination*).
   - Integrato in `RunSpec`, `build_perception_stack`, CLI (`--noise-profile`), Web UI (`Rumore`), Batch modal e analytics (`version_tag = "v3.1bc_uncertainty"`).
3. **`v3.1-C` — Pipeline di Filtraggio `v3` Snella + `BayesianStateResolver` [COMPLETATA]:**
   - Creato `src/v3/filtering.py` (100% puro Python/NumPy, aggiunto a `METRIC_FREE_MODULES`, `CORE_NO_SIM_MODULES` e `NO_ENV_GET_POSE_MODULES` in `tests/v3/test_architecture_isolation.py`):
     - `QSRSanitizerV3` (self-loop, out-of-FOV, antipodali, cicli DAG) → `TransitiveClosureV3` (strettamente su oggetti visibili) → `TemporalHysteresisFilterV3` (4 stati + finestra scorrevole + gating **R2–R3** su rotazioni pure) → `FilteredQualitativeSensor` (pronto per wrapper ROS 2).
     - `BayesianStateResolver` (HMM discreto con verosimiglianza su errori atomici + evidenza bayesiana multi-frame anti-split su `NEW_NODE`).
   - Aggiunti `EdgeInfo.confidence` e `StateGraph.prune_spurious_edges` in `src/v3/graph.py`.
   - **Suite Ablation salvate in `log/v3_runs/_suites/`** (`Sim 2D`, `nbv_set_cover`, `odom realistic`, `seed=0`):
     - `20261226_224637__bench_v31bc_ablation_2obj`:

       | Modalità | Nodi | Archi | `Node F1` | `Edge F1` | Vol. SE(2) | Col. | Nav OK | `R2R3 rej` | `Splits sup` | `LM bRMSE` |
       | :--- | :---: | :---: | :---: | :---: | :---: | :-: | :---: | :---: | :---: | :---: |
       | `v3.1-A Exact` | 7/7 | 14/14 | 1.000 | 1.000 | 1.000 | 0 | 100% | 0 | 0 | 0.024 m |
       | `v3.1-B Raw (CV)` | 12/7 | 28/14 | 0.737 | 0.683 | 1.000 | 0 | 75% | 0 | 0 | 2.086 m |
       | `v3.1-C Hyst (CV)` | 7/7 | 14/14 | **1.000** | 0.963 | 1.000 | 0 | **100%** | 295 | 0 | 0.391 m |
       | **`v3.1-C HMM (CV)`** | **7/7** | **14/14** | **1.000** | **1.000** | **1.000** | **0** | **100%** | 557 | 12 | **0.324 m** |
       | `v3.1-B Raw (VLM)` | 12/7 | 30/14 | 0.737 | 0.591 | 1.000 | 0 | 50% | 0 | 0 | 2.455 m |
       | **`v3.1-C HMM (VLM)`** | **7/7** | **14/14** | **1.000** | **0.963** | **1.000** | **0** | **75%** | 284 | 14 | 2.781 m |

     - `20261226_224728__bench_v31bc_ablation_3obj`:

       | Modalità | Nodi | Archi | `Node F1` | `Edge F1` | Vol. SE(2) | Col. | Nav OK | `R2R3 rej` | `Splits sup` | `LM bRMSE` |
       | :--- | :---: | :---: | :---: | :---: | :---: | :-: | :---: | :---: | :---: | :---: |
       | `v3.1-A Exact` | 28/28 | 81/85 | 1.000 | 0.976 | 1.000 | 0 | 100% | 0 | 0 | 0.098 m |
       | `v3.1-B Raw (CV)` | 176/28 | 323/85 | 0.276 | 0.393 | 1.000 | 0 | 0% | 0 | 0 | 2.644 m |
       | `v3.1-C Hyst (CV)` | 43/28 | 118/85 | 0.800 | 0.796 | 1.000 | 0 | 0% | 4503 | 0 | 2.756 m |
       | **`v3.1-C HMM (CV)`** | **37/28** | **108/85** | **0.875** | **0.883** | **1.000** | **0** | **67%** | 3019 | 116 | **0.396 m** |
       | `v3.1-B Raw (VLM)` | 172/28 | 297/85 | 0.280 | 0.414 | 1.000 | 0 | 0% | 0 | 0 | 3.880 m |
       | **`v3.1-C HMM (VLM)`** | **40/28** | **112/85** | **0.794** | **0.782** | 0.990 | **0** | 0% | 2504 | 116 | 5.328 m |

   - **Prossimi obiettivi per `v3.1-D`:** ridurre ulteriormente i 9 nodi fantasma e i 23 archi spuri residui su `3obj`, proteggere `LocalLandmarkEstimator` dal rumore `VLM` (soglia confidenza HMM sugli update EKF) e abilitare margini robusti $\hat{g}_k - \kappa\sigma_{g_k}$ in `CLFCBFCellController` per riportare `Nav OK` verso il `100%` anche su `3obj` rumoroso.
4. **`v3.1-D` — Robust CLF-CBF, Diagnostica Web UI & Benchmark Ablation:**
   - Estendere `CLFCBFCellController` ai muri incerti ($\hat{g}_k - \kappa\sigma_{g_k}$), visualizzare in Web UI *Raw vs Filtered*, ellissi di incertezza $\Sigma_i$ e belief HMM.
   - Suite di ablation nel report Markdown: `v3.0 Esatto` vs `Noisy Raw` vs `Noisy + Isteresi` vs `Noisy + Pipeline Completa`.
