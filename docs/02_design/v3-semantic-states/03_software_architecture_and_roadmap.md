# Architettura Software, Portabilità e Roadmap di Sviluppo (v3)

Questo documento definisce il pattern software scelto per evitare complessità infrastrutturale con ROS e simulatori, massimizzare la velocità di sviluppo su macOS M2 e mantenere portabilità totale verso ROS 2, Gazebo e robot reali.

---

## 1. Principi Ingegneristici: Core Python Puro + Hexagonal Architecture

1. **Linguaggio unico: 100% Python (`NumPy` / `SciPy` / `NetworkX`).**
   * Tutti i modelli percettivi (`YOLOE`, `Depth-Anything`, `Qwen-VL`, `mlx-vlm`, `vLLM`, `DINOv2`) vivono in Python.
   * La matematica dei muri di Palopoli ($n = 2\text{--}10$ oggetti, `softmin`, differenze finite su 3 variabili $(x, y, \theta)$, Dijkstra su $<200$ nodi) richiede $< 0.2\text{ ms}$ per step in NumPy: usare C++ non porterebbe benefici reali e moltiplicherebbe i tempi di debug.
2. **Separazione netta tramite *Ports & Adapters* (Zero ROS nel Core):**
   * Il pacchetto core non importa **mai** `rclpy`, `rospy`, Gazebo o Panda3D.
   * Tutta la logica (muri analitici, *Sweep*, *Probe*, *Funnel*, filtri QSR) è **sincrona e deterministica** a livello di API: dato `(pose, image, dt)`, restituisce `(vx, vy, omega)`.

```text
                ┌────────────────────────────────────────────────┐
                │          CORE PYTHON PURO (0% ROS)             │
                │  • se2_walls.py (g_k, softmin, Funnel)         │
                │  • explorer.py (Mapping, Sweep, Probe)         │
                │  • navigator.py (Dijkstra + Funnel)            │
                │  • filters/ (Sanitizer, Temporal, Inference)   │
                │  • sensors/ (Oracle, YoloDepth, QwenVL)        │
                └───────────────────────┬────────────────────────┘
                                        │
                       Porte minime (`RobotEnv`):
                       • get_pose() -> (x, y, theta)
                       • get_image() -> np.ndarray
                       • send_vel(vx, vy, omega)
                                        │
       ┌────────────────┬───────────────┴───────────────┬────────────────┐
       ▼                ▼                               ▼                ▼
[Sim2DAdapter]   [Local3DAdapter]                 [ROS2Adapter]    [ROS1Adapter]
(NumPy 2D,       (MuJoCo o Panda3D                (Gazebo Harmonic (solo se LIMO
 1000x speed      nativo su Mac M2,                su Ubuntu/NoVNC  in lab usano
 per unit test)   zero Docker/ZMQ)                 o robot ROS 2)   ROS 1 Noetic)
```

### Gestione ROS 1 vs ROS 2 & Cinematica Robot Reali (LIMO)
* **Target principale:** **ROS 2 (Jazzy / Humble)** come thin wrapper (`~80` righe con `rclpy`, QoS `BEST_EFFORT(1)` su immagini, `LatestFrameSlot` atomico a 1 slot per eventuali VLM lenti). Se in laboratorio i robot **LIMO** usano ROS 1 Noetic, basta scrivere un `ros1_adapter.py` equivalente (`rospy`) lasciando invariato il 100% del core.
* **Camera libera vs Robot fisico:** in Fase 1 un micro-nodo ponte integra `/cmd_vel` $(v_x, v_y, \omega)$ e teletrasporta la camera cinematica; in Fase 2 lo stesso `/cmd_vel` pilota direttamente il robot.
* **Nota cinematica LIMO:** il *Funnel* assume moto omnidirezionale $(v_x, v_y, \omega)$ (Slide 43). Se il robot fisico è non-olonomo (*differential-drive* senza ruote mecanum), la conversione $(v_x, v_y) \to (v, \omega)$ viene confinata interamente dentro l'adapter hardware.
* **Astrazione hardware inferenza:** `BackendFactory` seleziona da YAML il backend VLM/detector (`MPS` / `mlx-vlm` su Mac M2, `CUDA` su Colab, `TensorRT` + `vLLM` HTTP server in container `Apptainer` su cluster SLURM).

---

## 2. Audit di Riuso dei Moduli Esistenti (da `v2` a `v3`)

| Modulo `v2` (`src/`) | Stato in `v3` | Ruolo previsto nella nuova architettura |
| :--- | :---: | :--- |
| [qsr_sanitizer.py](../../../src/qsr_sanitizer.py) | **Riutilizzato** | Garantisce che `left of` e `in front of` emessi da un VLM reale formino sempre **ordini totali** (DAG privi di cicli e contraddizioni). |
| [temporal_filter.py](../../../src/temporal_filter.py) | **Riutilizzato** | Isteresi + consensus window essenziali per stabilizzare il sensore VLM reale vicino ai muri $g_k = 0$ (anti-chatter degli eventi). |
| [relational_inference.py](../../../src/relational_inference.py) | **Adattato** | Completa coppie omesse dal VLM negli ordini totali (`require_near_for_directional=False` in stanze piccole). |
| [spatial_consistency.py](../../../src/spatial_consistency.py) | **Adattato** | Riallineato alle 3 invarianze esatte del PDF (**R1**: rotazione sul posto non cambia relazioni tra oggetti che restano visibili; **R2/R3**: traslazione flippa al più 1 muro alla volta). |
| [topological_filter.py](../../../src/topological_filter.py) | **Differito** | Non necessario finché vale l'assunzione **E3** (stati connessi e oggetti distinti); rientra in gioco quando si rilassa E3 (rumore + *perceptual aliasing* / loop closure). |
| [agent_state.py](../../../src/agent_state.py) & `ActiveExplorationController` | **Sostituito** | Sostituiti dallo State Graph con archi `(muro w, rot/trans)`, esplorazione *Sweep + Probe* e navigazione *Dijkstra + Funnel*. |

---

## 3. Roadmap Incrementale (`v3.0` / `v3.1` / `v3.2`)

Per la formalizzazione completa dei fix matematici, delle decisioni architetturali e dei riferimenti bibliografici si vedano [04_sstates_critical_analysis_and_v3_design.md](04_sstates_critical_analysis_and_v3_design.md) e [ADR 011 — `v3.0` vs `sstates` (Prof. Palopoli)](../../03_decisions/011_v3_semantic_states_vs_sstates_prototype.md).

### `v3.0` — Core Esagonale, Controllo CLF-CBF-QP, Esplorazione Attiva & Panda3D GT Demo (release corrente)
1. **Isolamento & Ports/Adapters (`src/v3/`):**
   * 6 protocolli espliciti in `src/v3/ports.py` (`RobotEnv`, `OracleGeometryProvider`, `QualitativeSensor`, `StateResolver`, `CellController`, `Explorer`).
   * Convenzione unica **ROS REP-103** nel core; conversione Panda3D confinata in `src/v3/adapters/panda3d_env.py`.
   * Zero modifiche a `src/*.py` e regressione 177/177 `v2`.
2. **Fix Matematici & Simbolici:**
   * `se2_cells.py`: distanze lisce esatte ($g_i^{\max}, g_i^{\min}, g_i^\pm, h_{ab}^L, h_{ab}^F$), esclusione liscia *soft-max* $e_j(x)$ dinamica e metrica Riemanniana su $SE(2)$.
   * `walls.py`: deduzione puramente simbolica da $z_0 \triangle z_1$ e verifica R1–R3 non distruttiva.
   * `graph.py`: `StateGraph` $O(1)$ con `NodeID` disaccoppiato da `View`, `StateResolver` pluggable (`ExactViewResolver` + `AliasingAwareResolver`) e telemetria streaming JSONL.
3. **Controllo Sicuro & Esplorazione Autonoma:**
   * `controllers.py`: `FaceTargetedFunnel` e `CLFCBFCellController` (QP SLSQP olonomo e differential-drive con `vy=0`, CBF dure su ostacoli anche fuori FOV e pareti).
   * `explorer.py`: `SweepAndProbe` (baseline fedele alle slide con guardia collisioni) e `ActiveFrontierExplorer` (autonomo senza `star_vertices`, guidato da frontiere di fibra $S^1$, *order-type gap* e utilità informativa).
4. **Valutazione GT, Panda3D & Relazione:**
   * `gt_graph.py`: Reachable Free-Space GT State Graph (con *tight bounds* automatici sulla regione attiva e risoluzione convergente `n_xy=140, n_theta=72`) e metriche P/R/F1 separate per archi di visibilità vs relazioni.
   * `oracle_explorer.py`: `OracleUpperBoundExplorer` isolato e usato **esclusivamente per benchmark** (zero dipendenze dai moduli core *metric-free*) per quantificare il divario di efficienza tra approccio metrico-oracolo e approccio 100% *metric-free*.
   * Mappe dedicate `config/v3_room_2obj.yaml` e `config/v3_room_3obj.yaml`, diagnostico `occlusion_3d=False/True`, bridge live WebSocket, CLI `scripts/run_v3_cli.py`, Web Dashboard interattiva `scripts/run_v3_web_visualizer.py` e report Markdown raggruppato `docs/04_thesis_report/v3_baseline/report.md` (`scripts/build_v3_report.py`) con figure didattiche ed empiriche nello stile IDRA/Palopoli.

### `v3.0.1` — Baseline Solida, GT Matematico Esatto, Replay per Sotto-Task, CLI Unificata & Report MD (completata)
* **Configurazione globale YAML per dominio:** `config/v3_sensor.yaml`, `v3_controllers.yaml`, `v3_scenarios.yaml`, `v3_benchmarks.yaml`, `v3_web.yaml`, `v3_report.yaml`, caricati da `src/v3/config.py` (zero parametri hardcoded duplicati).
* **GT Matematico Esatto & Metriche Pesate:** `src/v3/exact_gt.py` (arrangiamento planare + fibra $S^1$ analitica, zero errori di discretizzazione su griglia) con fallback griglia in `gt_graph.py` per `occlusion_3d=True`, più copertura pesata su area 2D (`m²`), volume $SE(2)$ (`m²·rad`) e misura degli archi.
* **Esploratori *metric-free* avanzati & pulizia codice:** `src/v3/exploration_utils.py` condivisa tra `explorer.py` (`SweepAndProbe`, `ActiveFrontierExplorer`) e `explorers_advanced.py` (`LandmarkOrbit`, `UnexploredPort`, `TopometricNBV` fino a 10 oggetti). Scenari unificati in `src/v3/scenarios.py`, factory/cache LRU/formatters in `src/v3/runtime.py`, zero `assert` runtime in `src/v3/`.
* **CLI headless unificata & Replay per sotto-task:** `src/v3/cli.py` (`scripts/run_v3_cli.py`) con sottocomandi `run`, `benchmark`, `runs list/rename` e `report`. Ogni run viene salvata in `log/v3_runs/<label>__<timestamp>/` (`manifest.json` + `events.jsonl.gz` compresso adattivo + checkpoint iniziale per ogni sotto-task `explore`, `nav_1..nav_k`), rinominabile preservando il timestamp.
* **Web UI a 2 schede & payload delta:** Tab 1 (*Esplorazione & Navigazione*) con toggle **`Live | Replay`** (scrubber, play/pause, selezione sotto-task, rinomina run e ispezione geometrica su `/api/replay/*`); Tab 2 (*Laboratorio Movimenti Isolati*) su grafo completo esatto (`320×320`, bordi vettoriali, transizioni animate e payload delta). Linguaggio naturale italiano + formula unificato tra Web e Report.
* **Report Markdown raggruppato per run/suite:** `src/v3/reporting.py` (`scripts/build_v3_report.py`) genera `docs/04_thesis_report/v3_baseline/report.md`, `figs/<group>/` e `report_manifest.json` garantendo che grafici e tabelle correlati di ogni gruppo provengano dalla stessa run/suite nominata.

### `v3.1` — Distacco dal World Frame, Incertezza, Filtri `v2` Snelli & Robust CLF-CBF
Il piano dettagliato (audit dei filtri di `study/non-deterministic-demo`, bordi non deterministici, loop closure e confronto CV leggera vs VLM) è documentato in [05_v31_uncertainty_filtering_and_perception_plan.md](05_v31_uncertainty_filtering_and_perception_plan.md). Sequenza in 4 sotto-fasi:
* **`v3.1-A` (World-frame detachment):** `LocalOdometry` relativa (`odom` con deriva configurabile), `LocalRangeSensor` per CBF ostacoli e stima locale $(\hat{p}_i, \Sigma_i)$ dei landmark/muri dai soli eventi (sensore ancora esatto, 0 collisioni).
* **`v3.1-B` (Modello di rumore):** `NoisyQualitativeSensor` configurabile via `config/v3_noise.yaml` (*miss*, *hallucination*, *swap* vicino ai muri $h^L/h^F \approx 0$, omissioni, bassa frequenza 2–5 Hz, `occlusion_3d=True`).
* **`v3.1-C` (Pipeline filtri `v3` + HMM):** `QSRSanitizerV3` (antipodali/DAG) → `TransitiveClosureV3` → `TemporalHysteresisFilterV3` (4 stati + finestra scorrevole) → gating **R1–R3** → `BayesianStateResolver` (HMM snello su errori atomici + pruning archi spuri).
* **`v3.1-D` (Controllo robusto & ablation):** margini $\hat{g}_k - \kappa\sigma_{g_k}$ in `CLFCBFCellController`, diagnostica Web UI (*Raw vs Filtered*, ellissi $\Sigma_i$, belief HMM) e benchmark ablation `C0` vs `Noisy Raw` vs `Isteresi` vs `Pipeline Completa`.
* **Ponte verso `v3.2` (CV vs VLM):** come dettagliato in [02_perception_and_vlm_strategy.md](02_perception_and_vlm_strategy.md) e §4 di [05_v31_uncertainty_filtering_and_perception_plan.md](05_v31_uncertainty_filtering_and_perception_plan.md), il protocollo `QualitativeSensor` consente il confronto diretto `C0 (Oracle)` vs `C2 (CV leggera: YOLOE + Depth-Anything-V2-Small)` vs `C3 (VLM compatto)`.

### `v3.2` — Rilassamento E3 (Aliasing / Loop Closure), Oggetti Multipli & Robot Reali
* Connessione di `TopologicalBayesFilter` dietro il protocollo `StateResolver` per gestire *perceptual aliasing* e istanze duplicate (disambiguazione via *order type* e descrizioni VLM).
* Adapter sottile `ROS2Adapter` (`rclpy` per Gazebo Harmonic / rover fisici IDRA Lab) e validazione su piattaforma reale (LIMO omnidirezionale o differential-drive sfruttando il supporto `kinematics="diff_drive"` già validato in `v3.0`).

---

## 4. Chiarimenti da Verificare con il Prof. Palopoli

1. **Perimetro relazionale in Fase 1:** confermare che nella prima fase ci si concentra esclusivamente su relazioni planari egocentriche (`left of`, `in front of`) con oggetti separati sul piano $(x, y)$, rimandando relazioni verticali/descrittive (`on-top`) alla fase di disambiguazione multi-istanza.
2. **Stack laboratoriale IDRA Lab:** verificare se in laboratorio hanno già world/robot pronti per **ROS 2 + Gazebo Harmonic** (preferibile) o solo **ROS 1 (LIMO)**, e se i robot fisici dispongono di cinematica omnidirezionale (ruote mecanum) o differential-drive.
