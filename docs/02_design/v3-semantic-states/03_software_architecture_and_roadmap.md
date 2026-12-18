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
| [qsr_sanitizer.py](file:///Users/lucapodavini/Projects/master-thesis/src/qsr_sanitizer.py) | **Riutilizzato** | Garantisce che `left of` e `in front of` emessi da un VLM reale formino sempre **ordini totali** (DAG privi di cicli e contraddizioni). |
| [temporal_filter.py](file:///Users/lucapodavini/Projects/master-thesis/src/temporal_filter.py) | **Riutilizzato** | Isteresi + consensus window essenziali per stabilizzare il sensore VLM reale vicino ai muri $g_k = 0$ (anti-chatter degli eventi). |
| [relational_inference.py](file:///Users/lucapodavini/Projects/master-thesis/src/relational_inference.py) | **Adattato** | Completa coppie omesse dal VLM negli ordini totali (`require_near_for_directional=False` in stanze piccole). |
| [spatial_consistency.py](file:///Users/lucapodavini/Projects/master-thesis/src/spatial_consistency.py) | **Adattato** | Riallineato alle 3 invarianze esatte del PDF (**R1**: rotazione sul posto non cambia relazioni tra oggetti che restano visibili; **R2/R3**: traslazione flippa al più 1 muro alla volta). |
| [topological_filter.py](file:///Users/lucapodavini/Projects/master-thesis/src/topological_filter.py) | **Differito** | Non necessario finché vale l'assunzione **E3** (stati connessi e oggetti distinti); rientra in gioco quando si rilassa E3 (rumore + *perceptual aliasing* / loop closure). |
| [agent_state.py](file:///Users/lucapodavini/Projects/master-thesis/src/agent_state.py) & `ActiveExplorationController` | **Sostituito** | Sostituiti dallo State Graph con archi `(muro w, rot/trans)`, esplorazione *Sweep + Probe* e navigazione *Dijkstra + Funnel*. |

---

## 3. Roadmap Incrementale in 4 Tappe

1. **Tappa 0 — Sandbox 2D Analitica (Pure Python/NumPy, zero ROS/3D):**
   * Implementare `se2_walls.py` (Slide 26–30), `Sweep + Probe` (Slide 39) e `Dijkstra + Funnel` (Slide 44).
   * Target di verifica: replicare i numeri delle Slide 40 e 46 (**2 oggetti $\to$ 7 stati, 14 archi, 42/42 coppie raggiunte; 3 oggetti $\to$ ~28 stati, ~75 archi, 60/60 coppie random**).
2. **Tappa 1 — Ambiente 3D Semplice (Camera Libera) + Oracolo GT:**
   * Collegare il core della Tappa 0 via `Local3DAdapter` / `ROS2Adapter` (Gazebo Harmonic su Ubuntu o MuJoCo/Panda3D leggero su Mac M2) a una stanza singola con 3–5 forme geometriche ben separate sul piano.
3. **Tappa 2 — Sostituzione Oracolo $\to$ `QualitativeSensor` Reale (`YOLOE` / `Qwen-VL`) + Filtri v2:**
   * Attaccare `YoloDepthSensor` e `SimpleVLMSensor` sullo stream `/camera/image_raw` attivando `IntraFrameQSRSanitizer`, `SemanticTemporalFilter` e controllo invarianze R1–R3.
4. **Tappa 3 — Contributi di Ricerca Aperti (Slide 46) & Robot Fisico:**
   * Stima online di $\hat{p}_i$ e dei muri $g_k$ dai soli eventi di *Sweep* + odometria locale (rimozione mappa nota a priori).
   * Mitigazione punti di stallo del gradiente (*vortex potential*).
   * Passaggio da camera libera a robot fisico (Gazebo con fisica $\to$ rover reale) e, se disponibile, rilassamento di **E3** (istanze duplicate / aliasing).

---

## 4. Chiarimenti da Verificare con il Prof. Palopoli

1. **Perimetro relazionale in Fase 1:** confermare che nella prima fase ci si concentra esclusivamente su relazioni planari egocentriche (`left of`, `in front of`) con oggetti separati sul piano $(x, y)$, rimandando relazioni verticali/descrittive (`on-top`) alla fase di disambiguazione multi-istanza.
2. **Stack laboratoriale IDRA Lab:** verificare se in laboratorio hanno già world/robot pronti per **ROS 2 + Gazebo Harmonic** (preferibile) o solo **ROS 1 (LIMO)**, e se i robot fisici dispongono di cinematica omnidirezionale (ruote mecanum) o differential-drive.
