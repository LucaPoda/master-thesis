# Strategia Percettiva, Modelli VLM e Architettura Multi-Rate (v3)

Questo documento raccoglie le analisi progettuali su percezione visiva, vocabolari, latenze e compromessi edge/server emerse durante la progettazione del layer percettivo reale: distingue chiaramente il **setup minimale a breve termine (v3 Fase 1)** dall'**architettura completa multi-rate asincrona** per ambienti complessi.

---

## 1. Setup Minimale a Breve Termine (v3 Fase 1 — Scene Controllate, Oggetti Distinti)

In accordo con l'impostazione concordata per la prima fase di tesi (una singola stanza con $n \approx 2\text{--}6$ oggetti geometricamente ben distinguibili e unici per tipo), **non servono** in prima battuta né visual embedding (`DINOv2`) né Re-ID a lungo termine né backend GTSAM 3D completi.

### 1.1 Interfaccia `QualitativeSensor`
Tutto il layer percettivo espone un unico contratto minimale, sincrono e disaccoppiato dall'algoritmo di navigazione:

```python
@dataclass(frozen=True)
class QualitativeObservation:
    visible: frozenset[str]
    left_order: tuple[str, ...]   # permutazione sinistra -> destra (bearing)
    front_order: tuple[str, ...]  # permutazione vicino -> lontano (distanza)
```

Dietro questa interfaccia sono confrontabili **due backend leggeri**:
1. **`YoloDepthSensor` (20–30 Hz, ideale per debug reattivo di *Sweep/Probe/Funnel*):**
   * `YOLOE-11s` (modalità *text-prompted* con i 3–6 nomi esatti degli oggetti, segmentation head rimossa per massimizzare gli FPS).
   * `left_order` derivato direttamente dai centri orizzontali $u_x$ delle bounding box (con micro-deadzone in pixel).
   * `front_order` derivato dalla profondità relativa mediana estratta da **`Depth-Anything-V2-Small`** (~5–15 ms).
2. **`SimpleVLMSensor` (2–5 Hz, paradigma puro *"VLM as a qualitative sensor"*):**
   * Modello VLM compatto (`Qwen3-VL-2B-Instruct`, `Qwen2.5-VL-3B-Instruct`, o `FastVLM-1.5B`) eseguito via `mlx-vlm` 4-bit su Apple Silicon M2 oppure `vLLM` / `transformers` su GPU NVIDIA.
   * Guided JSON Decoding su schema ristretto (`visible`, `left_to_right`, `near_to_far`).
3. **Debounce sui muri:** in prossimità di un muro ($g_k \approx 0$), `2–3` frame consecutivi coerenti (o deadzone sulle coordinate) prevengono lo sfarfallio spurio dell'evento `z_t != z_{t+1}`.

---

## 2. Scelta dei Vocabolari: Chiuso vs Open-Vocabulary

Quando si estenderà il sistema oltre il nucleo minimo `left of / in front of`, la strategia ottimale separa nettamente oggetti, relazioni e descrizioni:

| Elemento | Strategia | Motivazione |
| :--- | :--- | :--- |
| **Classi Detector (`YOLOE`)** | **Curated Vocabulary** (~80–120 classi in YAML via RepRTA) | Zero overhead a runtime (embedding testuali fusi nei pesi conv $1\times 1$), evita il rumore delle ~4.500 classi *prompt-free*, ma copre tutti i veri landmark indoor assenti in COCO (`desk`, `whiteboard`, `door`, `bookshelf`, `lamp`, `mug`). |
| **Relazioni (`VLM`)** | **Vocabolario Chiuso** (~15 predicati) | Indispensabile per stabilità di `IntraFrameQSRSanitizer`, `RelationalInferenceEngine` e `weighted_idf_jaccard`: i 9 predicati QSR (`left`, `right`, `front`, `back`, `on-top`, `on-bottom`, `over`, `under`, `near`) + ~6 predicati fisici invarianti (`inside`, `contains`, `attached-to`, `leaning-against`, `facing`, `part-of`). |
| **Identità Istanze (`VLM`)** | **Breve `description` testuale aperta** (10–15 parole) | Estratta dallo stesso VLM *solo la prima volta* che incontra una nuova traccia (`needs_description: true`); invariante a luce/angolo, disambigua istanze della stessa classe (*"black mesh office chair"* vs *"red wooden chair"*) e abilita future query in linguaggio naturale. |

---

## 3. Architettura Multi-Rate Asincrona per Scene Complesse (Estensione v3-Full)

Se in una fase successiva si rilassano le assunzioni (movimenti rapidi + VLM pesanti + istanze duplicate + loop closure), il sistema non può girare in modo sincrono a 1 Hz perché una rotazione a $60^\circ/\text{s}$ sposterebbe il FOV di $60^\circ$ tra un frame e il successivo, rompendo il tracking.

### 3.1 I 3 Livelli Disaccoppiati + Join su `kf_id`
1. **Layer 1 — Fast Perception & Trigger (20–30 Hz):**
   * `YOLOE-11s` (bbox-only) + `BoT-SORT` (`with_reid=False`, camera motion compensation tramite rotazione odometrica $\Delta R$ invece che optical flow su CPU).
   * Mantiene i `local_track_id` temporanei attraverso occlusioni brevi (Kalman 8D + matching a 2 stadi di ByteTrack).
   * Emette `KeyframePacket` su **OR di 3 trigger** (con gate anti-motion-blur): (i) cambio oggetti visibili, (ii) cambio di relazioni 2D grossolane su centroidi/aree per $\ge 3$ frame consecutivi (cattura il caso del robot che orbita attorno agli stessi 2 oggetti!), (iii) soglia odometrica $\Delta d / \Delta \psi$.
2. **Layer 2 — Asynchronous Semantic Reasoning (1–5 Hz su coda elastica `maxlen=8`):**
   * Riceve immagine **con Set-of-Mark (SoM)** (`local_track_id` disegnati sui box, lato lungo max `672–768 px`).
   * Produce un grafo **puramente locale** su `local_track_id`: classe canonica, `description` (solo per nuove tracce), **`proximity_groups`** (cluster espansi automaticamente in coppie `near` complete per evitare il sotto-campionamento $O(N^2)$ nel gate di `RelationalInferenceEngine`) e relazioni chiuse.
   * La coda elastica permette di accumulare keyframe nitidi durante rotazioni rapide e smaltirli nei tratti rettilinei senza bloccare il Layer 1.
3. **Layer 3 — Visual & Contextual Re-ID (Event-Driven, parallelo a Layer 2):**
   * **`DINOv2 ViT-S/14-reg`** (384-dim) eseguito **in un unico batch** sui crop **puliti** (senza overlay SoM, +10% padding) + sull'immagine intera (descrittore globale di vista).
   * Mantiene un buffer **Top-$K$ ($K=5$) multi-vista** per oggetto (selezionato per qualità e diversità angolare $\ge 20^\circ$).
   * **Risoluzione ciclo uovo-gallina (`local_track_id` $\to$ `global_obj_id`):** dopo il join su `kf_id`, i due rami convergono nel nodo SLAM che applica `bayes_filter.predict(action)` per ottenere il prior topologico e risolve l'associazione 1-a-1 (Algoritmo Ungherese) combinando visual embedding, `text_emb` della descrizione, vicinato relazionale e prior bayesiano.
   * **Bonus Embedding Unificati (senza training GNN):** concatenazione pesata L2-normalizzata per **Unified Object Embedding** (DINOv2 + `bge-small` descrizione + 1-hop pooling dei vicini) e **Unified Scene/State Embedding** (DINOv2 immagine intera + pooling IDF dei nodi) a supporto di `TopologicalBayesFilter`.

---

## 4. Profilo di Latenza Atteso & Matrice di Ablation Modelli

| Stadio / Modello | Frequenza | Mac M2 (`MPS` / `MLX 4-bit`) | Colab T4/L4 (`CUDA`) | SLURM A100 (`TRT` / `vLLM BF16`) |
| :--- | :---: | :---: | :---: | :---: |
| `YOLOE-11s` (det-only) + `BoT-SORT` | 25–30 Hz | 19–30 ms | 7–11 ms | 3–5 ms |
| `DINOv2 ViT-S/14-reg` (batch 6 crop + full) | 1–3 Hz | 15–25 ms | 5–8 ms | 3–5 ms |
| `Depth-Anything-V2-Small` (opzionale C2) | 15–30 Hz | 15–22 ms | 6–9 ms | 3–5 ms |
| VLM Edge (`Qwen3-VL-2B` / `FastVLM-1.5B`) | 1–5 Hz | 250–600 ms | 120–220 ms | 80–150 ms |
| VLM Heavy (`Qwen2.5-VL-7B`) | 0.5–2 Hz | 1200–2500 ms | 450–800 ms | 300–550 ms |
| QSR Sanitizer + Inference + Bayes Filter | Keyframe | 2–6 ms | 1–4 ms | 1–3 ms |

### Matrice Sperimentale Prevista (Trade-off Qualità vs Costo Edge)
* **C0 (Oracle GT):** limite superiore teorico senza rumore percettivo.
* **C1 (Minimal):** `YOLOE + DINOv2`, zero relazioni.
* **C2 (Edge Zero-VLM):** `YOLOE + Depth-Anything-V2-Small` (relazioni puramente geometriche ad alta frequenza).
* **C3 (Edge Target VLM):** `Qwen3-VL-2B` o `FastVLM-1.5B` (4-bit).
* **C4 (Upper-Bound VLM):** `Qwen2.5-VL-7B` / `Qwen3-VL-8B` (valuta quanto un modello grande migliori davvero rispetto a un 2B su task topologici).

---

## 5. Idea Futura: Stima di Profondità Relativa via Parallasse da Movimento (Stereo Temporale)

Per ridurre alla radice la debolezza strutturale della percezione monoculare sulla relazione `in_front_of` ($\tau_{ab}$), quando si integrerà il layer percettivo reale (`v3.2`) è prevista una tecnica di **stereo temporale / *motion parallax*** che simula una camera stereo sfruttando lo spostamento del robot stesso:

* **Principio (scena statica, 2 osservazioni ravvicinate):** dati due frame consecutivi separati da uno spostamento noto tramite odometria locale a breve termine $(\Delta x, \Delta y, \Delta\theta)$, dopo aver compensato la rotazione $\Delta\theta$ si confrontano i bearing $(\varphi_i^{(1)}, \varphi_i^{(2)})$ di ciascun oggetto rilevato da `YOLOE`/VLM. A parità di componente laterale dello spostamento $\Delta s \sin\psi_i$, gli oggetti più vicini subiscono uno spostamento angolare maggiore nell'immagine ($\Delta\varphi_i \propto \frac{\Delta s \sin\psi_i}{\rho_i}$), permettendo di ordinare chi è davanti a chi (o di triangolare una stima locale $\hat{\rho}_i$).
* **Coerenza con il paradigma *metric-free*:** la stima $\hat{\rho}_i$ (e l'eventuale triangolazione dei due raggi) è **puramente effimera**: vive solo il tempo necessario a produrre il segno qualitativo `in_front_of` ($\tau_{ab}$) nel layer percettivo e viene immediatamente scartata. Non introduce **zero centroidi persistenti** né SLAM metrico globale nel runtime di navigazione.
* **Benefici diretti per QSR e filtro bayesiano:**
  * abbatte il tasso di flip $\epsilon_F$ e la banda d'incertezza $\Delta_F$ del muro `in_front_of`, avvicinando la sua affidabilità a quella di `left_of`;
  * riduce drasticamente gli **errori sistematici correlati** tipici della profondità monoculare/VLM (es. confondere un oggetto piccolo vicino con uno grande lontano);
  * può essere raccolta **gratis** durante le traslazioni del *Fast Tour*, oppure invocata come micro-manovra attiva (*"peek" laterale* di `20–40 cm`) solo quando una coppia relazionale risulta ambigua.
* **Tre vincoli operativi per il robot reale:**
  1. **Componente trasversale obbligatoria:** rotazioni pure sul posto e traslazioni esattamente lungo la linea di vista producono parallasse nulla (serve un piccolo arco o spostamento con componente laterale rispetto agli oggetti).
  2. **Baseline minima vs jitter dei box / drift:** con spostamenti di `3–5 cm` la parallasse è sommersa dal rumore dei bounding box di `YOLOE`; una baseline di circa **`20–40 cm`** su una finestra di **`0.5–1.5 s`** massimizza il rapporto segnale/rumore mantenendo trascurabile la deriva odometrica locale.
  3. **Data association tra i due frame:** richiede corrispondenza certa dell'identità dell'oggetto tra $t_1$ e $t_2$ (immediata con classi uniche in Fase 1; gestita dai `local_track_id` di `BoT-SORT` con istanze duplicate).
