# Semantic States: SLAM Metric-Free su Scene Graph — Bozza Capitolo Tesi (`v3.0`)

> **Come leggere e aggiornare questo documento:** questa è la bozza strutturata del capitolo di riferimento per la baseline esatta **`v3.0`** del framework *Semantic States* (IDRA Lab, DISI — Università di Trento). La prosa spiegativa (Capitoli 1–7) risiede fuori dai blocchi `<!-- AUTO-SECTION:... -->` e viene **preservata integralmente** ad ogni riesecuzione di `scripts/build_v3_report.py --group all`. Tutte le figure e tabelle empiriche vengono invece rigenerate in modo riproducibile a partire dalla stessa suite tracciata in `report_manifest.json`.
>
> Per il confronto tecnico riga-per-riga tra questa implementazione (`src/v3/`) e il prototipo iniziale del Prof. Palopoli (`sstates`), consultare **[ADR 011](../../03_decisions/011_v3_semantic_states_vs_sstates_prototype.md)**.

---

## 1. Introduzione: dal Metric SLAM agli Stati Semantici

Nello SLAM classico (*Simultaneous Localization and Mapping*), la mappa è un oggetto geometrico continuo (nuvola di punti, *occupancy grid*, pose metriche dei landmark). Questo approccio porta con sé tre problemi strutturali: la **deriva** odometrica, il costo della *loop closure* nello spazio metrico e una memoria che cresce linearmente con la dimensione fisica dell'ambiente. Inoltre, la semantica (cosa sono gli oggetti e come sono disposti) viene spesso aggiunta solo *a posteriori* sopra una geometria già ricostruita.

Il paradigma **Semantic States** (*Metric-Free SLAM on Scene Graphs*) ribalta questo punto di vista:

1. **La mappa è un grafo di stati semantici**, non di coordinate: ogni nodo descrive *che cosa vede il robot* e *in quale relazione spaziale egocentrica* si trovano gli oggetti visibili, non *dove si trova* in coordinate cartesiane.
2. **Esplorazione e pianificazione sono simboliche:** il robot sceglie quale transizione qualitativa compiere (*"gira finché vedi B"*, *"spostati finché A passa davanti a B"*), affidandosi a primitive event-triggered invece che a traiettorie metriche globali.
3. **La geometria serve solo quando necessario (e localmente):** un controllo locale liscio guida il robot in sicurezza attraverso i confini tra stati senza collisioni.
4. **Perché oggi?** Negli anni '90 la navigazione qualitativa (Levitt & Lawton, 1990; Schlieder, 1993; Kuipers, 2000) era frenata dall'inaffidabilità del riconoscimento dei landmark. Oggi i **Vision-Language Models (VLM)** riconoscono singoli oggetti distinti e relazioni qualitative tra di essi.

L'idea si ispira agli **Aspect Graphs** della Computer Vision (Koenderink & van Doorn, 1979): lo spazio dei punti di vista viene partizionato in regioni dove la vista è qualitativamente identica; i nodi del grafo sono le viste, gli archi sono gli *eventi visivi* che accadono attraversando una superficie critica. Qui, al posto dei contorni di un oggetto 3D noto a priori, il robot osserva un grafo semantico dentro un cono limitato e **costruisce il grafo esplorando**.

Per consolidare una base scientificamente rigorosa prima di introdurre il rumore reale dei sensori, il progetto segue una roadmap incrementale:

- **`v3.0` (questo capitolo — baseline esatta):** sensore qualitativo privo di rumore, modelli analitici lisci su $SE(2)$, esploratori autonomi *metric-free*, controllo sicuro CLF-CBF-QP, integrazione **Panda3D** e diagnostico delle occlusioni 3D.
- **`v3.1` (step successivo):** introduzione dell'incertezza del sensore, *flickering*, filtri temporali/bayesiani e stima online dei muri.
- **`v3.2`:** front-end **Computer Vision / VLM** reale su immagini RGB da simulatore e robot fisico.

---

## 2. Formulazione del Problema: Sensore, Relazioni e Stati Semantici

### 2.1 Sistema di Coordinate e Modello del Sensore

Tutto il core matematico `src/v3/` adotta lo standard robotico **ROS REP-103**: `+X` in avanti, `+Y` a sinistra e orientamento $\theta \in (-\pi, \pi]$ misurato in radianti in senso antiorario rispetto a `+X`. La posa del robot sul piano è quindi $x = (q, \theta) \in SE(2) = \mathbb{R}^2 \times S^1$, con posizione $q = (x_q, y_q)$ e direzione di vista $\theta$.

Il sensore visivo è modellato come un **cono troncato** nel frame solidale al robot (`+X_r` asse ottico):

$$S = \left\{(\rho\cos\varphi,\, \rho\sin\varphi) : r_{\min} \le \rho \le r_{\max},\; |\varphi| \le \alpha\right\}$$

Nella configurazione di riferimento (`config/v3_sensor.yaml`) si ha $r_{\min} = 1.0\,\text{m}$, $r_{\max} = 4.2\,\text{m}$ e semi-apertura $\alpha = 45^\circ$. Un oggetto in posizione $p_i$ è **visibile** ($i \in \mathcal{V}(x)$) se e solo se cade nell'anello di distanza $[r_{\min}, r_{\max}]$ e dentro l'apertura angolare $[-\alpha, +\alpha]$. Come mostrato in Figura 1A, un oggetto troppo vicino (`I`), troppo lontano (`G`) o laterale (`H`) non viene rilevato.

### 2.2 Relazioni Egocentriche e Regole di Transizione R1–R3

Dalla posa $x$, l'osservazione qualitativa è la coppia $z(x) = (\mathcal{V}(x), \mathcal{R}(x))$, dove $\mathcal{V}(x)$ è l'insieme degli oggetti visibili e $\mathcal{R}(x)$ raccoglie due relazioni binarie **egocentriche** (dipendono cioè dal punto di vista del robot, non da assi globali):

- **Sinistra / Destra (`left_of`):** $a$ è **a sinistra di** $b$ ($a <^L b$) se l'angolo di bearing di $a$ nel frame della camera è maggiore di quello di $b$. Matematicamente equivale al segno del prodotto vettoriale 2D:
  $$\sigma_{ab}(q) = \operatorname{sgn}\!\big((p_b - p_a)\times(q - p_a)\big) \in \{-1, 0, +1\}, \qquad a <^L b \iff \sigma_{ab} = -1$$
- **Davanti / Dietro (`in_front_of`):** $a$ è **davanti a** $b$ ($a <^F b$) se $a$ è più vicino al robot di $b$ (confrontando i quadrati delle distanze per evitare radici quadrate):
  $$\tau_{ab}(q) = \operatorname{sgn}\!\big(\|q - p_b\|^2 - \|q - p_a\|^2\big) \in \{-1, 0, +1\}, \qquad a <^F b \iff \tau_{ab} = +1$$

Fatto geometrico cruciale: **$\sigma_{ab}$ e $\tau_{ab}$ dipendono soltanto dalla posizione $q$**, non dall'orientamento $\theta$. Le due curve in cui si annullano dividono il piano in 4 quadranti (Figura 1B): la **retta passante per $p_A$ e $p_B$** ($\sigma_{AB}=0$, confine *Sinistra/Destra*) e l'**asse mediano perpendicolare** al segmento $p_A p_B$ ($\tau_{AB}=0$, confine *Davanti/Dietro*).

Da questa struttura discendono le tre **regole di punto di vista** (Figura 1C):
- **R1 (rotazione sul posto):** variando $\theta$ a $q$ fisso, gli oggetti entrano o escono dal cono, ma le relazioni tra gli oggetti che restano visibili **non possono mai cambiare**.
- **R2 (attraversamento della retta $p_a p_b$):** possibile solo per traslazione mentre $a$ e $b$ sono entrambi visibili; inverte **soltanto** `left_of(a,b)`.
- **R3 (attraversamento dell'asse mediano):** possibile solo per traslazione mentre $a$ e $b$ sono entrambi visibili; inverte **soltanto** `in_front_of(a,b)`.

![Cono di visione, relazioni egocentriche e regole R1-R3](figs/concepts_and_geometry/fig1_cone_and_relations.png)
*Figura 1 — (A) Cono troncato di percezione in convenzione ROS REP-103. (B) Partizione del piano nei 4 quadranti relazionali definiti dalla retta $AB$ (Sinistra/Destra) e dall'asse mediano (Davanti/Dietro) nello scenario reale `2obj`. (C) Schema delle tre regole fondamentali di transizione R1, R2 ed R3.*

### 2.3 Definizione di Stato Semantico, Sezioni e Fibra $S^1$

> **Definizione.** Due pose $x, x' \in SE(2)$ sono equivalenti ($x \sim x'$) se producono la stessa osservazione $z(x) = z(x')$. Uno **stato semantico** è una *componente connessa* di una classe di equivalenza $[x] \subset SE(2)$.

Poiché $z$ è costante a tratti, gli stati **partizionano** lo spazio tridimensionale $(x, y, \theta)$ in volumi chiusi delimitati da superfici critiche. Se due regioni *disconnesse* producono la stessa vista $z$, esse costituiscono due nodi distinti (**perceptual aliasing**): per questo il nostro `StateGraph` disaccoppia sempre l'identificativo topologico `NodeID` dall'osservazione `View`.

Per visualizzare un volume 3D in $SE(2) = \mathbb{R}^2 \times S^1$ si usano due tagli complementari (Figura 2):
- **Sezione a orientamento fisso $\theta$ (*slice*):** si blocca $\theta$ e si colorano tutte le posizioni $(x, y)$ per stato. Confrontando $\theta_1 = 30^\circ$ (Figura 2A) e $\theta_2 = 110^\circ$ (Figura 2B) si nota che gli stessi stati (`a`, `b`, `f`, ecc.) **ruotano e si deformano** nello spazio: uno stato semantico *non* è un semplice prodotto cartesiano $\text{regione}\times\text{intervallo}$, bensì un volume *twisted* in $SE(2)$.
- **Fibra $S^1$ a posizione fissa $q^*$:** si blocca la posizione $q^*$ e si ruota il robot di $360^\circ$ (Figura 2C). Ogni oggetto in range compare su un arco angolare ampio esattamente $2\alpha = 90^\circ$, centrato sulla propria direzione $\varphi_i(q^*)$. La ruota mostra immediatamente tutti gli stati raggiungibili per sola rotazione (archi neri R1) e rappresenta esattamente il pannello laterale del **Laboratorio Movimenti Isolati (Tab 2)** della nostra Web UI.

![Sezioni SE(2) a orientamento fisso e fibra S1](figs/concepts_and_geometry/fig2_slices_and_fibre.png)
*Figura 2 — Scenario reale `2obj` (`A=(-0.9, 0.3)`, `B=(0.9, 0.9)`). (A, B) Partizioni vettorizzate del piano a $\theta_1 = 30^\circ$ e $\theta_2 = 110^\circ$ generate con la stessa palette della Web UI. (C) Ruota della fibra $S^1$ a posizione fissa $q^*=(0.0, -1.6)\,\text{m}$, con gli archi esterni di visibilità di `A` e `B` ampi $2\alpha=90^\circ$.*

---

## 3. Grafo degli Stati, Muri Analitici e Approssimazione Liscia

Ogni transizione tra due stati adiacenti corrisponde all'attraversamento di una faccia condivisa nel volume $SE(2)$. Nel **grafo degli stati** (Figura 3A, stile IDRA/Palopoli):
- i **nodi** sono gli stati semantici (ordinati per numero di oggetti visibili: stato vuoto `∅` in basso, singoli `{A}`, `{B}`, coppie `{A,B}` in alto);
- gli **archi neri** indicano eventi di **visibilità** (un oggetto entra o esce dal cono, per rotazione o traslazione);
- gli **archi rossi (`#C8102E`)** indicano eventi **relazionali** (solo traslazione: linea continua `R2` Sinistra/Destra, tratteggiata `R3` Davanti/Dietro).

Nel caso con 2 oggetti si ottengono esattamente $1 + 2 + 4 = 7$ nodi e $14$ archi, con i 4 stati di co-visibilità che formano un ciclo quadrato di archi rossi `R2–R3`. In generale, con $n$ oggetti le superfici che separano le celle sono $4n$ muri di visibilità più $n(n-1)$ muri relazionali ($n^2 + 3n$ in totale).

Per guidare un controllore continuo all'interno di una cella, ciascun muro è espresso come insieme degli zeri di una **funzione con segno in metri** (positiva sul lato richiesto dallo stato):

| Condizione nello stato | Tipo di muro | Funzione con segno [m] |
| :--- | :--- | :--- |
| $\rho_i \le r_{\max}$ | Distanza massima | $g_i^{\max} = r_{\max} - \rho_i$ |
| $\rho_i \ge r_{\min}$ | Distanza minima | $g_i^{\min} = \rho_i - r_{\min}$ |
| $b_i \le +\alpha$ | Bordo sinistro del cono | $g_i^+ = \rho_i \sin(\alpha - b_i)$ |
| $b_i \ge -\alpha$ | Bordo destro del cono | $g_i^- = \rho_i \sin(\alpha + b_i)$ |
| $\sigma_{ab} = \sigma_{ab}^0$ | Retta $p_a p_b$ (`R2`) | $\sigma_{ab}^0\, h_{ab}^L,\quad h_{ab}^L = \dfrac{(p_b - p_a)\times(q - p_a)}{\|p_b - p_a\|}$ |
| $\tau_{ab} = \tau_{ab}^0$ | Asse mediano (`R3`) | $\tau_{ab}^0\, h_{ab}^F,\quad h_{ab}^F = \dfrac{\|q - p_b\|^2 - \|q - p_a\|^2}{2\|p_b - p_a\|}$ |

Poiché il minimo rigido $\min_k g_k$ presenta spigoli non derivabili (i *kink* nei vertici della cella), e poiché un oggetto **escluso** ($j \notin \mathcal{V}$) deve violare *almeno uno* dei suoi 4 muri di visibilità ($\max_k(-g_j^k) > 0$), combiniamo due approssimazioni lisce (Figura 3B):

1. **Esclusione liscia *soft-max* shiftata** (slide 30, valutata dinamicamente a ogni posa):
   $$e_j(x) = \frac{1}{\beta_{\text{excl}}}\log\sum_{k=1}^{4} e^{-\beta_{\text{excl}} g_j^k(x)} - \frac{\log 4}{\beta_{\text{excl}}} \le \max_k\!\big(-g_j^k(x)\big)$$
   Essendo spostata verso il basso di $\frac{\log 4}{\beta_{\text{excl}}}$, la condizione $e_j(x) \ge 0$ garantisce rigorosamente che $j$ sia escluso.
2. **Potenziale di cella *soft-min*** (slide 29):
   $$\Phi_\beta(x) = -\frac{1}{\beta}\log\sum_{k=1}^{m} e^{-\beta c_k(x)}, \qquad \min_k c_k - \frac{\log m}{\beta} \le \Phi_\beta \le \min_k c_k$$
   La regione $\{\Phi_\beta \ge 0\}$ approssima la cella **dall'interno** con bordo liscio: al crescere di $\beta$ (da 3 a 30 in Figura 3B) gli angoli si avvicinano sempre più al contorno rigido senza mai uscirne.

![Grafo degli stati completo e muri lisci della cella](figs/concepts_and_geometry/fig3_state_graph_and_walls.png)
*Figura 3 — (A) Grafo degli stati completo per `2obj` (7 nodi, 14 archi) in layout Palopoli: gli archi rossi formano il ciclo `R2–R3` tra i 4 stati di co-visibilità. (B) Cella dello stato `{A}` (con `B` escluso) a $\theta=110^\circ$: bordo rigido nero, esclusione *soft-max* $e_B=0$ (rosso puntinato) e curve interne $\Phi_\beta=0$ per $\beta \in \{3, 10, 30\}$.*

<!-- AUTO-SECTION:math_foundations -->
## Fondamenti Analitici SE(2) (Zero Cuspidi, Zero Branch-Cut, Esclusione Soft-Max)

![Fondamenti analitici](figs/math_foundations/smoothness_diagnostics.png)

- *Sorgente*: generazione analitica chiusa (`SE2CellModel`, nessuna run di simulazione richiesta).
- Verifica visiva dell'assenza di cuspide `acos` a `b = 0°` e dell'assenza di salto `atan2` a `180°`.
<!-- END-AUTO-SECTION:math_foundations -->

---

## 4. Scelte Progettuali e Differenze rispetto al Prototipo `sstates`

La nostra implementazione `src/v3/` riprende la teoria delle slide del Prof. Palopoli ma risolve **10 limiti critici** rilevati nel prototipo `sstates` (audit completo, tabelle comparative e riferimenti file:riga in **[ADR 011](../../03_decisions/011_v3_semantic_states_vs_sstates_prototype.md)**):

1. **Architettura Esagonale (*Ports & Adapters*):** tutto il codice vive in `src/v3/` senza toccare i 177 test della `v2`. Sei protocolli in `src/v3/ports.py` (`RobotEnv`, `OracleGeometryProvider`, `QualitativeSensor`, `StateResolver`, `CellController`, `Explorer`) rendono verificabile **staticamente via AST** (`test_architecture_isolation.py`) che i moduli *metric-free* (`walls.py`, `graph.py`, `planner.py`, `explorer.py`, `explorers_advanced.py`, `agent.py`) non importino né la geometria GT né alcun simulatore.
2. **Deduzione puramente simbolica dei muri:** al contrario di `sstates/walls.py` (che passa `world` e pose metriche per classificare gli eventi) e di `sstates/robot.py` (che usa bisezione teletrasportata e `assert` distruttivi), `src/v3/walls.py` deduce il muro attraversato soltanto dalla differenza simmetrica $z_0 \triangle z_1$ e dal tipo di primitiva, registrando eventuali anomalie R1–R3 senza mandare in crash il sistema.
3. **Metrica Riemanniana su $SE(2)$:** sostituiamo la norma Euclidea in $\mathbb{R}^3$ con $ds^2 = dx^2 + dy^2 + L^2 d\theta^2$ e distanza sul gruppo di Lie con *wrapping* periodico su $S^1$.
4. **Controllo sicuro orientato alla faccia condivisa $F_{uv}$ (Figura 4):** il solo *reverse gate* di `sstates` non garantisce né la sicurezza dagli ostacoli né l'ingresso pulito nello stato target (22/42 *exactly planned* su 2obj). In `src/v3/controllers.py` implementiamo sia `FaceTargetedFunnel` sia **`CLFCBFCellController`**, basato su un problema QP convesso (`scipy.optimize` SLSQP) in due fasi:
   - **Fase 1 (`align` / Centra):** converge verso una posa ottima pre-faccia $x_{\text{pre}}^* \in \operatorname{int}(u)$ che soddisfa i vincoli di guardia della cella $u$ e della faccia condivisa $F_{uv} = \partial u \cap \partial v$ (Figura 4A).
   - **Fase 2 (`cross` / Apri la porta):** inverte il vincolo della porta $F_{uv}$ mantenendo gli altri muri come *guard-rail* e applicando **CBF dure a zero slack** su tutti gli ostacoli (anche fuori dal FOV) e sulle pareti della stanza (Figura 4B–C), supportando sia cinematica **olonomica** `(vx, vy, omega)` sia **differential-drive** `(v, omega)` con $v_y \equiv 0$.
5. **Esplorazione autonoma *metric-free*:** al posto della traiettoria scriptata `star_vertices` centrata a mano sugli oggetti, `src/v3/` offre 4 esploratori autonomi senza conoscenza della mappa (`ActiveFrontierExplorer`, `LandmarkOrbitExplorer`, `UnexploredPortExplorer`, `TopometricNBVExplorer`).
6. **Ground Truth algebrico esatto e copertura pesata:** al posto del raster $70\times70\times72$ di `sstates/export.py` (che fallisce oltre 78 stati), `src/v3/exact_gt.py` calcola l'arrangiamento planare esatto (rette, cerchi e archi di angolo inscritto $2\alpha$) fino a **10 oggetti (916 nodi)** e assegna a ogni cella il suo reale **peso in area 2D (`m²`) e volume $SE(2)$ (`m²·rad`)**, evitando di penalizzare artificialmente micro-fessure millimetriche irraggiungibili su un robot reale.

![Gradiente e transizione reale CLF-CBF](figs/concepts_and_geometry/fig4_gradient_and_transition.png)
*Figura 4 — Esecuzione reale di `CLFCBFCellController` (olonomo) attraverso una porta relazionale `R3` ($h_{AB}^F = 0$) dello scenario `2obj`. (A) Fase 1: campo vettoriale $\nabla\Phi_u$ orientato verso il centro analitico della cella di partenza. (B) Fase 2: campo $\nabla\Phi_{u\to v}$ che apre la porta rossa $F_{uv}$ rispettando i guard-rail, con traiettoria effettivamente eseguita (grigio = `align`, rosso = `cross`). (C) Profilo del potenziale $\Phi(t)$ e della clearance minima dagli ostacoli $d_{\min}(t)$ sempre positiva (0 collisioni).*

---

## 5. Dal Piano 2D al Simulatore 3D Panda3D: il Paradosso delle Occlusioni

Per validare il framework oltre il piano astratto, `src/v3/adapters/panda3d_env.py` incapsula l'intera conversione tra il sistema interno **ROS REP-103** e **Panda3D** (`+Y` forward a `yaw=0`, `yaw` in gradi). Gli oggetti sono solidi 3D (`Box` AABB definiti in `config/v3_room_2obj.yaml` e `config/v3_room_3obj.yaml`) con camera ad altezza $z_c = 0.9\,\text{m}$.

Quando si attiva il raycasting 3D realistico (`occlusion_3d=True`), emerge un fenomeno geometrico-topologico fondamentale — il **paradosso della collinearità $\sigma_{AB} = 0$** (Figura 5):
- Nel modello 2D puntiforme (`occlusion_3d=False`), mentre il robot attraversa la retta passante per `A` e `B`, entrambi gli oggetti restano visibili e `left_of(A,B)` si inverte con un singolo arco rosso diretto **R2** tra `{A,B: B<L A}` e `{A,B: A<L B}`.
- In presenza di ingombro fisico 3D (`occlusion_3d=True`), proprio sulla retta di collinearità l'oggetto anteriore `A` proietta una **zona d'ombra** che nasconde completamente `B` (Figura 5A). L'osservazione passa quindi temporaneamente dallo stato singolo `{A}`: **l'arco rosso diretto R2 scompare** e viene sostituito da un cammino di due archi neri di visibilità (`c → a → e`, Figura 5B).

Nel benchmark Panda3D `2obj` questo effetto riduce `Edge F1` da **1.000** a **0.828**, pur mantenendo **100.00%** di copertura volume SE(2) e **0 collisioni**. Tenerlo isolato tramite il flag `occlusion_3d` consente sia di verificare la perfetta parità con la teoria 2D (`occlusion_3d=False`) sia di preparare i filtri di permanenza d'oggetto per la fase `v3.1`.

![Paradosso delle occlusioni 3D alla collinearità](figs/concepts_and_geometry/fig5_occlusion_3d_paradox.png)
*Figura 5 — (A) Zona d'ombra calcolata tramite raycasting AABB 3D (`segment_intersects_aabb_3d`) sulla mappa reale `config/v3_room_2obj.yaml`: lungo l'attraversamento della retta $h_L(A,B)=0$ dietro `A`, `B` risulta occluso (posizione 2, osservazione `{A}`). (B) Conseguenza topologica: l'arco rosso diretto `R2` sparisce e si spezza in due archi neri attraverso lo stato ponte `{A}`.*

---

## 6. Validazione Sperimentale e Risultati

Tutte le metriche riportate di seguito sono state raccolte con la CLI riproducibile `scripts/run_v3_cli.py benchmark --suite all` e archiviate in formato Replay compresso `graph_delta` sotto `log/v3_runs/`. Ogni sottosezione lega esclusivamente figure e tabelle alla **medesima suite** (tracciata in `report_manifest.json`).

### 6.1 Confronto tra Strategie di Esplorazione 2D

Tutti i 4 esploratori autonomi *metric-free* raggiungono **0 collisioni** e il **100.00% di copertura del volume $SE(2)$** sia su 2 sia su 3 oggetti (`Edge F1` = 1.000 su `2obj` e 0.994 su `3obj`), superando nettamente la baseline `sweep_probe` (25 e 37 collisioni, `Edge F1` 0.923 / 0.794). Poiché la completezza è prossima al 100% per tutte le strategie autonome, la differenza decisiva è nella **velocità** (seconda figura): **`TopometricNBVExplorer` (`nbv_set_cover`)** abbatte gli step di **11.4× su 2 oggetti** (4.433 vs 50.582) e **6.4× su 3 oggetti** (22.013 vs 141.394), riducendo il tempo totale su `3obj` da **26.87 s a 2.85 s** (**9.4× più rapido**).

<!-- AUTO-SECTION:exploration_2d_comparison -->
## Confronto Esploratori 2D (Metric-Free vs Baseline)

*Suite sorgente*: `bench_2d_explorers__20261226_151228` (10 run)

![Confronto Esploratori](figs/exploration_2d_comparison/explorers_comparison.png)

![Velocità e step degli esploratori](figs/exploration_2d_comparison/explorers_speed_and_steps.png)

| Run | Oggetti | Esploratore | Nodi | Edge F1 | Cop. Vol. SE(2) | Step | Tempo [s] | Collisioni |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bench_2d_explorers_2obj_sweep_probe_clf_cbf_holonomic_s0` | 2 | `sweep_probe` | 7/7 | 0.923 | 100.00% | 34461 | 1.11 | 25 |
| `bench_2d_explorers_2obj_active_frontier_clf_cbf_holonomic_s0` | 2 | `active_frontier` | 7/7 | 1.000 | 100.00% | 50582 | 2.24 | 0 |
| `bench_2d_explorers_2obj_orbit_port_clf_cbf_holonomic_s0` | 2 | `orbit_port` | 7/7 | 1.000 | 100.00% | 8839 | 0.49 | 0 |
| `bench_2d_explorers_2obj_unexplored_port_clf_cbf_holonomic_s0` | 2 | `unexplored_port` | 7/7 | 1.000 | 100.00% | 4571 | 0.42 | 0 |
| `bench_2d_explorers_2obj_nbv_set_cover_clf_cbf_holonomic_s0` | 2 | `nbv_set_cover` | 7/7 | 1.000 | 100.00% | 4433 | 0.44 | 0 |
| `bench_2d_explorers_3obj_sweep_probe_clf_cbf_holonomic_s0` | 3 | `sweep_probe` | 25/28 | 0.794 | 97.58% | 108964 | 14.18 | 37 |
| `bench_2d_explorers_3obj_active_frontier_clf_cbf_holonomic_s0` | 3 | `active_frontier` | 28/28 | 0.994 | 100.00% | 141394 | 26.87 | 0 |
| `bench_2d_explorers_3obj_orbit_port_clf_cbf_holonomic_s0` | 3 | `orbit_port` | 28/28 | 0.994 | 100.00% | 28376 | 3.09 | 0 |
| `bench_2d_explorers_3obj_unexplored_port_clf_cbf_holonomic_s0` | 3 | `unexplored_port` | 28/28 | 0.994 | 100.00% | 26172 | 3.03 | 0 |
| `bench_2d_explorers_3obj_nbv_set_cover_clf_cbf_holonomic_s0` | 3 | `nbv_set_cover` | 28/28 | 0.994 | 100.00% | 22013 | 2.85 | 0 |
<!-- END-AUTO-SECTION:exploration_2d_comparison -->

### 6.2 Confronto tra Controllori di Navigazione

Su tutte le navigazioni multi-hop concatenate (`2obj`, 0 collisioni), **`CLFCBFCellController` olonomo** migliora radicalmente il riferimento di `sstates`: **100% di successo**, **100% *exactly planned*** (contro il 52% di `sstates reverse`) e mediana di **200 step** (contro 948). Anche il modello **differential-drive** ($v_y \equiv 0$) raggiunge il 100% dei goal con 0 collisioni, pagando in numero di step mediani (780) a causa dei vincoli anolonomi durante i riallineamenti dentro archi di fibra stretti.

<!-- AUTO-SECTION:navigation_controllers -->
## Controllo Cella e Navigazione (Funnel vs CLF-CBF-QP)

*Suite sorgente*: `bench_nav_controllers__20261226_151323` (3 run)

![Controllo Cella e Navigazione](figs/navigation_controllers/navigation_controllers.png)

| Run | Controller | Cinematica | Nav Successo | Exactly Planned | Mediana Step | Collisioni |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `bench_nav_controllers_2obj_active_frontier_funnel_holonomic_s0` | `funnel` | `holonomic` | 100% | 83% | 218 | 0 |
| `bench_nav_controllers_2obj_active_frontier_clf_cbf_holonomic_s0` | `clf_cbf` | `holonomic` | 100% | 100% | 200 | 0 |
| `bench_nav_controllers_2obj_active_frontier_clf_cbf_diff_drive_s0` | `clf_cbf` | `diff_drive` | 100% | 33% | 780 | 0 |
<!-- END-AUTO-SECTION:navigation_controllers -->

### 6.3 Scalabilità Multi-Oggetto (2–10 Oggetti) e Copertura Pesata $SE(2)$

Al crescere del numero di oggetti, la complessità combinatoria esplode: da 7 nodi (`2obj`) si passa a 28 (`3obj`), 93 (`4obj touching_cluster`, con tasche fisicamente irraggiungibili), 224 (`5obj`) e 916 nodi (`10obj`). Valutare la mappa solo tramite il conteggio grezzo `Edge F1` rischia di essere fuorviante perché decine di micro-celle di pochi millimetri quadrati pesano quanto gli stati principali — e sarebbero comunque irraggiungibili da un robot reale con camera rumorosa.

Come evidenzia la curva pesata sul **volume $SE(2)$**, `nbv_set_cover` (con **0 collisioni** su tutti e 5 gli scenari) copre il **100.00%** del volume raggiungibile fino a 4 oggetti, il **99.99%** su 5 oggetti e il **99.79%** persino con 10 oggetti (806/916 nodi), confermando che gli stati mancanti appartengono quasi interamente a fessure geometriche trascurabili. Il secondo grafico mostra in scala logaritmica l'**esplosione combinatoria** delle dimensioni del grafo (`7 → 916` nodi, `14 → 2.961` archi) e la conseguente crescita super-lineare degli **step** (`4.4k → 261.8k`) e dei **tempi di calcolo** (`0.49 s → 87.75 s`).

<!-- AUTO-SECTION:scalability_multiobj -->
## Scalabilità Multi-Oggetto e Copertura Pesata SE(2)

*Suite sorgente*: `bench_scalability__20261226_152450` (5 run)

![Scalabilità Multi-Oggetto](figs/scalability_multiobj/scalability_weighted_metrics.png)

![Esplosione dimensioni grafo, step e tempi](figs/scalability_multiobj/scalability_growth_and_time.png)

| Case | Nodi | Archi | Edge F1 | Cop. Area 2D | Cop. Vol. SE(2) | Cop. Archi | Step | Tempo [s] | Collisioni |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2obj default` | 7/7 | 14/14 | 1.000 | 100.00% | 100.00% | 100.00% | 4433 | 0.49 | 0 |
| `3obj default` | 28/28 | 84/85 | 0.994 | 100.00% | 100.00% | 99.97% | 22013 | 1.68 | 0 |
| `4obj touching_cluster` | 96/93 | 277/284 | 0.941 | 100.00% | 100.00% | 99.91% | 187083 | 10.30 | 0 |
| `5obj default` | 221/224 | 722/772 | 0.967 | 99.99% | 99.99% | 99.88% | 162524 | 21.93 | 0 |
| `10obj default` | 806/916 | 2062/2961 | 0.820 | 99.85% | 99.79% | 96.52% | 261768 | 87.75 | 0 |
<!-- END-AUTO-SECTION:scalability_multiobj -->

### 6.4 Validazione End-to-End su Panda3D e Diagnostico Occlusioni

In Panda3D headless, la parità GT (`occlusion_3d=False`) conferma esattamente i risultati 2D: **0 collisioni**, `Edge F1` **1.000** su `2obj` (sia olonomo sia diff-drive) e **0.994** su `3obj`. Abilitando le occlusioni AABB 3D (`occlusion_3d=True`) emerge chiaramente il paradosso $\sigma_{AB}=0$ discusso nel Capitolo 5 (`Edge F1` **0.828**, ma copertura volume **100.00%**).

<!-- AUTO-SECTION:panda3d_and_occlusion -->
## Validazione Panda3D e Diagnostico Occlusioni 3D

*Suite sorgente*: `bench_panda3d__20261226_152654` (4 run)

![Validazione Panda3D](figs/panda3d_and_occlusion/panda3d_validation.png)

| Run | Oggetti | Cinematica | Occ. 3D | Nodi | Edge F1 | Cop. Vol. SE(2) | Collisioni |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `bench_panda3d_2obj_default_active_frontier_clf_cbf_holonomic_s0` | 2 | `holonomic` | No | 7/7 | 1.000 | 100.00% | 0 |
| `bench_panda3d_2obj_default_active_frontier_clf_cbf_diff_drive_s0` | 2 | `diff_drive` | No | 7/7 | 1.000 | 100.00% | 0 |
| `bench_panda3d_2obj_default_active_frontier_clf_cbf_holonomic_occ3d_s0` | 2 | `holonomic` | Sì | 7/7 | 0.828 | 100.00% | 0 |
| `bench_panda3d_3obj_default_active_frontier_clf_cbf_holonomic_s0` | 3 | `holonomic` | No | 28/28 | 0.994 | 100.00% | 0 |
<!-- END-AUTO-SECTION:panda3d_and_occlusion -->

---

## 7. Strumentazione Interattiva, Riproducibilità e Roadmap (`v3.1` → `v3.2`)

Per rendere l'intero framework trasparente, ispezionabile e pronto per la discussione di tesi, la baseline `v3.0` include tre strumenti unificati che condividono la stessa configurazione YAML (`config/v3_*.yaml`):

- **Web Control Panel interattivo (`scripts/run_v3_web_visualizer.py`):**
  - *Tab 1 — Esplorazione & Navigazione (`Live | Replay`):* streaming WebSocket in tempo reale, overlay di muri analitici $(g, h)$, campi gradiente $\nabla\Phi$, ispezione aree in $SE(2)$ e modalità **Replay** per singolo sotto-task (`explore`, `nav_1..nav_k`) con scrubber e rinomina sicura delle run (preservando il timestamp).
  - *Tab 2 — Laboratorio Movimenti Isolati:* opera sul grafo GT completo pre-caricato, consentendo di bloccare $\theta$ (sezione 2D) o $(x, y)$ (ruota fibra $S^1$), selezionare 1 o 2 stati per visualizzare il gradiente di centratura o di apertura porta e lanciare transizioni animate.
- **CLI Unificata & Replay Incrementale (`scripts/run_v3_cli.py`):** comandi `run`, `benchmark`, `runs list/rename` e `report`. Grazie agli eventi incrementali `graph_delta`, anche una run a 10 oggetti occupa solo **34 MB** compressi (`events.jsonl.gz`) invece di oltre 430 MB.
- **Report Riprodubile (`scripts/build_v3_report.py`):** rigenera con un singolo comando tutte le figure concettuali ed empiriche e le tabelle aggregate senza sovrascrivere la prosa.

**Prossimi passi:**
- **`v3.1` — Incertezza del sensore e filtri:** introdurre *miss*, *hallucination*, *flickering* e latenza su `QualitativeSensor`, riutilizzare/adattare il filtro temporale di permanenza d'oggetto (per superare anche il paradosso $\sigma_{AB}=0$ su `occlusion_3d=True`) e la stima online dei muri senza oracolo geometrico.
- **`v3.2` — Computer Vision / VLM reale:** collegare un front-end visivo RGB al protocollo `QualitativeSensor` in Panda3D e validare l'intera pipeline su robot fisico o ROS2.

---

<!-- AUTO-SECTION:concepts_and_geometry -->
## Fondamenti Concettuali, Geometria SE(2), Transizioni e Occlusioni 3D

- *Sorgente*: generazione analitica/simulata riproducibile dai modelli live `src/v3/` (`SE2CellModel`, `compute_theta_slice_partition`, `CLFCBFCellController`, `segment_intersects_aabb_3d`).
- Figure collegate inline nei Capitoli 2–5 di questo report:
  - [`fig1_cone_and_relations.png`](figs/concepts_and_geometry/fig1_cone_and_relations.png)
  - [`fig2_slices_and_fibre.png`](figs/concepts_and_geometry/fig2_slices_and_fibre.png)
  - [`fig3_state_graph_and_walls.png`](figs/concepts_and_geometry/fig3_state_graph_and_walls.png)
  - [`fig4_gradient_and_transition.png`](figs/concepts_and_geometry/fig4_gradient_and_transition.png)
  - [`fig5_occlusion_3d_paradox.png`](figs/concepts_and_geometry/fig5_occlusion_3d_paradox.png)
<!-- END-AUTO-SECTION:concepts_and_geometry -->
