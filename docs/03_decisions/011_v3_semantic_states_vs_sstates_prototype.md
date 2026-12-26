# ADR 011: Semantic States v3.0 — Evoluzione, Fix Matematici e Differenze rispetto al Prototipo `sstates` (Prof. Palopoli)

**Date:** 2026-12-26  
**Status:** Implemented

## Context

La release **`v3.0`** del framework *Semantic States* nasce a partire dal materiale teorico e dal prototipo di riferimento forniti dal Prof. Luigi Palopoli (IDRA Lab, DISI — Università di Trento):
- Slide teoriche: `/Users/lucapodavini/Downloads/sslam/sslam.pdf` (`sslam.tex`)
- Prototipo Python di riferimento: `/Users/lucapodavini/Downloads/sslam/code/sstates/`
- Script sperimentale di navigazione e metriche misurate: `/Users/lucapodavini/Downloads/sslam/code/eval_navigation.py` e `/Users/lucapodavini/Downloads/sslam/code/README.md`

Il prototipo `sstates` aveva lo scopo di validare rapidamente in 2D le idee fondamentali (*aspect graphs* semantici, struttura base-fibra $SE(2)=\mathbb{R}^2\times S^1$, navigazione a imbuto con potenziale *soft-min*, esplorazione `SweepAndProbe` su poligono stellato). Tuttavia, in vista dell'integrazione con un simulatore 3D (**Panda3D**), della gestione delle collisioni, di un robot realistico (anche non-olonomo), e delle successive fasi **`v3.1`** (incertezza dei sensori, filtri temporali/bayesiani) e **`v3.2`** (Computer Vision / VLM reale), l'audit puntuale del codice di `sstates` ha evidenziato **criticità matematiche, metodologiche, architetturali e di sicurezza**.

Questo ADR documenta in modo esaustivo **ogni differenza** tra `sstates` e `src/v3/`, motivando il **perché** progettuale e i risultati empirici ottenuti.

---

## Tabella Sinottica delle Divergenze (`sstates` vs `src/v3/`)

| # | Asse | Prototipo `sstates` (Prof. Palopoli) | Implementazione `src/v3/` (`v3.0`) | Motivazione principale |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Funzioni muro cono e relazioni** | `control.py:52-56`, `sensor.py:29-37`: `alpha - acos(va[0]/r)`, singolo muro `'cone'`, `atan2` per `left_of`, pesi euristici `scale={'cone':2.0,'left_of':2.0}` | `src/v3/se2_cells.py`: 6 funzioni esatte in metri delle slide 22 e 26 ($g_i^{\max}, g_i^{\min}, g_i^+, g_i^-, h_{ab}^L, h_{ab}^F$) | Rimuovere cuspide `acos` a $b_i=0$, singolarità a $r=0$, salto `atan2` a $\pm\pi$ e mix di unità (`rad` vs `m`) |
| 2 | **Esclusione oggetti non visibili** | `control.py:73`: `max(ws, key=lambda w: -self.value(...))` (esclusione congelata via `argmax`) | `src/v3/se2_cells.py`: *soft-max* shiftata dinamica della slide 30 ($e_j(x)=\frac{1}{\beta_{\text{excl}}}\log\sum_{k=1}^4 e^{-\beta_{\text{excl}} g_j^k(x)}-\frac{\log 4}{\beta_{\text{excl}}}$) | Evitare discontinuità e vincoli obsoleti sulle creste tra due pareti escludenti |
| 3 | **Metrica su $SE(2)$ e wrapping $S^1$** | `control.py:100`, `navigation.py:365`, `motion.py:79`: norma Euclidea $\mathbb{R}^3$ su $(x,y,\theta)$ e `midpoint` lineare senza wrapping | `src/v3/se2_cells.py`, `types.py`: metrica Riemanniana $ds^2=dx^2+dy^2+L^2 d\theta^2$, gradiente naturale e distanza di Lie con $\mathrm{wrap\_angle}$ | Coerenza dimensionale tra metri e radianti e correttezza periodica attorno a $\pm\pi$ |
| 4 | **Controllo di cella, sicurezza e cinematica** | `navigation.py:345-502`: solo `FunnelNavigator` olonomo, nessuna collisione né pareti, faccia condivisa $F_{uv}$ omessa (`reverse`: 22/42 exact, mediana 948 step) | `src/v3/controllers.py`: `FaceTargetedFunnel` + `CLFCBFCellController` (QP SLSQP, CBF dure a zero slack su tutti gli ostacoli anche fuori FOV, `holonomic` e `diff_drive` con $v_y\equiv 0$) | **100%** successo, **100%** *exactly planned* su 2obj, mediana **200 step**, **0 collisioni** |
| 5 | **Deduzione muri e confine metric-free** | `walls.py:71-87`: `crossed(world, p0, p1, z0, z1)` usa geometria GT; `robot.py:96-109`: bisezione teletrasportata + `assert` distruttivo | `src/v3/walls.py`, `ports.py`: deduzione **puramente simbolica** da $z_0\triangle z_1$ e tipo di primitiva; verifica R1–R3 non distruttiva (`violations`) | Preservare la purezza *metric-free* (verificata via AST) ed evitare crash con occlusioni/rumore |
| 6 | **Grafo degli stati e aliasing** | `graph.py:33-35`, `navigation.py:127`: `dict[View, int]` come chiave primaria, `_neighbours` $O(\|E\|)$ | `src/v3/graph.py`: `NodeID` disaccoppiato da `View`, liste di adiacenza $O(1)$, `StateResolver` pluggable (`ExactViewResolver` + `AliasingAwareResolver`) | Supportare il *perceptual aliasing* (stessa vista in regioni disconnesse) e scalare a centinaia di nodi |
| 7 | **Esplorazione** | `exploration.py:127`: `star_vertices` centrati manualmente sugli oggetti, nessuna guardia collisioni | `src/v3/explorer.py`, `explorers_advanced.py`: `SweepAndProbe` (baseline) + 4 esploratori autonomi metric-free (`active_frontier`, `orbit_port`, `unexplored_port`, `nbv_set_cover`) | Eliminare la conoscenza a priori della scena; `nbv_set_cover` riduce gli step di 6–11× con **0 collisioni** |
| 8 | **Ground Truth e valutazione** | `export.py:134-169`: griglia $70\times70\times72$ solo display, `ValueError` oltre 78 stati, nessun filtro di raggiungibilità | `src/v3/exact_gt.py`, `gt_graph.py`: arrangiamento planare esatto + decomposizione fibre $S^1$ fino a 10 oggetti (916 nodi) + copertura pesata su area/volume $SE(2)$ | Rimuovere l'errore di campionamento e pesare correttamente micro-celle irrilevanti sul robot reale |
| 9 | **Simulatore 3D, occlusioni e tooling** | Solo 2D pure-Python, nessun ostacolo 3D, HTML statico post-mortem (nessuna ispezione live/subtask) | Adapter `Panda3DEnv` (REP-103), `occlusion_3d` diagnostico ($\sigma_{ab}=0$), YAML globali `config/v3_*.yaml`, Web Dashboard live + Tab 2 Lab + Replay `graph_delta` + CLI + Report MD | Riutilizzare l'infrastruttura ROS-ready della tesi e diagnosi visiva completa |
| 10 | **Portabilità C++ vs stack scientifico** | Zero dipendenze `numpy` per porting 1:1 in C++ (`mypy --strict`, `Doxygen`) | `numpy`/`scipy` nel core geometrico/QP, interfacce esagonali `Protocol` isolate in `src/v3/ports.py` | Velocità per `exact_gt`, QP convesso SLSQP e integrazione rapida con Panda3D/ROS2/VLM |

---

## Decision (Analisi Dettagliata dei 10 Assi)

### 1. Pareti del Cono e Relazioni: Zero Cuspide `acos`, Zero Branch-Cut `atan2`, Unità Omogenee
- **In `sstates`:** `ConeCells.value` (`sstates/control.py:52-56`) calcola il margine angolare come `s.alpha - math.acos(max(-1.0, min(1.0, va[0] / r)))` e fonde i due lati destro/sinistro del cono in un unico muro `'cone'`. Le relazioni (`sensor.py:29-37`) usano `math.atan2(v[1], v[0])` per `left_of` e `norm(v)` per `in_front_of`, poi sommano/confrontano **radianti** e **metri** dentro lo stesso `softmin` usando scale euristiche `{'rmax': 1.0, 'rmin': 1.0, 'cone': 2.0, 'left_of': 2.0, 'in_front_of': 1.0}`.
- **Problema:**
  - `acos(cos b) = |b|` ha una **cuspide non derivabile** proprio sull'asse frontale del robot ($b_i = 0$): la derivata salta bruscamente da $-1$ a $+1$, destabilizzando la salita di gradiente al centro del campo visivo.
  - A distanza $\rho_i = 0$, la divisione `va[0] / r` genera una singolarità numerica.
  - `atan2` presenta un **branch-cut discontinuo** a $\pm\pi$ (dietro al robot) e unisce radianti e metri senza fondamento dimensionale.
- **In `src/v3/se2_cells.py`:** adottiamo esattamente le 6 funzioni con segno in **metri** definite nelle slide 22 e 26 (`sslam.tex`):
  - $g_i^{\max} = r_{\max} - \rho_i$ e $g_i^{\min} = \rho_i - r_{\min}$;
  - $g_i^+ = \rho_i \sin(\alpha - b_i)$ (bordo sinistro del cono) e $g_i^- = \rho_i \sin(\alpha + b_i)$ (bordo destro del cono), espresse in forma polinomiale $(x_b \sin\alpha \mp y_b \cos\alpha)$ senza `acos` né divisione per zero;
  - $h_{ab}^L = \frac{(p_b - p_a)\times(q - p_a)}{\|p_b - p_a\|}$ e $h_{ab}^F = \frac{\|q - p_b\|^2 - \|q - p_a\|^2}{2\|p_b - p_a\|}$, funzioni affini in $q$ lisce ovunque su $\mathbb{R}^2$.
- **Perché:** il gradiente è continuo ovunque, ogni margine ha significato fisico diretto in metri e scompare la necessità di tarare pesi euristici tra angoli e distanze.

### 2. Esclusione Oggetti Non Visibili: da `argmax` Congelato a *Soft-Max* Shiftata
- **In `sstates`:** `ConeCells.piece` (`control.py:73`) sceglie per ciascun oggetto escluso $j \notin \mathcal{V}$ un'unica parete tramite `max(ws, key=lambda w: -self.value(world, pose, w))`, bloccandola per tutta l'iterazione di controllo.
- **Problema:** quando il robot scivola lungo la cresta tra due pareti escludenti (ad esempio uscendo contemporaneamente dal raggio massimo e dal bordo angolare), il vincolo selezionato cambia bruscamente (discontinuità del potenziale) oppure resta congelato su una parete non più attiva, facendo fallire la sicurezza di esclusione.
- **In `src/v3/se2_cells.py`:** implementiamo la vera *soft-max* shiftata della slide 30, rivalutata dinamicamente a ogni posa:
  $$e_j(x) = \frac{1}{\beta_{\text{excl}}}\log\sum_{k=1}^{4} e^{-\beta_{\text{excl}} g_j^k(x)} - \frac{\log 4}{\beta_{\text{excl}}} \le \max_k(-g_j^k(x))$$
- **Perché:** $e_j \ge 0$ garantisce che $j$ sia **strettamente escluso** (approssimazione interna conservativa) con gradiente liscio ovunque, senza salti sulle creste.

### 3. Metrica Coerente su $SE(2)$ e Wrapping Periodico su $S^1$
- **In `sstates`:** `navigation.py:365` normalizza il gradiente `(dx, dy, dtheta)` con la norma Euclidea in $\mathbb{R}^3$, e `PlanarMotion.midpoint` (`motion.py:79`) fa la media aritmetica delle componenti senza wrapping di $\theta$.
- **Problema:** sommare $(m)^2$ e $(rad)^2$ dipende arbitrariamente dalle unità scelte e produce curve distorte attorno a $\pm\pi$.
- **In `src/v3/se2_cells.py`:** introduciamo la metrica Riemanniana coerente su $SE(2)$ con lunghezza caratteristica $L$:
  $$ds^2 = dx^2 + dy^2 + L^2 d\theta^2, \qquad \nabla_G \Phi = \left(\partial_x \Phi,\, \partial_y \Phi,\, L^{-2}\partial_\theta \Phi\right)$$
  e la distanza sul gruppo di Lie $d_{SE(2)}^2(x_1,x_2) = \|q_1 - q_2\|^2 + 2L^2(1 - \cos(\theta_1-\theta_2))$ con `wrap_angle` sistematico.

### 4. Controllo di Cella, Faccia Condivisa $F_{uv}$, Cinematica e Sicurezza Collisioni
- **In `sstates`:** i risultati misurati in `sstates/README.md` (`eval_navigation.py`) mostrano i limiti del solo potenziale di cella senza vincoli espliciti sulla faccia condivisa $F_{uv} = \partial u \cap \partial v$:

  | Modalità `sstates` | 2obj (42 coppie): raggiunte / *exactly planned* / mediana step | 3obj (60 coppie): raggiunte / *exactly planned* / mediana step |
  | :--- | :---: | :---: |
  | `reverse` (default slide) | 42/42 / 22/42 (52%) / 948 | 60/60 / 16/60 (27%) / 2032 |
  | `face` | 42/42 / 25/42 (60%) / 1830 | 60/60 / 14/60 (23%) / 8437 |
  | `vortex@1.5@0.6` (nat. mag.) | 42/42 / 24/42 (57%) / 1936 | 60/60 / 15/60 (25%) / 1632 |
  | `target` (senza centratura) | 30/42 / 11/42 (26%) / 25 | 45/60 / 7/60 (12%) / 294 |
  | Baseline *events only* | 30/42 | — |

  Inoltre `sstates` non modella né ostacoli fisici né pareti di stanza né limiti cinematici non-olonomi.
- **In `src/v3/controllers.py`:** implementiamo dietro il protocollo `CellController` due controllori complementari:
  1. **`FaceTargetedFunnel`:** allineamento verso la posa pre-faccia $x_{\text{pre}}^* \in \operatorname{int}(u)$ che soddisfa i guard-rail di $u \cap F_{uv}$, poi attraversamento di $F_{uv}$ (con termine a vortice anti-stallo opzionale).
  2. **`CLFCBFCellController`:** problema QP convesso risolto con `scipy.optimize.minimize(..., method="SLSQP")`, con **CLF** verso $x_{\text{pre}}^*$ (fase `align`) e $x_{\text{post}}^*$ (fase `cross`), **CBF di guardia** (con slack ad alta penalità) sulle pareti di cella, e **CBF dure a zero slack** su **tutti** gli ostacoli (anche fuori dal FOV) e le 4 pareti della stanza, supportando sia cinematica **olonomica** `(vx, vy, omega)` sia **differential-drive** `(v, omega)` con $v_y \equiv 0.0$.
- **Evidenza empirica (`bench_nav_controllers__20261226_151323`):** su `2obj`, `clf_cbf` olonomo raggiunge **100% successo**, **100% *exactly planned***, mediana **200 step** e **0 collisioni** (4.7× meno step di `sstates reverse`, quasi raddoppiando la fedeltà al piano); `funnel` ottiene 100% / 83% / 218 step / 0 col; `clf_cbf` diff-drive 100% / 33% / 780 step / 0 col.

### 5. Deduzione Simbolica dei Muri, Niente Bisezione Teletrasportata e Zero `assert` Distruttivi
- **In `sstates`:**
  - `ConeWalls.crossed(world, p0, p1, z0, z1)` (`walls.py:71-87`) viola l'isolamento *metric-free* accedendo a `world` e alle pose metriche `p0, p1` per classificare gli eventi.
  - `Robot._move` (`robot.py:96-109`) esegue una bisezione ricorsiva teletrasportando la posa al punto medio (impossibile su un simulatore fisico o su un robot reale) e termina con un `assert` che manda in crash l'esecuzione se una rotazione viola R1 (come accade inevitabilmente con occlusioni 3D o rumore VLM).
- **In `src/v3/walls.py`:** `deduce_walls(z0, z1, motion_kind, sign)` lavora esclusivamente sulla differenza simmetrica $z_0 \triangle z_1$ e sul tipo di primitiva (`rot`/`trans`), senza alcun accesso a `world` o pose. Le violazioni di R1–R3 / E2 vengono restituite in modo non distruttivo in `WallDeductionResult.violations` (inoltre tutti i 18 `assert` di runtime in `src/v3/` sono stati eliminati). La purezza *metric-free* è verificata staticamente via AST da `tests/v3/test_architecture_isolation.py`.

### 6. `StateGraph` Disaccoppiato da `View` e *Perceptual Aliasing*
- **In `sstates`:** `StateGraph` (`graph.py:33-35`) usa l'osservazione `View` come chiave del dizionario `self.nodes: dict[Obs, int]`, rendendo strutturalmente impossibile distinguere due regioni disconnesse di $SE(2)$ con la stessa vista (*perceptual aliasing*); inoltre `Navigator._neighbours` (`navigation.py:127`) effettua una scansione lineare $O(|E|)$ ad ogni chiamata.
- **In `src/v3/graph.py`:** ogni nodo possiede un `NodeID` intero indipendente da `View`, adiacenza `_adj[u][v]` e indice inverso `_view_to_nodes[view]` in **$O(1)$**, più il protocollo pluggable `StateResolver` (`ExactViewResolver` di default per parità E3 e `AliasingAwareResolver` per componenti disconnesse).

### 7. Esplorazione Autonoma *Metric-Free* (Senza `star_vertices`)
- **In `sstates`:** `exploration.py:127` definisce `star_vertices(centre, radius, n, k)` che richiede di conoscere a priori centro e raggio del cluster di oggetti, senza gestione delle collisioni.
- **In `src/v3/`:** oltre a `SweepAndProbe` (baseline fedele alle slide con guardia collisioni in Panda3D), forniamo 4 esploratori autonomi **puramente metric-free** (nessun accesso a `OracleGeometryProvider` né a `star_vertices`):
  - `ActiveFrontierExplorer` (`src/v3/explorer.py`): stima raggi di bearing da sweep e insegue *order-type gap* e frontiere informative su $S^1$.
  - `LandmarkOrbitExplorer`, `UnexploredPortExplorer`, `TopometricNBVExplorer` (`src/v3/explorers_advanced.py`): strategie avanzate guidate rispettivamente da orbite locali attorno ai landmark, DFS sulle porte non esplorate e *Next-Best-View Set-Cover*.
- **Evidenza empirica (`bench_2d_explorers__20261226_151228`):** tutti e 4 raggiungono **100.00% copertura volume SE(2)** e **0 collisioni** su 2 e 3 oggetti; `nbv_set_cover` riduce gli step da 50.582 → **4.433** (2obj) e da 141.394 → **22.013** (3obj), mentre la baseline `sweep_probe` subisce 25/37 collisioni e copertura incompleta su 3 oggetti.

### 8. Ground Truth Matematico Esatto, Scalabilità oltre 78 Stati e Metriche Pesate
- **In `sstates`:** `export.py:134-169` calcola `truth()` campionando una griglia grossolana $70\times 70\times 72$ solo a scopo grafico, senza filtrare spazio libero o raggiungibilità dallo start, e solleva `ValueError('too many states for the compact raster')` appena si superano 78 stati.
- **In `src/v3/exact_gt.py` e `gt_graph.py`:** `exact_gt.py` costruisce l'arrangiamento planare esatto (segmenti relazionali, cerchi $r_{\min}/r_{\max}$ e archi di angolo inscritto $2\alpha$) e decompone analiticamente ogni fibra $S^1$, calcolando aree 2D (`m²`), volumi $SE(2)$ (`m²·rad`) e misure archi senza errori di griglia fino a **10 oggetti (916 nodi)**. Il confronto `compare_state_graphs(..., gt_meta=gt)` riporta sia `Precision/Recall/F1` classiche sia la **copertura pesata** (escludendo $\emptyset$ dal denominatore): una micro-fessura millimetrica irraggiungibile su un robot reale non falsa la valutazione della mappa. Per `occlusion_3d=True` rimane un fallback automatico su griglia periodica.

### 9. Architettura Esagonale, Panda3D, Paradosso delle Occlusioni 3D e Strumentazione
- **In `sstates`:** simulatore solo 2D, nessun oggetto con ingombro 3D né occlusioni visive, visualizzatore HTML statico offline.
- **In `src/v3/`:**
  - Architettura esagonale a 6 protocolli (`ports.py`) e isolamento totale dalla `v2` (177/177 test intatti).
  - Convenzione interna unica **ROS REP-103** (`+X` forward, `+Y` left, $\theta$ CCW in rad) con conversione confinata in `src/v3/adapters/panda3d_env.py`.
  - Supporto diagnostico `occlusion_3d=True` che mette in evidenza il **paradosso della collinearità $\sigma_{ab}=0$** (l'oggetto posteriore viene occluso e l'arco rosso `R2` si spezza in due archi neri di visibilità passando per `{A}`, riducendo `Edge F1` da 1.000 a 0.828).
  - Configurazione YAML centralizzata (`config/v3_*.yaml`), factory unificate (`src/v3/runtime.py`), **Web Dashboard** interattiva (Tab 1 Live/Replay per sotto-task + Tab 2 Laboratorio Movimenti Isolati sul grafo GT completo), **Replay compresso incrementale `graph_delta`** (26–29× più compatto sui log 4–10 oggetti), CLI multi-seed (`src/v3/cli.py`) e report Markdown raggruppato (`src/v3/reporting.py`).

### 10. Trade-off di Portabilità C++
- **`sstates`** evita deliberatamente `numpy`/`scipy` per facilitare una traduzione riga per riga in C++ (usando `typing.Protocol`, `NamedTuple`, `mypy --strict`).
- **`src/v3/`** accetta la dipendenza da `numpy` e `scipy` per ottenere: (i) partizione esatta vettorizzata ad alta risoluzione (`320×320`), (ii) QP convesso CLF-CBF real-time, (iii) arrangiamento esatto `exact_gt.py` fino a 10 oggetti, mantenendo però i confini di dominio espliciti in `ports.py` così che un eventuale porting C++/ROS2 del core di controllo/grafo resti lineare.

---

## Consequences

* **Pros:**
  * Fondamenta matematiche rigorose, prive di cuspidi, branch-cut e dipendenze metriche illecite.
  * Sicurezza collision-free garantita da CBF dure (`0` collisioni su tutte le suite metric-free 2D e Panda3D).
  * Valutazione oggettiva e riproducibile su scala 2–10 oggetti con GT algebrico esatto e metriche pesate SE(2).
  * Pronto per estendersi a **`v3.1`** (rumore sensore, filtri bayesiani/temporali) e **`v3.2`** (VLM/CV reale) sostituendo solo gli adapter di percezione dietro `QualitativeSensor`.
* **Cons:**
  * Introduzione di `numpy`/`scipy` rispetto al pure-Python di `sstates` (accettabile in Python/ROS2; un futuro nodo C++ real-time dovrà tradurre i soli moduli `se2_cells`, `controllers`, `graph`, `walls`).
  * `ActiveFrontierExplorer` e le strategie avanzate richiedono ancora una stima nominale di $(r_{\min}, r_{\max}, \alpha)$ del sensore per scegliere le aperture di esplorazione (ma nessuna conoscenza metrica della mappa o degli oggetti).
  * Le occlusioni 3D rompono ancora l'assunzione E1/E2 di attraversamento diretto `R2` — comportamento desiderato come baseline diagnostica, che sarà gestito esplicitamente nei filtri di `v3.1`.
