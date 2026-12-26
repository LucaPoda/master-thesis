# Analisi Critica di `sstates` e Decisioni Architetturali di `v3.0`

Questo documento formalizza l'audit puntuale del prototipo di riferimento `sstates` (`/Users/lucapodavini/Downloads/sslam/code/sstates/`), i fix matematici e di controllo adottati in `src/v3/` e le decisioni architetturali della release **`v3.0`**, con riferimenti bibliografici.

> **Decision Record completo:** l'analisi dettagliata punto per punto delle differenze tra `sstates` e `src/v3/` (incluso il confronto quantitativo con `eval_navigation.py` e `sstates/README.md`, la scalabilità GT oltre 78 stati, i compromessi di portabilità C++ e la strumentazione `v3.0`) è tracciata in [ADR 011 — Semantic States v3.0 vs `sstates` (Prof. Palopoli)](../../03_decisions/011_v3_semantic_states_vs_sstates_prototype.md).

---

## 1. Audit Critico del Prototipo `sstates` e Fix in `v3.0`

| # | Modulo / Riga in `sstates` | Criticità rilevata | Fix implementato in `src/v3/` | Riferimento teorico |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `control.py:52` | **Cuspide `acos` e divisione per zero:** `s.alpha - math.acos(clip(va[0]/r, -1, 1))` presenta una cuspide non differenziabile a $b_i = 0$ (asse frontale del sensore) e una singolarità a $\rho_i = 0$. | Distanze con segno polinomiali/trigonometriche esatte delle slide: $g_i^{\max}=r_{\max}-\rho_i$, $g_i^{\min}=\rho_i-r_{\min}$, $g_i^+=\rho_i\sin(\alpha-b_i)=x_b\sin\alpha - y_b\cos\alpha$, $g_i^-=\rho_i\sin(\alpha+b_i)=x_b\sin\alpha + y_b\cos\alpha$. Zero cuspidi a $b_i=0$ e guardia numerica $\rho_i \ge 10^{-9}$. | Slide 26 (`sslam.tex`) |
| 2 | `control.py:54-56` | **Branch-cut `atan2` e mix di unità (`rad` vs `m`):** le relazioni usano differenze di `atan2(y_b, x_b)` con salto discontinuo a $b = \pm\pi$ e mescolano radianti e metri nello stesso `softmin` con pesi euristici. | Distanze con segno affini in unità di lunghezza (metri): $h_{ab}^L = \frac{(p_b-p_a)\times(q-p_a)}{\|p_b-p_a\|}$ e $h_{ab}^F = \frac{\|q-p_b\|^2-\|q-p_a\|^2}{2\|p_b-p_a\|}$. Complete e lisce ovunque su $\mathbb{R}^2$. | Slide 22, 26 (`sslam.tex`) |
| 3 | `control.py:73` | **Esclusione congelata via `argmax`:** `max(ws, key=lambda w: -self.value(...))` congela una sola parete escludente all'inizio della cella; al variare della posa sulla cresta tra due pareti il vincolo può diventare obsoleto o discontinuo. | Esclusione liscia *soft-max* shiftata e valutata dinamicamente a ogni posa: $e_j(x)=\frac{1}{\beta}\log\sum_{k=1}^4 e^{-\beta g_j^k(x)}-\frac{\log 4}{\beta} \le \max_k(-g_j^k(x))$. È un'approssimazione interna garantita ($e_j \ge 0 \implies j$ escluso) con gradiente analitico continuo ovunque. | Slide 30 (`sslam.tex`) |
| 4 | `navigation.py:365` | **Metrica Euclidea $\mathbb{R}^3$ incoerente su $SE(2)$:** il passo normalizza `(dx, dy, dtheta)` con norma Euclidea in $\mathbb{R}^3$, ignorando la scala caratteristica $L$ tra traslazioni (m) e rotazioni (rad) e il wrapping di $S^1$. | Metrica Riemanniana coerente su $SE(2)$: $ds^2 = dx^2 + dy^2 + L^2 d\theta^2$, gradiente naturale $(\partial_x \Phi, \partial_y \Phi, L^{-2}\partial_\theta \Phi)$, norma $\|\nabla_G \Phi\|_G = \sqrt{\Phi_x^2+\Phi_y^2+(\Phi_\theta/L)^2}$ e distanza su gruppo di Lie $d_{SE(2)}^2(x_1,x_2)=\|q_1-q_2\|^2 + 2L^2(1-\cos(\theta_1-\theta_2))$. | Chirikjian (2012), *Stochastic Models, Information Theory, and Lie Groups* |
| 5 | `navigation.py:475-502` | **Omissione della faccia condivisa $F_{uv}$ nel Funnel:** il potenziale di `reverse` inverte il solo muro del gate senza includere i vincoli aggiuntivi di $v$ attivi sulla faccia condivisa $F_{uv} = \partial u \cap \partial v$. Risultato: soli 22/42 *exactly planned* su 2 oggetti, mediana ~945 step. | Doppio controllore dietro `CellController`: (1) `FaceTargetedFunnel` (allineamento verso la posa ottima pre-faccia $x_{\text{pre}}^*$ che soddisfa tutti i guard-rail di $u \cap F_{uv}$, poi attraversamento di $F_{uv}$ con potenziale a vortice opzionale anti-stallo); (2) `CLFCBFCellController` basato su QP (`scipy.optimize` SLSQP) con CLF verso la faccia e CBF dure su ostacoli/pareti. | Burridge, Rizzi & Koditschek (IJRR 1999); Lindemann & LaValle (IJRR 2009); Ames et al. (ECC 2019) |
| 6 | `walls.py:71-87` & `robot.py:106` | **Leak metrico e `assert` distruttivo:** `ConeWalls.crossed(world, p0, p1, z0, z1)` richiede `world` e pose metriche per etichettare gli eventi; inoltre `robot.py:106` usa `assert` che crasha il runtime in presenza di occlusioni o rumore. | `src/v3/walls.py` deduce il muro attraversato in modo **puramente simbolico** dalla differenza simmetrica $z_0 \triangle z_1$ e dal tipo/segno di primitiva (`rot`/`trans`). Le invarianze R1–R3 ed E2 vengono verificate in modo non distruttivo restituendo `WallDeductionResult.violations`. | Slide 15, 36 (`sslam.tex`) |
| 7 | `graph.py:33-35` | **`StateGraph` indicizzato da `View` con scan $O(\|E\|)$:** usare `View` come chiave primaria impedisce di rappresentare il *perceptual aliasing* (stessa vista in regioni disconnesse di $SE(2)$); `neighbours(u)` scansiona tutti gli archi. | `StateGraph` con `NodeID` disaccoppiato da `View`, liste di adiacenza `_adj[u][v]` e indice inverso `_view_to_nodes[view]` in $O(1)$, `StateResolver` pluggable (`ExactViewResolver` default per E3 + `AliasingAwareResolver` per componenti disconnesse), pesi di traversabilità e telemetria streaming JSONL. | Kuipers (2000); Dudek et al. (1991) |
| 8 | `exploration.py:127` & mancanza collisioni | **Esplorazione scriptata (`star_vertices`) e assenza di sicurezza collisioni:** il prototipo richiede waypoint `star_vertices` centrati a mano attorno agli oggetti e non prevede alcun meccanismo di evitamento ostacoli né limiti cinematici. | `SweepAndProbe` (baseline fedele alle slide con guardia collisioni per Panda3D) affiancato da `ActiveFrontierExplorer` autonomo (zero `star_vertices`, zero `OracleGeometryProvider`): stima autonoma raggi di bearing da sweep, tracciamento di *order-type gap* su coppie/triple co-visibili e utilità informativa con diversità angolare. Sicurezza garantita da CBF dure su **tutti** gli ostacoli (anche fuori FOV) e pareti. | Goodman & Pollack (1983); Levitt & Lawton (1990); Schlieder (1993); Yamauchi (1997); Placed et al. (2023) |

---

## 2. Decisioni Architetturali di `v3.0` (ADR Sintetici)

### ADR-v3-01: Isolamento Totale e Architettura Esagonale (*Ports & Adapters*)
- Tutto il nuovo codice risiede in `src/v3/` e i nuovi test in `tests/v3/`, lasciando intatti tutti i moduli `src/*.py` e i **177 test della `v2`**.
- Il core (`types.py`, `ports.py`, `walls.py`, `graph.py`, `se2_cells.py`, `gt_graph.py`, `controllers.py`, `planner.py`, `explorer.py`, `agent.py`) non importa mai `panda3d`, `rclpy`, `rospy`, `graphic_engine`, `world_state` o `adapters`.
- I 6 protocolli espliciti in `src/v3/ports.py` (`RobotEnv`, `OracleGeometryProvider`, `QualitativeSensor`, `StateResolver`, `CellController`, `Explorer`) rendono staticamente verificabile (via test AST) la separazione tra moduli **metric-free** (`walls.py`, `graph.py`, `planner.py`, `explorer.py`, `agent.py`) e moduli che accedono alla geometria GT di `v3.0` (`se2_cells.py`, `controllers.py`, `gt_graph.py`, `sensors/oracle.py`, `adapters/`).

### ADR-v3-02: Convenzione Unica di Coordinate ROS REP-103
- Tutto il core `src/v3/` adotta **ROS REP-103**: `+X` forward, `+Y` left, $\theta \in (-\pi, \pi]$ in radianti CCW rispetto a `+X`.
- La conversione verso/da Panda3D (`+Y` forward a `yaw=0`, `yaw` in gradi CCW, velocità body `[v_right, v_fwd, v_up]`) è confinata esclusivamente in `src/v3/adapters/panda3d_env.py`:
  - $\theta_{\text{rad}} = \mathrm{wrap}(\mathrm{rad}(\text{yaw}_{\text{deg}}) + \pi/2)$,
  - $\text{yaw}_{\text{deg}} = \mathrm{deg}(\theta_{\text{rad}} - \pi/2)$,
  - `velocity = [-cmd.vy, cmd.vx, 0.0]`, `yaw_delta = deg(cmd.omega * dt)`, `body_frame = True`.

### ADR-v3-03: Sicurezza CLF-CBF-QP e Cinematica Doppia (Olonomo & Diff-Drive)
- `CLFCBFCellController` formula un problema QP strettamente convesso via `scipy.optimize.minimize(..., method="SLSQP")` con:
  - **CLF** verso la posa pre-faccia $x_{\text{pre}}^* \in \operatorname{int}(u)$ (Fase 1 `align`) e poi verso la posa post-faccia $x_{\text{post}}^* \in \operatorname{int}(v)$ oltre $F_{uv}$ (Fase 2 `cross`);
  - **CBF di cella** (con slack ad alta penalità $p_{\text{guard}}$) sui muri di guardia di $u$ e di $F_{uv}$;
  - **CBF dure di sicurezza** (zero slack!) con buffer tempo-discreto $\epsilon_{\Delta t} = \frac{1}{2}v_{\max}\Delta t$ per **tutti** gli ostacoli (anche fuori dal FOV) e tutte le 4 pareti perimetrali, completate da line-search di preview Eulero per garantire **0 collisioni**.
- Supporto nativo sia per robot **olonomo** $(v_x, v_y, \omega)$ sia **differential-drive** $(v, \omega)$ con `vy == 0.0` esatto e CLF bidirezionale (marcia avanti/indietro dentro archi stretti della fibra $S^1$).

### ADR-v3-04: GT Matematico Esatto, Copertura Pesata & Diagnostico Occlusioni 3D
- `src/v3/exact_gt.py` costruisce l'arrangiamento planare esatto (segmenti + archi circolari `r_min/r_max` + archi di angolo inscritto `2α`) e decompone analiticamente ogni fibra $S^1$, calcolando aree 2D (`m²`), volumi $SE(2)$ (`m²·rad`) e misure archi senza errori di griglia. `src/v3/gt_graph.py` mantiene il fallback su griglia periodica per `occlusion_3d=True` e calcola `Precision / Recall / F1` sia non pesate sia pesate per superficie/volume (escludendo lo stato vuoto $\emptyset$ dal denominatore di copertura).
- In Panda3D `occlusion_3d=False` è il default per la parità GT con il modello a cono troncato 2D/3D, mentre `occlusion_3d=True` fornisce il test diagnostico del paradosso $\sigma_{ab}=0$ (l'oggetto posteriore scompare alla collinearità sostituendo l'arco relazionale rosso diretto `R2` con una coppia di archi di visibilità neri).

### ADR-v3-05: Configurazione YAML Globale, Replay per Sotto-Task & Report MD Raggruppato
- Tutti i parametri (`v3_sensor.yaml`, `v3_controllers.yaml`, `v3_scenarios.yaml`, `v3_benchmarks.yaml`, `v3_web.yaml`, `v3_report.yaml`) sono caricati tramite `src/v3/config.py`; `src/v3/runtime.py` centralizza factory, serializzazione, formatters in italiano naturale + formula e `SharedGTCache` LRU thread-safe.
- Le run headless (`src/v3/cli.py` / `ExperimentRunner`) vengono archiviate in `log/v3_runs/<label>__<timestamp>/` (`manifest.json` + `events.jsonl.gz` + `initial_checkpoint` per ogni sotto-task), direttamente esplorabili in Tab 1 (*Live | Replay*) e rinominabili senza perdere il timestamp.
- Il report finale (`docs/04_thesis_report/v3_baseline/report.md`, generato da `src/v3/reporting.py`) raggruppa figure e tabelle per suite/run esatta tracciata in `report_manifest.json`.

---

## 3. Riferimenti Bibliografici

- Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K., & Tabuada, P. (2019). *Control Barrier Functions: Theory and Applications.* ECC 2019.
- Burridge, R. R., Rizzi, A. A., & Koditschek, D. E. (1999). *Sequential Composition of Dynamically Dexterous Robot Behaviors.* IJRR, 18(6), 534–555.
- Chirikjian, G. S. (2012). *Stochastic Models, Information Theory, and Lie Groups, Vol. 2.* Birkhäuser.
- Dudek, G., Jenkin, M., Milios, E., & Wilkes, D. (1991). *Robotic Exploration as Graph Construction.* IEEE T-RA, 7(6), 859–865.
- Goodman, J. E., & Pollack, R. (1983). *Multidimensional Sorting.* SIAM J. Comput., 12(3), 484–507.
- Koenderink, J. J., & van Doorn, A. J. (1979). *The Internal Representation of Solid Shape with Respect to Vision.* Biological Cybernetics, 32(4), 211–216.
- Kuipers, B. (2000). *The Spatial Semantic Hierarchy.* Artificial Intelligence, 119(1–2), 191–233.
- Levitt, T. S., & Lawton, D. T. (1990). *Qualitative Navigation for Mobile Robots.* Artificial Intelligence, 44(3), 305–360.
- Lindemann, S. R., & LaValle, S. M. (2009). *Simple and Efficient Algorithms for Computing Smooth, Collision-Free Feedback Laws Over Given Cell Decompositions.* IJRR, 28(5), 600–621.
- Placed, J. A., Strader, J., Carrillo, H., Atanasov, N., Indelman, V., Carlone, L., & Castellanos, J. A. (2023). *A Survey on Active Simultaneous Localization and Mapping: State of the Art and New Frontiers.* IEEE T-RO, 39(3), 1686–1705.
- Schlieder, C. (1993). *Representing Visible Locations for Qualitative Navigation.* In *Qualitative Reasoning and Decision Technologies*.
- Yamauchi, B. (1997). *A Frontier-Based Approach for Autonomous Exploration.* IEEE CIRA 1997.
