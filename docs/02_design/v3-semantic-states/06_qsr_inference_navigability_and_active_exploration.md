# Studio Teorico Pre-Implementazione: Inferenza QSR, Navigabilità & Esplorazione Attiva Informativa

> **Stato:** Documento di ricerca e formalizzazione preliminare (pre-implementazione).  
> **Contesto:** Segue la baseline egocentrica `v3.1` (`321` test verdi, zero centroidi persistenti nel runtime, zero modifiche a `v2`).  
> **Documenti correlati:**
> - [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md) — Formalizzazione matematica di `Semantic States` ($\sigma, \tau, g_i, h_{ab}^L, h_{ab}^F$, invarianze `R1–R3`).
> - [`05_v31_uncertainty_filtering_and_perception_plan.md`](05_v31_uncertainty_filtering_and_perception_plan.md) — Piano `v3.1` su rumore, filtraggio bayesiano e percezione.
> - [`../../03_decisions/008_relational_inference_and_active_exploration.md`](../../03_decisions/008_relational_inference_and_active_exploration.md) — Precedente esplorazione di inferenza relazionale ed entropia di Shannon in `v2`.

---

## 1. Contesto, Motivazione & Collo di Bottiglia Fisico

La pipeline egocentrica `v3.1` (`EgocentricFrontierExplorer` + `EgocentricImageController` + `FilteredQualitativeSensor` / `BayesianStateResolver`) dimostra già in simulazione la fattibilità della mappatura e navigazione qualitativa senza centroidi persistenti e con `0` collisioni.

Tuttavia, l'analisi empirica su scenari con `3–6` oggetti mette in evidenza **il vero collo di bottiglia strutturale del problema**: non è la CPU né la complessità di ricerca sul grafo (Dijkstra su `100–200` nodi gira in microsecondi), bensì il **tempo fisico reale di esplorazione esaustiva** dell'arrangiamento di celle in $SE(2) = \mathbb{R}^2 \times S^1$.

Con passo di controllo `dt = 0.05 s`:

| Oggetti | Configurazione | Step esplorazione (indicativi) | Tempo fisico equivalente (1×) | Nota pratica |
| :---: | :---: | :---: | :---: | :--- |
| `3` | Full (`odom + layer1_cv + HMM`) | ~`19.000–29.000` | ~`16–24 min` | Trattabile con fatica in laboratorio |
| `4` | `Top-3` (`odom + layer1_cv + HMM`) | ~`40.000–44.000` | ~`33–37 min` | Troppo lento per test reali iterativi |
| `5` | `Top-3` (`odom + layer1_cv + HMM`) | ~`59.000–60.000` | ~`49–50 min` | Non praticabile fisicamente |
| `6` | `Top-3` (`odom + layer1_cv + HMM`) | ~`70.000` | ~`58 min` (`> 1 h` senza `Top-K`) | Solo simulazione |

### Conseguenza per il Perimetro della Tesi
1. **Laboratorio reale (robot + camera + VLM):** è realistico validare il ciclo end-to-end (*percezione → grafo qualitativo → navigazione autonoma*) su **`2–3` oggetti** ben separati.
2. **Simulazione 2D/3D:** utile per analizzare scalabilità (`4–8` oggetti), rumore, robustezza dei filtri e algoritmi di riduzione/inferenza.
3. **Problema scientifico chiave:** *prima ancora* di integrare il modulo di visione reale, occorre capire come rendere l'esplorazione **intrinsecamente più intelligente e parsimoniosa**, evitando di visitare fisicamente ogni singola micro-cella dell'arrangiamento.

---

## 2. Due Assi Complementari di Analisi (Copertura vs Navigabilità)

### 2.1 Asse A — Ridurre la Complessità Mantenendo Alta Copertura (senza tagli rigidi `Top-K`)

Un taglio fisso `Top-K` (es. tenere solo i `3` oggetti più vicini nel cono visivo) riduce drasticamente gli stati, ma **elimina informazione di presenza**: se nel campo visivo compaiono `5` oggetti, lo stato dovrebbe comunque sapere che ci sono tutti e `5`.

L'esplosione combinatoria nasce infatti dalle $\binom{k}{2}$ **relazioni a coppie** (`left_of` e `in_front_of`) tracciate anche tra oggetti lontani, piccoli o di sfondo, che generano centinaia di celle sottili (*sliver cells*). Una direzione più pulita e coerente con un VLM reale è una rappresentazione **stratificata per salienza dinamica** (funzione della distanza stimata $\hat{\rho}_i$, della dimensione apparente e dell'eventuale importanza contestuale assegnata dal VLM):

- **Livello 0 — Presenza (sempre attiva):** tutti gli oggetti nel FOV entrano in $\mathcal{V}(x)$.
- **Livello 1 — Relazioni 2D robuste (`left_of`):** attive sugli oggetti di salienza media/alta (ordine orizzontale in immagine, quasi privo di rumore da camera singola).
- **Livello 2 — Relazioni di profondità (`in_front_of`):** attive **solo** sugli oggetti primari/vicini ad alta salienza e con separazione non marginale (relazione più sensibile al rumore di profondità monoculare e principale sorgente di *flip*).

#### Soglia Fisica Minima ("Nyquist spaziale" dello stato)
Una cella in $SE(2)$ è realmente osservabile e attraversabile in modo ripetibile da un robot reale con camera + VLM solo se supera il massimo tra le scale di incertezza fisiche:

$$
r_{\text{in}} \gtrsim \max(\Delta_{\text{wall}},\; v \cdot \tau) \approx 0.25\text{--}0.35\text{ m}
\quad (\text{area} \gtrsim 0.30\text{--}0.50\text{ m}^2),
\qquad \Delta\theta \gtrsim 15^\circ\text{--}25^\circ
$$

dove:
- $R_{\text{robot}} \approx 0.30\text{ m}$ è l'ingombro fisico del robot;
- $\Delta_{\text{wall}}$ è la banda di incertezza percettiva del muro ($\Delta_L \approx 0.03\text{--}0.08\text{ m}$ per `left_of`, $\Delta_F \approx 0.20\text{--}0.35\text{ m}$ per `in_front_of`);
- $v \cdot \tau$ è lo spostamento compiuto tra un frame VLM e la conferma temporale (es. $3\text{--}10\text{ Hz}$, $\tau \approx 0.15\text{--}0.35\text{ s}$).

Le celle sotto questa soglia (es. aree di `0.05–0.15 m²`) agiscono come rumore geometrico in presenza di percezione reale.

---

### 2.2 Asse B — Limite Inferiore per la Sola Navigabilità (*Minimal Navigable Backbone*)

Quando l'obiettivo **non** è la copertura esaustiva della partizione $SE(2)$ ma solo **ragionare e pianificare spostamenti** nell'ambiente, lo scene graph non ha bisogno di tutte le celle dell'arrangiamento ($O(n^2\text{--}n^4)$), bensì di un **sottografo navigabile minimo** (concettualmente affine a un *Connected Dominating Set* di macro-stati stabili, tipicamente $O(n)$ nodi).

Esistono però **due vincoli distinti** che determinano questo limite inferiore:
1. **Vincolo topologico:** connettività tra tutte le zone operative / intorni dei landmark.
2. **Vincolo di controllo egocentrico:** nel nostro sistema il robot non possiede una mappa metrica e si muove solo attraversando muri visivi/relazionali (`compute_wall_push`). Se si rimuove uno stato "ponte" indispensabile, il grafo può restare connesso in teoria ma fallire in esecuzione fisica.

Il limite inferiore va quindi misurato tramite una **curva di rottura (*breakdown curve*)**, comprimendo progressivamente lo scene graph e valutando `Nav Success %`, `Detour Ratio`, frequenza di *replan*/oscillazioni e diametro medio delle celle residue su molti task `(start → goal)`.

---

## 3. Ipotesi Chiave: Inferenza QSR & Esplorazione Attiva Informativa

> **Nota:** questa sezione documenta un'ipotesi di ricerca da **formalizzare matematicamente su carta** prima di qualunque implementazione software.

### 3.1 L'Idea Fondante
Invece di esplorare esaustivamente tutte le celle adiacenti ("a forza bruta"), un algoritmo basato sulla teoria del **Qualitative Spatial Reasoning (QSR)** e della **geometria combinatoria degli arrangiamenti** potrebbe funzionare in un ciclo radicalmente più efficiente:

1. **Giro esplorativo rapido (*Fast Initial Tour*):** un breve percorso attorno alla scena (`1–3 min` reali) per raccogliere gli oggetti visibili, le principali viste panoramiche e un sottoinsieme ridotto di transizioni fondamentali.
2. **Inferenza simbolica degli stati mancanti:** sfruttare i vincoli algebrici e geometrici delle relazioni (`left_of`, `in_front_of`, `R1–R3`, transitività, aciclicità e configurazione globale delle triple) per **dedurre quali stati e quali archi intermedi *devono* esistere** tra quelli già osservati, **senza doverli visitare fisicamente tutti**.
   - Nel grafo si distinguono esplicitamente:
     - **Stati / archi confermati** (osservati fisicamente dal robot);
     - **Stati / archi inferiti (ipotetici)** (predetti dalle regole QSR, associati a un grado di incertezza o a un insieme di ipotesi compatibili).
3. **Selezione attiva delle sonde (*Active Information-Seeking Probes*):** se le osservazioni raccolte non bastano ancora a determinare univocamente la configurazione qualitativa globale (es. ambiguità su un incrocio tra una retta $h_{ab}^L$ e una bisettrice $h_{cd}^F$, o sull'*order type* di una tripla), l'algoritmo calcola **quale confine/stato andare a verificare fisicamente per massimizzare l'informazione attesa** (riducendo al massimo l'insieme delle configurazioni possibili o l'entropia delle ipotesi), anziché seguire una frontiera locale generica.
4. **Verifica *lazy / on-demand* in navigazione:** perché il nostro controllore egocentrico è compatibile con questa idea?
   - `EgocentricImageController` (`compute_wall_push`) **non ha bisogno di aver mai visitato prima lo stato di arrivo** per attraversare un muro relazionale `u → v`: gli basta conoscere *quale relazione invertire* e osservare gli oggetti nell'inquadratura corrente.
   - Quindi, se un piano Dijkstra attraversa uno stato inferito, il robot ci prova direttamente *on-demand*: se la transizione riesce, stato e arco diventano **confermati**; se fallisce per un ostacolo o per i limiti fisici della stanza, l'ipotesi viene **potata o aggiornata**.

```mermaid
flowchart TD
    T["1. Fast Tour (1-3 min)\nStati e viste principali"] --> B["2. Aggiornamento Modello QSR\nVincoli & ipotesi compatibili"]
    B --> I["3. Inferenza Stati Mancanti\nNodi/Archi confermati vs ipotetici"]
    I --> D{"Configurazione\nambigua?"}
    D -- "Sì" --> P["4. Active Probe Informativo\nScegli stato/muro a max Info Gain"]
    P --> T2["Visita mirata (Egocentric Ctrl)"]
    T2 --> B
    D -- "No / Budget esaurito" --> N["5. Navigazione On-Demand\nConferma o pota stati inferiti"]
```

---

## 4. Domande Aperte & Agenda di Ricerca Matematica (Pre-Implementazione)

Prima di scrivere qualsiasi riga di codice, vanno formalizzati su carta i seguenti blocchi teorici con fonti scientifiche verificate:

1. **Geometria combinatoria di `left_of` (`h_L = 0`):**
   - Che struttura matematica descrive le partizioni generate da tutte le rette passanti per coppie di punti $p_a p_b$?
   - Ruolo di **Order Types**, **Chirotopi** e **Oriented Matroids** (letteratura classica: Goodman & Pollack; Björner et al.) e relazione con le **viste panoramiche** (*Panoramic Views* / *Cyclic Ordering* — es. Schlieder).
   - Quante configurazioni/order type sono compatibili con un insieme parziale di osservazioni $\mathcal{O}$? È possibile dedurre deterministicamente quali celle planari mancano?
2. **Geometria combinatoria di `in_front_of` (`h_F = 0`):**
   - Che partizione inducono gli assi perpendicolari (*bisettrici*) di tutte le coppie $(p_a, p_b)$?
   - Collegamento con i **Diagrammi di Voronoi** (di ordine $1$ e ordine $k$, *k-th order Voronoi / farthest-point Voronoi*): la permutazione di profondità $\kappa(q)$ coincide esattamente con il ranking delle distanze dai siti, quindi le celle $\tau$ sono le regioni della suddivisione indotta dall'arrangiamento completo delle $\binom{n}{2}$ bisettrici!
   - Qual è il numero massimo di regioni $\tau$ e quali combinazioni $(\sigma, \tau)$ sono **realizzabili nel piano euclideo** (vs combinatoriamente ammissibili ma geometricamente impossibili)?
3. **Accoppiamento tra base $(\sigma, \tau)$ e fibra visiva $\mathcal{V}(q, \theta)$:**
   - Dato il sensore a cono $(r_{\min}, r_{\max}, \alpha)$ e possibili ostacoli/pareti, *cosa* è inferibile in modo puramente simbolico (solo da $\mathcal{O}$ e dai vincoli del piano) e *cosa* richiede necessariamente verifica fisica (raggiungibilità, occlusioni, limiti stanza)?
   - Distinzione rigorosa tra **esistenza combinatoria** (teorema nel piano libero) e **esistenza/raggiungibilità fisica** (in stanza limitata con ostacoli).
4. **Formalizzazione del problema di *Active Information-Seeking Exploration*:**
   - Definizione dello spazio delle ipotesi $\mathcal{H}$ compatibili con i dati osservati fino al tempo $t$.
   - Funzione obiettivo di utilità: riduzione attesa della cardinalità $|\mathcal{H}|$ o dell'entropia $H(\mathcal{H})$ divisa per il costo di raggiungimento topologico/temporale sul grafo (`InfoGain / Cost`).
   - Collegamento con la letteratura su *Active SLAM*, *Information-Gain Exploration*, *Belief Space Planning* e *Version Space / Active Learning*.
5. **Calcoli QSR affini (da confrontare e citare rigorosamente):**
   - *RCC-8* (Randell, Cui & Cohn), *Double-Cross / Dipole / OPRA* (Freksa, Zimmermann, Moratz, Ligozat), *Qualitative Trajectory Calculus (QTC)*, *Semantic States / Aspect Graphs*.
   - Quale calcolo cattura esattamente il nostro paio di relazioni egocentriche `(left_of, in_front_of)` + visibilità a cono?

---

## 5. Punti di Allineamento per la Discussione con il Professore

Per l'incontro con il relatore, è utile portare questi 3 punti decisionali con i numeri di riferimento della Sezione 1:

1. **Perimetro sperimentale realistico:** confermare `2–3` oggetti sul robot reale in laboratorio (tempi fisici sostenibili) e `4–8` oggetti in simulazione per studiare scalabilità e strategie di riduzione/inferenza.
2. **Strategia prioritaria per la scalabilità:** decidere il peso relativo tra (a) semplificazione della rappresentazione (salienza dinamica stratificata, soglia minima di area, *minimal navigable backbone*) e (b) esplorazione parziale + inferenza QSR attiva degli stati non visitati con verifica *on-demand*.
3. **Metrica primaria di successo della tesi:** spostare l'enfasi dal 100% di `Edge F1` sulle micro-celle alla dimostrazione di **navigabilità affidabile** (alto `Nav Success`, `0` collisioni, tempi di mappatura praticabili sul robot reale, risoluzione spaziale adeguata al task) usando solo camera + VLM + grafo qualitativo.
