# Framework Teorico & Algoritmi (v3 — Semantic States, Prof. Luigi Palopoli)

Questo documento formalizza il modello matematico, l'esplorazione attiva e la navigazione simbolica basati sulla presentazione *"Semantic States: Metric-Free SLAM on Scene Graphs"* (Prof. Luigi Palopoli, IDRA Lab — Università di Trento), evidenziando le parti già esatte nel caso ideale e i punti di estensione per la tesi.

---

## 1. Modello dell'Ambiente, Spazio di Posa e Osservazione

* **Mondo di riferimento (fase base):** un insieme di $n$ oggetti puntiformi e **tutti distinti** $p_1, \dots, p_n \in \mathbb{R}^2$ nel piano (nessuna istanza duplicata in Fase 1).
* **Spazio di posa (struttura prodotto / base + fibra):**
  $$x = (q, \theta) \in SE(2) = \mathbb{R}^2 \times S^1$$
  dove $q \in \mathbb{R}^2$ è la posizione nel piano (*base*) e $\theta \in S^1$ è l'orientamento della camera (*fibra*).
* **Sensore a cono troncato nel frame del robot:**
  $$S = \{(\rho \cos\varphi,\; \rho \sin\varphi) : r_{\min} \le \rho \le r_{\max},\; |\varphi| \le \alpha\}$$
  Nel mondo, il campo visivo è $q + R(\theta)S$. Un oggetto $p_i$ è visibile sse $p_i \in q + R(\theta)S$ (equivalente a $q \in p_i - R(\theta)S$).
* **Osservazione qualitativa $z(x)$:**
  $$z(x) = (\mathcal{V}(x), \mathcal{R}(x)) \equiv (\mathcal{V}(x), \pi, \kappa)$$
  dove $\mathcal{V}(x) \subseteq \{1, \dots, n\}$ è l'insieme degli oggetti visibili e $\mathcal{R}(x)$ contiene **esclusivamente relazioni egocentriche** codificate da due ordini totali su $\mathcal{V}(x)$:
  1. **`left of`** (ordine dei bearing nell'immagine, permutazione $\pi$);
  2. **`in front of`** (ordine delle distanze dalla camera, permutazione $\kappa$).

> **Nota geometrica su `on-top` vs relazioni planari:**
> Le relazioni allocentriche invarianti al punto di vista (es. `on-top`, `inside`) non dipendono da $(q, \theta)$ e quindi non generano "muri" da attraversare per la navigazione. Inoltre, un oggetto appoggiato sopra un tavolo avrebbe proiezione $(x, y)$ quasi coincidente con il tavolo ($\|p_a - p_b\| \approx 0$), causando singolarità nelle funzioni dei muri relazionali. In Fase 1 conviene quindi mantenere oggetti distinti e separati sul piano $(x, y)$.

---

## 2. Stati Semantici, Stratificazione e Muri Analitici

Due pose $x, x' \in SE(2)$ sono equivalenti ($x \sim x'$) se $z(x) = z(x')$. Uno **stato semantico** $[x] \subset SE(2)$ è una componente connessa di una classe di equivalenza (un *aspect graph* costruito per esplorazione su celle semi-algebriche contorte in $(x, y, \theta)$).

### 2.1 Segni delle Relazioni (Slide 22)
Per ogni coppia visibile $(p_a, p_b)$ e posizione $q \in \mathbb{R}^2$ (con prodotto vettore 2D $u \times v = u_x v_y - u_y v_x$):
* **Ordine laterale (`left of`):**
  $$\sigma_{ab}(q) = \mathrm{sgn}\big((p_b - p_a) \times (q - p_a)\big) \in \{-1, 0, +1\}, \qquad a\text{ left of } b \iff \sigma_{ab} = -1$$
* **Ordine di profondità (`in front of`):**
  $$\tau_{ab}(q) = \mathrm{sgn}\big(\|q - p_b\|^2 - \|q - p_a\|^2\big) \in \{-1, 0, +1\}, \qquad a\text{ in front of } b \iff \tau_{ab} = +1$$

**Proprietà strutturale chiave:** le relazioni $(\sigma, \tau)$ dipendono **solo dalla posizione $q$**, mai dall'orientamento $\theta$; la visibilità $\mathcal{V}$ dipende invece da $(q, \theta)$.

### 2.2 Funzioni con Segno dei Muri (Slide 26)
Le celle in $(x, y, \theta)$ sono separate da al più $4n + n(n-1) = n^2 + 3n$ superfici con segno (positive sul lato richiesto dall'osservazione $z_0$):

| Condizione in $z$ | Muro | Funzione con segno |
| :--- | :--- | :--- |
| $\rho_i \le r_{\max}$ | $\rho_i = r_{\max}$ | $g_i^{\max} = r_{\max} - \rho_i$ |
| $\rho_i \ge r_{\min}$ | $\rho_i = r_{\min}$ | $g_i^{\min} = \rho_i - r_{\min}$ |
| $b_i \le \alpha$ | $b_i = \alpha$ | $g_i^+ = \rho_i \sin(\alpha - b_i)$ |
| $b_i \ge -\alpha$ | $b_i = -\alpha$ | $g_i^- = \rho_i \sin(\alpha + b_i)$ |
| $\sigma_{ab} = \sigma_{ab}^0$ | $\sigma_{ab} = 0$ (retta $p_a p_b$) | $\sigma_{ab}^0 h_{ab}^L,\quad h_{ab}^L = \dfrac{(p_b - p_a)\times(q - p_a)}{\|p_b - p_a\|}$ |
| $\tau_{ab} = \tau_{ab}^0$ | $\tau_{ab} = 0$ (asse di $p_a p_b$) | $\tau_{ab}^0 h_{ab}^F,\quad h_{ab}^F = \dfrac{\|q - p_b\|^2 - \|q - p_a\|^2}{2\|p_b - p_a\|}$ |

* **Oggetto visibile $i \in \mathcal{V}$:** tutte e 4 le funzioni $g_i^k \ge 0$ (per $\alpha < \pi/2$).
* **Oggetto escluso $j \notin \mathcal{V}$:** almeno una delle 4 condizioni fallisce ($\max_k (-g_j^k) > 0$). In forma liscia (Slide 30):
  $$e_j = \frac{1}{\beta}\log\sum_{k=1}^4 e^{-\beta g_j^k} - \frac{\log 4}{\beta} \le \max_k(-g_j^k)$$
  Così $e_j \ge 0 \implies j$ escluso, e $e_j$ entra insieme alle $g_k$ nella funzione barriera della cella.

### 2.3 Approssimazione Liscia (*Soft-Min* — Slide 28–29)
Dato l'insieme di tutte le funzioni attive della cella $\{g_1, \dots, g_m\}$ (incluse le $e_j$ degli oggetti esclusi), la cella è approssimata dall'interno tramite:
$$\Phi_\beta(x) = -\frac{1}{\beta}\log\sum_{k=1}^m e^{-\beta\, s(g_k(x))}$$
dove $s(\cdot)$ è una saturazione sui margini positivi (es. $s(u) = u$ per $u \le 0$ e $s(u) = \delta\tanh(u/\delta)$ per $u > 0$) in modo che:
* fuori dalla cella $\nabla \Phi_\beta$ punti verso l'interno;
* dentro la cella il massimo di $\Phi_\beta$ coincida con il **centro analitico**, lontano da tutti i muri.

---

## 3. Invarianze del Punto di Vista, Mapping ed Esplorazione Attiva

### 3.1 Le 3 Regole di Invarianza (Slide 15 & 36)
1. **R1 — Rotazione sul posto (movimento lungo la fibra $S^1$):** gli oggetti entrano o escono dal cono visivo, ma **le relazioni tra gli oggetti che restano visibili non cambiano mai**.
2. **R2 — Attraversamento della retta $p_a p_b$ (solo traslazione):** cambia il segno del solo `left of(a, b)`.
3. **R3 — Attraversamento dell'asse perpendicolare di $p_a p_b$ (solo traslazione):** cambia il segno del solo `in front of(a, b)`.

*Ordine ciclico e Order Type (Slide 16):* camminando attorno a una coppia si visitano le 4 viste in un ordine ciclico fisso; con 3 oggetti le 6 viste laterali sono separate da singole trasposizioni determinate dall'*order type* (orientamento della tripla, invariante sotto moti rigidi).

### 3.2 Algoritmo di Mapping + Esplorazione (`Sweep` + `Probe` — Slide 36–40)
Nel caso esatto (assunzioni **E1**: nessuna omissione/allucinazione; **E2**: primitive event-triggered finché $z$ cambia, un muro alla volta; **E3**: ogni classe $z$ è un unico stato connesso):
1. **Navigazione lungo traiettoria con eventi:** esegue la primitiva corrente finché $z \neq z'$, identifica il muro $w$ attraversato verificandolo contro R1/R2/R3, aggiunge nodo $z'$ e arco etichettato $(w, \text{rot/trans})$.
2. **Sweep ($360^\circ$ sul posto ad ogni waypoint):** campiona l'intera fibra $S^1$ sopra $q$, scoprendo tutti gli stati e tutti gli archi di visibilità (archi neri) attorno al waypoint.
3. **Probe (su ogni arco di heading con $|\mathcal{V}| \ge 2$):** si orienta lungo **diversi heading distribuiti sull'arco** (non solo il centro, altrimenti non si intersecano le rette/assi di tutte le coppie!), trasla in avanti fino al primo evento, torna indietro passando per lo start fino al primo evento opposto, e rientra allo start. Scopre così gli archi di relazione mancanti (archi rossi).
   * Esempio a 2 oggetti: **7 stati, 14 archi** (9 dalla traiettoria, +2 dagli Sweep, +3 dai Probe).
   * Esempio a 3 oggetti: **28 stati, 75 archi** scoperti per esplorazione.

---

## 4. Navigazione Simbolica (`Dijkstra + Funnel` — Slide 43–46)

* **Obiettivo:** un predicato sulle osservazioni (es. *"entrambi gli oggetti visibili e $a$ a sinistra di $b$"*), che seleziona un insieme di stati target sulla mappa.
* **Pianificazione globale su grafo:** algoritmo di **Dijkstra** sullo state graph con costo `1` per arco di rotazione e `3` per arco di traslazione (più penalità sugli archi falliti).
* **Esecuzione closed-loop arco per arco ($u \to v$ attraverso il muro $k$):**
  1. **Fase 1 (`Centre`):** risalita del gradiente di $\Phi_u = \mathrm{softmin}_j\, s(\sigma_j g_j)$ tramite **differenze finite su $(x, y, \theta)$** con passo adattivo (nessuna derivata analitica del sensore richiesta), fino al centro analitico di $u$.
  2. **Fase 2 (`Open the Gate`):** risalita del gradiente di
     $$\Phi_{u \to v} = \mathrm{softmin}\big(\{s(\sigma_j g_j)\}_{j \neq k},\; s(-\sigma_k g_k)\big)$$
     dove il muro target $k$ è invertito (vogliamo oltrepassarlo) mentre tutti gli altri muri restano attivi come *guard rail* per impedire di uscire dalla faccia sbagliata.
  3. **Stop su evento:** appena $z$ cambia ci si ferma. Se $z = v$ si passa all'arco successivo; altrimenti si penalizza $(u, v)$ e si ripianifica in closed-loop dal nuovo stato raggiunto.

---

## 5. Problemi Aperti (Slide 46) e Contributi della Tesi

Nelle slide finali il caso validato assume posa robot nota, posizioni $p_i$ note e sensore esatto. I passi di ricerca dichiarati — che costituiscono il percorso incrementale della tesi — sono:
1. **Stima online dei muri $g_k$ dagli eventi (senza $p_i$ note a priori):** durante due *Sweep* a $360^\circ$ da waypoint collegati da odometria locale, gli angoli di ingresso e uscita $\theta_{\text{enter}}, \theta_{\text{exit}}$ di un oggetto $p_i$ forniscono il bearing esatto $\varphi_i(q) = \frac{\theta_{\text{enter}} + \theta_{\text{exit}}}{2}$. Intersecando due raggi si stima $\hat{p}_i$ e si costruiscono tutte le funzioni $g_k$ necessarie al *Funnel*.
2. **Gestione del rumore del sensore reale (VLM / Detector):** vicino ai muri ($g_k \approx 0$) l'osservazione oscilla e può violare ordini totali o invarianze R1–R3. Qui si innestano `IntraFrameQSRSanitizer` (chiusura DAG priva di cicli) e `SemanticTemporalFilter` (isteresi + voting).
3. **Punti di stallo del gradiente (*Stuck points*):** aggiunta di un potenziale a vortice lungo i muri o fallback di rotazione equivalente per sbloccare il *Funnel* su celle strette.
4. **Rilassamento di E3 (Perceptual Aliasing & Oggetti Multipli):** disambiguazione di oggetti della stessa classe tramite relazioni / attributi VLM e risoluzione dell'aliasing tramite *order type* e `TopologicalBayesFilter`.
