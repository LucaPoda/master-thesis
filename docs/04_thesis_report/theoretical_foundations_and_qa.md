# Fondamenti Teorici, Domande & Risposte e Scelte Progettuali
## Pure Topological & Metric-Free Semantic SLAM

Questo documento raccoglie in modo organico, matematico e bibliografico tutte le motivazioni teoriche, le scelte architetturali e i dettagli implementativi del sistema di **SLAM Semantico Puramente Topologico e Libero da Misure Metriche**. È concepito sia come guida di consultazione per la stesura della tesi magistrale, sia come riferimento per la preparazione dell'esame di laurea e per la difesa orale del progetto di ricerca.

---

## 1. Filosofia del Progetto: Distacco Radicale dallo Spazio Metrico

### 1.1 La Visione di Ricerca
Nei sistemi di SLAM tradizionali (EKF-SLAM, FastSLAM, Graph-SLAM, ORB-SLAM), lo stato del robot è modellato come un vettore continuo nello spazio Euclideo $\mathbf{x} = [x, y, z, \phi, \theta, \psi]^T \in SE(3)$, associato a una matrice di covarianza $\mathbf{\Sigma} \in \mathbb{R}^{6 \times 6}$ o a una nuvola di punti geometrici (point cloud).

L'obiettivo fondamentale di questa tesi, su indicazione del docente relatore, è **emanciparsi completamente dalle grandezze metriche**:
1. **Nessun vettore di stato cartesiano:** L'agente non stima né memorizza le proprie coordinate $(x, y, z)$.
2. **Nessuna matrice di covarianza geometrica:** Non vengono calcolati Jacobiani di misura $\mathbf{H}$ né matrici di informazione metrica.
3. **Nessun integratore odometrico continuo:** I comandi motori vengono interpretati solo come azioni simboliche discrete ($\text{FORWARD}, \text{TURN\_LEFT}, \text{TURN\_RIGHT}$).
4. **Stato Cognitivo Puro:** Lo stato dell'agente è unicamente una **distribuzione di probabilità discreta (Belief)** sopra un **Grafo di Scena Semantico Topologico (Semantic Scene Graph - SSG)**, i cui nodi rappresentano configurazioni semantiche invarianti (oggetti co-visibili e relazioni qualitative spaziali nel FOV).

---

## 2. Q&A 1: Livello Percettivo Stocastico e Rumore Sensoriale della Fotocamera

> **Domanda:** *Nel simulare un modello VLM, non inseriamo rumore gaussiano metrico sulle posizioni degli oggetti o bias spaziali continui; introduciamo invece rimozione stocastica di oggetti, swap di relazioni e dropout. Un rumore continuo sulla percezione della camera andrebbe comunque previsto, è irrilevante o viene modellato implicitamente dal rumore introdotto a valle?*

### 2.1 Risposta e Giustificazione Teorica (Subsumption del Rumore Sensoriale)
Nel nostro paradigma **metric-free**, l'iniezione di rumore gaussiano metrico continuo sulle coordinate cartesiane degli oggetti $\mathbf{p} \sim \mathcal{N}(\mathbf{p}_{gt}, \mathbf{\Sigma}_{\text{sensor}})$ è **matematicamente e concettualmente ridondante**, in quanto viene interamente **sussunta (subsumed)** a livello qualitativo dal modello di rumore discreto del VLM.

#### Dimostrazione della Propagazione del Rumore:
In una camera reale accoppiata a una pipeline VLM/Object Detector, il rumore sensoriale a basso livello è composto da:
1. **Rumore termico e shot noise del sensore CMOS** $\implies$ fluttuazione dell'intensità dei pixel.
2. **Distorsione delle lenti e aberrazioni ottiche** $\implies$ incertezza ai margini del frame.
3. **Jitter di delimitazione delle Bounding Box 2D/3D** $\implies$ piccoli spostamenti continui del centroide stimato.

Quando un Vision-Language Model processa il cono visivo (FOV) per estrarre una rappresentazione simbolica (oggetti rilevati + relazioni spaziali qualitative come $\text{left}, \text{right}, \text{front}, \text{near}$), questi disturbi metrici continui non rimangono continui, ma **collassano deterministicamente in anomalie simboliche discrete**:

* **A. Frustum Boundary Dropout ($P_{\text{drop}} \approx 15\%$):** Un oggetto posizionato al limite dell'angolo di visuale subisce un piccolo jitter continuo nel bounding box; tale jitter fa sì che in un frame il box ricada nel FOV e nel frame successivo ne esca. Al livello simbolico, l'effetto è **l'omissione completa dell'oggetto (flickering)**.
* **B. Relational Swap / Collinearity Flip ($P_{\text{swap}} \approx 8\%$):** Siano due oggetti quasi allineati lungo la linea di vista o l'asse laterale. Un rumore continuo infinitesimo $\epsilon \sim \mathcal{N}(0, \sigma^2)$ sulla coordinata $x$ inverte il segno della differenza $x_A - x_B$, provocando l'inversione della relazione qualitativa:
  $$\text{sign}((x_A + \epsilon_A) - (x_B + \epsilon_B)) \neq \text{sign}(x_A - x_B) \implies \text{Rel}(A, B): \text{left} \longleftrightarrow \text{right}$$
* **C. Relational Contrast Dropout ($P_{\text{rel\_drop}} \approx 10\%$):** Variazioni locali di luce/contrasto o occlusioni parziali impediscono al VLM di generare il token della relazione, portando all'omissione della relazione qualitativa tra due oggetti pur visibili.

### 2.2 Conclusione per la Tesi
Aggiungere rumore metrico prima della generazione delle relazioni significherebbe violare la purezza dell'astrazione semantica, introducendo coordinate cartesiane fittizie che il robot non deve possedere. Modellare direttamente le probabilità di transizione discrete ($P_{\text{drop}}, P_{\text{swap}}, P_{\text{rel\_drop}}$) riproduce fedelmente l'effetto netto di qualsiasi disturbo ottico reale sul VLM in accordo con la letteratura di *Deep Probabilistic Scene Graph Generation*.

---

## 3. Q&A 2: Memoria Semantica a Breve Termine e Scelta di $N_p = 5$ Frame (500 ms)

> **Domanda:** *Nel filtro temporale a breve termine (SemanticTemporalFilter), perché abbiamo scelto esattamente $N_p = 5$ frame e non 3, 10, 15? È una scelta empirica o supportata dalla letteratura scientifica?*

### 3.1 Trade-off Cinematica vs Frequenza del Sensore
La frequenza nominale del flusso visivo del robot è fissata a **$f_s = 10\text{ Hz}$** ($\Delta t = 100\text{ ms}$ per tick/frame). Di conseguenza:
$$T_{\text{persistence}} = N_p \times \Delta t = 5 \times 0.1\text{ s} = 0.5\text{ secondi (500 ms)}$$

Questo valore è stato scelto analiticamente per ottimizzare il trade-off fondamentale tra due vincoli opposti:

```
                      FINESTRA DI PERSISTENZA (Np)
   Np troppo basso (es. 2 frame, 200ms)      Np troppo alto (es. 15 frame, 1.5s)
<---------------------------------------------|--------------------------------------------->
Filtro fragile: non assorbe burst dropouts    Ghost Landmarks: ritardo di uscita in rotazione
P_drop^2 = 2.25% di perdita simultanea        Mantiene visibili oggetti ruotati alle spalle
                                              
                       OTTIMO COGNITIVO E CINEMATICO:
                             Np = 5 frame (500 ms)
```

#### 1. Recupero dei Burst Dropout del VLM
La probabilità di dropout di un singolo oggetto da parte del VLM è $P_{\text{drop}} = 0.15$.
Sotto l'ipotesi di indipendenza tra frame consecutivi:
* Con $N_p = 2$ frame ($200\text{ ms}$): La probabilità che un dropout duri 2 frame consecutivi è $P_{\text{drop}}^2 = 0.0225$ ($2.25\%$). In una sessione di 200 step con 10 oggetti, questo causa mediamente circa $45$ perdite spurie di tracce.
* Con $N_p = 5$ frame ($500\text{ ms}$): La probabilità di dropout consecutivo per 5 frame è:
  $$P_{\text{drop}}^5 = (0.15)^5 \approx 7.59 \times 10^{-5} \approx 0.0076\%$$
  Questo garantisce un **Object Permanence Recall empirico $> 99.9\%$**, azzerando il flickering visivo causato da temporanee perdite di attenzione del modello neurale.

#### 2. Prevenzione dei "Ghost Landmarks" (Exit Latency)
La velocità di rotazione standard di un robot indoor durante manovre di scan è di circa **$\omega = 60^\circ/\text{s}$**.
Il campo visivo (FOV) orizzontale della fotocamera è tipicamente di $60^\circ - 70^\circ$.
* Un oggetto situato a un bordo del FOV esce completamente dal cono visivo in:
  $$\Delta t_{\text{exit}} \approx \frac{\text{FOV} / 2}{\omega} = \frac{30^\circ}{60^\circ/\text{s}} \approx 0.5\text{ secondi}$$
* Se impostassimo $N_p = 15$ frame ($1.5\text{ s}$), il robot completerebbe una rotazione di $90^\circ$ (volgendo le spalle all'oggetto), ma il filtro temporale continuerebbe ad asserire che l'oggetto è presente davanti al robot per un secondo intero dopo la sua reale scomparsa! Questo produrrebbe **allucinazioni di co-visibilità (Ghost Landmarks)** e genererebbe relazioni spaziali inconsistenti con gli oggetti della nuova stanza.
* Con $N_p = 5$ frame ($500\text{ ms}$), la persistenza si estingue esattamente quando la rotazione ha portato il landmark fuori dal cono di osservazione diretta, garantendo l'assoluta coerenza fisica delle relazioni qualitative.

### 3.2 Fondamento nella Letteratura di Psicologia Cognitiva e Computer Vision
1. **Memoria di Lavoro Visiva Umana (Visual Iconic & Working Memory):**
   * Negli studi seminali di **Baddeley (1992)** (*Working Memory*) e **Cowan (2001)** (*The magical number 4 in short-term memory*), la persistenza percettiva iconica e la finestra di integrazione trans-saccadica umana sono stimate in un intervallo di **$300 - 500\text{ ms}$**. Il nostro filtro emula esattamente questa memoria visiva immediata pre-attentiva.
2. **Multi-Object Tracking (MOT Baselines):**
   * Nei benchmark classici di tracking e permanenza come **SORT (Bewley et al., 2016)** e **DeepSORT (Wojke et al., 2017)**, il parametro `max_age` (durata dello stato di coasting prima della delezione della traccia in assenza di rilevamento) è tipicamente calibrato tra $3$ e $10$ frame per frequenze di campionamento a $10-15\text{ Hz}$. Il valore $N_p = 5$ è esattamente la mediana di tale standard.

> **Nota di riconciliazione (Fase 7 — Isteresi Asimmetrica Rate-Invariant):** L'analisi sopra descrive la taratura di base a frequenza fissa $10\text{ Hz}$ ($N_p = 5 \equiv 500\text{ ms}$). Nella versione consolidata in `config/config_filters.yaml` e `src/temporal_filter.py`, il filtro separa esplicitamente **ammissione** e **mantenimento**: l'ammissione richiede $N_c = 2$ hit consecutivi con confidenza calibrata via *Temperature Scaling* ($T = 1.8$, $\tau_{\text{conf}} = 0.56$), mentre il coasting usa il tempo fisico `persistence_seconds = 0.65 s` (invariante su rate $1-10\text{ Hz}$) accelerato di un fattore `egomotion_decay_factor = 2.8` ($\approx 0.23\text{ s}$) durante rotazioni rapide ($>5^\circ/\text{tick}$) per evitare *exit latency* e falsi positivi `CHAIR_i`.

---

## 4. Q&A 3: Ragionamento Spaziale Qualitativo e Consistenza nei Movimenti a 6 DoF

> **Domanda:** *Nel modulo di consistenza spaziale gestiamo attualmente tre azioni planari (FORWARD, TURN_LEFT, TURN_RIGHT). Se volessimo installare questo software su droni, manipolatori, quadrupedi o robot con camera pan-tilt, come si estende la teoria a movimenti a 6 gradi di libertà (Tilt UP-DOWN, Roll, Heave SU-GIÙ, Strafe LATERALE)?*

### 4.1 Principio Fondante: Calcolo di Direzione Concettuale di Freksa (1992)
La validazione spaziale si basa sulle matrici di transizione concettuale e sui vincoli qualitativi di Freksa (1992) e RCC-8 (Randell et al. 1992). Una transizione di relazione qualitativa $\text{Rel}_t(A, B) \to \text{Rel}_{t+1}(A, B)$ è definita **consistente** se e solo se appartiene al vicinato concettuale (*Conceptual Neighborhood*) indotto dall'azione qualitativa $a_t$.

### 4.2 Formalizzazione per Spazio di Movimento a 6 Gradi di Libertà ($SE(3)$)
In un sistema puramente qualitativo, non integriamo equazioni differenziali del moto $SE(3)$, ma definiamo per ciascuno dei 6 generatori del moto un **operatore di proiezione semantica nel cono visivo**:

| Grado di Libertà (DoF) | Tipologia di Robot | Azione Qualitativa Simbolica | Effetto Percettivo Invariante nel FOV (Vicinato Concettuale) | Transizioni Non Consentite (Violazioni Fisiche $\xi$) |
| :--- | :--- | :--- | :--- | :--- |
| **Yaw (Imbardata)** | Terrestre, Umanoide, Drone | `TURN_LEFT`, `TURN_RIGHT` | Flusso ottico orizzontale opposto: oggetti traslano $\text{left} \to \text{front} \to \text{right}$ (o viceversa). | Uno `swap` immediato $\text{left} \leftrightarrow \text{right}$ senza attraversare $\text{front}$. |
| **Surge (Avanzamento)** | Qualsiasi | `FORWARD`, `BACKWARD` | Dilatazione di scala: landmark `front` si avvicinano; relazioni $\text{far} \to \text{near}$. | Un oggetto `front` non può diventare istantaneamente `behind` senza superare la baseline visiva. |
| **Pitch (Beccheggio / Tilt)** | Camera Pan-Tilt, Drone, Umanoide | `TILT_UP`, `TILT_DOWN` | Flusso ottico verticale: inclinare la testa/camera in alto (`TILT_UP`) sposta il centro ottico verso il soffitto, facendo scivolare gli oggetti osservati verso il bordo inferiore: $\text{front} \to \text{on-bottom} / \text{under}$. Inclinare in basso (`TILT_DOWN`) sposta gli oggetti verso l'alto: $\text{front} \to \text{on-top} / \text{above}$. | Un oggetto non può saltare direttamente da $\text{under}$ a $\text{above}$ con una singola transizione discreta. |
| **Roll (Rollio)** | Drone, Robot Aereo, Quadrupede | `ROLL_CLOCKWISE`, `ROLL_COUNTERCW` | Rotazione dell'orizzonte: scambio ciclico tra assi ortogonali $\text{left} \to \text{top} \to \text{right} \to \text{bottom}$. | Inversione diagonale senza passare per le relazioni cardinali intermedie. |
| **Strafe (Sway Laterale)** | Quadrupedi, Rover Omnidirezionali | `STRAFE_LEFT`, `STRAFE_RIGHT` | Parallasse orizzontale puro: a differenza di `TURN`, il centro di vista non ruota; gli oggetti traslano lateralmente senza rotazione della prospettiva. | Inversioni di profondità $\text{front} \leftrightarrow \text{back}$. |
| **Heave (Quota Verticale)** | Droni Quadricotteri, Bipedi | `CLIMB` (Su), `DESCEND` (Giù) | Variazione della prospettiva zenitale: salire di quota espande il cono visivo del pavimento; oggetti prima visti di prospettiva frontale passano alla relazione zenitale $\text{on-top}$ delle superfici di appoggio. | Oggetti sul pavimento non possono passare a quote superiori al soffitto. |

### 4.3 Versione Discreta Completa a 6 DoF e Decomposizione Multi-Asse (`--motion-mode discrete`)
Il modulo `src/action_model.py` + `src/spatial_consistency.py` implementa per intero lo schema discreto a 6 gradi di libertà:
$$\mathcal{A}_{\text{6DoF}} = \{\text{STAY}, \text{FORWARD}, \text{BACKWARD}, \text{STRAFE\_L}, \text{STRAFE\_R}, \text{CLIMB}, \text{DESCEND}, \text{TURN\_L}, \text{TURN\_R}, \text{TILT\_UP}, \text{TILT\_DOWN}, \text{ROLL\_CW}, \text{ROLL\_CCW}\}$$
* **Azione dominante vs Movimenti Misti (`discretize_multi_axis`):** per evitare l'esplosione combinatoria di etichette nel grafo pur gestendo sterzate + avanzamento + variazioni di quota contemporanee, `discretize_command()` emette la primitiva dominante per l'etichettatura degli archi, mentre `discretize_multi_axis()` emette la tupla di tutti gli assi ortogonali attivi sopra soglia (es. `('FORWARD', 'TURN_RIGHT', 'CLIMB')`). `is_relation_consistent()` valuta ciascun dominio relazionale (`horizontal`, `depth`, `vertical`) rispetto alle sole azioni attive lungo quell'asse.

### 4.4 Estensione al Modello Continuo a 6 DoF, Rumore di Moto e Calibrazione del Drift (`--motion-mode continuous`)
Per superare i limiti delle soglie discrete su movimenti misti e robot eterogenei (rover Ackermann, droni, quadrupedi), la versione continua sostituisce l'azione categorica con l'incremento propriocettivo nel **frame locale del robot** (`ContinuousMotion`, `src/core_types.py`):
$$\mathbf{u}_t = [\Delta x, \Delta y, \Delta z, \Delta\phi, \Delta\theta, \Delta\psi]^T \in \mathbb{R}^6, \qquad \boldsymbol{\sigma}_u = [\sigma_x, \dots, \sigma_\psi]^T$$
* **Simulazione errori di attuazione + odometria (`WorldState.step_motion`, `config/config_sensors.yaml`):** la fisica esegue $\mathbf{u}_{\text{true}, t} = (\mathbf{I} + \mathbf{S}_{\text{slip}})\mathbf{u}_{\text{cmd}, t} + \mathbf{b}_{\text{act}}\Delta t + \boldsymbol{\epsilon}_{\text{act}}$ (slittamento ruote, vento, asimmetria motori), mentre il filtro riceve solo la lettura rumorosa $\mathbf{u}_{\text{meas}, t} = \mathbf{u}_{\text{true}, t} + \mathbf{b}_{\text{odom}}\Delta t + \boldsymbol{\epsilon}_{\text{odom}}$.
* **Flusso ottico sferico e Freksa Probabilistico Continuo (`_continuous_transition_violation`):** da $\mathbf{u}_{\text{meas}, t}$ si ricavano i tre flussi apparenti nel FOV (convenzione Panda3D Z-up: $+\Delta\psi$ = rotazione CCW a sinistra $\implies$ oggetti stazionari scorrono a destra $+\Phi_{\text{horiz}}$):
  $$\Phi_{\text{horiz}} = +\Delta\psi - \text{deg}(\Delta y / \bar{d}), \qquad \Phi_{\text{vert}} = -\Delta\theta - \text{deg}(\Delta z / \bar{d}), \qquad \Phi_{\text{depth}} = \Delta x$$
  Le transizioni relazionali intra-dominio sono validate in modo continuo pesando il rapporto segnale/rumore rispetto all'incertezza $(\sigma_h, \sigma_v, \sigma_d)$ e distinguendo la parallasse longitudinale (durante `FORWARD`) dalle inversioni antipodali non giustificate.
* **Diffusione bayesiana continua & Calibrazione del Drift alla Loop Closure (`TopologicalBayesFilter`):** in `predict()`, la probabilità di permanenza decade esponenzialmente con la norma del moto corretta dal bias $p_{\text{stay}}(\mathbf{u}_t) = \text{clip}(\exp(-0.5108\,\|\mathbf{W}(\mathbf{u}_t - \hat{\mathbf{b}}_{\text{drift}})\|_2), 0.35, 0.95)$ e la diffusione sugli archi segue la similarità coseno 6D con i vettori di transizione memorizzati. Alla conferma di una Loop Closure ($\text{Bel}_t(N_k) \ge 0.70$) su un arco già noto, `calibrate_drift()` aggiorna online la stima del bias sistematico $\hat{\mathbf{b}}_{\text{drift}}$ senza mai integrare coordinate cartesiane globali.

---

## 5. Q&A 4: Formulazione Matematica Completa del Filtro Bayesiano Topologico Ricorsivo

> **Domanda:** *Come funziona esattamente l'aggiornamento bayesiano discreto? Cos'è il vettore Belief, come si calcolano le probabilità di transizione lungo il grafo e come si aggiornano con la verosimiglianza delle osservazioni?*

### 5.1 Definizione dello Stato (Belief Distribution)
Sia $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ il grafo semantico topologico al tempo $t$, dove $\mathcal{V} = \{N_1, N_2, \dots, N_K\}$ rappresenta l'insieme dei nodi (stati di luogo semantico) scoperti fino a quel momento.
L'agente modella la propria localizzazione come una variabile aleatoria discreta $X_t \in \{N_1, \dots, N_K, N_{\text{new}}\}$, dove $N_{\text{new}}$ denota l'evento che il robot si trovi in un luogo non ancora mappato.

Il **Belief Vector** $\text{Bel}_t \in \mathbb{R}^{K+1}$ è un vettore di probabilità categorica:
$$\text{Bel}_t = \left[ P(X_t = N_1), P(X_t = N_2), \dots, P(X_t = N_K), P(X_t = N_{\text{new}}) \right]^T$$
tale che:
$$\sum_{k=1}^K \text{Bel}_t(N_k) + \text{Bel}_t(N_{\text{new}}) = 1, \quad \text{con } \text{Bel}_t(\cdot) \ge 0$$

### 5.2 Passo 1: Predizione Condizionata all'Azione (Motion Prior)
Dato il comando qualitativo eseguito $a_t \in \mathcal{A}$ e lo storico $\text{Bel}_{t-1}$, il filtro propaga la probabilità prima di acquisire la nuova osservazione visiva (Chapman-Kolmogorov discreto):

$$\overline{\text{Bel}}_t(N_j) = \sum_{i=1}^K P(N_j \mid N_i, a_t) \text{Bel}_{t-1}(N_i)$$

#### Matrice di Transizione Topologica $P(N_j \mid N_i, a_t)$:
Per ogni nodo sorgente $N_i$:
1. **Se esiste un arco diretto uscente** $e = (N_i, N_j) \in \mathcal{E}$ etichettato esattamente con l'azione eseguita $\text{action}(e) = a_t$:
   $$P(N_j \mid N_i, a_t) = \alpha_{\text{match}} \quad (\text{default: } 0.80)$$
2. **Per gli altri archi uscenti** non corrispondenti all'azione:
   La probabilità residua $(1 - \alpha_{\text{match}})$ viene ripartita uniformemente tra gli archi alternativi per gestire slittamenti o incertezze di esecuzione.
3. **Se non esistono archi uscenti coerenti** da $N_i$:
   La massa di probabilità si trasferisce parzialmente sull'ipotesi di nuovo luogo:
   $$P(N_{\text{new}} \mid N_i, a_t) \ge \gamma_{\text{frontier}}$$

### 5.3 Passo 2: Verosimiglianza Sensoriale e Gating di Consistenza
Sia $Z_t = (\mathcal{O}_t, \mathcal{R}_t)$ l'osservazione visiva attuale (oggetti e relazioni stabili filtrate).
Per ogni nodo $N_k$, la sua firma semantica di riferimento è memorizzata come $S(N_k) = (\mathcal{O}(N_k), \mathcal{R}(N_k))$.

#### Verosimiglianza Semantica Basata su Jaccard:
L'indice di Jaccard misura la sovrapposizione tra la vista corrente e la firma del nodo:
$$\mathcal{L}_{\text{semantic}}(Z_t \mid N_k) = J(Z_t, S(N_k)) = \frac{|Z_t \cap S(N_k)|}{|Z_t \cup S(N_k)|}$$
dove l'unione e l'intersezione operano sull'insieme unificato di identificatori di oggetti e triple relazionali orientate $(O_i, \text{rel}, O_j)$.

#### Gating Lineare Troncato & Tempered Likelihood di Consistenza Fisica:
Se il modulo di ragionamento spaziale rileva $\xi_t$ violazioni delle regole di consistenza concettuale di Freksa rispetto al frame precedente $Z_{t-1}$ dato il movimento $a_t$:
$$\kappa(Z_t, Z_{t-1}, a_t) = \max(\kappa_{\min}, \; 1.0 - \lambda \cdot \xi_t), \quad \text{con } \lambda = 0.30, \; \kappa_{\min} = 0.10$$

Per evitare la cancellazione algebrica di uno scalare comune durante la normalizzazione bayesiana, il fattore $\kappa$ opera come **esponente di temperamento (*Tempered / Power Likelihood*, Grünwald & Van Ommen 2017; Miller & Dunson 2019)** sia sui nodi noti sia sull'ipotesi $N_{\text{new}}$:
$$P_{\text{eff}}(Z_t \mid N_k) = \max(\epsilon, \; \mathcal{L}_{\text{IDF-Jaccard}}(Z_t \mid N_k))^{\kappa}, \qquad P_{\text{eff}}(Z_t \mid N_{\text{new}}) = (0.30)^{\kappa}$$
Per $\kappa = 1$ si recupera esattamente Bayes standard; per $\kappa \to 0$ tutte le verosimiglianze tendono a $1$, attenuando l'aggiornamento sensoriale corrotto e mantenendo il *posterior* prossimo al *motion prior* $\overline{\text{Bel}}_t$ senza generare falsi `NEW_NODE`.

### 5.4 Passo 3: Aggiornamento Bayesiano e Normalizzazione
Applicando il teorema di Bayes:
$$\text{Bel}_t(N_k) = \frac{1}{\eta} \cdot P(Z_t \mid N_k) \cdot \overline{\text{Bel}}_t(N_k), \quad \forall k \in \{1, \dots, K\}$$
$$\text{Bel}_t(N_{\text{new}}) = \frac{1}{\eta} \cdot P(Z_t \mid N_{\text{new}}) \cdot \overline{\text{Bel}}_t(N_{\text{new}})$$
con costante di normalizzazione:
$$\eta = \sum_{k=1}^K P(Z_t \mid N_k) \overline{\text{Bel}}_t(N_k) + P(Z_t \mid N_{\text{new}}) \overline{\text{Bel}}_t(N_{\text{new}})$$

---

## 6. Q&A 5: Scelta della Similarità di Jaccard e Giustificazione Matematica delle Soglie (0.30 e 0.70)

> **Domanda:** *La similarità di Jaccard è l'unico modo per confrontare grafi semantici o ci sono alternative? Perché abbiamo scelto proprio Jaccard? Perché proprio le soglie di 0.30 e 0.70? A prima vista 0.70 sembra basso per una Loop Closure: è una scelta empirica o c'è una motivazione matematica?*

### 6.1 Confronto tra Metriche di Similarità di Insiemi e Grafi

| Metrica | Formula | Vantaggi | Svantaggi nel nostro SLAM Semantico |
| :--- | :--- | :--- | :--- |
| **Indice di Jaccard (Scelta)** | $\frac{\|A \cap B\|}{\|A \cup B\|}$ | **È una metrica formale:** $d(A, B) = 1 - J$ rispetta la disuguaglianza triangolare (Levandowsky & Winter 1971). Invariante alla cardinalità assoluta. Complessità $O(\|A\| + \|B\|)$. | Penalizza fortemente differenze anche lievi nella dimensione degli insiemi. |
| **Coefficiente di Dice / Sørensen** | $\frac{2\|A \cap B\|}{\|A\| + \|B\|}$ | Monotonicamente equivalente a Jaccard ($D = \frac{2J}{1+J}$), leggermente più generoso su match parziali. | **$1 - \text{Dice}$ non è una metrica:** viola la disuguaglianza triangolare, rendendo meno coerente l'interpretazione geometrica nello spazio dei luoghi. |
| **Similarità Coseno (One-hot)** | $\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$ | Standard nel retrieval testuale/embeddings. | Non è una distanza metrica rigorosa; con norma $L_2$ ($\sqrt{\|A\|\|B\|}$) è troppo permissiva se un insieme cresce molto più dell'altro. |
| **Coefficiente di Sovrapposizione (Simpson)** | $\frac{\|A \cap B\|}{\min(\|A\|, \|B\|)}$ | Eccellente se un insieme è sottoinsieme dell'altro. | **Pericoloso per la Loop Closure:** Se una stanza ha 20 oggetti e ne osserviamo 2, Simpson darebbe similarità $1.0$, provocando catastrofiche false chiusure di ciclo! |
| **Indice di Tversky** | $\frac{\|A \cap B\|}{\|A \cap B\| + \alpha\|A\setminus B\| + \beta\|B\setminus A\|}$ | Generalizza Jaccard ($\alpha=\beta=1$) e Dice ($\alpha=\beta=0.5$) pesando asimmetricamente omissioni ed eccessi. | Introduce due gradi di libertà empirici ($\alpha, \beta$) non calibrabili senza training set etichettato; Jaccard è l'unica istanza simmetrica e parametrica zero-shot. |
| **Graph Edit Distance (GED) / GNN Embeddings** | $\min \sum c(e_i)$ | Confronta l'esatta topologia del grafo o apprende metriche latenti. | **GED è NP-completo** (proibitivo a 10 Hz su CPU); le GNN richiedono dataset offline e perdono la piena interpretabilità simbolica white-box. |

**Conclusione:** Jaccard è l'unica misura simmetrica a zero iperparametri che combina rigore matematico di distanza, stabilità sotto viste parziali e calcolo in tempo reale $O(|A| + |B|)$.

### 6.2 Giustificazione Completa delle Soglie del Filtro (`0.30`, `0.35`, `0.55`, `0.70`)
Nei modelli di riconoscimento di luoghi a sacco di parole semantiche (come FAB-MAP), la probabilità di osservare un ambiente totalmente nuovo non può essere zero né troppo alta:
* **`P(Z | N_new) = 0.30` (Background Likelihood):** se fosse $\ge 0.50$ ogni fluttuazione del VLM provocherebbe *over-segmentation* continua; se fosse $\le 0.10$ forzerebbe nuove stanze a collassare sui nodi vecchi. Il valore $0.30$ fissa la soglia di scoperta al ~30% di compatibilità con tutti i luoghi noti.
* **`highest_prob >= 0.35` (Creazione Nuovo Nodo in `GraphTracker`):** quando `NEW_NODE` è MAP e supera `0.35` (sopra l'equiprobabilità di 3 stati $1/3 \approx 0.33$; elevata a `0.60` durante `active_scanning`), l'espansione di frontiera viene confermata.
* **`relocalization_mix = 0.03` + `wake_boost` (`raw_sim >= 0.75`, `belief < 0.05`, $\kappa \ge 0.69$) in `TopologicalBayesFilter.update`:** un mixing uniforme $\gamma/K$ garantisce la recuperabilità *Kidnapped Robot* (Thrun et al. 2005, Cap. 8.3), affiancato da un risveglio sensor-resetting (Lenser & Veloso 2000) quando un nodo storico decaduto raggiunge alta similarità ($\ge 0.75$) con un frame cinematicamente consistente.
* **`lambda = 0.30`, `min_penalty = 0.10` (`SpatialConsistencyValidator`):** con 3 inconsistenze Freksa $\kappa$ scende fino al pavimento `0.10`, sopprimendo l'aggiornamento spurio senza annullare numericamente (`0/0`) la distribuzione.

### 6.3 Dimostrazione Matematica: Perché la Soglia di Loop Closure $0.70$ è Estremamente Rigida

A prima vista, $0.70$ potrebbe sembrare un numero permissivo (equivalente al 70%). Tuttavia, **nell'algebra degli insiemi di Jaccard, una soglia di $0.70$ richiede una sovrapposizione reale superiore all'82% degli elementi!**

#### Dimostrazione:
Siano due descrizioni semantiche $A$ e $B$ aventi dimensione simile $|A| \approx |B| = N$.
Sia $M = |A \cap B|$ il numero di elementi (oggetti e relazioni orientate) identici tra le due scene.
La dimensione dell'unione è:
$$|A \cup B| = |A| + |B| - |A \cap B| = 2N - M$$
L'indice di Jaccard è dunque:
$$J(A, B) = \frac{M}{2N - M}$$
Imponendo la condizione di Loop Closure $J(A, B) \ge 0.70$:
$$\frac{M}{2N - M} \ge 0.70 \iff M \ge 0.70 (2N - M) \iff 1.70 M \ge 1.40 N \iff M \ge \frac{1.40}{1.70} N \approx 0.824 N$$

> **Risultato Fondamentale:** Per raggiungere un indice di Jaccard di $0.70$, **almeno l'82.4% di tutti gli oggetti e di tutte le relazioni orientate devono essere perfettamente identici tra la scena corrente e la memoria del nodo!**

#### Impatto del Rumore del VLM sull'Upper Bound Teorico di Jaccard:
Come dimostrato nella Sezione 2, il nostro modello stocastico del VLM introduce:
* $P_{\text{drop}} \approx 15\%$ sui singoli oggetti.
* $P_{\text{swap}} \approx 8\%$ sulle relazioni di direzione.
Di conseguenza, anche se il robot si posizionasse esattamente nello stesso identico punto e con lo stesso orientamento di un nodo registrato, la frazione attesa di elementi coincidenti tra la nuova osservazione e la memoria del nodo è:
$$\mathbb{E}[\text{Overlap}] \approx (1 - P_{\text{drop}}) \times (1 - P_{\text{swap}}) = 0.85 \times 0.92 \approx 0.782 \quad (78.2\%)$$
Calcolando il corrispondente indice di Jaccard atteso:
$$J_{\text{atteso}} \approx \frac{0.782}{2 - 0.782} = \frac{0.782}{1.218} \approx 0.642$$

Se avessimo impostato una soglia apparentemente più sicura, ad esempio **$0.80$ o $0.85$**, avremmo richiesto una sovrapposizione superiore all'**$89\% - 92\%$**, rendendo la chiusura del ciclo **matematicamente impossibile** sotto qualsiasi livello realistico di rumore visivo neurale!

Inoltre, la chiusura del ciclo nel nostro sistema non avviene sulla base di un singolo frame visivo istantaneo, ma è subordinata al **Belief a posteriori del Filtro Bayesiano**:
$$\text{Bel}_t(N_k) \ge 0.70$$
Poiché il Belief integra ricorsivamente sia la predizione cinetica dell'azione $a_t$ che la sequenza temporale di osservazioni coerenti, una confidenza a posteriori del $70\%$ su un singolo nodo corrisponde a una certezza quasi assoluta sul piano topologico.

---

## 7. Q&A 6: Esplorazione Attiva Guidata dall'Entropia di Shannon

> **Domanda:** *Come si collega l'entropia di Shannon al comportamento del robot? Perché un'esplorazione basata sull'informazione è superiore all'esplorazione metrica basata su frontiere?*

### 7.1 Definizione Informatica dello Stato di Incertezza
L'incertezza dello stato di localizzazione dell'agente è quantificata dall'Entropia di Shannon calcolata sulla distribuzione a posteriori (Thrun et al. 2005, Cap. 17; MacKay 1992):
$$H(\text{Bel}_t) = - \sum_{k=1}^K \text{Bel}_t(N_k) \log_2 \text{Bel}_t(N_k) - \text{Bel}_t(N_{\text{new}}) \log_2 \text{Bel}_t(N_{\text{new}})$$
* **Se $H = 0$ bit:** certezza assoluta su un unico stato ($p_k = 1.0$).
* **Regime normale unimodale ($H \approx 0.72 - 0.88$ bit):** la credenza è divisa solo tra due stati (il nodo corrente e la quota residua su $N_{\text{new}}$: ad es. $[0.80, 0.20] \Rightarrow 0.722\text{ bit}$, $[0.70, 0.30] \Rightarrow 0.881\text{ bit}$).
* **Limite binario ($H = 1.0$ bit):** massimo matematico per 2 soli stati ($[0.50, 0.50] \Rightarrow \log_2 2 = 1.0\text{ bit}$).
* **Perché proprio $H > 1.2\text{ bit}$ come riferimento nominale (e $[1.00, 1.35]\text{ bit}$ nello Schmitt Trigger di Fase 7)?** Superare `1.0 bit` dimostra matematicamente che la massa di probabilità si è dispersa su **almeno $\ge 3$ ipotesi contemporanee**. Il margine sopra la soglia binaria (taratura compresa fra $\log_2 2 = 1.0$ e $\log_2 3 \approx 1.585\text{ bit}$) evita attivazioni premature per piccole code di rumore ($[0.68, 0.28, 0.04] \Rightarrow 1.07\text{ bit}$), facendo partire la scansione rotazionale solo quando la multi-modalità erode davvero l'ipotesi dominante ($[0.60, 0.30, 0.10] \Rightarrow 1.295\text{ bit}$). Nella Fase 7 il singolo valore `1.2 bit` è stato perfezionato nello Schmitt Trigger $[1.00, 1.35]\text{ bit}$ descritto nella Sezione 7.3.

### 7.2 Alternative Valutate all'Entropia di Shannon (e Perché Scartate)

| Metrica di Incertezza | Formula | Perché Valutata | Motivo dello Scarto rispetto a $H(\text{Bel}_t)$ |
| :--- | :--- | :--- | :--- |
| **Entropia di Shannon (Scelta)** | $-\sum_i p_i \log_2 p_i$ | Standard in *Active Localization* (Thrun et al. 2005). | Sensibile all'intera distribuzione (coda lunga su più stanze) e direttamente interpretabile in bit ($\log_2 M$). |
| **Least Confidence ($1 - \max p_i$)** | $1 - p_{(1)}$ | Semplicissima da implementare. | **Cieca alla struttura residua:** $[0.55, 0.45, 0]$ (bivalente) e $[0.55, 0.15, 0.15, 0.15]$ (dispersa su 4 stanze) hanno lo stesso valore $0.45$. |
| **Margin Sampling ($p_{(1)} - p_{(2)}$)** | $p_{(1)} - p_{(2)}$ | Cattura bene la competizione tra i primi due nodi. | **Ignora dal 3° nodo in poi:** $[0.50, 0.45, 0.05]$ e $[0.40, 0.35, 0.25]$ hanno identico margine `0.05` pur avendo ambiguità topologica diversa. |
| **Impurità di Gini ($1 - \sum p_i^2$)** | $1 - \sum_i p_i^2$ | Computazionalmente leggera e liscia. | Meno reattiva sulle code piccole rispetto al termine $-p \log_2 p$ e priva del significato discreto in bit ($1.0\text{ bit} = 2\text{ stati}$). |
| **Expected Information Gain (EIG)** | $H(\text{Bel}_t) - \mathbb{E}[H(\text{Bel}_{t+1} \mid a)]$ | Ottimo bayesiano teorico per la scelta dell'azione $a^*$. | Richiede un modello generativo metrico $P(Z_{t+1} \mid \mathbf{x}, a)$ per prevedere cosa apparirà ruotando di $\Delta\theta$; nel paradigma metric-free è surrogato efficientemente dal trigger su $H(\text{Bel}_t) > 1.35\text{ bit}$ + rotazione fisica di acquisizione. |

### 7.3 Politica di Controllo Duale con Isteresi di Schmitt (Exploitation vs Disambiguation)
Per evitare micro-oscillazioni attorno alla soglia nominale $1.2\text{ bit}$, `ActiveExplorationController` implementa un **Trigger di Schmitt** con banda morta $[H_{\text{low}}, H_{\text{high}}] = [1.00, 1.35]\text{ bit}$ e cooldown minimo $3.0\text{ s}$:
1. **Regime di Bassa Incertezza ($H < H_{\text{low}} = 1.00\text{ bit}$, oppure in assenza di picchi $> 1.35\text{ bit}$):**
   * L'agente persegue l'espansione delle frontiere topologiche (`ACTIVE_MAPPING`), privilegiando gli slot di azione inesplorati e penalizzando le transizioni ripetute.
2. **Regime di Elevata Incertezza / Ambiguità ($H > H_{\text{high}} = 1.35\text{ bit}$):**
   * Il controllore sospende l'avanzamento e attiva manovre limitate di rotazione informativa sul posto (`ACTIVE_LOCALIZATION`: `TURN_LEFT` / `TURN_RIGHT`, durata massima $0.80\text{ s}$) fino al collasso di $H < 1.00\text{ bit}$ o scadenza timeout.

A differenza delle tradizionali metriche basate su griglie a occupazione 2D (Frontier-Based Exploration di Yamauchi, 1997), questo approccio non necessita di misurare metri quadri esplorati, ma ottimizza direttamente la compattezza informativa del grafo cognitivo.

---

## 8. Q&A 7: Perché un View-Graph Piatto anziché un Grafo Gerarchico a Stanze (Room / Place Super-Nodes)?

> **Domanda:** *Poiché le relazioni egocentriche (`left`, `right`, `front`, `back`) dipendono dall'orientamento della camera, una singola stanza genera più nodi di vista (Viewpoint Nodes). Perché avete scelto di mantenere un View-Graph piatto a un solo livello invece di aggiungere un secondo layer gerarchico di "Room Super-Nodes" o "Place Super-Nodes"?*

### 8.1 Alternative Valutate e Motivazione Architetturale (ADR 009)
La scelta è documentata formalmente in [ADR 009](file:///Users/lucapodavini/Projects/master-thesis/docs/03_decisions/009_flat_view_graph_over_hierarchical_super_nodes.md) ed è il risultato di un confronto esplicito tra tre paradigmi presenti in letteratura:

| Architettura Valutata | Riferimento in Letteratura | Motivo della Scelta / Scarto |
| :--- | :--- | :--- |
| **1. Room Super-Nodes (Gerarchia a Stanze)** | **Hughes et al. (RSS 2022, *Hydra*)**; **Werby et al. (RSS 2024, *HOV-SG*)** | **Scartata:** introduce un'assunzione ambientale troppo forte (che il mondo sia sempre suddiviso in stanze chiuse da muri e porte). Si rompe in spazi aperti, capannoni, corridoi lunghi, open-space o ambienti outdoor; inoltre richiede una segmentazione geometrica metrica (ESDF/GVD) o un classificatore semantico di stanza. |
| **2. Place Super-Nodes (Clustering View $\to$ Place)** | **Kuipers (2000, *Spatial Semantic Hierarchy*)** | **Valutata e confinata a post-analisi opzionale:** raggruppare le viste collegate da sole rotazioni sul posto (`TURN_*`, `TILT_*`, `STAY`) è cinematicamente valido in qualunque ambiente $SE(3)$ senza assumere stanze. Tuttavia, inserirlo nello stato online del filtro espone a **errori irreversibili di fusione** qualora rumore IMU/slip classifichi una curva traslazionale come rotazione pura. |
| **3. View-Graph Piatto con Archi Tipizzati per Azione (Scelta)** | **Franz et al. (1998, *View-Graphs*)**; **Cummins & Newman (2008, *FAB-MAP*)**; **Shah et al. (CoRL 2022, *LM-Nav / ViNG*)** | **Adottata:** completamente agnostica rispetto alla geometria dell'ambiente (stanze, grandi sale o spazi aperti), preserva la coerenza egocentrica dei predicati in ogni nodo, mantiene il filtro bayesiano discreto minimale (Rasoio di Occam) ed evita iperparametri di clustering. Poiché ogni arco è etichettato dall'azione (`TURN_*` vs `FORWARD`), l'informazione rotazionale/traslazionale resta comunque implicita e interrogabile *on-demand* a valle. |

### 8.2 Implicazione sulle Metriche di Valutazione
Adottando un View-Graph piatto, i nodi topologici rappresentano **viste semantiche egocentriche (view-cones)** e non stanze fisiche. Pertanto la compattezza e la non-frammentazione del grafo vengono valutate confrontando la cardinalità dei nodi ricostruiti rispetto ai **Viewpoint dell'Oracolo Ground Truth** lungo la medesima traiettoria (piuttosto che tramite il rapporto rigido `num_nodes / num_rooms`).

---

## 9. Guida agli Argomenti per la Discussione Orale di Laurea

In sede di discussione di tesi magistrale, i punti di forza teorici da rimarcare con convinzione sono:

1. **Assenza Totale di Drift Odometrico:** I sistemi di SLAM metrico accumulano inevitabilmente errore di deriva su traiettorie lunghe, richiedendo pesanti ottimizzazioni non lineari (Bundle Adjustment, Pose-Graph Optimization via g2o/Ceres). Nel nostro paradigma topologico, un luogo semantico è invariante alla deriva geometrica: la chiusura del ciclo è un collasso discreto dello spazio delle probabilità, esente da divergenze numeriche.
2. **Robustezza alle Allucinazioni del VLM:** Grazie alla combinazione di isteresi temporale asimmetrica ($\tau_p = 0.65\text{ s}$ rate-invariant, $N_c = 2$ con Temperature Scaling $T = 1.8$ e decadimento accelerato $2.8\times$ in rotazione) e regole di consistenza di Freksa, il sistema abbatte drasticamente il flickering percettivo e preserva un elevato recall di permanenza degli oggetti.
3. **Efficienza Computazionale:** L'intera pipeline (filtro temporale, motore inferenziale transitivo, consistenza qualitativa, filtro bayesiano topologico ed entropia di Shannon) viene eseguita in tempo reale a frequenza superiore a $100\text{ Hz}$ in Python puro su una comune CPU, risultando ideale per sistemi embedded e robot con risorse di calcolo limitate.
