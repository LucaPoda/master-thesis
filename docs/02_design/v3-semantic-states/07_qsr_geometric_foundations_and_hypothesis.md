# Fondamenti Geometrici QSR, Ipotesi di Ricerca, Inferenza, Esplorazione Attiva e Piano di Validazione (Tappe 1–4)

> **Stato:** Documento di formalizzazione teorica (Tappe 1–4 di 4, pre-implementazione). Nessun codice applicativo modificato.  
> **Documenti correlati:**
> - [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md) — Modello formale `Semantic States` ($x=(q,\theta)\in SE(2)$, cono $(r_{\min}, r_{\max}, \alpha)$, funzioni $\sigma, \tau, g_i, h_{ab}^L, h_{ab}^F$, invarianze `R1–R3`).
> - [`02_perception_and_vlm_strategy.md`](02_perception_and_vlm_strategy.md) — Strategia percettiva `v3.2` e parallasse da movimento / stereo temporale (Sezione 5).
> - [`06_qsr_inference_navigability_and_active_exploration.md`](06_qsr_inference_navigability_and_active_exploration.md) — Collo di bottiglia dei tempi fisici, salienza stratificata senza tagli `Top-K`, limite inferiore di navigabilità e ipotesi *Fast Tour → QSR Inference → Active Probe → Lazy Verification*.
> - [`../../03_decisions/008_relational_inference_and_active_exploration.md`](../../03_decisions/008_relational_inference_and_active_exploration.md) — Precedente lavoro su inferenza relazionale ed esplorazione guidata dall'entropia di Shannon.

**Legenda epistemologica usata in tutto il documento:**
- **`[A — Letteratura consolidata]`**: teoremi, definizioni e risultati dimostrati in letteratura peer-reviewed (fonti verificate in Sezione 21).
- **`[B — Adattamento Semantic States]`**: corollari esatti e traduzioni dirette nel nostro modello $(q, \theta) \in SE(2)$ con osservazione $(\mathcal{V}, \pi, \kappa)$.
- **`[C — Ipotesi aperte / Tesi]`**: ipotesi di ricerca originali da dimostrare, formalizzare nelle tappe successive o validare sperimentalmente.

---

## 1. Formalizzazione dell'Ipotesi di Ricerca della Tesi

### 1.1 Motivazione: il collo di bottiglia fisico
Come documentato in [`06_qsr_inference_navigability_and_active_exploration.md`](06_qsr_inference_navigability_and_active_exploration.md), il vero limite della mappatura qualitativa esaustiva non è la complessità computazionale su CPU (Dijkstra su `100–200` nodi gira in microsecondi), bensì il **tempo fisico reale** necessario al robot per visitare e confermare ogni singola cella dell'arrangiamento in $SE(2)$: circa `16–24 min` per `3` oggetti, `33–37 min` per `4` (già ridotti con `Top-3`), `49–50 min` per `5` e oltre `1 h` per `6` oggetti.

### 1.2 Ipotesi centrale ($H_{\text{QSR}}$) — `[C — Ipotesi aperte / Tesi]`

> **Ipotesi $H_{\text{QSR}}$:** *Data una scena di $n$ landmark puntiformi distinti $P = \{p_1, \dots, p_n\} \subset \mathbb{R}^2$ osservati tramite sensore a cono $(r_{\min}, r_{\max}, \alpha)$, la geometria combinatoria del piano euclideo comprime drasticamente lo spazio degli stati sintatticamente ammissibili $(n!)^2$ in una partizione rigida di dimensione polinomiale $\Theta(n^4)$ sulla base $\mathbb{R}^2$ e $O(n^5)$ nello spazio di posa $SE(2)$.*  
> *Di conseguenza, un agente **metric-free** non ha bisogno di esplorare fisicamente ogni cella alla cieca: a partire da un breve giro esplorativo iniziale (*Fast Tour*) può usare i vincoli QSR per scartare le combinazioni impossibili, inferire stati e transizioni mancanti, dirigere sonde informative mirate solo sulle ambiguità residue (*Active Probes*) e verificare gli stati inferiti in modo *lazy / on-demand* durante la navigazione.*

Questa ipotesi si articola in **tre sotto-ipotesi falsificabili**:

1. **$H_1$ — Potatura e predizione strutturata:** i vincoli di realizzabilità euclidea tra le relazioni `left_of` ($\sigma$) e `in_front_of` ($\tau$) permettono di scartare a priori la stragrande maggioranza delle combinazioni sintattiche ($>87\%$ già a $n = 4$, $>99.9\%$ a $n = 6$) e di partizionare gli stati non visitati in:
   - *stati confermati* (osservati fisicamente);
   - *stati inferiti con certezza* (presenti in tutte le configurazioni geometriche compatibili con la storia osservata);
   - *stati ipotetici / ambigui* (presenti solo in parte delle configurazioni compatibili);
   - *stati impossibili* (incompatibili con $\mathbb{R}^2$ o con il vincolo angolare del cono).
2. **$H_2$ — Esplorazione informativa parsimoniosa:** selezionare sonde verso i muri/stati ambigui a massimo guadagno informativo atteso riduce drasticamente il numero di step e il tempo fisico di esplorazione rispetto a una frontiera locale generica (`EgocentricFrontierExplorer`), a parità di copertura utile o navigabilità.
3. **$H_3$ — Verifica *lazy / on-demand* con controllo egocentrico:** poiché `EgocentricImageController` (`compute_wall_push`) può tentare di attraversare un muro relazionale `u → v` usando **solo l'immagine corrente** (senza aver mai visitato fisicamente lo stato target `v`), gli stati inferiti possono essere confermati o potati direttamente durante la navigazione, mantenendo un elevato `Nav Success %` senza esplorazione esaustiva preventiva.

### 1.3 Confine formale: piano matematico libero vs stanza reale (architettura a due livelli)

Un punto teorico cruciale riguarda **cosa** la formulazione pura dei segni $(\sigma, \tau)$ può dedurre da sola e **cosa** invece richiede informazioni fisiche aggiuntive:

- **Cosa garantiscono i soli segni $(\sigma, \tau)$:**
  - *Posizione topologica/relativa:* SÌ. Il modello sa esattamente quale sequenza di muri attraversare per raggiungere uno stato mancante (es. *"da qui supera $h_{BC}^L$, poi $h_{AB}^F$"*), ossia l'unica informazione necessaria a `EgocentricImageController`.
  - *Posizione metrica $(x, y)$ in metri:* NO. I segni $(\sigma, \tau)$ sono invarianti sotto traslazioni, rotazioni e **riscalamenti uniformi**: ingrandendo tutta la scena di $10\times$ ogni singolo segno resta identico. Quindi i soli segni non distinguono una cella posta a $1.5\text{ m}$ dagli oggetti da una posta a $40\text{ m}$ (ad esempio l'incrocio lontano di due lati quasi paralleli di un quadrilatero).
  - *Ostacoli e pareti della stanza:* NO. La geometria combinatoria predice cosa esiste nel **piano libero infinito $\mathbb{R}^2$**, non dove si trovano muri fisici o ostacoli.

- **Aggiungere i parametri del cono $(r_{\min}, r_{\max}, \alpha)$ — e il "trucco del rimpicciolimento":**
  Nel modello `Semantic States` conosciamo già $r_{\min}, r_{\max}, \alpha$:
  - Il **vincolo angolare** ($\angle(p_i - q, p_j - q) \le 2\alpha$) è *invariante di scala* e funziona quindi **senza alcuna distanza metrica**: elimina subito gli stati in cui gli oggetti sottenderebbero un angolo troppo ampio per rientrare insieme nel cono.
  - Il **vincolo di distanza massima** ($\|q - p_i\| \le r_{\max}$), invece, **da solo non basta a scartare quasi nulla** se il solutore è libero di "barare" rimpicciolendo arbitrariamente la configurazione $P$ (es. immaginando 4 oggetti schiacciati in un quadrato di $2\text{ cm} \times 2\text{ cm}$, così da far rientrare anche gli incroci più lontani dentro $r_{\max}$).
  - Per rendere efficace il taglio con $r_{\max}$ senza tornare a uno SLAM metrico globale bastano vincoli fisici leggerissimi: (i) una **separazione fisica minima** tra oggetti ($\|p_a - p_b\| \ge d_{\min}$, es. `0.4–0.5 m`), e/o (ii) gli **eventi di bordo del cono** effettivamente osservati ($g_i^{\max}, g_i^{\min}, g_i^\pm$).

Da questa analisi discende un'architettura di inferenza pulita a **due livelli** **`[B]` / `[C]`**:

| Livello | Vincoli usati | Proprietà chiave | Ruolo nel grafo |
| :--- | :--- | :--- | :--- |
| **Livello 1 (Puro QSR)** | Segni $(\sigma, \tau)$ + realizzabilità 2D + vincolo angolare $2\alpha$ | 100% invariante di scala, **zero falsi negativi** sul piano libero | Scarta a priori le combinazioni impossibili ($>87\%$–$99.9\%$) |
| **Livello 2 (Vincolo fisico leggero)** | $d_{\min}, r_{\min}, r_{\max}$ + eventi di bordo + verifica *on-demand* | Declassa celle fuori portata o non realistiche; gestisce pareti/ostacoli | Marca stati come *improbabili*, *confermati* o *fisicamente bloccati* |

---

## 2. Architettura Geometrica Complessiva di `Semantic States`

Nel modello di [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md), data una configurazione di $n$ landmark puntiformi distinti $P = \{p_1, \dots, p_n\} \subset \mathbb{R}^2$, lo spazio di posa è un **fibrato banale** $SE(2) = \mathbb{R}^2 \times S^1$ con proiezione sulla base $\mathrm{proj}(q, \theta) = q$.

In termini intuitivi:
- **La base $q \in \mathbb{R}^2$ (dove metti i piedi)** determina completamente *come sono ordinati gli oggetti tra loro* (`left_of` e `in_front_of`).
- **La fibra $\theta \in S^1$ (dove punti la "torcia elettrica" a cono)** determina *quali oggetti stai illuminando in questo istante* ($\mathcal{V}(q, \theta)$).

L'osservazione $z(q, \theta) = (\mathcal{V}(q, \theta), \pi(q)|_{\mathcal{V}}, \kappa(q)|_{\mathcal{V}})$ nasce quindi dalla **sovrapposizione di tre strutture geometriche classiche**:

```mermaid
flowchart LR
    P["Configurazione P = {p1,...,pn} in R2"] --> AL["Partizione A_L(P)\nleft_of: rette h_ab^L = 0\nChirotopi & Order Types"]
    P --> AF["Partizione A_F(P)\nin_front_of: bisettrici h_ab^F = 0\nVoronoi di ordine k & Permutaedro"]
    AL --> ALF["Base Planare A_LF(P)\nin R2: Theta(n^4) celle"]
    AF --> ALF
    ALF --> SE2["Stati Semantici in SE(2)\nFibra visiva a cono V(q, theta)\nAspect Graph: O(n^5) celle"]
    CONE["Cono sensore\n(r_min, r_max, alpha)"] --> SE2
```

---

## 3. Partizione `left_of` ($\mathcal{A}_L(P)$): Chirotopi, Order Types e Viste Panoramiche

### 3.1 Intuizione pratica ("terra terra")

Prendi 3 punti qualsiasi sul pavimento: $X, Y, Z$. Il determinante $3 \times 3$ che in matematica si chiama **chirotopo** $\chi(X, Y, Z)$ risponde semplicemente a questa domanda:

> *"Se cammino dritto da $X$ verso $Y$, il terzo punto $Z$ sta alla mia **sinistra** ($+1$), alla mia **destra** ($-1$), o esattamente **sulla mia strada** ($0$)?"*

In modo equivalente: percorrendo il triangolo $X \to Y \to Z$, sto girando in senso **antiorario** ($+1$) o **orario** ($-1$)? Nessuna distanza, nessun angolo in gradi: solo una svolta a sinistra o a destra.

È fondamentale distinguere i **due ruoli** di questo stesso test:

1. **Tra 3 oggetti $(p_a, p_b, p_c) \longrightarrow$ definisce l'*Order Type* della scena (fisso).**  
   Descrive la "forma qualitativa" della disposizione degli oggetti, indipendentemente da dov'è il robot (es. 4 sedie disposte a quadrilatero convesso oppure 3 sedie a triangolo con la quarta all'interno). Non cambia se ruoti o trasli l'intera stanza.
2. **Tra 2 oggetti e il robot $(p_a, p_b, q) \longrightarrow$ definisce la partizione `left_of` (la cella in cui si trova il robot).**  
   Immagina una corda tesa sul pavimento che passa per $A$ e $B$ e prosegue all'infinito da entrambi i lati (il muro $h_{AB}^L = 0$):

```text
          LATO +1 (B a sinistra di A)
                    robot q2
                       |
                       v
  ------------- A ----------- B -------------  <-- corda (muro h_AB^L = 0)
                       ^
                       |
                    robot q1
          LATO -1 (A a sinistra di B)
```

   - In $q_1$ (sotto la corda) vedi $A$ a sinistra di $B$ ($\sigma_{AB} = -1$).
   - In $q_2$ (sopra la corda) vedi $B$ a sinistra di $A$ ($\sigma_{AB} = +1$).
   - Ruotare sul posto in $q_1$ non scambia mai $A$ e $B$ finché restano entrambi visibili (`R1`); per invertirli devi attraversare fisicamente la corda (`R2`).

> **Nota implementativa importante:** il robot **non calcola mai determinanti** e **non ha coordinate $(x, y)$**. Legge semplicemente `left_of` dall'immagine della camera. I chirotopi sono il ponte matematico che ci garantisce che ciò che il robot vede coincide esattamente con il vettore di segni $\chi(p_a, p_b, q)$ sul pavimento.

### 3.2 Esempi concreti su $n = 2, 3, 4$ oggetti

- **$n = 2$ ($1$ corda):** il piano è diviso in **$2$ semipiani**.
- **$n = 3$ ($3$ corde, i lati del triangolo $\triangle ABC$ prolungati all'infinito):**
  Con 3 domande sì/no (`A left B?`, `B left C?`, `C left A?`), un ragionatore cieco penserebbe a $2^3 = 8$ combinazioni. Sul piano, però, 3 rette creano solo **$7$ regioni** (una combinazione è **geometricamente impossibile**, determinata dall'*order type* del triangolo):
  - **$6$ regioni esterne** (illimitate): girando attorno al triangolo si scambia una coppia adiacente alla volta e si visitano **tutte e $3! = 6$ le permutazioni lineari $\pi$**.
  - **$1$ regione interna** ($\mathrm{int}(\triangle ABC)$): qui compare un **3-ciclo** ($B \prec A \prec C \prec B$). Geometricamente, da dentro l'inviluppo convesso $\mathrm{conv}(P)$ nessun semipiano aperto uscente da $q$ contiene tutti e 3 gli oggetti, quindi un cono con $\alpha < \pi/2$ **non può mai vederli tutti insieme** da quella cella.

```text
                       \   (B, C, A)   /
                        \  [vert. C]  /
                         \           /
             (C, B, A)    \    C    /    (B, A, C)
            [lato CA]      \  / \  /      [lato BC]
                            \/   \/
                            /\ 3 /\
                           /  \c/  \      <-- interno: 3-ciclo
            --------------A---------B--------------
                         /           \
             (C, A, B)  /  (A, C, B)  \  (A, B, C)
             [vert. A] /   [lato AB]   \ [vert. B]
```

- **$n = 4$ ($6$ corde, $4! = 24$ permutazioni teoriche):** in posizione generale esistono esattamente **2 *order types***, ciascuno con **$18$ celle totali**, ma con conseguenze radicalmente diverse:

  *Esempio pratico 1 — La sedia "intrappolata" ($D \in \mathrm{int}(\triangle ABC)$):*
  ```text
          C
         / \
        / D \
       A-----B
  ```
  Nessun punto del pavimento permette di vedere $D$ tutto a sinistra (es. `(D, A, B, C)`) né tutto a destra (es. `(A, B, C, D)`): c'è sempre almeno un vertice del triangolo più a sinistra e uno più a destra di $D$. Questo da solo elimina **$6 + 6 = 12$ permutazioni su $24$** $\implies$ **$6$ celle interne + $12$ celle esterne** ($\mathbf{12}$ permutazioni $\pi$ realizzabili).

  *Esempio pratico 2 — I due bastoni incrociati (quadrilatero convesso $ABCD$):*
  ```text
       D ------- C
       |  \   /  |
       |    X    |   <-- le diagonali AC e BD si incrociano!
       |  /   \  |
       A ------- B
  ```
  Puoi vedere `(A, C, B, D)`, separando i vertici opposti $\{A, C\}$ da $\{B, D\}$? **Impossibile:** servirebbe un raggio dritto uscente dal tuo occhio capace di separare due segmenti che si incrociano sul pavimento! Solo questo elimina $8$ permutazioni (`ACBD`, `ACDB`, `CABD`, `CADB`, `BDAC`, `BDCA`, `DBAC`, `DBCA`), e vincoli analoghi sui lati opposti portano il totale a **$4$ celle interne + $14$ esterne** ($\mathbf{14}$ permutazioni $\pi$ realizzabili in posizione generale; addirittura solo **$12$** per un quadrato perfetto dove i lati opposti sono paralleli).

### 3.3 Formalizzazione matematica

**`[A — Letteratura consolidata]`**
1. **Chirotopo e Order Type** *(Goodman & Pollack, 1980, 1983, 1993)*:
   Per ogni terna ordinata $(p_i, p_j, p_k) \in \mathbb{R}^2$:
   $$\chi(p_i, p_j, p_k) = \mathrm{sgn}\det \begin{pmatrix} 1 & 1 & 1 \\ x_i & x_j & x_k \\ y_i & y_j & y_k \end{pmatrix} = \mathrm{sgn}\big((p_j - p_i) \times (p_k - p_i)\big) \in \{-1, 0, +1\}.$$
   Due configurazioni $P, P'$ hanno lo stesso **order type** se esiste una biiezione che preserva $\chi$ su tutte le $\binom{n}{3}$ terne (a meno di eventuale inversione globale di segno per riflessione). Il numero di order types distinti (a meno di riflessione) in posizione generale è: **$1$ ($n=3$), $2$ ($n=4$), $3$ ($n=5$), $16$ ($n=6$)** *(Aichholzer, Aurenhammer & Krasser, 2002)*.
2. **Matroidi orientati di rango 3 e realizzabilità** *(Björner et al., 1993/1999; Goodman & Pollack, 1980; Ringel, 1956; Mnëv, 1988)*:
   Un chirotopo soddisfa gli assiomi algebrici di **Grassmann–Plücker** sui segni e codifica un *matroide orientato uniforme di rango 3* (duale, per il teorema di Folkman–Lawrence, a un arrangiamento semplice di $n$ pseudorette).
   - **Teorema di realizzabilità ($n \le 8$):** ogni matroide orientato uniforme di rango 3 con **$n \le 8$ elementi** è realizzabile nel piano euclideo $\mathbb{R}^2$ *(Goodman & Pollack, 1980; Ringel, 1956)*. Il primo controesempio uniforme non realizzabile compare a **$n = 9$** (perturbazione di Ringel della configurazione di non-Pappo).
   - **Teorema di Universalità di Mnëv** *(Mnëv, 1988)*: per $n$ arbitrario, decidere se un chirotopo astratto sia realizzabile in $\mathbb{R}^2$ è $\exists\mathbb{R}$-completo (quindi almeno NP-hard).
3. **Viste panoramiche e *Landmark Pair Boundaries*** *(Levitt & Lawton, 1990; Schlieder, 1993)*:
   Levitt & Lawton definiscono le rette $\ell_{ab}$ come *Landmark Pair Boundaries (LPB)*. Schlieder (1993) formalizza il **panorama** di $q$ rispetto a $P$ come l'ordine ciclico esteso (inclusi i punti antipodali) dei raggi da $q$ verso $P$, dimostrando che l'insieme dei panorami ammissibili è determinato dall'order type di $P$.

**`[B — Adattamento Semantic States]`**
- **Identità esatta con il chirotopo:** confrontando $\sigma_{ab}(q)$ in [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md#L27-L30) con $\chi$:
  $$\sigma_{ab}(q) \equiv \chi(p_a, p_b, q) \quad \forall\, a, b \in \{1,\dots,n\}.$$
  Conoscere il vettore completo $\sigma(q)$ equivale quindi a una **estensione a un elemento (*single-element extension*)** del matroide orientato di $P$ mediante il punto $q$.
- **Conteggio esatto delle celle di $\mathcal{A}_L(P)$:** in *posizione generale forte* (nessuna terna collineare, nessuna coppia di rette $\ell_{ab}, \ell_{cd}$ parallela, nessuna terna di rette disgiunte concorrente fuori da $P$), le $L = \binom{n}{2}$ rette hanno molteplicità $d(p_i) = n-1$ in ciascun landmark $p_i$ e $d(v) = 2$ nei $3\binom{n}{4}$ incroci fra coppie disgiunte. Per la formula di Eulero planare $F = 1 + L + \sum_v (d(v)-1)$ ($n \ge 2$):
  $$F_L(n) = 1 + \binom{n}{2} + n(n-2) + 3\binom{n}{4} = \frac{n^4 - 6n^3 + 23n^2 - 26n + 8}{8} = \frac{1}{8}n^4 + O(n^3).$$
  Il totale $F_L(n)$ è **invariante rispetto all'order type**; ciò che cambia con l'order type è la ripartizione fra celle *interne* a $\mathrm{conv}(P)$ (con cicli di $\sigma$) e celle *esterne* (ordini lineari totali $\pi$).
- **Sottigliezza sul cono ($\alpha < \pi/2$):** attraversare il **segmento aperto** $(p_a, p_b)$ inverte $\sigma_{ab}(q)$ lasciando invariato l'ordine ciclico $360^\circ$ di Schlieder (i due oggetti sono a $180^\circ$ opposti). Nel nostro sensore a cono con $\alpha < \pi/2$, due oggetti a $180^\circ$ non possono essere co-visibili: le uniche transizioni `R2` osservabili con $\{a, b\} \subseteq \mathcal{V}$ avvengono attraversando i **due raggi esterni** di $\ell_{ab}$ oltre $p_a$ e oltre $p_b$.

### 3.4 L'"imbuto 2D": perché $n!$ esplode ma il pavimento resta minuscolo

Una permutazione astratta ($n!$) permette di mescolare gli oggetti come carte in mano ($n$ gradi di libertà). Sul pavimento, invece, gli oggetti sono fissi e il robot ha solo **2 gradi di libertà** $(x, y)$:

1. Con $n$ oggetti hai $L = \binom{n}{2} \approx \frac{1}{2}n^2$ tagli dritti (`left_of`).
2. Su un foglio 2D, ogni nuovo taglio dritto incrocia ciascun taglio precedente **al massimo 1 volta**.
3. Quindi $L$ tagli dritti spezzano il piano in **al più $\sim \frac{1}{2}L^2$ pezzi** $\implies$ sostituendo $L \approx \frac{1}{2}n^2$, il numero di celle cresce come $(n^2)^2 \propto \mathbf{n^4}$ ($\sim \frac{1}{8}n^4$), **mai** come $n!$!

| Oggetti ($n$) | Ordini "a carta" ($n!$) | Tagli dritti $\binom{n}{2}$ | Celle max sul piano $F_L(n)$ | Quota davvero realizzabile (esterni / $n!$) |
| :---: | :---: | :---: | :---: | :---: |
| **$3$** | $6$ | $3$ | $7$ *(6 esterni)* | $100\%$ |
| **$4$** | $24$ | $6$ | $18$ *(12–14 esterni)* | $50\%\text{–}58\%$ |
| **$5$** | $120$ | $10$ | $41$ *(es. 30 esterni per pentagono)* | $\sim 25\%$ |
| **$6$** | $720$ | $15$ | $85$ | $< 12\%$ |
| **$10$** | **$3\,628\,800$** | $45$ | **$756$** | **$0.02\%$** |

---

## 4. Partizione `in_front_of` ($\mathcal{A}_F(P)$): Bisettrici, Voronoi di Ordine $k$ e Permutaedro

### 4.1 Intuizione pratica ("terra terra")

Per `in_front_of` non importa "da che lato della corda sei", ma **chi è più vicino ai tuoi piedi** — una **classifica delle distanze**.

- **$n = 2$ — La riga "a metà strada" (bisettrice $b_{AB}$, muro $h_{AB}^F = 0$):**
  È la retta **perpendicolare al segmento $AB$ nel suo punto medio** (ruotata di $90^\circ$ rispetto al muro `left_of`!):

```text
                       |  <-- bisettrice b_AB (muro h_AB^F = 0)
       ZONA DI A       |       ZONA DI B
   (A più vicino di B) |   (B più vicino di A)
                       |
          A -----------+----------- B
                       |
                       |
```

  - A sinistra della riga: `A in_front_of B`.
  - A destra della riga: `B in_front_of A`.
  - Ruotare sul posto non cambia mai le distanze (`R1`); per invertire la relazione devi attraversare fisicamente la bisettrice (`R3`).

- **$n = 3$ — Le 3 bisettrici si incontrano *sempre* in un solo punto (circocentro $O$):**
  Non possono mai formare un triangolino al centro! Per transitività dell'uguaglianza, se $\text{dist}(A) = \text{dist}(B)$ (sei su $b_{AB}$) e $\text{dist}(B) = \text{dist}(C)$ (sei su $b_{BC}$), allora per forza $\text{dist}(A) = \text{dist}(C)$ (sei anche su $b_{CA}$).

```text
           \     |     /
      ACB   \    | ABC/   BAC
             \   |   /
              \  |  /
               \ | /
                 O   <-- circocentro (tutte e 3 passano qui)
               / | \
              /  |  \
      CAB    /   |   \   BCA
            / CBA|    \
```

  Il pavimento si divide in **6 fette di torta** attorno a $O$ (una per ciascuna delle $3! = 6$ classifiche di distanza). Non esistono cicli e ogni attraversamento di bisettrice scambia **solo due oggetti adiacenti** nella classifica (il 1° col 2°, o il 2° col 3°).
  - *Legame intuitivo con Voronoi:* guardare solo il **1° della classifica** dà il classico Diagramma di Voronoi (ordine 1); guardare i **primi $k$** dà il Voronoi di ordine $k$; guardare l'intera classifica `in_front_of` equivale a **sovrapporre i Diagrammi di Voronoi di tutti gli ordini** (tutte le $\binom{n}{2}$ bisettrici).

### 4.2 Esempi concreti su $n = 4$ oggetti

Su $4! = 24$ classifiche teoriche di distanza, **almeno $6$ sono sempre geometricamente impossibili** nel piano ($\le 18$ su $24$):

- *Esempio pratico 1 — La sedia al centro ($D \in \mathrm{int}(\triangle ABC)$):*
  Puoi metterti in qualche punto del pavimento in modo che $D$ sia la sedia **più lontana di tutte** (ultima in classifica, es. `(A, B, C, D)`)? **Impossibile:** un cerchio centrato nei tuoi piedi che abbraccia $A, B, C$ è convesso e quindi deve inglobare anche $D$ al suo interno; almeno una tra $A, B, C$ sarà sempre più lontana di $D$. Tutte e $6$ le classifiche con $D$ ultimo sono impossibili ($\le 18$ su $24$).

- *Esempio pratico 2 — Quadrilatero convesso / rombo ($A, C$ vicini al centro e $B, D$ lontani ai lati):*
  ```text
            D
            |
         A--X--C
            |
            B
  ```
  Puoi trovare un punto in cui i vertici opposti $\{B, D\}$ siano **entrambi più vicini** di $\{A, C\}$ (es. `(B, D, A, C)`)? **Impossibile:** un cerchio che contiene $B$ e $D$ è abbastanza largo da inglobare inevitabilmente anche $A$ e $C$. In generale, per *qualunque* quadrilatero convesso $ABCD$, la somma degli angoli interni è $360^\circ$, quindi almeno una delle due coppie opposte ha somma $\ge 180^\circ$ e non può mai essere la coppia dei 2 oggetti più vicini.

### 4.3 Formalizzazione matematica

**`[A — Letteratura consolidata]`**
1. **Sollevamento paraboloidale e Diagrammi di Voronoi di ordine $k$** *(Shamos & Hoey, 1975; Lee, 1982; Edelsbrunner, 1987; Aurenhammer, 1991)*:
   Sviluppando il quadrato delle distanze:
   $$\|q - p_b\|^2 - \|q - p_a\|^2 = \underbrace{(2 p_a \cdot q - \|p_a\|^2)}_{H_a(q)} - \underbrace{(2 p_b \cdot q - \|p_b\|^2)}_{H_b(q)}.$$
   Le funzioni affini $H_i(q)$ sono i **piani tangenti al paraboloide** $z = \|x\|^2$ in $\mathbb{R}^3$ nei punti $(p_i, \|p_i\|^2)$. Quindi:
   - $a$ più vicino di $b$ ($\tau_{ab}(q) = +1$) $\iff H_a(q) > H_b(q)$;
   - il **Voronoi di ordine $1$** è la proiezione dell'inviluppo superiore di $\{H_i\}$;
   - il **Voronoi di ordine $k$** è la proiezione del $k$-esimo livello in $\mathbb{R}^3$;
   - $\mathcal{A}_F(P)$ è la **sovrapposizione completa (*overlay*) di tutti i diagrammi di Voronoi di ordine $k = 1, \dots, n-1$**.
2. **Sezione del *Braid Arrangement* e Permutaedro** *(Bennett & Hays, 1960; Zaslavsky, 1975; Good & Tideman, 1977)*:
   La mappa affine $\psi: \mathbb{R}^2 \to \mathbb{R}^n$, $\psi(q) = (-H_1(q), \dots, -H_n(q))$, immerge $\mathbb{R}^2$ come un **piano affine 2D** $E_P \subset \mathbb{R}^n$.
   - L'arrangiamento di iperpiani $\mathcal{B}_n = \{u_a = u_b : 1 \le a < b \le n\}$ ha $n!$ camere, il cui politopo duale è il **permutaedro** $\Pi_{n-1}$ (grafo di Cayley di $S_n$ con trasposizioni adiacenti).
   - $\mathcal{A}_F(P) = E_P \cap \mathcal{B}_n$, e il grafo di adiacenza delle sue celle (archi `R3`) è un **sottografo planare indotto dell'1-scheletro di $\Pi_{n-1}$**.
   - **Teorema di Bennett–Hays (1960) / Good–Tideman (1977) / Zaslavsky (1975):** in $\mathbb{R}^d$ per $n$ punti in posizione generale (nessuna terna collineare, nessuna quadrupla cocircolare, nessun parallelismo/concorrenza accidentale), il numero massimo di regioni (ordinamenti di distanza realizzabili) è la somma dei primi $d+1$ **numeri di Stirling senza segno di prima specie** $c(n, k)$:
     $$F_F^{(d)}(n) = \sum_{k=0}^{d} c(n, n-k).$$
     Per il piano ($d = 2$):
     $$F_F(n) = c(n, n) + c(n, n-1) + c(n, n-2) = 1 + \binom{n}{2} + 2\binom{n}{3} + 3\binom{n}{4} = \frac{3n^4 - 10n^3 + 21n^2 - 14n + 24}{24} = \frac{1}{8}n^4 + O(n^3).$$

**`[B — Adattamento Semantic States]`**
- Ogni cella di $\mathcal{A}_F(P)$ è un **poligono convesso** identificato da una permutazione di profondità $\kappa \in S_n$.
- Non esistono cicli né singolarità in $p_i$ (ogni landmark giace strettamente interno alla propria cella di Voronoi di ordine 1).
- Come corollario diretto della geometria di $\Pi_{n-1}$: attraversando un muro `R3` ($h_{ab}^F = 0$), gli oggetti $a$ e $b$ **devono essere adiacenti in $\kappa$**; un salto non adiacente viola `E2` oppure segnala rumore percettivo / errore VLM.

| Oggetti ($n$) | Classifiche "a carta" ($n!$) | Regioni max `in_front_of` in 2D $F_F(n)$ |
| :---: | :---: | :---: |
| **$3$** | $6$ | **$6$** |
| **$4$** | $24$ | **$18$** |
| **$5$** | $120$ | **$46$** |
| **$6$** | $720$ | **$101$** |
| **$10$** | **$3\,628\,800$** | **$916$** |

---

## 5. Sovrapposizione $(\sigma, \tau)$ e Integrazione della Fibra Visiva $\mathcal{V}(q, \theta)$ in $SE(2)$

### 5.1 Sovrapposizione planare $\mathcal{A}_{LF}(P) = \mathcal{A}_L(P) \cup \mathcal{A}_F(P)$ — `[B — Adattamento Semantic States]`

I due ordini $\sigma$ e $\tau$ **non sono indipendenti**: già su 3 oggetti a triangolo equilatero, invece di $6 \times 6 = 36$ coppie $(\pi, \kappa)$, fuori dal triangolo ne esistono solo **$12$** — appena sai da che lato guardi il triangolo (`left_of`), **4 delle 6 classifiche di distanza diventano subito impossibili**.

Sovrapponendo le $\binom{n}{2}$ rette $\ell_{ab}$ e le $\binom{n}{2}$ bisettrici $b_{cd}$ (totale $n(n-1)$ rette in $\mathbb{R}^2$), in posizione generale forte (nessun triangolo rettangolo o isoscele, nessun allineamento tra rette e circocentri) ogni retta di $\mathcal{A}_L$ interseca trasversalmente ogni bisettrice di $\mathcal{A}_F$ generando $\binom{n}{2}^2$ incroci misti semplici ($d = 2$). Per la formula di Eulero planare ($n \ge 2$):
$$F_{LF}(n) = F_L(n) + F_F(n) - 1 + \binom{n}{2}^2 = 1 + 2\binom{n}{2} + n(n-2) + 2\binom{n}{3} + 6\binom{n}{4} + \binom{n}{2}^2 = \frac{1}{2}n^4 + O(n^3).$$

**Verifica esatta sui numeri delle slide di progetto ([`01_framework_and_algorithms.md`](01_framework_and_algorithms.md#L76-L77)):**
- **$n = 2$:** $1$ retta $p_1 p_2$ e $1$ bisettrice $b_{12}$, ortogonali $\implies F_{LF}(2) = \mathbf{4}$ quadranti. Sommando le viste parziali ($|\mathcal{V}|=0$: $1$; $|\mathcal{V}|=1$: $2$; $|\mathcal{V}|=2$: $4$): totale **$1 + 2 + 4 = 7$ stati** *(coincidenza esatta)*.
- **$n = 3$:**
  - *Triangolo scaleno generico:* $F_{LF}(3) = 7 + 6 - 1 + 9 = \mathbf{21}$ celle base. Se **acutangolo**, il circocentro $O$ cade dentro $\triangle ABC$ tagliandolo in $6$ celle $\implies 15$ esterne $\implies 1 + 3 + 12 + 15 = \mathbf{31}$ stati. Se **ottusangolo**, $O$ cade fuori tagliando il triangolo in $4$ celle $\implies 17$ esterne $\implies 1 + 3 + 12 + 17 = \mathbf{33}$ stati.
  - *Triangolo equilatero (degenerazione simmetrica):* ogni bisettrice passa per il vertice opposto (spariscono $3$ incroci misti) $\implies F_{LF}^{\text{equil}}(3) = \mathbf{18}$ celle base ($6$ interne + $12$ esterne) $\implies 1 + 3 + 12 + 12 = \mathbf{28}$ stati *(coincidenza esatta)*.

| $n$ | Spazio sintattico $(n!)^2$ | $F_L(n)$ (`left_of`) | $F_F(n)$ (`in_front_of`) | $F_{LF}(n)$ (base $\mathbb{R}^2$) | Rapporto $F_{LF}(n)/(n!)^2$ | Muri totali $n^2+3n$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$2$** | $4$ | $2$ | $2$ | **$4$** | $100\%$ | $10$ |
| **$3$** | $36$ | $7$ | $6$ | **$21$** *(18 equil.)* | $58.3\%$ *(33%–47% est.)* | $18$ |
| **$4$** | $576$ | $18$ | $18$ | **$71$** | $12.3\%$ | $28$ |
| **$5$** | $14\,400$ | $41$ | $46$ | **$186$** | $1.29\%$ | $40$ |
| **$6$** | $518\,400$ | $85$ | $101$ | **$410$** | **$0.079\%$** | $54$ |
| **Asint.** | $\sim 2\pi n(n/e)^{2n}$ | $\frac{1}{8}n^4$ | $\frac{1}{8}n^4$ | **$\frac{1}{2}n^4$** | $\to 0$ super-esp. | $\Theta(n^2)$ |

```mermaid
xychart-beta
    title "Celle Base Realizzabili in R2 al Crescere di n (vs Spazio Sintattico)"
    x-axis ["n=2", "n=3", "n=4", "n=5", "n=6"]
    y-axis "Numero di celle / regioni base" 0 --> 450
    line [2, 7, 18, 41, 85]
    line [2, 6, 18, 46, 101]
    line [4, 21, 71, 186, 410]
```
*(Curve dal basso verso l'alto: $F_L(n)$ [`left_of`], $F_F(n)$ [`in_front_of`], $F_{LF}(n)$ [celle congiunte $(\sigma, \tau)$]. Per confronto, lo spazio sintattico $(n!)^2$ sale a $576, 14\,400, 518\,400$.)*

> **Implicazione chiave per la Tappa 2 (Inferenza):** già a $n = 6$, oltre il **$99.92\%$** delle coppie sintatticamente valide $(\pi, \kappa)$ è **geometricamente impossibile nel piano euclideo**.

### 5.2 Integrazione della fibra visiva $\mathcal{V}(q, \theta)$ ("pavimento + torcia elettrica a cono") — `[B — Adattamento Semantic States]`

Immagina di tenere i piedi fermi in un punto $q$ della scacchiera sul pavimento e di ruotare di $360^\circ$ ($\theta \in S^1$) una **torcia elettrica a cono** larga $2\alpha$ che illumina solo tra $r_{\min}$ e $r_{\max}$:

```text
          solo {B}
             ^
     {A, B}  |   vuoto {}
       \     |     /
        \    |    /
         (   q   )   <-- piedi fermi: (left_of, in_front_of) NON cambiano mai!
        /    |    \
       /     |     \
    solo {A}     vuoto {}
```

- Con $k$ oggetti nel range $[r_{\min}, r_{\max}]$, ogni oggetto genera al massimo $2$ eventi ($1$ ingresso e $1$ uscita dal bordo del cono): la rotazione di $360^\circ$ (*Sweep*) partiziona quindi la fibra $S^1$ in **al più $2k$ spicchi di visibilità** (gli archi neri).
- Per la regola **`R1`**, tutti gli stati di quello *Sweep* sono solo "ritagli" (sottoinsiemi $\mathcal{V}$) della **stessa cella sul pavimento**.

**Perché la fibra non esplode in modo esponenziale ($O(n^5)$, non $2^n$):**  
Un cono è un intervallo **continuo** di angoli: non può illuminare l'oggetto 1 e l'oggetto 3 saltando l'oggetto 2 che giace nel mezzo. Pertanto, sopra ciascuna delle $\Theta(n^4)$ celle base, la fibra visita **al più $2n$ sottoinsiemi $\mathcal{V}$** (non $2^n$!).

**Struttura cilindrica 3D e bound asintotico in $SE(2)$:**  
Delle $n^2 + 3n$ superfici con segno in [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md#L33-L42):
1. $2\binom{n}{2} = O(n^2)$ sono **piani verticali** ($h_{ab}^L = 0, h_{ab}^F = 0$), indipendenti da $\theta$;
2. $2n$ sono **cilindri verticali di range** ($\rho_i = r_{\min}, r_{\max}$), indipendenti da $\theta$;
3. Solo **$2n$ superfici dipendono da $\theta$** ($b_i(q, \theta) = \pm\alpha$).

La topologia della fibra $S^1$ cambia sulla base solo attraversando i $2n$ cerchi di range o i luoghi $\angle p_i q p_j = 2\alpha$ (archi di circonferenza per il teorema dell'angolo alla circonferenza) o $\angle p_i q p_j = 0$ (già in $\mathcal{A}_L$): $O(n^2)$ curve algebriche di grado $\le 2$ con $O(n^4)$ celle base. In 3D ogni vertice 0D deve coinvolgere almeno una superficie $b_i = \pm\alpha$, dando:
$$|\mathcal{S}_{SE(2)}(P)| = \underbrace{\Theta(n^4)}_{\text{celle base / rette verticali}} \times \underbrace{O(n)}_{\text{spicchi della fibra } S^1} = O(n^5) \quad \text{(o } O(n^4 \cdot k_{\max}) \text{ con max } k_{\max} \text{ oggetti in } r_{\max}\text{)}.$$
Nel caso peggiore non troncato ($r_{\max}$ grande, $\alpha$ costante) il limite è stretto: $|\mathcal{S}_{SE(2)}| = \Theta(n^5)$.

**Tre meccanismi operativi della fibra nel ragionamento QSR:**
1. **Effetto "maschera" sui muri (stati parziali):** se uno stato vede solo $\{A, B\}$, i muri relazionali che coinvolgono $C$ non sono attivi; questo genera macro-stati più grossolani accanto alle celle fini.
2. **Ricucitura della vista panoramica tramite *Sweep* (anche con cono stretto):** anche con FOV ridotto (es. $60^\circ$) che non inquadra mai tutti gli oggetti insieme, ruotando in $q$ si osservano in sequenza $\{A, B\} \to \{B, C\} \to \{C, D\}$. Grazie a `R1`, il modulo QSR fonde tutte le relazioni osservate lungo la fibra ricostruendo la firma completa della cella base come se avesse visione a $360^\circ$.
3. **Filtraggio geometrico e rottura di `E3`:** dentro o troppo vicino a $\mathrm{conv}(P)$ spariscono gli stati con tutti gli oggetti co-visibili ($> 2\alpha$); inoltre $r_{\min}, r_{\max}$ finiti e pareti/ostacoli possono disconnettere una stessa classe di equivalenza $z$ in più componenti connesse in $SE(2)$ (*perceptual aliasing*).

**`[C — Ipotesi aperte / Tesi]` — Compressione tramite salienza stratificata:** attivando `in_front_of` solo sui $k_F$ oggetti primari vicini e `left_of` sui $k_L$ oggetti medio-salienti, pur mantenendo **tutti** gli oggetti visibili in $\mathcal{V}(x)$ (cfr. [`06_qsr_inference_navigability_and_active_exploration.md`](06_qsr_inference_navigability_and_active_exploration.md#L27-L33)), la complessità effettiva delle micro-celle crolla senza tagli rigidi `Top-K`. La caratterizzazione della *breakdown curve* di navigabilità sarà un contributo sperimentale della tesi.

---

## 6. Confronto Puntuale con i Principali Calcoli QSR e Aspect Graphs

**`[A — Letteratura consolidata]` & `[B — Mappatura esatta su Semantic States]`**

| Formalismo / Calcolo | Riferimento principale | Entità & Frame | Cosa cattura del nostro $z = (\mathcal{V}, \pi, \kappa)$ | Differenza strutturale chiave |
| :--- | :--- | :--- | :--- | :--- |
| **RCC-8** | Randell, Cui & Cohn (1992) | Regioni estese; topologico (allocentrico) | **Nulla** di $(\sigma, \tau)$ su landmark puntiformi | Invariante a omeomorfismi; utile solo per contatto/contenimento (`on-top`, `inside`), non per muri `R2/R3`. |
| **Double-Cross Calculus (DCC)** | Freksa (1992) | Terne di punti $(a, b, q)$; orientamento rispetto al segmento $a \to b$ | **Cattura esattamente $\sigma_{ab}(q)$** (sinistra/destra rispetto ad $a \to b$) | Per la profondità usa le perpendicolari agli *estremi* $a, b$ (15 relazioni: *front/between/back*), non la bisettrice al *punto medio* $h_{ab}^F = 0$. |
| **Dipole Calculus ($\mathcal{DRA}_{24}$)** | Schlieder (1995); Moratz, Renz & Wolter (2000) | Coppie di segmenti orientati (*dipoli*) | Cattura relazioni sinistra/destra tra estremi di segmenti orientati | È binario su segmenti orientati; i nostri landmark non hanno orientamento intrinseco e $(\sigma, \tau)$ non dipendono da $\theta$. |
| **$\mathcal{OPRA}_m$** | Moratz (2006) | Punti orientati (`o-points` $\in SE(2)$); settori angolari di granularità $m$ | **Affine alla fibra visiva $\mathcal{V}(q, \theta)$** (settori centrati su $x$) | È binario su coppie di o-points; il nostro $(\sigma, \tau)$ è ternario su $(q, p_a, p_b)$ e include l'ordine metrico $\tau$, assente in $\mathcal{OPRA}_m$. |
| **Panoramic Views / LPB** | Levitt & Lawton (1990); Schlieder (1993) | Landmark puntiformi + osservatore $q \in \mathbb{R}^2$ ($360^\circ$) | **Corrisponde esattamente ad $\mathcal{A}_L(P)$** (`left_of`, rette $p_a p_b$, chirotopo) | Assume visione $360^\circ$ (nessuna fibra $\theta$, nessun cono) e **non include** l'ordine di profondità $\tau$ ($\mathcal{A}_F$). |
| **Aspect Graphs** | Koenderink & van Doorn (1979); Bowyer & Dyer (1990) | Spazio di vista partizionato in *aspetti* separati da *eventi visivi* | **Descrive l'intera architettura in $SE(2)$**: stati = aspetti, muri = eventi visivi | Quelli classici riguardano proiezioni 2D di solidi 3D; `Semantic States` è un **aspect graph qualitativo relazionale su $SE(2)$** per landmark puntiformi. |

### Sintesi della collocazione scientifica — `[B]` & `[C]`
Il nostro vocabolario $(\mathcal{V}, \pi, \kappa)$ realizza l'**accoppiamento esatto** di tre strutture consolidate:
1. **Chirotopo / Panoramic View** ($\mathcal{A}_L$, Goodman–Pollack / Levitt–Lawton / Schlieder) per `left_of`;
2. **Sezione piana del Permutaedro / Overlay di Voronoi di ordine $k$** ($\mathcal{A}_F$, Bennett–Hays / Good–Tideman / Lee / Aurenhammer) per `in_front_of`;
3. **Aspect Graph su fibrato $SE(2) = \mathbb{R}^2 \times S^1$** (Koenderink–van Doorn / Bowyer–Dyer) per la visibilità a cono $\mathcal{V}(q, \theta)$.

In letteratura $\mathcal{A}_L(P)$ (geometria affine/proiettiva degli order types) e $\mathcal{A}_F(P)$ (geometria metrica delle distanze) sono quasi sempre studiate separatamente: formalizzare e sfruttare i **vincoli incrociati tra $(\sigma, \tau)$** nell'intersezione $\mathcal{A}_{LF}(P)$ per inferire stati non visitati e guidare sonde informative in $SE(2)$ è il contributo teorico centrale sviluppato nelle Tappe 2 e 3.

---

---

# Parte II — Modello Matematico di Inferenza di Stati Non Visitati (Tappa 2)

## 7. Storia delle Osservazioni $\mathcal{O}_{0:t}$, Ricucitura via *Sweep* e Spazio delle Ipotesi $\mathcal{H}_t$

### 7.1 Intuizione pratica ("come nel Sudoku")

Immagina di bendare un detective e di fargli fare un breve giro attorno a una stanza con $n$ sedie: ogni volta che si ferma fa una piroetta su se stesso (*Sweep* a $360^\circ$) e annota che cosa vede a sinistra/destra e davanti/dietro; quando si sposta annota quale "corda" (`left_of`) o "riga a metà strada" (`in_front_of`) ha appena scavalcato.

L'analogia migliore è quella del **Sudoku**, dove conviene distinguere chiaramente **due livelli**:

1. **Le griglie complete ancora compatibili $\longleftrightarrow$ $\mathcal{H}_t$ (spazio delle ipotesi sull'ambiente):** ogni singolo elemento $h \in \mathcal{H}_t$ è una *"mappa qualitativa completa della stanza"* (una possibile forma qualitativa della disposizione degli $n$ oggetti, che genera una specifica scacchiera di celle e confini).
2. **Le singole caselle del Sudoku $\longleftrightarrow$ gli stati semantici $z$:** le celle/viste che il robot può incontrare sul pavimento.

Il punto chiave è che **non classifichiamo gli stati uno per uno a mano, ma potiamo le mappe globali in $\mathcal{H}_t$**; la classificazione di tutti gli stati emerge automaticamente guardando che cosa hanno in comune le mappe sopravvissute:

- stato già visitato fisicamente $\implies$ **Confermato**;
- stato presente in **tutte** le mappe sopravvissute in $\mathcal{H}_t$ $\implies$ **Inferito con certezza** (*"non ci sono mai andato, ma qualunque sia la vera disposizione tra quelle rimaste, quella cella esiste per forza sul piano libero"*);
- stato presente solo in **alcune** mappe di $\mathcal{H}_t$ $\implies$ **Ipotetico / Ambiguo** (*"è un test diagnostico: se vado lì, scopro quali mappe sono vere e quali false"*);
- stato assente in **tutte** le mappe di $\mathcal{H}_t$ $\implies$ **Impossibile** (*"scartato per sempre"*).

Tutta la Parte II descrive un unico motore di ragionamento composto da **4 ingranaggi in cascata**:
1. **Filtrare $\mathcal{H}_t$ (Sezione 7):** trasformare il diario di bordo del robot ($\mathcal{O}_{0:t}$ + piroette *Sweep*) in un filtro sul catalogo finito $\mathcal{H}_0$ delle mappe possibili.
2. **Le "regole del Sudoku" `V1–V5` (Sezione 8):** le leggi geometriche che stabiliscono *quali mappe esistono* in $\mathcal{H}_0$ e *quali stati sono vietati*.
3. **Le 5 etichette nel grafo (Sezione 9):** assegnare a ogni stato e arco un'etichetta operativa (*Confermato, Inferito certo, Ipotetico, Impossibile, Bloccato*).
4. **Verifica su $n = 3$, salto a $n = 4$ e mondo reale a due livelli (Sezioni 10–12):** vedere il motore in azione, capire dove nasce la complessità per $n \ge 4$ ed evitare che una parete reale corrompa la geometria euclidea.

### 7.2 Ricucitura della fibra sulla base (*Sweep Lifting*) — `[B — Adattamento Semantic States]`

Fino al tempo $t$, il robot accumula un **diario di bordo** fatto di osservazioni e transizioni *event-triggered*:
$$\mathcal{O}_{0:t} = \big(z_0,\, e_1,\, z_1,\, e_2,\, \dots,\, e_t,\, z_t\big)$$
dove $z_k = (\mathcal{V}_k, \sigma^{(k)}|_{\mathcal{V}_k}, \tau^{(k)}|_{\mathcal{V}_k})$ e ciascun evento $e_k$ appartiene a:
$$e_k \in \big\{\mathrm{rot}(g_i^\pm),\; \mathrm{trans}(g_i^{\min/\max}),\; \mathrm{trans}(h_{ab}^L),\; \mathrm{trans}(h_{ab}^F),\; \mathrm{blocked}(w)\big\}.$$

*Intuizione pratica:* come visto nella Sezione 5.2, la camera è una *torcia a cono* ($\theta \in S^1$), quindi in un singolo frame spesso non vede tutti gli oggetti insieme. Per la regola **`R1`** ([`01_framework_and_algorithms.md`](01_framework_and_algorithms.md#L62)), però, ruotando sul posto i piedi $q_r$ non si muovono e le relazioni `(left_of, in_front_of)` non cambiano mai. Raggruppando tutti gli stati collegati da sole rotazioni otteniamo una sorta di *"vista panoramica ricucita"* della stessa fermata sul pavimento, sulla quale possiamo applicare i teoremi planari della Parte I.

Formalmente, raggruppiamo gli stati osservati in **componenti connesse per soli archi di rotazione (`R1`)**, chiamate **cluster di *Sweep*** $C_1, \dots, C_m$:
- tutti gli stati $z_k \in C_r$ condividono **la stessa posizione base** $q_r \in \mathbb{R}^2$;
- fondendoli otteniamo una **firma di base parziale** $\tilde{\omega}_r = (\tilde{\sigma}_r, \tilde{\tau}_r) \in \{-1, +1, \bot\}^{\binom{n}{2}}$:
  $$\tilde{\sigma}_r(a, b) = \sigma^{(k)}(a, b) \quad \text{se } \exists\, z_k \in C_r \text{ con } \{a,b\} \subseteq \mathcal{V}_k \quad (\text{altrimenti } \bot),$$
  e analogamente per $\tilde{\tau}_r(a, b)$ (dove $\bot$ indica semplicemente *"coppia non ancora osservata insieme da questa fermata"*), più la famiglia degli insiemi co-visibili osservati $\mathcal{F}_r = \{\mathcal{V}_k : z_k \in C_r\}$ e l'ordine ciclico dei bearing lungo la fibra $S^1$;
- ogni transizione traslazionale `R2`/`R3` tra due cluster, $C_r \xrightarrow{w} C_{r'}$, attesta che le rispettive celle base sono **direttamente adiacenti attraverso il singolo muro $w \in \{h_{ab}^L, h_{ab}^F\}$** (sotto `E2`).

### 7.3 Definizione formale di $\mathcal{H}_0$ e del *Version Space* $\mathcal{H}_t$ — `[A]` & `[B]`

**`[A — Letteratura consolidata]`** — L'idea di mantenere l'insieme di tutte le ipotesi consistenti con i dati osservati e di classificare nuove istanze in base al consenso unanime o parziale delle ipotesi sopravvissute è formalizzata dalla teoria dei **Version Spaces** *(Mitchell, 1982)* e, in ambito QSR, dalle reti di vincoli qualitativi **QCN (*Qualitative Constraint Networks*)** *(Mackworth, 1977; Renz & Nebel, 2007)*.

**`[B — Adattamento Semantic States]`** — *Perché $\mathcal{H}_0$ è finito anche se le posizioni $P \in (\mathbb{R}^2)^n$ sono continue?* Come stabilito nella Sezione 1.3, al **Livello 1 (puro QSR)** tutte le relazioni $(\sigma, \tau)$ e il vincolo angolare $2\alpha$ sono invarianti rispetto alle **similitudini dirette** $\mathrm{Sim}^+(2)$ (traslazioni, rotazioni e riscalamenti uniformi). Due passaggi di astrazione trasformano quindi l'infinità di stanze possibili in un catalogo finito di "mappe tipo":

1. **Quoziente per $\mathrm{Sim}^+(2)$:** se sposti tutta la stanza di 3 metri, la ruoti o la ingrandisci di $2\times$, il grafo qualitativo resta identico. Lo spazio continuo delle forme in posizione generale è quindi:
   $$\mathcal{C}_n = (\mathbb{R}^2)^n_{\text{gen}} / \mathrm{Sim}^+(2)$$
   che ha dimensione reale $2n - 4$ (ad esempio, fissando $p_1 = (0,0)$ e $p_2 = (1,0)$, per $n = 3$ la forma di un triangolo dipende da sole $2$ coordinate reali).
2. **Quoziente per equivalenza combinatoria $\equiv_{\text{QSR}}$:** anche cambiando di poco gli angoli di una configurazione (es. da $58^\circ$ a $62^\circ$), la **scacchiera qualitativa delle celle e dei confini** $G_{LF}(P) = (V_{LF}(P), E_{LF}(P))$ non cambia: cambiano solo le dimensioni metriche delle celle, non *quali* celle esistono né *chi confina con chi*. Diciamo $P \equiv_{\text{QSR}} P'$ se $\mathcal{A}_{LF}(P)$ e $\mathcal{A}_{LF}(P')$ producono lo stesso grafo etichettato $G_{LF}$. Lo **spazio a priori delle ipotesi** è allora l'insieme **finito** delle classi di equivalenza combinatoria realizzabili nel piano euclideo:
   $$\mathcal{H}_0 = \mathcal{C}_n / {\equiv_{\text{QSR}}}.$$
   Ogni ipotesi $h \in \mathcal{H}_0$ determina univocamente l'insieme $\mathcal{S}_1(h)$ di tutti gli stati qualitativi realizzabili al Livello 1 (piano libero + cono di semi-apertura $\alpha$) e il relativo grafo di adiacenza $G_{LF}(h)$.

**Definizione (*Version Space* QSR al tempo $t$ — Livello 1):**
$$\mathcal{H}_t = \Big\{\, h \in \mathcal{H}_0 \;\Big|\; \exists\, P \in h,\; \exists\, (q_1, \dots, q_m) \in (\mathbb{R}^2)^m \text{ tali che } (P, q_{1:m}) \models \mathcal{O}_{0:t}^{(1)} \,\Big\}$$
dove $(P, q_{1:m}) \models \mathcal{O}_{0:t}^{(1)}$ richiede **tre controlli di coerenza** per ogni cluster $C_r$ e ogni arco traslazionale osservato $C_r \xrightarrow{w} C_{r'}$:
1. **Consistenza di cella:** la firma parziale $\tilde{\omega}_r$ è compatibile con la cella $\omega(q_r) \in V_{LF}(h)$;
2. **Consistenza di adiacenza (`R2`/`R3`):** le celle $\omega(q_r)$ e $\omega(q_{r'})$ condividono una faccia 1D sul muro $w$ in $E_{LF}(h)$;
3. **Consistenza angolare del cono:** per ogni $\mathcal{V} \in \mathcal{F}_r$, i raggi da $q_r$ verso $P|_{\mathcal{V}}$ stanno in un settore di ampiezza $\le 2\alpha$ (e concordano con l'ordine ciclico dello *Sweep*).

Nel caso esatto (senza rumore percettivo), ogni nuovo indizio può solo **restringere** il mazzo delle mappe sopravvissute:
$$\mathcal{H}_0 \supseteq \mathcal{H}_1 \supseteq \dots \supseteq \mathcal{H}_t \neq \emptyset.$$

> **Nota critica sul mondo reale:** un evento di blocco fisico `blocked(w)` **non** entra in $\mathcal{O}_{0:t}^{(1)}$ e **non** pota $\mathcal{H}_t$ al Livello 1 — una parete della stanza non viola la geometria euclidea degli oggetti! Viene invece gestito al **Livello 2** (Sezione 12).

---

## 8. Gerarchia dei Vincoli di Realizzabilità Euclidea (`V1–V5`)

Le regole `V1–V5` sono **5 filtri progressivi** — dal singolo fotogramma fino ai vincoli incrociati tra `left_of` e `in_front_of` — che eliminano a priori la stragrande maggioranza delle $(n!)^2$ combinazioni sintattiche.

### `V1` — Vincoli intra-stato di ordine e convessità del cono — `[B]`
*Intuizione:* in un singolo fotogramma, sia la classifica di profondità sia l'ordine da sinistra a destra devono essere lineari e privi di cicli (se `left_of` avesse un ciclo su 3 oggetti, saresti *dentro* il triangolo e non potresti inquadrarli tutti insieme nel cono).

Formalmente, per ogni stato osservabile $z = (\mathcal{V}, \sigma, \tau)$ con cono $\alpha < \pi/2$:
1. $\tau|_{\mathcal{V}}$ è **sempre** un ordine totale stretto aciclico (indotto dalla funzione reale $i \mapsto \|q - p_i\|$).
2. $\sigma|_{\mathcal{V}}$ **deve** essere un ordine totale stretto aciclico (indotto dall'angolo di bearing in $[-\alpha, +\alpha]$). Un 3-ciclo in $\sigma|_{\mathcal{V}}$ implicherebbe $q \in \mathrm{conv}(P|_{\mathcal{V}})$ e un angolo sotteso $> \pi > 2\alpha$, incompatibile con la co-visibilità nel cono.

### `V2` — Vincoli dinamici di transizione (`R1–R3` e Permutaedro) — `[A]` & `[B]`
*Intuizione:* ruotando sul posto gli ordini non cambiano; attraversando un solo muro possono scambiarsi **solo due oggetti adiacenti** in classifica (mai il 1° col 3° saltando il 2°).

Sotto l'assunzione `E2` (attraversamento di un solo muro alla volta):
- **`R1` (fibra):** $\sigma_{ab}$ e $\tau_{ab}$ sono invarianti su tutti gli stati di uno *Sweep*.
- **`R2` (`left_of`):** attraversare $h_{ab}^L$ inverte $\sigma_{ab}$ **solo se $a$ e $b$ sono adiacenti in $\pi$**, lasciando $\tau$ invariato.
- **`R3` (`in_front_of`):** attraversare $h_{ab}^F$ inverte $\tau_{ab}$ **solo se $a$ e $b$ sono adiacenti in $\kappa$** (arco sull'1-scheletro del permutaedro $\Pi_{n-1}$), lasciando $\sigma$ invariato.

### `V3` — Vincoli di chirotopo su terne, quadruple e quintuple (solo `left_of`) — `[A]`
*(Goodman & Pollack, 1980; Knuth, 1992; Björner et al., 1993/1999)*

*Intuizione:* una sedia chiusa dentro un triangolo non appare mai tutta a sinistra o tutta a destra; due diagonali che si incrociano non possono mai essere separate da un solo raggio visivo.

Estendendo $\chi$ da $P$ a $P \cup \{q\}$ mediante $\sigma_{ab}(q) = \chi(p_a, p_b, q)$, la funzione $\chi$ deve soddisfare gli **assiomi di Grassmann–Plücker** (o i 5 assiomi dei *CC-systems* di Knuth, 1992):
1. **Antisimmetria ciclica:** $\chi(a,b,c) = \chi(b,c,a) = -\chi(a,c,b)$.
2. **Assioma di interiorità (4 punti):** se $\chi(a,b,d) = \chi(b,c,d) = \chi(c,a,d) = +1$ (cioè $d \in \mathrm{int}(\triangle abc)$), allora $\chi(a,b,c) = +1$. *Conseguenza:* in nessuna vista esterna $d$ può apparire primo o ultimo in $\pi$.
3. **Relazione di Grassmann–Plücker a 3 termini (5 punti, tra cui $q$):** per ogni cinquina $(t, a, b, c, d)$, i tre prodotti
   $$\chi(t,a,b)\chi(t,c,d),\quad -\chi(t,a,c)\chi(t,b,d),\quad \chi(t,a,d)\chi(t,b,c)$$
   non possono avere tutti lo stesso segno (vieta ad esempio `(A,C,B,D)` in un quadrilatero convesso $ABCD$).

Come visto in Sezione 3.3, per **$n \le 8$** gli assiomi `V3` sono **necessari e sufficienti** per la realizzabilità euclidea della sola partizione $\mathcal{A}_L(P)$.

### `V4` — Vincoli di Voronoi / Unfolding (solo `in_front_of`) — `[A]`
*(Bennett & Hays, 1960; Good & Tideman, 1977; Aurenhammer, 1991)*

*Intuizione:* un oggetto interno al triangolo non può mai essere il più lontano di tutti; in un quadrilatero convesso solo una delle due coppie di vertici opposti può essere la coppia dei 2 oggetti più vicini.

1. **Concorrenza nei circocentri (3 punti):** le tre bisettrici $b_{ab}, b_{bc}, b_{ca}$ concorrono in un solo punto $O_{abc}$ (nessuna cella di $\mathcal{A}_F$ può essere delimitata da un triangolo di bisettrici della stessa terna).
2. **Non-massimalità dei punti interni (4 punti):** se $d \in \mathrm{int}(\triangle abc)$, $d$ **non può mai essere il più lontano** in $\kappa$ (ogni cerchio centrato in $q$ che contiene $a, b, c$ contiene per convessità anche $d$: elimina subito $6$ permutazioni su $24$).
3. **Condizione di Delaunay / coppia opposta (4 punti convessi):** in un quadrilatero convesso $abcd$ (non cocircolare), esattamente una coppia di vertici opposti ha somma degli angoli interni $> 180^\circ$ (es. $\angle a + \angle c > 180^\circ$). Allora **$\{a, c\}$ può** essere la coppia dei 2 oggetti più vicini, mentre **$\{b, d\}$ non può mai** essere la coppia dei 2 più vicini (né $\{a, c\}$ la coppia dei 2 più lontani).

### `V5` — Vincoli incrociati $\sigma \leftrightarrow \tau$ sulle terne — `[B]` / `[C]`

Questo è il cuore più potente dell'inferenza: **anche se $\pi$ è valida in $\mathcal{A}_L$ e $\kappa$ è valida in $\mathcal{A}_F$, la loro combinazione $(\pi, \kappa)$ può essere geometricamente impossibile!**

Consideriamo una qualunque terna non collineare $\{X, M, Y\} \subseteq P$ osservata da $q \notin \mathrm{conv}\{X, M, Y\}$ con ordine laterale **$\pi(q)|_{\{X,M,Y\}} = (X, M, Y)$** ($X$ a sinistra, $M$ al centro, $Y$ a destra).

*Intuizione geometrica:* se vedi un albero $M$ in mezzo tra due lampioni $X$ e $Y$, esistono solo due casi:
- **Settore di vertice ($\chi(X, Y, M) = -1$):** $M$ è **davanti** al segmento $XY$, intrappolato dentro il triangolo $\triangle qXY$.
- **Settore di lato ($\chi(X, Y, M) = +1$):** $M$ è **dietro** il segmento $XY$, oltre la congiungente tra i due lampioni.

```text
   CASO 1: Settore di vertice                 CASO 2: Settore di lato
        chi(X, Y, M) = -1                         chi(X, Y, M) = +1

        X ----------- Y                                   M   (dietro!)
         \     M     /                                   / \
          \  (qui!) /                                   X---Y
           \   |   /                                     \ /
            \  |  /                                       q
             \ | /
               q
   M e' dentro il triangolo qXY:             M puo' essere il piu' vicino SOLO SE
   NON puo' MAI essere il piu' lontano!      l'angolo XMY e' OTTUSO (> 90°)!
```

#### Teorema 2.1 — Legge del Settore di Vertice (*Convexity Depth Barrier*) — `[B]` / `[C]`
> Se $\pi(q)|_{\{X,M,Y\}} = (X, M, Y)$ e $\chi(X, Y, M) = -1$ (ossia $M \in \mathrm{int}(\triangle qXY)$), allora **$M$ non può mai essere il più lontano dei tre**:
> $$\kappa(q)|_{\{X,M,Y\}} \notin \big\{(X, Y, M),\; (Y, X, M)\big\}.$$

*Dimostrazione.* Poiché $M \in \mathrm{int}(\triangle qXY)$, esistono pesi $\lambda_0, \lambda_1, \lambda_2 > 0$ con $\lambda_0 + \lambda_1 + \lambda_2 = 1$ tali che $M = \lambda_0 q + \lambda_1 X + \lambda_2 Y$. Sottraendo $q$ e applicando la disuguaglianza triangolare (stretta convessità della norma euclidea):
$$\|M - q\| = \|\lambda_1(X - q) + \lambda_2(Y - q)\| \le \lambda_1\|X - q\| + \lambda_2\|Y - q\| < (\lambda_1 + \lambda_2)\max\big(\|X - q\|, \|Y - q\|\big) < \max\big(\|X - q\|, \|Y - q\|\big). \quad \square$$

> **Corollario 2.1 (Identificazione istantanea dell'orientamento da un singolo frame):**  
> Se in una singola osservazione il robot vede $\pi|_{\{X,M,Y\}} = (X, M, Y)$ e contemporaneamente $M$ è **il più lontano** dei tre ($\tau_{XM} = +1 \land \tau_{YM} = +1$), allora **necessariamente $\chi(X, Y, M) = +1$** (il robot si trova con certezza nel settore di lato $XY$, fissando l'orientamento della terna e dimezzando subito le ipotesi compatibili!).

#### Teorema 2.2 — Legge del Settore di Lato (*Criterio dell'Angolo Ottuso*) — `[B]` / `[C]`
> Se $\pi(q)|_{\{X,M,Y\}} = (X, M, Y)$ e $\chi(X, Y, M) = +1$ (settore di lato $XY$), allora esiste un punto $q$ in quel settore in cui **$M$ è il più vicino dei tre** ($\kappa|_{\{X,M,Y\}} \in \{(M,X,Y), (M,Y,X)\}$) **se e solo se $\angle XMY > 90^\circ$** (triangolo ottusangolo in $M$).

*Dimostrazione.*
- **($\Leftarrow$)** Se $\angle XMY > 90^\circ$, per il teorema di Talete $M$ giace strettamente dentro la circonferenza di diametro $XY$. Quindi il punto medio $P_0 = \frac{X+Y}{2}$ soddisfa $\|P_0 - M\| < \|P_0 - X\| = \|P_0 - Y\|$. Per continuità della distanza, esiste un intorno di $P_0$ dentro il settore di lato $XY$ in cui $\|q - M\| < \min(\|q - X\|, \|q - Y\|)$.
- **($\Rightarrow$)** Supponiamo $\angle XMY \le 90^\circ$. Senza perdita di generalità (per $\mathrm{Sim}^+(2)$), poniamo $X = (-1, 0)$, $Y = (1, 0)$ e $M = (x_M, y_M)$ con $y_M > 0$ e $x_M^2 + y_M^2 \ge 1$. Un punto $q = (x, y)$ nel settore di lato $XY$ soddisfa $y < 0$ e il segmento $qM$ interseca il segmento aperto $XY$.
  - *Caso 1 ($|x_M| < 1$):* le disequazioni $\|q-M\|^2 < \|q-X\|^2$ e $\|q-M\|^2 < \|q-Y\|^2$ equivalgono a $x_M^2 + y_M^2 - 1 < 2x(1 + x_M) + 2y y_M$ e $x_M^2 + y_M^2 - 1 < 2x(x_M - 1) + 2y y_M$. Moltiplicandole per i pesi positivi $(1 - x_M)$ e $(1 + x_M)$ e sommandole si elimina $x$: $0 \le 2(x_M^2 + y_M^2 - 1) < 4 y y_M < 0$, assurdo.
  - *Caso 2 ($x_M \ge 1$, simmetrico per $x_M \le -1$):* poiché $qM$ interseca il segmento aperto $XY$ e $y < 0 < y_M$, si ha necessariamente $x < 1$. Allora $(q - \frac{Y+M}{2})\cdot(M - Y) = (x - \frac{1+x_M}{2})(x_M - 1) + (y - \frac{y_M}{2})y_M < 0$ (il primo addendo è $\le 0$, il secondo è strettamente $< 0$), quindi $\|q - Y\| < \|q - M\|$ sempre. $\square$

#### Teorema 2.3 — Legge di Pasch per le Celle Esterne a Profondità Intermedia — `[B]` / `[C]`
> *Intuizione:* guardando un triangolo acutangolo dal lato $XY$ (con $M$ dietro), di solito $M$ è il più lontano (3°). Esiste una piccola "tasca" vicino a $X$ in cui $M$ diventa 2° (dietro $X$, davanti a $Y$) **solo se il lato $XM$ è più corto del lato $XY$**. Osservare o no quella tasca svela quindi quale lato è più corto, senza usare un righello!
>
> In un triangolo acutangolo $\triangle XMY$, nel settore di lato $XY$ ($\chi(X,Y,M) = +1$), la cella esterna limitata con $\kappa = (X, M, Y)$ esiste **se e solo se $\|X - M\| < \|X - Y\|$**.

*Dimostrazione.* Tale cella esiste nel settore di lato $XY$ se e solo se la bisettrice $b_{MY}$ entra nel settore di lato $XY$ attraversando il segmento aperto $XY$ (per poi uscire lungo la semiretta $MX$ oltre $X$). Poiché $b_{MY}$ attraversa il punto medio del lato $MY$, per l'assioma di Pasch esce dal triangolo $\triangle XMY$ attraverso il segmento aperto $XY$ se e solo se $X$ e $Y$ stanno su lati opposti di $b_{MY}$, ovvero $\|X - M\| < \|X - Y\|$. $\square$

#### Corollario di Classificazione Esatta per $n = 3$ — `[C]`
> Ogni configurazione generica (scalena, non rettangola) di $3$ oggetti $(A, B, C)$ appartiene a **uno di esattamente $24$ tipi combinatori** di $\mathcal{A}_{LF}(3)$:
> $$|\mathcal{H}_0^{(3)}| = \underbrace{2}_{\chi(A,B,C) \in \{\pm 1\}} \times \underbrace{3! = 6}_{\text{ordine lunghezze lati}} \times \underbrace{2}_{\text{acutangolo vs ottusangolo}} = \mathbf{24}.$$
> Ciascuna delle $24$ ipotesi determina in modo esatto e univoco tutte le $15$ (se acutangolo) o $17$ (se ottusangolo) celle esterne e tutti i loro archi `R2`/`R3`.

> **Estensione a $n \ge 4$:** proiettando qualsiasi stato candidato $(\pi, \kappa)$ su tutte le $\binom{n}{3}$ terne $\{a, b, c\}$ (es. $20$ terne per $n = 6$), se i Teoremi 2.1–2.3 falliscono su *anche una sola terna*, lo stato viene scartato istantaneamente (in stile *path-consistency* su reti di vincoli qualitativi; *Mackworth, 1977; Clementini, Di Felice & Hernández, 1997; Moratz & Ragni, 2008*).

---

## 9. Tassonomia Formale degli Stati e degli Archi — `[B]` & `[C]`

Dato lo spazio delle ipotesi compatibili $\mathcal{H}_t$ al tempo $t$ e indicato con $\mathcal{S}_1(h)$ l'insieme degli stati realizzabili al Livello 1 nell'ipotesi $h \in \mathcal{H}_t$, ogni stato candidato $z = (\mathcal{V}, \pi, \kappa)$ appartiene esattamente a una delle seguenti **5 classi operative** (4 logiche di Livello 1 + 1 fisica di Livello 2):

| Classe | Simbolo | Definizione formale | Significato operativo per il robot |
| :--- | :---: | :--- | :--- |
| **1. Confermato** | $\mathcal{S}_t^{\text{conf}}$ | $\exists\, k \le t : z_k = z$ | Già visitato fisicamente; usabile con costo minimo in Dijkstra. |
| **2. Inferito con certezza** | $\mathcal{S}_t^{\text{cert}}$ | $z \in \left(\bigcap_{h \in \mathcal{H}_t} \mathcal{S}_1(h)\right) \setminus \mathcal{S}_t^{\text{conf}}$ | **Obbligatorio sul piano libero** in tutte le ipotesi compatibili; pronto per navigazione *lazy / on-demand*. |
| **3. Ipotetico / Ambiguo** | $\mathcal{S}_t^{\text{hyp}}$ | $z \in \left(\bigcup_{h \in \mathcal{H}_t} \mathcal{S}_1(h)\right) \setminus \left(\bigcap_{h \in \mathcal{H}_t} \mathcal{S}_1(h)\right)$ | Esiste solo in parte di $\mathcal{H}_t$; **bersaglio prioritario delle sonde informative** della Tappa 3. |
| **4. Impossibile** | $\mathcal{S}_t^{\text{imp}}$ | $z \notin \bigcup_{h \in \mathcal{H}_t} \mathcal{S}_1(h)$ | Incompatibile con $\mathbb{R}^2$ o con $2\alpha$; **eliminato definitivamente**. |
| **5. Bloccato / Fuori portata** *(Liv. 2)* | $\mathcal{S}_t^{\text{blk}}$ | $z \in \mathcal{S}_t^{\text{cert}} \cup \mathcal{S}_t^{\text{hyp}}$ ma violazione fisica ($r_{\max}/d_{\min}$ o `blocked`) | Esiste in $\mathbb{R}^2$ ma non è raggiungibile/visibile nella stanza reale; marcato non navigabile senza falsificare $\mathcal{H}_t$. |

La **stessa identica partizione** si applica agli **archi di transizione** $e = (u \xrightarrow{w} v)$ tra coppie di stati, confrontando $e \in E_{LF}(h)$ per tutti gli $h \in \mathcal{H}_t$.

```mermaid
flowchart TD
    CAND["Stato / Arco candidato z"] --> Q1{"Osservato in O_0:t?"}
    Q1 -- "Sì" --> CONF["1. CONFERMATO (S_conf)"]
    Q1 -- "No" --> Q2{"Presente in TUTTI gli h in H_t?"}
    Q2 -- "Sì" --> Q_L2A{"Bloccato o fuori portata (Livello 2)?"}
    Q_L2A -- "No" --> CERT["2. INFERITO CERTO (S_cert - pronto per Lazy Nav)"]
    Q_L2A -- "Sì" --> BLK["5. FISICAMENTE BLOCCATO (S_blk - non pota H_t)"]
    Q2 -- "No" --> Q3{"Presente in ALMENO un h in H_t?"}
    Q3 -- "Sì" --> Q_L2B{"Bloccato o fuori portata (Livello 2)?"}
    Q_L2B -- "No" --> HYP["3. IPOTETICO / AMBIGUO (S_hyp - bersaglio Active Probe)"]
    Q_L2B -- "Sì" --> BLK
    Q3 -- "No" --> IMP["4. IMPOSSIBILE (S_imp - potato a priori)"]
```

---

## 10. Esempio Completo Svolto a Mano su $n = 3$ Oggetti (`Fast Tour` $\to$ Inferenza)

Prendiamo una scena reale concreta (ignota al robot, che **non possiede coordinate**): il triangolo scaleno acutangolo
$$A = (0, 0), \qquad B = (4, 0), \qquad C = (1, 3)$$
con orientamento antiorario $\chi(A,B,C) = +1$, lunghezze $AC = \sqrt{10} \approx 3.16 < AB = 4 < BC = \sqrt{18} \approx 4.24$ e circocentro $O = (2, 1)$ interno al triangolo.

Lo spazio sintattico full-view ($|\mathcal{V}| = 3$) ha **$36$ stati candidati** $(\pi, \kappa)$, mentre sul piano reale esistono esattamente **$15$ celle esterne** (più i $16$ stati parziali con $|\mathcal{V}| \le 2$, totale **$31$ stati**).

```text
                       \  Vertice C: pi=(B,C,A)  /
                        \  (C,A,B)  |b_AB (C,B,A)/
                         \          |           /
          Lato AC:        \    C=(1,3)         /   Lato BC: pi=(B,A,C)
          pi=(C,B,A)       \       /|\        /    [4 celle: (C,B,A), (B,C,A),
          [2 celle:         \     / | \      /      + 2 triangoli limitati
           (C,A,B), (A,C,B)] \   /  O  \    /       (C,A,B) e (B,A,C)]
                              \ /   |   \  /
               ----------------A---------B----------------
                              /     |b_AB \
           Vertice A:        /  Lato AB:   \     Vertice B:
           pi=(C,A,B)       /  pi=(A,C,B)   \    pi=(A,B,C)
           [2 celle:       / [3 celle:       \   [2 celle:
           (A,C,B),(A,B,C)]/  (A,B,C),(B,A,C),\   (B,A,C),(B,C,A)]
                          /   +(A,C,B) limit.] \
```

Il robot esegue un **breve arco parziale** attorno al solo spigolo $B \to C$ (senza **mai** visitare il lato $AC$ né il vertice $A$):

1. **Passo 0 — A priori ($t = 0$):** $|\mathcal{H}_0| = \mathbf{24}$ ipotesi ($2$ orientamenti $\times$ $6$ ordini di lati $\times$ $2$ acuto/ottuso). Tutti i $36$ stati full-view sono ipotetici.
2. **Passo 1 — Un singolo frame full-view $z_1$:** davanti al lato $AB$ il robot vede $\pi = (A, C, B)$, $\kappa = (A, B, C)$.
   - *Corollario 2.1:* $C$ è al centro in `left_of` ma è **il più lontano** in `in_front_of` $\implies$ $\mathbf{\chi(A, B, C) = +1}$ con certezza $100\%$.
   - $|\mathcal{H}_1|$ crolla da **$24 \to 12$**: **$1$** confermato ($z_1$), **$5$** inferiti certi (le altre 5 celle illimitate nei settori di lato, più i $16$ stati parziali), **$6$** provati impossibili (i 2 casi con vertice più lontano nei 3 settori di vertice), **$24$** ipotetici.
3. **Passo 2 — Mini-arco attorno al vertice $B$ ($z_1 \to z_2 \to z_3 \to z_4$):**
   - attraverso $h_{AB}^F \to z_2 = \big((A,C,B), (B,A,C)\big)$ *(conferma uno stato già inferito!)*;
   - attraverso $h_{BC}^L \to z_3 = \big((A,B,C), (B,A,C)\big)$ *(settore vertice $B$)*;
   - attraverso $h_{AC}^F \to z_4 = \big((A,B,C), (B,C,A)\big)$ *(resta nel settore vertice $B$)*.
   - Poiché nel settore vertice $B$ coesistono $(B,A,C)$ e $(B,C,A)$, $\triangle ABC$ **non può essere ottusangolo né in $A$ né in $C$** (dove i vertici acuti hanno 1 sola cella nel proprio settore) $\implies$ $|\mathcal{H}_4|$ scende da **$12 \to 8$** ($6$ acutangole $+$ $2$ ottusangole in $B$).
4. **Passo 3 — Prosecuzione verso il vertice $C$ ($z_4 \to z_5 \to z_6 \to z_7 \to z_8$):**
   - $h_{AB}^L \to z_5 = \big((B,A,C),(B,C,A)\big)$, $h_{BC}^F \to z_6 = \big((B,A,C),(C,B,A)\big)$;
   - $h_{AC}^L \to z_7 = \big((B,C,A),(C,B,A)\big)$, $h_{AB}^F \to z_8 = \big((B,C,A),(C,A,B)\big)$ *(2 celle nel settore vertice $C$)*.
   - Questo elimina anche le 2 ipotesi ottusangole in $B$: **$\triangle ABC$ è provato strettamente ACUTANGOLO** $\implies$ $|\mathcal{H}_8| = \mathbf{6}$ (restano solo i $6$ ordinamenti delle lunghezze dei lati!).
   - Senza aver **mai** visitato il lato $AC$ né il vertice $A$: **$8$** confermati, **$4$** full-view **inferiti con certezza** (l'intero settore del **lato $AC$**: $\big((C,B,A),(C,A,B)\big)$, $\big((C,B,A),(A,C,B)\big)$; e l'intero settore del **vertice $A$**: $\big((C,A,B),(A,C,B)\big)$, $\big((C,A,B),(A,B,C)\big)$ — con tutti i relativi archi `R2`/`R3`! Totale **$28$ stati garantiti su $31$**), **$18$** provati impossibili (12 nei settori di vertice + 6 per il Teorema 2.2), e solo **$6$** ipotetici organizzati in **3 coppie mutualmente esclusive** (per il Teorema 2.3):
     1. $\{AB \text{ vs } BC\}$: $\big(\text{lato }BC,\, (B,A,C)\big)$ *oppure* $\big(\text{lato }AB,\, (B,C,A)\big)$;
     2. $\{AC \text{ vs } AB\}$: $\big(\text{lato }AB,\, (A,C,B)\big)$ *oppure* $\big(\text{lato }AC,\, (A,B,C)\big)$;
     3. $\{AC \text{ vs } BC\}$: $\big(\text{lato }BC,\, (C,A,B)\big)$ *oppure* $\big(\text{lato }AC,\, (C,B,A)\big)$.
5. **Passo 4 — Collasso completo ($|\mathcal{H}|: 6 \to 1$) con 2 sonde mirate:** sondando solo $2$ di quei $6$ stati (es. $\big(\text{lato }BC, (B,A,C)\big) \implies AB < BC$, e $\big(\text{lato }AB, (A,C,B)\big) \implies AC < AB$), per transitività $AC < AB < BC$ si deduce anche il 3° bit senza sondarlo. Tutte le **$15$** celle esterne ($31$ stati) e tutti i loro archi sono completamente determinati, mentre **$21$** coppie sono provate impossibili.

| Passo del *Fast Tour* | $|\mathcal{H}_t|$ | Confermati (full-view) | Inferiti certi (full-view) | Ipotetici (full-view) | Impossibili (full-view) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0. Prior** | $24$ | $0$ | $0$ | $36$ | $0$ |
| **1. Solo $z_1$** | $12$ | $1$ | **$5$** | $24$ | **$6$** |
| **2. Arco su $B$ ($z_1..z_4$)** | $8$ | $4$ | $4$ | $22$ | $6$ |
| **3. Arco su $B \to C$ ($z_1..z_8$)** | **$6$** | $8$ | **$4$** *(tutto $A$ e $AC$!)* | **$6$** | **$18$** |
| **4. +2 sonde sui bit lato** | **$1$** | $10$ | **$5$** | **$0$** | **$21$** |

---

## 11. Cosa Cambia e Si Complica su $n = 4$ Oggetti

Passare da $n = 3$ a $n = 4$ ($36 \to 576$ coppie sintattiche; $21 \to 71$ celle base) introduce **tre fenomeni strutturali nuovi**:

1. **Biforcazione dell'*Order Type* (2 classi combinatorie di $\mathcal{A}_L$):** a $n = 3$ l'order type è unico (a meno del segno $\chi = \pm 1$). A $n = 4$ convivono **quadrilatero convesso** ($14$ ordini $\pi$ esterni) e **triangolo con punto interno** ($12$ ordini $\pi$ esterni). Osservare anche una sola permutazione $\pi$ in cui $D$ è primo o ultimo **esclude istantaneamente** l'ipotesi "$D \in \mathrm{int}(\triangle ABC)$".
2. **Ambiguità intrinseca a 4 punti (*Delaunay Flip*):** anche conoscendo perfettamente tutte e 4 le terne prese singolarmente, in un quadrilatero convesso $ABCD$ la partizione $\mathcal{A}_F(4)$ dipende dal **segno della somma degli angoli opposti** ($\angle A + \angle C \gtrless 180^\circ$, test del cerchio vuoto di Delaunay), che decide quale delle due coppie opposte ($\{A, C\}$ o $\{B, D\}$) possa essere la coppia dei 2 oggetti più vicini in $\kappa$.
3. **Incroci tra coppie disgiunte e crescita delle classi di $\mathcal{H}_0$:** compaiono i primi incroci tra rette e bisettrici di coppie disgiunte ($3$ in $\mathcal{A}_L$, $3$ in $\mathcal{A}_F$, $36$ misti $\ell_{ab} \cap b_{cd}$), che dipendono da rapporti metrici continui e rendono impraticabile enumerare a mano tutte le classi di $\mathcal{H}_0$ come fatto per $n = 3$.
   - *Conseguenza progettuale per la Tappa 3:* per $n \ge 4$ occorrerà rappresentare $\mathcal{H}_t$ tramite **propagazione di vincoli locali/terne (`V1–V5`) + campionamento di realizzazioni 2D compatibili (o solutore CSP/SMT su $2n - 4$ parametri)**.

---

## 12. Collegamento al Modello a Due Livelli (Piano Libero vs Stanza Reale)

Ricolleghiamo la tassonomia della Sezione 9 all'architettura a due livelli introdotta nella Sezione 1.3:

```mermaid
flowchart LR
    OBS["Storia O_0:t (osservazioni + Sweep + archi R2/R3)"] --> L1["LIVELLO 1: Puro QSR (invariante Sim+(2), vincoli V1-V5 + angolo 2*alpha)"]
    L1 -->|"Zero falsi negativi su R2 libero"| CLASS["Partizione logica: S_conf / S_cert / S_hyp / S_imp"]
    CLASS --> L2["LIVELLO 2: Vincoli fisici leggeri (d_min, r_min, r_max + eventi g_i + blocked)"]
    L2 --> GRAPH["Grafo navigabile finale: stati attivi vs improbabili vs bloccati"]
    NAV["Navigazione Lazy On-Demand (EgocentricImageController)"] -.->|"Conferma stato o segna arco blocked"| L2
    NAV -.->|"Se osserva z' inatteso: pota H_t!"| L1
```

**Perché questa separazione è indispensabile — `[B]` & `[C]`:**
1. **Livello 1 (`H_t`, puro QSR + $2\alpha$):** è **100% esatto e invariante di scala** ($\mathrm{Sim}^+(2)$) — uno stato in $\mathcal{S}_t^{\text{imp}}$ ha **zero falsi negativi**. Un fallimento fisico (`blocked(w)`) **non** cancella alcuna ipotesi da $\mathcal{H}_t$, perché la parete non invalida la geometria degli oggetti.
2. **Livello 2 (fattibilità metrica leggera + verifica *on-demand*):** applica $d_{\min}$ (impedendo il *"trucco del rimpicciolimento"* della Sezione 1.3), $[r_{\min}, r_{\max}]$, eventi di bordo del cono e soglia di Nyquist spaziale ($r_{\text{in}} \approx 0.25\text{–}0.35\text{ m}$). Nell'esempio $n = 3$, declassa automaticamente le 3 piccole celle limitate vicino ai landmark e promuove le **12 celle esterne ampie e stabili** già garantite al Passo 3.
3. **Chiusura del ciclo *lazy / on-demand*:** quando `EgocentricImageController` tenta di attraversare un muro verso uno stato in $\mathcal{S}_t^{\text{cert}} \cup \mathcal{S}_t^{\text{hyp}}$:
   - **successo ($z = v$):** lo stato migra in $\mathcal{S}_t^{\text{conf}}$ (e se era in $\mathcal{S}_t^{\text{hyp}}$, pota $\mathcal{H}_t$ al Livello 1);
   - **transizione inattesa ($z = v' \neq v$):** aggiunge un nuovo fatto geometrico a $\mathcal{O}_{0:t}^{(1)}$ e pota $\mathcal{H}_t$ al Livello 1;
   - **collisione/stallo su parete (`blocked`):** marca solo l'arco/stato in $\mathcal{S}_t^{\text{blk}}$ al Livello 2, senza corrompere $\mathcal{H}_t$.

---

---

---

# Parte III — Formalizzazione dell'Active Information-Seeking Exploration (Tappa 3)

## 13. Intuizione Pratica e Fondamenti nella Letteratura Scientifica

### 13.1 Intuizione ad alto livello ("*Indovina Chi?* con le gambe")

Una volta che il motore di inferenza della Parte II ha potato le mappe incompatibili da $\mathcal{H}_0$ e classificato gli stati non ancora visitati in *Inferiti certi* ($\mathcal{S}_t^{\text{cert}}$), *Ipotetici* ($\mathcal{S}_t^{\text{hyp}}$) e *Impossibili* ($\mathcal{S}_t^{\text{imp}}$), la domanda operativa diventa: **se restano più mappe plausibili in $\mathcal{H}_t$, dove conviene mandare fisicamente il robot?**

L'analogia migliore è il gioco dell'***Indovina Chi?***, con l'aggiunta di un **costo di viaggio**:
- Un esploratore alla cieca (`EgocentricFrontierExplorer`) fa domande del tipo *"È Marco? È Luca? È Giulia?"*, eliminando al più **1** candidato alla volta ($O(|\mathcal{S}|)$ visite).
- Un esploratore informativo cerca invece le domande che **spaccano a metà** le ipotesi rimaste (*"Ha gli occhiali?"* $\implies O(\log_2 |\mathcal{H}_0|)$ sonde nel caso ideale).
- In robotica, però, fare una domanda richiede di **camminare fino al muro relazionale** che testa quell'ambiguità: se due sonde valgono entrambe $1.0\text{ bit}$, ma una dista costo `3` e l'altra costo `24`, conviene eseguire subito la più vicina.

Le **tre intuizioni portanti** dell'intera Parte III sono quindi:
1. **Esplorare ipotesi, non celle:** la metrica guida è la riduzione dell'incertezza sull'insieme $\mathcal{H}_t$ (pesata per il costo topologico di raggiungimento), non la visita indiscriminata di ogni frontiera locale.
2. **Mantenere un "comitato di bozze" astratte per $n \ge 4$:** invece di elencare tutte le classi combinatorie (impraticabile oltre $n = 3$), manteniamo $M$ *forme* 2D realizzabili in $\mathcal{C}_n = \mathbb{R}^{2n-4}$ senza scala né coordinate globali. Se tutte concordano su uno stato, esso è inferito certo; se si dividono, il muro corrispondente è un'ottima sonda.
3. **Separare l'ignoranza risolvibile dal rumore del sensore (BALD):** in percezione reale (VLM/YOLOE), occorre distinguere l'*incertezza epistemica* (le bozze sulla stanza litigano tra loro $\implies$ vale la pena sondare) dall'*incertezza aleatoria* (la camera tira comunque a indovinare vicino a un muro $\implies$ andarci è tempo perso).

### 13.2 Collegamento ai quattro filoni scientifici — `[A]` & `[B]`

**`[A — Letteratura consolidata]`** — La formulazione dell'esplorazione informativa poggia su quattro filoni peer-reviewed:
1. **Active Learning, *Version Space Reduction* e *Query-by-Committee* (QBC)** *(Mitchell, 1982; Seung, Opper & Sompolinsky, 1992; Nowak, 2011; Settles, 2012)*: nella *Generalized Binary Search* (GBS) una sonda bilanciata raggiunge convergenza $O(\log_2 |\mathcal{H}_0|)$; nel QBC si interroga il punto di massimo disaccordo tra i membri di un comitato di ipotesi consistenti con i dati.
2. **Bayesian Experimental Design e Submodularità Adattiva** *(Lindley, 1956; Chaloner & Verdinelli, 1995; Golovin & Krause, 2011)*: Lindley formalizza il valore informativo di un esperimento come mutua informazione $I(H; Z_e \mid \mathcal{O}_{0:t})$. Golovin & Krause dimostrano che la riduzione attesa del *Version Space* è **adattivamente submodulare**, conferendo alla politica *greedy* `Guadagno / Costo` una garanzia di approssimazione entro un fattore logaritmico $O(\ln |\mathcal{H}_0|)$ rispetto alla politica ottima multi-step.
3. **Information-Gain Exploration e Active SLAM** *(Bourgault et al., 2002; Stachniss, Grisetti & Burgard, 2005; Thrun, Burgard & Fox, 2005; Placed et al., 2023)*: la robotica esplorativa seleziona frontiere bilanciando riduzione dell'entropia e costo di percorso. **`[B]`** *Differenza chiave:* invece di ridurre l'incertezza di una griglia metrica o della covarianza delle pose, qui riduciamo l'incertezza sulle **ipotesi qualitative globali $\mathcal{H}_t$** (order type, angoli acuti/ottusi, ordini di lunghezza, flip di Delaunay) senza mappa metrica globale.
4. **Belief Space Planning e POMDP** *(Kaelbling, Littman & Cassandra, 1998)*: con sensori rumorosi il problema è un POMDP sullo spazio dei belief $b_t(h) = P(h \mid \mathcal{O}_{0:t})$, approssimato in modo trattabile da ottimizzazione *myopic* (1 passo) su percorsi di sonde nel grafo semantico.

---

## 14. Definizione Formale della Sonda e della Funzione di Utilità $U(e)$

### 14.1 Sonda candidata e mappa d'esito — `[B — Adattamento Semantic States]`

Poiché il robot è *metric-free*, una sonda non è un waypoint $(x, y)$, bensì una **coppia (stato sorgente raggiungibile, muro relazionale da attraversare)**:
$$e = (u_{\text{src}},\, w), \qquad u_{\text{src}} \in \mathcal{S}_t^{\text{conf}} \cup \mathcal{S}_t^{\text{cert}}, \qquad w \in \{h_{ab}^L, h_{ab}^F\}$$
tale che `EgocentricImageController` (`compute_wall_push`) possa tentare di spingere il robot oltre $w$ partendo da $u_{\text{src}}$ usando **solo l'immagine corrente**, e tale che l'esito atteso dipenda dall'ipotesi $h \in \mathcal{H}_t$.

Nel caso deterministico, ogni sonda $e$ induce una **mappa d'esito** $\Phi_e : \mathcal{H}_t \to \mathcal{Z}_e$:
$$\Phi_e(h) = \begin{cases} v & \text{se } (u_{\text{src}} \xrightarrow{w} v) \in E_{LF}(h) \quad (\text{la cella ipotetica } v \text{ esiste dietro } w), \\ \mathrm{intercept}(w') & \text{se in } h \text{ il muro } w \text{ non confina con } u_{\text{src}} \text{ e prima si incontra } w'. \end{cases}$$
Entrambi gli esiti sono informativi: trovare $v$ elimina le ipotesi in cui $v$ non esiste; intercettare $w'$ (senza collisioni fisiche `blocked`) elimina le ipotesi in cui $u_{\text{src}}$ confinava direttamente con $v$.

### 14.2 Funzione di utilità $U(e)$, guadagno informativo e costo — `[A]`, `[B]`, `[C]`

Definiamo l'utilità di una sonda candidata $e = (u_{\text{src}}, w)$ dallo stato corrente $u_{\text{cur}}$ come:
$$U(e) = w_{\text{L2}}(e) \cdot \frac{\mathrm{IG}(\mathcal{H}_t;\; Z_e)}{\mathrm{Cost}(u_{\text{cur}} \to e)}.$$

1. **Numeratore — Guadagno Informativo Atteso (caso esatto):**  
   Data una distribuzione $p_t(h)$ su $\mathcal{H}_t$ (uniforme $1/|\mathcal{H}_t|$ nel caso deterministico), $e$ partiziona $\mathcal{H}_t$ in $\mathcal{H}_t(z) = \{h \in \mathcal{H}_t : \Phi_e(h) = z\}$ con probabilità predittiva $P(Z_e = z) = \sum_{h \in \mathcal{H}_t(z)} p_t(h)$. La **Mutua Informazione di Shannon** *(Lindley, 1956)* è:
   $$\mathrm{IG}(\mathcal{H}_t;\; Z_e) = \mathbb{H}(\mathcal{H}_t) - \sum_{z \in \mathcal{Z}_e} P(Z_e = z)\,\mathbb{H}(\mathcal{H}_t \mid Z_e = z).$$
   Nel caso deterministico $\mathbb{H}(Z_e \mid H) = 0$, quindi coincide con l'entropia dell'esito:
   $$\mathrm{IG}_{\text{esatto}}(\mathcal{H}_t;\; Z_e) = \mathbb{H}(Z_e) = -\sum_{z \in \mathcal{Z}_e} P(Z_e = z)\log_2 P(Z_e = z) \quad [\text{bit}].$$
   *Alternative correlate:*
   - **Expected Version Space Shrinkage** *(Golovin & Krause, 2011)*: $\Delta|\mathcal{H}_t|(e) = |\mathcal{H}_t| - \sum_z \frac{|\mathcal{H}_t(z)|^2}{|\mathcal{H}_t|}$ (adattivamente submodulare; per sonde binarie con probabilità $q_e$, condivide lo stesso massimo $q_e = 0.5$ di $\mathbb{H}(Z_e)$ e di *Uncertainty Sampling* $1 - |2q_e - 1|$).
   - **Expected Model Change navigazionale** **`[C — Estensione Tesi]`**: pesare ogni coppia di ipotesi in disaccordo $(h_1, h_2)$ con il numero di **stati/archi stabili sopra soglia di Nyquist** su cui divergono, evitando sonde su ambiguità confinate a micro-celle non navigabili.

2. **Denominatore — Costo topologico / temporale su grafo — `[B]`:**  
   Coerentemente con i pesi di Dijkstra in [`01_framework_and_algorithms.md`](01_framework_and_algorithms.md#L84) (`1` per arco `R1`, `3` per arco `R2`/`R3`), calcolato sul sottografo navigabile $\mathcal{S}_t^{\text{conf}} \cup \mathcal{S}_t^{\text{cert}}$ (escluso $\mathcal{S}_t^{\text{blk}}$):
   $$\mathrm{Cost}(u_{\text{cur}} \to e) = c_{\text{Dijkstra}}(u_{\text{cur}} \to u_{\text{src}}) + c_{\text{probe}}(w) + \rho_{\text{cert}}\, N_{\text{cert}} + \rho_{\text{fail}}\, N_{\text{fail}}(e)$$
   con $c_{\text{probe}}(w) = 3$, penalità lieve $\rho_{\text{cert}} > 0$ per archi inferiti non ancora confermati lungo il tragitto, e $\rho_{\text{fail}} N_{\text{fail}}(e)$ per eventuali fallimenti/oscillazioni precedenti.

3. **Modulazione di Livello 2 e regola di arresto — `[B]` / `[C]`:**  
   $$w_{\text{L2}}(e) = \begin{cases} 0 & \text{se } e \in \mathcal{S}_t^{\text{blk}} \text{ (parete/ostacolo fisico)}, \\ P_{\text{L2}}\!\Big(r_{\text{in}}(v) \ge r_{\text{Nyquist}} \;\land\; \text{in-range}(r_{\min}, r_{\max} \mid d_{\min})\Big) & \text{altrimenti.} \end{cases}$$
   Il ciclo di *Active Probes* termina (passando alla navigazione *lazy / on-demand*) quando:
   $$\max_{e} U(e) < \tau_{\text{stop}} \quad \lor \quad \mathbb{H}(\mathcal{H}_t) < \varepsilon_H \quad \lor \quad t \ge T_{\text{budget}}.$$

### 14.3 Verifica numerica esatta sull'esempio $n = 3$ (dal Passo 3 della Sezione 10)

Al **Passo 3** della Sezione 10, il robot si trova nel settore vertice $C$: **$u_{\text{cur}} = z_8 = \big((B,C,A), (C,A,B)\big)$**. Restano $|\mathcal{H}_8| = \mathbf{6}$ ipotesi acutangole ($\mathbb{H}(\mathcal{H}_8) = \log_2 6 \approx \mathbf{2.585\text{ bit}}$) e **3 sonde candidate** corrispondenti ai 3 bit di lunghezza dei lati (Teorema 2.3):

| Sonda $e$ | Bit testato | Cella ipotetica target $v$ | Split di $\mathcal{H}_8$ | $\mathrm{IG}(e)$ [bit] | Percorso da $u_{\text{cur}} = z_8$ | $\mathrm{Cost}$ | $U(e) = \mathrm{IG}/\mathrm{Cost}$ |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **$e_1$** | $AC < BC$ | $\big(\text{lato }BC, (C,A,B)\big)$ | $3\text{ vs }3$ | **$1.000$** | $z_8 \xrightarrow{h_{AC}^L} v$ *(1 solo muro)* | **`3`** | **`0.333` (Scelta)** |
| **$e_2$** | $AB < BC$ | $\big(\text{lato }BC, (B,A,C)\big)$ | $3\text{ vs }3$ | $1.000$ | $z_8 \to z_7 \to z_6 \to z_5 \xrightarrow{h_{AC}^F} v$ | `12` | `0.083` |
| **$e_3$** | $AC < AB$ | $\big(\text{lato }AB, (A,C,B)\big)$ | $3\text{ vs }3$ | $1.000$ | via lato $AC$ inferito ($4$ traslazioni) | `12` $+\,3\rho_{\text{cert}}$ | `< 0.083` |

1. Eseguendo **$e_1$** (costo `3`) si conferma $AC < BC$: restano $|\mathcal{H}_9| = \mathbf{3}$ ipotesi ($\mathbb{H} = \log_2 3 \approx 1.585\text{ bit}$, $\Delta\mathbb{H} = -1.000\text{ bit}$).
2. Le due sonde residue $e_2$ ($AB < BC$) ed $e_3$ ($AC < AB$) dividono entrambe $\mathcal{H}_9$ in $2\text{ vs }1$ ($\mathrm{IG} \approx 0.918\text{ bit}$): vince **$e_2$** perché più vicina lungo il lato $BC$ già confermato (costo `9`). Se $BC < AB$ (prob. $1/3$) chiude a $|\mathcal{H}| = 1$; se $AB < BC$ (prob. $2/3$) resta $1.000\text{ bit}$ chiuso da $e_3$.
3. **Conservazione dell'informazione:** $1.000 + 0.918 + \frac{2}{3}\cdot 1.000 = \mathbf{2.585\text{ bit}} \equiv \log_2 6$.

---

## 15. Complessità Computazionale e Scalabilità per $n \ge 4$

Per $n = 3$ l'enumerazione esatta delle $24$ classi gira in $< 1\text{ ms}$. Per $n \ge 4$, invece, le classi combinatorie etichettate esplodono e decidere la realizzabilità esatta in $\mathbb{R}^{2n-4}$ è nel caso peggiore $\exists\mathbb{R}$-completo *(Mnëv, 1988)*; anche un solutore SMT non lineare (`QF_NRA`, es. *Z3* — *de Moura & Bjørner, 2008*) diventa doppiamente esponenziale per $n \ge 6$.

**`[C — Progetto originale Tesi]` — Architettura a Due Motori Accoppiati:** sfruttando il fatto che lo spazio continuo delle forme $\mathcal{C}_n = (\mathbb{R}^2)^n_{\text{gen}} / \mathrm{Sim}^+(2)$ ha dimensione reale bassa ($2n - 4$: `4D` per $n=4$, `6D` per $n=5$, `8D` per $n=6$), combiniamo due motori complementari:

```mermaid
flowchart TD
    OBS["Storia O_0:t + Sweep"] --> M1["MOTORE A: Propagazione Vincoli QCN (V1-V5)\nComplessita': O(n^4), < 5 ms\nSu terne (n choose 3) e quadruple (n choose 4)"]
    M1 -->|"Pota stati/order-type impossibili\n(zero falsi negativi!)"| M2["MOTORE B: Comitato di M Particelle in C_n = R^(2n-4)\n(Sequential Monte Carlo / Query-by-Committee)\nForme 2D astratte con p1=(0,0), p2=(1,0)"]
    M2 -->|"100% realizzabile in R2 per costruzione\n+ calcolo diretto r_in (Nyquist) e range L2"| EIG["Calcolo EIG / BALD sulle sonde candidate\nComplessita': O(M * |E_cand|)"]
    EIG --> NEXT["Sonda ottima e* = argmax U(e)"]
```

| Strategia | Cosa rappresenta | Complessità per update | Garanzie e ruolo |
| :--- | :--- | :--- | :--- |
| **1. Enumerazione esatta** | Tutte le $24$ classi di $\mathcal{H}_0^{(3)}$ | $O(1)$ ($< 1\text{ ms}$) | Esatta per $n = 3$ (*ground-truth* per validare il Motore B). |
| **2. Propagazione QCN (`V1–V5`)** | Vincoli su $\binom{n}{3}$ terne e $\binom{n}{4}$ quadruple *(Mackworth, 1977)* | $O(n^4)$ ($< 5\text{ ms}$ fino a $n=10$) | Filtro ultrarapido **senza falsi negativi** al Livello 1; guida il campionamento del Motore B. |
| **3. Comitato SMC / QBC in $\mathcal{C}_n$** | $M$ forme astratte $P^{(1)}, \dots, P^{(M)}$ con $p_1=(0,0), p_2=(1,0)$ *(Doucet et al., 2001; Seung et al., 1992)* | $O(M \cdot n^2)$ update; $O(M \cdot |\mathcal{E}_{\text{cand}}|)$ EIG ($< 20\text{ ms}$ per $M=200\text{–}1000$) | Realizzabile in $\mathbb{R}^2$ per costruzione per $n = 4..8$; calcola $w_{\text{L2}}(e)$ e supporta nativamente il rumore VLM. |

> **Integrità *metric-free*:** le particelle $P^{(m)} \in \mathcal{C}_n$ non sono centroidi metrici nel frame mondo né vengono mai lette da `EgocentricImageController`. Sono unicamente un comitato interno di forme astratte (invarianti sotto $\mathrm{Sim}^+(2)$) per valutare il disaccordo tra ipotesi e scegliere la prossima sonda.

---

## 16. Estensione Non Deterministica (Rumore VLM / YOLOE): Belief Bayesiano e BALD

### 16.1 Perché il *Version Space* rigido fallisce con rumore reale
Nel *Version Space* deterministico un singolo fotogramma errato (es. un flip di `in_front_of` vicino a una bisettrice) elimina la vera ipotesi $h^*$ e lascia $\mathcal{H}_t = \emptyset$. Occorre quindi un **filtro bayesiano morbido** $b_t(h) = P(h \mid \mathcal{O}_{0:t})$ in cui ogni osservazione aggiorna la probabilità senza uccidere irreversibilmente un'ipotesi.

### 16.2 Verosimiglianza asimmetrica e tassonomia probabilistica — `[B]` / `[C]`
Aggiornamento ricorsivo (o sulle $M$ particelle pesate $w_t^{(m)} = b_t(P^{(m)})$ con resampling periodico; *Doucet et al., 2001*):
$$b_t(h) = \frac{1}{\eta_t}\, b_{t-1}(h)\; P\big(z_t, e_t \mid h,\, \mathcal{O}_{0:t-1}\big).$$
In percezione reale (`YOLOE`/VLM), `left_of` e `in_front_of` hanno **affidabilità fortemente asimmetrica**:
- **`left_of` ($\sigma_{ab}$):** coordinata orizzontale in immagine ($\Delta_L \approx 0.03\text{–}0.08\text{ m}$) $\implies \epsilon_L \approx 0.01\text{–}0.03$;
- **`in_front_of` ($\tau_{ab}$):** profondità monoculare / VLM ($\Delta_F \approx 0.20\text{–}0.35\text{ m}$) $\implies \epsilon_F \approx 0.08\text{–}0.20 \gg \epsilon_L$.

Con $K_t = \binom{|\mathcal{V}_t|}{2}$ coppie co-visibili e conteggi di disaccordo $d_L, d_F$ rispetto alla cella $\omega \in V_{LF}(h)$:
$$P(z_t \mid h) = \max_{\omega \in V_{LF}(h)} \Big[\, (1-\epsilon_L)^{K_t - d_L}\epsilon_L^{d_L} \;\cdot\; (1-\epsilon_F)^{K_t - d_F}\epsilon_F^{d_F} \,\Big]$$
*(nella variante continua su particelle $P^{(m)}$, è possibile modulare $\epsilon_F(q, a, b) = \frac{1}{2}\exp(-|h_{ab}^F(q)|/\Delta_F)$ così che i flip sulla bisettrice penalizzino poco mentre le inversioni nette lontano dai muri penalizzino molto)*.

La probabilità marginale di esistenza di uno stato $z$ diventa $p_t(z) = \sum_h b_t(h)\,\mathbb{I}[z \in \mathcal{S}_1(h)] \in [0, 1]$, con soglia $\delta \in (0, 0.1)$:
- **$p_t(z) \ge 1 - \delta$** $\implies$ inferito con alta certezza ($\mathcal{S}_t^{\text{cert}}$);
- **$\delta < p_t(z) < 1 - \delta$** $\implies$ ipotetico / ambiguo ($\mathcal{S}_t^{\text{hyp}}$);
- **$p_t(z) \le \delta$** $\implies$ impossibile / improbabile ($\mathcal{S}_t^{\text{imp}}$).

### 16.3 Guadagno informativo con rumore: criterio BALD — `[A]` & `[B]`
Massimizzare la sola entropia $\mathbb{H}(Z_e)$ sotto rumore VLM attirerebbe il robot verso i muri più rumorosi (*incertezza aleatoria*). Il criterio **BALD (*Bayesian Active Learning by Disagreement*)** *(Lindley, 1956; Houlsby et al., 2011)* risolve il problema sottraendo il rumore atteso del sensore:
$$\mathrm{EIG}_{\text{BALD}}(e) = I(H;\, Z_e \mid \mathcal{O}_{0:t}) = \underbrace{\mathbb{H}\!\left(\sum_{h} b_t(h)\, P(Z_e \mid h)\right)}_{\text{Incertezza totale predittiva } \mathbb{H}(Z_e)} \;-\; \underbrace{\sum_{h} b_t(h)\, \mathbb{H}\big(P(Z_e \mid h)\big)}_{\text{Rumore aleatorio del sensore } \mathbb{E}_{b_t}[\mathbb{H}(Z_e \mid H)]}.$$
- Muro puramente rumoroso (tutte le ipotesi danno $50/50$): $\mathrm{EIG}_{\text{BALD}} \approx 0$ *(ignorato)*.
- Vero disaccordo epistemico (metà ipotesi predicono nettamente $v_1$, metà $v_2$): $\mathrm{EIG}_{\text{BALD}} \approx 0.9\text{ bit}$ *(prioritario)*.
- Per $\epsilon_L, \epsilon_F \to 0$, BALD collassa esattamente a $\mathbb{H}(Z_e)$.

---

## 17. Limiti Reali e Punti Critici Operativi (Caso Deterministico e Bayesiano)

Per onestà scientifica in vista della validazione sperimentale, elenchiamo i **6 limiti concreti** del modello probabilistico e le relative mitigazioni:

1. **Errori VLM correlati (*Bayesian overconfidence*):** il modello assume errori indipendenti, ma un VLM reale può sbagliare sistematicamente (es. giudicando sempre una sedia grande davanti a una tazza piccola per 30 frame di fila). Aggiornare Bayes a ogni tick schiaccerebbe a $0$ l'ipotesi vera.  
   *Mitigazioni:* aggiornare $b_t(h)$ **solo per eventi/cluster consolidati** dopo `SemanticTemporalFilter` (mai frame-by-frame) + temperamento / *floor* sul rumore; a livello percettivo (`v3.2`), ridurre alla radice gli errori correlati di profondità monoculare tramite **parallasse da movimento / stereo temporale** (cfr. [`02_perception_and_vlm_strategy.md`](02_perception_and_vlm_strategy.md), Sezione 5).
2. **Degenerazione delle particelle (*Particle Deprivation*) per $n \ge 5$:** in $6\text{D}\text{–}8\text{D}$, $M = 500$ particelle possono collassare rapidamente su 2–3 ipotesi facendo apparire falsamente $\mathrm{EIG} \approx 0$.  
   *Mitigazione:* monitorare l'*Effective Sample Size* $N_{\text{eff}} = 1 / \sum_m (w_t^{(m)})^2$ ed eseguire resampling + perturbazione MCMC/jittering in $\mathcal{C}_n$ guidato da `V1–V5`.
3. **Ambiguità tra "cella inesistente" e "controllore che l'ha mancata":** se spingendo su $w$ `EgocentricImageController` entra in $v'$ invece di una cella sottile $v$, può essere colpa della geometria oppure del rumore di controllo.  
   *Mitigazione:* verosimiglianza fortemente asimmetrica (una *mancata osservazione* pesa molto meno di una *osservazione positiva confermata*).
4. **Sensibilità alla calibrazione di $\epsilon_L, \epsilon_F$ in BALD:** sottostimare $\epsilon_F$ fa sprecare sonde su muri rumorosi; sovrastimarlo rende il robot troppo passivo.
5. **Miopia della politica greedy (1 passo):** sotto costi reali di viaggio e pareti, il greedy puro può oscillare avanti/indietro nella stanza (mitigabile con un mini-pianificatore TSP sulle prime 3–4 sonde informative).
6. **Perceptual aliasing (rottura di `E3`):** pareti o $r_{\max}$ possono disconnettere una stessa firma qualitativa in due regioni distinte; a valle della pipeline resta quindi indispensabile il disaccoppiamento `NodeID`/`View` gestito da `TopologicalBayesFilter`.

---

---

# Parte IV — Dal Modello all'Algoritmo e Piano di Validazione (Tappa 4)

Questa parte finale traduce l'intera impalcatura teorica delle Parti I–III in un **algoritmo modulare su carta** direttamente innestabile sull'architettura esagonale `src/v3/` (senza centroidi persistenti nel controllo runtime), in un meccanismo esplicito di integrazione con la **salienza stratificata** e il **minimal navigable backbone**, e in un **protocollo sperimentale falsificabile**.

---

## 18. Architettura Modulare e Pseudocodice Completo (`src/v3/` Compatible) — `[B]` & `[C]`

### 18.1 Inserimento nell'architettura esagonale di `src/v3/`

Il flusso dati rispetta rigorosamente la separazione dei protocolli (*Ports & Adapters*) di `src/v3/`:

```text
QualitativeSensor (YOLOE/VLM/Oracle)
        |
        v  (osservazioni grezze z_k)
SemanticTemporalFilter + IntraFrameQSRSanitizer   [layer1_cv / v3.1]
        |
        v  (eventi consolidati O_0:t + archi R1/R2/R3)
QSRInferenceEngine  [NUOVO modulo concettuale metric-free]
   |-- SweepLifting (cluster R1 -> firme parziali omega_r)
   |-- Engine A: Propagazione QCN V1-V5 (O(n^4))
   |-- Engine B: Comitato SMC in C_n = R^(2n-4) (pesi asimmetrici eps_L << eps_F)
   |-- Filtro Livello 2: w_L2(e) (Nyquist r_in, d_min, r_min, r_max, blocked)
        |
        v  (nodi e archi annotati: {conf, cert, hyp, imp, blk})
StateGraph (NodeID disaccoppiato da View per E3/aliasing)
        |
        +---> ActiveQSRProbeExplorer  (esplorazione: argmax U(e) con BALD/Cost)
        +---> LazyOnDemandPlanner     (navigazione: Dijkstra su conf U cert)
                    |
                    v  (sola azione simbolica: centro / attraversa muro w)
EgocentricImageController / CLFCBFCellController  [ZERO centroidi persistenti!]
```

**Garanzia di isolamento *metric-free*:** le particelle $P^{(m)} \in \mathcal{C}_n$ vivono esclusivamente dentro `QSRInferenceEngine` come forme astratte invarianti sotto $\mathrm{Sim}^+(2)$ ($p_1 = (0,0)$, $p_2 = (1,0)$). Né `StateGraph`, né il planner, né `EgocentricImageController` leggono mai coordinate cartesiane persistenti dei landmark.

### 18.2 Pseudocodice modulare (4 procedure)

```text
# ==============================================================================
# PROCEDURA 1: FastInitialTour (giro rapido iniziale + Sweep a 360 gradi)
# ==============================================================================
procedure FastInitialTour(sensor, ctrl, graph, budget_tour):
    O_hist <- []
    u_cur  <- ctrl.observe_initial_state(sensor)
    graph.add_confirmed_node(u_cur)
    C_cur  <- SweepLifting_start_cluster(u_cur)

    # Esegue uno Sweep 360° iniziale per catturare l'intera fibra S^1 (archi R1)
    O_hist.append(ctrl.sweep_360(sensor, graph))

    steps <- 0
    while steps < budget_tour:
        # Sceglie un muro relazionale/visibilita' non ancora attraversato lungo
        # il perimetro esterno (privilegia full-view o archi con |V| >= 2)
        w <- choose_perimeter_wall(u_cur, graph)
        if w is None:
            break

        outcome <- ctrl.attempt_cross_wall(u_cur, w, sensor)
        steps   <- steps + outcome.steps

        if outcome.status == "BLOCKED":
            graph.mark_level2_blocked(u_cur, w)
            O_hist.append(event="blocked", src=u_cur, wall=w)
            continue

        z_next <- outcome.observation   # consolidata da SemanticTemporalFilter
        graph.add_confirmed_transition(u_cur, w, z_next, outcome.kind)
        O_hist.append(event=outcome.kind, src=u_cur, wall=w, dst=z_next)
        u_cur  <- z_next

        # Ogni nuovo cluster relazionale riceve uno Sweep 360° rapido
        if outcome.kind in {"R2", "R3"}:
            O_hist.append(ctrl.sweep_360(sensor, graph))

    return O_hist, u_cur


# ==============================================================================
# PROCEDURA 2: UpdateQSRBeliefAndClassify (QCN V1-V5 + SMC + 5 classi)
# ==============================================================================
procedure UpdateQSRBeliefAndClassify(O_hist, graph, qcn, committee,
                                     cone_params, d_min, r_nyquist, delta=0.05):
    # 1. Sweep Lifting: raggruppa stati collegati da soli archi R1
    clusters, adj_edges <- SweepLifting(O_hist)

    # 2. Motore A (Livello 1, O(n^4)): propagazione vincoli V1-V5 su terne/quadruple
    #    Ignora esplicitamente eventi "blocked(w)" (appartengono al Livello 2!)
    qcn.propagate_constraints(clusters, adj_edges, cone_params.alpha)

    # 3. Motore B (Livello 1, Comitato SMC in C_n = R^(2n-4))
    #    Ogni particella P^(m) ha p1=(0,0), p2=(1,0) ed e' realizzabile in R^2
    for m in 1 .. committee.M:
        P_m <- committee.particles[m]
        if not qcn.is_compatible(P_m):
            committee.weights[m] <- 0.0
            continue
        # Verosimiglianza asimmetrica (eps_L << eps_F) valutata solo su eventi
        # consolidati (mai tick-by-tick, per ridurre overconfidence correlata)
        ll <- log_likelihood_clusters_and_edges(P_m, clusters, adj_edges,
                                                eps_L=0.02, eps_F=0.12,
                                                alpha=cone_params.alpha)
        committee.weights[m] <- committee.weights[m] * exp(ll)

    normalize(committee.weights)

    # Prevenzione degenerazione delle particelle (particle deprivation)
    N_eff <- 1.0 / sum(w^2 for w in committee.weights)
    if N_eff < 0.35 * committee.M:
        committee.systematic_resample()
        committee.mcmc_jitter_in_shape_space(qcn, clusters, adj_edges)

    # 4. Marginale di esistenza p_t(z) e filtro fisico Livello 2
    for each candidate state z in qcn.remaining_candidates():
        if z in graph.confirmed_states:
            graph.set_class(z, "CONF")
            continue
        p_z <- sum(w_m for (P_m, w_m) in committee if z in states_L1(P_m, alpha))
        if p_z <= delta:
            graph.set_class(z, "IMP")
        else:
            # Stima di fattibilita' fisica Livello 2 (Nyquist + d_min + range)
            w_L2 <- estimate_level2_feasibility(z, committee, cone_params,
                                                d_min, r_nyquist)
            if graph.is_physically_blocked(z) or w_L2 == 0:
                graph.set_class(z, "BLK")
            elif p_z >= 1.0 - delta:
                graph.set_class(z, "CERT", p_exist=p_z, w_L2=w_L2)
            else:
                graph.set_class(z, "HYP",  p_exist=p_z, w_L2=w_L2)

    # Stessa classificazione applicata agli archi candidati (u --w--> v)
    graph.classify_candidate_edges(committee, delta, cone_params, d_min, r_nyquist)
    return committee.entropy(), graph


# ==============================================================================
# PROCEDURA 3: ActiveProbeLoop (selezione e* = argmax U(e) con BALD / Cost)
# ==============================================================================
procedure ActiveProbeLoop(u_cur, O_hist, graph, committee, ctrl,
                          tau_stop, eps_H, budget_probe):
    used <- 0
    while used < budget_probe and committee.entropy() >= eps_H:
        # Sonde candidate: coppie (u_src, w) da stati raggiungibili verso HYP
        E_cand <- [(u_src, w) for u_src in graph.states_in({"CONF", "CERT"})
                              for w in relational_walls_adjacent_to_HYP(u_src, graph)]
        if E_cand is empty:
            break

        best_e <- None;  best_U <- -inf
        for e = (u_src, w) in E_cand:
            # Costo Dijkstra (1 rot / 3 trans) su CONF U CERT \ BLK
            cost_path <- dijkstra_cost(graph, u_cur, u_src,
                                       allowed={"CONF", "CERT"},
                                       pen_cert=rho_cert, pen_fail=rho_fail)
            if cost_path == inf:
                continue
            cost_e <- cost_path + 3.0 + rho_fail * graph.fail_count(e)
            w_L2   <- graph.level2_weight(e)
            if w_L2 <= 0:
                continue

            # Guadagno informativo epistemico (BALD: sottrae il rumore sensore)
            # Nel caso esatto (eps_L = eps_F = 0) collassa esattamente a H(Z_e)
            ig_e <- compute_EIG_BALD(committee, e, eps_L, eps_F)
            U_e  <- w_L2 * (ig_e / cost_e)

            if U_e > best_U:
                best_U <- U_e;  best_e <- e

        if best_e is None or best_U < tau_stop:
            break   # passa alla navigazione lazy on-demand

        # Raggiunge u_src (verifica lazy eventuali archi CERT lungo il cammino)
        (u_src, w) <- best_e
        nav_res <- LazyOnDemandNavigate(u_cur, {u_src}, O_hist, graph,
                                        ctrl, committee, qcn)
        u_cur   <- nav_res.final_state
        used    <- used + nav_res.steps
        if nav_res.final_state != u_src:
            continue

        # Esegue la sonda: spinge solo con l'immagine corrente (zero centroidi!)
        res   <- ctrl.attempt_cross_wall(u_src, w, sensor)
        used  <- used + res.steps

        if res.status == "BLOCKED":
            # Muro fisico/ostacolo: aggiorna SOLO Livello 2 (non pota H_t!)
            graph.mark_level2_blocked(u_src, w)
            O_hist.append(event="blocked", src=u_src, wall=w)
        else:
            # Successo su v oppure intercettazione w' -> v': aggiorna Livello 1
            z_obs <- res.observation
            graph.add_confirmed_transition(u_src, w, z_obs, res.kind)
            O_hist.append(event=res.kind, src=u_src, wall=w, dst=z_obs)
            u_cur <- z_obs
            UpdateQSRBeliefAndClassify(O_hist, graph, qcn, committee,
                                       cone_params, d_min, r_nyquist)

    return u_cur, graph


# ==============================================================================
# PROCEDURA 4: LazyOnDemandNavigate (verifica on-demand in navigazione)
# ==============================================================================
procedure LazyOnDemandNavigate(u_cur, goal_set, O_hist, graph,
                               ctrl, committee, qcn, max_replans=10):
    total_steps <- 0
    for attempt in 1 .. max_replans:
        if u_cur in goal_set:
            return Result(status="SUCCESS", final_state=u_cur, steps=total_steps)

        # Pianifica su CONF U CERT (esclude IMP e BLK), lieve penalita' su CERT
        path <- dijkstra_path(graph, u_cur, goal_set,
                              allowed={"CONF", "CERT"},
                              pen_cert=rho_cert, pen_fail=rho_fail)
        if path is empty:
            return Result(status="UNREACHABLE", final_state=u_cur, steps=total_steps)

        for edge (u -> v via w, kind) in path:
            res         <- ctrl.attempt_cross_wall(u, w, sensor)
            total_steps <- total_steps + res.steps

            if res.status == "BLOCKED":
                graph.mark_level2_blocked(u, w)
                O_hist.append(event="blocked", src=u, wall=w)
                break  # ripianifica su alternativa evitando l'arco bloccato

            z_obs <- res.observation
            graph.add_confirmed_transition(u, w, z_obs, res.kind)
            O_hist.append(event=res.kind, src=u, wall=w, dst=z_obs)
            u_cur <- z_obs

            if z_obs == v:
                # Arco/stato inferito confermato gratis on-demand!
                graph.set_class(v, "CONF")
            else:
                # Transizione inattesa: aggiorna credenza Livello 1 e ripianifica
                UpdateQSRBeliefAndClassify(O_hist, graph, qcn, committee,
                                           cone_params, d_min, r_nyquist)
                break

    return Result(status="MAX_REPLANS", final_state=u_cur, steps=total_steps)
```

---

## 19. Integrazione con Salienza Stratificata e *Minimal Navigable Backbone* — `[A]` & `[C]`

### 19.1 Salienza dinamica stratificata (nessun taglio rigido `Top-K`) — `[C]`

Come stabilito in [`06_qsr_inference_navigability_and_active_exploration.md`](06_qsr_inference_navigability_and_active_exploration.md#L25-L35), un taglio rigido `Top-K` cancella la consapevolezza di presenza. L'integrazione naturale con `QSRInferenceEngine` consiste nell'applicare i vincoli QSR **solo ai livelli relazionali attivi**:

| Livello | Oggetti coinvolti | Relazioni tracciate | Ruolo nell'inferenza QSR |
| :--- | :--- | :--- | :--- |
| **Livello 0 (Presenza)** | **Tutti** i landmark nel FOV | Nessuna (solo $\mathcal{V}(x)$) | Sempre attivo: nessuna informazione di presenza va persa; partecipa a *Sweep Lifting* (`R1`). |
| **Livello 1 (`left_of`)** | Landmark di salienza medio-alta ($k_L$) | $\sigma_{ab}$ (molto stabile in immagine) | Alimenta `V3` (chirotopo/order type) e le sonde `R2`; esclude oggetti di sfondo trascurabili. |
| **Livello 2 (`in_front_of`)** | Solo landmark primari/vicini con separazione non marginale ($k_F \le k_L$) | $\tau_{ab}$ (più rumorosa in profondità) | Alimenta `V4` (Voronoi) e i Teoremi incrociati `V5` solo sulle coppie affidabili, azzerando le micro-celle di sfondo. |

In questo modo, anche con $n = 6\text{–}10$ oggetti in scena, `Engine A` e `Engine B` operano principalmente sul sottografo saliente di dimensione controllata ($k_F \approx 3\text{–}4$, $k_L \approx 4\text{–}6$), mentre lo scene graph conserva la piena consapevolezza di tutti gli oggetti visibili in $\mathcal{V}(x)$.

### 19.2 *Minimal Navigable Backbone* e *Breakdown Curve* — `[A]` & `[C]`

**`[A — Letteratura consolidata]`** — Nello *Spatial Semantic Hierarchy* *(Kuipers, 2000)* e nella pianificazione su grafi *(Dijkstra, 1959)*, la navigazione affidabile non richiede di memorizzare ogni micro-configurazione sensoriale, bensì una dorsale topologica connessa di stati distintivi. In teoria dei grafi, il corrispondente minimo è concettualmente affine a un ***Connected Dominating Set* (CDS)** *(Guha & Khuller, 1998)*: un sottoinsieme connesso di nodi $B \subseteq V$ tale che ogni altro stato sia adiacente a (o raggiungibile con un passo da) un nodo di $B$.

**`[B]` / `[C]` — Vincolo aggiuntivo del controllo egocentrico:** in `Semantic States` non basta la connettività astratta di $B$; ogni arco $(u, v)$ superstite deve essere anche **eseguibile fisicamente** da `EgocentricImageController`. Per misurare empiricamente il limite inferiore di navigabilità si costruisce la ***breakdown curve***:
1. si applicano soglie di potatura crescenti $\lambda \in \{0.0, 0.15, 0.25, 0.35, 0.50, 0.70\}\,\text{m}$ rimuovendo dal grafo gli stati con raggio inscritto $r_{\text{in}} < \lambda$ (oppure disattivando progressivamente le coppie `in_front_of` di bassa salienza);
2. per ciascun $\lambda$ si valuta un insieme fisso di task `(start -> goal)` misurando: **`Nav Success %`**, **`Detour Ratio`** (lunghezza eseguita / lunghezza ottima sul grafo completo), **frequenza di replan / oscillazioni** e **diametro medio delle celle residue**;
3. il ginocchio della curva prima del crollo di `Nav Success %` identifica la **dorsale navigabile minima** compatibile con la geometria della stanza e il controllore egocentrico.

### 19.3 Upgrade percettivo futuro (`v3.2`): stereo temporale / parallasse da movimento — `[A]` & `[C]`

Come dettagliato in [`02_perception_and_vlm_strategy.md`](02_perception_and_vlm_strategy.md) (Sezione 5) e fondato sulla geometria epipolare classica *(Hartley & Zisserman, 2004)*, sfruttare due osservazioni ravvicinate separate da una baseline odometrica locale di `20–40 cm` consente di ordinare la profondità relativa via *motion parallax* scartando subito la stima metrica dopo aver prodotto il segno $\tau_{ab}$. Ciò non introduce centroidi persistenti e abbatte direttamente $\epsilon_F$ e gli errori correlati VLM discussi nella Sezione 17 (Limite 1), rendendo ancora più pulita la stima BALD.

---

## 20. Protocollo Sperimentale di Validazione e Matrice di Ablation — `[C]`

### 20.1 Due stadi di validazione progressiva

| Stadio | Scene e configurazioni | Percezione | Obiettivo scientifico |
| :--- | :--- | :--- | :--- |
| **Stadio 1 — Simulazione esatta** | `n = 3` (acutangolo, ottusangolo, equilatero); `n = 4` (convesso, punto interno, quasi cocircolare); `n = 5, 6` (casuali + cluster densi + stanze strette con ostacoli). Più seed indipendenti per configurazione. | Oracolo geometrico (`eps_L = eps_F = 0`), `E2` esatta, confronti anche con `occlusion_3d=True` in Panda3D. | Verificare **$H_1$** (`False-Impossible Rate == 0%`), **$H_2$** (riduzione step/tempo vs frontier) e **$H_3$** (`Nav Success %` *lazy on-demand*). |
| **Stadio 2 — Percezione rumorosa** | `n = 3, 4, 5` (con priorità a `n = 3` per il trasferimento sul robot reale in laboratorio). | `YOLOE` / `VLM` simulato con flip asimmetrici (`eps_L in [0.01, 0.03]`, `eps_F in [0.08, 0.20]`), **errori correlati di profondità** (bias persistente), dropout transitori, e variante con riduzione di `eps_F` via *motion parallax*. | Verificare la robustezza di `SMC + BALD` contro rumore reale, calibrazione di `eps_L, eps_F` e prevenzione di *overconfidence*. |

### 20.2 Metriche quantitative

| Categoria | Metrica | Definizione / Target |
| :--- | :--- | :--- |
| **Efficienza fisica** | Step esplorazione & Tempo equiv. 1× (`dt = 0.05 s`) | Riduzione attesa sostanziale rispetto a `EgocentricFrontierExplorer` (e confronto con `nbv_set_cover`). |
| **Qualità inferenza** | Precision, Recall & **False-Impossible Rate** | Quota di stati inferiti `CERT` realmente esistenti (Precision); quota di stati reali catturati in `CONF U CERT` (Recall); **`False-Impossible Rate = 0%`** nello Stadio 1! |
| **Riduzione incertezza** | Curve $|\mathcal{H}_t|$ (o $N_{\text{eff}}$) e $\mathbb{H}(\mathcal{H}_t)$ vs step | Verifica empirica della convergenza logaritmica rispetto alla dimensione iniziale. |
| **Navigabilità *lazy*** | `Nav Success %`, `Detour Ratio`, # Replan, **Collisioni** | Verifica su coppie `(start -> goal)` non visitate insieme; target `0` collisioni. |
| **Compressione** | *Breakdown curve* (vs soglia Nyquist $\lambda$ e salienza) | Identifica la minima frazione di nodi necessaria per mantenere alto `Nav Success %`. |

### 20.3 Matrice di ablation

| Configurazione | Descrizione | Cosa isola |
| :--- | :--- | :--- |
| **`A0` — Baseline Frontier** | `EgocentricFrontierExplorer` (nessuna inferenza QSR) | Riferimento superiore di tempo fisico ed esplorazione non informata. |
| **`A1` — Fast Tour + QSR + Lazy** | Giro rapido + `QCN V1-V5` + SMC, **senza** sonde attive (`budget_probe = 0`) | Contributo puro dell'inferenza + verifica *on-demand* ($H_1 + H_3$). |
| **`A2` — + Active Probe (Uniform L2)** | `A1` + selezione `argmax IG/Cost` senza peso Nyquist $w_{\text{L2}}$ | Contributo della scelta informativa delle sonde ($H_2$). |
| **`A3` — Full Proposed** | `A1` + `EIG_BALD / Cost` + filtro Nyquist $w_{\text{L2}}$ + salienza stratificata | Valutazione completa dell'architettura proposta (Stadio 1 e Stadio 2). |

---

## 21. Bibliografia Verificata

1. **Aichholzer, O., Aurenhammer, F., & Krasser, H. (2002).** *Enumerating order types for small point sets with applications.* Order, 19(3), 265–281. DOI: [10.1023/A:1021231927255](https://doi.org/10.1023/A:1021231927255)
2. **Aurenhammer, F. (1991).** *Voronoi diagrams — A survey of a fundamental geometric data structure.* ACM Computing Surveys, 23(3), 345–405. DOI: [10.1145/116873.116880](https://doi.org/10.1145/116873.116880)
3. **Bennett, J. F., & Hays, W. L. (1960).** *Multidimensional unfolding: Determining the dimensionality of ranked preference data.* Psychometrika, 25(1), 27–43. DOI: [10.1007/BF02288932](https://doi.org/10.1007/BF02288932)
4. **Björner, A., Las Vergnas, M., Sturmfels, B., White, N., & Ziegler, G. M. (1993; 2nd ed. 1999).** *Oriented Matroids.* Encyclopedia of Mathematics and its Applications, Vol. 46, Cambridge University Press. DOI: [10.1017/CBO9780511586507](https://doi.org/10.1017/CBO9780511586507)
5. **Bowyer, K. W., & Dyer, C. R. (1990).** *Aspect graphs: An introduction and survey of recent results.* International Journal of Imaging Systems and Technology, 2(4), 315–328. DOI: [10.1002/ima.1850020407](https://doi.org/10.1002/ima.1850020407)
6. **Cohn, A. G., & Renz, J. (2008).** *Qualitative Spatial Representation and Reasoning.* In F. van Harmelen, V. Lifschitz, & B. Porter (Eds.), *Handbook of Knowledge Representation*, Foundations of Artificial Intelligence, Vol. 3, Ch. 13, pp. 551–596, Elsevier. DOI: [10.1016/S1574-6526(07)03013-1](https://doi.org/10.1016/S1574-6526(07)03013-1)
7. **Edelsbrunner, H. (1987).** *Algorithms in Combinatorial Geometry.* EATCS Monographs on Theoretical Computer Science, Vol. 10, Springer-Verlag. DOI: [10.1007/978-3-642-61568-9](https://doi.org/10.1007/978-3-642-61568-9)
8. **Freksa, C. (1992).** *Using orientation information for qualitative spatial reasoning.* In *Theories and Methods of Spatio-Temporal Reasoning in Geographic Space*, LNCS Vol. 639, pp. 162–178, Springer. DOI: [10.1007/3-540-55966-3_10](https://doi.org/10.1007/3-540-55966-3_10)
9. **Good, I. J., & Tideman, T. N. (1977).** *Stirling numbers and a geometric structure from voting theory.* Journal of Combinatorial Theory, Series A, 23(1), 34–45. DOI: [10.1016/0097-3165(77)90077-2](https://doi.org/10.1016/0097-3165(77)90077-2)
10. **Goodman, J. E., & Pollack, R. (1980).** *On the combinatorial classification of nondegenerate configurations in the plane.* Journal of Combinatorial Theory, Series A, 29(2), 220–235.
11. **Goodman, J. E., & Pollack, R. (1983).** *Multidimensional sorting.* SIAM Journal on Computing, 12(3), 484–507. DOI: [10.1137/0212032](https://doi.org/10.1137/0212032)
12. **Goodman, J. E., & Pollack, R. (1993).** *Allowable sequences and order types in discrete and computational geometry.* In J. Pach (Ed.), *New Trends in Discrete and Computational Geometry*, Algorithms and Combinatorics, Vol. 10, pp. 103–134, Springer. DOI: [10.1007/978-3-642-58043-7_6](https://doi.org/10.1007/978-3-642-58043-7_6)
13. **Koenderink, J. J., & van Doorn, A. J. (1979).** *The internal representation of solid shape with respect to vision.* Biological Cybernetics, 32(4), 211–216. DOI: [10.1007/BF00337644](https://doi.org/10.1007/BF00337644)
14. **Lee, D. T. (1982).** *On $k$-nearest neighbor Voronoi diagrams in the plane.* IEEE Transactions on Computers, C-31(6), 478–487. DOI: [10.1109/TC.1982.1676031](https://doi.org/10.1109/TC.1982.1676031)
15. **Levitt, T. S., & Lawton, D. T. (1990).** *Qualitative navigation for mobile robots.* Artificial Intelligence, 44(3), 305–360. DOI: [10.1016/0004-3702(90)90027-W](https://doi.org/10.1016/0004-3702(90)90027-W)
16. **Mnëv, N. E. (1988).** *The universality theorems on the classification problem of configuration varieties and convex polytopes varieties.* In *Topology and Geometry — Rohlin Seminar*, Lecture Notes in Mathematics, Vol. 1346, pp. 527–543, Springer.
17. **Moratz, R., Renz, J., & Wolter, D. (2000).** *Qualitative spatial reasoning about line segments.* Proceedings of the 14th European Conference on Artificial Intelligence (ECAI 2000), pp. 234–238.
18. **Moratz, R. (2006).** *Representing relative direction as a binary relation of oriented points.* Proceedings of the 17th European Conference on Artificial Intelligence (ECAI 2006), FAIA Vol. 141, pp. 407–411, IOS Press.
19. **Randell, D. A., Cui, Z., & Cohn, A. G. (1992).** *A spatial logic based on regions and connection.* Proceedings of the 3rd International Conference on Principles of Knowledge Representation and Reasoning (KR '92), pp. 165–176, Morgan Kaufmann.
20. **Ringel, G. (1956).** *Teilungen der Ebene durch Geraden oder topologische Geraden.* Mathematische Zeitschrift, 64, 79–102.
21. **Schlieder, C. (1993).** *Representing visible locations for qualitative navigation.* In N. Piera Carreté & M. G. Singh (Eds.), *Qualitative Reasoning and Decision Technologies*, pp. 523–532, CIMNE, Barcelona.
22. **Schlieder, C. (1995).** *Reasoning about ordering.* In *Spatial Information Theory: A Theoretical Basis for GIS (COSIT '95)*, LNCS Vol. 988, pp. 341–349, Springer. DOI: [10.1007/3-540-60392-1_22](https://doi.org/10.1007/3-540-60392-1_22)
23. **Shamos, M. I., & Hoey, D. (1975).** *Closest-point problems.* Proceedings of the 16th Annual Symposium on Foundations of Computer Science (FOCS 1975), pp. 151–162. DOI: [10.1109/SFCS.1975.8](https://doi.org/10.1109/SFCS.1975.8)
24. **Zaslavsky, T. (1975).** *Facing up to arrangements: Face-count formulas for partitions of space by hyperplanes.* Memoirs of the American Mathematical Society, Vol. 1, No. 154. DOI: [10.1090/memo/0154](https://doi.org/10.1090/memo/0154)
25. **Clementini, E., Di Felice, P., & Hernández, D. (1997).** *Qualitative representation of positional information.* Artificial Intelligence, 95(2), 317–356. DOI: [10.1016/S0004-3702(97)00046-5](https://doi.org/10.1016/S0004-3702(97)00046-5)
26. **Knuth, D. E. (1992).** *Axioms and Hulls.* Lecture Notes in Computer Science, Vol. 606, Springer-Verlag. DOI: [10.1007/3-540-55611-7](https://doi.org/10.1007/3-540-55611-7)
27. **Mackworth, A. K. (1977).** *Consistency in networks of relations.* Artificial Intelligence, 8(1), 99–118. DOI: [10.1016/0004-3702(77)90007-8](https://doi.org/10.1016/0004-3702(77)90007-8)
28. **Mitchell, T. M. (1982).** *Generalization as search.* Artificial Intelligence, 18(2), 203–226. DOI: [10.1016/0004-3702(82)90040-6](https://doi.org/10.1016/0004-3702(82)90040-6)
29. **Moratz, R., & Ragni, M. (2008).** *Qualitative spatial reasoning about relative point position.* Journal of Visual Languages & Computing, 19(1), 75–98. DOI: [10.1016/j.jvlc.2006.11.001](https://doi.org/10.1016/j.jvlc.2006.11.001)
30. **Renz, J., & Nebel, B. (2007).** *Qualitative Spatial Reasoning Using Constraint Calculi.* In M. Aiello, I. Pratt-Hartmann, & J. van Benthem (Eds.), *Handbook of Spatial Logics*, pp. 161–215, Springer. DOI: [10.1007/978-1-4020-5587-4_4](https://doi.org/10.1007/978-1-4020-5587-4_4)
31. **Bourgault, F., Makarenko, A. A., Williams, S. B., Grocholsky, B., & Durrant-Whyte, H. F. (2002).** *Information based adaptive robotic exploration.* Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2002), Vol. 1, pp. 540–545. DOI: [10.1109/IRDS.2002.1041446](https://doi.org/10.1109/IRDS.2002.1041446)
32. **Chaloner, K., & Verdinelli, I. (1995).** *Bayesian experimental design: A review.* Statistical Science, 10(3), 273–304. DOI: [10.1214/ss/1177009939](https://doi.org/10.1214/ss/1177009939)
33. **de Moura, L., & Bjørner, N. (2008).** *Z3: An efficient SMT solver.* In *Tools and Algorithms for the Construction and Analysis of Systems (TACAS 2008)*, LNCS Vol. 4963, pp. 337–340, Springer. DOI: [10.1007/978-3-540-78800-3_24](https://doi.org/10.1007/978-3-540-78800-3_24)
34. **Doucet, A., de Freitas, N., & Gordon, N. (Eds.). (2001).** *Sequential Monte Carlo Methods in Practice.* Statistics for Engineering and Information Science, Springer-Verlag, New York. DOI: [10.1007/978-1-4757-3437-9](https://doi.org/10.1007/978-1-4757-3437-9)
35. **Golovin, D., & Krause, A. (2011).** *Adaptive submodularity: Theory and applications in active learning and stochastic optimization.* Journal of Artificial Intelligence Research (JAIR), 42, 427–486. DOI: [10.1613/jair.3278](https://doi.org/10.1613/jair.3278)
36. **Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011).** *Bayesian active learning for classification and preference learning.* arXiv preprint arXiv:1112.5745. DOI: [10.48550/arXiv.1112.5745](https://doi.org/10.48550/arXiv.1112.5745)
37. **Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998).** *Planning and acting in partially observable stochastic domains.* Artificial Intelligence, 101(1–2), 99–134. DOI: [10.1016/S0004-3702(98)00023-X](https://doi.org/10.1016/S0004-3702(98)00023-X)
38. **Lindley, D. V. (1956).** *On a measure of the information provided by an experiment.* The Annals of Mathematical Statistics, 27(4), 986–1005. DOI: [10.1214/aoms/1177728069](https://doi.org/10.1214/aoms/1177728069)
39. **Nowak, R. D. (2011).** *The geometry of generalized binary search.* IEEE Transactions on Information Theory, 57(12), 7893–7906. DOI: [10.1109/TIT.2011.2169298](https://doi.org/10.1109/TIT.2011.2169298)
40. **Placed, J. A., Strader, J., Carrillo, H., Atanasov, N., Indelman, V., Carlone, L., & Castellanos, J. A. (2023).** *A survey on active simultaneous localization and mapping: State of the art and new frontiers.* IEEE Transactions on Robotics, 39(3), 1686–1705. DOI: [10.1109/TRO.2023.3248510](https://doi.org/10.1109/TRO.2023.3248510)
41. **Settles, B. (2012).** *Active Learning.* Synthesis Lectures on Artificial Intelligence and Machine Learning, Morgan & Claypool Publishers. DOI: [10.2200/S00429ED1V01Y201207AIM018](https://doi.org/10.2200/S00429ED1V01Y201207AIM018)
42. **Seung, H. S., Opper, M., & Sompolinsky, H. (1992).** *Query by committee.* Proceedings of the 5th Annual ACM Workshop on Computational Learning Theory (COLT '92), pp. 287–294. DOI: [10.1145/130385.130417](https://doi.org/10.1145/130385.130417)
43. **Stachniss, C., Grisetti, G., & Burgard, W. (2005).** *Information gain-based exploration using Rao-Blackwellized particle filters.* Proceedings of Robotics: Science and Systems (RSS 2005), pp. 65–72. DOI: [10.15607/RSS.2005.I.009](https://doi.org/10.15607/RSS.2005.I.009)
44. **Thrun, S., Burgard, W., & Fox, D. (2005).** *Probabilistic Robotics.* The MIT Press, Cambridge, MA (Chapter 17: Exploration). ISBN: `978-0-262-20162-9`
45. **Dijkstra, E. W. (1959).** *A note on two problems in connexion with graphs.* Numerische Mathematik, 1, 269–271. DOI: [10.1007/BF01386390](https://doi.org/10.1007/BF01386390)
46. **Guha, S., & Khuller, S. (1998).** *Approximation algorithms for connected dominating sets.* Algorithmica, 20(4), 374–387. DOI: [10.1007/PL00009201](https://doi.org/10.1007/PL00009201)
47. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press. DOI: [10.1017/CBO9780511811685](https://doi.org/10.1017/CBO9780511811685)
48. **Kuipers, B. (2000).** *The Spatial Semantic Hierarchy.* Artificial Intelligence, 119(1–2), 191–233. DOI: [10.1016/S0004-3702(00)00017-5](https://doi.org/10.1016/S0004-3702(00)00017-5)
