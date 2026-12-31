# Regole Architetturali — `semantic_states`

## 1. Principi di Separazione dei Compiti (Obbligatori)
- **`src/semantic_states/math/`** (Fondamenti matematici): 100% puro e stateless. Solo formule analitiche e valutatori NumPy vettorizzati (`se2`, `cone`, `barriers`, `fields`, `combinatorics`). Zero I/O, zero cache HTTP, zero import da `core/graph`, `qsr/`, `planning/`, `adapters/`, `web/`.
- **`src/semantic_states/core/`**: tipi immutabili, `Protocol`, `StateGraph`, `deduce_walls()`, `config`, `CommandBus`, `StateSnapshot`.
- **`src/semantic_states/{perception,control,planning,qsr,exploration}/`**: ogni algoritmo avanzato vive nel proprio modulo coeso. Zero centroidi metrici persistenti in tutto il package.
- **`src/semantic_states/adapters/`**: unici file autorizzati a importare `panda3d`, `direct`, `rclpy`, `rospy` (ROS sempre importato *lazy* dentro i metodi).
- **`src/semantic_states/web/`**: **solo web server** (routing FastAPI/WS, validazione Pydantic, cache LRU, encoding base64, serializzazione JSON). Nessuna formula matematica duplicata, nessun loop di controllo/pianificazione dentro i router. Target: router sottili (< ~350 righe per file); un router per dominio (`lab_api.py`, `qsr_api.py`, ...).
- **`src/semantic_states/web/static/js/`**: **solo UI, rendering e interazione**. Tutte le Tab (1–7) devono riusare `createLabShell()`, `createSingleFlight()`, `createMapCamera()` / `bindMapZoomPan()`, `canvas_2d.js`, `palette.js`, `store.js`. Zero duplicazione di logica geometrica/algoritmica nel frontend.
- **`src/v3/`**: codice congelato di riferimento. **Non modificarlo** se non esplicitamente richiesto.

## 2. Anti-Bloat, Costanti e Performance
- **Zero duplicazioni:** prima di scrivere una funzione matematica, di deduzione muri, di planning o di cache, cerca e riusa quelle già esistenti in `math/`, `core/walls.py`, `planning/`, `web/cache.py`.
- **Zero magic number:** raggi ostacoli, margini robot, range sensore, soglie Nyquist e limiti cache vanno in `config/*.yaml` / `core/config.py`, mai hardcoded nei router o negli algoritmi.
- **Zero ricalcoli inutili:** usa cache LRU (`web/cache.py`) per griglie statiche (`scene`, `slice`, `s1_union`, `barrier_grid`). Le interazioni di zoom/pan o slider rapidi non devono ricalcolare dati invarianti (usa `createSingleFlight` + flag tipo `include_areas=false`).
- **Niente sentinelle fragili:** evita stringhe vuote (`""`) dentro `Wall` o strutture dati tipizzate; usa `Optional[Wall]` o tipi espliciti.

## 3. Regole AST e Verifica Automatica
Ogni modifica deve mantenere verdi le 5 regole in `tests/test_architecture_isolation.py` (estendendo la copertura quando si aggiungono nuovi file in `math/`, `qsr/`, `perception/`, `planning/`, `exploration/`).

## 4. Checklist di Fine Task (Obbligatoria)
Prima di dichiarare completato qualsiasi task o fase:
1. Esegui `.venv/bin/pytest tests/test_architecture_isolation.py tests/math/ tests/perception/ tests/control/ tests/evaluation/ tests/adapters/ tests/cli/ tests/web/ -v` (più eventuali nuove cartelle di test come `tests/qsr/`, `tests/exploration/`).
2. Se hai toccato JS: verifica che tutti gli import ES module risolvano (`missing: 0`) e che `node --input-type=module --check` passi su ogni file modificato.
3. Esegui uno smoke test CLI per ogni nuovo sottocomando aggiunto.
4. Non fare commit finché l'utente non lo chiede. Riporta sinteticamente: file creati/modificati (con conteggio righe dei file refactored), esito test e eventuali limiti residui.