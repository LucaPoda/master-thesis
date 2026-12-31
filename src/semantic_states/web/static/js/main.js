/**
 * ES Module bootstrap for Semantic States v4 Web UI (Tabs 1-7).
 * Tabs 1-5 are strictly independent local labs (no WebSocket / no player / no replay).
 * WebSocket connects lazily only when Tab 6 (Live | Sim | Replay) is opened.
 */
import { store } from "./core/store.js";
import { WSClient } from "./core/ws_client.js";
import { mountTab1 } from "./tabs/tab1_se2_fiber.js";
import { mountTab2 } from "./tabs/tab2_walls_control.js";
import { mountTab3 } from "./tabs/tab3_combinatorics.js";

const ROADMAP = {
  4: { title: "Tab 4 — Inferenza Stati Non Visitati (V1–V5)", phase: "Fase 3", desc: "Collasso passo-passo di |H_t|, tassonomia a 5 classi (CONF/CERT/HYP/IMP/BLK), diagnostica Teoremi 2.1–2.3 e toggle Livello 1 vs Livello 2." },
  5: { title: "Tab 5 — Active Probing, Comitato SMC & BALD", phase: "Fase 4–5", desc: "Ranking sonde U(e), anteprima comitato SMC in C_n, curve |H_t| e H(H_t), confronto BALD vs entropia grezza e toggle rumore asimmetrico / motion parallax." },
  6: { title: "Tab 6 — Live | Sim | Replay (Player Integrato)", phase: "Fase 6", desc: "Pannello di controllo simulazione e replay unificato (evoluzione del tab principale v3) connesso via CommandBus a Sim2D, Panda3D e ROS 2. TODO progettuale: studiare la vista integrata per ispezionare dal vivo tutti gli step del report (Tab 1–5) durante la simulazione e il replay." },
  7: { title: "Tab 7 — Benchmark, Ablation (A0–A3) & Breakdown", phase: "Fase 7", desc: "Esecuzione batch asincrona Stadio 1/2, grafici comparativi A0–A3, False-Impossible Rate, Detour Ratio e breakdown curve del minimal navigable backbone." },
};

const wsWrap = document.querySelector("#header-ws-wrap");
const wsBadge = document.querySelector("#ws-badge");
const protoBadge = document.querySelector("#proto-badge");
const tab1El = document.querySelector("#tab-1");
const tab2El = document.createElement("section");
tab2El.id = "tab-2";
tab2El.className = "tab-panel";
tab1El.insertAdjacentElement("afterend", tab2El);
const tab3El = document.createElement("section");
tab3El.id = "tab-3";
tab3El.className = "tab-panel";
tab2El.insertAdjacentElement("afterend", tab3El);
const placeholderEl = document.querySelector("#tab-placeholder");
const tabButtons = [...document.querySelectorAll(".tab-btn")];

let wsClient = null;
let tab2Mounted = false;
let tab3Mounted = false;

function setWsBadge(state) {
  wsBadge.textContent = `WS: ${state}`;
  wsBadge.className = "badge " + (
    state === "connected" ? "badge-emerald" :
    state === "connecting" ? "badge-amber" :
    "badge-slate"
  );
}

function ensureWsConnected() {
  if (wsClient) return;
  wsClient = new WSClient(setWsBadge, (msg) => {
    if (msg.protocol_version) {
      protoBadge.textContent = msg.protocol_version;
      store.update({ protocolVersion: msg.protocol_version });
    }
  });
  wsClient.connect();
}

function showTab(num) {
  store.update({ activeTab: num });
  tabButtons.forEach((btn) => {
    const active = Number(btn.dataset.tab) === num;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  // Keep local labs clean: show WS status & connect lazily only on Tab 6
  const isSimTab = num === 6;
  wsWrap.classList.toggle("hidden", !isSimTab);
  if (isSimTab) ensureWsConnected();

  tab1El.classList.toggle("active", num === 1);
  tab2El.classList.toggle("active", num === 2);
  tab3El.classList.toggle("active", num === 3);
  placeholderEl.classList.toggle("active", num >= 4);

  if (num === 2 && !tab2Mounted) {
    tab2Mounted = true;
    mountTab2(tab2El);
  } else if (num === 3 && !tab3Mounted) {
    tab3Mounted = true;
    mountTab3(tab3El);
  } else if (num >= 4) {
    const info = ROADMAP[num];
    placeholderEl.innerHTML = `
      <div class="placeholder-card">
        <h2>${info.title} <span class="badge badge-slate">${info.phase}</span></h2>
        <p>${info.desc}</p>
        <p class="hint">Slot indipendente collegato alla shell modulare v4; sarà attivato nella <strong>${info.phase}</strong>.</p>
      </div>
    `;
  }
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => showTab(Number(btn.dataset.tab)));
});

mountTab1(tab1El);
showTab(1);
