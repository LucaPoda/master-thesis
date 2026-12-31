/**
 * Reusable 3-pane collapsible sidebar + per-card fullscreen controller for lab tabs.
 * Inputs pane supports collapse/expand only (no fullscreen button).
 * Map, Fiber, and Graph cards support fullscreen toggle + Escape exit.
 */
export function bindLabLayout(rootEl, onResize) {
  let backdrop = null;
  let fsTarget = null;

  function triggerResize() {
    requestAnimationFrame(() => {
      if (typeof onResize === "function") onResize();
    });
  }

  function exitFullscreen() {
    if (!fsTarget) return;
    fsTarget.classList.remove("pane-fullscreen");
    const btn = fsTarget.querySelector("[data-fs-toggle]");
    if (btn) {
      btn.textContent = "⤢";
      btn.title = "Schermo intero";
    }
    fsTarget = null;
    if (backdrop) {
      backdrop.remove();
      backdrop = null;
    }
    triggerResize();
  }

  function enterFullscreen(el) {
    if (fsTarget === el) {
      exitFullscreen();
      return;
    }
    exitFullscreen();
    backdrop = document.createElement("div");
    backdrop.className = "fs-backdrop";
    backdrop.addEventListener("click", exitFullscreen);
    document.body.appendChild(backdrop);

    el.classList.add("pane-fullscreen");
    const btn = el.querySelector("[data-fs-toggle]");
    if (btn) {
      btn.textContent = "⤡";
      btn.title = "Esci da schermo intero (Esc)";
    }
    fsTarget = el;
    triggerResize();
  }

  rootEl.querySelectorAll("[data-collapse-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = rootEl.querySelector(btn.dataset.collapseTarget);
      if (!target) return;
      target.classList.toggle("pane-collapsed");
      triggerResize();
    });
  });

  rootEl.querySelectorAll("[data-output-layout-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = rootEl.querySelector(`#${btn.dataset.outputLayoutToggle}`);
      if (!target) return;
      const isStacked = target.classList.toggle("output-stacked");
      rootEl
        .querySelectorAll(`[data-output-layout-toggle="${btn.dataset.outputLayoutToggle}"]`)
        .forEach((b) => {
          b.textContent = isStacked ? "◫" : "▤";
          b.title = isStacked
            ? "Passa a layout 2+1 affiancato"
            : "Passa a layout 3 sezioni impilate";
        });
      triggerResize();
    });
  });

  rootEl.querySelectorAll("[data-fs-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = rootEl.querySelector(btn.dataset.fsToggle);
      if (!target) return;
      enterFullscreen(target);
    });
  });

  const onKeyDown = (e) => {
    if (e.key === "Escape" && fsTarget) exitFullscreen();
  };
  window.addEventListener("keydown", onKeyDown);

  let ro = null;
  if (typeof ResizeObserver !== "undefined") {
    ro = new ResizeObserver(() => triggerResize());
    ro.observe(rootEl);
    rootEl.querySelectorAll(".pane, .canvas-stage").forEach((el) => ro.observe(el));
  }

  return {
    exitFullscreen,
    destroy() {
      exitFullscreen();
      window.removeEventListener("keydown", onKeyDown);
      if (ro) ro.disconnect();
    },
  };
}

/**
 * Standardized 3-pane lab shell factory shared by ALL tabs (Tabs 1-7).
 * Ensures every screen shares identical DOM structure, CSS tokens, collapsible
 * rails (input left without fullscreen; output right collapsible), and per-card
 * fullscreen controls so visual refinements in one place propagate everywhere.
 */
export function createLabShell(container, config) {
  const {
    prefix,
    inputTitle = "Parametri",
    inputRailLabel = "Parametri",
    inputHTML = "",
    mapTitle = "",
    mapActionsHTML = "",
    mapStageHTML = "",
    enableMapZoom = true,
    outputRailLabel = "Output",
    outputLayout = "split",
    topCards = [],
    bottomHTML = "",
    onResize,
  } = config;

  const shellId = `${prefix}-shell`;
  const inputId = `${prefix}-pane-input`;
  const mapId = `${prefix}-pane-map`;
  const outputId = `${prefix}-pane-output`;
  const mapTitleId = `${prefix}-map-title`;
  const mapZoomId = `${prefix}-map-zoom`;
  const isStackedInit = outputLayout === "stack" && topCards.length > 1;
  const outputClass = isStackedInit ? "pane-output output-stacked" : "pane-output";

  const zoomControlsHTML = enableMapZoom
    ? `<div class="map-zoom-controls" id="${mapZoomId}" title="Pinch / Rotellina: Zoom · 2 dita / Drag / Tasto dx / Spazio+drag: Pan">
        <button class="icon-btn" data-pan-toggle title="Modalità pan con trascinamento (✋)">✋</button>
        <button class="icon-btn" data-zoom="out" title="Zoom out">−</button>
        <span class="map-zoom-pct" data-zoom-label>100%</span>
        <button class="icon-btn" data-zoom="in" title="Zoom in">+</button>
        <button class="icon-btn" data-zoom="reset" title="Reset zoom mappa (⌖)">⌖</button>
      </div>`
    : "";

  const layoutBtnIcon = isStackedInit ? "◫" : "▤";
  const layoutBtnTitle = isStackedInit
    ? "Passa a layout 2+1 affiancato"
    : "Passa a layout 3 sezioni impilate";
  const topGridStyle = topCards.length <= 1 ? "grid-template-columns:1fr;" : "";
  const cardsMarkup = topCards
    .map((card, idx) => {
      const cardId = `${prefix}-pane-${card.key}`;
      const isFirst = idx === 0;
      const isLast = idx === topCards.length - 1;
      const showToggle = topCards.length > 1;
      const metaBadge = card.metaId
        ? `<span id="${card.metaId}" class="badge badge-slate">${card.metaText || "—"}</span>`
        : "";
      let controlsHtml = "";
      if (topCards.length <= 1) {
        controlsHtml = `<button class="icon-btn" data-collapse-target="#${outputId}" title="Chiudi pannello output">▶</button>`;
      } else {
        if (isFirst && showToggle) {
          controlsHtml += `<button class="icon-btn only-stack" data-output-layout-toggle="${outputId}" title="${layoutBtnTitle}">${layoutBtnIcon}</button>`;
          controlsHtml += `<button class="icon-btn only-stack" data-collapse-target="#${outputId}" title="Chiudi pannello output">▶</button>`;
        }
        if (isLast && showToggle) {
          controlsHtml += `<button class="icon-btn only-split" data-output-layout-toggle="${outputId}" title="${layoutBtnTitle}">${layoutBtnIcon}</button>`;
          controlsHtml += `<button class="icon-btn only-split" data-collapse-target="#${outputId}" title="Chiudi pannello output">▶</button>`;
        }
      }
      return `
        <section class="pane" id="${cardId}">
          <div class="pane-header">
            <span class="pane-header-title">${card.title}</span>
            <div class="pane-header-actions">
              ${metaBadge}
              <button class="icon-btn" data-fs-toggle="#${cardId}" title="Schermo intero">⤢</button>
              ${controlsHtml}
            </div>
          </div>
          <div class="canvas-stage">${card.stageHTML || ""}</div>
        </section>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="lab-shell" id="${shellId}">
      <aside class="pane pane-input" id="${inputId}">
        <button class="rail-expand-btn" data-collapse-target="#${inputId}" title="Mostra parametri">▶ ${inputRailLabel}</button>
        <div class="pane-header">
          <span class="pane-header-title">${inputTitle}</span>
          <div class="pane-header-actions">
            <button class="icon-btn" data-collapse-target="#${inputId}" title="Chiudi sidebar parametri">◀</button>
          </div>
        </div>
        <div class="pane-body">${inputHTML}</div>
      </aside>

      <section class="pane pane-map" id="${mapId}">
        <div class="pane-header">
          <span class="pane-header-title" id="${mapTitleId}">${mapTitle}</span>
          <div class="pane-header-actions">
            ${mapActionsHTML}
            <button class="icon-btn" data-fs-toggle="#${mapId}" title="Schermo intero">⤢</button>
          </div>
        </div>
        <div class="canvas-stage">${mapStageHTML}${zoomControlsHTML}</div>
      </section>

      <aside class="${outputClass}" id="${outputId}">
        <button class="rail-expand-btn" data-collapse-target="#${outputId}" title="Mostra output">◀ ${outputRailLabel}</button>
        <div class="output-top-split pane-body" style="padding:0;overflow:visible;${topGridStyle}">
          ${cardsMarkup}
        </div>
        <section class="pane output-bottom-card pane-body" style="padding:0">
          ${bottomHTML}
        </section>
      </aside>
    </div>
  `;

  const shellEl = container.querySelector(`#${shellId}`);
  const mapTitleEl = container.querySelector(`#${mapTitleId}`);
  const mapZoomEl = container.querySelector(`#${mapZoomId}`);
  const layoutCtrl = bindLabLayout(shellEl, onResize);

  return {
    shellEl,
    mapTitleEl,
    mapZoomEl,
    exitFullscreen: layoutCtrl.exitFullscreen,
    destroy: layoutCtrl.destroy,
  };
}

/**
 * Single-flight async scheduler: at most one request in flight plus one pending
 * slot that coalesces rapid slider `input` events to the latest value with zero queueing.
 */
export function createSingleFlight(asyncFn) {
  let busy = false;
  let pending = false;

  async function run() {
    if (busy) {
      pending = true;
      return;
    }
    busy = true;
    try {
      await asyncFn();
    } finally {
      busy = false;
      if (pending) {
        pending = false;
        run();
      }
    }
  }

  return run;
}
