/* Batch Benchmark Launcher Modal (reuses ExperimentRunner via /api/batch/*) */

export function createBatchModal({ apiFetch, onBatchSaved, onOpenBatchCharts, onStatusChange }) {
  const modal = document.getElementById("batch-modal");
  if (!modal) {
    return { open: () => {}, close: () => {}, getStatus: () => null };
  }

  const els = {
    close: document.getElementById("bm-close"),
    presetSel: document.getElementById("bm-preset"),
    backendsWrap: document.getElementById("bm-backends"),
    nobjInput: document.getElementById("bm-nobj"),
    layoutSel: document.getElementById("bm-layout"),
    seedsInput: document.getElementById("bm-seeds"),
    trialsInput: document.getElementById("bm-trials"),
    explorersWrap: document.getElementById("bm-explorers"),
    modesWrap: document.getElementById("bm-modes"),
    ctrlSel: document.getElementById("bm-controller"),
    kinSel: document.getElementById("bm-kinematics"),
    occ3d: document.getElementById("bm-occ3d"),
    navK: document.getElementById("bm-nav-k"),
    kMaxSel: document.getElementById("bm-k-max"),
    totalPreview: document.getElementById("bm-total-preview"),
    btnStart: document.getElementById("bm-btn-start"),
    btnStop: document.getElementById("bm-btn-stop"),
    progressWrap: document.getElementById("bm-progress-wrap"),
    progressBar: document.getElementById("bm-progress-bar"),
    progressText: document.getElementById("bm-progress-text"),
    progressTime: document.getElementById("bm-progress-time"),
    errorBox: document.getElementById("bm-error"),
    resultsTbody: document.getElementById("bm-results-tbody"),
    footerPost: document.getElementById("bm-footer-post"),
    btnCharts: document.getElementById("bm-btn-charts"),
    suffixInput: document.getElementById("bm-suffix"),
    btnSave: document.getElementById("bm-btn-save"),
    btnDiscard: document.getElementById("bm-btn-discard"),
  };

  let presets = [];
  let pollTimer = null;
  let lastStatus = { state: "idle", completed: 0, total: 0, has_unsaved_staging: false };

  function checkedVals(container) {
    if (!container) return [];
    return [...container.querySelectorAll("input[type=checkbox]:checked")].map((x) => x.value);
  }

  function parseIntList(str, fallback = [0]) {
    const out = String(str || "")
      .split(",")
      .map((s) => Number.parseInt(s.trim(), 10))
      .filter((n) => Number.isFinite(n));
    return out.length ? out : fallback;
  }

  function buildConfig() {
    return {
      preset: els.presetSel?.value || "",
      backends: checkedVals(els.backendsWrap),
      n_objects_list: parseIntList(els.nobjInput?.value, [2]),
      layout: els.layoutSel?.value || "default",
      seeds: parseIntList(els.seedsInput?.value, [0]),
      trials: Math.max(1, Number.parseInt(els.trialsInput?.value || "1", 10) || 1),
      explorers: checkedVals(els.explorersWrap),
      modes: checkedVals(els.modesWrap),
      controller: els.ctrlSel?.value || "clf_cbf",
      kinematics: els.kinSel?.value || "holonomic",
      occlusion_3d: Boolean(els.occ3d?.checked),
      nav_k: Math.max(0, Number.parseInt(els.navK?.value || "3", 10) || 0),
      max_visible_objects: els.kMaxSel && els.kMaxSel.value ? Number.parseInt(els.kMaxSel.value, 10) : null,
    };
  }

  function updateCountPreview() {
    const c = buildConfig();
    let total = 0;
    for (const b of c.backends) {
      for (const _n of c.n_objects_list) {
        for (const exp of c.explorers) {
          for (const md of c.modes) {
            if (exp === "oracle_upper_bound" && md !== "v3.0_oracle") continue;
            total += c.seeds.length * c.trials;
          }
        }
      }
    }
    if (els.totalPreview) els.totalPreview.textContent = `Totale run: ${total}`;
    if (els.btnStart && lastStatus.state !== "running") els.btnStart.disabled = total === 0;
  }

  function applyPreset(name) {
    const p = presets.find((x) => x.name === name);
    if (!p) return;
    if (els.backendsWrap) {
      els.backendsWrap.querySelectorAll("input").forEach((inp) => {
        inp.checked = inp.value === p.backend;
      });
    }
    if (els.nobjInput) els.nobjInput.value = (p.n_objects_list || [2]).join(",");
    if (els.layoutSel) els.layoutSel.value = p.layout || "default";
    if (els.seedsInput) els.seedsInput.value = (p.seeds || [0]).join(",");
    if (els.trialsInput) els.trialsInput.value = String(p.attempts || 1);
    if (els.ctrlSel) els.ctrlSel.value = p.controller || "clf_cbf";
    if (els.kinSel) els.kinSel.value = p.kinematics || "holonomic";
    if (els.occ3d) els.occ3d.checked = Boolean(p.occlusion_3d);
    if (els.navK) els.navK.value = String(p.nav_k ?? 3);
    if (els.kMaxSel) els.kMaxSel.value = p.max_visible_objects && Number(p.max_visible_objects) > 0 ? String(p.max_visible_objects) : "";
    if (els.explorersWrap) {
      els.explorersWrap.querySelectorAll("input").forEach((inp) => {
        inp.checked = (p.explorers || []).includes(inp.value);
      });
    }
    if (els.modesWrap) {
      els.modesWrap.querySelectorAll("input").forEach((inp) => {
        inp.checked = (p.modes || ["v3.0_oracle"]).includes(inp.value);
      });
    }
    updateCountPreview();
  }

  async function loadPresets() {
    try {
      const res = await apiFetch("/api/batch/presets");
      presets = res.presets || [];
      if (els.presetSel) {
        els.presetSel.innerHTML = `<option value="">— Configurazione libera —</option>`;
        for (const p of presets) {
          const opt = document.createElement("option");
          opt.value = p.name;
          opt.textContent = `${p.name} — ${p.description}`;
          els.presetSel.appendChild(opt);
        }
      }
      if (els.modesWrap && !els.modesWrap.children.length) {
        for (const m of res.modes || []) {
          const lbl = document.createElement("label");
          lbl.className = "ctrl-check";
          lbl.innerHTML = `<input type="checkbox" value="${m.id}" ${m.id === "v3.0_oracle" ? "checked" : ""} /> <span>${m.label}</span>`;
          lbl.querySelector("input").addEventListener("change", updateCountPreview);
          els.modesWrap.appendChild(lbl);
        }
      }
      if (els.explorersWrap && !els.explorersWrap.children.length) {
        const defaultExps = res.explorers || ["egocentric_frontier", "sweep_probe", "nbv_set_cover", "oracle_upper_bound"];
        for (const ex of defaultExps) {
          const lbl = document.createElement("label");
          lbl.className = "ctrl-check";
          lbl.innerHTML = `<input type="checkbox" value="${ex}" ${ex === "egocentric_frontier" ? "checked" : ""} /> <span>${ex}</span>`;
          lbl.querySelector("input").addEventListener("change", updateCountPreview);
          els.explorersWrap.appendChild(lbl);
        }
      }
    } catch (_err) {}
    updateCountPreview();
  }

  function renderStatus(st) {
    lastStatus = st || { state: "idle", completed: 0, total: 0, results: [] };
    if (onStatusChange) onStatusChange(lastStatus);

    const running = lastStatus.state === "running";
    if (els.btnStart) els.btnStart.disabled = running;
    if (els.btnStop) els.btnStop.disabled = !running;
    if (els.progressWrap) {
      els.progressWrap.classList.toggle("hidden", lastStatus.state === "idle" && !(lastStatus.results || []).length);
    }
    const pct = lastStatus.total > 0 ? Math.round((lastStatus.completed / lastStatus.total) * 100) : 0;
    if (els.progressBar) els.progressBar.style.width = `${pct}%`;
    if (els.progressText) {
      const lbl = lastStatus.current_label ? ` • ${lastStatus.current_label}` : "";
      els.progressText.textContent = `${lastStatus.state.toUpperCase()} — Run ${lastStatus.completed}/${lastStatus.total}${lbl}`;
    }
    if (els.progressTime) els.progressTime.textContent = `${Number(lastStatus.elapsed_s || 0).toFixed(1)} s`;
    if (els.errorBox) {
      els.errorBox.textContent = lastStatus.error || "";
      els.errorBox.classList.toggle("hidden", !lastStatus.error);
    }

    if (els.resultsTbody) {
      const rows = lastStatus.results || [];
      els.resultsTbody.innerHTML = rows
        .map(
          (r) => `
          <tr>
            <td>${r.label || r.run_id}</td>
            <td>${r.version_label || "—"}</td>
            <td>${r.nodes_discovered ?? "—"}/${r.gt_nodes ?? "—"}</td>
            <td>${r.edge_f1 !== undefined && r.edge_f1 !== null ? Number(r.edge_f1).toFixed(3) : "—"}</td>
            <td>${r.weighted_node_volume_recall !== undefined && r.weighted_node_volume_recall !== null ? Number(r.weighted_node_volume_recall).toFixed(3) : "—"}</td>
            <td>${r.explore_steps ?? "—"}</td>
            <td>${r.elapsed_s !== undefined ? `${Number(r.elapsed_s).toFixed(2)}s` : "—"}</td>
            <td>${r.total_collisions ?? 0}</td>
          </tr>`
        )
        .join("");
    }

    const canPost = !running && (lastStatus.results || []).length > 0;
    if (els.footerPost) els.footerPost.classList.toggle("hidden", !canPost);
    if (els.btnSave) els.btnSave.disabled = !lastStatus.has_unsaved_staging || !(els.suffixInput?.value || "").trim();
  }

  function startPolling() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const st = await apiFetch("/api/batch/status");
        renderStatus(st);
        if (st.state !== "running") {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      } catch (_err) {}
    }, 600);
  }

  async function startBatch() {
    const cfg = buildConfig();
    if (els.errorBox) els.errorBox.classList.add("hidden");
    try {
      const st = await apiFetch("/api/batch/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      renderStatus(st);
      startPolling();
    } catch (err) {
      if (els.errorBox) {
        els.errorBox.textContent = err.message || String(err);
        els.errorBox.classList.remove("hidden");
      }
    }
  }

  async function stopBatch() {
    try {
      const st = await apiFetch("/api/batch/stop", { method: "POST" });
      renderStatus(st);
    } catch (_err) {}
  }

  async function saveBatch() {
    const suffix = (els.suffixInput?.value || "").trim();
    if (!suffix) {
      if (els.errorBox) {
        els.errorBox.textContent = "Inserisci un suffisso obbligatorio per salvare il batch.";
        els.errorBox.classList.remove("hidden");
      }
      els.suffixInput?.focus();
      return;
    }
    try {
      const res = await apiFetch("/api/batch/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ suffix }),
      });
      if (els.suffixInput) els.suffixInput.value = "";
      const st = await apiFetch("/api/batch/status");
      renderStatus(st);
      if (onBatchSaved && res.suite) onBatchSaved(res.suite);
    } catch (err) {
      if (els.errorBox) {
        els.errorBox.textContent = err.message || String(err);
        els.errorBox.classList.remove("hidden");
      }
    }
  }

  async function discardBatch() {
    if (!confirm("Eliminare definitivamente questo batch non salvato?")) return;
    try {
      await apiFetch("/api/batch/discard", { method: "DELETE" });
      const st = await apiFetch("/api/batch/status");
      renderStatus(st);
    } catch (_err) {}
  }

  async function open() {
    modal.classList.remove("hidden");
    await loadPresets();
    try {
      const st = await apiFetch("/api/batch/status");
      renderStatus(st);
      if (st.state === "running") startPolling();
    } catch (_err) {}
  }

  function close() {
    modal.classList.add("hidden");
  }

  els.close?.addEventListener("click", close);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) close();
  });
  els.presetSel?.addEventListener("change", () => applyPreset(els.presetSel.value));
  els.kMaxSel?.addEventListener("change", updateCountPreview);
  [els.nobjInput, els.seedsInput, els.trialsInput, els.navK].forEach((el) =>
    el?.addEventListener("input", updateCountPreview)
  );
  els.backendsWrap?.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", updateCountPreview));
  els.suffixInput?.addEventListener("input", () => {
    if (els.btnSave) els.btnSave.disabled = !lastStatus.has_unsaved_staging || !els.suffixInput.value.trim();
  });
  els.btnStart?.addEventListener("click", startBatch);
  els.btnStop?.addEventListener("click", stopBatch);
  els.btnSave?.addEventListener("click", saveBatch);
  els.btnDiscard?.addEventListener("click", discardBatch);
  els.btnCharts?.addEventListener("click", () => {
    close();
    if (onOpenBatchCharts) onOpenBatchCharts(lastStatus.saved_suite_id || "__active_batch__");
  });

  return { open, close, getStatus: () => lastStatus };
}
