"""Async BatchRunnerManager executing multi-run benchmarks via ExperimentRunner into _staging/."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from v3.analytics import (
    BENCHMARK_MODES,
    aggregate_suite_analytics,
    analyze_single_run,
    classify_version_tag,
)
from v3.config import load_v3_config
from v3.experiment import ExperimentRunner
from v3.replay import ReplayStore
from v3.runtime import RunSpec

MODE_MAP: dict[str, dict[str, str]] = BENCHMARK_MODES


class BatchRunnerManager:
    """Runs configurable multi-run benchmarks in a background thread with staging & save/discard."""

    def __init__(self, runs_dir: Optional[str | Path] = None) -> None:
        cfg = load_v3_config()
        self._runs_dir = Path(runs_dir) if runs_dir is not None else (cfg.root_dir / cfg.benchmarks.runs_dir)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._state = "idle"  # "idle" | "running" | "finished" | "stopped" | "error"
        self._completed = 0
        self._total = 0
        self._current_label = ""
        self._t0: Optional[float] = None
        self._elapsed_s = 0.0
        self._results: list[dict[str, Any]] = []
        self._error = ""
        self._config: dict[str, Any] = {}
        self._staged_batch_dir: Optional[Path] = None
        self._staged_saved = False
        self._saved_suite_id: Optional[str] = None
        self._run_dirs: list[tuple[str, Path]] = []  # (run_id, dir_path)

    def get_presets(self) -> dict[str, Any]:
        """Return YAML presets from config/v3_benchmarks.yaml + available mode options."""
        cfg = load_v3_config()
        presets: list[dict[str, Any]] = []
        for name, scfg in cfg.benchmarks.suites.items():
            presets.append(
                {
                    "name": name,
                    "description": str(scfg.get("description", "")),
                    "backend": str(scfg.get("backend", "2d")),
                    "n_objects_list": [int(n) for n in scfg.get("n_objects_list", [2])],
                    "layout": str(scfg.get("layout", "default")),
                    "seeds": [int(s) for s in scfg.get("seeds", [0])],
                    "attempts": int(scfg.get("attempts", 1)),
                    "explorers": [str(e) for e in scfg.get("explorers", [scfg.get("explorer", "active_frontier")])],
                    "controller": str(scfg.get("controller", "clf_cbf")),
                    "kinematics": str(scfg.get("kinematics", "holonomic")),
                    "nav_k": int(scfg.get("nav_k", 3)),
                    "modes": [str(m) for m in (scfg.get("modes") or ["v3.0_oracle"])],
                    "max_visible_objects": (
                        int(scfg["max_visible_objects"])
                        if (scfg.get("max_visible_objects") is not None and int(scfg.get("max_visible_objects") or 0) > 0)
                        else None
                    ),
                    "occlusion_3d": bool(scfg.get("occlusion_3d", False)),
                }
            )
        return {
            "presets": presets,
            "modes": [{"id": k, "label": v["label"]} for k, v in MODE_MAP.items()],
            "explorers": [
                "egocentric_frontier",
                "sweep_probe",
                "nbv_set_cover",
                "oracle_upper_bound",
            ],
        }

    def _expand_specs(self, config: Mapping[str, Any]) -> list[RunSpec]:
        backends = [str(b) for b in (config.get("backends") or [config.get("backend", "2d")])]
        n_list = [int(n) for n in (config.get("n_objects_list") or [2])]
        layout = str(config.get("layout", "default"))
        seeds = [int(s) for s in (config.get("seeds") or [0])]
        trials = max(1, int(config.get("trials", config.get("attempts", 1))))
        explorers = [str(e) for e in (config.get("explorers") or ["active_frontier"])]
        controller = str(config.get("controller", "clf_cbf"))
        kinematics = str(config.get("kinematics", "holonomic"))
        modes = [str(m) for m in (config.get("modes") or ["v3.0_oracle"])]
        occlusion_3d = bool(config.get("occlusion_3d", False))
        raw_kmax = config.get("max_visible_objects", None)
        k_max: Optional[int] = None
        if raw_kmax is not None and str(raw_kmax).strip().lower() not in ("", "none", "null"):
            ki = int(raw_kmax)
            if ki > 0:
                k_max = max(2, ki)
        nav_k = max(0, int(config.get("nav_k", 3)))
        nav_mode = "none" if nav_k == 0 else "chained"

        specs: list[RunSpec] = []
        for backend in backends:
            if backend not in ("2d", "panda3d"):
                continue
            for n_obj in n_list:
                eff_n = min(3, max(2, n_obj)) if backend == "panda3d" else min(10, max(2, n_obj))
                for exp in explorers:
                    for mode_id in modes:
                        md = MODE_MAP.get(mode_id)
                        if md is None:
                            raise ValueError(f"Modalità batch non valida: {mode_id}")
                        if exp == "oracle_upper_bound" and md["pose_source"] == "odom":
                            continue
                        for seed in seeds:
                            for att in range(trials):
                                occ = bool(occlusion_3d and backend == "panda3d")
                                k_sfx = f"_k{k_max}" if k_max is not None else ""
                                lbl = f"{backend}_{eff_n}obj_{exp}_{mode_id}{k_sfx}_s{seed}"
                                if att > 0:
                                    lbl += f"_a{att}"
                                specs.append(
                                    RunSpec(
                                        backend=backend,
                                        n_objects=eff_n,
                                        layout=layout,
                                        seed=seed,
                                        attempt=att,
                                        explorer=exp,
                                        controller=controller,
                                        kinematics=kinematics,
                                        occlusion_3d=occ,
                                        pose_source=md["pose_source"],
                                        geometry_source=md["geometry_source"],
                                        odom_profile=md["odom_profile"],
                                        noise_profile=md.get("noise_profile", "none"),
                                        filter_mode=md.get("filter_mode", "none"),
                                        max_visible_objects=k_max,
                                        nav_mode=nav_mode,
                                        nav_k=nav_k,
                                        label=lbl,
                                    )
                                )
        return specs

    def _has_unsaved_staging(self) -> bool:
        return bool(
            self._staged_batch_dir is not None
            and not self._staged_saved
            and self._staged_batch_dir.is_dir()
        )

    def start(self, config: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._state == "running":
                raise ValueError("Un batch è già in esecuzione.")
            specs = self._expand_specs(config or {})
            if not specs:
                raise ValueError("Nessuna run valida generata dalla configurazione batch.")
            self._discard_locked()

            ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
            staging_root = ReplayStore(runs_dir=self._runs_dir).staging_dir
            batch_dir = staging_root / f"batch_{ts}"
            batch_dir.mkdir(parents=True, exist_ok=True)

            self._stop_event.clear()
            self._state = "running"
            self._completed = 0
            self._total = len(specs)
            self._current_label = specs[0].label or ""
            self._t0 = time.perf_counter()
            self._elapsed_s = 0.0
            self._results = []
            self._error = ""
            self._config = dict(config or {})
            self._staged_batch_dir = batch_dir
            self._staged_saved = False
            self._saved_suite_id = None
            self._run_dirs = []

            def _worker() -> None:
                runner = ExperimentRunner(runs_dir=batch_dir)
                try:
                    for idx, sp in enumerate(specs):
                        if self._stop_event.is_set():
                            with self._lock:
                                self._state = "stopped"
                                self._elapsed_s = round(time.perf_counter() - (self._t0 or time.perf_counter()), 3)
                            return
                        with self._lock:
                            self._current_label = sp.label or f"run_{idx + 1}"
                        summary = runner.run_single(sp, save_replay=True)
                        v_tag, v_lbl = classify_version_tag(sp.to_dict())
                        rid = str(summary.get("run_id") or "")
                        rdir = batch_dir / rid
                        row = {
                            "run_id": rid,
                            "label": summary.get("label", sp.label),
                            "version_tag": v_tag,
                            "version_label": v_lbl,
                            "backend": summary.get("backend"),
                            "n_objects": summary.get("n_objects"),
                            "explorer": summary.get("explorer"),
                            "seed": summary.get("seed"),
                            "nodes_discovered": summary.get("nodes_discovered"),
                            "gt_nodes": summary.get("gt_nodes"),
                            "edge_f1": summary.get("edge_f1"),
                            "weighted_node_volume_recall": summary.get("weighted_node_volume_recall"),
                            "explore_steps": summary.get("explore_steps"),
                            "elapsed_s": summary.get("elapsed_s"),
                            "total_collisions": summary.get("total_collisions"),
                            "nav_success_rate": summary.get("nav_success_rate"),
                            "max_odom_drift_m": summary.get("max_odom_drift_m"),
                            "semantic_wall_err_mean_m": summary.get("semantic_wall_err_mean_m"),
                        }
                        with self._lock:
                            self._results.append(row)
                            if rid and rdir.is_dir():
                                self._run_dirs.append((rid, rdir))
                            self._completed = idx + 1
                            self._elapsed_s = round(time.perf_counter() - (self._t0 or time.perf_counter()), 3)

                    with self._lock:
                        self._state = "stopped" if self._stop_event.is_set() else "finished"
                        self._current_label = ""
                        self._elapsed_s = round(time.perf_counter() - (self._t0 or time.perf_counter()), 3)
                except Exception as exc:
                    with self._lock:
                        self._state = "error"
                        self._error = str(exc)
                        self._elapsed_s = round(time.perf_counter() - (self._t0 or time.perf_counter()), 3)

            self._thread = threading.Thread(target=_worker, name="v3-web-batch", daemon=True)
            self._thread.start()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = self._elapsed_s
            if self._state == "running" and self._t0 is not None:
                elapsed = round(time.perf_counter() - self._t0, 3)
            return {
                "state": self._state,
                "completed": int(self._completed),
                "total": int(self._total),
                "current_label": self._current_label,
                "elapsed_s": elapsed,
                "results": list(self._results),
                "error": self._error,
                "has_unsaved_staging": self._has_unsaved_staging(),
                "saved_suite_id": self._saved_suite_id,
                "config": dict(self._config),
            }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=1.0)
        return self.get_status()

    def save_batch(self, suffix: str) -> dict[str, Any]:
        with self._lock:
            if self._state == "running":
                raise ValueError("Attendi la fine del batch prima di salvare.")
            bdir = self._staged_batch_dir
            if bdir is None or self._staged_saved or not bdir.is_dir():
                raise ValueError("Nessun batch in staging da salvare.")
            store = ReplayStore(runs_dir=self._runs_dir)
            suite_manifest = store.commit_staged_suite(
                bdir,
                suffix,
                suite_meta={
                    "suite_name": str(self._config.get("preset") or "web_batch"),
                    "description": str(self._config.get("description") or ""),
                    "elapsed_s": self._elapsed_s,
                    "config": self._config,
                },
            )
            self._staged_saved = True
            self._staged_batch_dir = None
            self._saved_suite_id = suite_manifest["suite_id"]
            self._run_dirs = [
                (str(r["run_id"]), self._runs_dir / str(r["run_id"]))
                for r in suite_manifest.get("runs", ())
                if r.get("run_id")
            ]
        return {"ok": True, "suite": suite_manifest}

    def _discard_locked(self) -> bool:
        bdir = self._staged_batch_dir
        saved = self._staged_saved
        self._staged_batch_dir = None
        self._staged_saved = False
        self._run_dirs = []
        self._results = []
        self._completed = 0
        self._total = 0
        self._current_label = ""
        self._error = ""
        self._elapsed_s = 0.0
        self._saved_suite_id = None
        self._state = "idle"
        if bdir is not None and not saved and bdir.exists():
            try:
                return ReplayStore(runs_dir=self._runs_dir).discard_staged_path(bdir)
            except Exception:
                return False
        return False

    def discard_batch(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=5.0)
        with self._lock:
            deleted = self._discard_locked()
        return {"ok": True, "discarded": bool(deleted)}

    def get_batch_analytics(self) -> dict[str, Any]:
        with self._lock:
            dirs_copy = list(self._run_dirs)
            meta = {
                "suite_id": self._saved_suite_id or "__active_batch__",
                "label": self._saved_suite_id or "Batch Corrente (staging)",
                "state": self._state,
                "elapsed_s": self._elapsed_s,
            }
        run_analytics = []
        for _rid, rdir in dirs_copy:
            mf = rdir / "manifest.json"
            if not mf.is_file():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                evs = ReplayStore.load_events_from_dir(rdir, m, subtask_id="explore")
                run_analytics.append(analyze_single_run(m, events=evs))
            except Exception:
                continue
        return aggregate_suite_analytics(run_analytics, suite_meta=meta)

    def close(self) -> None:
        with self._lock:
            self._stop_event.set()
            thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=3.0)
        with self._lock:
            self._discard_locked()
