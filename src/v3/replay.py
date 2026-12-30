"""Sub-task-aware compressed Replay recorder & store (manifest.json + events.jsonl.gz)."""

from __future__ import annotations

import gzip
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from v3.adapters.sim2d_env import Sim2DEnv
from v3.config import load_v3_config
from v3.graph import StateGraph
from v3.runtime import deserialize_obstacles
from v3.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    Pose2D,
    Relation,
    RoomBounds,
    View,
    make_wall,
    wrap_angle,
)

SCHEMA_VERSION = "v3.1-replay"
_TS_PREFIX_RE = re.compile(r"^(\d{8}_\d{6}(?:_\d{2})?)__")


def slugify_label(label: Optional[str]) -> str:
    if not label:
        return "run"
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip()).strip("_").lower()
    return s[:48] or "run"


def validate_suffix(suffix: Optional[str]) -> str:
    """Validate mandatory non-empty user suffix for saving/renaming runs & suites."""
    clean = (suffix or "").strip()
    if not clean:
        raise ValueError("Il suffisso è obbligatorio.")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean).strip("_")
    if not slug:
        raise ValueError("Il suffisso deve contenere almeno un carattere alfanumerico.")
    return clean


def make_run_id(runs_dir: Path, label: Optional[str] = None, now: Optional[datetime] = None) -> tuple[str, str]:
    """Generate unique chronological `YYYYMMDD_HHMMSS__<slug>` run_id."""
    dt = now or datetime.now(timezone.utc).astimezone()
    ts = dt.strftime("%Y%m%d_%H%M%S")
    suffix = slugify_label(label)
    cand = f"{ts}__{suffix}"
    if not (runs_dir / cand).exists():
        return cand, ts
    for idx in range(1, 100):
        c2 = f"{ts}_{idx:02d}__{suffix}"
        if not (runs_dir / c2).exists():
            return c2, f"{ts}_{idx:02d}"
    return f"{ts}_99__{suffix}", f"{ts}_99"


def make_suite_id(suites_dir: Path, suffix: str, now: Optional[datetime] = None) -> tuple[str, str]:
    """Generate unique chronological `YYYYMMDD_HHMMSS__<slug>` suite_id."""
    dt = now or datetime.now(timezone.utc).astimezone()
    ts = dt.strftime("%Y%m%d_%H%M%S")
    slug = slugify_label(suffix)
    cand = f"{ts}__{slug}"
    if not (suites_dir / f"{cand}.json").exists():
        return cand, ts
    for idx in range(1, 100):
        c2 = f"{ts}_{idx:02d}__{slug}"
        if not (suites_dir / f"{c2}.json").exists():
            return c2, f"{ts}_{idx:02d}"
    return f"{ts}_99__{slug}", f"{ts}_99"


class ReplayRecorder:
    """Writes adaptive-sampled lossless-event replay logs partitioned by subtask."""

    def __init__(
        self,
        runs_dir: str | Path,
        spec: Mapping[str, Any],
        world: Mapping[str, Any],
        label: Optional[str] = None,
        suite_id: Optional[str] = None,
        pos_delta_m: Optional[float] = None,
        angle_delta_deg: Optional[float] = None,
        max_step_gap: Optional[int] = None,
    ) -> None:
        cfg_w = load_v3_config().web
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.label = (label or "").strip() or None
        self.run_id, self.timestamp = make_run_id(self.runs_dir, self.label)
        self.run_dir = self.runs_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.suite_id = suite_id
        self.spec = dict(spec)
        self.world = dict(world)

        self.pos_delta_m = float(cfg_w.replay_pos_delta_m if pos_delta_m is None else pos_delta_m)
        self.angle_delta_rad = math.radians(
            float(cfg_w.replay_angle_delta_deg if angle_delta_deg is None else angle_delta_deg)
        )
        self.max_step_gap = int(cfg_w.replay_max_step_gap if max_step_gap is None else max_step_gap)

        self._events_path = self.run_dir / "events.jsonl.gz"
        self._fh = gzip.open(self._events_path, "wt", encoding="utf-8")
        self._event_count = 0
        self._subtasks: list[dict[str, Any]] = []
        self._active_subtask: Optional[dict[str, Any]] = None
        self._last_saved_pose: Optional[tuple[float, float, float]] = None
        self._last_saved_step: int = -1
        self._last_saved_node: Optional[int] = None
        self._created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    def _emit(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._event_count += 1
        if self._active_subtask is not None and record.get("type") == "frame":
            self._active_subtask["frame_count"] += 1

    def begin_subtask(
        self,
        subtask_id: str,
        kind: str,
        title: str,
        initial_checkpoint: Mapping[str, Any],
        src_node: Optional[int] = None,
        dst_node: Optional[int] = None,
        src_letter: Optional[str] = None,
        dst_letter: Optional[str] = None,
    ) -> None:
        if self._active_subtask is not None:
            self.end_subtask({})
        self._last_saved_pose = None
        self._last_saved_step = -1
        self._last_saved_node = None
        if self._fh.closed:
            self._fh = gzip.open(self._events_path, "at", encoding="utf-8")
        self._active_subtask = {
            "id": str(subtask_id),
            "kind": str(kind),
            "title": str(title),
            "src_node": src_node,
            "dst_node": dst_node,
            "src_letter": src_letter,
            "dst_letter": dst_letter,
            "event_start": int(self._event_count),
            "event_end": int(self._event_count),
            "frame_count": 0,
            "initial_checkpoint": dict(initial_checkpoint),
            "metrics": {},
        }

    def will_record_frame(
        self,
        step: int,
        pose: Sequence[float],
        current_node: Optional[int],
        *,
        collided: bool = False,
        force: bool = False,
    ) -> bool:
        """Fast predicate matching `record_frame` keep logic so callers skip expensive scans."""
        if force or collided or (current_node != self._last_saved_node):
            return True
        if self._last_saved_pose is None:
            return True
        px, py, pth = float(pose[0]), float(pose[1]), float(pose[2])
        dx = px - self._last_saved_pose[0]
        dy = py - self._last_saved_pose[1]
        dth = abs(wrap_angle(pth - self._last_saved_pose[2]))
        gap = int(step) - self._last_saved_step
        return math.hypot(dx, dy) >= self.pos_delta_m or dth >= self.angle_delta_rad or gap >= self.max_step_gap

    def record_frame(
        self,
        step: int,
        pose: Sequence[float],
        current_node: Optional[int],
        current_letter: str,
        visible: Sequence[str],
        phase: str,
        *,
        collided: bool = False,
        potential: Optional[float] = None,
        min_clearance: Optional[float] = None,
        controller_phase: str = "",
        planned_path: Optional[Sequence[int]] = None,
        frontier_candidates: Optional[Sequence[Sequence[float]]] = None,
        odom_pose_world: Optional[Sequence[float]] = None,
        drift_m: Optional[float] = None,
        semantic_wall_err_m: Optional[float] = None,
        range_scan: Optional[Mapping[str, Any]] = None,
        visual_obs: Optional[Mapping[str, Any]] = None,
        force: bool = False,
    ) -> bool:
        px, py, pth = float(pose[0]), float(pose[1]), float(pose[2])
        keep = force or collided or (current_node != self._last_saved_node)
        if not keep and self._last_saved_pose is not None:
            dx = px - self._last_saved_pose[0]
            dy = py - self._last_saved_pose[1]
            dth = abs(wrap_angle(pth - self._last_saved_pose[2]))
            gap = step - self._last_saved_step
            if math.hypot(dx, dy) >= self.pos_delta_m or dth >= self.angle_delta_rad or gap >= self.max_step_gap:
                keep = True
        else:
            keep = True
        if not keep:
            return False

        self._last_saved_pose = (px, py, pth)
        self._last_saved_step = int(step)
        self._last_saved_node = current_node
        rec: dict[str, Any] = {
            "type": "frame",
            "subtask": self._active_subtask["id"] if self._active_subtask else "",
            "step": int(step),
            "pose": [round(px, 4), round(py, 4), round(pth, 4)],
            "node": current_node,
            "letter": current_letter,
            "visible": list(visible),
            "phase": str(phase),
            "collided": bool(collided),
        }
        if potential is not None:
            rec["potential"] = round(float(potential), 4)
        if min_clearance is not None and math.isfinite(min_clearance):
            rec["min_clearance"] = round(float(min_clearance), 4)
        if controller_phase:
            rec["controller_phase"] = controller_phase
        if planned_path is not None:
            rec["planned_path"] = [int(n) for n in planned_path]
        if frontier_candidates is not None:
            rec["frontier_candidates"] = [[round(float(c[0]), 3), round(float(c[1]), 3)] for c in frontier_candidates[:8]]
        if odom_pose_world is not None:
            rec["odom_pose_world"] = [
                round(float(odom_pose_world[0]), 4),
                round(float(odom_pose_world[1]), 4),
                round(float(odom_pose_world[2]), 4),
            ]
        if drift_m is not None and math.isfinite(drift_m):
            rec["drift_m"] = round(float(drift_m), 4)
        if semantic_wall_err_m is not None and math.isfinite(semantic_wall_err_m):
            rec["semantic_wall_err_m"] = round(float(semantic_wall_err_m), 4)
        if range_scan is not None:
            rec["range_scan"] = dict(range_scan)
        if visual_obs is not None:
            rec["visual_obs"] = dict(visual_obs)
        self._emit(rec)
        return True

    def record_graph_delta(
        self,
        step: int,
        *,
        node: Optional[Mapping[str, Any]] = None,
        edge: Optional[Mapping[str, Any]] = None,
        node_id: Optional[int] = None,
        node_meta: Optional[Mapping[str, Any]] = None,
        edge_key: Optional[str] = None,
        crossing: Optional[Mapping[str, Any]] = None,
    ) -> None:
        rec: dict[str, Any] = {
            "type": "graph_delta",
            "subtask": self._active_subtask["id"] if self._active_subtask else "",
            "step": int(step),
        }
        if node is not None:
            rec["node"] = dict(node)
        if edge is not None:
            rec["edge"] = dict(edge)
        if node_id is not None and node_meta is not None:
            rec["node_id"] = int(node_id)
            rec["node_meta"] = dict(node_meta)
        if edge_key is not None and crossing is not None:
            rec["edge_key"] = str(edge_key)
            rec["crossing"] = dict(crossing)
        self._emit(rec)

    def record_graph_update(
        self,
        step: int,
        graph: Mapping[str, Any],
        node_meta: Mapping[str, Any],
        edge_crossings: Mapping[str, Any],
    ) -> None:
        self._emit(
            {
                "type": "graph_update",
                "subtask": self._active_subtask["id"] if self._active_subtask else "",
                "step": int(step),
                "graph": dict(graph),
                "node_meta": dict(node_meta),
                "edge_crossings": dict(edge_crossings),
            }
        )

    def record_reasoning(
        self,
        step: int,
        phase: str,
        message: str,
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._emit(
            {
                "type": "reasoning",
                "subtask": self._active_subtask["id"] if self._active_subtask else "",
                "step": int(step),
                "phase": str(phase),
                "message": str(message),
                "details": dict(details) if details else {},
            }
        )

    def record_transition(
        self,
        step: int,
        src: int,
        dst: int,
        src_letter: str,
        dst_letter: str,
        kind: str,
        wall: Sequence[str],
        pose: Sequence[float],
    ) -> None:
        self._emit(
            {
                "type": "transition",
                "subtask": self._active_subtask["id"] if self._active_subtask else "",
                "step": int(step),
                "from": int(src),
                "to": int(dst),
                "from_letter": src_letter,
                "to_letter": dst_letter,
                "kind": str(kind),
                "wall": list(wall),
                "pose": [round(float(pose[0]), 4), round(float(pose[1]), 4), round(float(pose[2]), 4)],
            }
        )

    def end_subtask(self, metrics: Mapping[str, Any]) -> None:
        if self._active_subtask is None:
            return
        self._active_subtask["event_end"] = int(self._event_count)
        self._active_subtask["metrics"] = dict(metrics)
        self._subtasks.append(self._active_subtask)
        self._active_subtask = None

    def flush_manifest(
        self,
        summary: Mapping[str, Any],
        gt_comparison: Optional[Mapping[str, Any]] = None,
        final_graph: Optional[Mapping[str, Any]] = None,
        final_node_meta: Optional[Mapping[str, Any]] = None,
        final_edge_crossings: Optional[Mapping[str, Any]] = None,
        discovery_curve: Optional[Sequence[Mapping[str, Any]]] = None,
        elapsed_s: Optional[float] = None,
        version_tag: Optional[str] = None,
        final_empirical_walls: Optional[Mapping[str, Any]] = None,
        final_pose: Optional[Sequence[float]] = None,
        final_odom_pose_world: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Close the current gzip member so readers see a valid .gz file, and atomically write manifest.json.

        Subsequent calls to ``begin_subtask`` reopen ``events.jsonl.gz`` in append mode
        (concatenated gzip members, natively supported by Python's ``gzip`` module).
        """
        if self._active_subtask is not None:
            self.end_subtask({})
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
        eff_summary = dict(summary)
        if elapsed_s is not None and "elapsed_s" not in eff_summary:
            eff_summary["elapsed_s"] = round(float(elapsed_s), 3)
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "label": self.label or self.run_id,
            "timestamp": self.timestamp,
            "created_at": self._created_at,
            "suite_id": self.suite_id,
            "spec": self.spec,
            "world": self.world,
            "gt_comparison": None if gt_comparison is None else dict(gt_comparison),
            "summary": eff_summary,
            "subtasks": list(self._subtasks),
            "event_count": int(self._event_count),
            "events_file": "events.jsonl.gz",
            "final_graph": None if final_graph is None else dict(final_graph),
            "final_node_meta": None if final_node_meta is None else dict(final_node_meta),
            "final_edge_crossings": None if final_edge_crossings is None else dict(final_edge_crossings),
        }
        if discovery_curve is not None:
            manifest["discovery_curve"] = [dict(pt) for pt in discovery_curve]
        if elapsed_s is not None:
            manifest["elapsed_s"] = round(float(elapsed_s), 3)
        elif "elapsed_s" in eff_summary:
            manifest["elapsed_s"] = round(float(eff_summary["elapsed_s"]), 3)
        if version_tag is not None:
            manifest["version_tag"] = str(version_tag)
        if final_empirical_walls is not None:
            manifest["final_empirical_walls"] = dict(final_empirical_walls)
        if final_pose is not None and len(final_pose) >= 3:
            manifest["final_pose"] = [round(float(final_pose[0]), 4), round(float(final_pose[1]), 4), round(float(final_pose[2]), 4)]
        if final_odom_pose_world is not None and len(final_odom_pose_world) >= 3:
            manifest["final_odom_pose_world"] = [
                round(float(final_odom_pose_world[0]), 4),
                round(float(final_odom_pose_world[1]), 4),
                round(float(final_odom_pose_world[2]), 4),
            ]
        tmp_path = self.run_dir / "manifest.json.tmp"
        tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_path.replace(self.run_dir / "manifest.json")
        return manifest

    def finalize(
        self,
        summary: Mapping[str, Any],
        gt_comparison: Optional[Mapping[str, Any]] = None,
        final_graph: Optional[Mapping[str, Any]] = None,
        final_node_meta: Optional[Mapping[str, Any]] = None,
        final_edge_crossings: Optional[Mapping[str, Any]] = None,
        discovery_curve: Optional[Sequence[Mapping[str, Any]]] = None,
        elapsed_s: Optional[float] = None,
        version_tag: Optional[str] = None,
        final_empirical_walls: Optional[Mapping[str, Any]] = None,
        final_pose: Optional[Sequence[float]] = None,
        final_odom_pose_world: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        return self.flush_manifest(
            summary=summary,
            gt_comparison=gt_comparison,
            final_graph=final_graph,
            final_node_meta=final_node_meta,
            final_edge_crossings=final_edge_crossings,
            discovery_curve=discovery_curve,
            elapsed_s=elapsed_s,
            version_tag=version_tag,
            final_empirical_walls=final_empirical_walls,
            final_pose=final_pose,
            final_odom_pose_world=final_odom_pose_world,
        )

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def rebuild_graph_from_dict(graph_dict: Mapping[str, Any]) -> StateGraph:
    """Reconstruct an O(1) StateGraph object from serialized manifest graph dict."""
    g = StateGraph()
    id_map: dict[int, int] = {}
    for nd in sorted(graph_dict.get("nodes", ()), key=lambda d: int(d["id"])):
        vw_d = nd.get("view", {})
        vis = frozenset(vw_d.get("visible", ()))
        rels = frozenset(Relation(str(r[0]), str(r[1]), str(r[2])) for r in vw_d.get("relations", ()))
        new_id = g.add_node(View(vis, rels))
        id_map[int(nd["id"])] = int(new_id)
        if nd.get("letter"):
            g._letter_cache[new_id] = str(nd["letter"])
    for ed in graph_dict.get("edges", ()):
        u = id_map.get(int(ed["u"]))
        v = id_map.get(int(ed["v"]))
        if u is None or v is None:
            continue
        walls = ed.get("walls") or []
        kinds = ed.get("kinds") or ["trans"]
        kind0 = str(kinds[0])
        if walls:
            for w in walls:
                wo = make_wall(str(w[0]), str(w[1]), str(w[2]) if len(w) > 2 else "")
                g.link(u, v, wo, kind0, sign=0, category=ed.get("category"))
        else:
            zu, zv = g.view_of(u), g.view_of(v)
            from v3.walls import deduce_walls

            ded = deduce_walls(zu, zv, kind0, sign=0)
            if ded.walls:
                g.link(u, v, ded.walls[0], kind0, sign=0, category=ded.edge_category)
        info = g.edge(u, v)
        if info is not None and ed.get("traversals") is not None:
            info.traversals = int(ed["traversals"])
    return g


def reconstruct_env_for_replay(manifest: Mapping[str, Any]) -> Sim2DEnv:
    """Create a lightweight Sim2DEnv from a saved manifest world (no Panda3D needed)."""
    w = manifest["world"]
    objects = {k: (float(v[0]), float(v[1])) for k, v in w["objects"].items()}
    sc_d = w["sensor_config"]
    sc = ConeSensorConfig(r_min=float(sc_d["r_min"]), r_max=float(sc_d["r_max"]), alpha=float(sc_d["alpha"]))
    obs = deserialize_obstacles(w.get("obstacles", ()))
    rb_d = w.get("room_bounds")
    rb = (
        None
        if rb_d is None
        else RoomBounds(
            min_x=float(rb_d["min_x"]),
            max_x=float(rb_d["max_x"]),
            min_y=float(rb_d["min_y"]),
            max_y=float(rb_d["max_y"]),
        )
    )
    sp = Pose2D(0.0, 0.0, 0.0)
    if manifest.get("subtasks"):
        p0 = manifest["subtasks"][0].get("initial_checkpoint", {}).get("pose")
        if p0 and len(p0) >= 3:
            sp = Pose2D(float(p0[0]), float(p0[1]), float(p0[2]))
    kin = str(manifest.get("spec", {}).get("kinematics", "holonomic"))
    env = Sim2DEnv(
        world=objects,
        sensor_config=sc,
        start_pose=sp,
        kinematics="diff_drive" if kin == "diff_drive" else "holonomic",
        obstacles=obs,
        room_bounds=rb,
    )
    env.robot_radius_override = float(w.get("robot_radius", env.robot_radius))  # type: ignore[attr-defined]
    return env


class ReplayStore:
    """Manages saved replay runs, suites, and temporary staging on disk."""

    def __init__(self, runs_dir: Optional[str | Path] = None) -> None:
        cfg = load_v3_config()
        self.runs_dir = Path(runs_dir) if runs_dir is not None else (cfg.root_dir / cfg.benchmarks.runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def staging_dir(self) -> Path:
        p = self.runs_dir / "_staging"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def suites_dir(self) -> Path:
        p = self.runs_dir / "_suites"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _validate_id(self, entity_id: str, kind: str = "run_id") -> str:
        eid = str(entity_id or "").strip()
        if not eid or "/" in eid or "\\" in eid or ".." in eid or eid.startswith("_"):
            raise ValueError(f"{kind} non valido: {entity_id}")
        return eid

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.runs_dir.is_dir():
            return out
        for child in self.runs_dir.iterdir():
            if not child.is_dir() or child.name.startswith("_"):
                continue
            mf = child / "manifest.json"
            if not mf.is_file():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            ev_path = child / str(m.get("events_file", "events.jsonl.gz"))
            out.append(
                {
                    "run_id": m.get("run_id", child.name),
                    "label": m.get("label", child.name),
                    "timestamp": m.get("timestamp", ""),
                    "created_at": m.get("created_at", ""),
                    "suite_id": m.get("suite_id"),
                    "version_tag": m.get("version_tag"),
                    "elapsed_s": m.get("elapsed_s", (m.get("summary") or {}).get("elapsed_s")),
                    "spec": m.get("spec", {}),
                    "summary": m.get("summary", {}),
                    "subtasks_count": len(m.get("subtasks", ())),
                    "size_kb": round(ev_path.stat().st_size / 1024.0, 1) if ev_path.is_file() else 0.0,
                }
            )
        out.sort(key=lambda d: (d.get("timestamp", ""), d.get("created_at", ""), d.get("run_id", "")), reverse=True)
        return out

    def list_suites(self) -> list[dict[str, Any]]:
        sdir = self.runs_dir / "_suites"
        if not sdir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for mf in sorted(sdir.glob("*.json"), reverse=True):
            try:
                out.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                continue
        out.sort(key=lambda d: (d.get("timestamp", ""), d.get("created_at", ""), d.get("suite_id", "")), reverse=True)
        return out

    def load_suite(self, suite_id: str) -> dict[str, Any]:
        sid = self._validate_id(suite_id, kind="suite_id")
        sf = self.runs_dir / "_suites" / f"{sid}.json"
        if not sf.is_file():
            raise FileNotFoundError(f"Suite non trovata: {sid}")
        return json.loads(sf.read_text(encoding="utf-8"))

    def load_manifest(self, run_id: str) -> dict[str, Any]:
        rid = self._validate_id(run_id, kind="run_id")
        mf = self.runs_dir / rid / "manifest.json"
        if not mf.is_file():
            raise FileNotFoundError(f"Replay run non trovata: {rid}")
        return json.loads(mf.read_text(encoding="utf-8"))

    def load_subtask(self, run_id: str, subtask_id: str) -> dict[str, Any]:
        manifest = self.load_manifest(run_id)
        st = next((s for s in manifest.get("subtasks", ()) if s["id"] == subtask_id), None)
        if st is None:
            raise ValueError(f"Subtask '{subtask_id}' non trovato in run '{run_id}'.")
        ev_start = int(st["event_start"])
        ev_end = int(st["event_end"])
        ev_path = self.runs_dir / run_id / str(manifest.get("events_file", "events.jsonl.gz"))
        events: list[dict[str, Any]] = []
        with gzip.open(ev_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx < ev_start:
                    continue
                if idx >= ev_end:
                    break
                events.append(json.loads(line))
        return {
            "run_id": manifest["run_id"],
            "label": manifest["label"],
            "timestamp": manifest["timestamp"],
            "suite_id": manifest.get("suite_id"),
            "spec": manifest["spec"],
            "world": manifest["world"],
            "gt_comparison": manifest.get("gt_comparison"),
            "subtask": st,
            "initial_checkpoint": st["initial_checkpoint"],
            "events": events,
        }

    def load_run_events(self, run_id: str, subtask_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Read all events (or a single subtask's events) for a saved run."""
        manifest = self.load_manifest(run_id)
        return self.load_events_from_dir(self.runs_dir / manifest["run_id"], manifest, subtask_id=subtask_id)

    @staticmethod
    def load_events_from_dir(
        run_dir: Path,
        manifest: Mapping[str, Any],
        subtask_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        ev_path = run_dir / str(manifest.get("events_file", "events.jsonl.gz"))
        if not ev_path.is_file():
            return []
        ev_start, ev_end = 0, None
        if subtask_id is not None:
            st = next((s for s in manifest.get("subtasks", ()) if s["id"] == subtask_id), None)
            if st is None:
                return []
            ev_start = int(st["event_start"])
            ev_end = int(st["event_end"])
        events: list[dict[str, Any]] = []
        with gzip.open(ev_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx < ev_start:
                    continue
                if ev_end is not None and idx >= ev_end:
                    break
                events.append(json.loads(line))
        return events

    def commit_staged_run(
        self,
        staged_dir: str | Path,
        suffix: str,
        suite_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Move a staged run into `runs_dir` with chronological `<YYYYMMDD_HHMMSS>__<slug>` name."""
        clean_suffix = validate_suffix(suffix)
        src = Path(staged_dir)
        mf_path = src / "manifest.json"
        if not mf_path.is_file():
            raise FileNotFoundError(f"Manifest di staging non trovato in: {src}")
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        new_id, ts = make_run_id(self.runs_dir, clean_suffix)
        dst = self.runs_dir / new_id

        manifest["run_id"] = new_id
        manifest["label"] = clean_suffix
        manifest["timestamp"] = ts
        if suite_id is not None:
            manifest["suite_id"] = suite_id
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.move(str(src), str(dst))
        return {
            "run_id": new_id,
            "label": clean_suffix,
            "timestamp": ts,
            "suite_id": manifest.get("suite_id"),
            "manifest": manifest,
        }

    def discard_staged_path(self, path: str | Path) -> bool:
        """Delete a staged run or batch directory strictly inside `_staging/`."""
        target = Path(path).resolve()
        staging_root = (self.runs_dir / "_staging").resolve()
        if target == staging_root or staging_root not in target.parents:
            raise ValueError(f"Percorso fuori da _staging/: {path}")
        if not target.exists():
            return False
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return True

    def commit_staged_suite(
        self,
        staged_batch_dir: str | Path,
        suffix: str,
        suite_meta: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Commit a staged batch directory as a suite in `_suites/` and move member runs to `runs_dir`."""
        clean_suffix = validate_suffix(suffix)
        src_root = Path(staged_batch_dir)
        if not src_root.is_dir():
            raise FileNotFoundError(f"Directory batch staging non trovata: {src_root}")
        sdir = self.suites_dir
        suite_id, ts = make_suite_id(sdir, clean_suffix)
        slug = slugify_label(clean_suffix)

        staged_runs: list[Path] = sorted(
            [p for p in src_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()],
            key=lambda p: p.name,
        )
        committed_runs: list[dict[str, Any]] = []
        for idx, rdir in enumerate(staged_runs, start=1):
            mf_path = rdir / "manifest.json"
            manifest = json.loads(mf_path.read_text(encoding="utf-8"))
            r_label = str(manifest.get("label") or f"{clean_suffix}_{idx:02d}")
            run_id = f"{ts}__{slug}_{idx:02d}"
            if (self.runs_dir / run_id).exists():
                for extra in range(1, 100):
                    cand = f"{ts}__{slug}_{idx:02d}_{extra:02d}"
                    if not (self.runs_dir / cand).exists():
                        run_id = cand
                        break
            manifest["run_id"] = run_id
            manifest["label"] = r_label
            manifest["timestamp"] = ts
            manifest["suite_id"] = suite_id
            mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            shutil.move(str(rdir), str(self.runs_dir / run_id))

            sm = dict(manifest.get("summary") or {})
            sm["run_id"] = run_id
            sm["label"] = r_label
            sm["timestamp"] = ts
            sm["suite_id"] = suite_id
            committed_runs.append(sm)

        meta = dict(suite_meta or {})
        suite_manifest: dict[str, Any] = {
            "suite_id": suite_id,
            "label": clean_suffix,
            "suite_label": clean_suffix,
            "suite_name": str(meta.get("suite_name") or "web_batch"),
            "description": str(meta.get("description") or ""),
            "timestamp": ts,
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "elapsed_s": round(float(meta.get("elapsed_s", 0.0)), 3),
            "config": dict(meta.get("config") or {}),
            "n_runs": len(committed_runs),
            "runs": committed_runs,
        }
        (sdir / f"{suite_id}.json").write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
        try:
            self.discard_staged_path(src_root)
        except Exception:
            pass
        return suite_manifest

    def delete_run(self, run_id: str) -> dict[str, Any]:
        """Delete a saved run directory and prune references from any suite manifests."""
        rid = self._validate_id(run_id, kind="run_id")
        run_dir = self.runs_dir / rid
        if not (run_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Replay run non trovata: {rid}")
        shutil.rmtree(run_dir)

        sdir = self.runs_dir / "_suites"
        if sdir.is_dir():
            for sf in sdir.glob("*.json"):
                try:
                    sd = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                old_runs = list(sd.get("runs", ()))
                new_runs = [e for e in old_runs if e.get("run_id") != rid]
                if len(new_runs) != len(old_runs):
                    sd["runs"] = new_runs
                    sd["n_runs"] = len(new_runs)
                    sf.write_text(json.dumps(sd, indent=2), encoding="utf-8")
        return {"deleted": rid}

    def delete_suite(self, suite_id: str, delete_runs: bool = True) -> dict[str, Any]:
        """Delete a suite manifest and optionally all member runs."""
        sid = self._validate_id(suite_id, kind="suite_id")
        sf = self.runs_dir / "_suites" / f"{sid}.json"
        if not sf.is_file():
            raise FileNotFoundError(f"Suite non trovata: {sid}")
        sd = json.loads(sf.read_text(encoding="utf-8"))
        deleted_runs: list[str] = []
        if delete_runs:
            for entry in sd.get("runs", ()):
                rid = entry.get("run_id")
                if not rid:
                    continue
                rdir = self.runs_dir / str(rid)
                if rdir.is_dir() and not str(rid).startswith("_"):
                    shutil.rmtree(rdir)
                    deleted_runs.append(str(rid))
        else:
            for entry in sd.get("runs", ()):
                rid = entry.get("run_id")
                if not rid:
                    continue
                mf = self.runs_dir / str(rid) / "manifest.json"
                if mf.is_file():
                    try:
                        m = json.loads(mf.read_text(encoding="utf-8"))
                        if m.get("suite_id") == sid:
                            m["suite_id"] = None
                            mf.write_text(json.dumps(m, indent=2), encoding="utf-8")
                    except Exception:
                        pass
        sf.unlink()
        return {"deleted_suite": sid, "deleted_runs": deleted_runs}

    def rename_run(self, run_id: str, new_label: str) -> dict[str, Any]:
        rid = self._validate_id(run_id, kind="run_id")
        clean_label = validate_suffix(new_label)
        old_dir = self.runs_dir / rid
        mf_path = old_dir / "manifest.json"
        if not mf_path.is_file():
            raise FileNotFoundError(f"Replay run non trovata: {rid}")
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))

        m_ts = _TS_PREFIX_RE.match(rid)
        ts = m_ts.group(1) if m_ts else str(manifest.get("timestamp") or datetime.now().strftime("%Y%m%d_%H%M%S"))
        slug = slugify_label(clean_label)
        new_id = f"{ts}__{slug}"
        new_dir = self.runs_dir / new_id
        if new_id != rid and new_dir.exists():
            for idx in range(1, 100):
                cand = f"{ts}_{idx:02d}__{slug}"
                if not (self.runs_dir / cand).exists():
                    new_id = cand
                    new_dir = self.runs_dir / cand
                    break

        manifest["run_id"] = new_id
        manifest["label"] = clean_label
        manifest["timestamp"] = ts
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if new_dir != old_dir:
            shutil.move(str(old_dir), str(new_dir))

        sdir = self.runs_dir / "_suites"
        if sdir.is_dir():
            for sf in sdir.glob("*.json"):
                try:
                    sd = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                changed = False
                for entry in sd.get("runs", ()):
                    if entry.get("run_id") == rid:
                        entry["run_id"] = new_id
                        entry["label"] = clean_label
                        changed = True
                if changed:
                    sf.write_text(json.dumps(sd, indent=2), encoding="utf-8")

        return {"old_run_id": rid, "run_id": new_id, "label": clean_label, "timestamp": ts}
