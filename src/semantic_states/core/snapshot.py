"""JSON-safe serialization helpers for StateSnapshot and StateDelta."""

from __future__ import annotations

from typing import Any, Optional

from semantic_states import PROTOCOL_VERSION
from semantic_states.core.types import BackendKind, QSRBeliefSummary, StateDelta, StateSnapshot


def qsr_summary_to_dict(summary: Optional[QSRBeliefSummary]) -> Optional[dict[str, Any]]:
    if summary is None:
        return None
    return {
        "engine_mode": summary.engine_mode,
        "num_hypotheses_exact": summary.num_hypotheses_exact,
        "entropy_bits": round(float(summary.entropy_bits), 6),
        "n_eff": round(float(summary.n_eff), 3),
        "class_counts": dict(summary.class_counts),
        "active_constraints_stats": dict(summary.active_constraints_stats),
        "top_probes": [dict(p) for p in summary.top_probes],
        "shape_preview_cn": [dict(s) for s in summary.shape_preview_cn],
    }


def snapshot_to_dict(snap: StateSnapshot) -> dict[str, Any]:
    return {
        "protocol_version": snap.protocol_version,
        "seq": int(snap.seq),
        "run_id": snap.run_id,
        "mode": snap.mode,
        "backend_kind": snap.backend_kind,
        "status": snap.status,
        "step": int(snap.step),
        "odom_pose": [round(float(v), 5) for v in snap.odom_pose],
        "gt_pose": [round(float(v), 5) for v in snap.gt_pose] if snap.gt_pose is not None else None,
        "current_node": snap.current_node,
        "current_class": snap.current_class.value if snap.current_class is not None else None,
        "phase": snap.phase,
        "collisions": int(snap.collisions),
        "min_clearance": round(float(snap.min_clearance), 4) if snap.min_clearance is not None else None,
        "graph": dict(snap.graph),
        "qsr_belief": qsr_summary_to_dict(snap.qsr_belief),
        "visual_obs": dict(snap.visual_obs) if snap.visual_obs is not None else None,
        "range_scan": dict(snap.range_scan) if snap.range_scan is not None else None,
        "planned_path": list(snap.planned_path),
        "metrics": dict(snap.metrics),
    }


def delta_to_dict(delta: StateDelta) -> dict[str, Any]:
    return {
        "protocol_version": delta.protocol_version,
        "seq": int(delta.seq),
        "run_id": delta.run_id,
        "step": int(delta.step),
        "added_nodes": [dict(n) for n in delta.added_nodes],
        "updated_nodes": [dict(n) for n in delta.updated_nodes],
        "added_edges": [dict(e) for e in delta.added_edges],
        "updated_edges": [dict(e) for e in delta.updated_edges],
        "trajectory_delta": [dict(t) for t in delta.trajectory_delta],
        "qsr_belief": qsr_summary_to_dict(delta.qsr_belief),
    }


def make_idle_snapshot(
    run_id: str = "idle",
    backend_kind: BackendKind = "sim2d",
    seq: int = 0,
) -> StateSnapshot:
    return StateSnapshot(
        protocol_version=PROTOCOL_VERSION,
        seq=int(seq),
        run_id=run_id,
        mode="live",
        backend_kind=backend_kind,
        status="idle",
        step=0,
        odom_pose=(0.0, 0.0, 0.0),
        gt_pose=None,
        current_node=None,
        current_class=None,
        phase="idle",
        collisions=0,
        min_clearance=None,
        graph={"nodes": [], "edges": []},
        qsr_belief=None,
        visual_obs=None,
        range_scan=None,
        planned_path=(),
        metrics={},
    )
