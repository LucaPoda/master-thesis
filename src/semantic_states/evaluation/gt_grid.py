"""Reachable Free-Space Ground-Truth State Graph builder and graph comparison metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

from semantic_states.core.graph import StateGraph
from semantic_states.core.types import (
    IN_FRONT_OF,
    LEFT_OF,
    ConeSensorConfig,
    NodeID,
    ObstacleBox,
    ObstacleCircle,
    Pose2D,
    Relation,
    View,
)
from semantic_states.core.walls import deduce_walls

FreeSpaceFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
OcclusionFn = Callable[[np.ndarray, np.ndarray, str], np.ndarray]


@dataclass
class GTStateGraph:
    """Reachable Free-Space Ground-Truth State Graph (exact arrangement or SE(2) grid)."""

    graph: StateGraph
    aliased_views: list[View] = field(default_factory=list)
    voxel_counts: dict[NodeID, int] = field(default_factory=dict)
    face_counts: dict[tuple[NodeID, NodeID], int] = field(default_factory=dict)
    grid_shape: tuple[int, int, int] = (0, 0, 0)
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    theoretical_view_count: int = 0
    unreachable_view_count: int = 0
    method: str = "grid"
    cell_volumes: dict[NodeID, float] = field(default_factory=dict)
    cell_areas: dict[NodeID, float] = field(default_factory=dict)
    edge_measures: dict[tuple[NodeID, NodeID], float] = field(default_factory=dict)
    arrangement_stats: dict[str, int] = field(default_factory=dict)


@dataclass
class GraphComparisonReport:
    """Precision/Recall/F1 comparison between GT StateGraph and Reconstructed StateGraph."""

    gt_nodes: int
    recon_nodes: int
    gt_edges: int
    recon_edges: int
    gt_vis_edges: int
    recon_vis_edges: int
    gt_rel_edges: int
    recon_rel_edges: int
    node_precision: float
    node_recall: float
    node_f1: float
    edge_precision: float
    edge_recall: float
    edge_f1: float
    vis_edge_precision: float
    vis_edge_recall: float
    vis_edge_f1: float
    rel_edge_precision: float
    rel_edge_recall: float
    rel_edge_f1: float
    missing_nodes: list[dict[str, Any]]
    spurious_nodes: list[dict[str, Any]]
    missing_vis_edges: list[dict[str, Any]]
    missing_rel_edges: list[dict[str, Any]]
    spurious_vis_edges: list[dict[str, Any]]
    spurious_rel_edges: list[dict[str, Any]]
    weighted_node_area_recall: float = 1.0
    weighted_node_volume_recall: float = 1.0
    weighted_node_f1: float = 1.0
    weighted_edge_recall: float = 1.0
    weighted_vis_edge_recall: float = 1.0
    weighted_rel_edge_recall: float = 1.0
    weighted_edge_f1: float = 1.0
    missing_nodes_area_share: float = 0.0
    missing_nodes_volume_share: float = 0.0
    missing_edges_measure_share: float = 0.0
    sig_min_area_m2: float = 0.15
    sig_min_volume_m2rad: float = 0.05
    sig_gt_nodes: int = 0
    sig_nodes_found: int = 0
    sig_node_recall: float = 1.0
    sig_node_f1: float = 1.0
    sig_gt_edges: int = 0
    sig_edges_found: int = 0
    sig_edge_recall: float = 1.0
    sig_edge_f1: float = 1.0
    sig_vis_edge_recall: float = 1.0
    sig_rel_edge_recall: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gt_nodes": self.gt_nodes,
            "recon_nodes": self.recon_nodes,
            "gt_edges": self.gt_edges,
            "recon_edges": self.recon_edges,
            "gt_vis_edges": self.gt_vis_edges,
            "recon_vis_edges": self.recon_vis_edges,
            "gt_rel_edges": self.gt_rel_edges,
            "recon_rel_edges": self.recon_rel_edges,
            "node_precision": self.node_precision,
            "node_recall": self.node_recall,
            "node_f1": self.node_f1,
            "edge_precision": self.edge_precision,
            "edge_recall": self.edge_recall,
            "edge_f1": self.edge_f1,
            "vis_edge_precision": self.vis_edge_precision,
            "vis_edge_recall": self.vis_edge_recall,
            "vis_edge_f1": self.vis_edge_f1,
            "rel_edge_precision": self.rel_edge_precision,
            "rel_edge_recall": self.rel_edge_recall,
            "rel_edge_f1": self.rel_edge_f1,
            "missing_nodes": self.missing_nodes,
            "spurious_nodes": self.spurious_nodes,
            "missing_vis_edges": self.missing_vis_edges,
            "missing_rel_edges": self.missing_rel_edges,
            "spurious_vis_edges": self.spurious_vis_edges,
            "spurious_rel_edges": self.spurious_rel_edges,
            "weighted_node_area_recall": self.weighted_node_area_recall,
            "weighted_node_volume_recall": self.weighted_node_volume_recall,
            "weighted_node_f1": self.weighted_node_f1,
            "weighted_edge_recall": self.weighted_edge_recall,
            "weighted_vis_edge_recall": self.weighted_vis_edge_recall,
            "weighted_rel_edge_recall": self.weighted_rel_edge_recall,
            "weighted_edge_f1": self.weighted_edge_f1,
            "missing_nodes_area_share": self.missing_nodes_area_share,
            "missing_nodes_volume_share": self.missing_nodes_volume_share,
            "missing_edges_measure_share": self.missing_edges_measure_share,
            "sig_min_area_m2": self.sig_min_area_m2,
            "sig_min_volume_m2rad": self.sig_min_volume_m2rad,
            "sig_gt_nodes": self.sig_gt_nodes,
            "sig_nodes_found": self.sig_nodes_found,
            "sig_node_recall": self.sig_node_recall,
            "sig_node_f1": self.sig_node_f1,
            "sig_gt_edges": self.sig_gt_edges,
            "sig_edges_found": self.sig_edges_found,
            "sig_edge_recall": self.sig_edge_recall,
            "sig_edge_f1": self.sig_edge_f1,
            "sig_vis_edge_recall": self.sig_vis_edge_recall,
            "sig_rel_edge_recall": self.sig_rel_edge_recall,
        }


def _prf1(tp: int, n_pred: int, n_true: int) -> tuple[float, float, float]:
    prec = tp / n_pred if n_pred > 0 else (1.0 if n_true == 0 else 0.0)
    rec = tp / n_true if n_true > 0 else (1.0 if n_pred == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return (prec, rec, f1)


def _decode_view(
    code: int,
    ids: list[str],
    pair_list: list[tuple[str, str]],
) -> View:
    n = len(ids)
    vis_set: set[str] = set()
    vis_bits = code & ((1 << n) - 1)
    for i in range(n):
        if (vis_bits >> i) & 1:
            vis_set.add(ids[i])

    rels: set[Relation] = set()
    offset = n
    for p_idx, (a, b) in enumerate(pair_list):
        if a in vis_set and b in vis_set:
            s_bit = (code >> (offset + 2 * p_idx)) & 1
            t_bit = (code >> (offset + 2 * p_idx + 1)) & 1
            # s_bit == 1 means cross < 0 (a left of b); t_bit == 1 means db^2 > da^2 (a in front of b)
            rels.add(Relation(LEFT_OF, a, b) if s_bit else Relation(LEFT_OF, b, a))
            rels.add(Relation(IN_FRONT_OF, a, b) if t_bit else Relation(IN_FRONT_OF, b, a))
    return View(frozenset(vis_set), frozenset(rels))


def build_reachable_gt_graph(
    objects: Mapping[str, tuple[float, float]],
    sensor_config: ConeSensorConfig,
    start_pose: Pose2D,
    bounds: Optional[tuple[float, float, float, float]] = None,
    free_space_fn: Optional[FreeSpaceFn] = None,
    occlusion_fn: Optional[OcclusionFn] = None,
    n_xy: int = 120,
    n_theta: int = 72,
    min_component_voxels: int = 25,
    min_face_voxels: int = 8,
    tighten_bounds: bool = True,
    obstacles: Optional[Sequence[ObstacleCircle | ObstacleBox]] = None,
    robot_radius: float = 0.0,
    square_box_clearance: bool = False,
    method: Literal["auto", "exact", "grid"] = "auto",
    max_visible_objects: Optional[int] = None,
) -> GTStateGraph:
    """Compute the Reachable Free-Space GT State Graph.

    Uses the exact planar arrangement + analytical S^1 fibre builder when
    `method == "exact"` or (`method == "auto"` and no black-box `occlusion_fn`
    or `free_space_fn` without explicit `obstacles` is supplied).
    Falls back to the periodic SE(2) grid builder otherwise (e.g. 3D occlusion).
    """
    use_exact = method == "exact" or (
        method == "auto"
        and occlusion_fn is None
        and (free_space_fn is None or obstacles is not None)
    )
    if use_exact:
        from semantic_states.evaluation.exact_gt import build_exact_gt_graph

        return build_exact_gt_graph(
            objects=objects,
            sensor_config=sensor_config,
            start_pose=start_pose,
            bounds=bounds,
            obstacles=tuple(obstacles) if obstacles is not None else (),
            robot_radius=robot_radius,
            square_box_clearance=square_box_clearance,
            tighten_bounds=tighten_bounds,
            max_visible_objects=max_visible_objects,
        )

    ids = sorted(objects.keys())
    n_obj = len(ids)
    if ids and tighten_bounds:
        xs_obj = [objects[i][0] for i in ids]
        ys_obj = [objects[i][1] for i in ids]
        pad = sensor_config.r_max + 0.8
        env_xmin = min(min(xs_obj) - pad, start_pose.x - 0.5)
        env_xmax = max(max(xs_obj) + pad, start_pose.x + 0.5)
        env_ymin = min(min(ys_obj) - pad, start_pose.y - 0.5)
        env_ymax = max(max(ys_obj) + pad, start_pose.y + 0.5)
        if bounds is None:
            bounds = (env_xmin, env_xmax, env_ymin, env_ymax)
        else:
            xmin_i = max(bounds[0], env_xmin)
            xmax_i = min(bounds[1], env_xmax)
            ymin_i = max(bounds[2], env_ymin)
            ymax_i = min(bounds[3], env_ymax)
            if xmax_i > xmin_i + 1.0 and ymax_i > ymin_i + 1.0:
                bounds = (xmin_i, xmax_i, ymin_i, ymax_i)
    elif bounds is None:
        xs_obj = [objects[i][0] for i in ids]
        ys_obj = [objects[i][1] for i in ids]
        pad = sensor_config.r_max + 1.0
        bounds = (min(xs_obj) - pad, max(xs_obj) + pad, min(ys_obj) - pad, max(ys_obj) + pad)

    xmin, xmax, ymin, ymax = bounds
    xs = np.linspace(xmin, xmax, n_xy)
    ys = np.linspace(ymin, ymax, n_xy)
    ths = np.arange(n_theta, dtype=float) * (2.0 * math.pi / n_theta) - math.pi
    X, Y = np.meshgrid(xs, ys)

    # 2D reachable free-space mask from start_pose
    if free_space_fn is not None:
        free_2d = np.asarray(free_space_fn(X, Y), dtype=bool)
    else:
        free_2d = np.ones((n_xy, n_xy), dtype=bool)

    ix0 = int(np.argmin(np.abs(xs - start_pose.x)))
    iy0 = int(np.argmin(np.abs(ys - start_pose.y)))
    if free_2d[iy0, ix0]:
        lab2d, _ = ndi.label(free_2d)
        reach_2d = lab2d == lab2d[iy0, ix0]
    else:
        reach_2d = free_2d

    pair_list = [(ids[i], ids[j]) for i in range(n_obj) for j in range(i + 1, n_obj)]

    # Precompute position-only relation bits (sigma, tau) using 128-bit (lo, hi) uint64 packing
    # Supports up to n_obj = 11 (11 + 2*55 = 121 <= 128 bits) with ZERO int64 overflow.
    n_total_bits = n_obj + 2 * len(pair_list)
    if n_total_bits > 128:
        raise ValueError(f"build_reachable_gt_graph supports up to 11 objects (got {n_obj})")
    rel_lo = np.zeros((n_xy, n_xy), dtype=np.uint64)
    rel_hi = np.zeros((n_xy, n_xy), dtype=np.uint64)
    offset = n_obj
    obj_idx = {oid: i for i, oid in enumerate(ids)}

    for p_idx, (a, b) in enumerate(pair_list):
        pax, pay = objects[a]
        pbx, pby = objects[b]
        ux, uy = pbx - pax, pby - pay
        cross = ux * (Y - pay) - uy * (X - pax)
        da2 = (X - pax) ** 2 + (Y - pay) ** 2
        db2 = (X - pbx) ** 2 + (Y - pby) ** 2
        s_bit = (cross < 0.0).astype(np.uint64)
        t_bit = (db2 > da2).astype(np.uint64)
        bs = offset + 2 * p_idx
        if bs < 64:
            rel_lo |= s_bit << np.uint64(bs)
        else:
            rel_hi |= s_bit << np.uint64(bs - 64)
        bt = bs + 1
        if bt < 64:
            rel_lo |= t_bit << np.uint64(bt)
        else:
            rel_hi |= t_bit << np.uint64(bt - 64)

    dx_list = []
    dy_list = []
    rho_list = []
    in_range_list = []
    for obj_id in ids:
        px, py = objects[obj_id]
        dx = px - X
        dy = py - Y
        rho = np.hypot(dx, dy)
        ok_r = (rho >= sensor_config.r_min) & (rho <= sensor_config.r_max)
        if occlusion_fn is not None:
            ok_r = ok_r & np.asarray(occlusion_fn(X, Y, obj_id), dtype=bool)
        dx_list.append(dx)
        dy_list.append(dy)
        rho_list.append(rho)
        in_range_list.append(ok_r)

    k_max = max_visible_objects if (max_visible_objects is not None and max_visible_objects > 0) else None
    rho_stack = np.stack(rho_list, axis=0) if (k_max is not None and n_obj > k_max) else None

    sin_a = math.sin(sensor_config.alpha)
    cos_a = math.cos(sensor_config.alpha)
    use_linear_cone = sensor_config.alpha < (math.pi / 2.0 - 1e-9)
    omni = sensor_config.alpha >= (math.pi - 1e-6)

    # Compact int32 view-ID volume (unreachable cells marked -1) + theoretical (unconstrained) view set
    code_to_vid: dict[int, int] = {}
    vid_to_code: list[int] = []
    theoretical_codes: set[int] = set()
    vol = np.full((n_theta, n_xy, n_xy), -1, dtype=np.int32)
    reach_flat_mask = reach_2d
    unreach_free_mask = (~reach_2d)
    u64_1 = np.uint64(1)
    u64_0 = np.uint64(0)

    for it, th in enumerate(ths):
        ct = math.cos(th)
        st = math.sin(th)
        vis_lo = np.zeros((n_xy, n_xy), dtype=np.uint64)
        vis_masks: list[np.ndarray] = []
        for i in range(n_obj):
            dx = dx_list[i]
            dy = dy_list[i]
            if omni:
                ok = in_range_list[i]
            else:
                xb = ct * dx + st * dy
                yb = -st * dx + ct * dy
                if use_linear_cone:
                    ok = in_range_list[i] & ((xb * sin_a - yb * cos_a) >= 0.0) & ((xb * sin_a + yb * cos_a) >= 0.0)
                else:
                    ok = in_range_list[i] & (np.abs(np.arctan2(yb, xb)) <= sensor_config.alpha)
            vis_masks.append(ok)
        if rho_stack is not None and k_max is not None:
            masked_rho = np.where(np.stack(vis_masks, axis=0), rho_stack, np.inf)
            order_idx = np.argsort(masked_rho, axis=0)
            keep_mask = np.zeros_like(masked_rho, dtype=bool)
            for rank_i in range(k_max):
                sel = order_idx[rank_i]
                np.put_along_axis(keep_mask, sel[None, :, :], True, axis=0)
            vis_masks = [vis_masks[i] & keep_mask[i] for i in range(n_obj)]
        for i in range(n_obj):
            vis_lo |= vis_masks[i].astype(np.uint64) << np.uint64(i)

        code_lo = vis_lo.copy()
        code_hi = np.zeros((n_xy, n_xy), dtype=np.uint64)
        for p_idx, (a, b) in enumerate(pair_list):
            both = vis_masks[obj_idx[a]] & vis_masks[obj_idx[b]]
            if not np.any(both):
                continue
            bs = offset + 2 * p_idx
            bt = bs + 1
            if bs < 64:
                code_lo |= np.where(both, rel_lo & (u64_1 << np.uint64(bs)), u64_0)
            else:
                code_hi |= np.where(both, rel_hi & (u64_1 << np.uint64(bs - 64)), u64_0)
            if bt < 64:
                code_lo |= np.where(both, rel_lo & (u64_1 << np.uint64(bt)), u64_0)
            else:
                code_hi |= np.where(both, rel_hi & (u64_1 << np.uint64(bt - 64)), u64_0)

        # Register theoretical views on blocked/unreachable cells (ignoring obstacle blocking)
        if np.any(unreach_free_mask):
            u_lo = code_lo[unreach_free_mask]
            u_hi = code_hi[unreach_free_mask]
            if n_total_bits <= 64:
                for val in np.unique(u_lo).tolist():
                    theoretical_codes.add(int(val))
            else:
                pairs_u = np.unique(np.stack([u_lo, u_hi], axis=1), axis=0)
                for l_v, h_v in pairs_u.tolist():
                    theoretical_codes.add((int(h_v) << 64) | int(l_v))

        # Assign compact int32 IDs for reachable cells
        r_lo = code_lo[reach_flat_mask]
        r_hi = code_hi[reach_flat_mask]
        if r_lo.size == 0:
            continue
        if n_total_bits <= 64:
            uniq_lo, inv = np.unique(r_lo, return_inverse=True)
            remap_slice = np.empty(uniq_lo.size, dtype=np.int32)
            for k, val in enumerate(uniq_lo.tolist()):
                c_int = int(val)
                theoretical_codes.add(c_int)
                vid = code_to_vid.get(c_int)
                if vid is None:
                    vid = len(vid_to_code)
                    code_to_vid[c_int] = vid
                    vid_to_code.append(c_int)
                remap_slice[k] = vid
            vol_it = np.full((n_xy, n_xy), -1, dtype=np.int32)
            vol_it[reach_flat_mask] = remap_slice[inv]
            vol[it] = vol_it
        else:
            stacked = np.stack([r_lo, r_hi], axis=1)
            uniq_pairs, inv = np.unique(stacked, axis=0, return_inverse=True)
            remap_slice = np.empty(uniq_pairs.shape[0], dtype=np.int32)
            for k, (l_v, h_v) in enumerate(uniq_pairs.tolist()):
                c_int = (int(h_v) << 64) | int(l_v)
                theoretical_codes.add(c_int)
                vid = code_to_vid.get(c_int)
                if vid is None:
                    vid = len(vid_to_code)
                    code_to_vid[c_int] = vid
                    vid_to_code.append(c_int)
                remap_slice[k] = vid
            vol_it = np.full((n_xy, n_xy), -1, dtype=np.int32)
            vol_it[reach_flat_mask] = remap_slice[inv]
            vol[it] = vol_it

    # 3D connected components with periodicity along theta (axis=0)
    unique_vids = [int(v) for v in np.unique(vol) if v >= 0]
    labels = np.zeros(vol.shape, dtype=np.int32)
    comp_code: dict[int, int] = {}
    n_comp = 0
    for vid in unique_vids:
        c = vid_to_code[vid]
        lbl, k = ndi.label(vol == vid)
        for j in range(1, k + 1):
            n_comp += 1
            labels[lbl == j] = n_comp
            comp_code[n_comp] = c

    parent = list(range(n_comp + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Wrap periodic theta seam
    seam0 = labels[0].ravel()
    seam1 = labels[-1].ravel()
    mask_seam = (seam0 > 0) & (seam1 > 0) & (seam0 != seam1)
    for a, b in zip(seam0[mask_seam].tolist(), seam1[mask_seam].tolist()):
        if comp_code[a] == comp_code[b]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    roots_map: dict[int, int] = {}
    remap = np.zeros(n_comp + 1, dtype=np.int32)
    merged_code: dict[int, int] = {}
    for cid in range(1, n_comp + 1):
        r = find(cid)
        if r not in roots_map:
            roots_map[r] = len(roots_map) + 1
            merged_code[roots_map[r]] = comp_code[cid]
        remap[cid] = roots_map[r]

    labels = remap[labels]
    sizes = np.bincount(labels.ravel())
    # Build StateGraph (scale component threshold smoothly with grid resolution only for
    # sparse n_obj <= 3 scenes; denser scenes have genuinely tiny cells that must not be dropped)
    vol_voxels = max(1, int(vol.size))
    if n_obj <= 3:
        eff_min_comp = max(min_component_voxels, int(round(vol_voxels * 5e-5)))
    else:
        eff_min_comp = min_component_voxels
    keep_cids = {cid for cid in merged_code if cid < len(sizes) and sizes[cid] >= eff_min_comp}
    # Compute reachability BEFORE size filtering so tiny reachable cells discarded by
    # min_component_voxels are never misattributed to unreachable_view_count.
    all_reachable_codes = set(code_to_vid.keys())

    # Build StateGraph + physical cell areas/volumes
    dx_g = (xmax - xmin) / max(n_xy - 1, 1)
    dy_g = (ymax - ymin) / max(n_xy - 1, 1)
    dth_g = (2.0 * math.pi) / max(n_theta, 1)
    vox_area = dx_g * dy_g
    vox_vol = vox_area * dth_g

    graph = StateGraph()
    cid_to_nid: dict[int, NodeID] = {}
    voxel_counts: dict[NodeID, int] = {}
    cell_volumes: dict[NodeID, float] = {}
    cell_areas: dict[NodeID, float] = {}
    for cid in sorted(keep_cids):
        view = _decode_view(merged_code[cid], ids, pair_list)
        nid = graph.add_node(view)
        cid_to_nid[cid] = nid
        voxel_counts[nid] = int(sizes[cid])
        cell_volumes[nid] = float(sizes[cid]) * vox_vol
        cell_areas[nid] = float(np.count_nonzero(np.any(labels == cid, axis=0))) * vox_area

    aliased_views = [v for v in {graph.view_of(n) for n in graph.node_ids()} if len(graph.nodes_for_view(v)) > 1]

    # Extract 6-neighbor adjacency counts
    edge_counts: dict[tuple[int, int], dict[str, int]] = {}
    for ax, kind in ((0, "rot"), (1, "trans"), (2, "trans")):
        if ax == 0:
            a_arr = labels
            b_arr = np.roll(labels, -1, axis=0)
        elif ax == 1:
            a_arr = labels[:, :-1, :]
            b_arr = labels[:, 1:, :]
        else:
            a_arr = labels[:, :, :-1]
            b_arr = labels[:, :, 1:]
        diff = (a_arr > 0) & (b_arr > 0) & (a_arr != b_arr)
        p_vals = a_arr[diff]
        q_vals = b_arr[diff]
        if p_vals.size == 0:
            continue
        lo = np.minimum(p_vals, q_vals)
        hi = np.maximum(p_vals, q_vals)
        pairs_arr = np.stack([lo, hi], axis=1)
        uniq, cnts = np.unique(pairs_arr, axis=0, return_counts=True)
        for (p, q), cnt in zip(uniq.tolist(), cnts.tolist()):
            if p in keep_cids and q in keep_cids:
                edge_counts.setdefault((p, q), {})[kind] = edge_counts.get((p, q), {}).get(kind, 0) + int(cnt)

    face_counts: dict[tuple[NodeID, NodeID], int] = {}
    edge_measures: dict[tuple[NodeID, NodeID], float] = {}
    trans_face_unit = 0.5 * (dx_g + dy_g) * dth_g
    for (p, q), kind_map in sorted(edge_counts.items()):
        total_cnt = sum(kind_map.values())
        if total_cnt < min_face_voxels:
            continue
        u, v = cid_to_nid[p], cid_to_nid[q]
        zu, zv = graph.view_of(u), graph.view_of(v)
        # Filter corner/diagonal grid contacts that flip >1 wall simultaneously when not occluded
        ded = deduce_walls(zu, zv, "trans", sign=0, max_visible_objects=k_max)
        if occlusion_fn is None and len(ded.walls) != 1:
            continue
        w = ded.walls[0] if ded.walls else None
        if w is None:
            continue
        for kind in sorted(kind_map.keys()):
            if kind == "rot" and w.is_relation:
                # Pure rotation never flips a relation wall (ignore grid staircase artifacts)
                continue
            graph.link(u, v, w, kind, sign=0, category=ded.edge_category)
        if graph.has_edge(u, v):
            ek_uv = (min(u, v), max(u, v))
            face_counts[ek_uv] = total_cnt
            rot_cnt = kind_map.get("rot", 0) if not w.is_relation else 0
            trans_cnt = kind_map.get("trans", 0)
            edge_measures[ek_uv] = float(rot_cnt * vox_area + trans_cnt * trans_face_unit)

    theoretical_count = max(len(theoretical_codes), len(all_reachable_codes))
    unreachable_count = len(theoretical_codes - all_reachable_codes)

    return GTStateGraph(
        graph=graph,
        aliased_views=aliased_views,
        voxel_counts=voxel_counts,
        face_counts=face_counts,
        grid_shape=(n_theta, n_xy, n_xy),
        bounds=bounds,
        theoretical_view_count=theoretical_count,
        unreachable_view_count=unreachable_count,
        method="grid",
        cell_volumes=cell_volumes,
        cell_areas=cell_areas,
        edge_measures=edge_measures,
    )


def _view_edge_key(view_u: View, view_v: View) -> frozenset[tuple]:
    return frozenset((view_u.canonical_key(), view_v.canonical_key()))


def _classify_view_edge(vu: View, vv: View) -> str:
    return deduce_walls(vu, vv, "trans", sign=0).edge_category


def _edge_record(vu: View, vv: View, cat: str) -> dict[str, Any]:
    ded = deduce_walls(vu, vv, "trans", sign=0)
    return {
        "u_visible": sorted(vu.visible),
        "v_visible": sorted(vv.visible),
        "category": cat,
        "walls": [list(w) for w in ded.walls],
    }


def compare_state_graphs(
    gt: StateGraph | GTStateGraph,
    recon: StateGraph,
    gt_meta: Optional[GTStateGraph] = None,
    *,
    min_cell_area_m2: float = 0.15,
    min_cell_volume_m2rad: float = 0.05,
    min_edge_measure: float = 0.02,
) -> GraphComparisonReport:
    """Compare reconstructed StateGraph against GT StateGraph (view-level P/R/F1 + weighted coverage)."""
    if isinstance(gt, GTStateGraph):
        gt_meta = gt
        gt = gt.graph

    gt_views = {gt.view_of(nid).canonical_key(): gt.view_of(nid) for nid in gt.node_ids()}
    rec_views = {recon.view_of(nid).canonical_key(): recon.view_of(nid) for nid in recon.node_ids()}

    gt_vk = set(gt_views.keys())
    rec_vk = set(rec_views.keys())
    node_tp = len(gt_vk & rec_vk)
    np_, nr_, nf1_ = _prf1(node_tp, len(rec_vk), len(gt_vk))

    gt_edges: dict[frozenset[tuple], tuple[View, View, str]] = {}
    gt_edge_meas: dict[frozenset[tuple], float] = {}
    for u, v, info in gt.iter_edges():
        vu, vv = gt.view_of(u), gt.view_of(v)
        cat = info.category if info.category in ("visibility", "relation", "mixed") else _classify_view_edge(vu, vv)
        ek = _view_edge_key(vu, vv)
        gt_edges[ek] = (vu, vv, cat)
        if gt_meta is not None:
            ek_uv = (min(u, v), max(u, v))
            gt_edge_meas[ek] = gt_edge_meas.get(ek, 0.0) + float(gt_meta.edge_measures.get(ek_uv, 0.0))

    rec_edges: dict[frozenset[tuple], tuple[View, View, str]] = {}
    for u, v, info in recon.iter_edges():
        vu, vv = recon.view_of(u), recon.view_of(v)
        cat = info.category if info.category in ("visibility", "relation", "mixed") else _classify_view_edge(vu, vv)
        rec_edges[_view_edge_key(vu, vv)] = (vu, vv, cat)

    gt_ek = set(gt_edges.keys())
    rec_ek = set(rec_edges.keys())
    ep_, er_, ef1_ = _prf1(len(gt_ek & rec_ek), len(rec_ek), len(gt_ek))

    gt_vis = {k for k, (_a, _b, c) in gt_edges.items() if c == "visibility"}
    rec_vis = {k for k, (_a, _b, c) in rec_edges.items() if c == "visibility"}
    vp_, vr_, vf1_ = _prf1(len(gt_vis & rec_vis), len(rec_vis), len(gt_vis))

    gt_rel = {k for k, (_a, _b, c) in gt_edges.items() if c == "relation"}
    rec_rel = {k for k, (_a, _b, c) in rec_edges.items() if c == "relation"}
    rp_, rr_, rf1_ = _prf1(len(gt_rel & rec_rel), len(rec_rel), len(gt_rel))

    # Weighted coverage metrics (empty view Ø excluded from node area/volume denominator for room-size invariance)
    w_node_area_rec = nr_
    w_node_vol_rec = nr_
    w_node_f1 = nf1_
    w_edge_rec = er_
    w_vis_rec = vr_
    w_rel_rec = rr_
    w_edge_f1 = ef1_
    gt_area_by_vk: dict[tuple, float] = {}
    gt_vol_by_vk: dict[tuple, float] = {}

    if gt_meta is not None:
        for nid in gt.node_ids():
            vw = gt.view_of(nid)
            if not vw.visible:
                continue
            vk = vw.canonical_key()
            gt_area_by_vk[vk] = gt_area_by_vk.get(vk, 0.0) + float(gt_meta.cell_areas.get(nid, 0.0))
            gt_vol_by_vk[vk] = gt_vol_by_vk.get(vk, 0.0) + float(gt_meta.cell_volumes.get(nid, 0.0))

        tot_area = sum(gt_area_by_vk.values())
        if tot_area > 0.0:
            found_area = sum(a for vk, a in gt_area_by_vk.items() if vk in rec_vk)
            w_node_area_rec = found_area / tot_area

        tot_vol = sum(gt_vol_by_vk.values())
        if tot_vol > 0.0:
            found_vol = sum(vol for vk, vol in gt_vol_by_vk.items() if vk in rec_vk)
            w_node_vol_rec = found_vol / tot_vol

        w_node_f1 = (2.0 * np_ * w_node_vol_rec / (np_ + w_node_vol_rec)) if (np_ + w_node_vol_rec) > 0.0 else 0.0

        tot_em = sum(gt_edge_meas.values())
        if tot_em > 0.0:
            found_em = sum(m for ek, m in gt_edge_meas.items() if ek in rec_ek)
            w_edge_rec = found_em / tot_em

        tot_vm = sum(gt_edge_meas.get(ek, 0.0) for ek in gt_vis)
        if tot_vm > 0.0:
            found_vm = sum(gt_edge_meas.get(ek, 0.0) for ek in gt_vis if ek in rec_ek)
            w_vis_rec = found_vm / tot_vm

        tot_rm = sum(gt_edge_meas.get(ek, 0.0) for ek in gt_rel)
        if tot_rm > 0.0:
            found_rm = sum(gt_edge_meas.get(ek, 0.0) for ek in gt_rel if ek in rec_ek)
            w_rel_rec = found_rm / tot_rm

        w_edge_f1 = (2.0 * ep_ * w_edge_rec / (ep_ + w_edge_rec)) if (ep_ + w_edge_rec) > 0.0 else 0.0

    missing_nodes: list[dict[str, Any]] = []
    for k in sorted(gt_vk - rec_vk):
        rec_d = gt_views[k].to_dict()
        if gt_meta is not None:
            rec_d["area_m2"] = round(gt_area_by_vk.get(k, 0.0), 5)
            rec_d["volume_se2"] = round(gt_vol_by_vk.get(k, 0.0), 5)
        missing_nodes.append(rec_d)
    if gt_meta is not None:
        missing_nodes.sort(key=lambda item: item.get("volume_se2", 0.0), reverse=True)

    spurious_nodes = [rec_views[k].to_dict() for k in sorted(rec_vk - gt_vk)]

    missing_vis_edges = [_edge_record(*gt_edges[k]) for k in gt_vis - rec_ek]
    missing_rel_edges = [_edge_record(*gt_edges[k]) for k in gt_rel - rec_ek]
    spurious_vis_edges = [_edge_record(*rec_edges[k]) for k in rec_vis - gt_ek]
    spurious_rel_edges = [_edge_record(*rec_edges[k]) for k in rec_rel - gt_ek]

    # Significant (macro-state) GT filtering: excludes microscopic sliver cells
    # while keeping precision computed against full GT (real FPs still penalize F1!).
    sig_gt_vk: set[tuple] = set()
    for vk, vw in gt_views.items():
        if not vw.visible or gt_meta is None:
            sig_gt_vk.add(vk)
        elif (
            gt_area_by_vk.get(vk, 0.0) >= float(min_cell_area_m2)
            and gt_vol_by_vk.get(vk, 0.0) >= float(min_cell_volume_m2rad)
        ):
            sig_gt_vk.add(vk)

    sig_nodes_found = len(sig_gt_vk & rec_vk)
    sig_node_recall = (sig_nodes_found / len(sig_gt_vk)) if sig_gt_vk else 1.0
    sig_node_f1 = (2.0 * np_ * sig_node_recall / (np_ + sig_node_recall)) if (np_ + sig_node_recall) > 0.0 else 0.0

    sig_gt_ek: set[frozenset[tuple]] = set()
    sig_gt_vis: set[frozenset[tuple]] = set()
    sig_gt_rel: set[frozenset[tuple]] = set()
    for ek, (vu, vv, cat) in gt_edges.items():
        uk, vk = vu.canonical_key(), vv.canonical_key()
        if uk not in sig_gt_vk or vk not in sig_gt_vk:
            continue
        if gt_meta is not None and gt_edge_meas and gt_edge_meas.get(ek, 0.0) < float(min_edge_measure):
            continue
        sig_gt_ek.add(ek)
        if cat == "visibility":
            sig_gt_vis.add(ek)
        elif cat == "relation":
            sig_gt_rel.add(ek)

    sig_edges_found = len(sig_gt_ek & rec_ek)
    sig_edge_recall = (sig_edges_found / len(sig_gt_ek)) if sig_gt_ek else 1.0
    sig_edge_f1 = (2.0 * ep_ * sig_edge_recall / (ep_ + sig_edge_recall)) if (ep_ + sig_edge_recall) > 0.0 else 0.0
    sig_vis_edge_recall = (len(sig_gt_vis & rec_ek) / len(sig_gt_vis)) if sig_gt_vis else 1.0
    sig_rel_edge_recall = (len(sig_gt_rel & rec_ek) / len(sig_gt_rel)) if sig_gt_rel else 1.0

    return GraphComparisonReport(
        gt_nodes=len(gt_vk),
        recon_nodes=len(rec_vk),
        gt_edges=len(gt_ek),
        recon_edges=len(rec_ek),
        gt_vis_edges=len(gt_vis),
        recon_vis_edges=len(rec_vis),
        gt_rel_edges=len(gt_rel),
        recon_rel_edges=len(rec_rel),
        node_precision=np_,
        node_recall=nr_,
        node_f1=nf1_,
        edge_precision=ep_,
        edge_recall=er_,
        edge_f1=ef1_,
        vis_edge_precision=vp_,
        vis_edge_recall=vr_,
        vis_edge_f1=vf1_,
        rel_edge_precision=rp_,
        rel_edge_recall=rr_,
        rel_edge_f1=rf1_,
        missing_nodes=missing_nodes,
        spurious_nodes=spurious_nodes,
        missing_vis_edges=missing_vis_edges,
        missing_rel_edges=missing_rel_edges,
        spurious_vis_edges=spurious_vis_edges,
        spurious_rel_edges=spurious_rel_edges,
        weighted_node_area_recall=w_node_area_rec,
        weighted_node_volume_recall=w_node_vol_rec,
        weighted_node_f1=w_node_f1,
        weighted_edge_recall=w_edge_rec,
        weighted_vis_edge_recall=w_vis_rec,
        weighted_rel_edge_recall=w_rel_rec,
        weighted_edge_f1=w_edge_f1,
        missing_nodes_area_share=max(0.0, 1.0 - w_node_area_rec),
        missing_nodes_volume_share=max(0.0, 1.0 - w_node_vol_rec),
        missing_edges_measure_share=max(0.0, 1.0 - w_edge_rec),
        sig_min_area_m2=float(min_cell_area_m2),
        sig_min_volume_m2rad=float(min_cell_volume_m2rad),
        sig_gt_nodes=len(sig_gt_vk),
        sig_nodes_found=sig_nodes_found,
        sig_node_recall=sig_node_recall,
        sig_node_f1=sig_node_f1,
        sig_gt_edges=len(sig_gt_ek),
        sig_edges_found=sig_edges_found,
        sig_edge_recall=sig_edge_recall,
        sig_edge_f1=sig_edge_f1,
        sig_vis_edge_recall=sig_vis_edge_recall,
        sig_rel_edge_recall=sig_rel_edge_recall,
    )
