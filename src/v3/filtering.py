"""Pure metric-free perception filtering pipeline & Bayesian HMM StateResolver (v3.1-C).

Zero simulator, oracle, web, or ROS imports — designed for thin ROS 2 wrapper nodes:
  raw View -> QSRSanitizerV3 -> TransitiveClosureV3 -> TemporalHysteresisFilterV3
           -> SemanticAgent + BayesianStateResolver
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from v3.config import FilteringCfg, HMMResolverCfg
from v3.ports import QualitativeSensor, RobotEnv
from v3.types import IN_FRONT_OF, LEFT_OF, ImageDetection, NodeID, Pose2D, Relation, View, VisualObservation

_RELATION_KINDS = (LEFT_OF, IN_FRONT_OF)


# ------------------------------------------------------------------ 1. QSRSanitizerV3


class QSRSanitizerV3:
    """Removes self-loops, out-of-FOV relations, antipodal conflicts, and directed cycles."""

    def sanitize(self, view: View) -> tuple[View, dict[str, int]]:
        vis = view.visible
        dropped_self = 0
        dropped_antipodal = 0
        broken_cycles = 0

        by_kind: dict[str, set[tuple[str, str]]] = {LEFT_OF: set(), IN_FRONT_OF: set()}
        for r in view.relations:
            if r.kind not in by_kind:
                continue
            if r.a == r.b or r.a not in vis or r.b not in vis:
                dropped_self += 1
                continue
            by_kind[r.kind].add((r.a, r.b))

        clean_rels: set[Relation] = set()
        for kind in _RELATION_KINDS:
            edges = by_kind[kind]
            # Resolve antipodal pairs (a,b) and (b,a) -> drop both (ambiguous)
            to_remove: set[tuple[str, str]] = set()
            for a, b in list(edges):
                if (b, a) in edges:
                    to_remove.add((a, b))
                    to_remove.add((b, a))
            if to_remove:
                dropped_antipodal += len(to_remove) // 2
                edges = edges - to_remove

            # Break remaining directed cycles deterministically (drop reverse lexicographic edge)
            edges, n_cyc = self._break_cycles(sorted(vis), edges)
            broken_cycles += n_cyc
            for a, b in edges:
                clean_rels.add(Relation(kind, a, b))

        return (
            View(vis, frozenset(clean_rels)),
            {
                "dropped_self": dropped_self,
                "dropped_antipodal": dropped_antipodal,
                "broken_cycles": broken_cycles,
            },
        )

    @staticmethod
    def _break_cycles(nodes: Sequence[str], edges: set[tuple[str, str]]) -> tuple[set[tuple[str, str]], int]:
        rem = set(edges)
        dropped = 0
        while True:
            cycle = QSRSanitizerV3._find_cycle(nodes, rem)
            if not cycle:
                break
            # Deterministic removal: drop lexicographically largest edge inside the cycle
            victim = max(cycle)
            rem.discard(victim)
            dropped += 1
        return rem, dropped

    @staticmethod
    def _find_cycle(nodes: Sequence[str], edges: set[tuple[str, str]]) -> list[tuple[str, str]]:
        adj: dict[str, list[str]] = {n: [] for n in nodes}
        for a, b in sorted(edges):
            adj.setdefault(a, []).append(b)
        color: dict[str, int] = {n: 0 for n in nodes}  # 0=unvis, 1=visiting, 2=done
        parent: dict[str, Optional[str]] = {}

        for start in nodes:
            if color.get(start, 0) != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            parent[start] = None
            while stack:
                u, idx = stack[-1]
                nbrs = adj.get(u, ())
                if idx >= len(nbrs):
                    color[u] = 2
                    stack.pop()
                    continue
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                c_v = color.get(v, 0)
                if c_v == 1:
                    # Reconstruct cycle edges
                    cyc_edges: list[tuple[str, str]] = [(u, v)]
                    cur = u
                    while cur != v and cur is not None:
                        p = parent.get(cur)
                        if p is not None:
                            cyc_edges.append((p, cur))
                        cur = p
                    return cyc_edges
                if c_v == 0:
                    color[v] = 1
                    parent[v] = u
                    stack.append((v, 0))
        return []


def has_relation_cycle(view: View) -> bool:
    """Return True if any relation predicate in `view` contains a directed cycle."""
    vis = sorted(view.visible)
    if len(vis) < 3:
        return False
    for kind in _RELATION_KINDS:
        edges: set[tuple[str, str]] = {
            (r.a, r.b)
            for r in view.relations
            if r.kind == kind and r.a in view.visible and r.b in view.visible and r.a != r.b
        }
        if edges and QSRSanitizerV3._find_cycle(vis, edges):
            return True
    return False


def is_complete_view(view: View) -> bool:
    """Return True iff every unordered visible pair has both LEFT_OF and IN_FRONT_OF."""
    vis = sorted(view.visible)
    if len(vis) < 2:
        return True
    present: set[tuple[str, str, str]] = set()
    for r in view.relations:
        if r.kind in _RELATION_KINDS and r.a in view.visible and r.b in view.visible and r.a != r.b:
            lo, hi = (r.a, r.b) if r.a < r.b else (r.b, r.a)
            present.add((r.kind, lo, hi))
    for i in range(len(vis)):
        lo = vis[i]
        for j in range(i + 1, len(vis)):
            hi = vis[j]
            if (LEFT_OF, lo, hi) not in present or (IN_FRONT_OF, lo, hi) not in present:
                return False
    return True


def _is_conceptual_neighbor(v1: View, v2: View, motion_kind: str) -> bool:
    """True iff v1 and v2 are 1-hop Freksa conceptual neighbors under motion_kind."""
    vis_diff = len(v1.visible ^ v2.visible)
    if vis_diff == 1:
        shared = v1.visible & v2.visible
        if len(shared) < 2:
            return True
        sub1 = {(r.kind, r.a, r.b) for r in v1.relations if r.a in shared and r.b in shared}
        sub2 = {(r.kind, r.a, r.b) for r in v2.relations if r.a in shared and r.b in shared}
        return sub1 == sub2
    # Top-K 1-for-1 nearest-object swap
    if (
        len(v1.visible) == len(v2.visible) >= 2
        and len(v1.visible - v2.visible) == 1
        and len(v2.visible - v1.visible) == 1
    ):
        shared = v1.visible & v2.visible
        if len(shared) < 2:
            return True
        sub1 = {(r.kind, r.a, r.b) for r in v1.relations if r.a in shared and r.b in shared}
        sub2 = {(r.kind, r.a, r.b) for r in v2.relations if r.a in shared and r.b in shared}
        return sub1 == sub2
    if vis_diff == 0 and motion_kind != "rot":
        return len(v1.relations ^ v2.relations) == 2
    return False


class KinematicConsistencyV3:
    """SE(2) Freksa / R1-R3 kinematic consistency validator with tempered likelihood gating."""

    def __init__(self, penalty_rate: float = 0.35, min_kappa: float = 0.15) -> None:
        self.penalty_rate = max(0.0, float(penalty_rate))
        self.min_kappa = max(0.01, min(1.0, float(min_kappa)))

    def score_violation(
        self,
        prev_view: View,
        curr_view: View,
        motion_kind: str,
        sign: int = 0,
        delta_s: Optional[float] = None,
        delta_theta: Optional[float] = None,
    ) -> float:
        """Score physical/Freksa violation magnitude >= 0 between consecutive views."""
        violation = 0.0
        is_pure_rot = (motion_kind == "rot") or (
            delta_s is not None
            and abs(delta_s) < 1e-3
            and delta_theta is not None
            and abs(delta_theta) > 1e-4
        )
        shared = prev_view.visible & curr_view.visible
        if is_pure_rot and len(shared) >= 2:
            prev_map: dict[tuple[str, str, str], int] = {}
            curr_map: dict[tuple[str, str, str], int] = {}
            for r in prev_view.relations:
                if r.kind in _RELATION_KINDS and r.a in shared and r.b in shared and r.a != r.b:
                    lo, hi, sgn = (r.a, r.b, 1) if r.a < r.b else (r.b, r.a, -1)
                    prev_map[(r.kind, lo, hi)] = sgn
            for r in curr_view.relations:
                if r.kind in _RELATION_KINDS and r.a in shared and r.b in shared and r.a != r.b:
                    lo, hi, sgn = (r.a, r.b, 1) if r.a < r.b else (r.b, r.a, -1)
                    curr_map[(r.kind, lo, hi)] = sgn
            for key, ps in prev_map.items():
                cs = curr_map.get(key)
                if cs is not None and cs != ps:
                    # Exact R2-R3 violation during pure rotation
                    violation += 2.0

        # Implausible simultaneous multi-object pop/drop during a tiny translation step
        n_vis_diff = len(prev_view.visible ^ curr_view.visible)
        if motion_kind == "trans" and delta_s is not None and abs(delta_s) < 0.08 and n_vis_diff >= 3:
            violation += 1.0 * (n_vis_diff - 2)

        # Mild R1 directional inconsistency on pure rotation when entry side is unambiguous
        if is_pure_rot and sign != 0 and len(shared) >= 1:
            appeared = curr_view.visible - prev_view.visible
            disappeared = prev_view.visible - curr_view.visible
            if len(appeared) == 1 and len(disappeared) == 0:
                new_obj = next(iter(appeared))
                for a in shared:
                    for r in curr_view.relations:
                        if r.kind == LEFT_OF and {r.a, r.b} == {new_obj, a}:
                            expected_left = new_obj if sign > 0 else a
                            if r.a != expected_left:
                                violation += 0.4

        # Mild penalty when a fundamental relation between co-visible objects is dropped
        if not is_complete_view(curr_view):
            violation += 0.5
        return violation

    def compute_kappa(self, violation: float) -> float:
        """Map violation score >= 0 to likelihood tempering exponent kappa in [min_kappa, 1.0]."""
        if violation <= 0.0:
            return 1.0
        return max(self.min_kappa, math.exp(-self.penalty_rate * violation))


# ------------------------------------------------------------------ 2. TransitiveClosureV3


class TransitiveClosureV3:
    """Completes strict partial orders strictly within `view.visible` (no recalled objects)."""

    def complete(self, view: View) -> View:
        vis = sorted(view.visible)
        if len(vis) < 3:
            return view
        out_rels: set[Relation] = set()
        for kind in _RELATION_KINDS:
            mat: set[tuple[str, str]] = {(r.a, r.b) for r in view.relations if r.kind == kind and r.a in view.visible and r.b in view.visible and r.a != r.b}
            for k in vis:
                for i in vis:
                    if i == k or (i, k) not in mat:
                        continue
                    for j in vis:
                        if j == i or j == k or (k, j) not in mat:
                            continue
                        # Never add contradictory inverse edge
                        if (j, i) not in mat:
                            mat.add((i, j))
            for a, b in mat:
                out_rels.add(Relation(kind, a, b))
        return View(view.visible, frozenset(out_rels))


# ------------------------------------------------------------------ 3. TemporalHysteresisFilterV3


@dataclass
class _ObjTrack:
    state: str = "TENTATIVE"  # "TENTATIVE" | "CONFIRMED" | "COASTING" | "DELETED"
    streak: int = 0
    coast_left: int = 0


class TemporalHysteresisFilterV3:
    """4-state Schmitt-trigger hysteresis + sliding relation consensus + R1-R3 motion gating."""

    def __init__(
        self,
        cfg: Optional[FilteringCfg] = None,
        *,
        obs_period_steps: int = 1,
        require_complete: bool = False,
        require_in_front_min_votes: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else FilteringCfg()
        self.obs_period_steps = max(1, int(obs_period_steps))
        self.require_complete = bool(require_complete)
        self.require_in_front_min_votes = bool(require_in_front_min_votes)
        self._eff_coast = (
            max(self.cfg.coast_frames, self.obs_period_steps + 2)
            if self.obs_period_steps > 1
            else self.cfg.coast_frames
        )
        self._sanitizer = QSRSanitizerV3()
        self._closure = TransitiveClosureV3()
        self._initialized = False
        self._objs: dict[str, _ObjTrack] = {}
        self._rel_windows: dict[tuple[str, str, str], deque[int]] = {}
        self._rel_confirmed: dict[tuple[str, str, str], int] = {}
        self._last_complete_view: Optional[View] = None
        self.rejected_r2r3_flips: int = 0
        self.post_hyst_broken_cycles: int = 0

    def reset(self) -> None:
        self._initialized = False
        self._objs.clear()
        self._rel_windows.clear()
        self._rel_confirmed.clear()
        self._last_complete_view = None
        self.rejected_r2r3_flips = 0
        self.post_hyst_broken_cycles = 0

    def _pair_key(self, kind: str, a: str, b: str) -> tuple[str, str, str, int]:
        if a < b:
            return (kind, a, b, 1)
        return (kind, b, a, -1)

    @staticmethod
    def _majority_sign(win: deque[int], fallback: Optional[int] = None) -> Optional[int]:
        if not win:
            return fallback
        pos = sum(1 for v in win if v > 0)
        neg = len(win) - pos
        if pos > neg:
            return 1
        if neg > pos:
            return -1
        return fallback

    def update(self, raw_view: View, motion_kind: str = "trans") -> View:
        c = self.cfg
        is_rot = motion_kind == "rot"
        prev_confirmed = {oid for oid, tr in self._objs.items() if tr.state in ("CONFIRMED", "COASTING")}

        if not self._initialized:
            self._initialized = True
            for oid in raw_view.visible:
                self._objs[oid] = _ObjTrack(state="CONFIRMED", streak=c.confirm_frames, coast_left=self._eff_coast)
            for r in raw_view.relations:
                if r.a in raw_view.visible and r.b in raw_view.visible and r.a != r.b:
                    kind, lo, hi, sgn = self._pair_key(r.kind, r.a, r.b)
                    key = (kind, lo, hi)
                    self._rel_windows[key] = deque([sgn] * min(2, c.rel_window), maxlen=c.rel_window)
                    self._rel_confirmed[key] = sgn
            init_out = self._closure.complete(raw_view)
            if is_complete_view(init_out):
                self._last_complete_view = init_out
            return init_out

        # 1. Object 4-state hysteresis (rate-aware coasting for async sensors)
        seen_set = set(raw_view.visible)
        for oid in seen_set:
            tr = self._objs.get(oid)
            if tr is None or tr.state == "DELETED":
                if c.confirm_frames <= 1:
                    self._objs[oid] = _ObjTrack(state="CONFIRMED", streak=1, coast_left=self._eff_coast)
                else:
                    self._objs[oid] = _ObjTrack(state="TENTATIVE", streak=1, coast_left=0)
            elif tr.state == "TENTATIVE":
                tr.streak += 1
                if tr.streak >= c.confirm_frames:
                    tr.state = "CONFIRMED"
                    tr.coast_left = self._eff_coast
            elif tr.state in ("COASTING", "CONFIRMED"):
                tr.state = "CONFIRMED"
                tr.streak = c.confirm_frames
                tr.coast_left = self._eff_coast

        decay = 1 + (c.egomotion_decay_rot if is_rot else 0)
        for oid in list(self._objs.keys()):
            if oid in seen_set:
                continue
            tr = self._objs[oid]
            if tr.state == "TENTATIVE":
                tr.state = "DELETED"
                tr.streak = 0
            elif tr.state == "CONFIRMED":
                tr.coast_left = self._eff_coast - decay
                if tr.coast_left <= 0:
                    tr.state = "DELETED"
                else:
                    tr.state = "COASTING"
            elif tr.state == "COASTING":
                tr.coast_left -= decay
                if tr.coast_left <= 0:
                    tr.state = "DELETED"

        tracked_vis = frozenset(
            oid for oid, tr in self._objs.items() if tr.state in ("TENTATIVE", "CONFIRMED", "COASTING")
        )
        confirmed_vis = frozenset(
            oid for oid, tr in self._objs.items() if tr.state in ("CONFIRMED", "COASTING")
        )

        # Motion-aware purge: purge stale relation history ONLY outside pure rotation
        # (during pure rotation R2-R3 guarantees relations cannot flip across FOV-edge flicker)
        if not is_rot:
            for rkey in [k for k in self._rel_confirmed if k[1] not in tracked_vis or k[2] not in tracked_vis]:
                self._rel_confirmed.pop(rkey, None)
            for rkey in [k for k in self._rel_windows if k[1] not in tracked_vis or k[2] not in tracked_vis]:
                self._rel_windows.pop(rkey, None)
        prev_rel_keys = set(self._rel_confirmed.keys())

        # 2. Extract observed relation signs across all tracked objects (incl. TENTATIVE buffering)
        obs_signs: dict[tuple[str, str, str], int] = {}
        for r in raw_view.relations:
            if r.a in tracked_vis and r.b in tracked_vis and r.a != r.b:
                kind, lo, hi, sgn = self._pair_key(r.kind, r.a, r.b)
                obs_signs[(kind, lo, hi)] = sgn

        # Buffer relation observations for pairs containing at least one TENTATIVE object
        for key, obs_sgn in obs_signs.items():
            if key[1] in confirmed_vis and key[2] in confirmed_vis:
                continue
            win = self._rel_windows.get(key)
            if win is None:
                win = deque(maxlen=c.rel_window)
                self._rel_windows[key] = win
            win.append(obs_sgn)

        # 3. Update relation sliding windows with R1-R3 gating during pure rotation
        vis_sorted = sorted(confirmed_vis)
        out_rels: set[Relation] = set()
        for i in range(len(vis_sorted)):
            lo = vis_sorted[i]
            for j in range(i + 1, len(vis_sorted)):
                hi = vis_sorted[j]
                both_were_conf = (lo in prev_confirmed) and (hi in prev_confirmed)
                for kind in _RELATION_KINDS:
                    key = (kind, lo, hi)
                    cur_sgn = self._rel_confirmed.get(key)
                    obs_sgn = obs_signs.get(key)
                    win = self._rel_windows.get(key)
                    if win is None:
                        win = deque(maxlen=c.rel_window)
                        self._rel_windows[key] = win

                    if obs_sgn is not None:
                        # Exact R2-R3 invariance: during pure rotation, continuously co-visible pair relations cannot flip!
                        if (
                            c.r1_r3_motion_gating
                            and is_rot
                            and both_were_conf
                            and key in prev_rel_keys
                            and cur_sgn is not None
                            and obs_sgn != cur_sgn
                        ):
                            self.rejected_r2r3_flips += 1
                            win.append(cur_sgn)
                        else:
                            win.append(obs_sgn)
                            if cur_sgn is None:
                                if self.require_in_front_min_votes and kind == "in_front_of":
                                    min_votes = max(2, math.ceil(c.rel_confirm_ratio * len(win)))
                                    pos = sum(1 for v in win if v > 0)
                                    neg = len(win) - pos
                                    if max(pos, neg) >= min_votes:
                                        maj = 1 if pos > neg else -1
                                        self._rel_confirmed[key] = maj
                                        cur_sgn = maj
                                elif len(win) >= 2:
                                    maj = self._majority_sign(win, fallback=obs_sgn)
                                    self._rel_confirmed[key] = maj
                                    cur_sgn = maj
                                else:
                                    self._rel_confirmed[key] = obs_sgn
                                    cur_sgn = obs_sgn
                            elif obs_sgn != cur_sgn:
                                opp = sum(1 for v in win if v == obs_sgn)
                                if opp / max(1, len(win)) >= c.rel_confirm_ratio:
                                    self._rel_confirmed[key] = obs_sgn
                                    cur_sgn = obs_sgn
                    elif cur_sgn is None and len(win) >= 2:
                        # Rescue a newly confirmed pair whose relation dropped on this exact frame
                        maj = self._majority_sign(win, fallback=None)
                        if maj is not None:
                            self._rel_confirmed[key] = maj
                            cur_sgn = maj

                    if cur_sgn is not None:
                        out_rels.add(Relation(kind, lo, hi) if cur_sgn > 0 else Relation(kind, hi, lo))

        raw_out = View(confirmed_vis, frozenset(out_rels))
        clean_out, s_stats = self._sanitizer.sanitize(raw_out)
        if s_stats["broken_cycles"] > 0:
            self.post_hyst_broken_cycles += s_stats["broken_cycles"]
            dropped_rels = raw_out.relations - clean_out.relations
            for dr in dropped_rels:
                kind, lo, hi, _sgn = self._pair_key(dr.kind, dr.a, dr.b)
                key = (kind, lo, hi)
                self._rel_confirmed.pop(key, None)
                win = self._rel_windows.get(key)
                if win is not None:
                    win.clear()
        final_out = self._closure.complete(clean_out)
        if is_complete_view(final_out):
            self._last_complete_view = final_out
        elif self.require_complete and self._last_complete_view is not None:
            return self._last_complete_view
        return final_out

    def get_diagnostics(self) -> dict[str, Any]:
        return {
            "rejected_r2r3_flips": int(self.rejected_r2r3_flips),
            "post_hyst_broken_cycles": int(self.post_hyst_broken_cycles),
            "confirmed_objects": sum(1 for t in self._objs.values() if t.state == "CONFIRMED"),
            "coasting_objects": sum(1 for t in self._objs.values() if t.state == "COASTING"),
            "eff_coast_frames": int(self._eff_coast),
        }


# ------------------------------------------------------------------ 4. FilteredQualitativeSensor


class FilteredQualitativeSensor:
    """Thin ROS-ready wrapper chaining Sanitizer -> TransitiveClosure -> TemporalHysteresis."""

    def __init__(
        self,
        inner: QualitativeSensor,
        cfg: Optional[FilteringCfg] = None,
        *,
        filter_mode: str = "hysteresis",
    ) -> None:
        self._inner = inner
        self.cfg = cfg if cfg is not None else FilteringCfg()
        self.filter_mode = str(filter_mode)
        prof = getattr(inner, "profile", None)
        obs_period = max(1, int(getattr(prof, "obs_period_steps", 1)))
        self._sanitizer = QSRSanitizerV3()
        self._closure = TransitiveClosureV3()
        self._temporal = TemporalHysteresisFilterV3(
            self.cfg,
            obs_period_steps=obs_period,
            require_complete=(self.filter_mode == "hysteresis"),
            require_in_front_min_votes=(self.filter_mode == "full_hmm"),
        )
        self._motion_kind: str = "trans"

        self.last_raw_view: Optional[View] = None
        self.last_filtered_view: Optional[View] = None
        self.last_visual: Optional[VisualObservation] = None
        self._vis_ema: dict[str, tuple[float, float]] = {}
        self._vis_ema_alpha: float = 0.35
        self._vis_ema_alpha_bearing: float = 0.35
        self._vis_ema_alpha_depth: float = 0.16
        self._vis_depth_jump_cap: float = 0.65
        self._last_vis_seq: int = -1
        self.dropped_self: int = 0
        self.dropped_antipodal: int = 0
        self.broken_cycles: int = 0

    @property
    def is_noisy(self) -> bool:
        return bool(getattr(self._inner, "is_noisy", False))

    @property
    def max_visible_objects(self) -> Optional[int]:
        return getattr(self._inner, "max_visible_objects", None)

    @property
    def observation_seq(self) -> int:
        return int(getattr(self._inner, "observation_seq", -1))

    def set_motion_kind(self, motion_kind: str) -> None:
        self._motion_kind = str(motion_kind or "trans")

    def reset(self) -> None:
        self._temporal.reset()
        self.last_raw_view = None
        self.last_filtered_view = None
        self.last_visual = None
        self._vis_ema.clear()
        self._last_vis_seq = -1
        self.dropped_self = 0
        self.dropped_antipodal = 0
        self.broken_cycles = 0
        if hasattr(self._inner, "reset"):
            self._inner.reset()

    def filter_view(self, raw_view: View, motion_kind: Optional[str] = None) -> View:
        """Pure ROS-ready entry point: sanitize + close + filter a raw View (no RobotEnv needed)."""
        self.last_raw_view = raw_view
        mk = self._motion_kind if motion_kind is None else str(motion_kind)
        if self.filter_mode == "none":
            self.last_filtered_view = raw_view
            return raw_view
        sanitized, stats = self._sanitizer.sanitize(raw_view)
        self.dropped_self += stats["dropped_self"]
        self.dropped_antipodal += stats["dropped_antipodal"]
        self.broken_cycles += stats["broken_cycles"]
        closed = self._closure.complete(sanitized)
        filtered = self._temporal.update(closed, motion_kind=mk)
        if has_relation_cycle(filtered):
            filtered, st2 = self._sanitizer.sanitize(filtered)
            self.broken_cycles += st2["broken_cycles"]
            filtered = self._closure.complete(filtered)
        k_max = self.max_visible_objects
        if k_max is not None and len(filtered.visible) > k_max:
            raw_set = raw_view.visible
            def _keep_key(oid: str) -> tuple[int, float, str]:
                in_raw = 0 if oid in raw_set else 1
                ema = self._vis_ema.get(oid)
                depth = float(ema[1]) if ema is not None else 1e6
                return (in_raw, depth, oid)
            kept = frozenset(sorted(filtered.visible, key=_keep_key)[:k_max])
            rels = frozenset(r for r in filtered.relations if r.a in kept and r.b in kept)
            filtered = View(kept, rels)
        self.last_filtered_view = filtered
        return filtered

    def _update_ephemeral_visual(self, filtered_view: View) -> None:
        raw_vis: Optional[VisualObservation] = getattr(self._inner, "last_visual", None)
        if raw_vis is None:
            self.last_visual = None
            return
        vis_set = filtered_view.visible
        # Clear immediately when an object leaves the current filtered view (zero persistent memory)
        for oid in [k for k in self._vis_ema if k not in vis_set]:
            self._vis_ema.pop(oid, None)
        raw_map = raw_vis.by_id()
        fresh_frame = int(raw_vis.seq) != self._last_vis_seq
        self._last_vis_seq = int(raw_vis.seq)
        noisy_mode = self.is_noisy
        w_b = self._vis_ema_alpha_bearing
        w_r = self._vis_ema_alpha_depth
        r_cap = self._vis_depth_jump_cap
        tan_a = math.tan(min(float(raw_vis.alpha), math.radians(85.0)))
        dets: list[ImageDetection] = []
        for oid in sorted(vis_set):
            rd = raw_map.get(oid)
            if rd is not None:
                if not noisy_mode:
                    b_s, r_s = float(rd.bearing), float(rd.depth)
                elif oid in self._vis_ema and not fresh_frame:
                    b_s, r_s = self._vis_ema[oid]
                elif oid in self._vis_ema:
                    bp, rp = self._vis_ema[oid]
                    db = math.atan2(math.sin(rd.bearing - bp), math.cos(rd.bearing - bp))
                    b_s = math.atan2(math.sin(bp + w_b * db), math.cos(bp + w_b * db))
                    dr = max(-r_cap, min(r_cap, float(rd.depth) - rp))
                    r_s = rp + w_r * dr
                else:
                    b_s, r_s = float(rd.bearing), float(rd.depth)
                self._vis_ema[oid] = (b_s, r_s)
            elif oid in self._vis_ema:
                # Coasting frame: reuse ephemeral in-frame value only while still coasting
                b_s, r_s = self._vis_ema[oid]
            else:
                continue
            u_x = max(-1.0, min(1.0, math.tan(max(-1.45, min(1.45, b_s))) / max(tan_a, 1e-6)))
            dets.append(
                ImageDetection(
                    obj_id=oid,
                    bearing=b_s,
                    u_x=u_x,
                    depth=r_s,
                    margin_left=float(raw_vis.alpha - b_s),
                    margin_right=float(raw_vis.alpha + b_s),
                    margin_near=float(r_s - raw_vis.r_min),
                    margin_far=float(raw_vis.r_max - r_s),
                )
            )
        self.last_visual = VisualObservation(
            detections=tuple(dets),
            alpha=float(raw_vis.alpha),
            r_min=float(raw_vis.r_min),
            r_max=float(raw_vis.r_max),
            seq=int(raw_vis.seq),
        )

    def observe(self, env: RobotEnv) -> View:
        raw = self._inner.observe(env)
        filtered = self.filter_view(raw, motion_kind=self._motion_kind)
        self._update_ephemeral_visual(filtered)
        return filtered

    def observe_visual(self, env: RobotEnv) -> VisualObservation:
        if self.last_visual is None:
            self.observe(env)
        assert self.last_visual is not None
        return self.last_visual

    def get_diagnostics(self) -> dict[str, Any]:
        d = self._temporal.get_diagnostics()
        d.update(
            {
                "filter_mode": self.filter_mode,
                "dropped_self": int(self.dropped_self),
                "dropped_antipodal": int(self.dropped_antipodal),
                "broken_cycles": int(self.broken_cycles),
            }
        )
        if hasattr(self._inner, "get_diagnostics"):
            d["sensor"] = self._inner.get_diagnostics()
        return d


# ------------------------------------------------------------------ 5. BayesianStateResolver (Recursive Bayes)


class BayesianStateResolver:
    """Recursive Bayesian StateResolver with kinematic tempering & completeness/acyclicity guards."""

    is_recursive_bayes: bool = True

    def __init__(
        self,
        cfg: Optional[HMMResolverCfg] = None,
        *,
        enable_r1_r3_gating: bool = True,
    ) -> None:
        self.cfg = cfg if cfg is not None else HMMResolverCfg()
        self.enable_r1_r3_gating = bool(enable_r1_r3_gating)
        self._kinematic = KinematicConsistencyV3(
            penalty_rate=self.cfg.tempering_penalty_rate,
            min_kappa=self.cfg.tempering_min_kappa,
        )
        self._belief: dict[int, float] = {}
        self._p_new: float = 0.0
        self._new_node_streak: int = 0
        self._pending_new_view: Optional[View] = None
        self._last_obs_seq: int = -1
        self._last_resolved_view: Optional[View] = None
        self._last_pose_hint: Optional[Pose2D] = None
        self.suppressed_splits: int = 0
        self._last_entropy: float = 0.0
        self._last_confidence: float = 1.0
        self._last_kappa: float = 1.0
        self._last_violation: float = 0.0

    @property
    def is_uncertain(self) -> bool:
        """True when a novel state is pending confirmation or belief entropy is elevated."""
        return bool(
            self._pending_new_view is not None
            or self._last_entropy > 0.75
            or self._last_confidence < 0.70
        )

    def reset(self) -> None:
        self._belief.clear()
        self._p_new = 0.0
        self._new_node_streak = 0
        self._pending_new_view = None
        self._last_obs_seq = -1
        self._last_resolved_view = None
        self._last_pose_hint = None
        self.suppressed_splits = 0
        self._last_entropy = 0.0
        self._last_confidence = 1.0
        self._last_kappa = 1.0
        self._last_violation = 0.0

    def _obs_log_likelihood(self, obs: View, cand: View) -> float:
        p_miss = min(0.49, max(1e-4, self.cfg.p_obj_miss))
        p_fp = min(0.49, max(1e-4, self.cfg.p_obj_fp))
        p_flip = min(0.49, max(1e-4, self.cfg.p_rel_flip))
        # Asymmetric relation flip likelihood: bearing left_of is sharper than noisy depth in_front_of
        p_left = max(0.02, 0.45 * p_flip)
        p_front = min(0.45, 1.8 * p_flip)

        n_match = len(cand.visible & obs.visible)
        n_miss = len(cand.visible - obs.visible)
        n_fp = len(obs.visible - cand.visible)

        ll = (
            n_match * math.log(1.0 - p_miss)
            + n_miss * math.log(p_miss)
            + n_fp * math.log(p_fp)
        )

        # Pairwise relation comparison strictly over shared visible pairs.
        # Dropped relations (os is None) are marginalized out cleanly (0.0 contribution).
        shared = sorted(cand.visible & obs.visible)
        if len(shared) >= 2:
            cand_map: dict[tuple[str, str, str], int] = {}
            obs_map: dict[tuple[str, str, str], int] = {}
            for r in cand.relations:
                lo, hi, sgn = (r.a, r.b, 1) if r.a < r.b else (r.b, r.a, -1)
                cand_map[(r.kind, lo, hi)] = sgn
            for r in obs.relations:
                lo, hi, sgn = (r.a, r.b, 1) if r.a < r.b else (r.b, r.a, -1)
                obs_map[(r.kind, lo, hi)] = sgn
            for i in range(len(shared)):
                lo = shared[i]
                for j in range(i + 1, len(shared)):
                    hi = shared[j]
                    for kind in _RELATION_KINDS:
                        cs = cand_map.get((kind, lo, hi))
                        os = obs_map.get((kind, lo, hi))
                        if cs is None or os is None:
                            continue
                        p_r = p_left if kind == "left_of" else p_front
                        if cs == os:
                            ll += math.log(1.0 - p_r)
                        else:
                            ll += math.log(p_r)
        return ll

    def _new_node_log_likelihood(self, obs: View) -> float:
        p_miss = min(0.49, max(1e-4, self.cfg.p_obj_miss))
        p_flip = min(0.49, max(1e-4, self.cfg.p_rel_flip))
        # Calibrated below an exact match on an existing node, but above any 1-object or 1-relation mismatch!
        return (
            len(obs.visible) * math.log(1.0 - p_miss)
            + len(obs.relations) * math.log(1.0 - p_flip)
            + math.log(0.65)
        )

    def _edge_compatible(self, cur_view: View, nbr_view: View, motion_kind: str) -> bool:
        if not self.enable_r1_r3_gating:
            return True
        if motion_kind == "rot":
            # Pure rotation cannot change relations between already co-visible objects (R2-R3)
            shared = cur_view.visible & nbr_view.visible
            if len(shared) < 2:
                return True
            cur_sub = {(r.kind, r.a, r.b) for r in cur_view.relations if r.a in shared and r.b in shared}
            nbr_sub = {(r.kind, r.a, r.b) for r in nbr_view.relations if r.a in shared and r.b in shared}
            return cur_sub == nbr_sub
        return True

    def _predict(
        self,
        graph: Any,
        current_node: NodeID,
        motion_kind: str,
        sign: int = 0,
        delta_s: Optional[float] = None,
        delta_theta: Optional[float] = None,
    ) -> tuple[dict[int, float], float]:
        """Recursive Bayes motion prediction: bel_bar(x') = sum_x T(x' | x, u) bel(x)."""
        c = self.cfg
        nids = [int(n) for n in graph.node_ids()]
        nid_set = set(nids)
        cur_id = int(current_node)

        # Normalize previous belief over live nodes (fallback to Dirac at current_node)
        prev_bel: dict[int, float] = {k: max(0.0, float(v)) for k, v in self._belief.items() if k in nid_set}
        b_sum = sum(prev_bel.values())
        if b_sum <= 1e-9:
            prev_bel = {cur_id: 1.0}
        else:
            prev_bel = {k: v / b_sum for k, v in prev_bel.items()}

        # Motion-conditioned stay probability (tiny motion or pure rotation favors staying)
        eff_stay = float(c.stay_prob)
        if motion_kind == "rot":
            eff_stay = min(0.92, eff_stay + 0.06)
        if delta_s is not None and delta_theta is not None:
            if abs(delta_s) < 0.015 and abs(delta_theta) < 0.02:
                eff_stay = min(0.94, eff_stay + 0.08)

        p_new_prior = max(1e-6, float(c.new_node_prior))
        non_new_mass = max(0.0, 1.0 - p_new_prior)
        prior: dict[int, float] = {nid: 0.0 for nid in nids}

        for x_id, bx in prev_bel.items():
            if bx <= 1e-6:
                continue
            x_node = NodeID(x_id)
            x_view = graph.view_of(x_node)
            nbr_map = graph.neighbors(x_node)
            nbr_ids = [int(n) for n in nbr_map.keys() if int(n) in nid_set]
            other_ids = [nid for nid in nids if nid != x_id and nid not in nbr_ids]

            move_pool = 1.0 - eff_stay
            prior[x_id] += bx * eff_stay

            if nbr_ids:
                weights: dict[int, float] = {}
                for n_int in nbr_ids:
                    n_node = NodeID(n_int)
                    info = nbr_map[n_node]
                    w = 1.0 if self._edge_compatible(x_view, graph.view_of(n_node), motion_kind) else 0.12
                    if motion_kind in info.kinds:
                        w *= 1.25
                    if sign != 0 and (x_node, n_node, motion_kind, sign) in info.moves:
                        w *= 1.4
                    weights[n_int] = w
                w_sum = sum(weights.values())
                if other_ids:
                    lc_share = max(0.0, min(0.6, float(c.unexplored_lc_share)))
                    reloc_mass = max(float(c.reloc_prob), move_pool * lc_share)
                    reloc_mass = min(move_pool * 0.65, reloc_mass)
                    nbr_mass = move_pool - reloc_mass
                else:
                    reloc_mass = 0.0
                    nbr_mass = move_pool
                for n_int, w in weights.items():
                    prior[n_int] += bx * nbr_mass * (w / max(1e-9, w_sum))
                if other_ids and reloc_mass > 0.0:
                    o_weights = {
                        o_int: (
                            8.0
                            if _is_conceptual_neighbor(x_view, graph.view_of(NodeID(o_int)), motion_kind)
                            else 0.25
                        )
                        for o_int in other_ids
                    }
                    ow_sum = max(1e-9, sum(o_weights.values()))
                    for o_int, ow in o_weights.items():
                        prior[o_int] += bx * reloc_mass * (ow / ow_sum)
            elif other_ids:
                o_weights = {
                    o_int: (
                        8.0
                        if _is_conceptual_neighbor(x_view, graph.view_of(NodeID(o_int)), motion_kind)
                        else 0.25
                    )
                    for o_int in other_ids
                }
                ow_sum = max(1e-9, sum(o_weights.values()))
                for o_int, ow in o_weights.items():
                    prior[o_int] += bx * move_pool * (ow / ow_sum)
            else:
                prior[x_id] += bx * move_pool

        p_sum = sum(prior.values())
        if p_sum > 1e-12:
            scale = non_new_mass / p_sum
            prior = {k: max(1e-9, v * scale) for k, v in prior.items()}
        return prior, p_new_prior

    def resolve(
        self,
        view: View,
        graph: Any,
        current_node: Optional[NodeID] = None,
        pose_hint: Optional[Pose2D] = None,
        motion_kind: str = "trans",
        obs_seq: Optional[int] = None,
        sign: int = 0,
        delta_s: Optional[float] = None,
        delta_theta: Optional[float] = None,
    ) -> NodeID:
        # Use explicit local (delta_s, delta_theta) from agent/LocalOdometry; fall back to
        # pose_hint delta only when explicit deltas are absent. Reset on motion_kind == "start".
        if motion_kind == "start" or current_node is None:
            self._last_pose_hint = pose_hint
        else:
            if delta_s is None and pose_hint is not None and self._last_pose_hint is not None:
                delta_s = math.hypot(
                    pose_hint.x - self._last_pose_hint.x,
                    pose_hint.y - self._last_pose_hint.y,
                )
            if delta_theta is None and pose_hint is not None and self._last_pose_hint is not None:
                dth_raw = pose_hint.theta - self._last_pose_hint.theta
                delta_theta = math.atan2(math.sin(dth_raw), math.cos(dth_raw))
            if sign == 0 and motion_kind == "rot" and delta_theta is not None and abs(delta_theta) > 1e-4:
                sign = 1 if delta_theta > 0.0 else -1
            if pose_hint is not None:
                self._last_pose_hint = pose_hint

        nids = graph.node_ids()
        if current_node is None or not nids:
            existing = graph.nodes_for_view(view)
            nid = existing[0] if existing else graph.add_node(view)
            self._belief = {int(nid): 1.0}
            self._p_new = 0.0
            self._last_confidence = 1.0
            self._last_entropy = 0.0
            self._last_kappa = 1.0
            self._last_violation = 0.0
            if obs_seq is not None and obs_seq >= 0:
                self._last_obs_seq = int(obs_seq)
            self._last_resolved_view = view
            return nid

        cur_id = int(current_node)
        cur_view = graph.view_of(current_node)

        # Prevent sample-and-hold double-counting: re-applying the exact same
        # (view, obs_seq) would raise L(z|x) to a spurious power L(z|x)^k.
        is_stale_repeat = (
            obs_seq is not None
            and obs_seq >= 0
            and int(obs_seq) == self._last_obs_seq
            and self._last_resolved_view == view
        )
        if is_stale_repeat:
            return current_node

        # Fast path only when belief is already strongly concentrated on current_node
        if (
            view == cur_view
            and self._belief.get(cur_id, 0.0) >= 0.92
            and self._pending_new_view is None
        ):
            self._new_node_streak = 0
            if obs_seq is not None and obs_seq >= 0:
                self._last_obs_seq = int(obs_seq)
            self._last_resolved_view = view
            self._belief = {cur_id: 0.96}
            self._p_new = 0.04
            self._last_confidence = 0.96
            self._last_entropy = 0.0
            self._last_kappa = 1.0
            self._last_violation = 0.0
            return current_node

        # 1. Recursive Bayes predict step
        c = self.cfg
        prior, p_new_prior = self._predict(
            graph,
            current_node,
            motion_kind=motion_kind,
            sign=sign,
            delta_s=delta_s,
            delta_theta=delta_theta,
        )

        # 2. SE(2) kinematic consistency & tempered likelihood exponent kappa
        violation = self._kinematic.score_violation(
            cur_view,
            view,
            motion_kind=motion_kind,
            sign=sign,
            delta_s=delta_s,
            delta_theta=delta_theta,
        )
        kappa = self._kinematic.compute_kappa(violation)
        self._last_violation = float(violation)
        self._last_kappa = float(kappa)

        view_complete = is_complete_view(view)
        view_cyclic = has_relation_cycle(view)

        # 3. Tempered log-posterior update over known nodes + NEW_NODE
        log_post: dict[int, float] = {}
        for nid in nids:
            nid_int = int(nid)
            pr = max(1e-9, prior.get(nid_int, 1e-6))
            log_post[nid_int] = math.log(pr) + kappa * self._obs_log_likelihood(view, graph.view_of(nid))

        if (not view_complete) or view_cyclic:
            # Hard invariant: incomplete or cyclic observations may NEVER birth a NEW_NODE
            log_new = -1e6
        else:
            log_new = math.log(max(1e-9, p_new_prior)) + kappa * self._new_node_log_likelihood(view)

        max_lp = max(max(log_post.values()), log_new)
        unnorm = {nid: math.exp(lp - max_lp) for nid, lp in log_post.items()}
        unnorm_new = math.exp(log_new - max_lp) if log_new > -1e5 else 0.0
        z = max(1e-12, sum(unnorm.values()) + unnorm_new)
        self._belief = {nid: val / z for nid, val in unnorm.items()}
        self._p_new = unnorm_new / z

        probs = list(self._belief.values()) + [self._p_new]
        self._last_entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 1e-12)

        best_nid = max(self._belief, key=lambda k: self._belief[k])
        best_p = self._belief[best_nid]

        # If view matches current_node cleanly, clear any pending novel streak
        if view == cur_view:
            self._new_node_streak = 0
            self._pending_new_view = None
            if obs_seq is not None and obs_seq >= 0:
                self._last_obs_seq = int(obs_seq)

        self._last_resolved_view = view

        # 4. Exact match on an existing node: switch with MAP hysteresis
        exact_matches = graph.nodes_for_view(view)
        if exact_matches:
            em = exact_matches[0]
            em_int = int(em)
            self._new_node_streak = 0
            self._pending_new_view = None
            if obs_seq is not None and obs_seq >= 0:
                self._last_obs_seq = int(obs_seq)
            if em_int == cur_id:
                self._last_confidence = float(self._belief.get(cur_id, best_p))
                return current_node
            em_p = float(self._belief.get(em_int, 0.0))
            req_thresh = 0.45 if kappa >= 0.65 else float(c.switch_threshold)
            if em_p >= req_thresh or (em_int == best_nid and em_p >= float(c.switch_threshold)):
                self._last_confidence = em_p
                return em
            # Not yet enough posterior mass to switch -> stay on current_node without flicker
            self._last_confidence = float(self._belief.get(cur_id, best_p))
            return current_node

        # 5. Novel view: enforce completeness, acyclicity, kinematic plausibility, and distinct-sample persistence
        if (not view_complete) or view_cyclic or (kappa < 0.65):
            self.suppressed_splits += 1
            self._new_node_streak = 0
            self._pending_new_view = None
            if obs_seq is not None and obs_seq >= 0:
                self._last_obs_seq = int(obs_seq)
            # Still allow MAP switch to an existing complete node if posterior strongly favors it
            req_thresh = 0.45 if kappa >= 0.65 else float(c.switch_threshold)
            if best_nid != cur_id and best_p >= req_thresh:
                self._last_confidence = float(best_p)
                return NodeID(best_nid)
            self._last_confidence = float(self._belief.get(cur_id, best_p))
            return current_node

        is_fresh = (obs_seq is None) or (obs_seq < 0) or (int(obs_seq) != self._last_obs_seq)
        if self._pending_new_view == view:
            if is_fresh:
                self._new_node_streak += 1
        else:
            self._pending_new_view = view
            self._new_node_streak = 1
        if obs_seq is not None and obs_seq >= 0:
            self._last_obs_seq = int(obs_seq)

        # Joint likelihood ratio of k consecutive DISTINCT identical novel observations:
        # P(NEW_NODE) * L(view|NEW)^(k*kappa)  vs  P(best_existing) * L(view|best_existing)^(k*kappa)
        k = self._new_node_streak
        log_new_k = math.log(max(1e-9, p_new_prior)) + k * kappa * self._new_node_log_likelihood(view)
        best_pr = max(1e-9, prior.get(int(best_nid), 1e-6))
        log_best_k = math.log(best_pr) + k * kappa * self._obs_log_likelihood(view, graph.view_of(NodeID(best_nid)))

        n_vis = len(view.visible)
        req_k = c.new_node_confirm_steps if n_vis <= 2 else max(c.new_node_confirm_steps + 2, 5)
        if motion_kind == "rot" and n_vis > len(cur_view.visible) and n_vis >= 3:
            req_k += 1

        if k >= req_k and (
            self._p_new >= float(c.new_node_belief_threshold) or log_new_k > log_best_k
        ):
            new_id = graph.add_node(view)
            self._belief = {nid: p * 0.15 for nid, p in self._belief.items()}
            self._belief[int(new_id)] = 0.85
            self._p_new = 0.02
            self._new_node_streak = 0
            self._pending_new_view = None
            self._last_confidence = 0.85
            return new_id

        self.suppressed_splits += 1
        self._last_confidence = float(best_p)
        return current_node

    def last_belief_summary(self) -> dict[str, Any]:
        top = sorted(self._belief.items(), key=lambda kv: kv[1], reverse=True)[:4]
        return {
            "confidence": round(float(self._last_confidence), 4),
            "p_new_node": round(float(self._p_new), 4),
            "entropy": round(float(self._last_entropy), 4),
            "kappa": round(float(self._last_kappa), 4),
            "violation": round(float(self._last_violation), 4),
            "suppressed_splits": int(self.suppressed_splits),
            "top_nodes": [[int(k), round(float(v), 4)] for k, v in top],
        }
