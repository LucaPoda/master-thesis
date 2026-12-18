import math
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Dict, Tuple, Set, Optional
from core_types import SemanticState, SpatialRelation
from qsr_ontology import RELATION_DOMAINS


def _calibrate_confidence(raw_conf: float, temperature: float) -> float:
    """Applies logit temperature scaling (Guo et al., ICML 2017) to deflate overconfident VLM logits."""
    p = max(1e-4, min(1.0 - 1e-4, float(raw_conf)))
    if temperature <= 0.0 or abs(temperature - 1.0) < 1e-6:
        return p
    logit = math.log(p / (1.0 - p))
    scaled = max(-30.0, min(30.0, logit / temperature))
    return 1.0 / (1.0 + math.exp(-scaled))


@dataclass
class ObjectTrack:
    obj_id: str
    hits: int = 0
    misses: int = 0
    miss_elapsed_s: float = 0.0
    confirmed: bool = False
    mean_confidence: float = 0.8
    ungrounded_turns: int = 0


class SemanticTemporalFilter:
    """
    Time-Based Working Memory & Calibrated VLM Denoising Filter.

    Provides:
      1. Rate-Invariant Object Permanence (default tau_p = 0.65 s across 1-10 Hz VLM rates) with
         4-state hysteresis (Tentative -> Confirmed -> Coasting -> Deleted) and egomotion-aware
         decay during rapid turns.
      2. Dual Confirmation Hysteresis: requires confirmation_threshold hits on new objects AND
         relation_confirmation_threshold hits on new relations to reject 1-frame spurious FP edges.
      3. Confidence-Weighted Sliding-Window Relational Consensus calibrated via Temperature Scaling
         (Guo et al., ICML 2017), suppressing relation swaps, dropouts, and low-confidence ghosts.
    """

    def __init__(
        self,
        persistence_frames: Optional[int] = None,
        confirmation_threshold: int = 2,
        relation_window_size: int = 5,
        persistence_seconds: float = 0.65,
        relation_confirmation_threshold: Optional[int] = None,
        confidence_temperature: float = 1.8,
        min_confirm_confidence: float = 0.56,
        egomotion_decay_factor: float = 2.8,
        nominal_dt: float = 0.1,
        use_confidences: bool = True,
    ):
        self.nominal_dt = float(nominal_dt)
        if persistence_frames is not None:
            self.persistence_frames = int(persistence_frames)
            self.persistence_seconds = float(persistence_frames) * self.nominal_dt
        else:
            self.persistence_seconds = float(persistence_seconds)
            self.persistence_frames = int(round(self.persistence_seconds / max(self.nominal_dt, 1e-6)))

        self.confirmation_threshold = int(confirmation_threshold)
        self.relation_window_size = int(relation_window_size)
        if relation_confirmation_threshold is not None:
            self.relation_confirmation_threshold = int(relation_confirmation_threshold)
        else:
            # Default: match confirmation_threshold (2 in production, 1 when tests set confirmation_threshold=1)
            self.relation_confirmation_threshold = max(1, min(2, self.confirmation_threshold))

        self.confidence_temperature = float(confidence_temperature)
        self.min_confirm_confidence = float(min_confirm_confidence)
        self.egomotion_decay_factor = float(egomotion_decay_factor)
        self.use_confidences = bool(use_confidences)

        self.tracks: Dict[str, ObjectTrack] = {}
        # Relation buffers: (subject, target, domain) -> deque of (relation_str_or_None, calibrated_conf)
        self.relation_buffers: Dict[Tuple[str, str, str], deque] = {}
        self._confirmed_relation_keys: Set[Tuple[str, str, str]] = set()

    def _get_relation_domain(self, relation: str) -> str:
        return RELATION_DOMAINS.get(relation, "custom")

    def reset(self) -> None:
        """Resets internal working memory tracks and relational buffers."""
        self.tracks.clear()
        self.relation_buffers.clear()
        self._confirmed_relation_keys.clear()

    def _prune_relation_buffers(self, obj_id: str) -> None:
        keys_to_delete = [k for k in self.relation_buffers if k[0] == obj_id or k[1] == obj_id]
        for k in keys_to_delete:
            del self.relation_buffers[k]
            self._confirmed_relation_keys.discard(k)

    def update(
        self,
        raw_observation: SemanticState,
        dt: float = 0.1,
        angular_delta_deg: float = 0.0,
    ) -> SemanticState:
        """
        Processes an instantaneous (sanitized) VLM observation and returns a stabilized
        SemanticState with time-based object permanence and confidence-weighted relational consensus.
        """
        raw_visible = set(raw_observation.visible_objects)
        raw_obj_confs = raw_observation.object_confidences or {}
        raw_rel_confs = raw_observation.relation_confidences or {}
        dt_eff = max(float(dt), 1e-4)

        # -------------------------------------------------------------
        # 1. Update Tracks for Detected Objects (Asymmetric Hysteresis: Strict Admission)
        # -------------------------------------------------------------
        for obj_id in raw_visible:
            if self.use_confidences:
                c_raw = raw_obj_confs.get(obj_id, 0.85)
                c_cal = _calibrate_confidence(c_raw, self.confidence_temperature)
            else:
                c_cal = 1.0
            if obj_id not in self.tracks:
                track = ObjectTrack(
                    obj_id=obj_id,
                    hits=1,
                    misses=0,
                    miss_elapsed_s=0.0,
                    confirmed=False,
                    mean_confidence=c_cal,
                )
                if self.use_confidences:
                    req_conf_hits = (
                        self.confirmation_threshold
                        if track.mean_confidence >= self.min_confirm_confidence
                        else self.confirmation_threshold + 2
                    )
                    if track.hits >= req_conf_hits and track.mean_confidence >= 0.45:
                        track.confirmed = True
                else:
                    if track.hits >= self.confirmation_threshold:
                        track.confirmed = True
                self.tracks[obj_id] = track
            else:
                track = self.tracks[obj_id]
                track.hits += 1
                track.misses = 0
                track.miss_elapsed_s = 0.0
                track.mean_confidence = (0.7 * track.mean_confidence + 0.3 * c_cal) if self.use_confidences else 1.0
                if not track.confirmed:
                    if self.use_confidences:
                        req_conf_hits = (
                            self.confirmation_threshold
                            if track.mean_confidence >= self.min_confirm_confidence
                            else self.confirmation_threshold + 2
                        )
                        if track.hits >= req_conf_hits and track.mean_confidence >= 0.45:
                            track.confirmed = True
                    else:
                        if track.hits >= self.confirmation_threshold:
                            track.confirmed = True

        # -------------------------------------------------------------
        # 2. Update Tracks for Undetected Objects (Patient Retention for Confirmed Tracks)
        # -------------------------------------------------------------
        turn_accel = self.egomotion_decay_factor if abs(angular_delta_deg) > 5.0 else 1.0
        for obj_id, track in list(self.tracks.items()):
            if obj_id not in raw_visible:
                track.hits = 0
                track.misses += 1
                track.miss_elapsed_s += dt_eff * turn_accel
                if not track.confirmed:
                    # Strict admission: unconfirmed tracks expire immediately on miss
                    del self.tracks[obj_id]
                    self._prune_relation_buffers(obj_id)
                else:
                    # Asymmetric retention: confirmed tracks enjoy full tau_p coasting regardless of minor conf noise
                    if track.miss_elapsed_s > self.persistence_seconds + 1e-6:
                        del self.tracks[obj_id]
                        self._prune_relation_buffers(obj_id)

        # -------------------------------------------------------------
        # 3. Active Confirmed Objects Set
        # -------------------------------------------------------------
        active_objects: Set[str] = {
            obj_id
            for obj_id, track in self.tracks.items()
            if track.confirmed and track.miss_elapsed_s <= self.persistence_seconds + 1e-6
        }
        tracked_objects: Set[str] = set(self.tracks.keys())

        # -------------------------------------------------------------
        # 4. Relational Consensus (Confidence-Weighted Majority Voting + Hysteresis)
        # -------------------------------------------------------------
        # Buffer relations for ALL tracked objects (including Tentative) so newly confirmed
        # objects at frame N_c immediately inherit their N_c-frame relational support, while
        # 1-frame spurious relations between already-confirmed objects are cleanly rejected!
        raw_relations_by_key: Dict[Tuple[str, str, str], Tuple[str, float]] = {}
        for rel in raw_observation.relations:
            if rel.subject in tracked_objects and rel.target in tracked_objects and rel.subject != rel.target:
                domain = self._get_relation_domain(rel.relation)
                c_cal = _calibrate_confidence(raw_rel_confs.get(rel, 0.85), self.confidence_temperature) if self.use_confidences else 1.0
                key = (rel.subject, rel.target, domain)
                # Deterministic tie-breaking: keep highest-confidence relation within domain
                if key not in raw_relations_by_key or c_cal > raw_relations_by_key[key][1]:
                    raw_relations_by_key[key] = (rel.relation, c_cal)

        active_domain_keys = set(raw_relations_by_key.keys())
        for k in self.relation_buffers.keys():
            if k[0] in tracked_objects and k[1] in tracked_objects:
                active_domain_keys.add(k)

        for key in active_domain_keys:
            if key not in self.relation_buffers:
                self.relation_buffers[key] = deque(maxlen=self.relation_window_size)
            obs_pair = raw_relations_by_key.get(key, (None, 0.5))
            self.relation_buffers[key].append(obs_pair)

        filtered_relations: Set[SpatialRelation] = set()
        filtered_rel_confs: Dict[SpatialRelation, float] = {}
        stale_keys = []

        for key, buf in list(self.relation_buffers.items()):
            sub, tgt, _ = key
            if sub not in tracked_objects or tgt not in tracked_objects:
                stale_keys.append(key)
                continue

            non_none = [(idx, r, w) for idx, (r, w) in enumerate(buf) if r is not None]
            if not non_none:
                stale_keys.append(key)
                continue

            if sub not in active_objects or tgt not in active_objects:
                continue

            weighted_scores: Dict[str, float] = defaultdict(float)
            raw_counts: Dict[str, int] = defaultdict(int)
            last_idx: Dict[str, int] = {}
            none_weight = 0.0
            none_count = 0

            for idx, (r, w) in enumerate(buf):
                if r is None:
                    none_count += 1
                    none_weight += 0.5
                else:
                    weighted_scores[r] += w
                    raw_counts[r] += 1
                    last_idx[r] = idx

            best_rel = max(
                weighted_scores.keys(),
                key=lambda r: (round(weighted_scores[r], 6), raw_counts[r], last_idx[r]),
            )

            # Relation confirmation hysteresis: unconfirmed relations require consecutive trailing hits
            req_hits = 1 if key in self._confirmed_relation_keys else min(self.relation_confirmation_threshold, self.relation_window_size)
            if key not in self._confirmed_relation_keys and req_hits > 1:
                has_consecutive = len(buf) >= req_hits and all(buf[-j][0] == best_rel for j in range(1, req_hits + 1))
                can_emit = has_consecutive and weighted_scores[best_rel] >= none_weight * 0.8
            else:
                can_emit = raw_counts[best_rel] >= req_hits and raw_counts[best_rel] >= none_count and weighted_scores[best_rel] >= none_weight * 0.8

            if can_emit:
                sr = SpatialRelation(sub, best_rel, tgt)
                filtered_relations.add(sr)
                filtered_rel_confs[sr] = float(min(0.99, weighted_scores[best_rel] / max(raw_counts[best_rel], 1)))
                self._confirmed_relation_keys.add(key)
            elif key in self._confirmed_relation_keys and raw_counts[best_rel] < none_count:
                self._confirmed_relation_keys.discard(key)

        for key in stale_keys:
            if key in self.relation_buffers and all(x[0] is None for x in self.relation_buffers[key]):
                del self.relation_buffers[key]
                self._confirmed_relation_keys.discard(key)

        filtered_obj_confs = {oid: self.tracks[oid].mean_confidence for oid in active_objects} if self.use_confidences else {}
        return SemanticState(
            visible_objects=active_objects,
            relations=filtered_relations,
            object_confidences=filtered_obj_confs,
            relation_confidences=filtered_rel_confs if self.use_confidences else {},
            capture_timestamp=raw_observation.capture_timestamp,
        )
