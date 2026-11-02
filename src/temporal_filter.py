from collections import deque, Counter
from dataclasses import dataclass
from typing import Dict, Tuple, Set, Optional
from core_types import SemanticState, SpatialRelation

RELATION_DOMAINS = {
    "left": "horizontal",
    "right": "horizontal",
    "front": "depth",
    "back": "depth",
    "on-top": "vertical",
    "under": "vertical",
    "over": "vertical",
    "on-bottom": "vertical",
    "near": "proximity",
}

@dataclass
class ObjectTrack:
    obj_id: str
    hits: int = 0
    misses: int = 0
    confirmed: bool = False

class SemanticTemporalFilter:
    """
    Working Memory / Short-Term Semantic Temporal Filter for VLM Denoising.
    Provides:
      1. Object Permanence with Track Management & Hysteresis (Tentative, Confirmed, Coasting, Deleted).
      2. Relational Consensus: Sliding-window majority voting to eliminate relation flickering and swaps.

    Theoretical Justification & Tuning:
      - Persistence Frames ($N_p = 5$, corresponding to 500ms at 10 Hz):
        Analytical trade-off between recovering sensory dropout bursts ($P_{drop}^5 < 0.01%$)
        and preventing "ghost landmarks" during rapid camera rotations (omega approx 60 deg/s).
        Matches human trans-saccadic iconic memory (Baddeley 1992, Cowan 2001) and MOT baselines (DeepSORT).
      - See detailed derivation in:
        `docs/04_thesis_report/theoretical_foundations_and_qa.md` (Section 3).
    """
    def __init__(self, persistence_frames: int = 5, confirmation_threshold: int = 2, relation_window_size: int = 5):
        self.persistence_frames = persistence_frames
        self.confirmation_threshold = confirmation_threshold
        self.relation_window_size = relation_window_size
        
        # Track map: obj_id -> ObjectTrack
        self.tracks: Dict[str, ObjectTrack] = {}
        # Relation buffers: (subject, target, domain) -> deque of observed relations / None
        self.relation_buffers: Dict[Tuple[str, str, str], deque] = {}

    def _get_relation_domain(self, relation: str) -> str:
        return RELATION_DOMAINS.get(relation, "custom")

    def reset(self) -> None:
        """Resets the internal tracking state and working memory."""
        self.tracks.clear()
        self.relation_buffers.clear()

    def _prune_relation_buffers(self, obj_id: str) -> None:
        """Removes all relation buffers associated with an expired/deleted object."""
        keys_to_delete = [k for k in self.relation_buffers if k[0] == obj_id or k[1] == obj_id]
        for k in keys_to_delete:
            del self.relation_buffers[k]

    def update(self, raw_observation: SemanticState) -> SemanticState:
        """
        Processes a raw instantaneous VLM observation and returns a filtered,
        stabilized SemanticState with object permanence and majority-voted relations.
        """
        raw_visible = set(raw_observation.visible_objects)

        # -------------------------------------------------------------
        # 1. Update Tracks for Detected Objects (Hits)
        # -------------------------------------------------------------
        for obj_id in raw_visible:
            if obj_id not in self.tracks:
                track = ObjectTrack(obj_id=obj_id, hits=1, misses=0, confirmed=False)
                if track.hits >= self.confirmation_threshold:
                    track.confirmed = True
                self.tracks[obj_id] = track
            else:
                track = self.tracks[obj_id]
                track.hits += 1
                track.misses = 0
                if track.hits >= self.confirmation_threshold:
                    track.confirmed = True

        # -------------------------------------------------------------
        # 2. Update Tracks for Undetected Objects (Misses / Coasting / Expiration)
        # -------------------------------------------------------------
        for obj_id, track in list(self.tracks.items()):
            if obj_id not in raw_visible:
                track.hits = 0
                track.misses += 1
                if not track.confirmed:
                    # Instantaneous false positive / hallucination: purge immediately
                    del self.tracks[obj_id]
                    self._prune_relation_buffers(obj_id)
                else:
                    if track.misses > self.persistence_frames:
                        # Expiration after grace period: delete track
                        del self.tracks[obj_id]
                        self._prune_relation_buffers(obj_id)

        # -------------------------------------------------------------
        # 3. Active Confirmed Objects Set
        # -------------------------------------------------------------
        active_objects: Set[str] = {
            obj_id for obj_id, track in self.tracks.items()
            if track.confirmed and track.misses <= self.persistence_frames
        }

        # -------------------------------------------------------------
        # 4. Relational Consensus (Majority Voting per Domain)
        # -------------------------------------------------------------
        # Index current frame's raw relations by (subject, target, domain)
        raw_relations_by_key: Dict[Tuple[str, str, str], str] = {}
        for rel in raw_observation.relations:
            if rel.subject in active_objects and rel.target in active_objects and rel.subject != rel.target:
                domain = self._get_relation_domain(rel.relation)
                raw_relations_by_key[(rel.subject, rel.target, domain)] = rel.relation

        # Identify all relevant domain keys between currently active pairs
        active_domain_keys = set(raw_relations_by_key.keys())
        for k in self.relation_buffers.keys():
            if k[0] in active_objects and k[1] in active_objects:
                active_domain_keys.add(k)

        # Update buffers
        for key in active_domain_keys:
            if key not in self.relation_buffers:
                self.relation_buffers[key] = deque(maxlen=self.relation_window_size)
            
            observed_rel = raw_relations_by_key.get(key, None)
            self.relation_buffers[key].append(observed_rel)

        # Extract majority-voted relations
        filtered_relations: Set[SpatialRelation] = set()
        stale_keys = []

        for key, buf in list(self.relation_buffers.items()):
            sub, tgt, _ = key
            if sub not in active_objects or tgt not in active_objects:
                stale_keys.append(key)
                continue

            candidates = [r for r in buf if r is not None]
            if not candidates:
                stale_keys.append(key)
                continue

            counts = Counter(candidates)
            none_count = sum(1 for r in buf if r is None)

            # Plurality with most recent observation breaking ties
            best_rel = max(counts.keys(), key=lambda r: (counts[r], [i for i, x in enumerate(buf) if x == r][-1]))
            
            # Emit relation if it holds majority against disappearance (None)
            if counts[best_rel] >= none_count:
                filtered_relations.add(SpatialRelation(sub, best_rel, tgt))

        for key in stale_keys:
            if key in self.relation_buffers and all(x is None for x in self.relation_buffers[key]):
                del self.relation_buffers[key]

        return SemanticState(visible_objects=active_objects, relations=filtered_relations)
