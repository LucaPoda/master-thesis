"""Thread-safe bounded LRU caches for static Web lab grids (scene, slice, s1_union, barrier_grid)."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any, Callable, Generic, Mapping, TypeVar

from semantic_states.core.config import QSRCfg, WebCfg, load_config
from semantic_states.core.types import ConeSensorConfig, View
from semantic_states.math.cone import format_view_key

K = TypeVar("K")
V = TypeVar("V")


class BoundedCache(Generic[K, V]):
    """Thread-safe bounded LRU cache with hit/miss counters."""

    def __init__(self, maxsize: int) -> None:
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._data: OrderedDict[K, V] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def get(self, key: K) -> V | None:
        with self._lock:
            val = self._data.get(key)
            if val is None:
                self._misses += 1
                return None
            self._hits += 1
            self._data.move_to_end(key)
            return val

    def set(self, key: K, value: V) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def get_or_compute(self, key: K, compute: Callable[[], V]) -> V:
        cached = self.get(key)
        if cached is not None:
            return cached
        val = compute()
        self.set(key, val)
        return val

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._hits = 0
            self._misses = 0


def scene_cache_key(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    bounds: tuple[float, float, float, float],
) -> tuple[Any, ...]:
    lm_key = tuple((k, round(v[0], 3), round(v[1], 3)) for k, v in sorted(objects.items()))
    c_key = (round(cfg.r_min, 3), round(cfg.r_max, 3), round(math.degrees(cfg.alpha), 2))
    b_key = tuple(round(float(v), 3) for v in bounds)
    return (lm_key, c_key, b_key)


def slice_cache_key(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    bounds: tuple[float, float, float, float],
    theta_deg: float,
    nx: int,
    ny: int,
) -> tuple[Any, ...]:
    return (scene_cache_key(objects, cfg, bounds), round(float(theta_deg), 1), int(nx), int(ny))


def _view_str(view: View) -> str:
    return format_view_key(
        tuple(sorted(view.visible)),
        tuple((r.kind, r.a, r.b) for r in view.relations),
    )


def s1_union_cache_key(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    view: View,
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    n_theta: int = 72,
) -> tuple[Any, ...]:
    return (
        tuple((k, round(v[0], 4), round(v[1], 4)) for k, v in sorted(objects.items())),
        round(cfg.r_min, 4),
        round(cfg.r_max, 4),
        round(cfg.alpha, 5),
        _view_str(view),
        tuple(round(float(x), 3) for x in bounds),
        int(nx),
        int(ny),
        int(n_theta),
    )


def barrier_grid_cache_key(
    objects: Mapping[str, tuple[float, float]],
    cfg: ConeSensorConfig,
    view: View,
    theta_deg: float,
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    beta: float,
    beta_excl: float,
) -> tuple[Any, ...]:
    return (
        tuple((k, round(v[0], 4), round(v[1], 4)) for k, v in sorted(objects.items())),
        round(cfg.r_min, 4),
        round(cfg.r_max, 4),
        round(cfg.alpha, 5),
        _view_str(view),
        round(float(theta_deg), 2),
        tuple(round(float(x), 3) for x in bounds),
        int(nx),
        int(ny),
        round(float(beta), 3),
        round(float(beta_excl), 3),
    )


class LabCaches:
    """Container of bounded LRU caches shared across lab API routes."""

    def __init__(
        self,
        scene_max: int = 24,
        slice_max: int = 64,
        s1_union_max: int = 96,
        barrier_grid_max: int = 96,
    ) -> None:
        self.scene: BoundedCache[tuple[Any, ...], dict[str, Any]] = BoundedCache(scene_max)
        self.slice: BoundedCache[tuple[Any, ...], dict[str, Any]] = BoundedCache(slice_max)
        self.s1_union: BoundedCache[tuple[Any, ...], dict[str, Any]] = BoundedCache(s1_union_max)
        self.barrier_grid: BoundedCache[tuple[Any, ...], dict[str, Any]] = BoundedCache(barrier_grid_max)

    @classmethod
    def from_config(cls, web_cfg: WebCfg) -> "LabCaches":
        return cls(
            scene_max=web_cfg.scene_cache_max,
            slice_max=web_cfg.slice_cache_max,
            s1_union_max=web_cfg.s1_union_cache_max,
            barrier_grid_max=web_cfg.barrier_grid_cache_max,
        )

    def clear(self) -> None:
        self.scene.clear()
        self.slice.clear()
        self.s1_union.clear()
        self.barrier_grid.clear()


lab_caches = LabCaches.from_config(load_config().web)


def arrangement_cache_key(
    objects: Mapping[str, tuple[float, float]],
    bounds: tuple[float, float, float, float],
    degeneracy_tol: float,
) -> tuple[Any, ...]:
    """Cache key independent of r_nyquist so Nyquist slider updates achieve 100% cache hit."""
    lm_key = tuple((k, round(v[0], 4), round(v[1], 4)) for k, v in sorted(objects.items()))
    b_key = tuple(round(float(x), 3) for x in bounds)
    return (lm_key, b_key, round(float(degeneracy_tol), 7))


def filtered_arrangement_cache_key(
    objects: Mapping[str, tuple[float, float]],
    bounds: tuple[float, float, float, float],
    mode: str,
    allowed_relations: set[tuple[str, str, str]],
    degeneracy_tol: float,
) -> tuple[Any, ...]:
    """Cache key for salience-filtered arrangements independent of r_nyquist."""
    rel_key = tuple(sorted((k, min(a, b), max(a, b)) for k, a, b in allowed_relations))
    return (arrangement_cache_key(objects, bounds, degeneracy_tol), mode.upper(), rel_key)


class QSRCaches:
    """Bounded LRU caches for QSR combinatorial geometry endpoints."""

    def __init__(self, arrangement_max: int = 48, salience_max: int = 64) -> None:
        self.arrangement: BoundedCache[tuple[Any, ...], dict[str, Any]] = BoundedCache(arrangement_max)
        self.filtered_arrangement: BoundedCache[tuple[Any, ...], Any] = BoundedCache(salience_max)

    @classmethod
    def from_config(cls, qsr_cfg: QSRCfg) -> "QSRCaches":
        return cls(
            arrangement_max=qsr_cfg.arrangement_cache_max,
            salience_max=qsr_cfg.salience_cache_max,
        )

    def clear(self) -> None:
        self.arrangement.clear()
        self.filtered_arrangement.clear()


qsr_caches = QSRCaches.from_config(load_config().qsr)

__all__ = [
    "BoundedCache",
    "LabCaches",
    "QSRCaches",
    "arrangement_cache_key",
    "barrier_grid_cache_key",
    "filtered_arrangement_cache_key",
    "lab_caches",
    "qsr_caches",
    "s1_union_cache_key",
    "scene_cache_key",
    "slice_cache_key",
]
