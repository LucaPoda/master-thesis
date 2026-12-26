"""Backward-compatible re-export of unified scenario generator `v3.scenarios`."""

from v3.scenarios import _fit_room_bounds, generate_2d_scenario

__all__ = ["_fit_room_bounds", "generate_2d_scenario"]
