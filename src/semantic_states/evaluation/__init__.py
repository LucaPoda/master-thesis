"""Evaluation, exact ground-truth graph, and grid fallback for Semantic States v4."""

from semantic_states.evaluation.exact_gt import ArrangementPlan, build_exact_arrangement_plan, build_exact_gt_graph
from semantic_states.evaluation.gt_grid import (
    GTStateGraph,
    GraphComparisonReport,
    build_reachable_gt_graph,
    compare_state_graphs,
)

__all__ = [
    "ArrangementPlan",
    "GTStateGraph",
    "GraphComparisonReport",
    "build_exact_arrangement_plan",
    "build_exact_gt_graph",
    "build_reachable_gt_graph",
    "compare_state_graphs",
]
