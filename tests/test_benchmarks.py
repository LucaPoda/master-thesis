# tests/test_benchmarks.py
import pytest
import sys
from pathlib import Path
from typing import Dict, List, Any

# Insert scripts/ directory into path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from run_benchmarks import (
    compute_semantic_jaccard,
    calculate_flickering_metrics,
    calculate_permanence_recall,
    calculate_dropout_survival_curve,
    calculate_gating_metrics,
    calculate_entropy_metrics,
    calculate_over_segmentation
)

class TestBenchmarkMetricsCalculations:
    """Verifies mathematical correctness of benchmark metrics."""

    def test_semantic_jaccard_identical(self):
        s1 = {"visible_objects": ["A", "B"], "relations": ["A_left_B"]}
        s2 = {"visible_objects": ["A", "B"], "relations": ["A_left_B"]}
        assert compute_semantic_jaccard(s1, s2) == 1.0

    def test_semantic_jaccard_disjoint(self):
        s1 = {"visible_objects": ["A"], "relations": []}
        s2 = {"visible_objects": ["B"], "relations": []}
        assert compute_semantic_jaccard(s1, s2) == 0.0

    def test_semantic_jaccard_both_empty(self):
        s1 = {"visible_objects": [], "relations": []}
        s2 = {"visible_objects": [], "relations": []}
        assert compute_semantic_jaccard(s1, s2) == 1.0

    def test_semantic_jaccard_partial_overlap(self):
        # s1: {A, B}, s2: {B, C} -> union: {A, B, C} (3), inter: {B} (1) -> 1/3
        s1 = {"visible_objects": ["A", "B"], "relations": []}
        s2 = {"visible_objects": ["B", "C"], "relations": []}
        assert pytest.approx(compute_semantic_jaccard(s1, s2), abs=1e-5) == 1.0 / 3.0

    def test_flickering_rate_calculation(self):
        telemetry = [
            {"filtered_vlm": {"visible_objects": ["A", "B"], "relations": []}},
            {"filtered_vlm": {"visible_objects": ["A", "B"], "relations": []}},  # J = 1.0
            {"filtered_vlm": {"visible_objects": ["A"], "relations": []}},       # J = 0.5
        ]
        jaccards, mean_j, flicker_rate = calculate_flickering_metrics(telemetry, "filtered_vlm")
        assert len(jaccards) == 2
        assert jaccards[0] == 1.0
        assert pytest.approx(jaccards[1], abs=1e-5) == 0.5
        assert pytest.approx(mean_j, abs=1e-5) == 0.75
        assert pytest.approx(flicker_rate, abs=1e-5) == 0.25

    def test_permanence_recall_calculation(self):
        telemetry = [
            # Frame 1: GT sees A and B; VLM drops B; Filter recovers B
            {
                "gt_semantic": {"visible_objects": ["A", "B"]},
                "raw_vlm": {"visible_objects": ["A"]},
                "filtered_vlm": {"visible_objects": ["A", "B"]}
            },
            # Frame 2: GT sees A and B; VLM drops B; Filter also drops B (missed recovery)
            {
                "gt_semantic": {"visible_objects": ["A", "B"]},
                "raw_vlm": {"visible_objects": ["A"]},
                "filtered_vlm": {"visible_objects": ["A"]}
            }
        ]
        tot_drops, rec_drops, recall_pct = calculate_permanence_recall(telemetry, "filtered_vlm")
        # Total dropouts: B in frame 1, B in frame 2 = 2
        assert tot_drops == 2
        # Recovered: B in frame 1 = 1
        assert rec_drops == 1
        assert pytest.approx(recall_pct, abs=1e-5) == 50.0

    def test_dropout_survival_curve(self):
        # Simulates an object 'A' undergoing a 3-frame dropout streak
        telemetry = [
            # Frame 0: Detected normally
            {"gt_semantic": {"visible_objects": ["A"]}, "raw_vlm": {"visible_objects": ["A"]}, "filtered_vlm": {"visible_objects": ["A"]}},
            # Frame 1: Drop 1 -> A preserved
            {"gt_semantic": {"visible_objects": ["A"]}, "raw_vlm": {"visible_objects": []}, "filtered_vlm": {"visible_objects": ["A"]}},
            # Frame 2: Drop 2 -> A preserved
            {"gt_semantic": {"visible_objects": ["A"]}, "raw_vlm": {"visible_objects": []}, "filtered_vlm": {"visible_objects": ["A"]}},
            # Frame 3: Drop 3 -> A expired / lost
            {"gt_semantic": {"visible_objects": ["A"]}, "raw_vlm": {"visible_objects": []}, "filtered_vlm": {"visible_objects": []}},
        ]
        curve = calculate_dropout_survival_curve(telemetry, "filtered_vlm", max_dropout_len=4)
        assert curve[1] == 100.0  # Survived drop 1
        assert curve[2] == 100.0  # Survived drop 2
        assert curve[3] == 0.0    # Did not survive drop 3

    def test_gating_metrics_calculation(self):
        telemetry = [
            {"inconsistencies_detected": 0, "gated": False},
            {"inconsistencies_detected": 2, "gated": True},
            {"inconsistencies_detected": 1, "gated": True},
            {"inconsistencies_detected": 0, "gated": False},
        ]
        inconsistencies, gated_steps, gating_rate = calculate_gating_metrics(telemetry)
        assert inconsistencies == 3
        assert gated_steps == 2
        assert pytest.approx(gating_rate, abs=1e-5) == 50.0

    def test_entropy_metrics_calculation(self):
        telemetry = [
            {"belief_entropy": 2.0},
            {"belief_entropy": 1.5},
            {"belief_entropy": 0.5},
            {"belief_entropy": 0.4},
            {"belief_entropy": 0.3},
            {"belief_entropy": 0.2},
            {"belief_entropy": 0.1},
        ]
        series, mean_h, conv_step = calculate_entropy_metrics(telemetry, threshold=1.2)
        assert len(series) == 7
        assert conv_step == 2  # At index 2, entropy <= 1.2 and stays for 5 frames

    def test_over_segmentation_calculation(self):
        # 4 nodes for 2 physical rooms -> 2.0
        assert calculate_over_segmentation(4, 2) == 2.0
        # 1 node for 1 room -> 1.0
        assert calculate_over_segmentation(1, 1) == 1.0
        # Zero rooms fallback
        assert calculate_over_segmentation(5, 0) == 5.0
