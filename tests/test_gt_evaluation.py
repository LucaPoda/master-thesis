"""Unit tests for post-hoc Ground Truth Oracle replay and perception accuracy."""

from gt_evaluation import (
    parse_relation_string,
    state_from_telemetry_dict,
    evaluate_perception_vs_gt,
    run_gt_oracle_replay,
)


def test_parse_relation_with_underscores_in_object_ids():
    rel = parse_relation_string("TABLE_46_on-top_ONTOP_47")
    assert rel is not None
    assert rel.subject == "TABLE_46"
    assert rel.relation == "on-top"
    assert rel.target == "ONTOP_47"

    rel2 = parse_relation_string("DESK_1_on-bottom_CHAIR_2")
    assert rel2 is not None
    assert rel2.subject == "DESK_1"
    assert rel2.relation == "on-bottom"
    assert rel2.target == "CHAIR_2"


def test_evaluate_perception_vs_gt_ranks_recovery():
    telemetry = [
        {
            "gt_semantic": {"visible_objects": ["A_1", "B_2"], "relations": ["A_1_left_B_2"]},
            "raw_vlm": {"visible_objects": ["A_1"], "relations": []},
            "filtered_vlm": {"visible_objects": ["A_1", "B_2"], "relations": []},
            "inferred_vlm": {"visible_objects": ["A_1", "B_2"], "relations": ["A_1_left_B_2"]},
        }
    ]
    res = evaluate_perception_vs_gt(telemetry)
    assert res["raw_vlm"]["object_f1"] < res["filtered_vlm"]["object_f1"]
    assert res["filtered_vlm"]["relation_f1"] < res["inferred_vlm"]["relation_f1"]
    assert res["inferred_vlm"]["mean_jaccard_vs_gt"] == 1.0


def test_run_gt_oracle_replay_detects_loop_closure_and_distance():
    # Two ticks at pose (0,0), one step forward to (5,0) with different scene, return to (0,0)
    t_scene1 = {"visible_objects": ["T_1", "C_2"], "relations": ["T_1_left_C_2", "C_2_right_T_1"]}
    t_scene2 = {"visible_objects": ["D_3", "L_4"], "relations": ["D_3_front_L_4", "L_4_back_D_3"]}

    telemetry = [
        {
            "ground_truth": {"position": [0.0, 0.0, 1.5], "yaw": 0.0, "pitch": 0.0},
            "action": "STAY",
            "gt_semantic": t_scene1,
            "current_node_id": 1,
            "belief_distribution": {"-1": 0.0, "1": 1.0},
            "belief_entropy": 0.0,
        },
        {
            "ground_truth": {"position": [5.0, 0.0, 1.5], "yaw": 90.0, "pitch": 0.0},
            "action": "FORWARD",
            "gt_semantic": t_scene2,
            "current_node_id": 2,
            "belief_distribution": {"-1": 0.2, "1": 0.0, "2": 0.8},
            "belief_entropy": 0.72,
        },
        {
            "ground_truth": {"position": [5.0, 0.0, 1.5], "yaw": 90.0, "pitch": 0.0},
            "action": "STAY",
            "gt_semantic": t_scene2,
            "current_node_id": 2,
            "belief_distribution": {"-1": 0.1, "1": 0.0, "2": 0.9},
            "belief_entropy": 0.47,
        },
        {
            "ground_truth": {"position": [0.2, 0.0, 1.5], "yaw": 2.0, "pitch": 0.0},
            "action": "FORWARD",
            "gt_semantic": t_scene1,
            "current_node_id": 1,
            "belief_distribution": {"-1": 0.1, "1": 0.85, "2": 0.05},
            "belief_entropy": 0.75,
        },
    ]

    rep = run_gt_oracle_replay(telemetry)
    assert rep["oracle_num_nodes"] >= 2
    assert len(rep["actual_loop_closures"]) == 1
    assert rep["actual_loop_closures"][0]["node_id"] == 1
    assert rep["actual_loop_closures"][0]["dist_m"] == 0.2
    assert rep["actual_loop_closures"][0]["yaw_diff_deg"] == 2.0
