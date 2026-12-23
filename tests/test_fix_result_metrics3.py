import json

import pytest

from navverse_tools.statistics.fix_result_metrics3 import re_evaluate, saved_positions


def trajectory_file(root):
    path = root / "data" / "scene_1.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"trajectory": {"1": [
        [1, 0, 0, 3], [0, 1, 0, 4], [0, 0, 1, 5], [0, 0, 0, 1],
    ]}}))


def test_terminal_payload_takes_precedence_over_observation_pose(tmp_path):
    trajectory_file(tmp_path)
    record = {"episode_label": "scene_1", "final_pose_debug": {
        "payload_episode_label": "scene_1", "payload_pose": {"position": [6, 8, 5]},
    }}
    _, final, gap, source = saved_positions(record, tmp_path)
    assert final.tolist() == [6, 8, 5]
    assert gap == 5
    assert source == "final_pose_debug.payload_pose.position"


def test_legacy_last_pose_fallback_is_explicitly_labeled(tmp_path):
    trajectory_file(tmp_path)
    _, final, gap, source = saved_positions({"episode_label": "scene_1"}, tmp_path)
    assert final.tolist() == [3, 4, 5]
    assert gap is None
    assert source == "data.trajectory.last_recorded_body_pose"


def test_stale_terminal_pose_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="different episode"):
        saved_positions({"episode_label": "scene_1", "final_pose_debug": {"payload_episode_label": "scene_2"}}, tmp_path)


def test_invalid_terminal_payload_cannot_fall_back_silently(tmp_path):
    trajectory_file(tmp_path)
    with pytest.raises(ValueError, match="invalid robot position"):
        saved_positions({"episode_label": "scene_1", "final_pose_debug": {"payload_pose": {"position": [0, 0, float("nan")]}}}, tmp_path)


def test_offline_vln_rejects_an_unannotated_same_category_destination(tmp_path):
    trajectory_file(tmp_path)
    record = {"episode_label": "scene_1", "scene_id": "vc_test", "path_length": 10,
              "termination_reason": "stop_called", "final_pose_debug": {"payload_pose": {"position": [22, 0, 0]}}}
    baseline = {"success": 0, "distance_to_goal": 21, "spl": 0, "oracle_success": 0}
    episode = {"goals": [{"instance": "/World/store/cafe_0_1", "location": [0, 0, 0]}]}
    catalog = {"targets": [
        {"instance": "/World/store/cafe_0_1", "location": [0, 0, 0], "bbox": [-1, -1, -1, 1, 1, 1]},
        {"instance": "/World/store/cafe_9_4", "location": [20, 0, 0], "bbox": [19, -1, -1, 21, 1, 1]},
    ]}
    target, _ = re_evaluate(record, baseline, episode, catalog, tmp_path)
    vln, _ = re_evaluate(record, baseline, episode, catalog, tmp_path, "vln")
    assert target["success"] == 1
    assert target["distance_to_goal"] == 1
    assert target["fix3"]["candidate_count"] == 2
    assert vln["success"] == 0
    assert vln["distance_to_goal"] == 21
    assert vln["fix3"]["candidate_count"] == 1
    assert vln["fix3"]["goal_scope"] == "original_annotated_instances"
