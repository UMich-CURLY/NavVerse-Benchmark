"""Audit physical reference replays without changing source episodes or results."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from navverse.spl import aggregate_spl, reported_spl


def decode_video(path):
    capture = cv2.VideoCapture(str(path))
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame is None or frame.size == 0:
            raise ValueError(f"Empty decoded frame: {path}")
        frames += 1
    capture.release()
    return frames


def ordered_coverage(positions, reference):
    covered = 0
    for position in positions:
        while covered < len(reference):
            point = reference[covered]
            if np.linalg.norm(position[:2] - point[:2]) > 0.5 or abs(position[2] - point[2]) > 0.75:
                break
            covered += 1
    return covered


def audit_episode(path):
    result = json.loads(path.read_text())
    issues = []
    trajectory = path.parent / "agent_state.npz"
    with np.load(trajectory, allow_pickle=False) as data:
        positions = data["body_position"]
        commands = data["command"]
        reference = data["reference_path"]
        times = data["sim_time_s"]
        if not np.isfinite(positions).all() or not np.isfinite(commands).all():
            issues.append("nonfinite_physical_state")
        if len(positions) != result["steps"] + 1:
            issues.append("trajectory_step_count")
        if len(times) > 1 and not np.allclose(np.diff(times), 0.05, atol=1e-6):
            issues.append("control_period")
        covered = ordered_coverage(positions, reference)
        moving_commands = int(np.any(np.abs(commands) > 1e-6, axis=1).sum())
        if result["steps"] > 0 and not moving_commands:
            issues.append("no_actual_velocity_commands")
    frames = decode_video(path.parent / "replay.mp4")
    if frames == 0:
        issues.append("missing_decodable_video")
    scoring = result["goal_scoring"]
    if scoring["distance_metric"] != "robot_body_point_to_world_aabb_3d":
        issues.append("wrong_goal_distance_metric")
    success = bool(result["metrics"]["success"])
    complete = covered == len(reference)
    return {
        "label": result["episode_label"], "scene": result["scene_id"],
        "success": success, "spl": reported_spl(result["metrics"], scoring),
        "oracle_success": bool(result["metrics"]["oracle_success"]),
        "termination": result["termination_reason"], "steps": result["steps"],
        "goal_distance_m": result["metrics"]["distance_to_goal"],
        "ordered_gt_vertices": covered, "total_gt_vertices": len(reference),
        "complete_ordered_gt": complete, "moving_commands": moving_commands,
        "decoded_video_frames": frames, "issues": issues,
        "accepted": success and complete and not issues,
        "path": str(path),
    }


def audit(root, labels):
    results = sorted(path for path in root.rglob("result.json")
                     if path.parent.parent.name.startswith("worker_"))
    rows = [audit_episode(path) for path in results]
    counts = Counter(row["label"] for row in rows)
    expected = set(labels)
    issues = []
    if missing := sorted(expected - set(counts)):
        issues.append({"missing": missing})
    if extra := sorted(set(counts) - expected):
        issues.append({"extra": extra})
    if duplicates := sorted(key for key, value in counts.items() if value > 1):
        issues.append({"duplicates": duplicates})
    issues.extend({"label": row["label"], "issues": row["issues"]}
                  for row in rows if row["issues"])
    for path in root.rglob("batches/*_protocol.json"):
        config = json.loads(path.read_text())
        if config["camera_near_m"] != 0.01 or config["camera_offset"] != [0.5, 0.0, 0]:
            issues.append({"protocol_camera": str(path)})
    report = {
        "expected": len(expected), "completed": len(rows), "issues": issues,
        "successes": sum(row["success"] for row in rows),
        "accepted": sum(row["accepted"] for row in rows),
        "complete_ordered_gt": sum(row["complete_ordered_gt"] for row in rows),
        "decoded_videos": sum(row["decoded_video_frames"] > 0 for row in rows),
        "endings": dict(Counter(row["termination"] for row in rows)),
        "episodes": rows,
        **aggregate_spl(rows),
    }
    (root / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--episode_labels_file", type=Path, required=True)
    args = parser.parse_args()
    labels = args.episode_labels_file.read_text().splitlines()
    result = audit(args.output_dir, labels)
    print(json.dumps({key: value for key, value in result.items() if key != "episodes"}, indent=2))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
