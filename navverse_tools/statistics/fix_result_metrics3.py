#!/usr/bin/env python3
"""Re-evaluate saved category navigation poses against scene world AABBs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from navverse.goal_geometry import (
    canonical_instance,
    episode_goal_targets,
    episode_target_key,
    open_aligned_scene,
    point_to_aabb_distances,
    scene_category_targets,
)
from navverse_tools.statistics.fix_result_metrics import extract_records
from navverse_tools.statistics.fix_result_metrics2 import SUCCESS_DISTANCE, episode_record, load_episode_data


OUTPUT_NAME = "result_fix3.json"
METRIC_FIELDS = ("distance_to_goal", "success", "soft_success",
                 "oracle_navigation_error", "oracle_success", "closest_goal", "termination_reason")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_position(value, label):
    position = np.asarray(value, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError(f"Missing or invalid robot position: {label}")
    return position


def saved_positions(record, result_dir):
    label = record["episode_label"]
    debug = record.get("final_pose_debug") or {}
    if debug.get("payload_episode_label") not in {None, label}:
        raise ValueError(f"Terminal pose belongs to a different episode: {label}")
    path = result_dir / "data" / f"{label}.json"
    data = json.loads(path.read_text())
    trajectory = data.get("trajectory", {})
    if not isinstance(trajectory, dict):
        raise ValueError(f"Invalid saved trajectory: {path}")
    points = []
    for step, matrix in sorted(trajectory.items(), key=lambda item: int(item[0])):
        array = np.asarray(matrix, dtype=np.float64)
        if array.shape != (4, 4):
            raise ValueError(f"Invalid body transform: {label}, step {step}")
        points.append(checked_position(array[:3, 3], label))
    if not points and record.get("termination_reason") != "initialization_failed":
        raise ValueError(f"Episode has no sampled body poses: {label}")
    payload_position = (debug.get("payload_pose") or {}).get("position")
    if payload_position is not None:
        final = checked_position(payload_position, label)
        source = "final_pose_debug.payload_pose.position"
        gap = float(np.linalg.norm(points[-1] - final)) if points else None
    elif points:
        final = points[-1]
        source = "data.trajectory.last_recorded_body_pose"
        gap = None
    else:
        raise ValueError(f"Episode has no terminal or recorded robot pose: {label}")
    return points, final, gap, source


def load_catalogs(records, episodes, scene_folder):
    requests = defaultdict(set)
    settings = {}
    for record in records:
        episode = episode_record(record, episodes)
        if episode is None:
            raise ValueError(f"Episode definition not found: {record['episode_label']}")
        key = episode_target_key(episode)
        if key is None:
            raise ValueError(f"Episode has no unambiguous category: {record['episode_label']}")
        scene_key = (episode["path"], float(episode.get("scene_scale", 1)), bool(episode.get("align_ground", True)))
        requests[scene_key].add(key)
        settings[record["scene_id"]] = scene_key
    catalogs = {}
    for scene_key, keys in sorted(requests.items()):
        relative_path, scale, align = scene_key
        path = scene_folder / relative_path
        stage, offset = open_aligned_scene(path, scale, align)
        targets = scene_category_targets(stage, keys)
        catalogs[scene_key] = {"scene_path": relative_path, "scene_sha256": digest(path),
                               "scene_scale": scale, "align_ground": align,
                               "world_z_translation": offset, "targets": targets}
        print(f"Catalog {relative_path}: {len(targets)} category targets", flush=True)
        del stage
    return {scene: catalogs[key] for scene, key in settings.items()}


def re_evaluate(record, baseline, episode, catalog, result_dir, instruction_type="target"):
    key = episode_target_key(episode)
    targets = episode_goal_targets(episode, catalog["targets"], instruction_type)
    bounds = np.asarray([target["bbox"] for target in targets])
    points, final, terminal_gap, position_source = saved_positions(record, result_dir)
    start = points[0] if points else final
    distances = point_to_aabb_distances(final, bounds)
    closest_index = int(np.argmin(distances))
    raw_distance = float(distances[closest_index])
    independently_computed = np.linalg.norm(final - np.clip(final, bounds[:, :3], bounds[:, 3:]), axis=1)
    if not np.allclose(distances, independently_computed, atol=1e-10, rtol=1e-12):
        raise ValueError(f"Independent AABB distance check failed: {record['episode_label']}")
    initial_distance = max(1e-5, float(point_to_aabb_distances(start, bounds).min()))
    sample_distances = [float(point_to_aabb_distances(point, bounds).min()) for point in [*points, final]]
    initialized = record.get("termination_reason") != "initialization_failed"
    success = float(initialized and raw_distance < SUCCESS_DISTANCE)
    oracle_error = max(1e-5, min(sample_distances))
    oracle_success = float(initialized and oracle_error < SUCCESS_DISTANCE)
    path_length = float(record["path_length"])
    if not np.isfinite(path_length) or path_length < 0:
        raise ValueError(f"Invalid saved traveled distance: {record['episode_label']}")
    soft_success = float(success or (initialized and np.clip(1 - raw_distance / initial_distance, 0, 1)))
    original_instances = {canonical_instance(goal["instance"]) for goal in episode["goals"]}
    original_indices = [index for index, target in enumerate(targets)
                        if canonical_instance(target["instance"]) in original_instances]
    original_only_distance = float(distances[original_indices].min())
    center_errors = []
    for goal in episode["goals"]:
        target = next(target for target in targets
                      if canonical_instance(target["instance"]) == canonical_instance(goal["instance"]))
        center_errors.append(float(np.linalg.norm(np.asarray(target["location"]) - goal["location"])))
    fixed = deepcopy(record)
    fixed.pop("soft_spl", None)
    fixed.update(distance_to_goal=max(1e-5, raw_distance), success=success, spl=None,
                 soft_success=soft_success,
                 oracle_navigation_error=oracle_error, oracle_success=oracle_success, closest_goal=closest_index)
    fixed["fix3"] = {
        "distance_metric": "robot_body_point_to_world_aabb_3d",
        "instruction_type": instruction_type,
        "goal_scope": "original_annotated_instances" if instruction_type == "vln" else "same_category_in_scene",
        "success_distance_m": SUCCESS_DISTANCE, "target_type": key[0], "category": key[1],
        "success_requires_stop": False,
        "success_rule": "final_distance_only_historical_fix3",
        "candidate_count": len(targets), "annotated_candidate_count": len(original_instances),
        "closest_goal_instance": targets[closest_index]["instance"],
        "closest_goal_index_basis": "eligible_targets_in_scene_catalog",
        "closest_goal_is_original_annotation": canonical_instance(targets[closest_index]["instance"]) in original_instances,
        "annotated_targets_only_bbox_distance_m": original_only_distance,
        "initial_distance_to_goal_m": initial_distance,
        "initial_position_source": "first_recorded_body_pose" if points else "terminal_initialization_failure_pose",
        "final_position_source": position_source, "final_position": final.tolist(),
        "last_recorded_to_terminal_gap_m": terminal_gap,
        "recorded_pose_count": len(points), "oracle_sampling": "recorded_body_poses_plus_terminal_pose",
        "spl_distance_basis": "geodesic_shortest_path",
        "spl_available": False,
        "spl_unavailable_reason": "historical_fix3_has_no_verified_geodesic_reference",
        "occlusion_checked": False, "initialization_failed": not initialized,
        "baseline_fix2_metrics": {field: baseline.get(field) for field in METRIC_FIELDS},
    }
    audit = {"episode_label": record["episode_label"], "domain": "innout" if record["scene_id"].startswith("innout_") else "outdoor",
             "task": "VLN" if instruction_type == "vln" else "PlaceNav" if key[0] == "place" else "ObjNav",
             "category": key[1], "instruction_type": instruction_type,
             "fix2_success": baseline["success"], "fix3_success": success,
             "fix2_distance_m": baseline["distance_to_goal"], "fix3_distance_m": raw_distance,
             "annotated_only_bbox_distance_m": original_only_distance,
             "fix2_osr": baseline["oracle_success"], "fix3_sampled_osr": oracle_success,
             "candidate_count": len(targets), "annotated_candidate_count": len(original_instances),
             "nearest_instance": targets[closest_index]["instance"],
             "nearest_is_annotated": fixed["fix3"]["closest_goal_is_original_annotation"],
             "original_termination": record["termination_reason"], "recorded_pose_count": len(points),
             "final_position_source": position_source,
             "last_recorded_to_terminal_gap_m": terminal_gap, "max_annotated_center_error_m": max(center_errors)}
    return fixed, audit


def aggregate(rows):
    groups = {}
    for domain in ("all_recomputed", "outdoor", "innout"):
        for task in ("all", "ObjNav", "PlaceNav", "VLN"):
            selected = [row for row in rows if (domain == "all_recomputed" or row["domain"] == domain)
                        and (task == "all" or row["task"] == task)]
            if not selected:
                continue
            count = len(selected)
            groups[f"{domain}/{task}"] = {
                "n": count, "fix2_successes": sum(int(row["fix2_success"]) for row in selected),
                "fix3_successes": sum(int(row["fix3_success"]) for row in selected),
                "fix2_osr": sum(row["fix2_osr"] for row in selected) / count,
                "fix3_sampled_osr": sum(row["fix3_sampled_osr"] for row in selected) / count,
                "changed_to_success": sum(not row["fix2_success"] and bool(row["fix3_success"]) for row in selected),
                "changed_to_failure": sum(bool(row["fix2_success"]) and not row["fix3_success"] for row in selected),
            }
    return groups


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-files", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline-files", type=Path, nargs="+", required=True)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--scene-folder", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Default: write beside each original result.json")
    parser.add_argument("--audit-dir", type=Path, help="Default: use --output-dir")
    parser.add_argument("--instruction-types", choices=("target", "vln"), nargs="+",
                        help="One instruction type per input; default: target for every input")
    args = parser.parse_args()
    if len(args.input_files) != len(args.baseline_files):
        raise ValueError("Each original input requires its corresponding fix2 baseline")
    if args.instruction_types is None:
        args.instruction_types = ["target"] * len(args.input_files)
    if len(args.instruction_types) != len(args.input_files):
        raise ValueError("Each original input requires its corresponding instruction type")
    args.audit_dir = args.audit_dir or args.output_dir
    if args.audit_dir is None:
        parser.error("--audit-dir is required when writing beside the original results")
    return args


def main():
    args = parse_args()
    destinations = [(args.output_dir / path.parent.name if args.output_dir else path.parent) / OUTPUT_NAME
                    for path in args.input_files]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Input directory names produce duplicate destinations")
    if any(path.exists() for path in destinations):
        raise FileExistsError("Refusing to overwrite existing fix3 outputs")
    episodes = load_episode_data(args.episode_dir)
    inputs = [extract_records(json.loads(path.read_text())) for path in args.input_files]
    baselines = [extract_records(json.loads(path.read_text())) for path in args.baseline_files]
    sources = [*args.input_files, *args.baseline_files,
               *(args.episode_dir / f"{scene}.json" for scene in
                 sorted({r["scene_id"] for rows in inputs for r in rows})),
               *(path.parent / "data" / f"{record['episode_label']}.json"
                 for path, rows in zip(args.input_files, inputs) for record in rows
                 if record["scene_id"].startswith(("vc_", "innout_")))]
    before = {str(path): digest(path) for path in sources}
    recomputed_records = [record for rows in inputs for record in rows if record["scene_id"].startswith(("vc_", "innout_"))]
    catalogs = load_catalogs(recomputed_records, episodes, args.scene_folder)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    (args.audit_dir / "scene_goal_catalog.json").write_text(json.dumps(catalogs, indent=2))
    audits = {}
    for input_file, original, baseline_rows, destination, instruction_type in zip(
            args.input_files, inputs, baselines, destinations, args.instruction_types):
        original_labels = [row["episode_label"] for row in original]
        baseline = {row["episode_label"]: row for row in baseline_rows}
        if len(original_labels) != len(set(original_labels)) or set(original_labels) != set(baseline):
            raise ValueError(f"Original/fix2 coverage mismatch: {input_file}")
        fixed_rows, audit_rows = [], []
        for record in original:
            old = baseline[record["episode_label"]]
            if record["scene_id"].startswith(("vc_", "innout_")):
                episode = episode_record(record, episodes)
                fixed, audit = re_evaluate(record, old, episode, catalogs[record["scene_id"]], input_file.parent, instruction_type)
                fixed_rows.append(fixed)
                audit_rows.append(audit)
            else:
                preserved = deepcopy(old)
                preserved["spl"] = None
                preserved.pop("soft_spl", None)
                fixed_rows.append(preserved)
        if Counter(row["domain"] for row in audit_rows) != {"outdoor": 150, "innout": 150}:
            raise ValueError(f"Expected all 150 outdoor and 150 innout episodes: {input_file}")
        if len(fixed_rows) != 450:
            raise ValueError(f"Expected the complete legacy450 result: {input_file}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(fixed_rows, ensure_ascii=False, indent=2) + "\n")
        with destination.with_name("episodes_fix3.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]))
            writer.writeheader()
            writer.writerows(audit_rows)
        audits[input_file.parent.name] = {"input": str(input_file), "baseline": str(args.baseline_files[args.input_files.index(input_file)]),
                                         "instruction_type": instruction_type,
                                         "output": str(destination), "output_sha256": digest(destination),
                                         "total_rows": len(fixed_rows), "recomputed_rows": len(audit_rows),
                                         "indoor_rows_preserved_from_fix2": 150, "summary": aggregate(audit_rows),
                                         "max_annotation_center_error_m": max(row["max_annotated_center_error_m"] for row in audit_rows),
                                         "max_recorded_to_terminal_gap_m": max(row["last_recorded_to_terminal_gap_m"] or 0 for row in audit_rows),
                                         "final_position_sources": dict(Counter(row["final_position_source"] for row in audit_rows)),
                                         "independent_distance_checks": len(audit_rows)}
        print(json.dumps({input_file.parent.name: audits[input_file.parent.name]}, indent=2), flush=True)
    after = {str(path): digest(path) for path in sources}
    if before != after:
        raise ValueError("Source results or episode definitions changed during evaluation")
    verification = {"definition": {
        "distance": "3D Euclidean distance from robot body point to nearest eligible target world AABB",
        "goal_scope": "target navigation: all same-category scene instances; VLN: original annotated instances only",
        "success": "final distance < 1.6m regardless of termination; initialization failures remain failures",
        "spl": "Unavailable: historical fix3 has no verified geodesic shortest-path reference",
        "final_position": "terminal payload body position when saved; otherwise last recorded body pose, with provenance on each row",
        "final_position_limitation": "Legacy results without terminal payloads cannot recover motion between the last observation and episode termination",
        "oracle": "minimum over recorded body poses plus terminal payload pose when available; not a full simulator-tick oracle",
        "occlusion": "not tested by point-to-AABB geometry; walls and AABB empty corners may cause false positives",
        "vertical": "uses full XYZ bounds; no additional floor-ID gate"},
        "source_files_unchanged": True, "source_sha256": before, "runs": audits}
    (args.audit_dir / "fix3_audit.json").write_text(json.dumps(verification, indent=2) + "\n")


if __name__ == "__main__":
    main()
