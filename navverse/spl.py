"""Standard SPL and validation of its precomputed geodesic reference."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from navverse.goal_geometry import canonical_instance


SPL_DISTANCE_BASIS = "geodesic_shortest_path"


def standard_spl(success, shortest_path_length, traveled_distance):
    if success not in (0, 1):
        raise ValueError("Standard SPL requires binary success")
    if shortest_path_length is None:
        return None
    shortest, traveled = float(shortest_path_length), float(traveled_distance)
    if not np.isfinite([shortest, traveled]).all() or min(shortest, traveled) < 0:
        raise ValueError("SPL requires finite, nonnegative geodesic and traveled lengths")
    denominator = max(shortest, traveled)
    return float(success) * (shortest / denominator if denominator else 1.0)


def goal_set_signature(episode, targets, goal_scope):
    goals = [{key: target[key] for key in ("bbox", "location", "radius", "view_points") if key in target}
             | {"instance": canonical_instance(target.get("instance", ""))}
             for target in targets]
    task = {key: episode.get(key) for key in
            ("scene_id", "path", "scene_scale", "align_ground", "collider", "config")}
    task.update(goal_scope=goal_scope, goals=sorted(goals, key=lambda goal: goal["instance"]))
    return hashlib.sha256(json.dumps(task, sort_keys=True, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=256)
def _file_hash(path, modified_ns, size):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matches_file(path, expected):
    if not path.is_file() or not isinstance(expected, str):
        return False
    stat = path.stat()
    return _file_hash(str(path.resolve()), stat.st_mtime_ns, stat.st_size) == expected


def _navmesh_validation_error(episode, reference, scene_folder):
    if scene_folder is None:
        return "missing_geodesic_scene_folder"
    folder = Path(scene_folder)
    mesh = folder / "navmesh" / f"{episode['scene_id']}_navmesh.bin"
    if not _matches_file(mesh, reference.get("navmesh_sha256")):
        return "geodesic_navmesh_mismatch"
    metadata_path = Path(f"{mesh}.meta.json")
    if not metadata_path.is_file():
        return "missing_geodesic_navmesh_metadata"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("collision_geometry_validated") is not True:
        return "unverified_navmesh_collision_geometry"
    scene_files = metadata.get("scene_files_sha256") or {}
    if episode.get("path") not in scene_files:
        return "geodesic_scene_not_covered"
    if not all(_matches_file(folder / path, sha) for path, sha in scene_files.items()):
        return "geodesic_scene_geometry_mismatch"
    return None


def validated_geodesic_distance(episode, start, targets, goal_scope, scene_folder):
    info = episode.get("info") or {}
    reference = info.get("geodesic_distance_metadata") or {}
    if info.get("geodesic_distance") is None:
        return None, "missing_geodesic_distance"
    if reference.get("source") != "navmesh_shortest_path":
        return None, "unverified_geodesic_source"
    if reference.get("goal_set_sha256") != goal_set_signature(episode, targets, goal_scope):
        return None, "geodesic_goal_set_mismatch"
    saved_start = np.asarray(reference.get("start_position"), dtype=float)
    if saved_start.shape != (3,) or not np.allclose(saved_start, start, atol=1e-4, rtol=0):
        return None, "geodesic_start_mismatch"
    if error := _navmesh_validation_error(episode, reference, scene_folder):
        return None, error
    distance = float(info["geodesic_distance"])
    if not np.isfinite(distance) or distance < 0:
        return None, "invalid_geodesic_distance"
    return distance, None


def reported_spl(metrics, metadata):
    if metadata.get("spl_distance_basis") != SPL_DISTANCE_BASIS or metadata.get("spl_available") is not True:
        return None
    value = metrics.get("spl")
    if value is None or not np.isfinite(value) or not 0 <= value <= 1:
        return None
    if metadata.get("spl_shortest_path_m") is None or metrics.get("path_length") is None:
        return None
    expected = standard_spl(metrics.get("success"), metadata["spl_shortest_path_m"], metrics["path_length"])
    if not np.isclose(value, expected, atol=1e-10, rtol=1e-8):
        return None
    return float(value)


def aggregate_spl(rows):
    values = [row.get("spl") for row in rows]
    available = sum(value is not None and np.isfinite(value) and 0 <= value <= 1 for value in values)
    return {"SPL": float(np.mean(values)) if values and available == len(values) else None,
            "spl_available_episodes": available, "spl_total_episodes": len(values)}
