#!/usr/bin/env python3
"""Recompute result metrics and write separate corrected result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from navverse.utils.osm_surface import OSMSurfaceMap
from navverse_tools.statistics.fix_result_metrics import extract_records, load_trajectory_points, to_float


INPUT_FILENAMES = ("result_fix.json", "result.json", "results.json")
OUTPUT_NAME = "result_fix2.json"
SUCCESS_DISTANCE = 1.6
_SURFACE_MAP_CACHE: dict[Path, OSMSurfaceMap | None] = {}


def find_input_files(dump_dir: Path) -> list[Path]:
    result_files: list[Path] = []
    for child in sorted(dump_dir.iterdir()):
        if not child.is_dir():
            continue
        for filename in INPUT_FILENAMES:
            candidate = child / filename
            if candidate.is_file():
                result_files.append(candidate)
                break
    return result_files


def episode_label(record: dict[str, Any]) -> str | None:
    label = record.get("episode_label")
    if isinstance(label, str) and label:
        return label

    scene_id = record.get("scene_id")
    episode_id = record.get("episode_id")
    if isinstance(scene_id, str) and scene_id and episode_id is not None:
        return f"{scene_id}_{episode_id}"

    return None


def episode_id(record: dict[str, Any]) -> int | None:
    value = record.get("episode_id")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass

    label = episode_label(record)
    if label:
        try:
            return int(label.rsplit("_", 1)[-1])
        except ValueError:
            return None

    return None


def load_episode_data(episode_dir: Path) -> dict[str, list[dict[str, Any]]]:
    data: dict[str, list[dict[str, Any]]] = {}
    if not episode_dir.is_dir():
        return data

    for path in episode_dir.glob("*.json"):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            data[path.stem] = payload
        elif isinstance(payload, dict):
            data[path.stem] = [
                payload[str(index)] if str(index) in payload else payload[index]
                for index in range(len(payload))
            ]
    return data


def episode_record(
    record: dict[str, Any], episode_data: dict[str, list[dict[str, Any]]]
) -> dict[str, Any] | None:
    scene_id = record.get("scene_id")
    eid = episode_id(record)
    if isinstance(scene_id, str) and eid is not None:
        episodes = episode_data.get(scene_id)
        if episodes is not None and 0 <= eid < len(episodes):
            return episodes[eid]
    return None






def load_surface_map(
    scene_folder: Path, episode: dict[str, Any] | None
) -> OSMSurfaceMap | None:
    if episode is None:
        return None

    scene_path = episode.get("path")
    if not isinstance(scene_path, str) or not scene_path:
        return None

    osm_path = scene_folder / Path(scene_path).parent / "road_data_with_height.osm"
    osm_path = osm_path.resolve()
    if osm_path in _SURFACE_MAP_CACHE:
        return _SURFACE_MAP_CACHE[osm_path]

    if not osm_path.is_file():
        _SURFACE_MAP_CACHE[osm_path] = None
        return None

    try:
        surface_map = OSMSurfaceMap(osm_path, save_debug=False)
    except Exception as exc:
        print(f"[WARNING] Failed to load OSM surface map {osm_path}: {exc}")
        surface_map = None

    _SURFACE_MAP_CACHE[osm_path] = surface_map
    return surface_map


def fix_navigable_surface_metrics(
    fixed: dict[str, Any],
    result_dir: Path,
    episode: dict[str, Any] | None,
    scene_folder: Path,
) -> None:
    fixed["navigable_surface"] = float("nan")
    fixed["navigable_surface_ratio"] = float("nan")
    surface_map = load_surface_map(scene_folder, episode)
    if surface_map is None:
        return

    trajectory_points = load_trajectory_points(result_dir, fixed)
    if not trajectory_points:
        return

    values = []
    for _, point_xy in trajectory_points:
        on_sidewalk, surface_type = surface_map.is_navigable_surface(point_xy)
        if surface_type == "unknown":
            continue
        values.append(float(on_sidewalk))

    if not values:
        return

    fixed["navigable_surface"] = values[-1]
    fixed["navigable_surface_ratio"] = sum(values) / len(values)


def fix_record(
    record: dict[str, Any],
    episode: dict[str, Any] | None,
    success_distance: float,
    result_dir: Path,
    scene_folder: Path,
    fix_nsr: bool,
) -> dict[str, Any]:
    fixed = dict(record)
    distance_to_goal = to_float(fixed.get("distance_to_goal"))
    success = float(distance_to_goal is not None and distance_to_goal < success_distance)
    fixed["success"] = success

    fixed["spl"] = None
    fixed.pop("soft_spl", None)

    if success == 1.0:
        fixed["termination_reason"] = "success"

    if fix_nsr:
        fix_navigable_surface_metrics(fixed, result_dir, episode, scene_folder)

    return fixed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate result_fix2.json using distance_to_goal < threshold."
    )
    parser.add_argument("--dump-dir", type=Path, default=Path("dump"))
    parser.add_argument(
        "--episode-dir",
        type=Path,
        default=Path("navverse_data/episodes"),
    )
    parser.add_argument("--scene-folder", type=Path, default=Path("navverse_data"))
    parser.add_argument("--success-distance", type=float, default=SUCCESS_DISTANCE)
    parser.add_argument("--expected-episodes", type=int)
    parser.add_argument("--input-files", type=Path, nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write into a subdirectory named after each input's parent directory.",
    )
    parser.add_argument(
        "--nsr-only",
        action="store_true",
        help="Recompute only surface metrics, preserving success, SPL and other fields.",
    )
    parser.add_argument(
        "--skip-nsr",
        action="store_true",
        help="Skip offline navigable_surface_ratio recomputation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.nsr_only and args.skip_nsr:
        raise ValueError("--nsr-only and --skip-nsr cannot be combined")
    episode_data = load_episode_data(args.episode_dir)
    written = 0

    input_files = args.input_files or find_input_files(args.dump_dir)
    output_name = "result_nsr_fix2.json" if args.nsr_only else OUTPUT_NAME
    destinations = [
        (args.output_dir / path.parent.name if args.output_dir else path.parent) / output_name
        for path in input_files
    ]
    if len(set(path.resolve() for path in destinations)) != len(destinations):
        raise ValueError("Input directory names produce duplicate output paths")
    if set(path.resolve() for path in input_files) & set(path.resolve() for path in destinations):
        raise ValueError("Output paths must differ from input paths")
    for input_file, out_path in zip(input_files, destinations):
        with input_file.open("r", encoding="utf-8") as f:
            records = extract_records(json.load(f))
        if args.expected_episodes is not None and len(records) != args.expected_episodes:
            continue

        fixed_records = []
        for record in records:
            episode = episode_record(record, episode_data)
            if args.nsr_only:
                if episode is None:
                    raise ValueError(f"Episode definition not found: {episode_label(record)}")
                fixed = dict(record)
                fix_navigable_surface_metrics(fixed, input_file.parent, episode, args.scene_folder)
            else:
                fixed = fix_record(
                    record,
                    episode,
                    args.success_distance,
                    input_file.parent,
                    args.scene_folder,
                    not args.skip_nsr,
                )
            fixed_records.append(fixed)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(fixed_records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written += 1
        print(f"Wrote {out_path} ({len(fixed_records)} episodes)")

    print(f"Wrote {written} fixed result files.")


if __name__ == "__main__":
    main()
