from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SplitInfo:
    name: str
    path: Path | None
    labels: list[str]
    unique_count: int
    duplicate_count: int
    scene_count: int
    scene_types: dict[str, int]
    task_types: dict[str, int]
    sha256: str | None
    missing_labels: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    episode_folder: Path | None = None
    scene_folder: Path | None = None

    @property
    def valid(self) -> bool:
        return bool(self.labels) and not self.errors and not self.missing_labels

    def as_dict(self) -> dict:
        return {
            "name": self.name, "path": str(self.path) if self.path else None, "count": len(self.labels),
            "unique_count": self.unique_count, "duplicate_count": self.duplicate_count,
            "scene_count": self.scene_count, "scene_types": self.scene_types, "task_types": self.task_types,
            "sha256": self.sha256, "missing_labels": self.missing_labels, "errors": self.errors, "valid": self.valid,
            "episode_folder": str(self.episode_folder) if self.episode_folder else None,
            "scene_folder": str(self.scene_folder) if self.scene_folder else None,
        }


def _read_episode_index(folder: Path, excluded_folders=()) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for path in sorted(folder.rglob("*.json")):
        if any(path.is_relative_to(excluded) for excluded in excluded_folders):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for episode in payload:
            if not isinstance(episode, dict):
                continue
            scene_id, episode_id = episode.get("scene_id"), episode.get("episode_id")
            if scene_id is not None and episode_id is not None:
                index[f"{scene_id}_{episode_id}"] = episode
    return index


def _split_info(name: str, path: Path | None, labels: list[str], index: dict[str, dict]) -> SplitInfo:
    labels = [label.strip() for label in labels if label.strip() and not label.lstrip().startswith("#")]
    unique_labels = list(dict.fromkeys(labels))
    missing = [label for label in unique_labels if label not in index]
    scenes = [label.rsplit("_", 1)[0] for label in unique_labels]
    scene_types = Counter(scene.split("_", 1)[0] for scene in scenes)
    task_types = Counter()
    for label in unique_labels:
        episode = index.get(label, {})
        task = episode.get("task_type")
        if task is None and episode.get("target_type") in {"obj", "place"}:
            task = "objnav" if episode["target_type"] == "obj" else "placenav"
        if task:
            task_types[str(task)] += 1
    return SplitInfo(
        name=name, path=path, labels=labels, unique_count=len(unique_labels), duplicate_count=len(labels) - len(unique_labels),
        scene_count=len(set(scenes)), scene_types=dict(sorted(scene_types.items())), task_types=dict(sorted(task_types.items())),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None, missing_labels=missing,
        errors=[] if labels else ["empty split"],
    )


def _split_locations(folder: Path) -> dict[str, dict[str, Path | None]]:
    manifest = folder / "split_manifest.json"
    if not manifest.is_file():
        return {}
    configured = json.loads(manifest.read_text()).get("episode_folders", {})
    result = {}
    for name, entry in configured.items():
        episodes = (folder / entry["episode_folder"]).resolve()
        scenes = (folder / entry["scene_folder"]).resolve() if entry.get("scene_folder") else None
        for path in (episodes, scenes):
            if path is not None and not path.is_dir():
                raise FileNotFoundError(f"Configured split {name!r} directory does not exist: {path}")
        result[name] = {"episode_folder": episodes, "scene_folder": scenes}
    return result


def discover_splits(episode_folder: str | Path) -> list[SplitInfo]:
    folder = Path(episode_folder).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Episode folder does not exist: {folder}")
    locations = _split_locations(folder)
    excluded = {entry["episode_folder"] for entry in locations.values() if entry["episode_folder"] != folder}
    index = _read_episode_index(folder, excluded)
    indexes = {folder: index}
    splits = []
    for path in [*sorted(folder.glob("*_set.txt")), None]:
        name = path.name.removesuffix("_set.txt") if path else "all"
        location = locations.get(name, {})
        runtime = location.get("episode_folder", folder)
        if runtime not in indexes:
            indexes[runtime] = _read_episode_index(runtime)
        labels = path.read_text(encoding="utf-8").splitlines() if path else sorted(indexes[runtime])
        split = _split_info(name, path, labels, indexes[runtime])
        if split.missing_labels and not location:
            # A split without a configured folder may live in one reserved for another split.
            for candidate in sorted(excluded):
                indexes.setdefault(candidate, _read_episode_index(candidate))
            matches = [candidate for candidate in sorted(excluded) if set(split.labels) <= indexes[candidate].keys()]
            if len(matches) == 1:
                location = {"episode_folder": matches[0]}
                split = _split_info(name, path, labels, indexes[matches[0]])
        split.episode_folder = location.get("episode_folder")
        split.scene_folder = location.get("scene_folder")
        splits.append(split)
    return splits


def discover_episode_browser_groups(
    episode_folder: str | Path,
) -> dict[str, dict[str, list[str]]]:
    folder = Path(episode_folder).expanduser().resolve()
    locations = _split_locations(folder)
    excluded = {entry["episode_folder"] for entry in locations.values() if entry["episode_folder"] != folder}
    index = _read_episode_index(folder, excluded)
    families = {
        "vcp": "VC / VCP (outdoor)",
        "vc": "VC / VCP (outdoor)",
        "innout": "InNOut",
        "grCommercial": "GRScenes",
    }
    groups: dict[str, dict[str, list[str]]] = {}
    for label, episode in sorted(index.items()):
        scene_type = str(episode.get("scene_type") or "Other")
        if scene_type == "test":
            continue
        family = families.get(scene_type, scene_type)
        scene_id = str(episode.get("scene_id") or label.rsplit("_", 1)[0])
        groups.setdefault(family, {}).setdefault(scene_id, []).append(label)
    family_order = {"VC / VCP (outdoor)": 0, "InNOut": 1, "GRScenes": 2}
    return dict(
        sorted(groups.items(), key=lambda item: (family_order.get(item[0], 3), item[0]))
    )


def get_split(episode_folder: str | Path, name: str) -> SplitInfo:
    """Find a split by name; ``split:label[,label]`` selects only those episodes of it."""
    name, _, selected = name.partition(":")
    for split in discover_splits(episode_folder):
        if split.name == name:
            if selected:
                labels = [label.strip() for label in selected.split(",") if label.strip()]
                unknown = [label for label in labels if label not in split.labels]
                if unknown:
                    raise ValueError(f"Split {name!r} does not contain {', '.join(unknown)}")
                split.labels = labels
                split.missing_labels = [label for label in split.missing_labels if label in labels]
            return split
    raise ValueError(f"Split set {name!r} was not found in {Path(episode_folder).resolve()}")


def resolve_split_episode_folder(episode_folder: str | Path, split: SplitInfo) -> Path:
    folder = Path(episode_folder).expanduser().resolve()
    if split.episode_folder is not None:
        return split.episode_folder
    labels = set(split.labels)
    candidates = []
    for child in sorted(path for path in folder.iterdir() if path.is_dir()):
        if labels.issubset(_read_episode_index(child)):
            candidates.append(child)
    return candidates[0] if len(candidates) == 1 else folder
