"""Reviewed indoor target groups shared by sampling, instructions and scoring."""

from copy import deepcopy
from functools import lru_cache
import hashlib
from pathlib import Path

import yaml

from navverse.goal_geometry import canonical_instance, scene_category_targets, target_key

SEMANTIC_SCORING_VERSION = "semantic_aabb_v1"


def load_target_catalog(path):
    """The catalog and its checksum. The simulator asks at every step, so an unchanged file is parsed once."""
    path = Path(path).resolve()
    stat = path.stat()
    return _load_target_catalog(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_target_catalog(path, _modified_ns, _size):
    content = path.read_bytes()
    catalog = yaml.safe_load(content)
    if catalog.get("version") != "indoor-targets-v1":
        raise ValueError(f"Unsupported target catalog: {path}")
    return catalog, hashlib.sha256(content).hexdigest()


def catalog_selections(catalog, scene_id, digest, filename):
    scene = catalog["scenes"][scene_id]
    reviewed = set(scene["reviewed_source_categories"])
    excluded = set(catalog["policy"]["excluded_bare_categories"])
    excluded.update(catalog["policy"]["deprioritized_primary_categories"])
    groups, seen = {}, set()
    for annotation in scene["annotations"]:
        instance = canonical_instance(annotation["instance"])
        if instance in seen or target_key(instance)[1] not in reviewed:
            raise ValueError(f"Invalid or repeated reviewed target: {instance}")
        seen.add(instance)
        if annotation["decision"] == "exclude":
            continue
        if annotation["decision"] != "keep":
            raise ValueError(f"Unresolved target in reviewed category: {instance}")
        category, instruction = annotation["category"], annotation["instruction"].strip()
        if category in excluded or not instruction:
            raise ValueError(f"Disallowed primary target: {category}")
        if category in catalog["policy"]["specific_description_required"]:
            raise ValueError(f"Target needs a reviewed concrete subtype: {category}")
        group = groups.setdefault(category, {"catalog": filename, "catalog_version": catalog["version"],
            "catalog_sha256": digest, "category": category, "instruction": instruction,
            "eligible_instances": []})
        if group["instruction"] != instruction:
            raise ValueError(f"Inconsistent description within target group: {category}")
        group["eligible_instances"].append(instance)
    for group in groups.values():
        group["eligible_instances"].sort()
    return groups


def catalog_target_groups(stage, scene_id, path):
    catalog, digest = load_target_catalog(path)
    scene = catalog["scenes"][scene_id]
    keys = {("obj", name) for name in scene["reviewed_source_categories"]}
    targets = scene_category_targets(stage, keys)
    by_instance = {canonical_instance(target["instance"]): target for target in targets}
    reviewed = {canonical_instance(item["instance"]) for item in scene["annotations"]}
    if set(by_instance) != reviewed:
        raise ValueError(f"Scene target inventory differs from reviewed catalog: {scene_id}")
    groups = catalog_selections(catalog, scene_id, digest, Path(path).name)
    return {name: {"selection": selection,
                   "targets": [by_instance[p] for p in selection["eligible_instances"]],
                   "prim": [stage.GetPrimAtPath(by_instance[p]["instance"])
                            for p in selection["eligible_instances"]]}
            for name, selection in groups.items()}


def selection_catalog_path(episode):
    filename = episode["target_selection"]["catalog"]
    if Path(filename).name != filename or not filename:
        raise ValueError("Target catalog must be a file beside the standalone episode config")
    return Path(episode["config"]).resolve().parent / filename


def episode_target_selection(episode):
    if episode.get("goal_scoring_version") != SEMANTIC_SCORING_VERSION:
        return None
    selection = episode["target_selection"]
    catalog, digest = load_target_catalog(selection_catalog_path(episode))
    expected = catalog_selections(catalog, episode["scene_id"], digest, selection["catalog"])
    if selection != expected[selection["category"]]:
        raise ValueError("Episode target selector differs from its pinned catalog")
    annotated = {canonical_instance(goal["instance"]) for goal in episode["goals"]}
    if not annotated or not annotated <= set(selection["eligible_instances"]):
        raise ValueError("Reference goals do not match the described target group")
    return selection


def apply_target_selection(episode, selection):
    episode["target_selection"] = deepcopy(selection)
    episode["goal_scoring_version"] = SEMANTIC_SCORING_VERSION
    episode["objnav"] = selection["category"]
    episode["target_type"] = "obj"
    episode["instructions"] = [{"instruction_type": "target",
                                "instruction_content": selection["instruction"]}]
    episode_target_selection(episode)


def semantic_instruction(episode):
    content = episode_target_selection(episode)["instruction"]
    supplied = [item["instruction_content"] for item in episode.get("instructions", [])
                if item.get("instruction_type") == "target"]
    if supplied and supplied != [content]:
        raise ValueError("Target instruction differs from the scoring selector")
    return content
