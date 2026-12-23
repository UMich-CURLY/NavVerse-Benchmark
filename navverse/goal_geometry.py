"""Category targets and robot-point distances to world-space target bounds."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def target_key(instance: str) -> tuple[str, str] | None:
    parts = str(instance).rstrip("/").split("/")
    for branch in ("Furnitures", "Animation"):
        if branch in parts and "Meshes" in parts:
            index = parts.index(branch)
            if len(parts) >= index + 3:
                return "obj", parts[index + 1]
    if len(parts) < 2 or parts[-2] not in {"store", "Objaverse"}:
        return None
    kind = "place" if parts[-2] == "store" else "obj"
    category = re.sub(r"(?:_\d+)+$", "", parts[-1])
    return kind, category


def canonical_instance(instance: str) -> str:
    return str(instance).replace("/World/ground/terrain/", "/World/")


def episode_target_key(episode: dict) -> tuple[str, str] | None:
    if episode.get("goal_scoring_version") == "semantic_aabb_v1":
        from navverse.target_catalog import episode_target_selection

        return "obj", episode_target_selection(episode)["category"]
    if (str(episode.get("scene_type", "")).startswith("gr")
            and episode.get("goal_scoring_version") != "category_aabb_v1"):
        return None
    keys = {target_key(goal.get("instance", "")) for goal in episode.get("goals", [])}
    if len(keys) != 1 or None in keys:
        return None
    return keys.pop()


def episode_goal_targets(episode: dict, targets: list[dict], instruction_type: str = "target") -> list[dict]:
    if instruction_type not in {"target", "vln"}:
        raise ValueError(f"Unknown instruction type: {instruction_type}")
    key = episode_target_key(episode)
    if key is None:
        raise ValueError("Episode has no unambiguous target category")
    if episode.get("goal_scoring_version") == "semantic_aabb_v1":
        from navverse.target_catalog import episode_target_selection

        selection = episode_target_selection(episode)
        eligible = set(selection["eligible_instances"])
        candidates = [target for target in targets if canonical_instance(target["instance"]) in eligible]
        if {canonical_instance(target["instance"]) for target in candidates} != eligible:
            raise ValueError("Reviewed semantic target group is incomplete in the scene")
    else:
        candidates = [target for target in targets if target_key(target["instance"]) == key]
    original = {canonical_instance(goal["instance"]) for goal in episode["goals"]}
    available = {canonical_instance(target["instance"]) for target in candidates}
    if missing := original - available:
        raise ValueError(f"Annotated instances missing from scene: {sorted(missing)}")
    if instruction_type == "vln":
        candidates = [target for target in candidates if canonical_instance(target["instance"]) in original]
    return candidates


def point_to_aabb_distances(position, bounds) -> np.ndarray:
    position = np.asarray(position, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Robot position must be three finite world coordinates")
    if bounds.ndim != 2 or bounds.shape[1] != 6 or not len(bounds):
        raise ValueError("Target bounds must be a nonempty N x 6 array")
    if not np.isfinite(bounds).all() or np.any(bounds[:, :3] > bounds[:, 3:]):
        raise ValueError("Target bounds must be finite with minimum <= maximum")
    delta = np.maximum(np.maximum(bounds[:, :3] - position, position - bounds[:, 3:]), 0)
    return np.linalg.norm(delta, axis=1)


def _outdoor_target_prims(stage, keys):
    for root in ("/World", "/World/ground/terrain"):
        for branch in ("store", "Objaverse"):
            parent = stage.GetPrimAtPath(f"{root}/{branch}")
            if parent:
                yield from (prim for prim in parent.GetChildren()
                            if target_key(str(prim.GetPath())) in keys)


def _indoor_target_prims(stage, keys):
    for branch in ("Furnitures", "Animation"):
        parent = stage.GetPrimAtPath(f"/World/ground/terrain/Meshes/{branch}")
        if not parent:
            continue
        for category in parent.GetChildren():
            if ("obj", category.GetName()) not in keys:
                continue
            for model in category.GetChildren():
                instance = model.GetChild("Instance")
                prim = instance if instance.IsValid() else model
                if prim.IsActive():
                    yield prim


def scene_category_targets(stage, keys: set[tuple[str, str]], *, episode=None) -> list[dict]:
    if episode is not None and episode.get("goal_scoring_version") == "semantic_aabb_v1":
        from navverse.target_catalog import catalog_target_groups, episode_target_selection, selection_catalog_path

        selection = episode_target_selection(episode)
        if keys != {("obj", selection["category"])}:
            raise ValueError("Scoring category differs from the described target group")
        groups = catalog_target_groups(stage, episode["scene_id"], selection_catalog_path(episode))
        return [{**target, "semantic_category": selection["category"]}
                for target in groups[selection["category"]]["targets"]]
    from itertools import chain
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True)
    targets = []
    prims = chain(_outdoor_target_prims(stage, keys), _indoor_target_prims(stage, keys))
    for prim in prims:
        instance = str(prim.GetPath())
        key = target_key(instance)
        box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        if box.IsEmpty():
            raise ValueError(f"Target has no loaded geometry: {instance}")
        lower, upper = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        bounds = np.concatenate([lower, upper])
        point_to_aabb_distances(lower, [bounds])
        targets.append({"instance": instance, "target_type": key[0], "category": key[1],
                        "bbox": bounds.tolist(), "location": ((lower + upper) / 2).tolist()})
    found = {target_key(target["instance"]) for target in targets}
    if missing := keys - found:
        raise ValueError(f"Scene has no geometry for target categories: {sorted(missing)}")
    return sorted(targets, key=lambda target: target["instance"])


def open_aligned_scene(scene_path: Path, scale: float, align_ground: bool):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    terrain = UsdGeom.Xform.Define(stage, "/World/ground/terrain")
    terrain.GetPrim().GetReferences().AddReference(str(scene_path.resolve()))
    terrain.ClearXformOpOrder()
    translate_attr = terrain.GetPrim().GetAttribute("xformOp:translate")
    scale_attr = terrain.GetPrim().GetAttribute("xformOp:scale")
    translation = UsdGeom.XformOp(translate_attr) if translate_attr else terrain.AddTranslateOp()
    scaling = UsdGeom.XformOp(scale_attr) if scale_attr else terrain.AddScaleOp()
    terrain.SetXformOpOrder([translation, scaling])
    translation.Set(Gf.Vec3d(0, 0, 0))
    scale_vector = Gf.Vec3d if scaling.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f
    scaling.Set(scale_vector(scale, scale, scale))
    offset = 0.0
    if align_ground:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True)
        box = cache.ComputeWorldBound(terrain.GetPrim()).ComputeAlignedBox()
        if box.IsEmpty():
            raise ValueError(f"Scene has no loaded geometry: {scene_path}")
        offset = -float(box.GetMin()[2]) - 20.0
        translation.Set(Gf.Vec3d(0, 0, offset))
    return stage, offset
