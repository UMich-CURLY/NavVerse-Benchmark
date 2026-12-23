from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from navverse.goal_geometry import (
    episode_target_key,
    episode_goal_targets,
    open_aligned_scene,
    point_to_aabb_distances,
    scene_category_targets,
    target_key,
)
from navverse.episode import episode_instruction, episode_target_type
from navverse.measures import DistanceToGoal, MeasureManager, OracleSuccess, SPL, Success


@pytest.mark.parametrize("instance,key", [
    ("/World/store/cafe_0_12", ("place", "cafe")),
    ("/World/ground/terrain/store/cafe_2_8", ("place", "cafe")),
    ("/World/Objaverse/garbage_truck_7", ("obj", "garbage_truck")),
    ("/World/Objaverse/park_bench_with_back_8", ("obj", "park_bench_with_back")),
    ("/World/RoadObjects/bus_1", None),
])
def test_target_categories_match_complete_names(instance, key):
    assert target_key(instance) == key


@pytest.mark.parametrize("position,expected", [
    ([0.5, 0.5, 0.5], 0),
    ([2, 0.5, 0.5], 1),
    ([4, 5, 1], 5),
    ([0.5, 0.5, 4], 3),
])
def test_point_distance_uses_all_three_axes(position, expected):
    assert point_to_aabb_distances(position, [[0, 0, 0, 1, 1, 1]])[0] == expected


def test_invalid_coordinates_cannot_silently_count_as_success():
    with pytest.raises(ValueError, match="finite"):
        point_to_aabb_distances([np.nan, 0, 0], [[0, 0, 0, 1, 1, 1]])
    with pytest.raises(ValueError, match="minimum"):
        point_to_aabb_distances([0, 0, 0], [[1, 0, 0, 0, 1, 1]])


def cube(stage, path, position):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.GetSizeAttr().Set(2)
    prim.AddTranslateOp().Set(Gf.Vec3d(*position))
    return prim


def test_indoor_geometry_accepts_other_same_category_instances_only_when_opted_in():
    stage = Usd.Stage.CreateInMemory()
    prefix = "/World/ground/terrain/Meshes"
    first = f"{prefix}/Furnitures/chair/model_1/Instance"
    second = f"{prefix}/Animation/chair/model_2/Instance"
    cube(stage, first, [0, 0, 0])
    cube(stage, second, [20, 0, 0])
    ep = {"scene_type": "grCommercial", "goal_scoring_version": "category_aabb_v1",
          "goals": [{"instance": first, "reference_path": [[-10, 0, 0], [0, 0, 0]],
                     "location": [0, 0, 0], "radius": 1}]}
    env = SimpleNamespace(scene=SimpleNamespace(stage=stage))
    measure = DistanceToGoal(env, ep)
    assert measure.distance_to_goal([22, 0, 0]) == 1
    assert measure.closest_target_instance == second
    targets = scene_category_targets(stage, {("obj", "chair")})
    assert len(targets) == 2
    assert len(episode_goal_targets(ep, targets, "vln")) == 1


def episode():
    return {"scene_id": "innout_test", "goals": [{
        "instance": "/World/ground/terrain/store/cafe_0_1", "type": "object",
        "location": [0, 0, 0], "radius": 1,
        "reference_path": [[-10, 0, 0], [0, 0, 0]],
    }]}


def test_live_metric_accepts_unannotated_same_category_without_mutating_reference_goals():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    cube(stage, "/World/ground/terrain/store/cafe_9_4", [20, 0, 0])
    cube(stage, "/World/ground/terrain/store/cafeteria_0_2", [30, 0, 0])
    env = SimpleNamespace(args=SimpleNamespace(instruction_type="target"), scene=SimpleNamespace(stage=stage))
    ep = episode()
    original = deepcopy(ep)
    measure = DistanceToGoal(env, ep)
    assert measure.distance_to_goal([22, 0, 0]) == 1
    assert ep == original
    assert measure.closest_goal_idx == 0
    assert measure.closest_target_instance.endswith("cafe_9_4")
    assert measure.distance_to_goal([22, 0, 0]) == 1
    assert ep == original
    assert episode_target_key(ep) == ("place", "cafe")
    assert measure.get_metadata()["eligible_target_count"] == 2


def test_reference_selection_retains_original_indices_for_multiple_paths_to_one_prim():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    env = SimpleNamespace(scene=SimpleNamespace(stage=stage))
    ep = episode()
    ep["goals"].append(deepcopy(ep["goals"][0]))
    ep["goals"][1]["reference_path"] = [[20, 0, 0], [1, 0, 0]]
    ep["goals"][1]["location"] = [1, 0, 0]
    original = deepcopy(ep)
    measure = DistanceToGoal(env, ep)
    measure.distance_to_goal([20, 0, 0])
    assert measure.closest_goal_idx == 1
    assert ep == original


def test_legacy_category_target_instruction_drops_instance_identity_but_vln_is_preserved():
    ep = episode()
    ep.update(objnav="cafe_0_1", placenav_goal="cafe_0_1", instruction="Go to the cafe beside the bank")
    assert episode_target_type(ep) == "place"
    assert episode_instruction(ep, "target") == "cafe"
    assert episode_instruction(ep, "vln") == ep["instruction"]


def test_explicit_instructions_remain_authoritative():
    ep = episode()
    ep["instructions"] = [{"instruction_type": "target", "instruction_content": "coffee shop"}]
    assert episode_instruction(ep, "target") == "coffee shop"


def test_live_success_requires_stop_and_spl_requires_geodesic_reference():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    cube(stage, "/World/ground/terrain/store/cafe_9_4", [20, 0, 0])
    position = np.array([-10., 0., 0.])
    env = SimpleNamespace(scene=SimpleNamespace(stage=stage), is_stop_called=[False],
                          get_body_pose=lambda: (position.copy(), [0, 0, 0, 1]))
    manager = MeasureManager()
    ep = episode()
    distance = DistanceToGoal(env, ep)
    for measure in (distance, Success(env, ep, manager), OracleSuccess(env, ep, manager), SPL(env, ep, manager)):
        manager.register_measure(measure)
    manager.reset_measures()
    position[:] = [22, 0, 0]
    manager.update_measures()
    assert manager.get_measurements()["success"] == 0
    assert manager.get_measurements()["oracle_success"] == 1
    env.is_stop_called[0] = True
    manager.update_measures()
    assert manager.get_measurements()["success"] == 1
    assert manager.get_measurements()["spl"] is None
    assert distance.get_metadata()["success_requires_stop"] is True
    assert manager.get_goal_scoring_metadata()["spl_distance_basis"] == "geodesic_shortest_path"
    assert manager.get_goal_scoring_metadata()["spl_available"] is False


def test_live_success_threshold_is_strict():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    env = SimpleNamespace(scene=SimpleNamespace(stage=stage), is_stop_called=[True],
                          get_body_pose=lambda: ([2.6, 0, 0], [0, 0, 0, 1]))
    ep = episode()
    manager = MeasureManager()
    for measure in (DistanceToGoal(env, ep), Success(env, ep, manager)):
        manager.register_measure(measure)
    manager.reset_measures()
    assert manager.get_measurements()["distance_to_goal"] == pytest.approx(1.6)
    assert manager.get_measurements()["success"] == 0


def test_vln_uses_bbox_distance_only_to_its_annotated_goal():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    cube(stage, "/World/ground/terrain/store/cafe_9_4", [20, 0, 0])
    env = SimpleNamespace(args=SimpleNamespace(instruction_type="vln"), scene=SimpleNamespace(stage=stage))
    ep = episode()
    ep["goals"][0]["reference_path"] = [[-10, 0, 0], [-5, 0, 0]]
    measure = DistanceToGoal(env, ep)
    assert measure.distance_to_goal([22, 0, 0]) == 21
    assert len(ep["goals"]) == 1


def test_missing_annotated_instance_cannot_be_replaced_silently():
    with pytest.raises(ValueError, match="Annotated instances missing"):
        episode_goal_targets(episode(), [{"instance": "/World/store/cafe_9_4"}])


def test_reference_endpoint_does_not_override_near_storefront_geometry():
    stage = Usd.Stage.CreateInMemory()
    cube(stage, "/World/ground/terrain/store/cafe_0_1", [0, 0, 0])
    env = SimpleNamespace(args=SimpleNamespace(instruction_type="target"), scene=SimpleNamespace(stage=stage))
    ep = episode()
    ep["goals"][0]["reference_path"] = [[-10, 0, 0], [-5, 0, 0]]
    measure = DistanceToGoal(env, ep)
    assert measure.distance_to_goal([1.25, 0, 0]) == 0.25
    assert measure.closest_goal_idx == 0


def test_legacy_reference_goal_without_instance_keeps_working():
    ep = {"goals": [{"reference_path": [[0, 0, 0], [5, 0, 0]], "radius": 0}]}
    measure = DistanceToGoal(SimpleNamespace(), ep)
    assert measure.distance_to_goal([2, 0, 0]) == 3
    assert measure.get_metadata()["closest_target_instance"] is None
    assert measure.get_metadata()["distance_metric"] == "legacy_reference_path_surrogate"


def test_offline_alignment_matches_runtime_scale_and_ground_translation(tmp_path):
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    cube(stage, "/World/Objaverse/seagull_1", [0, 0, 10])
    stage.GetRootLayer().Save()
    aligned, offset = open_aligned_scene(path, 2, True)
    targets = scene_category_targets(aligned, {("obj", "seagull")})
    assert offset == -38
    assert targets[0]["bbox"] == [-2, -2, -20, 2, 2, -16]
