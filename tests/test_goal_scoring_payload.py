import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from navverse.episode import episode_instruction, episode_target_type


@pytest.mark.parametrize("manager_available", [True, False])
def test_scoring_metadata_payload_handles_initialized_and_uninitialized_measures(manager_available):
    path = Path("navverse/sim.py")
    tree = ast.parse(path.read_text())
    sim_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VLNSim")
    method = next(node for node in sim_class.body if isinstance(node, ast.FunctionDef) and node.name == "_build_info_payload")
    namespace = {"episode_instruction": episode_instruction, "episode_target_type": episode_target_type}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    scoring = {"closest_target_instance": "/World/Objaverse/park_bench_2", "success_requires_stop": True}
    manager = SimpleNamespace(measures={"distance_to_goal": SimpleNamespace(get_metadata=lambda: scoring)},
                              get_goal_scoring_metadata=lambda: scoring)
    episode = {"scene_id": "vc_test", "episode_id": 0, "closest_goal_idx": 0, "objnav": "park_bench",
               "goals": [{"instance": "/World/Objaverse/park_bench_1", "location": [0, 0, 0]}]}
    sim = SimpleNamespace(current_episode=episode, args=SimpleNamespace(instruction_type="target"),
                          env=SimpleNamespace(measure_manager=manager if manager_available else None))
    payload = namespace["_build_info_payload"](sim, {"measurements": {"success": 1}})
    assert payload.get("goal_scoring") == (scoring if manager_available else None)
    assert payload["gt_goal_position"] == [0, 0, 0]
    assert episode["closest_goal_idx"] == 0


def test_target_catalog_is_parsed_once_until_it_changes(tmp_path, monkeypatch):
    import navverse.target_catalog as module

    parsed = []
    original = module.yaml.safe_load
    monkeypatch.setattr(module.yaml, "safe_load", lambda content: parsed.append(1) or original(content))
    path = tmp_path / "catalog.yaml"
    path.write_text("version: indoor-targets-v1\nscenes: {}\n")
    first = module.load_target_catalog(path)
    assert module.load_target_catalog(path) == first and len(parsed) == 1
    path.write_text("version: indoor-targets-v1\nscenes: {a: {}}\n")
    changed = module.load_target_catalog(path)
    assert changed[0]["scenes"] == {"a": {}} and changed[1] != first[1] and len(parsed) == 2
