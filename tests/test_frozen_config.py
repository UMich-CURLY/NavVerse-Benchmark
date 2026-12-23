from pathlib import Path

import yaml

from navverse.frozen_config import decode, encode
from navverse.goal_geometry import episode_target_key


class ConstructorProbe:
    def __init__(self):
        self.value = (1, 2)


def test_round_trip_does_not_execute_constructor(monkeypatch):
    config = ConstructorProbe()
    config.selection = slice(None)
    config.nested = {"enabled": True}
    data = encode(config)

    def forbidden_constructor(self):
        raise AssertionError("Frozen loading must not execute config constructors")

    monkeypatch.setattr(ConstructorProbe, "__init__", forbidden_constructor)
    restored = decode(data)
    assert encode(restored) == data
    assert restored.value == (1, 2)
    assert restored.selection == slice(None)


def test_complete_protocol_files_do_not_inherit_base_configuration():
    root = Path(__file__).resolve().parents[1] / "configs/episode_quality_v1"
    configs = [yaml.safe_load((root / f"{name}.yaml").read_text())
               for name in ("runtime", "grc", "vcp", "innout")]
    for config in configs:
        assert "defaults" not in config and "extends" not in config
        assert config["episode_protocol"] == configs[0]["episode_protocol"]
        assert config["waypoint_follower"] == configs[0]["waypoint_follower"]
        assert config["navverse"] == configs[0]["navverse"]


def test_indoor_geometry_requires_explicit_episode_protocol():
    episode = {"scene_type": "grCommercial", "goals": [{
        "instance": "/World/ground/terrain/Meshes/Furnitures/chair/model_1/Instance"}]}
    assert episode_target_key(episode) is None
    episode["goal_scoring_version"] = "category_aabb_v1"
    assert episode_target_key(episode) == ("obj", "chair")
