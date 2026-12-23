from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import yaml
import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from baselines.preset_config import list_presets, load_preset, resolve_preset_argv
from navverse.episode import VLNEpisode
from navverse.launcher.backends import docker_command, sagemaker_request
from navverse.launcher import cli as launcher_cli
from navverse.launcher.cli import main
from navverse.launcher.config import (
    DEFAULT_BENCHMARK_PRESET,
    DEFAULT_KEYBOARD_TEST_EPISODE_LABEL,
    TASKS,
    base_config,
)
from navverse.launcher.container_entrypoint import _prepare_uninavid
from navverse.launcher.discovery import (
    discover_episode_browser_groups,
    discover_splits,
    get_split,
    resolve_split_episode_folder,
)
from navverse.launcher.tasks import build_task


write_release_marker = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts" / "download_navverse_data.py")
)["write_release_marker"]


def benchmark_config(**overrides):
    config = base_config("benchmark")
    config["extra_args"] = overrides.pop("extra_args", [])
    config["benchmark"] = {
        "preset": overrides.pop("preset", DEFAULT_BENCHMARK_PRESET),
        "config_path": overrides.pop("config_path", None),
        "split_set": overrides.pop("split_set", None),
        "agent": overrides.pop("agent", None),
        "conda_env": overrides.pop("conda_env", None),
        "episode_folder": overrides.pop("episode_folder", None),
        "scene_folder": overrides.pop("scene_folder", None),
        "gpu_ids": overrides.pop("gpu_ids", None),
        "num_gpus": overrides.pop("num_gpus", None),
    }
    config["execution"].update(overrides)
    return config


def test_release_marker_records_verified_install(tmp_path):
    marker = tmp_path / "NAVVERSE_DATA_RELEASE_july23.json"
    write_release_marker(
        marker,
        repo_id="example/navverse",
        archive_name="release.tar.gz",
        checksum="a" * 64,
        counts={"outdoor": 52},
    )
    payload = json.loads(marker.read_text())
    assert payload["sha256"] == "a" * 64
    assert payload["counts"] == {"outdoor": 52}


def test_relocates_uninavid_absolute_asset_paths(tmp_path):
    model = tmp_path / "uninavid-7b"
    model.mkdir()
    (tmp_path / "eva_vit_g.pth").write_bytes(b"weights")
    (model / "config.json").write_text(
        json.dumps(
            {
                "mm_vision_tower": "/old/eva_vit_g.pth",
                "image_processor": "/old/processor",
            }
        )
    )
    assert _prepare_uninavid(tmp_path) == model
    config = json.loads((model / "config.json").read_text())
    assert config["mm_vision_tower"] == str(tmp_path / "eva_vit_g.pth")
    assert "/old/" not in config["image_processor"]


def test_discovers_split_metadata_and_duplicates(tmp_path):
    (tmp_path / "scene.json").write_text(
        json.dumps([{"scene_id": "scene", "episode_id": 1, "task_type": "objnav"}])
    )
    (tmp_path / "tiny_set.txt").write_text("scene_1\nscene_1\n")
    split = next(item for item in discover_splits(tmp_path) if item.name == "tiny")
    assert split.valid
    assert split.unique_count == 1
    assert split.duplicate_count == 1
    assert split.scene_count == 1


def test_browses_episodes_by_dataset_family_and_scene(tmp_path):
    (tmp_path / "episodes.json").write_text(
        json.dumps(
            [
                {
                    "scene_id": "vcp_amsterdam",
                    "episode_id": 31,
                    "scene_type": "vcp",
                },
                {
                    "scene_id": "innout_austin",
                    "episode_id": 4,
                    "scene_type": "innout",
                },
                {
                    "scene_id": "grCommercial_scene1",
                    "episode_id": 2,
                    "scene_type": "grCommercial",
                },
                {"scene_id": "test_generator", "episode_id": 0, "scene_type": "test"},
            ]
        )
    )

    groups = discover_episode_browser_groups(tmp_path)

    assert groups == {
        "GRScenes": {"grCommercial_scene1": ["grCommercial_scene1_2"]},
        "InNOut": {"innout_austin": ["innout_austin_4"]},
        "VC / VCP (outdoor)": {"vcp_amsterdam": ["vcp_amsterdam_31"]},
    }


def test_interactive_keyboard_test_browses_when_episode_label_is_blank(
    tmp_path, monkeypatch
):
    (tmp_path / "episodes.json").write_text(
        json.dumps(
            [
                {
                    "scene_id": "innout_austin",
                    "episode_id": 4,
                    "scene_type": "innout",
                }
            ]
        )
    )
    selections = iter(
        [
            "keyboard-test — test one episode with the GUI and keyboard",
            "InNOut",
            "innout_austin",
            "innout_austin_4",
            "turtlebot",
            "objnav",
        ]
    )
    text_answers = iter([str(tmp_path), str(tmp_path), ""])
    prompts = []

    def select(message, choices, default=None):
        prompts.append(message)
        answer = next(selections)
        assert answer in choices
        return answer

    monkeypatch.setattr(launcher_cli, "_select", select)
    monkeypatch.setattr(
        launcher_cli,
        "_text",
        lambda message, default="": next(text_answers),
    )

    argv = launcher_cli._interactive_argv()

    assert argv[argv.index("--episode-label") + 1] == "innout_austin_4"
    assert prompts[1:4] == ["Dataset family", "Scene", "Episode"]


def test_select_menu_highlights_the_default_focused_item():
    tokens = launcher_cli._menu_tokens(
        "Task", [("default", "Default"), ("other", "Other")], 0, set(), False
    )
    assert tokens[-2] == ("class:highlighted", "» Default\n")
    assert tokens[-1] == ("class:text", "  Other\n")


def test_select_menu_runs_with_prompt_toolkit_input(monkeypatch):
    original_init = Application.__init__
    with create_pipe_input() as pipe:
        pipe.send_text("\r")

        def init_with_pipe(self, *args, **kwargs):
            kwargs["input"] = pipe
            kwargs["output"] = DummyOutput()
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(Application, "__init__", init_with_pipe)
        assert launcher_cli._select("Task", ["setup", "keyboard-test"], "keyboard-test") == (
            "keyboard-test"
        )


def test_checkbox_highlights_cursor_independently_of_default_selection():
    choices = [("0", "GPU 0"), ("1", "GPU 1")]

    tokens = launcher_cli._menu_tokens("Visible GPUs", choices, 0, {"0"}, True)
    assert tokens[-2] == ("class:highlighted", "» [✓] GPU 0\n")
    assert tokens[-1] == ("class:text", "  [ ] GPU 1\n")

    tokens = launcher_cli._menu_tokens("Visible GPUs", choices, 1, {"0"}, True)
    assert tokens[-2] == ("class:text", "  [✓] GPU 0\n")
    assert tokens[-1] == ("class:highlighted", "» [ ] GPU 1\n")


def test_resolves_split_to_isolated_episode_subfolder(tmp_path):
    root = tmp_path / "episodes"
    legacy = root / "legacy"
    legacy.mkdir(parents=True)
    (legacy / "scene.json").write_text(
        json.dumps([{"scene_id": "legacy_scene", "episode_id": 1}])
    )
    (root / "legacy_set.txt").write_text("legacy_scene_1\n")

    split = next(item for item in discover_splits(root) if item.name == "legacy")
    runtime_folder = resolve_split_episode_folder(root, split)
    labels = {
        episode.episode_label for episode in VLNEpisode.from_json_folder(runtime_folder)
    }
    assert split.valid
    assert split.labels == ["legacy_scene_1"]
    assert runtime_folder == legacy
    assert "legacy_scene_1" in labels


def test_versioned_split_routes_duplicate_ids_without_changing_legacy(tmp_path):
    original = tmp_path / "grCommercial"
    revised = tmp_path / "test500"
    scenes = revised / "scene_data"
    original.mkdir()
    scenes.mkdir(parents=True)
    old = {"scene_id": "grCommercial_scene1", "episode_id": 1, "task_type": "objnav", "objnav": "shelf"}
    new = {**old, "objnav": "toy_storage_rack"}
    (original / "scene.json").write_text(json.dumps([old]))
    (revised / "scene.json").write_text(json.dumps([new]))
    for name in ("benchmark450", "benchmark500"):
        (tmp_path / f"{name}_set.txt").write_text("grCommercial_scene1_1\n")
    (tmp_path / "split_manifest.json").write_text(json.dumps({"episode_folders": {
        "benchmark500": {"episode_folder": "test500", "scene_folder": "test500/scene_data"}}}))
    splits = {split.name: split for split in discover_splits(tmp_path)}
    current = splits["benchmark500"]
    assert current.valid and current.scene_folder == scenes
    assert resolve_split_episode_folder(tmp_path, current) == revised
    assert VLNEpisode.from_json_folder(revised)[0]["objnav"] == "toy_storage_rack"
    assert splits["benchmark450"].scene_folder is None
    assert (original / "scene.json").read_text() == json.dumps([old])


def test_unconfigured_split_finds_episodes_in_a_reserved_folder(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "test_generator.json").write_text(json.dumps([{"scene_id": "test_generator", "episode_id": 0}]))
    (legacy / "scene.json").write_text(json.dumps([{"scene_id": "grCommercial_scene1", "episode_id": 1}]))
    (tmp_path / "benchmark450_set.txt").write_text("grCommercial_scene1_1\n")
    (tmp_path / "dummy_action_test_set.txt").write_text("test_generator_0\n")
    (tmp_path / "missing_set.txt").write_text("nowhere_0\n")
    (tmp_path / "split_manifest.json").write_text(json.dumps({"episode_folders": {
        "benchmark450": {"episode_folder": "legacy"}}}))
    splits = {split.name: split for split in discover_splits(tmp_path)}
    smoke = splits["dummy_action_test"]
    assert smoke.valid and smoke.episode_folder == legacy
    assert resolve_split_episode_folder(tmp_path, smoke) == legacy
    assert splits["missing"].missing_labels == ["nowhere_0"]


def test_episodes_of_one_split_keep_its_folders(tmp_path):
    from baselines.eval_navverse import resolve_requested_episode_split

    for name in ("improved", "improved/scenes", "original"):
        (tmp_path / name).mkdir()
    for name in ("improved", "original"):
        (tmp_path / name / "scene.json").write_text(json.dumps([
            {"scene_id": "scene", "episode_id": index} for index in range(3)]))
    (tmp_path / "benchmark500_set.txt").write_text("scene_0\nscene_1\n")
    (tmp_path / "split_manifest.json").write_text(json.dumps({"episode_folders": {
        "benchmark500": {"episode_folder": "improved", "scene_folder": "improved/scenes"}}}))
    split = get_split(tmp_path, "benchmark500:scene_1")
    assert split.valid and split.labels == ["scene_1"]
    with pytest.raises(ValueError, match="does not contain scene_2"):
        get_split(tmp_path, "benchmark500:scene_1,scene_2")

    eval_args = SimpleNamespace(episode_folder=str(tmp_path), scene_folder="base")
    project_args = SimpleNamespace(episode_labels="benchmark500:scene_1,scene_0")
    resolve_requested_episode_split(eval_args, project_args)
    assert project_args.episode_labels == "scene_1,scene_0"
    assert project_args.episode_folder == eval_args.episode_folder == str(tmp_path / "improved")
    assert project_args.scene_folder == eval_args.scene_folder == str(tmp_path / "improved/scenes")

    task = build_task({**base_config("keyboard-test"), "keyboard_test": {
        "episode_label": "benchmark500:scene_1", "episode_folder": str(tmp_path), "scene_folder": "base",
        "robot_name": "spot", "task_type": "objnav", "gui_max_fps": 30.0}})
    assert task.command[task.command.index("--episode_label") + 1] == "scene_1"
    assert task.inputs == {"episodes": str(tmp_path / "improved"), "scenes": str(tmp_path / "improved/scenes")}


def test_split_rebuild_preserves_installed_dataset_bindings_and_rejects_resampling(tmp_path):
    preserve = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/build_vcp_scene_split.py")
    )["preserve_versioned_splits"]
    metadata = {"episode_folders": {"benchmark500": {"episode_folder": "test500"}}}
    (tmp_path / "split_manifest.json").write_text(json.dumps(metadata))
    (tmp_path / "benchmark500_set.txt").write_text("scene_1\n")
    outputs = {"train_set.txt": ["train_1"]}
    assert preserve(tmp_path, outputs) == metadata
    assert outputs["benchmark500_set.txt"] == ["scene_1"]
    with pytest.raises(ValueError, match="Cannot resample installed versioned split"):
        preserve(tmp_path, {"benchmark500_set.txt": ["scene_2"]})


def test_all_presets_parse_and_inheritance_is_applied():
    presets = list_presets()
    assert len({preset["name"] for preset in presets}) == len(presets)
    inherited = load_preset("benchmark_uninavid_450")
    assert inherited["arguments"]["agent"] == "UniNaVid"
    assert inherited["arguments"]["episode_labels"] == "benchmark450"
    assert inherited["arguments"]["save_video"] is False


def test_unverified_poliformer_preset_warns_without_disabling_launch():
    task = build_task(benchmark_config(preset="benchmark_poliformer"))
    assert "--preset" in task.command
    assert any("WARNING" in note and "PoliFormer" in note for note in task.notes)


def test_external_preset_inheritance_and_explicit_argument_precedence(tmp_path):
    parent = tmp_path / "parent.yaml"
    child = tmp_path / "child.yaml"
    parent.write_text("arguments:\n  agent: UniNaVid\n  gpu_ids: '0,1'\n")
    child.write_text("extends: parent.yaml\narguments:\n  gpu_ids: '2'\n")
    assert load_preset(child)["arguments"] == {"agent": "UniNaVid", "gpu_ids": "2"}

    argv, _ = resolve_preset_argv(
        ["--preset", "benchmark_uninavid", "--agent", "Dummy"]
    )
    agent_positions = [index for index, value in enumerate(argv) if value == "--agent"]
    assert len(agent_positions) == 2
    assert argv[agent_positions[-1] + 1] == "Dummy"


def test_builds_all_five_native_task_specs():
    setup = base_config("setup")
    setup.update(extra_args=[], setup={"env_name": "navverse"})
    download = base_config("download")
    download.update(
        extra_args=[],
        download={
            "raw": False,
            "repo_id": None,
            "archive": None,
            "output_dir": None,
            "download_dir": None,
            "env_file": None,
            "archive_path": None,
            "checksum_path": None,
            "max_workers": None,
            "include": None,
            "ignore": None,
            "no_hf_transfer": False,
            "verify_only": False,
            "overwrite": False,
            "keep_archive": False,
            "skip_episodes": False,
            "no_update_env": False,
            "conda_env": "navverse",
        },
    )
    build = base_config("build")
    build["extra_args"] = []
    keyboard_test = base_config("keyboard-test")
    keyboard_test.update(
        extra_args=[],
        keyboard_test={
            "episode_label": DEFAULT_KEYBOARD_TEST_EPISODE_LABEL,
            "episode_folder": "/data/episodes",
            "scene_folder": "/data/scenes",
            "robot_name": "spot",
            "task_type": "objnav",
            "gui_max_fps": 30.0,
            "conda_env": "navverse",
        },
    )
    benchmark = benchmark_config(run_name="smoke")

    specs = [
        build_task(config)
        for config in (setup, download, build, keyboard_test, benchmark)
    ]
    assert [spec.task for spec in specs] == list(TASKS)
    assert specs[0].command[:2] == ["bash", "scripts/setup_navverse.sh"]
    assert specs[1].command[:2] == ["python", "scripts/download_navverse_data.py"]
    assert specs[2].command[:2] == ["bash", "docker/build_docker.sh"]
    test_task = specs[3]
    assert test_task.command[0:2] == ["python", "-u"]
    assert test_task.command[2].endswith("scripts/navverse_evaluation.py")
    assert "--episode_label" in test_task.command
    assert "--agent" not in test_task.command
    assert "--headless" not in test_task.command
    assert (
        test_task.command[test_task.command.index("--disable_socket_server") + 1]
        == "true"
    )
    assert (
        test_task.command[test_task.command.index("--on_demand_render") + 1]
        == "false"
    )
    assert test_task.cwd.name.startswith("keyboard-test_")
    assert test_task.conda_env == "navverse"
    assert specs[4].command[:3] == ["python", "-u", "baselines/eval_navverse.py"]


def test_benchmark_native_docker_and_sagemaker_generation(tmp_path):
    config = benchmark_config(
        preset="benchmark_smoke",
        run_name="smoke",
        episode_folder=str(tmp_path / "episodes"),
        scene_folder=str(tmp_path / "scenes"),
        gpu_ids="0,1",
        num_gpus=2,
    )
    task = build_task(config)
    assert task.conda_env == "navverse"
    assert task.command[task.command.index("--scene_folder") + 1] == str(
        tmp_path / "scenes"
    )
    assert task.command[task.command.index("--gpu_ids") + 1] == "0,1"
    assert task.command[task.command.index("--num_gpu") + 1] == "2"

    config["execution"].update(backend="docker", image="navverse:test")
    docker = docker_command(task, config)
    assert docker[:4] == ["docker", "run", "--rm", "--gpus"]
    assert docker[docker.index("--runtime") + 1] == "nvidia"
    assert "NVIDIA_DRIVER_CAPABILITIES=all" in docker
    assert "navverse:test" in docker

    image = "123456789012.dkr.ecr.us-west-2.amazonaws.com/navverse:test"
    config["execution"].update(backend="sagemaker", image=image)
    config["inputs"].update(
        scenes_s3_uri="s3://bucket/scenes/",
        uninavid_s3_uri="s3://bucket/uninavid/",
    )
    config["sagemaker"].update(
        role_arn="arn:aws:iam::123456789012:role/navverse",
        bucket="bucket",
        image_uri=image,
    )
    request = sagemaker_request(task, config, "s3://bucket/config/config.yaml")
    assert request["AlgorithmSpecification"]["ContainerEntrypoint"] == [
        "python",
        "-m",
        "navverse.launcher.container_entrypoint",
    ]
    assert [item["ChannelName"] for item in request["InputDataConfig"]] == [
        "config",
        "scenes",
        "uninavid",
    ]


def test_cli_dry_runs_every_public_task(capsys):
    commands = (
        ["setup", "--dry-run"],
        ["download", "--dry-run"],
        ["build", "--dry-run"],
        ["keyboard-test", "--episode-label", "scene_0", "--dry-run"],
        ["keyboard-test", "--dry-run"],
        ["benchmark", "--preset", "benchmark_smoke", "--dry-run"],
    )
    for argv in commands:
        assert main(argv) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["task"]["task"] == argv[0]
        assert payload["launch"]["backend"] == "native"
        if argv[0] == "keyboard-test":
            command = payload["launch"]["command"]
            assert "--agent" not in command
            assert "--headless" not in command
            assert "--robot_name" in command
            assert command[command.index("--robot_name") + 1] == "spot"
            assert command[command.index("--on_demand_render") + 1] == "false"
            assert command[command.index("--episode_label") + 1] == (
                "scene_0"
                if "--episode-label" in argv
                else DEFAULT_KEYBOARD_TEST_EPISODE_LABEL.rpartition(":")[2]
            )


def test_keyboard_test_rejects_forwarded_args_that_could_enable_agents(capsys):
    try:
        main(
            [
                "keyboard-test",
                "--episode-label",
                "scene_0",
                "--agent",
                "Dummy",
                "--dry-run",
            ]
        )
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("keyboard-test should reject arbitrary forwarded args")
    assert "keyboard-test does not forward arbitrary arguments" in capsys.readouterr().err


def test_launcher_interface_contains_only_supported_tasks(capsys):
    assert main(["--list-tasks"]) == 0
    output = capsys.readouterr().out
    assert [line.split(":", 1)[0] for line in output.splitlines()] == list(TASKS)
    assert "sft:" not in output
    assert "rl:" not in output


def test_default_benchmark_is_test500_without_video():
    assert DEFAULT_BENCHMARK_PRESET == "benchmark_uninavid"
    preset = load_preset(DEFAULT_BENCHMARK_PRESET)
    assert preset["arguments"]["episode_labels"] == "benchmark500"
    assert preset["arguments"]["save_video"] is False
    assert preset["arguments"]["wandb"] is False


def test_packaged_yaml_configuration_is_valid():
    for preset in list_presets():
        payload = yaml.safe_load(Path(preset["path"]).read_text())
        assert isinstance(payload, dict)
        assert isinstance(preset["arguments"], dict)
