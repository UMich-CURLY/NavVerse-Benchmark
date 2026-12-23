import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import time
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np
import torch

from navverse.episode import VLNEpisode
from navverse.vector_reference import EpisodeEnvView, scene_key


def make_env():
    positions = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    commands = torch.tensor([[1.0, 0, 0], [0, 0, 0.5]])
    env = SimpleNamespace(
        positions=positions, step_dt=0.05, is_stop_called=torch.tensor([False, False]),
        measure_names=["PathLength", "HorizontalPathLength", "DistanceToGoal", "ClosestGoal",
                       "Success", "SoftSuccess", "SPL", "OracleSuccess", "SimDuration"],
        get_body_pose=lambda index: (positions[index].copy(), np.array([0, 0, 0, 1])),
        get_velocity_command=lambda index: commands[index],
    )
    return env


def episode(index):
    start = [10 * index, 0, 0]
    end = [10 * index + 5, 0, 0]
    return VLNEpisode({"episode_id": index, "start_position": start,
                       "goals": [{"reference_path": [start, end], "radius": 0.0, "location": end}]})


def test_episode_metrics_and_stop_are_independent():
    env = make_env()
    first, second = [EpisodeEnvView(env, episode(i), i) for i in range(2)]
    env.positions[0] = [4.5, 0, 0]
    first.env_step = 20
    first.measure_manager.update_measures()
    second.measure_manager.update_measures()
    env.is_stop_called[0] = True
    first.refresh_stop_measures()
    assert first.measure_manager.get_measurements()["success"] == 1.0
    assert second.measure_manager.get_measurements()["success"] == 0.0
    assert first.measure_manager.get_measurements()["sim_duration"] == 1.0
    assert second.measure_manager.get_measurements()["sim_duration"] == 0.0
    frozen = dict(first.measure_manager.get_measurements())
    env.positions[1] = [12, 0, 0]
    second.env_step += 1
    second.measure_manager.update_measures()
    assert first.measure_manager.get_measurements() == frozen
    assert not second.is_stop_called[0]
    assert first.get_velocity_command()[0] == 1.0
    assert second.get_velocity_command()[2] == 0.5


def test_scene_batches_preserve_episode_specific_starts():
    assert scene_key(episode(0)) == scene_key(episode(1))
    other = episode(1)
    other["scene_scale"] = 2
    assert scene_key(episode(0)) != scene_key(other)


def test_finished_slot_pose_and_metrics_survive_other_slots_stepping():
    env = make_env()
    first, second = [EpisodeEnvView(env, episode(i), i) for i in range(2)]
    env.positions[0] = [4.5, 0, 0]
    first.env_step = 20
    first.measure_manager.update_measures()
    env.is_stop_called[0] = True
    first.refresh_stop_measures()
    first.finish("stop_called")
    frozen = first.get_body_pose()[0].copy()
    frozen_metrics = dict(first.measure_manager.get_measurements())
    env.positions[:] += 2
    second.env_step += 1
    second.measure_manager.update_measures()
    np.testing.assert_array_equal(first.get_body_pose()[0], frozen)
    assert first.measure_manager.get_measurements() == frozen_metrics
    assert not first.active and second.active
    assert first.termination_reason == "stop_called"
    assert first.is_stop_called[0] and not second.is_stop_called[0]


def make_wrapper():
    module = ast.parse(Path("navverse/vln_env_wrapper.py").read_text())
    wrapper_class = next(node for node in module.body if isinstance(node, ast.ClassDef)
                         and node.name == "VLNEnvWrapper")
    methods = {"_episode_view_info", "_episode_views_info", "_finish_requested_views", "_finish_requested_view",
               "_update_episode_views", "_step_episode_views", "hold_envs", "_env_state", "_restore_held_envs",
               "_settle_warming_envs", "_invalid_initialization"}
    wrapper_class.bases = []
    wrapper_class.body = [node for node in wrapper_class.body
                          if isinstance(node, ast.FunctionDef) and node.name in methods]
    namespace = {"torch": torch, "time": time, "np": np}
    exec(compile(ast.Module(body=[wrapper_class], type_ignores=[]), "wrapper_step", "exec"), namespace)
    wrapper = namespace["VLNEnvWrapper"]()
    env = make_env()
    wrapper.episode_views = [EpisodeEnvView(env, episode(i), i) for i in range(2)]
    wrapper.initialization_failed = torch.zeros(2, dtype=torch.bool)
    wrapper.is_stop_called = env.is_stop_called
    wrapper.held_envs, wrapper.warming_envs = {}, {}
    wrapper.args = SimpleNamespace(disable_termination=False)
    wrapper.terrain_eval = SimpleNamespace(measurements=lambda: {})
    wrapper.num_envs, wrapper.device, wrapper.env_step = 2, "cpu", 0
    wrapper.obs, wrapper.profile_step_count = {}, 0
    wrapper._profile_record = lambda *_: None
    wrapper._profile_summary = lambda: None
    wrapper._get_high_level_obs = lambda obs: obs
    wrapper._command_to_env_action = lambda commands: commands
    wrapper.termination_manager = SimpleNamespace(compute=lambda: torch.zeros(2, dtype=torch.bool))
    actions = []

    def advance(action):
        actions.append(action.clone())
        env.positions[:] += action.numpy()
        return {}, torch.zeros(2), torch.zeros(2, dtype=torch.bool), {}

    wrapper._step_low_level_env = advance
    return wrapper, env, actions


def test_wrapper_step_keeps_other_episode_running_after_stop():
    wrapper, _, actions = make_wrapper()
    wrapper.is_stop_called[0] = True
    _, _, done, info = wrapper._step_episode_views(torch.ones(2, 3))
    assert not done
    assert info["per_env"][0]["terminations"]["termination_reason"] == "stop_called"
    assert "terminations" not in info["per_env"][1]
    assert [view.env_step for view in wrapper.episode_views] == [0, 1]
    assert actions[0][0].count_nonzero() == 0
    assert actions[0][1].count_nonzero() == 3
    frozen = info["per_env"][0]["measurements"]
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.episode_views[0].measure_manager.get_measurements() == frozen
    assert wrapper.episode_views[1].env_step == 2


def add_robot(wrapper, env):
    """A robot whose joints and observation also change with every step, like the pose."""
    data = SimpleNamespace(root_state_w=torch.zeros(2, 13), joint_pos=torch.zeros(2, 12), joint_vel=torch.zeros(2, 12))
    data.root_state_w[:, 0] = torch.tensor([0.0, 10.0])
    data.root_state_w[:, 3] = 1.0

    def write_root(state, env_ids):
        data.root_state_w[env_ids] = state
        env.positions[env_ids] = state[:, :3]

    def write_joints(pos, vel, env_ids):
        data.joint_pos[env_ids], data.joint_vel[env_ids] = pos, vel

    wrapper.scene = {"robot": SimpleNamespace(
        data=data, write_root_state_to_sim=write_root, write_joint_state_to_sim=write_joints)}
    wrapper.obs = {"policy": torch.zeros(2, 4)}
    wrapper.termination_states = {"stuck_same_pos_count": torch.zeros(2, dtype=torch.int32), "history": [[], []]}

    def compute():
        wrapper.termination_states["stuck_same_pos_count"] += 1
        for rows in wrapper.termination_states["history"]:
            rows.append(1)
        return torch.zeros(2, dtype=torch.bool)

    def advance(action):
        data.root_state_w[:, :3] += 0.1
        data.joint_pos += 1
        data.joint_vel += 1
        env.positions[:] = data.root_state_w[:, :3]
        return {"policy": wrapper.obs["policy"] + 1}, torch.zeros(2), torch.zeros(2, dtype=torch.bool), {}

    wrapper.termination_manager = SimpleNamespace(compute=compute)
    wrapper._step_low_level_env = advance
    return data


def test_held_robot_stands_still_while_the_other_moves():
    wrapper, env, _ = make_wrapper()
    data = add_robot(wrapper, env)
    wrapper._step_episode_views(torch.ones(2, 3))
    before = wrapper._env_state(0)
    measures = wrapper.episode_views[0].measure_manager.get_measurements()
    for _ in range(3):
        wrapper.hold_envs({0})
        _, _, done, info = wrapper._step_episode_views(torch.ones(2, 3))
    assert not done
    after = wrapper._env_state(0)
    for key in ("root_state", "joint_pos", "joint_vel", "policy_obs"):
        assert torch.equal(before[key], after[key]), key
    assert before["termination"] == after["termination"]
    assert info["per_env"][0]["measurements"] == measures
    assert [view.env_step for view in wrapper.episode_views] == [1, 4]
    assert data.joint_pos[1, 0] == 4 and wrapper.termination_states["history"][1] == [1] * 4

    wrapper.hold_envs(set())  # released: it goes on from where it was
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.episode_views[0].env_step == 2 and data.joint_pos[0, 0] == 2


def test_termination_of_a_held_episode_waits_until_it_moves():
    wrapper, env, _ = make_wrapper()
    add_robot(wrapper, env)
    wrapper.termination_manager = SimpleNamespace(
        compute=lambda: torch.tensor([True, False]), get_active_iterable_terms=lambda _: [("time_out", [1.0])])
    wrapper.hold_envs({0})
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.episode_views[0].active
    wrapper.hold_envs(set())
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.episode_views[0].termination_reason == "time_out" and wrapper.episode_views[1].active


def test_settling_robot_keeps_the_simulator_stepping_and_reports_a_fall():
    wrapper, env, actions = make_wrapper()
    data = add_robot(wrapper, env)
    for view in wrapper.episode_views:
        view.finish("stop_called")
    wrapper.warming_envs = {1: 2}
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.warming_envs == {1: 1} and data.joint_pos[1, 0] == 1
    assert not wrapper.initialization_failed.any()
    data.root_state_w[1, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # on its back
    wrapper._step_episode_views(torch.ones(2, 3))
    assert wrapper.initialization_failed.tolist() == [False, True]


def extract_function(filename, function_name, namespace):
    module = ast.parse(Path(filename).read_text())
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == function_name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"), namespace)
    return namespace[function_name]


def test_joint_reset_writes_positions_velocities_and_targets():
    calls = {}
    robot = SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.arange(6).reshape(2, 3)))
    robot.write_joint_state_to_sim = lambda pos, vel, **kw: calls.update(state=(pos, vel, kw))
    robot.set_joint_position_target = lambda pos, **kw: calls.update(position=(pos, kw))
    robot.set_joint_velocity_target = lambda vel, **kw: calls.update(velocity=(vel, kw))
    robot.write_data_to_sim = lambda: calls.update(flushed=True)
    reset = extract_function("navverse/vln_env_wrapper.py", "reset_robot_joints", {"torch": torch})
    indices = torch.tensor([1])
    reset(robot, env_ids=indices)
    assert torch.equal(calls["state"][0], torch.tensor([[3, 4, 5]]))
    assert torch.count_nonzero(calls["state"][1]) == 0
    assert torch.equal(calls["position"][0], calls["state"][0])
    assert torch.count_nonzero(calls["velocity"][0]) == 0
    assert calls["state"][2]["env_ids"] is indices
    assert calls["flushed"]


def test_timeout_uses_each_episode_clock():
    timeout = extract_function("navverse/termination_cfg.py", "time_out", {
        "torch": torch, "DEFAULT_EPISODE_TIMEOUT_S": 300.0,
    })
    env = SimpleNamespace(num_envs=3, device="cpu", episode_views=[
        SimpleNamespace(env_index=0, env_step=20, step_dt=0.05),
        SimpleNamespace(env_index=1, env_step=6000, step_dt=0.05),
    ])
    assert timeout(env).tolist() == [False, True, False]


def test_streamed_batches_stop_at_explicit_end():
    args = SimpleNamespace(batch_file=None)
    reader = extract_function("scripts/replay_reference_batch.py", "read_batches", {
        "json": json, "sys": SimpleNamespace(stdin=io.StringIO('{"batch_id":"a"}\nnull\n')),
    })
    assert list(reader(args)) == [{"batch_id": "a"}]


def test_dynamic_workers_claim_each_batch_once():
    spec = importlib.util.spec_from_file_location("reference_workers", "scripts/run_reference_replay_workers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    episodes = []
    for scene in range(8):
        for index in range(6):
            item = episode(index)
            item["scene_id"] = f"scene{scene}"
            episodes.append(item)
    batches = module.build_batches(episodes, 4)
    assert len(batches) == 16
    assert all(len({scene_key(ep) for ep in batch["episodes"]}) == 1 for batch in batches)
    tasks = Queue()
    for batch in batches:
        tasks.put(batch)
    with ThreadPoolExecutor(max_workers=8) as pool:
        claimed = list(pool.map(lambda _: module.take_batch(tasks), range(20)))
    ids = [batch["batch_id"] for batch in claimed if batch is not None]
    assert len(ids) == len(set(ids)) == 16
    assert tasks.empty()
