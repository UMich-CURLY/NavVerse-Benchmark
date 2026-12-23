"""Several episodes in one simulator: queue, sizing and the simulator's waiting rules."""

from types import SimpleNamespace

import pytest
import torch

import navverse.batched_evaluation as batched
from baselines.multi_env import agent_index, envs_per_sim, validate_envs_per_sim
from test_task_queue_batches import make_queue


def test_finished_environment_claims_the_scenes_next_episode(tmp_path):
    queue = make_queue(tmp_path)  # A: 3 episodes, B: 2
    assert len(queue.reserve_tasks(0, 2)) == 2
    queue.complete_task(0, "A_0")
    assert queue.claim_next(0, "A")["episode_label"] == "A_2"
    assert queue.claim_next(0, "A") is None
    # After a crash every unfinished episode of the worker goes back, including the one claimed later.
    assert [task["episode_label"] for task in queue.release_tasks(0)] == ["A_1", "A_2"]


def test_last_environment_can_claim_after_the_batch_was_emptied(tmp_path):
    queue = make_queue(tmp_path)
    queue.reserve_tasks(0, 1)
    queue.complete_task(0, "A_0")
    assert queue.claim_next(0, "A")["episode_label"] == "A_1"
    assert queue.complete_task(0, "A_1")


def test_envs_per_sim_defaults_to_one_and_must_be_positive():
    assert envs_per_sim(SimpleNamespace(agent="GPT")) == 1
    assert envs_per_sim(SimpleNamespace(agent="GPT", envs_per_sim=6)) == 6
    with pytest.raises(ValueError):
        envs_per_sim(SimpleNamespace(agent="GPT", envs_per_sim=0))


def test_agent_index_separates_agents_of_one_worker():
    assert agent_index(SimpleNamespace(process_label=3)) == 3
    assert agent_index(SimpleNamespace(process_label=3, agent_index=0)) == 0


def make_batch(monkeypatch, independent):
    monkeypatch.setattr(batched.time, "sleep", lambda _: None)
    steps = []
    controllers = [SimpleNamespace(
        env=SimpleNamespace(active=True), waiting_for_first_action=True,
        commands=torch.full((4, 3), float(index + 1)), robot_index=index,
        service_on_demand_render_request=lambda: None, _update_step_command=lambda: None,
    ) for index in range(3)]
    env = SimpleNamespace(num_envs=4, warming_envs={}, held=None)
    env.hold_envs = lambda indices: setattr(env, "held", set(indices))
    sim = SimpleNamespace(
        env=env, commands=torch.zeros((4, 3)), sim_state="running", _run_pre_step_callbacks=lambda: None,
        _finish_step=lambda _: None,
    )
    sim._advance_env_step = lambda: steps.append((env.held, sim.commands[:, 0].tolist()))
    batch = batched.BatchedEvaluation(sim)
    batch.controllers, batch.ready, batch.independent = controllers, True, independent
    return batch, controllers, env, steps


def test_independent_episodes_do_not_wait_for_each_other(monkeypatch):
    batch, controllers, env, steps = make_batch(monkeypatch, independent=True)
    batch.step()
    assert steps == []  # everyone is thinking
    controllers[1].waiting_for_first_action = False
    batch.step()
    assert steps == [({0, 2, 3}, [0, 2, 0, 0])]  # the empty fourth place is held as well
    controllers[0].waiting_for_first_action = False
    controllers[1].env.active = False
    batch.step()
    assert steps[-1] == ({1, 2, 3}, [1, 0, 0, 0])


def test_lockstep_waits_for_everyone(monkeypatch):
    batch, controllers, env, steps = make_batch(monkeypatch, independent=False)
    controllers[1].waiting_for_first_action = False
    batch.step()
    assert steps == []
    for controller in controllers:
        controller.waiting_for_first_action = False
    batch.step()
    assert steps == [(None, [1, 2, 3, 0])]


def test_settling_environment_steps_while_the_others_think(monkeypatch):
    batch, controllers, env, steps = make_batch(monkeypatch, independent=True)
    env.warming_envs = {1: 5}
    controllers[1].env.active = False
    batch.step()
    assert steps == [({0, 2, 3}, [0, 0, 0, 0])]


def test_refill_needs_an_ended_episode_of_the_same_scene(monkeypatch):
    batch, controllers, env, _ = make_batch(monkeypatch, independent=True)
    episodes = [{"scene_id": "A"}, {"scene_id": "A"}, {"scene_id": "B"}]
    batch.sim.episode_list, batch.sim.episode_label_list = episodes, ["A_0", "A_1", "B_0"]
    batch.labels = ["A_0"]
    controllers[0].env.episode = episodes[0]
    with pytest.raises(RuntimeError, match="still running"):
        batch.request_slot(0, "A_1")
    controllers[0].env.active = False
    with pytest.raises(ValueError, match="loaded scene"):
        batch.request_slot(0, "B_0")
    batch.request_slot(0, "A_1")
    with pytest.raises(RuntimeError, match="loading"):
        batch.controller(0)


def test_unsupported_robot_is_refused_before_anything_starts():
    several = SimpleNamespace(agent="GPT", envs_per_sim=4)
    validate_envs_per_sim(SimpleNamespace(sim_robot_name="", controlled_terrain_manifest=""), several)
    with pytest.raises(ValueError, match="Spot"):
        validate_envs_per_sim(SimpleNamespace(sim_robot_name="tidybot", controlled_terrain_manifest=""), several)
