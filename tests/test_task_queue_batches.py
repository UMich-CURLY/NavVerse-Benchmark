import json
from types import SimpleNamespace

import pytest

from baselines.utils.mp_utils import TaskQueue


class LocalManager:
    def dict(self):
        return {}

    def list(self):
        return []

    def Value(self, _, value):
        return SimpleNamespace(value=value)


def make_queue(tmp_path, completed=()):
    result_dir = tmp_path / "run"
    result_dir.mkdir()
    (result_dir / "result.json").write_text(
        json.dumps([{"episode_label": label} for label in completed])
    )
    queue = TaskQueue(SimpleNamespace(dump_location=tmp_path, exp_name="run"), LocalManager())
    queue.add_tasks(
        {"scene_id": scene, "episode_label": f"{scene}_{index}"}
        for scene, count in (("A", 3), ("B", 2))
        for index in range(count)
    )
    return queue


def test_batch_claims_stay_in_one_scene_and_recover(tmp_path):
    queue = make_queue(tmp_path)
    first = queue.reserve_tasks(0, 2)
    second = queue.reserve_tasks(1, 3)
    assert [task["episode_label"] for task in first] == ["A_0", "A_1"]
    assert [task["episode_label"] for task in second] == ["B_0", "B_1"]
    assert queue.get_tasks(0, 3) == first
    assert len(queue) == 5
    assert not queue.requeue_task(first[1])
    assert not queue.complete_task(0, "B_0")
    assert queue.complete_task(0, "A_0")
    assert len(queue) == 4

    released = queue.release_tasks(0)
    assert released == [first[1]]
    assert queue.requeue_task(released[0])
    assert [task["episode_label"] for task in queue.reserve_tasks(0, 2, "A")] == ["A_1", "A_2"]
    assert queue.complete_task(0, "A_2")
    assert queue.complete_task(0, "A_1")
    assert queue.complete_task(1, "B_0")
    assert queue.complete_task(1, "B_1")
    assert queue.empty()
    assert set(queue.result_labels) == {"A_0", "A_1", "A_2", "B_0", "B_1"}


def test_batches_of_other_workers_are_no_work_for_an_idle_one(tmp_path):
    queue = make_queue(tmp_path)
    queue.get_tasks(0, 3)
    assert queue.has_work_for(1)  # scene B is still queued
    queue.get_tasks(1, 2)
    assert queue.has_work_for(1)  # its own batch
    queue.complete_task(1, "B_0")
    queue.complete_task(1, "B_1")
    assert not queue.has_work_for(1)
    assert not queue.empty()  # worker 0 is still running scene A
    queue.requeue_task(queue.release_tasks(0)[0])
    assert queue.has_work_for(1)


def test_batch_conversion_and_single_task_interface(tmp_path):
    queue = make_queue(tmp_path, completed=("A_0",))
    assert queue.reserve_task(0)["episode_label"] == "A_1"
    assert [task["episode_label"] for task in queue.reserve_tasks(0, 2)] == ["A_1", "A_2"]
    with pytest.raises(RuntimeError, match="batch reservation"):
        queue.get_task(0)
    with pytest.raises(RuntimeError, match="batch reservation"):
        queue.assign_task(0, {"scene_id": "B", "episode_label": "B_0"})
    assert queue.release_task(0, "A_1")
    assert [task["episode_label"] for task in queue.get_tasks(0, 2)] == ["A_2"]
    assert queue.complete_task(0, "A_2")
    assert queue.reserve_task(1)["episode_label"] == "B_0"
    assert queue.get_task(1)["episode_label"] == "B_0"


def test_restart_gets_back_the_task_a_single_worker_was_running(tmp_path):
    queue = make_queue(tmp_path)
    queue.assign_task(0, queue.reserve_task(0))  # what the manager does before it starts a worker
    assert queue.get_task(0)["episode_label"] == "A_0"
    released = queue.release_tasks(0)  # the simulator died while the worker was running the episode
    assert [task["episode_label"] for task in released] == ["A_0"]
    assert queue.requeue_task(released[0])
    assert queue.get_task(0)["episode_label"] == "A_0"
    assert queue.complete_task(0, "A_0")
    assert queue.get_task(0, "A")["episode_label"] == "A_1"  # later tasks are held in the same way
    assert [task["episode_label"] for task in queue.release_tasks(0)] == ["A_1"]


def test_single_workers_run_every_task_once(tmp_path):
    queue = make_queue(tmp_path)
    done, scenes = [], {0: None, 1: None}
    while queue.has_work_for(0) or queue.has_work_for(1):
        for worker in scenes:
            task = queue.get_task(worker, scenes[worker])
            if task is None:
                continue
            scenes[worker] = task["scene_id"]
            done.append(task["episode_label"])
            assert queue.complete_task(worker, task["episode_label"])
            assert not queue.requeue_task(task)  # finished: a late restart does not run it again
    assert sorted(done) == ["A_0", "A_1", "A_2", "B_0", "B_1"]
    assert queue.empty()


def test_batch_rejects_invalid_size(tmp_path):
    queue = make_queue(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        queue.reserve_tasks(0, 0)
