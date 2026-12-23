"""Several same-scene episodes in one simulator process, one robot each, on the original stepping path.

Two ways to wait for the agents:

- lockstep (default): the simulator steps only when every running episode has an action. For agents that
  answer all environments from one shared policy session.
- independent: an episode whose agent is still thinking is held, the others keep moving, and a finished
  environment can take the scene's next episode at once. For every other agent.
"""

from copy import copy
from threading import Lock
import time

import torch

from navverse.vector_reference import EpisodeEnvView, scene_key


class BatchedEvaluation:
    def __init__(self, sim):
        self.sim = sim
        self.controllers = []
        self.labels = []
        self.pending_labels = None
        self.ready = False
        self.lock = Lock()
        self.independent = False
        self.pending_slots = {}  # environment index -> label of the episode to start there
        self.loading_slots = set()

    def request(self, labels, independent=False):
        if not labels or len(labels) > self.sim.args.num_envs or len(set(labels)) != len(labels):
            raise ValueError("Evaluation batch needs distinct episodes within the configured environment count")
        episodes = [self.sim.episode_list[self.sim.episode_label_list.index(label)] for label in labels]
        if any(scene_key(episode) != scene_key(episodes[0]) for episode in episodes):
            raise ValueError("Evaluation environments must share scene settings")
        if self.sim.robot_name != "spot" or self.sim.env.terrain_eval.terrain is not None:
            raise ValueError("Batched evaluation supports ordinary Spot navigation")
        with self.lock:
            self.pending_labels = list(labels)
            self.pending_slots.clear()
            self.independent = independent
            self.ready = False

    def request_slot(self, index, label):
        """Start another episode of the loaded scene in an environment whose episode has ended."""
        episode = self.sim.episode_list[self.sim.episode_label_list.index(label)]
        if not self.independent:
            raise RuntimeError("Only independent environments can be refilled")
        if self.controller(index).env.active:
            raise RuntimeError(f"Environment {index} is still running {self.labels[index]}")
        if scene_key(episode) != scene_key(self.controllers[index].env.episode):
            raise ValueError(f"{label} does not belong to the loaded scene")
        with self.lock:
            self.loading_slots.add(index)
            self.pending_slots[index] = label

    def status(self):
        sim = self.sim
        return {
            "success": True,
            "ready": self.ready,
            "episode_labels": self.labels,
            "loading_slots": sorted(self.loading_slots),
            "protocol": {
                "control_dt": float(sim.manager_env.step_dt),
                "timeout_s": float(sim.env.termination_manager.get_term_cfg("time_out").params["max_time"]),
                "num_envs": sim.env.num_envs,
                "collision_filter_enabled": bool(sim.env.scene.cfg.filter_collisions),
                "runner": "EvaluationWorker",
                "stepping": "VLNSim.step/VLNEnvWrapper.step",
                "waiting": "independent" if self.independent else "lockstep",
            },
        }

    def controller(self, index):
        if not self.ready:
            raise RuntimeError("Evaluation batch is loading")
        if not 0 <= index < len(self.controllers):
            raise IndexError(f"No active evaluation environment {index}")
        if index in self.loading_slots:
            raise RuntimeError(f"Evaluation environment {index} is loading")
        return self.controllers[index]

    def _new_controller(self, view):
        sim = self.sim
        controller = copy(sim)
        controller.args = copy(sim.args)
        controller._init_control_state(controller.args)
        controller.callbacks = {}
        controller.evaluation_batch = None
        controller.evaluation_batch_owner = self
        controller.evaluation_env_index = view.env_index
        controller.env = view
        controller.robot_index = view.env_index
        controller.current_episode = view.episode
        controller.next_episode = None
        controller.reset_flag = False
        controller.sim_state = "running" if view.active else "terminated"
        controller.waiting_for_first_action = bool(sim.args.on_demand_render and view.active)
        controller.server_data_lock = Lock()
        controller.on_demand_render_lock = Lock()
        controller.on_demand_render_pending = False
        controller.on_demand_render_event = None
        controller.on_demand_render_error = None
        controller.terminal_timing = None
        controller.visualizer = None
        controller.reset_server_cache()
        return controller

    def _reset(self, labels):
        sim = self.sim
        episodes = [sim.episode_list[sim.episode_label_list.index(label)].copy() for label in labels]
        sim.sim_state = "loading"
        sim.reset(episodes[0])
        sim.env.episode_views = None
        padded = episodes + [episodes[0]] * (sim.env.num_envs - len(episodes))
        obs, _ = sim.env.reset(episodes[0], sim.warmup_steps, episodes=padded)
        if not sim.env.scene.cfg.filter_collisions:
            raise RuntimeError("Independent evaluation requires robot collision filtering")
        import isaacsim.core.utils.prims as prim_utils

        for index in range(sim.env.num_envs):
            robot_prim = sim.env.scene.stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
            if not robot_prim.IsValid():
                raise RuntimeError(f"Missing robot visual prim for env {index}")
            prim_utils.set_prim_visibility(robot_prim, False)
        views = [EpisodeEnvView(sim.env, episode, index) for index, episode in enumerate(episodes)]
        sim.env.episode_views = views
        sim.env._finish_requested_views()
        sim.current_episode = episodes[0]
        sim.next_episode = None
        sim.reset_flag = False
        sim.reset_telemetry_baseline()
        self.controllers = [self._new_controller(view) for view in views]
        with sim.sim_step_lock:
            for controller in self.controllers:
                controller.update_on_demand_sensor_data()
                if sim.env.scene_render_warmup_required:
                    controller.update_on_demand_sensor_data()
                controller.update_obs(obs, sim.env._episode_view_info(controller.env))
                if not controller.env.active:
                    controller.terminal_timing = controller._state_timing_payload()
            sim.env.scene_render_warmup_required = False
        self.labels = labels
        self.loading_slots.clear()
        sim.sim_state = "running" if any(view.active for view in views) else "terminated"
        self.ready = True
        print(f"[SIM] EvaluationWorker batch ready: {labels}; protocol={self.status()['protocol']}", flush=True)

    def _start_pending_slots(self):
        with self.lock:
            pending, self.pending_slots = self.pending_slots, {}
        sim = self.sim
        for index, label in pending.items():
            print(f"[SIM] Environment {index} starts {label}", flush=True)
            self.labels[index] = label
            episode = sim.episode_list[sim.episode_label_list.index(label)].copy()
            sim.env.start_env_episode(index, episode, sim.warmup_steps)

    def _finish_warmups(self):
        sim = self.sim
        for index in [index for index, left in sim.env.warming_envs.items() if left <= 0]:
            del sim.env.warming_envs[index]
            label = self.labels[index]
            episode = sim.episode_list[sim.episode_label_list.index(label)].copy()
            view = EpisodeEnvView(sim.env, episode, index)
            sim.env.episode_views[index] = view
            sim.env._finish_requested_view(view)
            controller = self._new_controller(view)
            controller.telemetry_start_wall_time = time.time()
            with sim.sim_step_lock:
                controller.update_on_demand_sensor_data()
                controller.update_obs(sim.obs, sim.env._episode_view_info(view))
            if not view.active:
                controller.terminal_timing = controller._state_timing_payload()
            self.controllers[index] = controller
            self.loading_slots.discard(index)

    def prepare_sensor_render(self, env_index):
        import isaacsim.core.utils.prims as prim_utils

        for index in range(self.sim.env.num_envs):
            robot_prim = self.sim.env.scene.stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
            prim_utils.set_prim_visibility(robot_prim, index == env_index)

    def store_step_result(self, obs, reward, done, info):
        sim = self.sim
        sim.obs, sim.reward, sim.done, sim.info = obs, reward, done, info
        for controller, env_info in zip(self.controllers, info["per_env"]):
            if controller.sim_state == "terminated":
                continue
            if controller.robot_index in sim.env.held_envs and "terminations" not in env_info:
                continue  # nothing about it has changed
            with controller.server_data_lock:
                controller.update_obs(obs, env_info)
                if "terminations" in env_info:
                    controller.sim_state = "terminated"
                    controller.waiting_for_first_action = False
                    controller.terminal_timing = controller._state_timing_payload()
        sim.sim_state = "terminated" if done else "running"

    def step(self):
        with self.lock:
            labels, self.pending_labels = self.pending_labels, None
        if labels is not None:
            with torch.inference_mode():
                self._reset(labels)
            return
        if not self.ready:
            time.sleep(.01)
            return
        sim = self.sim
        started = time.perf_counter()
        with torch.inference_mode():
            sim._run_pre_step_callbacks()
            self._start_pending_slots()
            for controller in self.controllers:
                controller.service_on_demand_render_request()
            active = [controller for controller in self.controllers if controller.env.active]
            moving = [controller for controller in active if not controller.waiting_for_first_action]
            warming = sim.env.warming_envs if self.independent else {}
            if not active and not warming:
                time.sleep(.01)
                return
            if not warming and (not moving or (len(moving) < len(active) and not self.independent)):
                time.sleep(.005)
                return
            sim.commands.zero_()
            for controller in moving:
                controller._update_step_command()
                index = controller.robot_index
                sim.commands[index] = controller.commands[index]
            if self.independent:
                free = {controller.robot_index for controller in moving} | set(warming)
                sim.env.hold_envs(set(range(sim.env.num_envs)) - free)
            sim._advance_env_step()
            if warming:
                self._finish_warmups()
            sim._finish_step(started)
