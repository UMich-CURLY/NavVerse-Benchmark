"""Independent reference episodes sharing one scene and one batched physics step."""

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from navverse.measures import add_measurement
from navverse.frozen_config import encode


def scene_key(episode):
    return tuple(episode.get(key) for key in (
        "scene_id", "path", "scene_scale", "align_ground", "collider", "config",
    ))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=_json_value) + "\n")
    temporary.replace(path)


def _json_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class EpisodeEnvView:
    def __init__(self, env, episode, env_index):
        self.env = env
        self.episode = episode
        self.env_index = env_index
        self.env_step = 0
        self.num_envs = 1
        self.active = True
        self.terminal_pose = None
        self.termination_reason = None
        self.measure_manager = add_measurement(self, episode, env.measure_names)
        self.measure_manager.reset_measures()

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def is_stop_called(self):
        return self.env.is_stop_called[self.env_index:self.env_index + 1]

    def get_body_pose(self):
        if self.terminal_pose is not None:
            return self.terminal_pose
        return self.env.get_body_pose(self.env_index)

    def get_cam_pose(self):
        return self.env.get_cam_pose(self.env_index)

    def finish(self, reason):
        self.terminal_pose = tuple(value.copy() for value in self.get_body_pose())
        self.termination_reason = reason
        self.active = False

    def get_velocity_command(self):
        return self.env.get_velocity_command(self.env_index)

    def refresh_stop_measures(self):
        for name in ("success", "soft_success"):
            if name in self.measure_manager.measures:
                self.measure_manager.measures[name].update_metric()
        for name in ("spl",):
            if name in self.measure_manager.measures:
                self.measure_manager.measures[name].update_metric(update_path=False)


class VectorReferenceReplay:
    def __init__(self, sim, output_dir, warmup_steps=30, video_stride=4):
        if sim.robot_name != "spot":
            raise ValueError("Vector reference replay currently supports Spot")
        self.sim = sim
        self.env = sim.env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.warmup_steps = warmup_steps
        self.video_stride = video_stride

    def _new_controller(self, view):
        controller = copy.copy(self.sim)
        controller.args = copy.copy(self.sim.args)
        controller._init_control_state(controller.args)
        controller.callbacks = {}
        controller._active_astar_config = None
        controller.env = view
        controller.robot_index = view.env_index
        controller.current_episode = view.episode
        return controller

    def _controller(self, view):
        controller = self._new_controller(view)
        controller.prepare_reference_path(view.episode)
        return controller

    def _capture(self, view, controller, command, rows):
        robot = self.env.scene["robot"]
        i = view.env_index
        rows.append({
            "sim_step": view.env_step,
            "sim_time_s": view.env_step * view.step_dt,
            "timestamp_ns": time.time_ns(),
            "root_state": robot.data.root_state_w[i].detach().cpu().numpy().copy(),
            "joint_pos": robot.data.joint_pos[i].detach().cpu().numpy().copy(),
            "joint_vel": robot.data.joint_vel[i].detach().cpu().numpy().copy(),
            "command": command.detach().cpu().numpy().copy(),
            "target_waypoint_index": controller.waypoint_follower.current_wp_idx,
            "stop_called": bool(view.is_stop_called[0]),
            "measurements": [np.nan if value is None else value
                             for value in view.measure_manager.get_measurements().values()],
        })

    def _finish(self, view, controller, reason, rows, batch_id, started_at):
        view.refresh_stop_measures()
        rows[-1]["stop_called"] = bool(view.is_stop_called[0])
        rows[-1]["measurements"] = [np.nan if value is None else value
                                   for value in view.measure_manager.get_measurements().values()]
        episode_dir = self.output_dir / view.episode.episode_label
        episode_dir.mkdir(exist_ok=True)
        arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        root = arrays["root_state"]
        arrays["body_position"] = root[:, :3]
        arrays["body_quat_xyzw"] = root[:, [4, 5, 6, 3]]
        arrays["measurement_names"] = np.asarray(list(view.measure_manager.measures))
        arrays["episode_info_json"] = json.dumps(view.episode)
        arrays["reference_path"] = view.episode["goals"][view.episode["closest_goal_idx"]]["reference_path"]
        np.savez_compressed(episode_dir / "agent_state.npz", **arrays)
        result = {
            "episode_label": view.episode.episode_label,
            "scene_id": view.episode["scene_id"],
            "episode_id": view.episode["episode_id"],
            "metrics": view.measure_manager.get_measurements(),
            "goal_scoring": view.measure_manager.get_goal_scoring_metadata(),
            "termination_reason": reason,
            "stop_called": bool(view.is_stop_called[0]),
            "steps": view.env_step,
            "camera_enabled": not self.sim.args.disable_camera,
            "batch_id": batch_id,
            "env_index": view.env_index,
            "worker_pid": os.getpid(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "started_at": started_at,
            "finished_at": time.time(),
            "trajectory_file": str(episode_dir / "agent_state.npz"),
            **self._result_metadata(view, controller),
        }
        write_json(episode_dir / "result.json", result)
        print(f"[REPLAY] {view.episode.episode_label} env={view.env_index} "
              f"reason={reason} SR={result['metrics']['success']} steps={view.env_step}", flush=True)
        return result

    def _result_metadata(self, view, controller):
        return {
            "reference_endpoint_reached": bool(controller.waypoint_follower.arrived_at_goal),
            "reference_stop_mode": self.sim.args.reference_stop_mode,
            "episode_protocol": view.episode.get("episode_protocol"),
            "source_episode_label": view.episode.get("source_episode_label"),
        }

    def _capture_videos(self, views, active, writers):
        if self.sim.args.disable_camera:
            return
        import cv2

        self.sim.update_on_demand_sensor_data(camera_names=("pov_camera",))
        images = self.env.scene["pov_camera"].data.output["rgb"].detach().cpu().numpy()
        for view, enabled in zip(views, active):
            if not enabled:
                continue
            frame = cv2.cvtColor(images[view.env_index, :, :, :3], cv2.COLOR_RGB2BGR)
            label = view.episode.episode_label
            if view.env_index not in writers:
                path = self.output_dir / label
                path.mkdir(exist_ok=True)
                writer = cv2.VideoWriter(str(path / "replay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         1.0 / (view.step_dt * self.video_stride),
                                         (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video for {label}")
                writers[view.env_index] = writer
            distance = view.measure_manager.get_measurements()["distance_to_goal"]
            text = f"{label} env={view.env_index} step={view.env_step} d={distance:.2f}m"
            cv2.putText(frame, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            writers[view.env_index].write(frame)

    def _actuator_delay_ticks(self):
        delays = {}
        for name, actuator in self.env.scene["robot"].actuators.items():
            buffer = getattr(actuator, "positions_delay_buffer", None)
            if buffer is not None:
                delays[name] = buffer.time_lags.detach().cpu().tolist()
        return delays

    def _reset_batch(self, episodes):
        if not episodes or len(episodes) > self.env.num_envs:
            raise ValueError("Invalid episode batch size")
        if any(scene_key(episode) != scene_key(episodes[0]) for episode in episodes):
            raise ValueError("A vector batch must share scene settings")
        episodes = [episode.copy() for episode in episodes]
        self.sim.current_episode = episodes[0]
        self.sim.reset(episodes[0])
        self.env.episode_views = None
        padded = episodes + [episodes[0]] * (self.env.num_envs - len(episodes))
        self.env.reset(episodes[0], self.warmup_steps, episodes=padded)
        if not self.sim.args.disable_camera and self.env.num_envs > 1:
            import isaacsim.core.utils.prims as prim_utils

            for index in range(self.env.num_envs):
                robot_prim = self.env.scene.stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
                if not robot_prim.IsValid():
                    raise RuntimeError(f"Missing robot visual prim for env {index}")
                prim_utils.set_prim_visibility(robot_prim, False)
        views = [EpisodeEnvView(self.env, episode, i) for i, episode in enumerate(episodes)]
        self.env.episode_views = views
        controllers = [self._controller(view) for view in views]
        return views, controllers

    def _start_batch(self, episodes, views, controllers, batch_id):
        rows = [[] for _ in views]
        commands = torch.zeros((self.env.num_envs, 3), device=self.env.device)
        started_at = time.time()
        batch_dir = self.output_dir / "batches"
        batch_dir.mkdir(exist_ok=True)
        write_json(batch_dir / f"{batch_id}_initialization.json", self.env.initialization_diagnostics)
        write_json(batch_dir / f"{batch_id}_start.json", {
            "labels": [episode.episode_label for episode in episodes],
            "worker_pid": os.getpid(), "started_at": started_at,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "num_envs": self.env.num_envs, "active_envs": len(views),
            "collision_filter_enabled": self.env.scene.cfg.filter_collisions,
            "camera_enabled": not self.sim.args.disable_camera,
            "physics_dt": self.env.manager_env.cfg.sim.dt,
            "control_dt": self.env.step_dt,
            "warmup_steps": self.warmup_steps,
            "config": self.sim.args.config,
            "simulation_seed": getattr(self.sim.args, "simulation_seed", None),
            "simulation_torch_deterministic": bool(
                getattr(self.sim.args, "simulation_torch_deterministic", False)
            ),
            "actuator_delay_ticks": self._actuator_delay_ticks(),
            "follower": [{key: getattr(c.waypoint_follower, key)
                          for key in c._default_waypoint_follower_config} for c in controllers],
        })
        protocol = getattr(self.sim.args, "episode_protocol", None)
        if protocol:
            if self.warmup_steps != protocol["warmup_steps"]:
                raise ValueError("Warmup does not match the frozen episode protocol")
            config_path = Path(self.sim.args.config)
            environment_path = config_path.parent / protocol["environment"]
            write_json(batch_dir / f"{batch_id}_protocol.json", {
                "version": protocol["version"],
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "environment_sha256": hashlib.sha256(environment_path.read_bytes()).hexdigest(),
                "effective_environment": encode(self.env.manager_env.cfg),
                "scene": {key: episodes[0][key] for key in
                          ("scene_id", "path", "scene_scale", "align_ground", "collider", "config")},
                "camera_near_m": self.env.scene.cfg.pov_camera.spawn.clipping_range[0],
                "camera_offset": self.env.scene.cfg.pov_camera.offset.pos,
                "execution": "physical_velocity_commands",
            })
        for view, controller, history in zip(views, controllers, rows):
            episode_dir = self.output_dir / view.episode.episode_label
            episode_dir.mkdir(exist_ok=True)
            write_json(episode_dir / "waypoint_inputs.json", {
                "episode_label": view.episode.episode_label,
                "goal_index": int(view.episode["closest_goal_idx"]),
                "planner": controller.waypoint_path_planner,
                "waypoints": controller.waypoints,
            })
            self._capture(view, controller, commands[view.env_index], history)

        return rows, commands, started_at

    def _advance_batch(self, views, controllers, active, commands, rows):
        action = self.env._command_to_env_action(commands)
        self.env.obs, _, low_level_done, _ = self.env._step_low_level_env(action)
        self.env.low_level_action = action
        self.env.env_step += 1
        for i, view in enumerate(views):
            if active[i]:
                view.env_step += 1
                view.measure_manager.update_measures()
                self._capture(view, controllers[i], commands[i], rows[i])
        terminated = self.env.termination_manager.compute()
        reasons = {}
        for i, enabled in enumerate(active):
            if not enabled:
                continue
            if low_level_done[i]:
                reasons[i] = "low_level_termination"
            elif terminated[i]:
                terms = self.env.termination_manager.get_active_iterable_terms(i)
                reasons[i] = next(name for name, value in terms if any(value))
        return reasons

    def _commands(self, views, controllers, active, commands):
        commands.zero_()
        stopped = []
        for i, controller in enumerate(controllers):
            if not active[i]:
                continue
            controller.follow_waypoints()
            if views[i].is_stop_called[0]:
                stopped.append(i)
            else:
                commands[i] = controller.commands[i]
        return stopped

    def _report_progress(self, batch_id, views, active, writers):
        if self.env.env_step % self.video_stride == 0:
            self._capture_videos(views, active, writers)
        if self.env.env_step % 200 == 0:
            print(f"[REPLAY] batch={batch_id} step={self.env.env_step} active={sum(active)}", flush=True)

    def run_batch(self, episodes, batch_id):
        views, controllers = self._reset_batch(episodes)
        rows, commands, started_at = self._start_batch(episodes, views, controllers, batch_id)
        active = [True] * len(views)
        results = []
        writers = {}

        def finish(index, reason):
            self._capture_videos(views, [j == index for j in range(len(views))], writers)
            results.append(self._finish(views[index], controllers[index], reason,
                                        rows[index], batch_id, started_at))
            active[index] = False
            if index in writers:
                writers.pop(index).release()

        try:
            for i in range(len(views)):
                if self.env.initialization_failed[i]:
                    finish(i, "initialization_failed")
            self._capture_videos(views, active, writers)
            while any(active):
                for i in self._commands(views, controllers, active, commands):
                    finish(i, "stop_called")
                if not any(active):
                    break
                reasons = self._advance_batch(views, controllers, active, commands, rows)
                for i, reason in reasons.items():
                    finish(i, reason)
                self._report_progress(batch_id, views, active, writers)
        finally:
            for writer in writers.values():
                writer.release()
        write_json(self.output_dir / "batches" / f"{batch_id}_finished.json", results)
        return results
