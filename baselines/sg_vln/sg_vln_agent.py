import torch
import time
import ctypes
from base.base_agent import BaseAgent
from sg_vln.sg_vln_mapping import MappingModule
import multiprocessing as mp
from sg_vln.sg_vln_planning import ObjectNav_Agent
from queue import Empty, Full
import numpy as np
import cv2
from utils.logging import setup_tee
import signal


def _set_pdeathsig():
    """Kernel-kill this child if its parent dies (Linux PR_SET_PDEATHSIG=1).

    When Ray kills an AgentWorker actor (e.g. due to memory pressure), the
    'spawn'-context mapping/agent subprocesses get reparented to init and
    keep all their resident memory forever, accelerating the OOM death
    spiral. Binding their lifetime to the Ray actor prevents that.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass


def get_last_data(queue, break_condition=None):
    data = None
    try:
        while True:
            data = queue.get_nowait()
            if break_condition is not None and break_condition(data):
                break
    except Empty:
        pass
    return data

def wait_for_data(queue, timeout=1.0):
    start_time = time.time()
    success = False
    while not success and time.time() - start_time < timeout:
        try:
            data = queue.get_nowait()
            success = True
            while True:
                data = queue.get_nowait()
        except Empty:
            time.sleep(0.01)
    if success:
        return data
    else:
        return None

def update_shared_data(shared_data, obj):
    """ Update shared data with new data from obj.
    """
    for key in shared_data.keys():
        if hasattr(obj, key):
            data = getattr(obj, key)
        elif isinstance(obj, dict) and key in obj:
            data = obj[key]
        else:
            continue
        shared_value = shared_data[key]
        try:
            if isinstance(shared_value, torch.Tensor) and isinstance(data, torch.Tensor):
                shared_value.copy_(data)
            elif isinstance(shared_value, torch.Tensor) and isinstance(data, np.ndarray):
                safe_array = np.ascontiguousarray(data)
                shared_value.copy_(torch.tensor(safe_array, device=shared_value.device))
            elif isinstance(shared_value, torch.Tensor) and isinstance(data, list):
                shared_value.copy_(torch.tensor(data, device=shared_value.device))
            elif isinstance(shared_value, mp.sharedctypes.Synchronized):
                if isinstance(data, (int, np.integer)):
                    shared_value.value = int(data)
                else:
                    shared_value.value = float(data)
            elif isinstance(shared_value, mp.sharedctypes.SynchronizedArray):
                if isinstance(data[0], (int, np.integer)):
                    shared_value[:] = [int(i) for i in data]
                else:
                    shared_value[:] = [float(i) for i in data]
            elif isinstance(shared_value, mp.managers.DictProxy):
                shared_value[key] = data
            else:
                raise ValueError(f"Unsupported data type: {type(data)} for key: {key} (expected: {type(shared_value)})")
        except Exception as e:
            print(f"Error updating shared data {key}={data}: {e}")
            raise e
def extract_shared_data(shared_data):
    """ Convert torch tensors to numpy arrays and mp.Values to Python primitives.
    """
    extracted_data = {}
    for key in shared_data.keys():
        shared_value = shared_data[key]
        if isinstance(shared_value, torch.Tensor):
            extracted_data[key] = shared_value.cpu().numpy()
        elif isinstance(shared_value, mp.sharedctypes.Synchronized):
            extracted_data[key] = shared_value.value
        elif isinstance(shared_value, mp.sharedctypes.SynchronizedArray):
            extracted_data[key] = list(shared_value)
        elif isinstance(shared_value, mp.managers.DictProxy):
            extracted_data[key] = shared_value[key]
        else:
            extracted_data[key] = shared_value
        # print(f"Extracted data: {key}")
    return extracted_data

def mapping_process_func(args, obs_queue, shared_data, reset_flag, stop_flag, log_queue):
    _set_pdeathsig()
    print(f"[Mapping {args.process_label}] Mapping process started")
    setup_tee(args.log_file)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    mapping_module = MappingModule(args, log_queue)
    empty_count = 0
    
    while not stop_flag.is_set():
        time_start = time.time()
        obs = wait_for_data(obs_queue)
        if obs is None:
            empty_count += 1
            if empty_count % 200 == 0:
                print(f"[Mapping {args.process_label}] No obs received for {empty_count} polls")
            continue
        empty_count = 0
        if reset_flag.is_set():
            mapping_module.reset()
            reset_flag.clear()
            
        try:
            body_rotation = obs['rotation']
            body_position = obs['position']
            map_data = {}
            if obs.get('rgb_dict') and obs.get('depth_dict'):
                image_rgb_dict = obs['rgb_dict']
                image_aligned_dict = obs.get('aligned_rgb_dict', image_rgb_dict)
                depth_dict = obs['depth_dict']
                hfov_dict = obs.get('hfov_dict', None)
                camera_tfs = obs.get('camera_tfs', {})
                primary_camera = obs.get('primary_camera', None)
                mapping_cameras = obs.get('mapping_cameras', None)
                robot_height = obs.get('robot_height', args.ROBOT_HEIGHT)
                if robot_height is None:
                    robot_height = args.ROBOT_HEIGHT
                map_data = mapping_module.update_all_maps(
                    depth_dict,
                    image_rgb_dict,
                    image_aligned_dict,
                    body_rotation,
                    body_position,
                    hfov_dict,
                    camera_tfs,
                    robot_height,
                    primary_camera=primary_camera,
                    mapping_cameras=mapping_cameras,
                )
            else:
                # obs has no usable rgb/depth (e.g. some scenes never deliver
                # rgb_dict on early frames). Without advancing mapping_step
                # here, agent_process_func -- gated on mapping_step > 0 --
                # would dead-lock waiting forever for maps that never arrive.
                mapping_module.mapping_step += 1
            update_shared_data(shared_data, map_data)
            if mapping_module.mapping_step % 30 == 0:
                print(f"Mapping fps: {30 / (time.time() - time_start)}, mapping_step: {mapping_module.mapping_step}")
                time_start = time.time()
            shared_data['mapping_step'].value = mapping_module.mapping_step
        except Exception as e:
            # A single bad frame must not kill this subprocess: if it dies,
            # SGImagineNavAgent.act() has no mapping_step updates, every
            # subsequent episode for this worker reports
            # "mapping_step stalled at -1" indefinitely, and the eval is bricked
            # until per-episode timeout drains the remaining queue.
            import traceback
            print(f"[Mapping {args.process_label}] Error processing obs: {e}")
            traceback.print_exc()

def agent_process_func(args, obs_queue, action_queue, shared_data, reset_flag, stop_flag, step_data_queue, log_queue):
    _set_pdeathsig()
    setup_tee(args.log_file)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    agent_module = ObjectNav_Agent(args, step_data_queue, log_queue)
    empty_count = 0
    while not stop_flag.is_set():
        time_start = time.time()
        obs = wait_for_data(obs_queue)
        if obs is None:
            empty_count += 1
            if empty_count % 200 == 0:
                print(f"[agent_{args.process_label}] No obs received for {empty_count} polls")
            continue
        empty_count = 0
        obs.update(extract_shared_data(shared_data))
        # wait for the first map result
        if obs['mapping_step'] <= 0:
            print(f"[agent_{args.process_label}] waiting for mapping to initialize...")
            time.sleep(0.1)
            continue
        if reset_flag.is_set():
            agent_module.reset()
            reset_flag.clear()
        try:
            action = agent_module.act(obs)
        except Exception as e:
            print(f"[agent_{args.process_label}] Error in act: {e}")
            import traceback
            traceback.print_exc()
            action = None
        if action is None:
            print(f"[Agent] No action produced")
            continue
        try:
            action_queue.put(action, block=True, timeout=0.1)
        except Full:
            print(f"[agent_{args.process_label}] action_queue full, dropping action")
        new_data = {
            'agent_step': agent_module.l_step,
        }
        if len(agent_module.vis_frames) > 0:
            if agent_module.vis_frames[-1].shape == shared_data['vis_frames'].shape:
                new_data['vis_frames'] = agent_module.vis_frames[-1]
            else:
                print(f"[agent_{args.process_label}] Vis frames shape mismatch, skipping update. Expected: {shared_data['vis_frames'].shape}, actual: {agent_module.vis_frames[-1].shape}")
        update_shared_data(shared_data, new_data)
        if agent_module.l_step % 10 == 0:
            print(f"[agent_{args.process_label}] fps: {10 / (time.time() - time_start)}")
            time_start = time.time()

class SGImagineNavAgent(BaseAgent):
    def __init__(self, args, stop_flag, step_data_queue, log_queue):
        super().__init__(args)
        # Use the existing multiprocessing context to avoid mixing fork/spawn.
        self.mp_ctx = mp.get_context('spawn')

        self.stop_flag = stop_flag
        self.step_data_queue = step_data_queue
        self.log_queue = log_queue
        self.mapping_obs_queue = self.mp_ctx.Queue()
        self.agent_obs_queue = self.mp_ctx.Queue()
        self.action_queue = self.mp_ctx.Queue()
        self.mapping_reset_flag = self.mp_ctx.Event()
        self.agent_reset_flag = self.mp_ctx.Event()
        self.manager = self.mp_ctx.Manager()
        self.args = args
        self.initialized = False
        self.shared_device = torch.device("cpu")
        self.shared_data = None
        self._last_mapping_step_time = time.time()
        self._last_status_log_time = 0.0
        self._value_defaults = {
            'agent_step': -1,
            'upstair_flag': 0,
            'downstair_flag': 0,
            'found_goal': 0,
            'mapping_step': -1,
            'all_points_len': 0,
            'current_frame_points_len': 0,
            'camera': {'camera': None}
        }

    def shutdown(self):
        for process in [self.mapping_process, self.agent_process]:
            if process.is_alive():
                process.terminate()
                process.join()
        print("Mapping and agent processes terminated")
        for q in [self.mapping_obs_queue, self.agent_obs_queue, self.action_queue]:
            get_last_data(q)
            q.close()
            q.join_thread()
        print("Queues cleared")
        self.manager.shutdown()
        print("Manager shutdown")

    def _create_shared_data(self):
        map_size_px = int(self.args.map_size/self.args.map_resolution)
        shared_data = {
            'agent_step': self.mp_ctx.Value('i', self._value_defaults['agent_step']),
            'vis_frames': torch.zeros(1080, 1920, 3, device=self.shared_device),
            'mapping_step': self.mp_ctx.Value('i', self._value_defaults['mapping_step']),
            'mapping_vis_frames': torch.zeros(1080, 1920, 3, device=self.shared_device),
            'camera': self.manager.dict(self._value_defaults['camera']),
            'camera_pose': torch.zeros(4, 4, device=self.shared_device),
            'body_pose': torch.zeros(4, 4, device=self.shared_device),
            'explored_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'obstacle_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'visited_vis': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'goal_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'previous_goal_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'similarity_obj_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'similarity_img_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'distance_to_goal_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'height_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'gradient_map': torch.zeros(map_size_px, map_size_px, device=self.shared_device),
            'bev_rgb_map': torch.zeros(map_size_px, map_size_px, 3, device=self.shared_device),
            'all_points': torch.zeros(int(1e6), 3, device=self.shared_device),
            'all_points_colors': torch.zeros(int(1e6), 3, device=self.shared_device),
            'all_points_len': self.mp_ctx.Value('i', self._value_defaults['all_points_len']),
            'current_frame_points': torch.zeros(int(3e5), 3, device=self.shared_device),
            'current_frame_points_len': self.mp_ctx.Value('i', self._value_defaults['current_frame_points_len']),
            'current_map_pose': self.mp_ctx.Array('i', 2),
            'map_size': self.mp_ctx.Value('d', self.args.map_size),
            'map_resolution': self.mp_ctx.Value('d', self.args.map_resolution),
            'map_origin': self.mp_ctx.Array('d', 2),
        }
        for key, value in shared_data.items():
            if isinstance(value, torch.Tensor):
                value.share_memory_()
        return shared_data

    def _reset_shared_data(self):
        if self.shared_data is None:
            self.shared_data = self._create_shared_data()
            return
        start_time = time.time()
        for key, shared_value in self.shared_data.items():
            if isinstance(shared_value, torch.Tensor):
                shared_value.zero_()
            elif isinstance(shared_value, mp.sharedctypes.Synchronized):
                shared_value.value = self._value_defaults.get(key, 0)
            elif isinstance(shared_value, mp.sharedctypes.SynchronizedArray):
                for idx in range(len(shared_value)):
                    shared_value[idx] = 0
            elif isinstance(shared_value, mp.managers.DictProxy):
                shared_value.clear()
                shared_value.update(self._value_defaults.get(key, {}))
            if time.time() - start_time>0.1:
                print(f"Reset shared data {key} time: {time.time() - start_time}")
            start_time = time.time()

    def reset(self):
        print("SGImagineNavAgent reset")
        args = self.args
        # init or reset shared data
        self._reset_shared_data()
        # init states
        self.l_step = 0
        self.action = None
        # Cap per-episode frame buffers so a stuck/long episode can't OOM
        # the host. 1080x1920x3 uint8 = ~6.2 MB per frame; 600 frames = ~3.7 GB
        # per kind per worker.
        from collections import deque
        self.vis_frames = {
            'mapping': deque(maxlen=600),
            'agent': deque(maxlen=600),
        }
        if args.backend != "tiamat" or not self.initialized:
            # we can keep the map in tiamat
            self.last_mapping_step = -1
            _ = get_last_data(self.mapping_obs_queue)
            self.mapping_reset_flag.set()
        self.last_agent_step = -1
        self.obs_index = 0
        # clear all queues
        _ = get_last_data(self.agent_obs_queue)
        _ = get_last_data(self.action_queue)
        # set flags
        self.agent_reset_flag.set()
        # start processes if not initialized

        if not self.initialized:
            self.initialized = True
            self.mapping_process = self.mp_ctx.Process(target=mapping_process_func, args=(args, self.mapping_obs_queue, self.shared_data, self.mapping_reset_flag, self.stop_flag, self.log_queue))
            self.agent_process = self.mp_ctx.Process(target=agent_process_func, args=(args, self.agent_obs_queue, self.action_queue, self.shared_data, self.agent_reset_flag, self.stop_flag, self.step_data_queue, self.log_queue))
            self.mapping_process.start()
            print("Mapping process started")
            self.agent_process.start()
            print("agent_process started")
        else:
            # Safety net: if either child died (e.g. unexpected exception broke
            # past the per-frame try/except), respawn so the next episode is
            # not silently bricked on "mapping_step stalled at -1".
            if not self.mapping_process.is_alive():
                exitcode = self.mapping_process.exitcode
                print(f"[agent_{args.process_label}] mapping_process is dead (exitcode={exitcode}); respawning")
                self.mapping_process = self.mp_ctx.Process(target=mapping_process_func, args=(args, self.mapping_obs_queue, self.shared_data, self.mapping_reset_flag, self.stop_flag, self.log_queue))
                self.mapping_process.start()
                self.mapping_reset_flag.set()
            if not self.agent_process.is_alive():
                exitcode = self.agent_process.exitcode
                print(f"[agent_{args.process_label}] agent_process is dead (exitcode={exitcode}); respawning")
                self.agent_process = self.mp_ctx.Process(target=agent_process_func, args=(args, self.agent_obs_queue, self.action_queue, self.shared_data, self.agent_reset_flag, self.stop_flag, self.step_data_queue, self.log_queue))
                self.agent_process.start()
                self.agent_reset_flag.set()

    def act(self, obs, step_data_queue=None):
        for name in ("mapping_process", "agent_process"):
            child = getattr(self, name, None)
            if child is not None and child.exitcode is not None:
                raise RuntimeError(f"SG-VLN {name} exited with code {child.exitcode}")
        if obs.get('rgb_dict') and obs.get('depth_dict'):
            aligned_rgb_dict = {}
            for cam_name, rgb in obs['rgb_dict'].items():
                depth = obs['depth_dict'].get(cam_name)
                if rgb is None or depth is None:
                    continue
                if rgb.shape[:2] != depth.shape[:2]:
                    aligned_rgb_dict[cam_name] = cv2.resize(rgb, (depth.shape[1], depth.shape[0]))
                else:
                    aligned_rgb_dict[cam_name] = rgb
            obs['aligned_rgb_dict'] = aligned_rgb_dict
            primary_camera = obs.get('primary_camera')
            if primary_camera in aligned_rgb_dict:
                obs['aligned_rgb'] = aligned_rgb_dict[primary_camera]
            else:
                obs['aligned_rgb'] = obs.get('rgb')
        else:
            rgb, depth = obs['rgb'], obs['depth']
            if rgb.shape[:2] != depth.shape[:2]:
                # print("[WARNING]: Depth and RGB images are of different sizes and not aligned! Resizing them now") # need to fix the camera extrinsic in real world experiment
                obs['aligned_rgb'] = cv2.resize(rgb, (depth.shape[1], depth.shape[0]))
            else:
                obs['aligned_rgb'] = rgb
        # put obs into queues
        try:
            _ = get_last_data(self.agent_obs_queue)
            self.agent_obs_queue.put_nowait(obs)
            _ = get_last_data(self.mapping_obs_queue)
            self.mapping_obs_queue.put_nowait(obs)
        except Exception as e:
            print(f"[agent_{self.args.process_label}] Error putting obs into queues: {e}")
            import traceback
            traceback.print_exc()
        # check if new action is available
        break_condition = lambda x: x is not None and (x.get('action') in ["STOP", "RESET"])
        new_action = get_last_data(self.action_queue, break_condition=break_condition)
        if new_action is not None:
            self.action = new_action
        # check if new agent step is available
        new_agent_step = self.shared_data['agent_step'].value
        if new_agent_step != self.last_agent_step:
            self.last_agent_step = new_agent_step
            self.vis_frames['agent'].append(self.shared_data['vis_frames'].clone().detach().cpu().numpy().astype(np.uint8))
        # wait for new mapping step
        # while self.shared_data['mapping_step'].value == self.last_mapping_step:
        #     time.sleep(0.01)
        new_mapping_step = self.shared_data['mapping_step'].value
        if new_mapping_step != self.last_mapping_step:
            self.last_mapping_step = new_mapping_step
            self.l_step = new_mapping_step
            self.vis_frames['mapping'].append(self.shared_data['mapping_vis_frames'].clone().detach().cpu().numpy().astype(np.uint8))
            self._last_mapping_step_time = time.time()
        else:
            now = time.time()
            if now - self._last_mapping_step_time > 3.0 and now - self._last_status_log_time > 5.0:
                self._last_status_log_time = now
                print(f"[agent_{self.args.process_label}] mapping_step stalled at {self.last_mapping_step} for {now - self._last_mapping_step_time:.2f}s")
        return new_action
