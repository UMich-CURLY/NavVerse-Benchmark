#!/usr/bin/env python3
import math
import time
import os
import datetime
import re
from queue import Full

import torch
import open3d as o3d

from PIL import Image
import yaml
from yacs.config import CfgNode as CN

from scipy.spatial.transform import Rotation as R
import numpy as np
import cv2
import skimage.morphology

import open_clip
from baselines.multi_env import agent_index
from sg_vln.utils.astar import AStarPlanner
from sg_vln.utils.fmm_planner import FMMPlanner
from sg_vln.utils.mapping import (
    denoise_objects,
    filter_objects,
    merge_objects,
    detection_to_object_list,
)
from sg_vln.utils.model_utils import compute_clip_features
from sg_vln.utils.detection_segmentation import MapObjectList
from sg_vln.utils.detection_segmentation import Object_Detection_and_Segmentation
from sg_vln.utils.compute_similarities import (
    compute_spatial_similarities,
    compute_visual_similarities,
    aggregate_similarities,
    merge_detections_to_objects,
    color_by_clip_sim,
    cal_clip_sim
)
from sg_vln.utils.imagine_nav_planner import ImagineNavPlanner
from sg_vln.constants import color_palette, category_to_id, tiamat_classes, categories_21, categories_21_plus_stairs, detector_classes, bg_classes, detector_classes_real_world
from utils.vis import vis_result_fast, add_text, remove_image_border, render_grid, text_args
from sg_vln.utils.utils_llm import query_llm, construct_target_query
from sg_vln.utils.rl_utils import generate_prompt_image, convert_fig
from sg_vln.utils.scene_graph_utils import plot_region
from utils.camera import project_to_map, back_project_to_3d
from sg_vln.sg_vln_mapping import (
    merge_map,
    detect_frontier,
)

_SG_VLN_DIR = os.path.dirname(os.path.abspath(__file__))

# Disable torch gradient computation
torch.set_grad_enabled(False)

def strip_navverse_numeric_suffix(target):
    raw = str(target).strip()
    return re.sub(r"_(\d+)$", "", raw)

class ObjectNav_Agent():
    def __init__(self, args, step_data_queue=None, log_queue=None) -> None:
        print("Initializing ObjectNav_Agent")

        # ------------------------------------------------------------------
        ##### Initialize basic config
        # ------------------------------------------------------------------
        self.args = args
        self.step_data_queue = step_data_queue
        self.log_queue = log_queue
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

        # self.device = "cuda:{}".format(self.args.gpu_id)
        self.device = torch.device("cuda")

        self.dump_dir = f"{args.dump_location}"

        if not os.path.exists(self.dump_dir):
            os.makedirs(self.dump_dir)

        # ------------------------------------------------------------------
        ##### Initialize the perception model
        # ------------------------------------------------------------------

        # scene graph
        self.image_history = []
        # self.exp_config = get_config(config_paths=["exp_configs/"+ self.args.exp_config])
        with open(os.path.join(_SG_VLN_DIR, "exp_configs", self.args.exp_config)) as f:
            self.exp_config = yaml.safe_load(f)
        
        if self.args.backend == "real_world":
            self.classes = detector_classes_real_world
        elif self.args.backend == "isaac":
            self.classes = list(set(detector_classes+detector_classes_real_world+tiamat_classes+categories_21))
        elif self.args.backend == "tiamat":
            # self.classes = []
            self.classes = tiamat_classes
        elif self.args.backend == "habitat":
            # detection class varies depends on the dataset
            if self.args.task_config == 'objectnav_mp3d_rgbd.yaml':
                self.classes = categories_21_plus_stairs # mp3d has 21 categories
            else:
                self.classes = detector_classes 

        self.obj_det_seg = Object_Detection_and_Segmentation(self.args, self.classes, self.device)

        # Initialize the CLIP model
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", "laion2b_s32b_b79k"
        )
        self.clip_model = self.clip_model.to(self.device).half()
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-H-14")
        
        self.annotated_image = None

        fcfg = open(os.path.join(_SG_VLN_DIR, "configs", "mapping_base.yaml"))
        self.cfg = CN.load_cfg(fcfg)
        # self.init_map_and_pose()

        # ------------------------------------------------------------------
        ##### Initialize navigation
        # ------------------------------------------------------------------
            
        self.target_object = ''
        
        self.turn_angle = args.turn_angle
        self.init_map_and_navigation_param()
        # define global states
        gray_text = (128, 128, 128)
        red_text = (255, 0, 0)
        green_text = (0, 255, 0)
        blue_text = (0, 0, 255)
        self.state_dict = {
            'initial': ('just started', gray_text),
            'candidate': ('go to the candidate object', green_text),
            'reperception': ('go to the reperception candidate object', green_text),
            'imagine_nav': ('go to frontier with imagine nav planner', blue_text),
            'frontier_nav': ('go to frontier with max similarity', blue_text),
            'best_object': ('go to the nearest object with max similarity', blue_text),
            'random': ('walk randomly', gray_text),
            'keyboard': ('use keyboard to control the agent', red_text),
        }
        self.global_state = 'initial'

        ### for vidoe saving ###
        # Bounded so a long/stuck episode can't grow this list without limit.
        # Consumers only ever read vis_frames[-1].
        from collections import deque
        self.vis_frames = deque(maxlen=4)

    def reset(self) -> None:
        print("[agent] resetting...")
        self.init_map_and_navigation_param()
        ### for video saving ###
        from collections import deque
        self.vis_frames = deque(maxlen=4)
        self.metrics = {'distance_to_goal': 0, 'success': 0.0, 'spl': 0.0}
    
    def update_metrics(self, metrics):
        self.metrics = metrics
        
    def init_map_and_navigation_param(self):
        
        # 3D mapping
        self.init_sim_position = None
        self.init_sim_rotation = None
        self.objects = MapObjectList(device=self.device)
        self.object_id_count = {'count': 0}
        self.nearest_point = None
        self.current_map_pose = None
        
        self.relative_angle = 0
        self.eve_angle = 0

        # navigation
        self.l_step = 0
        self.step_times = []
        self.step_timestamps = [time.time()]
        self.prev_goal_candidate = None
        self.curr_goal_candidate = None
        
        self.stuck_at_goal_count = 0
        self.no_frontiers_count = 0
        self.reach_goal_count = 0
        self.replan_count = 0
        self.collision_count = 0
        self.is_same_goal = False
        self.is_same_candidate = False
        self.dtg = 10000.
        self.min_distance_to_goal = 10000.
        self.dtg_history = [10000.]
        self.dtg_metric = 10000.

        self.is_running = True
        self.found_goal = False
        self.last_action = 0

        self.frontier_scores = None
        self.wait_next_task = False
        
        # prevent too many back and forth selection of two frontiers
        self.last_frontier_goal = None
        self.frontier_fmm_cost = -1

        self.clip_model_list = (self.clip_model, self.clip_preprocess, self.clip_tokenizer)
        self.imagine_nav_planner = ImagineNavPlanner(self.args, self.exp_config, self.clip_model_list)
        
        #load parameters. Is this an ok place to do it?
        self.trade_schedule = self.exp_config["utility"]["trade_off"].get("schedule",None)

        #planner setting
        self.astar_path = []
        self.fmm_path = []

        # map
        map_size_px = int(self.args.map_size / self.args.map_resolution)
        self.collision_map = np.zeros((map_size_px, map_size_px))
        self.collision_map_final = np.zeros((map_size_px, map_size_px))
        self.collision_map_temporal = np.zeros((map_size_px, map_size_px))

    def act(self, observations):
        time_step_info = 'Mapping time (s): \n'
        self.observations = observations

        preprocess_s_time = time.time()
        # ------------------------------------------------------------------
        ##### At first step, get the object name and init the visualization
        # ------------------------------------------------------------------
        if self.l_step == 0 or self.args.continuous:
            self.episode_label = observations['episode_label']
            self.scene_id = observations['scene_id']
            self.episode_id = observations['episode_id']

            if self.args.backend == 'habitat':
                if self.args.task_config == 'objectnav_mp3d_rgbd.yaml':
                    target_object = categories_21[observations['objectgoal'][0]] # mp3d has 21 classes
                else:
                    target_object = category_to_id[observations['objectgoal'][0]] # hm3d, ai2thor, hssd all has similar target

            if self.args.backend == "real_world" or self.args.backend == 'isaac' or self.args.backend == 'tiamat':
                target_object = strip_navverse_numeric_suffix(observations['objectgoal']).replace('_', ' ')

                if target_object not in self.classes:
                    self.classes.append(target_object)
                    print("Current classes: ", self.classes)

            elif self.args.backend=="habitat":
                target_object = observations['objectgoal']
                if target_object == 'sofa':
                    target_object = 'couch'
                if target_object == 'tv_monitor':
                    target_object = 'tv'

            if self.wait_next_task:
                if target_object == self.target_object:
                    print(f"[agent {self.args.process_label}] [{self.episode_label}] wait for next task...")
                    return None
                else:
                    self.wait_next_task = False
            self.target_object = target_object
            
            # update scene graph
            self.imagine_nav_planner.set_obj_goal(self.target_object)

        self.imagine_nav_planner.set_step(self.l_step, self.episode_label)
        
        # print("current position: ", agent_state.sensor_states["depth"].position)
        # ------------------------------------------------------------------
        ##### Preprocess the observation
        # ------------------------------------------------------------------

        image_rgb = observations['rgb']
        depth = observations['depth']
        clip_s_time = time.time()

        # self.classes.extend(self.obj_det_seg.get_tag2text_classes(image_rgb))
        self.classes = list(set(self.classes))
        if self.args.backend == "tiamat":
            get_results, detections = self.obj_det_seg.detect(image_rgb, self.classes, rotate_image=True)
        else:
            get_results, detections = self.obj_det_seg.detect(image_rgb, self.classes)

        image_crops, image_feats, current_image_feats = compute_clip_features(
            image_rgb, detections, self.clip_model, self.clip_preprocess, self.device)
        # print('clip: %.3fs'%(clip_e_time - clip_s_time)) 
        
        if (self.args.llm_reperception or
                (self.args.imagine_nav_planner and self.exp_config['utility']['hierarchical']['region']
                 and self.exp_config['utility'].get('caption_method', 'clip') == 'clip')):
            self.image_history.append(image_rgb)
        if get_results:
            detection_results = {
                "xyxy": detections.xyxy,
                "confidence": detections.confidence,
                "class_id": detections.class_id,
                "mask": detections.mask,
                "classes": self.classes,
                "image_crops": image_crops,
                "image_feats": image_feats,
                "token_logits": detections.confidence,
                "image_rgb": image_rgb,
                "idx": self.l_step
            }
        else:
            detection_results = None
        
   
        preprocess_e_time = time.time()
        time_step_info += 'Preprocess time:%.3fs\n'%(preprocess_e_time - preprocess_s_time)

        # ------------------------------------------------------------------
        ##### Object Set building
        # ------------------------------------------------------------------
        v_time = time.time()

        cfg = self.cfg
        if self.args.backend == 'real_world':
            depth[depth>5.] = 0.
        self.camera = observations['camera']
        camera_pose = observations['camera_pose']
        self.body_pose = observations['body_pose']
        self.camera_pose = camera_pose
        body_position = self.body_pose[:3, 3]
        self.body_position = body_position #used for floors and stuff
        try:
            self.relative_angle = R.from_matrix(self.body_pose[:3, :3]).as_euler('ZYX', degrees=True)[0] # turning clockwise is negative
        except Exception as e:
            print(f"[Agent] Error calculating relative angle: {e}")
            print(f"[Agent] Body pose: {self.body_pose}")
            import traceback
            traceback.print_exc()
            self.relative_angle = 0
        
        if self.camera is None:
            return
            
        # convert detection_results to objects
        fg_detection_list, bg_detection_list = detection_to_object_list(
            cfg = self.cfg,
            image = image_rgb,
            image_aligned=observations.get('aligned_rgb', image_rgb),
            depth_array = depth,
            cam_K = self.camera,
            idx = self.l_step,
            gobs = detection_results,
            trans_pose = camera_pose,
            bg_classes = bg_classes,
            class_names = self.classes,
        ) # point clouds in global frame

        
        obj_time = time.time()
        objv_time = obj_time - v_time
        # print('build objects: %.3fs'%objv_time) 
        time_step_info += 'build objects time:%.3fs\n'%(objv_time)

        if len(fg_detection_list) > 0 and len(self.objects) > 0 :
            spatial_sim = compute_spatial_similarities(self.cfg, fg_detection_list, self.objects)
            visual_sim = compute_visual_similarities(self.cfg, fg_detection_list, self.objects)
            agg_sim = aggregate_similarities(spatial_sim, visual_sim, weight=(0.5, 0.5))

            # Threshold sims according to cfg. Set to negative infinity if below threshold
            agg_sim[agg_sim < self.args.obj_merge_threshold] = float('-inf')
            self.objects.set_updated_at(self.l_step)
            self.objects = merge_detections_to_objects(self.cfg, fg_detection_list, self.objects, agg_sim, self.object_id_count)

        # Perform post-processing periodically if told so
        if cfg.denoise_interval > 0 and (self.l_step+1) % cfg.denoise_interval == 0:
            self.objects = denoise_objects(cfg, self.objects)
        if cfg.merge_interval > 0 and (self.l_step+1) % cfg.merge_interval == 0:
            self.objects = merge_objects(cfg, self.objects)
        if cfg.filter_interval > 0 and (self.l_step+1) % cfg.filter_interval == 0:
            self.objects = filter_objects(cfg, self.objects, self.target_object)
            
        sim_time = time.time()
        sim_obj_time = sim_time - obj_time 
        # print('calculate merge: %.3fs'%sim_obj_time) 
        time_step_info += 'calculate merge time:%.3fs\n'%(sim_obj_time)

        if len(self.objects) == 0:
            # Add all detections to the map
            for i in range(len(fg_detection_list)):
                fg_detection_list[i]['global_id'] = self.object_id_count['count']
                self.object_id_count['count'] += 1
                self.objects.append(fg_detection_list[i])

        # ------------------------------------------------------------------
        ##### 2D Obstacle Map
        # ------------------------------------------------------------------
        f_map_time = time.time()        
        ## ---- update map and pose after move_map_and_pose ---- ##
        self.explored_map = observations["explored_map"]
        self.obstacle_map = observations["obstacle_map"]
        self.visited_vis = observations["visited_vis"]
        self.goal_map = observations["goal_map"]
        self.previous_goal_map = observations["previous_goal_map"]
        self.similarity_obj_map = observations["similarity_obj_map"]
        self.similarity_img_map = observations["similarity_img_map"]
        self.distance_to_goal_map = observations["distance_to_goal_map"]
        self.height_map = observations["height_map"]
        self.gradient_map = observations["gradient_map"]
        self.bev_rgb_map = observations["bev_rgb_map"]
        self.all_points = observations["all_points"]
        self.all_points_len = observations["all_points_len"]
        self.all_points_colors = observations["all_points_colors"]
        self.all_points = self.all_points[:self.all_points_len]
        self.all_points_colors = self.all_points_colors[:self.all_points_len]
        self.current_frame_points = observations["current_frame_points"]
        self.current_frame_points_len = observations["current_frame_points_len"]
        self.current_frame_points = self.current_frame_points[:self.current_frame_points_len]
        self.current_map_pose = observations["current_map_pose"]

        # print(f"received all points: {self.all_points_len}, {self.all_points.shape}")
        # print(f"first 10 points: {self.all_points[:10]}")

        self.map_size = observations["map_size"]
        self.map_resolution = observations["map_resolution"]
        self.map_origin = observations["map_origin"]
        if not self.map_resolution:
            # shared map data not yet populated for this episode; skip this step
            return None
        self.map_size_px = int(self.map_size/self.map_resolution)
        ## ----------------------------------------------------- ##
        
        # Collision check
        self.collision_check(body_position)

        # detect frontier
        target_fmm_cost, frontier_edge_map, frontier_candidate_list = detect_frontier(self.explored_map, self.obstacle_map, self.current_map_pose, threshold_point=8, visited_mask=self.visited_vis, max_num=8)
        self.frontier_candidate_list = frontier_candidate_list
        self.frontier_edge_map = frontier_edge_map
        if len(frontier_candidate_list) == 0:
            self.no_frontiers_count += 1

        # print('voxel map: %.3fs'%(v_map_time - f_map_time)) 
        
        # ------------------------------------------------------------------
        ##### Calculate the similarities 
        # ------------------------------------------------------------------

        clip_time = time.time()
        candidate_objects = []
        reperception_objects = []
        similarity_threshold = 0.25
        confidence_threshold = 0.4

        synonym = ""
        if self.args.backend == "habitat":
            if "toilet" in self.target_object:
                similarity_threshold = 0.28
            if "chair" in self.target_object or "plant" in self.target_object:
                similarity_threshold = 0.26
            if "sofa" in self.target_object:
                similarity_threshold = 0.285
            if "plant" in self.target_object:
                synonym = "potted plant"
        similarities = None
        unvisited_objects = [obj for obj in self.objects if not obj['visited']]
        if len(self.objects) > 0:
            self.objects, similarities = color_by_clip_sim(self.target_object, 
                                                        self.objects, 
                                                        self.clip_model, 
                                                        self.clip_tokenizer)
            similarities = similarities.cpu().numpy()
            for i in range(len(self.objects)):
                self.objects[i]['clip_img_sim'] = similarities[i]
                self.objects[i]['best_class_name'] = self.objects[i]['class_name'][np.argmax(self.objects[i]['conf'])]
            
            if self.args.gt_perception:
                candidate_objects = [self.objects[i] for i in range(len(self.objects)) 
                                    if self.objects[i]['caption'] in self.target_object]
                reperception_objects = [] # no intermediate option
            else:
                candidate_objects = []
                reperception_objects = []
                self.candidate_objects = candidate_objects
                self.reperception_objects = reperception_objects
                for i in range(len(self.objects)):
                    is_similarity_high = similarities[i] > similarity_threshold
                    is_detection_confidence_high = max(self.objects[i]['conf']) > confidence_threshold
                    class_name = self.objects[i]['best_class_name']
                    is_target_object = class_name in self.target_object or class_name in synonym

                    if is_target_object and (is_similarity_high or is_detection_confidence_high): # and has_multiple_observations:
                        if self.objects[i]['llm_verified'] or self.objects[i]['llm_verified'] is None:                            
                            candidate_objects.append(self.objects[i])

                    # TODO: disable reperception for now
                    # if is_target_object and (is_similarity_high or is_detection_confidence_high) and not self.objects[i]['reperception_visited']:
                    #     if self.objects[i]['llm_verified'] or self.objects[i]['llm_verified'] is None:
                    #         if self.args.backend == "real_world":
                    #             candidate_objects.append(self.objects[i])
                    #         else:
                    #             reperception_objects.append(self.objects[i])

            # update the similarity map
            for i in range(len(self.objects)):
                if similarities[i] > 0.24:
                    x_coords, y_coords = project_to_map(self.objects[i]['pcd'].points, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
                    self.similarity_obj_map[x_coords, y_coords] = similarities[i]
            
            
        image_clip_sim = cal_clip_sim("something near the " + self.target_object, current_image_feats, self.clip_model, self.clip_tokenizer)
        # self.similarity_img_map[self.obstacle_map==1] = image_clip_sim.cpu().numpy() # Should not use self.obstacle_map becuase it will set everything to the current image similarity
        x_coords, y_coords = project_to_map(self.current_frame_points, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
        self.similarity_img_map[x_coords, y_coords] = image_clip_sim.cpu().numpy()
        f_clip_time = time.time()
        # print('calculate clip sim: %.3fs'%(f_clip_time - clip_time)) 
        time_step_info += 'calculate clip sim time:%.3fs\n'%(f_clip_time - clip_time)
        
        # NOTE junzhe: confidence of the object "being" the target or the object being "near" the target
        # TODO shall we use this to calculate exploitation score for objects?
        similarity_map = np.max(np.stack([self.similarity_obj_map, self.similarity_img_map]), axis=0)

        self.occupancy_map, self.traversible_map, _ = merge_map(
            args=self.args,
            current_map_pose=self.current_map_pose,
            frontier_edge_map=self.frontier_edge_map,
            obstacle_map=self.obstacle_map,
            visited_vis=self.visited_vis,
            explored_map=self.explored_map,
            goal_map=self.goal_map,
            collision_map=self.collision_map,
            collision_map_final=self.collision_map_final,
            update_traversible_map=True,
            update_occupancy_map=True
        )

        # ------------------------------------------------------------------
        ##### scene graph update
        # ------------------------------------------------------------------
        if self.args.imagine_nav_planner:
            self.imagine_nav_planner.update_scene_graph(
                self.objects,
                self.map_resolution,
                self.map_origin,
                self.gradient_map,
                self.occupancy_map,
                self.image_history,
            )
        
        # ------------------------------------------------------------------
        ##### frontier selection and determine goal location
        # 1. check if goal is found in candidate_objects
        # 2. or, check if goal is found in reperception_objects
        # 3. or, set goal to frontier with max similarity or scene graph
        # 4. or, set goal to the object with max similarity,
        #        go to another floor if no frontier for 5 steps
        # 5. or, if there is no objects at all, walk randomly
        # ------------------------------------------------------------------

        self.goal_map = np.zeros((self.map_size_px, self.map_size_px))

        self.found_goal = len(candidate_objects) > 0
        self.is_same_candidate = False
        self.curr_goal_candidate = None
        self.frontier_fmm_cost = 1000
        if self.args.gt_goal_position:
            # gt goal position oracle mode
            self.found_goal = True
            self.goal_map = np.zeros((self.map_size_px, self.map_size_px))
            self.gt_goal_position = np.array(observations["gt_goal_position"])
            goal_x, goal_y = project_to_map(self.gt_goal_position, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
            self.goal_map[goal_x, goal_y] = 1
            self.nearest_point = self.gt_goal_position
            self.global_state = 'candidate'
        elif len(candidate_objects) > 0:
            # 1. choose target object with max confidence
            if self.global_state != 'candidate':
                # only clean the goal map when there was no candidate before,
                # otherwise stack the candidates in the goal map
                self.goal_map = np.zeros((self.map_size_px, self.map_size_px))
            
            # TODO: use llm to repercieve the current candidate 
            # If current candidate is not target, then query the next candidate
            goal_candidate = None
            if self.args.llm_reperception and not self.args.gt_perception:
                max_conf = [max(obj['conf']) for obj in candidate_objects]
                sorted_conf_index = np.argsort(max_conf) # ascending order
                for i, index in enumerate(reversed(sorted_conf_index)): # descending order
                    current_candidate = candidate_objects[index]
                    if current_candidate['llm_verified'] is None:
                        # TODO: perform llm verification
                        prompt, prompt_image = construct_target_query(current_candidate, self.target_object, self.image_history)
                        
                        if self.args.debug:
                            print("[LLM Reperception]: Verify candidate object")
                            # print("[LLM Reperception] Prompt Image: ", prompt_image)
                        for i in range(3): # query at most 3 times to get the correct format
                            query_result = query_llm(prompt, self.args.reperception_llm, prompt_image) # TODO: perform llm query, True or False
                            # query_result = format_response(query_result)
                            if 'yes' in query_result:
                                query_result = True
                                if self.args.debug:
                                    print("[LLM Reperception] Yes, this is the target object")
                                break
                            elif 'no' in query_result:
                                query_result = False
                                if self.args.debug:
                                    print("[LLM Reperception] No, this is not the target object")
                                break
                            else:
                                query_result = None
                            
                        current_candidate['llm_verified'] = query_result
                        if query_result:
                            goal_candidate = current_candidate
                            break
                    elif current_candidate['llm_verified'] is False:
                        continue # don't use this candidate
                    else: # llm_verified == True
                        goal_candidate = current_candidate
                        break # use this candidate
            else:
                # choose the candidate with max confidence
                max_conf = [max(obj['conf']) for obj in candidate_objects]
                max_index = np.argmax(max_conf)
                goal_candidate = candidate_objects[max_index]
                
            self.curr_goal_candidate = goal_candidate
            self.is_same_candidate = self.prev_goal_candidate is self.curr_goal_candidate
            
            if goal_candidate is not None:
                self.global_state = 'candidate'
                goal_candidate_pcd = goal_candidate['pcd']
                x_coords, y_coords = project_to_map(goal_candidate_pcd.points, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
                self.goal_map[x_coords, y_coords] = 1
                self.nearest_point = self.find_nearest_point_cloud(goal_candidate_pcd, body_position)
                
                diff = np.array(self.nearest_point) - np.array(body_position)
                self.dtg_metric = np.linalg.norm([diff[0], diff[2]])
                # Replace the nearest point with the edge pixel 
                if self.args.edge_goal:
                    # TODO: do we want to update it every time? Or only give it once when the goal is found?
                    # points = np.hstack((i_values.reshape(-1, 1), j_values.reshape(-1, 1))).T
                    edge_i_values, edge_j_values = self.find_goal_on_obstacle_edge(self.nearest_point)
                    if edge_i_values is not None and edge_j_values is not None:
                        self.goal_map[edge_i_values, edge_j_values] = 1
                    else:
                        print("No edge candidate point found")
                
        elif len(reperception_objects) > 0:
            # 2. choose target object with max confidence
            self.global_state = 'reperception'
            max_conf = [max(obj['conf']) for obj in reperception_objects]
            max_index = np.argmax(max_conf)
            self.reperception_object = reperception_objects[max_index]

            x_coords, y_coords = project_to_map(self.reperception_object['pcd'].points, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
            self.goal_map[x_coords, y_coords] = 1
            
            self.nearest_point = self.find_nearest_point_cloud(self.reperception_object['pcd'], body_position)
        elif len(frontier_candidate_list) > 0:
            self.no_frontiers_count = 0
            best_frontier_id = None
            frontier_scores = {}

            # 3.2 choose frontier with max similarity
            self.global_state = 'frontier_nav'
            simi_max_score = []
            for i in range(len(frontier_candidate_list)):
                fmb = self.get_frontier_boundaries((frontier_candidate_list[i][0], 
                                                frontier_candidate_list[i][1]),
                                                (self.map_size_px/12, self.map_size_px/12),
                                                (self.map_size_px, self.map_size_px))

                cropped_sim_map = similarity_map[fmb[0]:fmb[1], fmb[2]:fmb[3]]
                simi_max_score.append(np.max(cropped_sim_map))

            best_frontier_id = 0
            if len(simi_max_score) > 0:
                if max(simi_max_score) > 0.22:
                    best_frontier_id = simi_max_score.index(max(simi_max_score))
            frontier_scores.update({'baseline': simi_max_score})

            # 3.1 choose frontier with imagine nav planner
            if self.args.imagine_nav_planner:
                self.global_state = 'imagine_nav'
                # print(f"frontier number: {len(frontier_candidate_list)}")
                if self.args.gt_scenegraph:
                    # determine which floor the agent is in 
                    floor_avg_heights = [floor['floor_avg_height'] for floor in self.gt_scenegraph['floors']]
                    floor_id = np.argmin(np.abs(np.array(floor_avg_heights) - self.body_position[1]))
                start_time = time.time()
                scores, best_frontier_id, self.exploration_scores = self.imagine_nav_planner.fbe(
                    frontier_candidate_list,
                    self.current_map_pose,
                    self.traversible_map,
                    self.occupancy_map,
                    self.bev_rgb_map,
                    self.gt_scenegraph['floors'][floor_id] if self.args.gt_scenegraph else None,
                )
                # do exploration scheduling; change weight dynamically.
                if(self.trade_schedule is not None):
                    dst_w,expt_w,expr_w = self.imagine_nav_planner.with_distance, self.imagine_nav_planner.with_exploitation, self.imagine_nav_planner.with_exploration # copy the weights
                    #naive scheduling (no weights)
                    weighted_exploration,weighted_exploitation,weighted_distance = scores['exploration']*expr_w,scores['exploitation']*expt_w,scores['distance']*dst_w
                if(self.trade_schedule == 'basic'):

                    exploitation_only = weighted_exploitation+weighted_distance 

                    best_exploitation_id = np.argmax(exploitation_only)
                    if(self.l_step<80 or exploitation_only[best_exploitation_id]<0.2):
                        best_frontier_id = np.argmax(weighted_exploration+weighted_distance) #exploration and distance
                    else:
                        best_frontier_id = best_exploitation_id
                
                if(self.trade_schedule == 'sigmoid'):
                    exploitation_gain = 1.0/(1+np.exp(-0.04*(self.l_step-120)))
                    exploration_gain = 1-exploitation_gain

                    best_frontier_id = np.argmax(weighted_exploration*exploration_gain+weighted_exploitation*exploitation_gain+weighted_distance)

                frontier_scores.update(scores)
                if self.args.debug:
                    print("imagine nav planner fbe time: ", time.time()-start_time)
                    
            best_frontier = frontier_candidate_list[best_frontier_id]
            self.goal_map[best_frontier[0], best_frontier[1]] = 1

            self.frontier_scores = frontier_scores
            self.best_frontier_id = best_frontier_id
            self.frontier_candidate_list = frontier_candidate_list
            self.frontier_fmm_cost = target_fmm_cost[best_frontier_id]
        elif len(unvisited_objects) > 0:
            # 4. choose target object with max similarity
            self.global_state = 'best_object'
            unvisited_similarities = [sim for obj, sim in zip(self.objects, similarities) if not obj.get('visited', False)]
            max_index = np.argmax(unvisited_similarities)
            self.best_object = unvisited_objects[max_index]
            x_coords, y_coords = project_to_map(self.best_object['pcd'].points, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
            self.goal_map[x_coords, y_coords] = 1
            self.nearest_point = self.find_nearest_point_cloud(self.best_object['pcd'], body_position)
        else:
            # 5. walk randomly
            self.global_state = 'random'
            goal_pose_x = int(np.random.rand() * self.map_size_px)
            goal_pose_y = int(np.random.rand() * self.map_size_px)
            self.goal_map[goal_pose_x, goal_pose_y] = 1

        # NOTE go to the goal if found, otherwise walk randomly
        if np.sum(self.goal_map)>1:
            x = self.nearest_point[0]
            y = self.nearest_point[1]
            z = self.nearest_point[2]
        elif np.sum(self.goal_map)==1:
            f_pos = np.argwhere(self.goal_map == 1)
            stg = f_pos[0]
            goal_point = back_project_to_3d(
                np.array([[stg[0], stg[1]]]),
                body_position[2],
                self.map_size,
                self.map_resolution,
                self.map_origin,
            )[0]
            x, y, z = goal_point
        else:
            print("[WARNING] Goal map is empty, walking randomly...")
            goal_pose_x = int(np.random.rand() * self.map_size_px)
            goal_pose_y = int(np.random.rand() * self.map_size_px)
            self.goal_map[goal_pose_x, goal_pose_y] = 1
            f_pos = np.argwhere(self.goal_map == 1)
            stg = f_pos[0]
            
            goal_point = back_project_to_3d(
                np.array([[stg[0], stg[1]]]),
                body_position[2],
                self.map_size,
                self.map_resolution,
                self.map_origin,
            )[0]
            x, y, z = goal_point
        _, _, self.semantic_map = merge_map(
            args=self.args,
            current_map_pose=self.current_map_pose,
            frontier_edge_map=self.frontier_edge_map,
            obstacle_map=self.obstacle_map,
            visited_vis=self.visited_vis, 
            explored_map=self.explored_map,
            goal_map=self.goal_map,
            collision_map=self.collision_map,
            collision_map_final=self.collision_map_final, 
            update_semantic_map=True
        )
        # ------------------------------------------------------------------
        ##### Path planning and action selection
        # ------------------------------------------------------------------
                
        plan_path = None

        if self.args.motion_planner == "astar":
            # ============ A* ============
            self.next_waypoint, astar_path = self.get_astar_path()
            if astar_path is not None:
                # print("Current Grid Pose:", self.current_map_pose)
                # print("===== FULL A* PATH (HEAD & TAIL) =====")
                # for i, node in enumerate(astar_path[:10]):
                #     print(f"{i}: {node}")
                # print("  ...")

                astar_path = np.array(astar_path)
                self.astar_path = astar_path.astype(np.int32)

                points = back_project_to_3d(astar_path[:, :2], self.args.ROBOT_HEIGHT, self.map_size, self.map_resolution, self.map_origin)
                astar_path_yaw = astar_path[:, 2]
                plan_path = np.stack((points[:, 0], points[:, 1], astar_path_yaw), axis=-1)
        if self.args.motion_planner == "fmm" or plan_path is None:
            # ============ FMM ============
            self.fmm_stop, fmm_path = self.get_fmm_path()
            # print("Current Grid Pose:", self.current_map_pose)
            # print("===== FULL FMM PATH (HEAD & TAIL) =====")
            # for i, node in enumerate(fmm_path[:10]):
            #     print(f"{i}: {node}")
            # print("  ...")
            fmm_path = np.array(fmm_path)
            self.fmm_path = fmm_path.astype(np.int32)

            points = back_project_to_3d(fmm_path[:, :2], self.args.ROBOT_HEIGHT, self.map_size, self.map_resolution, self.map_origin)
            # 100.0 means no target yaw for path follower
            plan_path = np.stack((points[:, 0], points[:, 1], np.ones(points.shape[0])*100.0), axis=-1)
        self.plan_path = plan_path
        self.next_waypoint = plan_path[1]
        action = self.get_action()

        # ------------------------------------------------------------------
        ##### Stop and Stuck criterion
        # ------------------------------------------------------------------
        if self.args.motion_planner == "astar":
            planner = AStarPlanner(meters_per_cell=self.map_resolution)      # occupy 0-free, 1-occupied
            dtg = self.astar_dtg
            dtg_obstacle = self.astar_dtg
        else:
            planner = FMMPlanner(np.ones((self.map_size_px, self.map_size_px)))
            planner.set_multi_goal(self.goal_map)
            dtg = planner.fmm_dist[self.current_map_pose[0], self.current_map_pose[1]]
            dtg_obstacle = self.fmm_dist[self.current_map_pose[0], self.current_map_pose[1]]
        
        # Note: edge Goal updates every timestep. 
        is_same_goal_map = np.abs(self.goal_map - self.previous_goal_map).sum() <= 8 if self.previous_goal_map is not None else False
        is_same_goal = self.is_same_candidate or is_same_goal_map

        is_stuck_at_goal = dtg_obstacle >= self.min_distance_to_goal - 0.01
        # is_near_goal = dtg < self.args.NEAR_GOAL_DISTANCE
        is_near_goal = dtg < self.args.NEAR_GOAL_DISTANCE or len(self.fmm_path) < 2

        def reset_flags():
            self.reach_goal_count = 0
            self.min_distance_to_goal = 10000.
            self.dtg_history = [10000.]
            self.stuck_at_goal_count = 0
            self.reach_goal_count = 0

        if not is_stuck_at_goal:
            self.stuck_at_goal_count = 0
            self.min_distance_to_goal = dtg_obstacle
        else:
            self.stuck_at_goal_count += 1
                
        if is_near_goal:
            self.reach_goal_count += 1
        else:
            self.reach_goal_count = 0

        if not is_same_goal:
            reset_flags()
        
        
        # TODO: how to consider switch route 
        if self.found_goal:
            if self.reach_goal_count > 4: # only stop if I get close to goal
                action = 0
            if self.stuck_at_goal_count > 10 and self.dtg_metric < 1: # 0.5m
                action = 0
        else:
            # stuck criterion
            if self.stuck_at_goal_count > 5 or self.replan_count > 5 or dtg<20.0:
                if self.global_state=='imagine_nav' or self.global_state=='frontier_nav' or self.global_state=='keyboard':
                        self.collision_map_temporal[frontier_edge_map == self.best_frontier_id+1] = self.l_step
                else:
                    self.collision_map_temporal[self.goal_map==1] = self.l_step
                if self.global_state=='reperception':
                    self.reperception_object['reperception_visited'] = True
                elif self.global_state=='best_object':
                    self.best_object['visited'] = True
                reset_flags()
        
        # if len(self.dtg_history) >= 10:
        #     self.dtg_history.pop(0)
        # self.dtg_history.append(dtg_obstacle)
        
        # Save obstacle map for debugging path planning algorithm
        # if self.l_step == 200 and self.args.save_obstacle_map:
        #     map_dir = f"{img_dir}map/{self.episode_label}"
        #     os.makedirs(map_dir, exist_ok=True)
        #     cv2.imwrite(f"{map_dir}/{self.l_step:03}.png", self.obstacle_map*255)
        #     # Save as .npy file
        #     np.save(f"{map_dir}/obstacle_map_{self.l_step:03}.npy", self.obstacle_map)

        # if we run out of time and not in continuous mode, stop
        if self.args.backend == "habitat" and self.l_step == 499:
            action = 0

        # if we are stuck for too long, reset or stop
        if self.collision_count > 15:
            self.collision_count = 0
            if self.found_goal:
                action = 0
            elif self.args.backend == "tiamat":
                action = 10

        action_name_list = {0: "STOP", 1: "FORWARD", 2: "TURN_RIGHT", 3: "TURN_LEFT", 10: "RESET"}
        action_name = action_name_list[action]

        self.action_name = action_name
        self.is_same_goal = is_same_goal
        self.dtg = dtg
        self.dtg_obstacle = dtg_obstacle
        # self.distance_to_goal_map = planner.fmm_dist

        dd_map_time = time.time()
        time_step_info += '2d map building time:%.3fs\n'%(dd_map_time - f_map_time)

        if len(self.objects) > 0:
            time_step_info += 'max similarity: %3fs\n'%(np.max(similarities))

        # ------------------------------------------------------------------
        ##### Update States and Visualization
        # ------------------------------------------------------------------

        self.action = action
        self.step_times.append(time.time() - clip_s_time)
        self.step_timestamps.append(time.time())

        self.annotated_image  = vis_result_fast(image_rgb, detections, self.classes)
        goal_map = self.goal_map
        img_dir = f"{self.dump_dir}/{self.args.exp_name}/"
        if self.l_step==0:
            os.makedirs(img_dir, exist_ok=True)
        vis_image = self._visualize(self.obstacle_map, self.explored_map, frontier_edge_map, goal_map, self.target_object)
        cv2.imwrite(f'{img_dir}current_{agent_index(self.args)}.png', vis_image[:, :, ::-1])
        if self.args.save_rgbd:
            rgb_dir = f"{img_dir}rgb/{self.episode_label}"
            depth_dir = f"{img_dir}depth/{self.episode_label}"
            os.makedirs(rgb_dir, exist_ok=True)
            os.makedirs(depth_dir, exist_ok=True)
            # np.save(f"{rgb_dir}/{self.l_step:03}.npy", observations['rgb'])
            cv2.imwrite(f"{rgb_dir}/{self.l_step:03}.png", observations['rgb'][:, :, ::-1])
            np.save(f"{depth_dir}/{self.l_step:03}.npy", observations['depth'])
        if self.args.save_map:
            map_dir = f"{img_dir}map/{self.episode_label}"
            os.makedirs(map_dir, exist_ok=True)
            cv2.imwrite(f"{map_dir}/{self.l_step:03}.png", self.sem_map_vis[:, :, ::-1])

        if self.args.save_step_data and self.step_data_queue is not None:
            step_data = self.get_step_data()
            wait_start = time.time()
            max_wait = 2.0
            while self.step_data_queue.qsize() > 10 and (time.time() - wait_start) < max_wait:
                time.sleep(0.1)
            if self.step_data_queue.qsize() > 10:
                print(f"[agent {self.args.process_label}] step_data_queue busy, dropping step data")
            else:
                try:
                    self.step_data_queue.put(step_data, block=True, timeout=0.2)
                except Full:
                    print(f"[agent {self.args.process_label}] step_data_queue full, dropping step data")
        else:
            print(f"[agent {self.args.process_label}] [{self.episode_label}] step: {self.l_step}, action: {action}, step_time: {self.step_times[-1]}")
    
        # send log data
        if self.args.foxglove and self.log_queue is not None:
            try:
                log_data = self.get_log_data()
            except Exception as e:
                # foxglove logging is non-critical; don't lose the action because of it
                print(f"[agent {self.args.process_label}] get_log_data failed: {e}")
                log_data = None
            if log_data is not None:
                try:
                    self.log_queue.put(log_data, block=True, timeout=0.2)
                except Full:
                    print(f"[agent {self.args.process_label}] log_queue full, dropping log data")

        self.l_step += 1
        self.last_action = action
        self.previous_goal_map = self.goal_map.copy()
        self.prev_goal_candidate = self.curr_goal_candidate

        # test tiamat call stop
        # if (self.l_step+1) % 10 == 0 and len(self.objects) > 0:
        #     action = 0
        #     self.found_goal = True
        #     self.curr_goal_candidate = self.objects[0]

        if action==0:
            if self.args.backend == "tiamat":
                if self.found_goal:
                    max_conf_idx = np.argmax(self.curr_goal_candidate['conf'])
                    best_xyxy = self.curr_goal_candidate['xyxy'][max_conf_idx]
                    self.wait_next_task = True
                    return {
                                "action": "STOP",
                                "action_args": {
                                    "goal_xyxy": best_xyxy.tolist(),
                                }
                            }
            else:
                return {"action": action_name}
        elif len(plan_path) < 2 or action_name == "RESET":
            return {"action": action_name}
        else:
            waypoint_poses = []
            for wp in plan_path[1:].tolist():
                new_pose = self.camera.parse_pose(position=[wp[0], wp[1], 0], yaw_angle=wp[2])
                waypoint_poses.append(new_pose)
            waypoints = [self.camera.convert_agent_pose_to_waypoint(x) for x in waypoint_poses]
            for i, wp in enumerate(plan_path[1:].tolist()):
                if wp[2]>10.0:
                    waypoints[i][2] = wp[2] # ignore yaw angle
            return {"waypoint": waypoints}

    def get_step_data(self):
        step_data = dict()
        step_data['scene_id'] = self.scene_id
        step_data['episode_id'] = self.episode_id
        step_data['episode_label'] = self.episode_label
        step_data['process_label'] = self.args.process_label
        step_data['step'] = self.l_step
        step_data['global_state'] = self.global_state
        step_data['body_position'] = self.body_position
        step_data['current_map_pose'] = self.current_map_pose
        step_data['len_objects'] = len(self.objects)
        step_data['len_candidate_objects'] = len(getattr(self, "candidate_objects", []))
        step_data['len_reperception_objects'] = len(getattr(self, "reperception_objects", []))
        step_data['len_frontier_candidate_list'] = len(getattr(self, "frontier_candidate_list", []))
        step_data['timestamp'] = datetime.datetime.now()
        step_data['step_time'] = self.step_times[-1]
        step_data['action'] = self.action
        step_data['target_object'] = self.target_object
        step_data['map_origin'] = self.map_origin
        step_data['map_resolution'] = self.map_resolution
        step_data['map_size'] = self.map_size
        step_data['score_source'] = {
            "object_correlation": self.imagine_nav_planner.object_correlation,
            "exploitation_mode": self.imagine_nav_planner.exploitation_mode,
            "mixing_mode": self.imagine_nav_planner.mixing_mode,
            "object_fallback_threshold": self.imagine_nav_planner.object_fallback_threshold,
            "object_score": "image-text CLIP cosine" if self.imagine_nav_planner.object_correlation == "visual" else self.imagine_nav_planner.object_correlation,
        }
        if self.action==0 or self.l_step == 499:
            # last step
            step_data['final_step'] = True

        if self.frontier_scores is not None:
            step_data['frontier_scores'] = self.frontier_scores
            step_data['best_frontier_id'] = self.best_frontier_id
            step_data['frontier_candidate_list'] = self.frontier_candidate_list
        return step_data
    
    def get_log_data(self):
        log_data = {
            "type": "json",
            "channel_name": "agent_info",
            "json": {
                "step": self.l_step,
                "task": {
                    "episode_label": self.episode_label,
                    "instruction": self.target_object,
                    "action": self.action,
                    "step_time": self.step_times[-1],
                    "step_time_interval": 0 if len(self.step_times) < 2 else (self.step_times[-1] - self.step_times[-2]),
                    "target_object": self.target_object,
                    "global_state": self.global_state,
                    "global_state_description": self.state_dict[self.global_state][0],
                },
                "camera": {
                    "sim_pos": self.observations['position'],
                    "sim_rot": R.from_quat(self.observations['rotation']).as_euler("ZYX", degrees=True),
                    "camera_pos": self.camera_pose[:3, 3],
                    "camera_rot": R.from_matrix(self.camera_pose[:3, :3]).as_euler("YZX", degrees=True),
                    "body_pos": self.body_position,
                    "body_rot": R.from_matrix(self.body_pose[:3, :3]).as_euler("YZX", degrees=True),
                    "yaw_angle_agent": self.relative_angle,
                    "robot_height": self.args.ROBOT_HEIGHT,
                },
                "objects": {
                    f"{x['best_class_name']}_{i}": {
                        "clip_img_sim": x['clip_img_sim'].item(),
                        "conf": np.max(x['conf']).item(),
                        "num_detections": x['num_detections']
                    } for i, x in enumerate(self.objects)
                },
            }
        }

        # add frontier scores
        frontier_score_dict = {}
        if self.global_state=="imagine_nav" and self.args.debug_frontier_score and self.frontier_scores is not None:
            frontier_locs = self.frontier_candidate_list
            factor_score = [self.frontier_scores[key] for key in ["final", "distance", "exploration", "exploitation", "hierarchical"]]
            for i, loc in enumerate(frontier_locs):
                if isinstance(factor_score[4]["region_name"][i], dict):
                    region_name = ", ".join([f"{caption}:{conf:.2f}" for caption, conf in factor_score[4]["region_name"][i].items()])
                else:
                    region_name = factor_score[4]["region_name"][i]
                if isinstance(factor_score[4]["pred_region"][i], dict):
                    pred_region_name = ", ".join([f"{caption}" for caption, conf in factor_score[4]["pred_region_name"][i].items()])
                else:
                    pred_region_name = factor_score[4]["pred_region_name"][i]
                frontier_score_dict[i] = {
                    "final": factor_score[0][i],
                    "distance": factor_score[1][i],
                    "exploration": factor_score[2][i],
                    "exploitation": factor_score[3][i],
                    "object": factor_score[4]["object"][i],
                    "object_name": factor_score[4]["object_name"][i],
                    "region": factor_score[4]["region"][i],
                    "region_name": region_name,
                    "pred_region": factor_score[4]["pred_region"][i],
                    "pred_region_name": pred_region_name,
                }
        log_data["json"]["frontier_score"] = frontier_score_dict

        # correlation
        log_data["json"]["correlation"] = {
            "obj": self.imagine_nav_planner.object_correlation,
            "region": self.imagine_nav_planner.region_correlation,
            "prediction": self.imagine_nav_planner.with_prediction,
            "caption": self.imagine_nav_planner.caption_method,
            "fusion": self.imagine_nav_planner.mixing_mode,
            "exploration": self.imagine_nav_planner.exploration_mode,
        }
        log_data["json"]["flags"] = {
            "replan": self.replan_count,
            "frontier_fmm_cost": self.frontier_fmm_cost,
            "path_len": len(self.astar_path) if self.args.motion_planner == "astar" else len(self.fmm_path),
            "planner": "astar" if self.args.motion_planner == "astar" else "fmm",
        }
        log_data["json"]["stop_criteria"] = {
            "found_goal": self.found_goal
        }
        if hasattr(self, "dtg"):
            log_data["json"]["stop_criteria"].update({
                "dtg": self.dtg,
                "dtg_obstacle": self.dtg_obstacle,
                "min_distance_to_goal": self.min_distance_to_goal,
                "dtg_metric": self.dtg_metric,
                "stuck_at_goal_count": self.stuck_at_goal_count,
                "reach_count": self.reach_goal_count,
                "is_same_goal": self.is_same_goal,
                "collision_count": self.collision_count,
            })

        if self.args.gt_scenegraph:
            log_data["json"]["gt_scenegraph"] = {
                "current_room_name": self.in_room_name,
                "current_room_id": self.in_room_id,
                "regions": {id: name for id, name in zip(self.in_map_room_id, self.in_map_room_name)},
            }
        return log_data
    
    def get_action(self):
        next_waypoint_x, next_waypoint_y = self.next_waypoint[:2]
        angle_st_goal = math.degrees(math.atan2(next_waypoint_x - self.current_map_pose[0],
                                                next_waypoint_y - self.current_map_pose[1]))
        angle_agent = self.relative_angle
        relative_angle = angle_agent - angle_st_goal
        if relative_angle > 180:
            relative_angle -= 360
        if relative_angle < -180:
            relative_angle += 360
        
        # disable look up and down logic
        if relative_angle > self.args.turn_angle:
            action = 3  # Right
        elif relative_angle < -self.args.turn_angle:
            action = 2  # Left
        else:
            action = 1
        
        return action

    def get_fmm_path(self):
        """Get short-term goal with fmm planner"""

        # traversible: 0 - obstacle, 1 - free space
        traversible = self.traversible_map
        goal_map = self.goal_map
            
        traversible = np.pad(traversible, 1, constant_values=1)
        goal = np.pad(goal_map, 1, constant_values=0)
        
        planner = FMMPlanner(traversible, step_size=0.5/self.map_resolution)
        selem = skimage.morphology.disk(5)
        goal = skimage.morphology.binary_dilation(goal, selem)
        try:
            planner.set_multi_goal(goal)
        except Exception as e:
            print('Error:', e)
            print(f'episode_label: {self.episode_label}')
            print(f'goal: {goal}')
            print(f'goal sum: {goal.sum()}')
            import traceback
            traceback.print_exc()
        self.fmm_dist = planner.fmm_dist

        path = []
        state = list(self.current_map_pose) # copy start pos
        path.append(state)
        for i in range(10):
            stg_x, stg_y, replan, stop = planner.get_short_term_goal(state)
            state = [stg_x , stg_y]
            path.append(state)
            if stop:
                break
        if replan:
            self.replan_count += 1
        else:
            self.replan_count = 0
        return stop, path

    def get_astar_path(self):
        """Get short-term goal with fmm planner"""

        # traversible: 0 - obstacle, 1 - free space
        traversible = self.traversible_map
        goal_map = self.goal_map

        # planner = FMMPlanner(traversible)
        planner = AStarPlanner(meters_per_cell=self.map_resolution)

        if ("plant" in self.target_object or "tv" in self.target_object) and \
            np.sum(goal_map) > 1:
            selem = skimage.morphology.disk(15)
        else: 
            selem = skimage.morphology.disk(5)

        goals = skimage.morphology.binary_dilation(goal_map, selem)
        goal_positions = np.argwhere(goals == 1)

        if len(goal_positions) == 0:      # No goal → stop and no movement
            print("len(goal_positions) == 0")
            return self.current_map_pose, [self.current_map_pose]

        best_goal = min(
            goal_positions,
            key=lambda g: abs(g[0] - self.current_map_pose[0]) + abs(g[1] - self.current_map_pose[1])
        )

        agent_angle = self.relative_angle
        start = (self.current_map_pose[0], self.current_map_pose[1], np.deg2rad(agent_angle))
        goal = (best_goal[0], best_goal[1], np.deg2rad(agent_angle))
        planner.step_size = max(1, np.linalg.norm([start[0]-goal[0], start[1]-goal[1]])//20)
        
        path = planner.plan(traversible, start, goal)
        if path is None or len(path) <= 1:
            # no valid path → replan next frame
            print("No valid path found by A* planner.")
            return None, None
        else:
            dtg = np.linalg.norm(np.array(path[0][0:2]) - np.array(self.current_map_pose))
            for i in range(1, len(path)):
                dtg += np.linalg.norm(np.array(path[i][0:2]) - np.array(path[i-1][0:2]))
            dtg += np.linalg.norm(np.array(path[-1][0:2]) - np.array(best_goal))
            self.astar_dtg = dtg

        return path[1], path

    def collision_check(self, body_position, col_width=1): 
        current_real_pose = [body_position[0], body_position[2]]
        if self.l_step==0:
            self.last_real_pose = current_real_pose
            self.last_relative_angle = self.relative_angle
            return
        x1, y1 = self.last_real_pose
        x2, y2 = current_real_pose
        angle_diff = abs(self.relative_angle-self.last_relative_angle)
        t1 = 360-self.relative_angle
        buf = 4
        length = 2

        if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 5:
            col_width += 2
            if col_width == 7:
                length = 4
                buf = 3
            col_width = min(col_width, 5)
        else:
            col_width = 1

        dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
        if dist < self.args.collision_threshold and angle_diff<5:  # Collision
            self.collision_count += 1
            width = col_width
            for i in range(length):
                for j in range(width):
                    wx = y1 + 0.05 * \
                        ((i + buf) * np.cos(np.deg2rad(t1))
                            + (j - width // 2) * np.sin(np.deg2rad(t1)))
                    wy = x1 + 0.05 * \
                        ((i + buf) * np.sin(np.deg2rad(t1))
                            - (j - width // 2) * np.cos(np.deg2rad(t1)))
                    r, c = wy, wx
                    r, c = int((r+self.map_origin[0]) / self.map_resolution), \
                        int((c+self.map_origin[1]) / self.map_resolution)
                    def threshold_poses(coords, shape):
                        coords[0] = min(max(0, coords[0]), shape[0] - 1)
                        coords[1] = min(max(0, coords[1]), shape[1] - 1)
                        return coords
                    [r, c] = threshold_poses([r, c], self.collision_map.shape)
                    self.collision_map[r, c] = 1
                    # print("collision!")
            if self.collision_count > 3: # conitnuously stuck in the same position 
                # temporarily block a large portion of map to force the planner to switch to another route
                temp_block_width = 8
                temp_block_length = 3
                if len(self.fmm_path) > 1:
                    vec = self.fmm_path[1] - self.fmm_path[0]
                    norm = np.linalg.norm(vec)
                    if norm > 0.01:
                        ortho = np.array([-vec[1], vec[0]]) / norm
                        pt1 = (self.fmm_path[1] + ortho * temp_block_width / 2).astype(np.int32)
                        pt2 = (self.fmm_path[1] - ortho * temp_block_width / 2).astype(np.int32)
                        cv2.line(self.collision_map_temporal, (int(pt1[1]), int(pt1[0])), (int(pt2[1]), int(pt2[0])), int(self.l_step), int(temp_block_length))
                
        else:
            self.collision_count = 0 # rest collision count
        
        # construct the final collision map
        in_effect_temporal_collision_map = (self.collision_map_temporal != 0) & (self.collision_map_temporal > self.l_step - 3) & (self.collision_map_temporal <= self.l_step)
        self.collision_map_final = np.logical_or(self.collision_map, in_effect_temporal_collision_map).astype(np.uint8)
        
        self.last_real_pose = current_real_pose   
        self.last_relative_angle = self.relative_angle
    
    def find_goal_on_obstacle_edge(self, nearest_point):
        '''
        Input:
            nearest_point: the point in the point cloud in meters
        '''
        def find_edge_pixel(binary_img, A, B, num_steps=1000):
            A = np.array(A)
            B = np.array(B)

            # Generate points along the line from A to B
            line_points = np.linspace(A, B, num_steps)
            
            previous = None
            for point in line_points:
                i, j = int(round(point[0])), int(round(point[1]))
                
                # Make sure we are within image bounds
                if i < 0 or i >= binary_img.shape[0] or j < 0 or j >= binary_img.shape[1]:
                    continue
                
                if binary_img[i, j] == 0:
                    # Return the previous point (on the 1 side)
                    return previous if previous is not None else (i, j)
                
                previous = (i, j)

            return None  # if not found
        
        def find_nearest_edge_pixel(binary_img, A):
            # Ensure binary image is uint8 (needed for morphology)
            binary_img = (binary_img > 0).astype(np.uint8)

            # Get edge pixels: erosion subtracts away interior, leaving edges
            kernel = np.ones((3, 3), np.uint8)
            eroded = cv2.erode(binary_img, kernel)
            edges = binary_img - eroded  # edge pixels are 1s here

            # Get coordinates of all edge pixels
            edge_coords = np.argwhere(edges == 1)

            # Compute Euclidean distances from A to each edge pixel
            A = np.array(A)
            dists = np.linalg.norm(edge_coords - A, axis=1)

            # Find nearest edge point
            nearest_idx = np.argmin(dists)
            nearest_edge = edge_coords[nearest_idx]
            return (nearest_edge[0], nearest_edge[1])  # return as (i, j)
        
        x_coords, y_coords = project_to_map(nearest_point, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
        
        # find the connected component on the obstacle map of the nearest point
        obstacle_map = self.obstacle_map.copy().astype(np.uint8)
        numLabels, labelImage, stats, centroids = cv2.connectedComponentsWithStats(obstacle_map, 4, cv2.CV_32S)
        goal_obstacle_region = None
        for label in range(1, numLabels+1):
            mask = labelImage == label
            if (mask[x_coords-1:x_coords+2, y_coords-1:y_coords+2]).any():
                goal_obstacle_region = mask.astype(np.uint8) # convert to uint8 binary
                break
        
        if goal_obstacle_region is None:
            return None, None
        
        nearest_edge_point = find_nearest_edge_pixel(goal_obstacle_region, (x_coords, y_coords))
        goal_agent_edge_point = find_edge_pixel(goal_obstacle_region, (x_coords, y_coords), (self.current_map_pose[0], self.current_map_pose[1]))
        
        if goal_agent_edge_point is None:
            return [nearest_edge_point[0]] , [nearest_edge_point[1]]
        else:
            x_coords = [goal_agent_edge_point[0], nearest_edge_point[0]]
            y_coords = [goal_agent_edge_point[1], nearest_edge_point[1]]
            return x_coords, y_coords

    def find_nearest_point_cloud(self, point_cloud, target_point):
        # create KDTree
        kdtree = o3d.geometry.KDTreeFlann(point_cloud)

        # find the nearest point around the target point
        [k, idx, _] = kdtree.search_knn_vector_3d(target_point, 1)
        nearest_point = np.asarray(point_cloud.points)[idx[0]]
        
        return nearest_point
    

     
    def detect_plane_points_cell(self, body_position):
        points = self.all_points
        colors = self.all_points_color

        mask = (points[:, 1] <= body_position[1] - self.args.ROBOT_HEIGHT + 0.15) & \
            (points[:, 1] > body_position[1] - self.args.ROBOT_HEIGHT - 0.15)
        # mask = (points[:, 1] <= body_position[1] + 0.5 )
        # mask = (points[:, 1] <= body_position[1] -0.7) & (points[:, 1] > body_position[1] - 1.0)
        # if self.args.new_mapping:
        #     robot_base_height = body_position[1] - self.args.ACTUAL_CAMERA_HEIGHT
        #     mask = (robot_base_height - 0.3 < points[:, 1]) & (points[:, 1] < robot_base_height + 0.3)

        points_filtered = points[mask]
        colors_filtered = colors[mask]
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_filtered)
        pcd.colors = o3d.utility.Vector3dVector(colors_filtered)
        
        self.new_floor_pcd_num = len(pcd.points)

        return pcd
    
        
    def remove_diff_floor_points_cell(self, body_position):
        points = self.all_points
        colors = self.all_points_color

        mask = (points[:, 1] <= body_position[1]) & (points[:, 1] > body_position[1] - 1.3)

        points_filtered = points[mask]
        colors_filtered = colors[mask]
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_filtered)
        pcd.colors = o3d.utility.Vector3dVector(colors_filtered)

        return pcd


    def plane_segmentation_xy(self, pcd, distance_threshold=0.02, ransac_n=10, num_iterations=100):

        plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                                ransac_n=ransac_n,
                                                num_iterations=num_iterations)
        inlier_cloud = pcd.select_by_index(inliers)
        return inlier_cloud


    def get_frontier_boundaries(self, frontier_loc, frontier_sizes, map_sizes):
        loc_r, loc_c = frontier_loc
        map_size_px, map_size_px = frontier_sizes
        full_w, full_h = map_sizes

        gx1, gy1 = loc_r - map_size_px // 2, loc_c - map_size_px // 2
        gx2, gy2 = gx1 + map_size_px, gy1 + map_size_px
        if gx1 < 0:
            gx1, gx2 = 0, map_size_px
        if gx2 > full_w:
            gx1, gx2 = full_w - map_size_px, full_w

        if gy1 < 0:
            gy1, gy2 = 0, map_size_px
        if gy2 > full_h:
            gy1, gy2 = full_h - map_size_px, full_h
 
        return [int(gx1), int(gx2), int(gy1), int(gy2)]
    
    def draw_region_bbox(self, img, gt_scenegraph):
        self.in_room_id = []
        self.in_room_name = []
        self.in_map_room_id = []
        self.in_map_room_name = []
            
        # flip the image
        img = np.flipud(img).copy() # need copy to make array writable for opencv
        
        # determine which floor the agent is in 
        floor_avg_heights = [floor['floor_avg_height'] for floor in gt_scenegraph['floors']]
        floor_id = np.argmin(np.abs(np.array(floor_avg_heights) - self.body_position[1]))
        
        # create color map for each region
        num_regions = len(gt_scenegraph['floors'][floor_id]['regions'])
        import matplotlib as mpl
        viridis = mpl.colormaps['gist_rainbow'].resampled(num_regions)
        colors = viridis(range(num_regions))[:, :3] * 255
        colors = colors.astype(np.uint8) 
        
        for i, region in enumerate(gt_scenegraph['floors'][floor_id]['regions']):
            id = region['id']
            name = region['caption']
            bbox = region['bbox']
            center = region['center_metric']
            # if height_avg < self.body_position[1] - self.args.ACTUAL_CAMERA_HEIGHT or height_avg > self.body_position[1] + 1:
            #     continue # skip regions that are not on this floor
            
            color = (int(colors[i][0]), int(colors[i][1]), int(colors[i][2]))
            
            # draw bbox
            bbox = np.array(bbox)
            x_coords, y_coords = project_to_map(bbox, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
            pts = np.vstack((x_coords, y_coords)).T

            img = cv2.polylines(img, [pts], isClosed=True, color=color, thickness=1)
            
            # draw center text
            text_layer = np.zeros_like(img)
            center_img_y = np.floor((center[0]+self.map_origin[0]) / self.map_resolution).astype(int)
            center_img_x = np.floor((center[1]+self.map_origin[1]) / self.map_resolution).astype(int)
            # directly use the center in grid 
            center_img_y = region['center'][0] 
            center_img_x = region['center'][1] 
            text_layer, _ = add_text(text_layer, f"({id}: {name})", (center_img_x, self.map_size - center_img_y), font_scale=0.35, color=(120,120,120), thickness=1, horizontal_align='center', vertical_align='center')
            text_layer = np.flipud(text_layer).copy()
            mask = np.any(text_layer > 0, axis=2)
            for c in range(3):
                img[:,:,c][mask] = text_layer[:,:,c][mask]

            # determine if robot is in this region
            from matplotlib.path import Path
            polygon_path = Path(pts)
            contain_2d = polygon_path.contains_point((self.current_map_pose[0], self.current_map_pose[1]))
            if contain_2d:
                self.in_room_id.append(id)
                self.in_room_name.append(name)
            
            self.in_map_room_id.append(id)
            self.in_map_room_name.append(name)
            
            # draw center to debug 
            # img = cv2.circle(img, (center_img_x, center_img_y), 3, (0, 0, 255))     
            # for x, y in zip(bbox_img_x, bbox_img_y):
            #     img = cv2.circle(img, (x, y), 3, (0, 0, 255))
            
            # draw all the object centers to debug
            # if self.args.debug:
            for object in region['objects']:
                img = cv2.circle(img, (object['center'][1], object['center'][0]), 3, (0, 0, 255))     
        
        img = np.flipud(img).copy()

        return img
    
    def get_semantic_map_vis(self, goal_map):
        sem_map = self.semantic_map.copy()
        # draw larger dot
        selem = skimage.morphology.disk(4)
        goal_mat = skimage.morphology.binary_dilation(goal_map, selem)

        goal_mask = goal_mat == 1
        sem_map[goal_mask] = 7
        
        # drawing circle around the goal
        if np.sum(goal_map)>=1:
            goal_pos = np.argwhere(goal_map == 1)[0]
            goal_fmb = skimage.draw.circle_perimeter(goal_pos[0], goal_pos[1], int(self.map_size_px/12-1))
            goal_fmb[0][goal_fmb[0] > self.map_size_px-1] = self.map_size_px-1
            goal_fmb[1][goal_fmb[1] > self.map_size_px-1] = self.map_size_px-1
            goal_fmb[0][goal_fmb[0] < 0] = 0
            goal_fmb[1][goal_fmb[1] < 0] = 0
            # goal_fmb[goal_fmb < 0] =0
            goal_mask = np.zeros((self.map_size_px, self.map_size_px), dtype=bool)
            goal_mask[goal_fmb[0], goal_fmb[1]] = 1
            sem_map[goal_mask] = 7
        # sem_map[:10,:20] = 1 # use this to identify the origin and the x, y axis
        
        # draw planned path 
        planned_path_mask = np.zeros((self.map_size_px, self.map_size_px))
        # for waypoint in self.fmm_path:
        path_to_draw = self.astar_path if self.args.motion_planner == "astar" else self.fmm_path
        for waypoint in path_to_draw:
            planned_path_mask[waypoint[0], waypoint[1]] = 1
        selem = skimage.morphology.disk(2)
        planned_path_mask = skimage.morphology.binary_dilation(planned_path_mask, selem)
        planned_path_mask = planned_path_mask == 1
        sem_map[planned_path_mask] = 9
        
        color_pal = [int(x * 255.) for x in color_palette]
        sem_map_vis = Image.new("P", (sem_map.shape[1],
                                      sem_map.shape[0]))
        sem_map_vis.putpalette(color_pal)
        sem_map_vis.putdata(sem_map.flatten().astype(np.uint8).tolist()) # original map, x forward, z right 
        sem_map_vis = sem_map_vis.convert("RGB")
        sem_map_vis = np.flipud(sem_map_vis).copy() # flip upsdie down x backward, z right 
        
        if hasattr(self.imagine_nav_planner, 'raw_scene_graph') and self.imagine_nav_planner.raw_scene_graph is not None:
            obs_sg = self.imagine_nav_planner.raw_scene_graph
            regions = [region for room in obs_sg['rooms'] for region in room['regions']]
            plot_region(sem_map_vis, regions, self.map_size_px, min_obj_num=3, plot_objects=False)

        # if self.args.gt_scenegraph:
        #     sem_map_vis = self.draw_region_bbox(sem_map_vis, self.gt_scenegraph)
        sem_map_vis = sem_map_vis[:, :, [2, 1, 0]]
        sem_map_vis = cv2.resize(sem_map_vis, (480, 480),
                                 interpolation=cv2.INTER_NEAREST)
        
        def get_contour_points(pos, origin, size=20):
            x, y, o = pos
            pt1 = (int(x) + origin[0],
                int(y) + origin[1])
            pt2 = (int(x + size / 1.5 * np.cos(o + np.pi * 4 / 3)) + origin[0],
                int(y + size / 1.5 * np.sin(o + np.pi * 4 / 3)) + origin[1])
            pt3 = (int(x + size * np.cos(o)) + origin[0],
                int(y + size * np.sin(o)) + origin[1])
            pt4 = (int(x + size / 1.5 * np.cos(o - np.pi * 4 / 3)) + origin[0],
                int(y + size / 1.5 * np.sin(o - np.pi * 4 / 3)) + origin[1])
            return np.array([pt1, pt2, pt3, pt4])

        # draw arrow at the agent position
        pos = [self.current_map_pose[1], int(self.map_size_px - self.current_map_pose[0]), np.deg2rad(-1*self.relative_angle-90)]
        agent_arrow = get_contour_points(pos, origin=(0, 0), size=10) # arrow is facing down when deg=0
        color_index = 8
        color = [int(x*255) for x in reversed(color_palette[color_index*3:color_index*3+3])] # RGB to BGR for cv2
        cv2.drawContours(sem_map_vis, [agent_arrow], 0, color, -1)
        
        # draw frontier score
        if self.global_state=='imagine_nav' and self.args.debug_frontier_score:
            frontier_locs = self.frontier_candidate_list
            best_frontier_id = self.best_frontier_id
            for i, loc in enumerate(frontier_locs):
                if i==best_frontier_id:
                    sem_map_vis = cv2.circle(sem_map_vis, (loc[1], self.map_size_px - loc[0]), 7, (47,153,26), thickness=-1)
                    sem_map_vis, _ = add_text(sem_map_vis, f"{i}", (loc[1], self.map_size_px - loc[0]), font_scale=0.35, color=(255,255,255), thickness=1, horizontal_align='center', vertical_align='center')
                else:
                    sem_map_vis = cv2.circle(sem_map_vis, (loc[1], self.map_size_px - loc[0]), 7, (100,100,100), thickness=-1)
                    sem_map_vis, _ = add_text(sem_map_vis, f"{i}", (loc[1], self.map_size_px - loc[0]), font_scale=0.35, color=(255,255,255), thickness=1, horizontal_align='center', vertical_align='center')
        
            

        return sem_map_vis
    
    def _visualize(self, map_pred, exp_pred, map_edge, goal_map, text_queries):
        # prepare data
        task_text = f'Episode: {self.episode_label}, Instruction: "{text_queries}", Step: {self.l_step}, Action: {self.action_name}, Time: {self.step_times[-1]:.1f}s / {self.step_timestamps[-1]-self.step_timestamps[-2]:.1f}s'
        state_text = f'[State] {self.state_dict[self.global_state][0]}'
        state_args = {"font_scale": 1.0, "color": self.state_dict[self.global_state][1], "thickness": 2}
        # sem_map_vis = self.get_semantic_map_vis(goal_map)
        planned_path = self.astar_path if self.args.motion_planner == "astar" else self.fmm_path
        fig = generate_prompt_image(self.traversible_map, self.occupancy_map, None, self.current_map_pose,
                self.body_pose, self.frontier_candidate_list, goal_map=self.goal_map, planned_path=planned_path, 
                gt_objects=False, map_resolution=self.map_resolution, map_origin=self.map_origin, 
                dark_background=False, bg_colormap='Greys_r', frontier_scores=self.frontier_scores)

        sem_map_vis = convert_fig(fig)[0][:, :, :3]
        self.sem_map_vis = sem_map_vis

        # create image
        vis_grid = [
            {
                "type": "text",
                "args": text_args,
                "text": task_text
            },
            {
                "type": "text",
                "args": state_args,
                "text": state_text
            },
            {
                "type": "image_row",
                "height": int(self.map_size_px*2.5),
                "image": [
                    ["annotated image", self.annotated_image],
                    ["semantic map", remove_image_border(sem_map_vis)],
                ],
            },
        ]
            
        vis_image = render_grid(vis_grid)

        # save for video
        self.vis_frames.append(vis_image)
        return vis_image
