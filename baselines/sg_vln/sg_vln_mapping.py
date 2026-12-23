# mapping_module.py
import os
import numpy as np
import cv2
import open3d as o3d
from baselines.multi_env import agent_index
from utils.vis import get_pyplot_as_numpy_img, render_grid, text_args
from sg_vln.utils.rl_utils import generate_prompt_image, convert_fig
from utils.camera import Camera, project_to_map, get_valid_mask, get_pcd_height

from scipy.spatial.transform import Rotation as R
from skimage import measure

from utils.vis import get_pyplot_as_numpy_img

class MappingModule:        
    """
    Extracted mapping subsystem from ObjNavAgentRemote.
    Handles local/global map building, height/gradient map creation,
    stair detection, and map merging for visualization and planning.
    """

    def __init__(self, args, log_queue):
        print(f"[Mapping] Mapping module initializing...")
        self.args = args
        self.point_sum = o3d.geometry.PointCloud()
        self.init_map_and_pose()
        self.log_queue = log_queue
        self.mapping_step = 0
        print(f"[Mapping] Mapping module initialized")

    def init_map_and_pose(self):
        # configs
        self.map_size = self.args.map_size
        self.map_resolution = self.args.map_resolution

        # runtime variables
        self.map_origin = [0.0, 0.0]

        # helper variables
        self.map_size_px = int(self.map_size/self.map_resolution)
        self.visited_world_xy = []
        self.camera = Camera(self.args, no_init_pose=True)

        # single maps
        self.explored_map = np.zeros((self.map_size_px, self.map_size_px))
        self.obstacle_map = np.zeros((self.map_size_px, self.map_size_px))
        self.visited_vis = np.zeros((self.map_size_px, self.map_size_px))
        self.goal_map = np.zeros((self.map_size_px, self.map_size_px))
        self.previous_goal_map = np.zeros((self.map_size_px, self.map_size_px))
        self.similarity_obj_map = np.zeros((self.map_size_px, self.map_size_px))
        self.similarity_img_map = np.zeros((self.map_size_px, self.map_size_px))
        self.distance_to_goal_map = np.zeros((self.map_size_px, self.map_size_px))
        self.height_map = np.zeros((self.map_size_px, self.map_size_px))
        self.gradient_map = np.zeros((self.map_size_px, self.map_size_px))

        self.point_sum = o3d.geometry.PointCloud()
        self.all_points = np.zeros((0, 3))
        self.all_points_colors = np.zeros((0, 3))
        self.map_points = np.zeros((0, 3))
        self.map_points_colors = np.zeros((0, 3))
    
    def reset(self):
        print("[mapping] resetting...")
        self.init_map_and_pose()
        self.mapping_step = 0

    def update_all_maps(
        self,
        depth_dict,
        image_rgb_dict,
        image_aligned_dict,
        body_rotation,
        body_position,
        hfov_dict,
        camera_tfs,
        robot_height,
        primary_camera=None,
        mapping_cameras=None,
    ):
        # get body pose
        body_pose = self.camera.get_pose_agent(
            position=body_position,
            quat_xyzw=body_rotation
        )
        body_position_agent = body_pose[:3, 3]
        body_rotation_euler = R.from_matrix(body_pose[:3, :3]).as_euler("ZYX", degrees=True)
        self.map_origin = body_position_agent[:2]
        # update map pose
        pose_x, pose_y = project_to_map(body_position_agent, map_size=self.map_size, map_resolution=self.map_resolution, map_origin=self.map_origin)
        self.current_map_pose = [pose_x, pose_y]
        self.visited_world_xy.append(body_position_agent[:2].copy())
        self.visited_vis = self._build_visited_vis()

        if mapping_cameras is None or len(mapping_cameras) == 0:
            mapping_cameras = list(depth_dict.keys())
        if primary_camera is None or primary_camera not in mapping_cameras:
            primary_camera = mapping_cameras[0] if len(mapping_cameras) > 0 else None

        current_frame_pcd = o3d.geometry.PointCloud()
        camera_pose_primary = body_pose
        primary_rgb = None
        primary_depth = None
        primary_hfov = None

        for cam_name in mapping_cameras:
            depth = depth_dict.get(cam_name)
            image_rgb = image_rgb_dict.get(cam_name)
            if depth is None or image_rgb is None:
                continue
            image_aligned = image_aligned_dict.get(cam_name, image_rgb)
            hfov = hfov_dict.get(cam_name) if isinstance(hfov_dict, dict) else None
            # Without hfov the camera intrinsics are undefined; skip rather
            # than crashing the whole mapping subprocess. Termination frames
            # legitimately arrive without hfov set, so this is expected.
            if hfov is None:
                continue

            if cam_name == primary_camera:
                primary_rgb = image_rgb
                primary_depth = depth
                primary_hfov = hfov

            if cam_name in camera_tfs:
                tf = camera_tfs[cam_name]
                child_frame = tf.get("child_frame_id", "") or ""
                trans = tf.get("transform").get("translation")
                rot = tf.get("transform").get("rotation")
                T_body_cam = self.camera.parse_pose(
                    position=[trans.get(i) for i in ["x", "y", "z"]],
                    quat_xyzw=[rot.get(i) for i in ["x", "y", "z", "w"]],
                )
                camera_pose = self.camera.get_pose_agent(
                    position=body_position,
                    quat_xyzw=body_rotation,
                    T_body_cam=T_body_cam,
                    backend=self.args.backend,
                    child_frame_id=child_frame,
                )
            else:
                camera_pose = body_pose

            self.camera.set_camera_matrix(depth.shape[1], depth.shape[0], hfov)
            frame_pcd = build_full_scene_pcd(depth, image_aligned, hfov, min_depth=self.args.min_depth, max_depth=self.args.max_depth, voxel_size=self.args.map_voxel_size)
            frame_pcd.transform(camera_pose)
            current_frame_pcd += frame_pcd

            if cam_name == primary_camera:
                camera_pose_primary = camera_pose

            # self.log_queue.put({
            #     'type': 'tf',
            #     'channel_name': f'robot_tf_camera/{cam_name}',
            #     'pose': camera_pose,
            #     'parent_frame_id': 'world',
            #     'child_frame_id': cam_name,
            # })

        if primary_depth is not None and primary_hfov is not None:
            self.camera.set_camera_matrix(primary_depth.shape[1], primary_depth.shape[0], primary_hfov)

        if len(current_frame_pcd.points) == 0:
            # Empty frame (e.g. all cameras dropped due to missing hfov).
            # Still advance mapping_step so agent_process_func, which is
            # gated on mapping_step > 0, can proceed instead of dead-locking
            # for the whole episode while we wait for valid frames.
            self.mapping_step += 1
            return {
                "mapping_step": self.mapping_step,
                "camera": self.camera,
                "camera_pose": camera_pose_primary,
                "body_pose": body_pose,
            }


        current_frame_points_shared = np.zeros((int(3e5), 3))
        current_frame_points_len = min(len(current_frame_pcd.points), int(3e5))
        current_frame_points_shared[:current_frame_points_len] = np.asarray(current_frame_pcd.points)[:current_frame_points_len]
        if len(current_frame_pcd.points)>int(3e5):
            print(f"[WARNING] not enough memory for current_frame_points, got {len(current_frame_pcd.points)} points")

        self.point_sum += self.remove_ceiling_points(current_frame_pcd, body_position_agent)
        if self.mapping_step % 30 == 0:
            self.point_sum = self.point_sum.voxel_down_sample(self.args.map_voxel_size)
        self.all_points = np.asarray(self.point_sum.points)
        self.all_points_colors = np.asarray(self.point_sum.colors)

        # build height map and gradient map
        dialate_gradient_map = 0
        if self.args.motion_planner=="fmm" and self.args.backend == "tiamat":
            dialate_gradient_map = int(0.5/self.map_resolution)
        self.height_map, self.gradient_map, self.obstacle_map, self.explored_map, self.map_points, self.map_points_colors = create_global_height_map(
            self.all_points,
            self.all_points_colors,
            body_position_agent[2],
            robot_height,
            self.map_size_px,
            self.map_resolution,
            self.map_origin,
            self.args.GRADIENT_THRESHOLD,
            dialate_gradient_map
        )
        # np.savez(
        #     f"dump/mapping.npz",
        #     all_points=self.all_points,
        #     all_points_colors=self.all_points_colors,
        #     body_position=body_position,
        #     robot_height=self.args.ROBOT_HEIGHT,
        #     map_size_px=self.map_size_px,
        #     map_resolution=self.map_resolution,
        #     map_origin=self.map_origin,
        #     gradient_threshold=self.args.GRADIENT_THRESHOLD,
        #     dialate_gradient_map=dialate_gradient_map,
        # )
        height_map_vis = self.height_map.copy()
        height_map_vis[height_map_vis<-100] = 0
        self.global_height_image = get_pyplot_as_numpy_img(height_map_vis[:, ::-1])
        self.global_gradient_image = get_pyplot_as_numpy_img(self.gradient_map[:, ::-1], cmap='hot')
        self.mapping_step += 1

        if self.map_points.shape[0]>int(1e6):
            print(f"[WARNING] not enough memory for all_points, got {len(self.all_points)} points")
        all_points_len = min(self.map_points.shape[0], int(1e6))
        all_points_shared = np.zeros((int(1e6), 3))
        all_points_colors_shared = np.zeros((int(1e6), 3))
        all_points_shared[:all_points_len] = np.asarray(self.map_points)[:all_points_len]
        all_points_colors_shared[:all_points_len] = np.asarray(self.map_points_colors)[:all_points_len]
        
        bev_rgb_map = get_bev_rgb_map(self.map_points, self.map_points_colors, self.args.map_resolution, self.map_origin, self.map_size_px)
        obstacle_map_vis = np.ones((self.map_size_px, self.map_size_px, 3))
        obstacle_map_vis[self.obstacle_map==1] = 0.5
        fig = generate_prompt_image(obstacle_map_vis, None, [], self.current_map_pose, body_pose, [], [], bg_colormap='Greys_r')
        semantic_map_vis = convert_fig(fig)[0][:, :, :3]
        vis_grid = [
            {
                "type": "text",
                "args": text_args,
                "text": f"mapping step: {self.mapping_step}"
            },
            {
                "type": "text",
                "args": text_args,
                "text": f"cam pos: {[round(x, 2) for x in body_position_agent]} rot: {[round(x, 2) for x in body_rotation_euler]}"
            },
            {
                "type": "image_row",
                "height": self.map_size_px,
                "image": [
                    ["rgb image", primary_rgb],
                    ["semantic map", semantic_map_vis],
                    ["bev rgb map", bev_rgb_map[:,::-1]],
                ],
            },
            {
                "type": "image_row",
                "height": self.map_size_px,
                "image": [
                    ["height map", self.global_height_image],
                    ["height gradient", self.global_gradient_image],
                ],
            },
        ]
        vis_image = render_grid(vis_grid)

        if self.args.foxglove and self.log_queue is not None:
            self.log_queue.put({
                "type": "point_cloud",
                "channel_name": "map_points",
                "points": self.map_points,
                "color": self.map_points_colors,
                "frame_id": "world"
            })
            self.log_queue.put({
                "type": "point_cloud",
                "channel_name": "current_points",
                "points": np.asarray(current_frame_pcd.points),
                "color": np.asarray(current_frame_pcd.colors),
                "frame_id": "world"
            })
            self.log_queue.put({
                'type': 'tf',
                'channel_name': 'robot_tf_camera',
                'pose': camera_pose_primary,
                'parent_frame_id': 'world',
                'child_frame_id': 'camera',
            })
            self.log_queue.put({
                'type': 'tf',
                'channel_name': 'robot_tf_body',
                'pose': body_pose,
                'parent_frame_id': 'world',
                'child_frame_id': 'body',
            })
            self.log_queue.put({
                "type": "json",
                "channel_name": "mapping_info",
                "json": {
                    "mapping_step": self.mapping_step,
                    "sim_pos": body_position_agent,
                    "sim_rot": R.from_quat(body_rotation).as_euler("ZYX", degrees=True),
                    "camera_pos": camera_pose_primary[:3, 3],
                    "camera_rot": R.from_matrix(camera_pose_primary[:3, :3]).as_euler("ZYX", degrees=True),
                    "body_pos": body_pose[:3, 3],
                    "body_rot": R.from_matrix(body_pose[:3, :3]).as_euler("ZYX", degrees=True),
                }
            })

        img_dir = f"{self.args.dump_location}/{self.args.exp_name}/"
        os.makedirs(img_dir, exist_ok=True)
        cv2.imwrite(f'{img_dir}current_map_{agent_index(self.args)}.png', vis_image[:, :, ::-1])

        return {
            "mapping_step": self.mapping_step,
            "camera": self.camera,
            "camera_pose": camera_pose_primary,
            "body_pose": body_pose,
            "explored_map": self.explored_map,
            "obstacle_map": self.obstacle_map,
            "visited_vis": self.visited_vis,
            "goal_map": self.goal_map,
            "previous_goal_map": self.previous_goal_map,
            "similarity_obj_map": self.similarity_obj_map,
            "similarity_img_map": self.similarity_img_map,
            "distance_to_goal_map": self.distance_to_goal_map,
            "height_map": self.height_map,
            "gradient_map": self.gradient_map,
            "bev_rgb_map": bev_rgb_map,
            "all_points": all_points_shared,
            "all_points_colors": all_points_colors_shared,
            "all_points_len": all_points_len,
            "current_frame_points": current_frame_points_shared,
            "current_frame_points_len": current_frame_points_len,
            "current_map_pose": self.current_map_pose,
            "map_size": self.map_size,
            "map_resolution": self.map_resolution,
            "map_origin": self.map_origin,
            "mapping_vis_frames": vis_image,
        }

    def _world_xy_to_map(self, xy):
        coords = np.floor(
            (np.asarray(xy, dtype=np.float64) - np.asarray(self.map_origin, dtype=np.float64) + 0.5 * self.map_size)
            / self.map_resolution
        ).astype(int)
        valid = (
            0 <= coords[0] < self.map_size_px
            and 0 <= coords[1] < self.map_size_px
        )
        coords = np.clip(coords, 0, self.map_size_px - 1)
        return coords, valid

    def _build_visited_vis(self):
        visited_vis = np.zeros((self.map_size_px, self.map_size_px), dtype=np.uint8)
        if len(self.visited_world_xy) < 2:
            return visited_vis
        projected = [self._world_xy_to_map(xy) for xy in self.visited_world_xy]
        for (start, start_valid), (end, end_valid) in zip(projected[:-1], projected[1:]):
            if not (start_valid or end_valid):
                continue
            cv2.line(visited_vis, (start[1], start[0]), (end[1], end[0]), color=1, thickness=2)
        return visited_vis

    # -------------------------------------------------------------------------
    #  Get Map Utilities
    # -------------------------------------------------------------------------
    def remove_ceiling_points(self, current_frame_pcd, body_position_agent):
        points = np.asarray(current_frame_pcd.points)
        colors = np.asarray(current_frame_pcd.colors)

        mask = (get_pcd_height(points) <= body_position_agent[2] + 0.1)

        points_filtered = points[mask]
        colors_filtered = colors[mask]
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_filtered)
        pcd.colors = o3d.utility.Vector3dVector(colors_filtered)

        return pcd

## -------------------------------------------------------------------------

def create_global_height_map(
    point_cloud,
    point_colors,
    camera_height,
    robot_height,
    map_size_px,
    map_resolution,
    map_origin,
    gradient_threshold,
    dialate_gradient_map=0,
    debug=False
):
    '''
    Create a height mask, starting frmo the min height
    
    Input:
        - point_cloud: numpy array of shape (N, 3) where N is the number 
            of points, and each point is (x, y, z)
        - camera_height: the coordinate along the up axis of the camera
        - robot_height: the height different between the feet and the camera
    Output:
        - height_map: a 2D numpy array representing the height map, 
            where each cell corresponds to the height at that grid location
        - gradient_map: the gradient of the height map, 
            which can be used for further analysis or visualization (all 
            positive value)
    '''
    def generate_kernels():
        """
        Generate 4 different 3x3 kernels where each has one 1 and one -1 at opposite ends.

        Returns:
            np.ndarray: An array of shape (4, 3, 3) containing the four kernels.
        """
        kernels = np.zeros((4, 3, 3))  # Initialize 4 kernels with zeros
        
        positions = [((0, 0), (2, 2)),  # Top-left to bottom-right
                    ((0, 2), (2, 0)),  # Top-right to bottom-left
                    ((0, 1), (2, 1)),  # Top-center to bottom-center
                    ((1, 0), (1, 2))]  # Middle-left to middle-right

        for i, (pos1, pos2) in enumerate(positions):
            kernels[i, pos1[0], pos1[1]] = 1   # Set 1 at one end
            # kernels[i, 1, 1] = 1   # Set 1 at one end
            kernels[i, pos2[0], pos2[1]] = -1  # Set -1 at the opposite end
        
        return kernels

    """create global height map"""

    # filter out points that are not in the map
    mask = get_valid_mask(point_cloud, map_size_px*map_resolution, map_origin)
    valid_points = point_cloud[mask]
    valid_colors = point_colors[mask]

    # unexplored area mask
    x_coords, y_coords = project_to_map(valid_points, map_size=map_size_px*map_resolution, map_resolution=map_resolution, map_origin=map_origin)
    explored_map = np.zeros((map_size_px, map_size_px),dtype=np.uint8)
    explored_map[x_coords, y_coords] = 1.0
    explored_map = cv2.morphologyEx(explored_map, cv2.MORPH_CLOSE, np.ones((3,3)))

    # filter out points that are not in the height range
    height_min = camera_height - robot_height - 0.5
    height_max = camera_height + 0.3
    mask = (get_pcd_height(valid_points) >= height_min) & (get_pcd_height(valid_points) <= height_max)
    valid_points = valid_points[mask]
    valid_colors = valid_colors[mask]
    # sort points by height
    sorted_indices = np.argsort(get_pcd_height(valid_points)) # ascending order
    valid_colors = valid_colors[sorted_indices]
    valid_points = valid_points[sorted_indices]

    # project points to height map
    x_coords, y_coords = project_to_map(valid_points, map_size=map_size_px*map_resolution, map_resolution=map_resolution, map_origin=map_origin)
    height_map = np.ones((map_size_px, map_size_px))*(-1000.0)
    height_map[x_coords, y_coords] = get_pcd_height(valid_points)
    min_height_map = height_map.copy()
    
    # filling in holes in height map
    height_map = cv2.morphologyEx(height_map, cv2.MORPH_CLOSE, np.ones((3,3)))
    # explored_map = cv2.dilate(explored_map, np.ones((2, 2)))
    
    # try to remove the edge between explored and unexplored area in gradient map
    # the idea is to dialate the height map, calculate the gradient,
    # and then set the gradient of the unexplored area to 0
    dialated_height_map = cv2.dilate(height_map, np.ones((3, 3)))
    
    # to keep gradient of obstacle edge, we outline the edge with lowest height points
    # height_edge = cv2.Canny((dialated_height_map.clip(min=-100,max=100)+100).astype(np.uint8), 50, 255)
    # min_height_map = np.ones((map_size_px, map_size_px))*(-1000.0)
    # min_height_map[x_coords, y_coords] = get_pcd_height(valid_points[::-1])
    # min_height_map = cv2.dilate(min_height_map, np.ones((3, 3)))
    # dialated_height_map[height_edge == 255] = min_height_map[height_edge == 255]

    # hand desgined gradient kernel that has physical unit
    kernels = generate_kernels()
    filtered_img = []
    for kernel in kernels:
        img = cv2.filter2D(src=dialated_height_map, ddepth=-1, kernel=kernel)
        filtered_img.append(img)
    filtered_img = np.stack(filtered_img)  # Shape: (4, height, width)
    # take the max across the 4 kernels to get the final gradient map
    gradient_map = np.max(np.abs(filtered_img), axis=0)
    
    # set the gradient of the unexplored area to zero
    gradient_map[explored_map == 0] = 0
    
    if dialate_gradient_map > 0:
        gradient_map = cv2.dilate(gradient_map, np.ones((dialate_gradient_map, dialate_gradient_map)))

    # calculate obstacle map
    obstacle_map = (gradient_map > gradient_threshold).astype(np.uint8)
    
    if debug:
        return height_map, gradient_map, obstacle_map, explored_map, valid_points, valid_colors, min_height_map
    else:
        return height_map, gradient_map, obstacle_map, explored_map, valid_points, valid_colors


def merge_map(args, current_map_pose, 
              frontier_edge_map, obstacle_map, visited_vis, explored_map, goal_map, collision_map, collision_map_final,
              update_occupancy_map=False, update_traversible_map=False, update_semantic_map=False):
    """Merge maps into occupancy map and visualization map"""
    map_size_px = frontier_edge_map.shape[0]
    if args.backend == "real_world":
        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT,(5, 5))
        kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5, 5))
    else:
        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT,(3, 3))
        kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3, 3))
    if args.motion_planner == "fmm":
        # obstacle_mask = obstacle_map==1
        obstacle_mask = cv2.dilate(obstacle_map.astype('uint8'), kernel_ellipse) == 1
        if args.temporal_collision:
            collision_mask = cv2.dilate(collision_map_final, kernel_rect) == 1
        else:
            collision_mask = cv2.dilate(collision_map, kernel_rect) == 1
        goal_mask = cv2.dilate(goal_map, kernel_ellipse) == 1
    else:
        obstacle_mask = obstacle_map==1
        if args.temporal_collision:
            collision_mask = collision_map_final==1
        else:
            collision_mask = collision_map==1
        goal_mask = goal_map==1
    visited_mask = cv2.dilate(visited_vis, kernel_ellipse) == 1
    explored_mask = explored_map == 1
    start_x, start_y = current_map_pose
    start_mask = np.zeros((map_size_px, map_size_px), dtype=bool)
    start_padding = int(0.4/args.map_resolution/2)
    start_mask[start_x - start_padding:start_x + start_padding, start_y - start_padding:start_y + start_padding] = 1
    frontier_edge_mask = frontier_edge_map > 0

    occupancy_map = None
    traversible_map = None
    semantic_map = None
    
    if update_occupancy_map:
        # occupancy map: 0 - unexplored, 1 - obstacle, 2 - free
        occupancy_map = np.zeros((map_size_px, map_size_px))
        occupancy_map[explored_mask] = 2
        occupancy_map[obstacle_mask] = 1

    if update_traversible_map:
        # traversible map: 0 - obstacle, 1 - free space
        # traversible_map = np.ones((map_size_px, map_size_px))
        # traversible_map[explored_mask] = 1
        traversible_map = obstacle_mask == 0
        traversible_map[visited_mask] = 1
        traversible_map[collision_mask] = 0
        traversible_map[start_mask] = 1
        traversible_map = traversible_map.astype(np.double)
    if update_semantic_map:
        # semantic map: 0 - unexplored, 1 - obstacle, 2 - free
        # 3 - target edge, 4 - goal, 5 - collision
        semantic_map = np.zeros((map_size_px, map_size_px))
        semantic_map[explored_mask] = 2
        semantic_map[obstacle_mask] = 1
        semantic_map[visited_mask] = 3
        semantic_map[frontier_edge_mask] = 4
        semantic_map[goal_mask] = 5
        semantic_map[collision_mask] = 6

    return occupancy_map, traversible_map, semantic_map


def get_bev_rgb_map(points, colors, map_resolution, map_origin, map_size_px):
    global_rgb_map = np.ones((map_size_px, map_size_px, 3))

    sorted_indices = np.argsort(get_pcd_height(points)) # ascending order of height
    sorted_points = points[sorted_indices]
    sorted_colors = colors[sorted_indices]
    
    x_coords, y_coords, colors_filtered = project_to_map(sorted_points, colors=sorted_colors, map_size=map_size_px*map_resolution, map_resolution=map_resolution, map_origin=map_origin)
    global_rgb_map[x_coords, y_coords] = colors_filtered # higher point color will replace the lower ones
    
    global_rgb_map = (global_rgb_map * 255).astype(np.uint8)
    global_rgb_map = global_rgb_map[::-1] # flip the image to match the habitat coordinate system
    return global_rgb_map

def build_full_scene_pcd(depth, image, hfov, min_depth=0.0, max_depth=10000.0, voxel_size=0.05):
     # check depth and rgb size alignment
    if depth.shape != image.shape[:2]:
        raise ValueError("Depth and RGB images are of different sizes and not aligned!")
    
    height, width = depth.shape

    cx = width / 2.
    cy = height / 2.
    fx = (width / 2.) / np.tan(np.deg2rad(hfov / 2.))

    x = np.arange(0, width, 1.0)
    y = np.arange(0, height, 1.0)
    u, v = np.meshgrid(x, y)
    
    # Apply the mask, and unprojection is done only on the valid points
    valid_mask = depth > min_depth
    valid_mask *= depth < max_depth
    masked_depth = depth[valid_mask]
    u = u[valid_mask]
    v = v[valid_mask]

    # Convert to 3D coordinates
    x = (u - cx) * masked_depth / fx
    y = (v - cy) * masked_depth / fx
    z = masked_depth
    # Stack x, y, z coordinates into a 3D point cloud
    points = np.stack((x, y, z), axis=-1)
    points = points.reshape(-1, 3)
    
    color_mask = np.repeat(valid_mask[:, :, np.newaxis], 3, axis=2)
    image_flat = image[color_mask].reshape(-1, 3)  # Flatten the image array for easier indexing
    colors = image_flat / 255.0  # Normalize the colors

    # ymask = points[:,0] < 1000
    # points = points[ymask]
    # colors = colors[ymask]

    # convert to agent frame
    # opencv: x(right), y(down), z(forward)
    # agent: x (forward), y (left), z (up)
    rotation_matrix = np.array([[0, 0, 1],
                                [-1, 0, 0],
                                [0, -1, 0]])
    points = rotation_matrix @ points.T
    points = points.T

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    camera_object_pcd = pcd.voxel_down_sample(voxel_size)

    return camera_object_pcd



def detect_frontier(explored_map, obstacle_map, current_pose, threshold_point, visited_mask=None, max_num=5):
    # ------------------------------------------------------------------
    ##### Get the frontier map and score
    # ------------------------------------------------------------------
    map_size_px = explored_map.shape[0]
    edge_map = np.zeros((map_size_px, map_size_px))
    
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(2, 2))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(3, 3)) # old version
    obstacle_map = cv2.dilate(obstacle_map.astype('uint8'), kernel)
        
    kernel = np.ones((5, 5), dtype=np.uint8)
    # show_ex = cv2.inRange(explored_map,0.1,1) # old code, some times buggy
    show_ex = (explored_map == 1).astype(np.uint8)
    free_map = cv2.morphologyEx(show_ex, cv2.MORPH_CLOSE, kernel)
    contours,_=cv2.findContours(free_map, cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    if len(contours)>0:
        contour = max(contours, key = cv2.contourArea)
        cv2.drawContours(edge_map,contour,-1,1,1)

    # clear the boundary
    edge_map[0:2, 0:map_size_px]=0.0
    edge_map[map_size_px-2:map_size_px, 0:map_size_px-1]=0.0
    edge_map[0:map_size_px, 0:2]=0.0
    edge_map[0:map_size_px, map_size_px-2:map_size_px]=0.0

    target_edge = edge_map - obstacle_map
    
    # clear the visited area
    kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT,(16, 16))
    visited_mask = cv2.dilate(visited_mask, kernel_rect) == 1
    target_edge[visited_mask] == 0.0
    target_edge = target_edge - visited_mask.astype(np.float32)
    
    target_edge[target_edge>0.8]=1.0
    target_edge[target_edge!=1.0]=0.0

    img_label, num = measure.label(target_edge, connectivity=2, return_num=True)
    props = measure.regionprops(img_label)

    # selem = skimage.morphology.disk(1)
    obstacle_map[current_pose[0], current_pose[1]] = 0
    # traversible = 1 - traversible
    # planner = FMMPlanner(traversible)
    # goal_pose_map = np.zeros((obstacle_map.shape))
    # goal_pose_map[current_pose[0], current_pose[1]] = 1
    # planner.set_multi_goal(goal_pose_map)

    Goal_edge = np.zeros((img_label.shape[0], img_label.shape[1]))
    Goal_point = []
    Goal_cost_list = []
    dict_cost = {}
    for i in range(0, len(props)):

        if props[i].area > threshold_point:
            # dict_cost[i] = planner.fmm_dist[int(props[i].centroid[0]), int(props[i].centroid[1])]
            dict_cost[i] = props[i].area

    if dict_cost:
        dict_cost = sorted(dict_cost.items(), key=lambda x: x[1], reverse=False)

        for i, (key, value) in enumerate(dict_cost):
            # if value == planner.fmm_dist.max():
            #     continue
            Goal_edge[img_label == key + 1] = i + 1
            Goal_point.append([int(props[key].centroid[0]), int(props[key].centroid[1])])
            Goal_cost_list.append(value)
            if i == max_num:
                break

    return  Goal_cost_list, Goal_edge, Goal_point
