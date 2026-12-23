from matplotlib import pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import textwrap
import base64
import io
from scipy.spatial.transform import Rotation as R
from utils.camera import project_to_map
tokenizer_cache = {}
def get_token_ids(model_name, token_list):
    from transformers import AutoTokenizer
    if not model_name in tokenizer_cache.keys():
        tokenizer_cache['model_name'] = AutoTokenizer.from_pretrained(model_name)
    tokenizer = tokenizer_cache['model_name']
    ids = tokenizer(''.join(token_list), add_special_tokens=False)["input_ids"]
    return ids

def convert_fig(fig):
    try:
        with io.BytesIO() as raw:
            fig.savefig(raw, format='raw')
            np_img = np.reshape(np.frombuffer(raw.getvalue(), dtype=np.uint8),
                                (int(fig.bbox.bounds[3]), int(fig.bbox.bounds[2]), -1))
        with io.BytesIO() as jpeg:
            fig.savefig(jpeg, format='jpg')
            jpg_img = jpeg.getvalue()
        return np_img, jpg_img
    finally:
        plt.close(fig)

def get_arrow_points(pos, origin, size=20):
    x, y, o = pos
    pt1 = (int(x) + origin[0], int(y) + origin[1])
    pt2 = (int(x + size / 1.5 * np.cos(o + np.pi * 4 / 3)) + origin[0],
        int(y + size / 1.5 * np.sin(o + np.pi * 4 / 3)) + origin[1])
    pt3 = (int(x + size * np.cos(o)) + origin[0],
        int(y + size * np.sin(o)) + origin[1])
    pt4 = (int(x + size / 1.5 * np.cos(o - np.pi * 4 / 3)) + origin[0],
        int(y + size / 1.5 * np.sin(o - np.pi * 4 / 3)) + origin[1])
    return np.array([pt1, pt2, pt3, pt4])


def generate_prompt_image(background_map, occupancy_map, objects, current_grid_pose, camera_matrix_T, frontiers, frontier_ids = None, goal_map = None, planned_path = None, gt_objects = True, map_resolution = None, map_origin = None, dark_background = True, bg_colormap = 'inferno', frontier_scores = None):
    fig = plt.figure(figsize=(8,8),dpi=896/8)
    map_size_px = background_map.shape[0]

    # Right after a reset, body_pose can be an all-zero matrix before the
    # first mapping update lands; R.from_matrix would crash with
    # "Non-positive determinant". Skip the rotation extraction in that case.
    rot = camera_matrix_T[:3, :3]
    if not np.isfinite(rot).all() or abs(np.linalg.det(rot)) < 1e-6:
        relative_angle = 0.0
    else:
        relative_angle = R.from_matrix(rot).as_euler('ZYX', degrees=True)[0]
    agent_pose = (current_grid_pose[0], current_grid_pose[1], np.deg2rad(relative_angle))

    # min_h_norm = camera_matrix_T[1][0] - 0.5
    # max_h_norm = camera_matrix_T[1][0] + 2.0
    # background_map = (background_map - min_h_norm) / (max_h_norm - min_h_norm + 1e-6)
    # background_map = np.clip(background_map, 0, 1) * 255
    # background_map = background_map.astype(np.uint8)

    if dark_background:
        plt.style.use('dark_background')
    plt.gcf().clf()
    ax = plt.gca()
    ax.imshow(background_map[:,::-1], cmap=bg_colormap, origin='lower')

    # plot occupancy
    if occupancy_map is not None:
        occupancy_map_vis = np.zeros([occupancy_map.shape[0], occupancy_map.shape[1],4])
        occupancy_map_vis[:,:,3][occupancy_map==0]=0
        occupancy_map_vis[:,:,3][occupancy_map==1]=0.5
        occupancy_map_vis[:,:,3][occupancy_map==2]=0.25
        ax.imshow(occupancy_map_vis[:,::-1], origin='lower')

    # overlap goal map
    if goal_map is not None:
        goal_map_mask = np.ma.masked_where(goal_map == 0, goal_map)
        ax.imshow(goal_map_mask.T, cmap='plasma', alpha=0.5, origin='lower')
        goal_pos = np.argwhere(goal_map == 1).mean(axis=0)
        ax.plot(map_size_px-goal_pos[1], goal_pos[0], 'o', markersize=5, color='red')
        ax.add_patch(plt.Circle((map_size_px-goal_pos[1], goal_pos[0]), 12, color='green', fill=False, linewidth=4))

    # plot planned path
    if planned_path is not None:
        # dash line
        ax.plot(map_size_px-planned_path[:, 1], planned_path[:, 0], color='green', linewidth=5, linestyle='-')


    # plot objects
    if objects is not None:
        if gt_objects:
            # for gt sg objects
            for obj in objects:
                x, y = obj['center']
                if x < 0 or x >= map_size_px or y < 0 or y >= map_size_px:
                    continue
                obj_name = obj['caption']
                ax.text(map_size_px-y, x, obj_name, color='white', fontsize=7, ha='center', va='center', bbox=dict(facecolor='black', alpha=0.6, pad=0.5, edgecolor='none'))
        else:
            for obj in objects:
                points = np.asarray(obj['pcd'].points)
                center = points.mean(axis=0)
                x, y = project_to_map(center, map_size=map_size_px, map_resolution=map_resolution, map_origin=map_origin)
                obj_name = obj['caption']
                ax.text(map_size_px-y, x, obj_name, color='white', fontsize=7, ha='center', va='center', bbox=dict(facecolor='black', alpha=0.6, pad=0.5, edgecolor='none'))


    # plot agent arrow
    agent_arrow_points = get_arrow_points(agent_pose, [0,0], size=8).T
    plt.plot(map_size_px-agent_pose[1], agent_pose[0], 'o', markersize=20, fillstyle='full', color='blue')
    plt.fill(map_size_px-agent_arrow_points[1], agent_arrow_points[0], c='white', zorder=30)

    # debug:
    # plot point at (10, 50)
    plt.scatter(map_size_px-50, 10, color='red', s=50)
    # zero degree points to right
    # 45 degree points to bottom right
    # agent_arrow_points = get_arrow_points([100,100,0], [0,0], size=6).T
    # plt.fill(map_size_px-agent_arrow_points[1], agent_arrow_points[0], c='b', zorder=10)
    # agent_arrow_points = get_arrow_points([100,200,np.deg2rad(45)], [0,0], size=6).T
    # plt.fill(map_size_px-agent_arrow_points[1], agent_arrow_points[0], c='b', zorder=10)

    # plot frontier positions
    if frontier_ids is None:
        frontier_ids = [i for i in range(len(frontiers))]
    score_values = None
    if isinstance(frontier_scores, dict):
        score_values = frontier_scores.get("final", frontier_scores.get("baseline", None))
    elif frontier_scores is not None:
        score_values = frontier_scores
    for id, frontier in zip(frontier_ids, frontiers):
        plot_x = map_size_px - frontier[1]
        plot_y = frontier[0]
        plt.plot(
            plot_x,
            plot_y,
            'o',
            markersize=20,
            fillstyle='full',
            markerfacecolor='black',
            markeredgecolor='white',
            markeredgewidth=2,
        )
        plt.text(plot_x, plot_y, f"{id}", horizontalalignment='center', verticalalignment='center', color='white', weight='bold', fontsize=12)
        if score_values is not None and id < len(score_values):
            score_text = f"{float(score_values[id]):.2f}"
            score = plt.text(plot_x, plot_y - 18, score_text, horizontalalignment='center', verticalalignment='center', color='black', weight='bold', fontsize=8)
            score.set_path_effects([path_effects.withStroke(linewidth=2, foreground='white')])
    
    ax.axis('off')
    fig.tight_layout(pad=0)
    return fig

def generate_prompts(img_path, frontiers, target, img_base64=True):
    text_prompt1 = textwrap.dedent(f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating {len(frontiers)} navigation waypoints. Your task is to evaluate all waypoints and select the one that best facilitates your mission.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint located well connected, offering good future exploration options? Or is it in a dead end?

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Navigation Data]**
    """)
    text_prompt2 = textwrap.dedent(f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Blue Numbers:** Waypoints to Evaluate
        
        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, which waypoint is the best strategic selection to find the "{target}"?
        
        you MUST answer with a single number corresponding to the optimal waypoint. 
    """)
    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]


def generate_prompts(img_path, frontiers, target, img_base64=True):
    text_prompt1 = textwrap.dedent(f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating {len(frontiers)} navigation waypoints. Your task is to evaluate all waypoints and select the one that best facilitates your mission.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint located well connected, offering good future exploration options? Or is it in a dead end?

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Navigation Data]**
    """)
    text_prompt2 = textwrap.dedent(f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Green Numbers:** Waypoints to Evaluate
        
        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, which waypoint is the best strategic selection to find the "{target}"?
        
        you MUST answer with a single number corresponding to the optimal waypoint. 
    """)
    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]

def generate_coord_prompts(img_path, frontiers, target, img_base64=True):
    fl = "\n".join(f"{coord}: ({i})" for i, coord in sorted(enumerate(frontiers), key=lambda item: item[1]))
    text_prompt1 = textwrap.dedent(
        f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating {len(frontiers)} navigation waypoints. Your task is to evaluate all waypoints and select the one that best facilitates your mission.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint located well connected, offering good future exploration options? Or is it in a dead end?
        4.  **Ease of Access:** Is the waypoint close to your current position and direction? Prioritizing nearby waypoints would help you avoid needless backtracking.

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Navigation Height Map]**
        """)
    text_prompt2 = textwrap.dedent(
        f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Green Numbers:** Waypoint Labels
        {fl}
                                   
        
        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, which waypoint is the best strategic selection to find the "{target}"?

        you MUST answer with a single number label corresponding to the optimal waypoint. 
        """)
    #        
#        Think carefully, and confirm your answer with the EXACT following format so the robot can understand: "I choose the waypoint at [x,y] with id <id>"
    #         -  **Efficiency Value:** Is this waypoint close to many other waypoints? If so, traveling to it will position you to easily explore in the future without wasting time.

    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]

import operator
from typing import List, Tuple, Any, Callable
def generate_bearing_prompts(img_path, frontiers, target, table, img_base64=True):
    # fl = "\n".join(f"{coord}: ({i})" for i, coord in sorted(enumerate(frontiers), key=lambda item: item[1]))
    text_prompt1 = textwrap.dedent(
        f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating {len(frontiers)} navigation waypoints. Your task is to evaluate all waypoints and select the one that best facilitates your mission.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint located well connected, offering good future exploration options? Or is it in a dead end?
        4.  **Ease of Access:** Is the waypoint close to your current position and direction? Prioritizing nearby waypoints would help you avoid needless backtracking.

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Waypoint Metadata]**
        {table}

        **[Navigation Heightmap]
        """)
    text_prompt2 = textwrap.dedent(
        f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Green Numbers:** Waypoint Labels

                                   

        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, which waypoint is the best strategic selection to find the "{target}"?

        you MUST answer with a single number label corresponding to the optimal waypoint. 
        """)
    #        
#        Think carefully, and confirm your answer with the EXACT following format so the robot can understand: "I choose the waypoint at [x,y] with id <id>"
    #         -  **Efficiency Value:** Is this waypoint close to many other waypoints? If so, traveling to it will position you to easily explore in the future without wasting time.

    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]
# these two are standard, should work for both agent and trajectory

def angles_to_clock_notation(relative_angles_rad):
    """
    Converts a list of relative angles in radians to clock face notation strings.

    Args:
        relative_angles_rad (list or np.ndarray): A list of relative angles in
                                                  radians (range [-pi, pi]).
    Returns:
        list: A list of formatted strings (e.g., "12 o'clock", "3 o'clock").
    """
    clock_notations = []
    for angle_rad in relative_angles_rad:
        angle_deg_cw = (-np.rad2deg(angle_rad) + 360) % 360
        hour_float = angle_deg_cw / 30.
        # Round to the nearest hour
        hour = int(round(hour_float))
        # The '0' hour on a clock is '12'.
        if hour == 0:
            hour = 12
        clock_notations.append(f"{hour} o'clock")
    return clock_notations

#angles are expected to be ccw.
def angles_to_descriptive_words(relative_angles_rad: List[float]) -> List[str]:
    """
    Converts a list of relative angles in radians to descriptive word notation
    using a direct mathematical mapping.
    """
    # Define directions for an 8-point system, starting from Front and going counter-clockwise.
    DIRECTIONS = ["Front", "Front-Left", "Left", "Back-Left", "Back", 
                  "Back-Right", "Right", "Front-Right"]
    slice_size = 360/len(DIRECTIONS)
    angles_deg = np.rad2deg(relative_angles_rad)
    indices = np.round(((720+angles_deg ) % 360) / slice_size).astype(int) % len(DIRECTIONS)
    
    return [DIRECTIONS[i] for i in indices]

def format_columns_to_markdown_table(
    columns: List[Tuple[str, List[Any]]], 
    sort_by_column: str = None, 
    sort_key_lambda: Callable = None,
    sort_by_attr = None
) -> str:
    """
    Formats column-oriented data into a Markdown table, preserving column order.
    If a 'label' column is not provided, a fallback numeric one is appended.

    Args:
        columns: A list of tuples, where each tuple is (column_name, column_data_list).
        sort_by_column: The name of the column to sort the table rows by.
        sort_key_lambda: A lambda function to use as the key for sorting rows.
    
    Returns:
        A single string containing the formatted Markdown table.
    """
    if not columns:
        return ""

    headers = [name for name, data in columns]
    column_data = [data for name, data in columns]
    num_rows = len(column_data[0]) if column_data else 0

    # If 'label' column is missing, append a fallback numeric one with the same name.
    if 'label' not in headers:
        headers.append('label')
        column_data.append(list(range(num_rows)))

    rows = [list(row_tuple) for row_tuple in zip(*column_data)]

 
    if sort_by_attr is not None:
        if len(sort_by_attr) != len(rows):
            raise ValueError("Length of 'sort_by_attr' must match the number of rows.")

        # Get the indices that would sort the external attribute.
        # We pair the attribute value with its original index.
        indexed_attr = list(zip(sort_by_attr, range(len(rows))))

        # The key_func applies to the attribute value (item[0]).
        # If no lambda is given, the default is to use the value itself.
        key_func = sort_key_lambda if sort_key_lambda else lambda item: item[0]
        indexed_attr.sort(key=key_func)
        
        # Extract the original indices in their new sorted order.
        sorted_indices = [index for value, index in indexed_attr]
        
        # Reorder the final rows according to the sorted external attribute.
        rows = [rows[i] for i in sorted_indices]

    elif sort_by_column:
        if sort_by_column not in headers:
            raise ValueError(f"Sort column '{sort_by_column}' not found in headers.")
        
        sort_index = headers.index(sort_by_column)
        
        # The key_func applies to the entire row.
        key_func = sort_key_lambda if sort_key_lambda else operator.itemgetter(sort_index)
        rows.sort(key=key_func)

    header_line = f"| {' | '.join(map(str, headers))} |"
    separator_line = f"|{'|'.join(['---'] * len(headers))}|"
    data_lines = [f"| {' | '.join(map(str, r))} |" for r in rows]
    
    return "\n".join([header_line, separator_line] + data_lines)
def normalize_angles(relative_angles):
    return np.arctan2(np.sin(relative_angles), np.cos(relative_angles))
def calculate_relative_angles(agent_pose, frontiers):
    """
    Calculates the relative angle in radians from the agent's front to each frontier.

    Args:
        agent_pose (tuple): A tuple (x, y, heading_rad) representing the agent's
                            position and heading in radians. position is in ij coords. angle is measured ccw from right direction.
        frontiers (list or np.ndarray): A list of (x, y) tuples or a NumPy array
                                        of shape (N, 2) for N frontiers.

    Returns:
        np.ndarray: A 1D NumPy array of relative angles in radians, one for each
                    frontier. The range of the angles is [-pi, pi].
                    - 0 represents directly in front.
                    - +pi/2 represents directly to the left.
                    - -pi/2 represents directly to the right.
                    - +/-pi represents directly behind.
    """
    # Unpack agent's position and heading
    agent_x, agent_y, agent_heading_rad = agent_pose
    # Ensure frontiers is a NumPy array for vectorized operations
    frontiers_arr = np.array(frontiers)
    vectors = frontiers_arr - np.array([agent_x, agent_y])
    absolute_angles = np.arctan2(vectors[:, 0], vectors[:, 1])
    # Calculate the relative angle by subtracting the agent's heading
    relative_angles = absolute_angles - agent_heading_rad
    return normalize_angles(relative_angles)
#frontier_attrs is a list like []
def generate_augmented_prompts(img_path, frontier_attrs, target, sort_attrs,img_base64=True,num_label=True):
    # fl = "\n".join(f"{coord}: ({i})" for i, coord in sorted(enumerate(frontiers), key=lambda item: item[1]))
    num_frontiers = len(frontier_attrs[0][1])
    table = format_columns_to_markdown_table(frontier_attrs,sort_by_attr=sort_attrs)
    text_prompt1 = textwrap.dedent(
        f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating {num_frontiers} navigation waypoints. Your task is to evaluate all waypoints and select the one that best facilitates your mission.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint location well connected, offering good future exploration options? Or is it in a dead end?
        4.  **Ease of Access:** Is the waypoint close to your current position and direction? Prioritizing nearby waypoints would help you avoid needless backtracking.

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Waypoint Metadata]**
        {table}

        **[Navigation Heightmap]
        """)
    label_1 = "Numbers" 
    label_2 = "number"
    if not num_label:
        label_1 = "Letters"
        label_2 = "letter"
    text_prompt2 = textwrap.dedent(
        f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Green {label_1}:** Waypoint Labels

                                   

        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, which waypoint is the best strategic selection to find the "{target}"?

        you MUST answer with a single {label_2} label corresponding to the optimal waypoint. 
        """)
    #        
#        Think carefully, and confirm your answer with the EXACT following format so the robot can understand: "I choose the waypoint at [x,y] with id <id>"
    #         -  **Efficiency Value:** Is this waypoint close to many other waypoints? If so, traveling to it will position you to easily explore in the future without wasting time.

    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]
    
def generate_augmented_lpa_prompts(img_path, frontier_attrs, target, sort_attrs,frontier_idx,img_base64=True,num_label=True):
    # fl = "\n".join(f"{coord}: ({i})" for i, coord in sorted(enumerate(frontiers), key=lambda item: item[1]))
    num_frontiers = len(frontier_attrs[0][1])
    table = format_columns_to_markdown_table(frontier_attrs,sort_by_attr=sort_attrs)
    text_prompt1 = textwrap.dedent(
        f"""
        You are an intelligent robotic navigation agent. Your primary mission is to find a specific object by making efficient exploration choices.

        You are currently evaluating a navigation waypoint against {num_frontiers-1} alternatives. Your task is to carefully decide whether the given waypoint is the best option for efficiently finding the object.
        
        **Waypoint Evaluation Framework:**
        1.  **Semantic Relevance:** Does the waypoint's semantic context relate to the target object? For example, a waypoint in a "kitchen" is relevant for finding a "microwave."
        2.  **Exploration Value:** Does the path to the waypoint lead into large, unexplored (black) areas? Uncovering new space is critical if the target's location is unknown.
        3.  **Strategic Positioning:** Is the waypoint location well connected, offering good future exploration options? Or is it in a dead end?
        4.  **Ease of Access:** Is the waypoint close to your current position and direction? Prioritizing nearby waypoints would help you avoid needless backtracking.

        **[Your Mission]**
        - Find Target Object: "{target}"

        **[Waypoint Metadata]**
        {table}

        **[Navigation Heightmap]
        """)
    label_1 = "Numbers" 

    if not num_label:
        label_1 = "Letters"

    text_prompt2 = textwrap.dedent(
        f"""
        **<Map Legend>**
        - **Black Area:** Unexplored space. The target is most likely here
        - **Inferno Colormap:** Terrain height mapping
        - **Blue Arrow:** Your position
        - **Green {label_1}:** Waypoint Labels

        **[Waypoint to Assess]**
        Waypoint ({frontier_idx})                               

        **[Decision]**
        Based on your analysis of the mission, map, and semantic context, is waypoint ({frontier_idx}) the optimal choice?

        You MUST answer with either YES or NO, without excess formatting. This is to ensure the robot can understand your decision.
        """)
    #        
#        Think carefully, and confirm your answer with the EXACT following format so the robot can understand: "I choose the waypoint at [x,y] with id <id>"
    #         -  **Efficiency Value:** Is this waypoint close to many other waypoints? If so, traveling to it will position you to easily explore in the future without wasting time.

    if not isinstance(img_path, np.ndarray):
        img_url = f"data:image/jpeg;base64,{base64.b64encode(img_path).decode('utf-8')}"
    else:
        img_url = f"file://{img_path}"
        if img_base64:
            with open(img_path, "rb") as image_file:
                img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
            img_url = f"data:image/jpeg;base64,{img_base64}"
        
    return [
        {"type": "text", "text": text_prompt1},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "text", "text": text_prompt2}
    ]
import math


def request_affirmation_prob(client, full_prompt=None,content = None,model=None,T=5.0):
    """
    Makes a single API call to get the log probabilities for "Yes" and "No".
    """

    try:
        # print("--- Sending Prompt to vLLM ---")
        # print(full_prompt)
        # print("------------------------------")
        if content is None:
            content = full_prompt
        if model ==None:
            model = "google/gemma-3-4b-it"
            print("WARNING! no model specified, using gemma")
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=2,        # We only need one token
            temperature=0.1,
            logprobs=True,       # CRITICAL: This asks the server for log probabilities
            top_logprobs=20      # Ask for the top 20 most likely tokens
        )

        # --- Parsing the Response ---
        # The log probabilities for the *first generated token* are here:
        logprobs_content = response.choices[0].logprobs.content
        # print(f"message: {response.choices[0].message.content}")
        if not logprobs_content:
            print("!! ERROR: Server did not return log probabilities.")
            return None, None

        top_logprobs = logprobs_content[0].top_logprobs
        
        # Find the logprobs for "Yes" and "No", handling capitalization
        logprob_yes = -math.inf
        logprob_no = -math.inf

        # print("\n--- Top Log Probs Received ---")
        for token_info in top_logprobs:
            token_str = token_info.token
            lp = token_info.logprob
            # print(f"Token: '{token_str}', LogProb: {lp:.4f}")
            if "Yes" in token_str or "yes" in token_str or "YES" in token_str:
                if(len(token_str)==3):
                    logprob_yes = max(logprob_yes, lp) # Take the highest prob if multiple variants exist. only accept 3 core variants for the sake of 
            if "No" in token_str or "no" in token_str or "NO" in token_str:
                if(len(token_str)==2):
                    logprob_no = max(logprob_no, lp)
        # print("------------------------------")
        lpy,lpn = logprob_yes,logprob_no
        lpy = lpy / T
        lpn = lpn / T
        # return np.exp(lpy) #try to just use the raw probability.
        return float(np.exp(lpy)/(np.exp(lpn)+np.exp(lpy)))

    except Exception as e:
        print(f"!! FATAL: An API error occurred: {e}")
        return None
