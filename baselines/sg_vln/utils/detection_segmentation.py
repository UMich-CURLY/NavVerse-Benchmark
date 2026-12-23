import numpy as np
import torch
import torch.nn.functional as F
import os
import time
import torchvision
import supervision as sv
from typing import List
import time

from PIL import Image

from sg_vln.utils.model_utils import(
    get_sam_predictor,
    process_tag_classes,
    get_sam_segmentation_from_xyxy
)

from ultralytics import YOLO
from ultralytics import SAM
from groundingdino.util.inference import Model

from collections.abc import Iterable
import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn.functional as F
import numpy as np
import open3d as o3d

import cv2
from copy import deepcopy
# Set up some path used in this script
# Assuming all checkpoint files are downloaded as instructed by the original GSA repo
if "GSA_PATH" in os.environ:
    GSA_PATH = os.environ["GSA_PATH"]
else:
    raise ValueError("Please set the GSA_PATH environment variable to the path of the GSA repo. ")
    
# GroundingDINO config and checkpoint
import sys
TAG2TEXT_PATH = os.path.join(GSA_PATH, "Tag2Text")
EFFICIENTSAM_PATH = os.path.join(GSA_PATH, "EfficientSAM")
sys.path.append(GSA_PATH) # This is needed for the following imports in this file
sys.path.append(TAG2TEXT_PATH) # This is needed for some imports in the Tag2Text files
sys.path.append(EFFICIENTSAM_PATH)
try:
    from ram.models import tag2text, ram
    from ram import inference_tag2text, inference_ram
    from ram import get_transform
    import torchvision.transforms as TS
except ImportError as e:
    print("Tag2text sub-package not found. Please check your GSA_PATH. ")
    raise e


# Tag2Text checkpoint
TAG2TEXT_CHECKPOINT_PATH = os.path.join(GSA_PATH, "./tag2text_swin_14m.pth")
RAM_CHECKPOINT_PATH = os.path.join(GSA_PATH, "./ram_swin_large_14m.pth")


GROUNDING_DINO_CONFIG_PATH = os.path.join(GSA_PATH, "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
GROUNDING_DINO_CHECKPOINT_PATH = os.path.join(GSA_PATH, "./groundingdino_swint_ogc.pth")

def xyxy_from_rot90_cw(boxes, H, W):
    """
    boxes: Nx4 array of [xmin, ymin, xmax, ymax] in the rotated image
    H, W: original image height and width

    returns: boxes mapped back to original XYXY coordinates
    """
    out = []

    for (xmin, ymin, xmax, ymax) in boxes:
        # Four corners in rotated image
        pts = np.array([
            [xmin, ymin],
            [xmax, ymin],
            [xmax, ymax],
            [xmin, ymax]
        ])

        # Reverse CW rotation:
        # orig_x = y
        # orig_y = W - 1 - x
        orig = np.zeros_like(pts)
        orig[:, 0] = pts[:, 1]               # x' = y
        orig[:, 1] = W - pts[:, 0]       # y' = W - 1 - x

        # Recreate XYXY
        x_coords = orig[:, 0]
        y_coords = orig[:, 1]

        out.append([
            x_coords.min(),
            y_coords.min(),
            x_coords.max(),
            y_coords.max()
        ])

    return np.array(out)

def restore_masks_from_rot90_cw(masks_rot):
    # masks_rot: (N, H_rot, W_rot)
    if masks_rot is None:
        return None
    masks_rot = masks_rot.astype(np.uint8)
    restored = [cv2.rotate(m, cv2.ROTATE_90_COUNTERCLOCKWISE) for m in masks_rot]
    return np.stack(restored, axis=0).astype(bool)

class Object_Detection_and_Segmentation():
    r""" YOLO or DINO
    
    Args:
    """
    def __init__(self, args, classes, device):
        self.args = args
        self.device = device
        if self.args.detector == "dino":
            self.sam_predictor = get_sam_predictor(args.sam_variant, self.device)
            ## Initialize the Grounding DINO model ###
            self.grounding_dino_model = Model(
                model_config_path=GROUNDING_DINO_CONFIG_PATH, 
                model_checkpoint_path=GROUNDING_DINO_CHECKPOINT_PATH, 
                device=self.device
            )
            
            self.transform = get_transform(image_size=384)
            
            self.delete_tag_index = [127, 2961, 3351, 3265, 3338, 3355, 3359]
            
            for i in range(3012, 3429):
                self.delete_tag_index.append(i)
            
            # self.tagging_model = tag2text(
            #     pretrained=TAG2TEXT_CHECKPOINT_PATH,
            #     image_size=384,
            #     vit='swin_b',
            #     # 127: "quarter"; 2961: "back", 3351: "two"; 3265: "three"; 3338: "four"; 3355: "five"; 3359: "one"
            #     delete_tag_index = self.delete_tag_index,
            #     threshold=0.68
            # )
            
            # self.tagging_model.eval()
            # self.tagging_model = self.tagging_model.to(self.device)

            # self.global_classes = set()
        elif self.args.detector == "yolo":
            self.sam_predictor = SAM('mobile_sam.pt').to(self.device)

            # Initialize a YOLO-World model
            self.yolo_model_w_classes = YOLO('yolov8l-world.pt').to(self.device)
            
            if self.args.task_config == "vlobjectnav_hm3d.yaml":
                remove_classes = [
                    "room", "kitchen", "office", "house", "home", "building", "corner",
                    "shadow", "carpet", "photo", "shade", "stall", "space", "aquarium", 
                    "apartment", "image", "city", "blue", "skylight", "hallway", 
                    "bureau", "modern", "salon", "doorway", "wall lamp", "bricks"
                ]
                bg_classes = ["wall", "floor", "ceiling"] 
                fileName = 'data/matterport_category_mappings.tsv'
                lines = []
                items = []
                self.classes = []
                with open(fileName, 'r') as f:
                    text = f.read()
                lines = text.split('\n')[1:]
                for l in lines:
                    items.append(l.split('    '))   

                for i in items:
                    if len(i) > 3 and i[-1] not in self.classes:
                        self.classes.append(i[-1]) 

                self.classes = [cls for cls in self.classes if cls not in bg_classes]
                self.classes = [cls for cls in self.classes if cls not in remove_classes]
            self.yolo_model_w_classes.set_classes(classes)
        
    
    def process_tag_classes(self, text_prompt:str, add_classes:List[str]=[], remove_classes:List[str]=[]) -> list[str]:
        '''
        将 Tag2Text 中的文本提示转换为类列表,方便dino使用
        '''
        classes = text_prompt.split(',')
        classes = [obj_class.strip() for obj_class in classes]
        classes = [obj_class for obj_class in classes if obj_class != '']
        for c in add_classes:
            if c not in classes:
                classes.append(c)
        for c in remove_classes:
            classes = [obj_class for obj_class in classes if c not in obj_class.lower()]
        return classes
     
    # def get_tag2text_classes(self, image_rgb):
        
    #     image_pil = Image.fromarray(image_rgb)
    #     raw_image = image_pil.resize((384, 384))
    #     raw_image = self.transform(raw_image).unsqueeze(0).to(self.device)

    #     start_time = time.time()
    #     res = inference_tag2text(raw_image , self.tagging_model)
    #     end_time = time.time()
    #     # print('Tag2Text inference took: %.3f秒'%(end_time - start_time))
        
    #     res = res[0].replace(' |', ',')
    #     print(f"Tag2Text raw results: {res}")


    #     add_classes = ["chest_of_drawers", "tv_monitor", "gym_equipment", "clothes"]

    #     # remove_classes = [
    #     #     "room", "kitchen", "office", "house", "home", "building", "corner", "door", "window", 
    #     #     "shadow", "carpet", "shade", "stall", "space", "bedroom", 
    #     #     "apartment", "city", "blue", "skylight", "hallway", 
    #     #     "bureau", "modern", "salon", "doorway", "bricks", "black", "white", "red", "green", "yellow", "brown", "pink", "purple", "orange",
    #     #     "gray", "grey", "silver", "gold", "wooden", "metallic", "plastic", "glass", "wall", "room", "floor", "ceiling", "door", "man"
            
    #     # ]
    #     remove_classes = []
        
    #     start_time = time.time()
    #     classes = self.process_tag_classes(res, add_classes, remove_classes)
    #     end_time = time.time()
    #     # print('Processing Tag2Text classes took: %.3f秒'%(end_time - start_time))
    #     # print(f"Processed Tag2Text classes: {classes}")
    #     return classes
        
        
        
        
    def detect(self, image_rgb, classes=None, rotate_image=False):
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        if rotate_image:
            rot_image_bgr = cv2.rotate(deepcopy(image_bgr), cv2.ROTATE_90_CLOCKWISE)
            rot_image_rgb = cv2.rotate(deepcopy(image_rgb), cv2.ROTATE_90_CLOCKWISE)
        get_results = False
        if self.args.detector == "dino":
            # ------------------------------------------------------------------
            ##### Detection and segmentation
            # ------------------------------------------------------------------
            # Using GroundingDINO to detect and SAM to segment
            start_time = time.time()
            if rotate_image:
                detections = self.grounding_dino_model.predict_with_classes(
                    image=rot_image_bgr, # This function expects a BGR image...
                    classes=classes,
                    box_threshold=self.args.box_threshold,
                    text_threshold=self.args.text_threshold,
                )
            else:
                detections = self.grounding_dino_model.predict_with_classes(
                    image=image_bgr, # This function expects a BGR image...
                    classes=classes,
                    box_threshold=self.args.box_threshold,
                    text_threshold=self.args.text_threshold,
                )
            end_time = time.time()
            # print('GroundingDINO inference took: %.3f秒'%(end_time - start_time))
            # print(f"detections: {detections}")
            
            if len(detections.class_id) > 0:
                ### Non-maximum suppression ###
                # print(f"Before NMS: {len(detections.xyxy)} boxes")
                nms_idx = torchvision.ops.nms(
                    torch.from_numpy(detections.xyxy), 
                    torch.from_numpy(detections.confidence), 
                    self.args.nms_threshold
                ).numpy().tolist()
                # print(f"After NMS: {len(detections.xyxy)} boxes")

                detections.xyxy = detections.xyxy[nms_idx]
                detections.confidence = detections.confidence[nms_idx]
                detections.class_id = detections.class_id[nms_idx]
                
                # Somehow some detections will have class_id=-1, remove them
                valid_idx = detections.class_id != -1
                detections.xyxy = detections.xyxy[valid_idx]
                detections.confidence = detections.confidence[valid_idx]
                detections.class_id = detections.class_id[valid_idx]
                
                if rotate_image:
                    detections.mask = get_sam_segmentation_from_xyxy(
                        sam_predictor=self.sam_predictor,
                        image=rot_image_rgb,
                        xyxy=detections.xyxy
                    )
                else:
                    detections.mask = get_sam_segmentation_from_xyxy(
                        sam_predictor=self.sam_predictor,
                        image=image_rgb,
                        xyxy=detections.xyxy
                    )

                get_results = True  

        elif self.args.detector == "yolo":

            # UltraLytics YOLO
            yolo_s_time = time.time()
            with torch.no_grad():
                # yolo_results_w_classes = self.yolo_model_w_classes(image, conf=0.1, verbose=False)
                yolo_results_w_classes = self.yolo_model_w_classes.predict(image, conf=0.1, verbose=False)
            # print(yolo_results_w_classes)
            yolo_e_time = time.time()

            confidences = yolo_results_w_classes[0].boxes.conf.cpu().numpy()
            detection_class_ids = yolo_results_w_classes[0].boxes.cls.cpu().numpy().astype(int)
            xyxy_tensor = yolo_results_w_classes[0].boxes.xyxy
            xyxy_np = xyxy_tensor.cpu().numpy()
            # print('yolo: %.3f秒'%(yolo_e_time - yolo_s_time)) 

            detections = sv.Detections(
                xyxy=xyxy_np,
                confidence=confidences,
                class_id=detection_class_ids,
                mask=None,
            )

            if len(confidences) > 0:

                # UltraLytics SAM
                sam_s_time = time.time()
                with torch.no_grad():
                    sam_out = self.sam_predictor.predict(image, bboxes=xyxy_tensor, verbose=False)
                masks_tensor = sam_out[0].masks.data

                masks_np = masks_tensor.cpu().numpy()
                
                detections = sv.Detections(
                    xyxy=xyxy_np,
                    confidence=confidences,
                    class_id=detection_class_ids,
                    mask=masks_np,
                )
                sam_e_time = time.time()
                # print('sam: %.3f秒'%(sam_e_time - sam_s_time)) 

                get_results = True  
 
        if rotate_image:
            detections.xyxy = xyxy_from_rot90_cw(detections.xyxy, rot_image_rgb.shape[0], rot_image_rgb.shape[1])
            detections.mask = restore_masks_from_rot90_cw(detections.mask)
        return get_results, detections

def to_numpy(tensor):
    if isinstance(tensor, np.ndarray):
        return tensor
    return tensor.detach().cpu().numpy()

def to_tensor(numpy_array, device=None):
    if isinstance(numpy_array, torch.Tensor):
        return numpy_array
    if device is None:
        return torch.from_numpy(numpy_array)
    else:
        return torch.from_numpy(numpy_array).to(device)

class DetectionList(list):
    def get_values(self, key, idx:int=None):
        if idx is None:
            return [detection[key] for detection in self]
        else:
            return [detection[key][idx] for detection in self]
    
    def get_stacked_values_torch(self, key, idx:int=None):
        values = []
        for detection in self:
            v = detection[key]
            if idx is not None:
                v = v[idx]
            if isinstance(v, o3d.geometry.OrientedBoundingBox) or \
                isinstance(v, o3d.geometry.AxisAlignedBoundingBox):
                v = np.asarray(v.get_box_points())
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            values.append(v)
        return torch.stack(values, dim=0)
    
    def get_stacked_values_numpy(self, key, idx:int=None):
        values = self.get_stacked_values_torch(key, idx)
        return to_numpy(values)
    
    def __add__(self, other):
        new_list = deepcopy(self)
        new_list.extend(other)
        return new_list
    
    def __iadd__(self, other):
        self.extend(other)
        return self
    
    def slice_by_indices(self, index: Iterable[int]):
        '''
        Return a sublist of the current list by indexing
        '''
        new_self = type(self)()
        for i in index:
            new_self.append(self[i])
        return new_self
    
    def slice_by_mask(self, mask: Iterable[bool]):
        '''
        Return a sublist of the current list by masking
        '''
        new_self = type(self)()
        for i, m in enumerate(mask):
            if m:
                new_self.append(self[i])
        return new_self
    
    def get_most_common_class(self) -> list[int]:
        classes = []
        for d in self:
            values, counts = np.unique(np.asarray(d['class_id']), return_counts=True)
            most_common_class = values[np.argmax(counts)]
            classes.append(most_common_class)
        return classes
    
    def color_by_most_common_classes(self, colors_dict: dict[str, list[float]], color_bbox: bool=True):
        '''
        Color the point cloud of each detection by the most common class
        '''
        classes = self.get_most_common_class()
        for d, c in zip(self, classes):
            color = colors_dict[str(c)]
            d['pcd'].paint_uniform_color(color)
            if color_bbox:
                d['bbox'].color = color
                
    def color_by_instance(self):
        if len(self) == 0:
            # Do nothing
            return
        
        if "inst_color" in self[0]:
            for d in self:
                d['pcd'].paint_uniform_color(d['inst_color'])
                d['bbox'].color = d['inst_color']
        else:
            cmap = matplotlib.colormaps.get_cmap("turbo")
            instance_colors = cmap(np.linspace(0, 1, len(self)))
            instance_colors = instance_colors[:, :3]
            for i in range(len(self)):
                self[i]['pcd'].paint_uniform_color(instance_colors[i])
                self[i]['bbox'].color = instance_colors[i]
            
    
class MapObjectList(DetectionList):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.global_id_count = 0
        self.updated_at = 0
    
    def set_updated_at(self, updated_at):
        self.updated_at = updated_at

    def get_updated_at(self):
        return self.updated_at

    def compute_similarities(self, new_clip_ft):
        '''
        The input feature should be of shape (D, ), a one-row vector
        This is mostly for backward compatibility
        '''
        # if it is a numpy array, make it a tensor 
        new_clip_ft = to_tensor(new_clip_ft)
        
        # assuming cosine similarity for features
        clip_fts = self.get_stacked_values_torch('clip_ft')

        similarities = F.cosine_similarity(new_clip_ft.unsqueeze(0), clip_fts)
        # return similarities.squeeze()
        return similarities
    
    def to_serializable(self):
        s_obj_list = []
        for obj in self:
            s_obj_dict = deepcopy(obj)
            
            s_obj_dict['clip_ft'] = to_numpy(s_obj_dict['clip_ft'])
            # s_obj_dict['text_ft'] = to_numpy(s_obj_dict['text_ft'])
            
            s_obj_dict['pcd_np'] = np.asarray(s_obj_dict['pcd'].points)
            # s_obj_dict['bbox_np'] = np.asarray(s_obj_dict['bbox'].get_center())
            # s_obj_dict['bbox_np'] = np.asarray([s_obj_dict['bbox'].get_min_bound(), s_obj_dict['bbox'].get_max_bound()])
            s_obj_dict['bbox_np'] = np.asarray([s_obj_dict['bbox'].min_bound, s_obj_dict['bbox'].max_bound])
            s_obj_dict['pcd_color_np'] = np.asarray(s_obj_dict['pcd'].colors)
            
            del s_obj_dict['pcd']
            del s_obj_dict['bbox']
            if 'node' in s_obj_dict:
                del s_obj_dict['node']
            # if 'clip_ft' in s_obj_dict:
            #     del s_obj_dict['clip_ft']
            # del s_obj_dict['text_ft'] 
            # del s_obj_dict['similarity']
            
            s_obj_list.append(s_obj_dict)
            
        return s_obj_list
    
    def load_serializable(self, s_obj_list):
        assert len(self) == 0, 'MapObjectList should be empty when loading'
        for s_obj_dict in s_obj_list:
            new_obj = deepcopy(s_obj_dict)
            
            new_obj['clip_ft'] = to_tensor(new_obj['clip_ft'])
            # new_obj['text_ft'] = to_tensor(new_obj['text_ft'])
            
            new_obj['pcd'] = o3d.geometry.PointCloud()
            new_obj['pcd'].points = o3d.utility.Vector3dVector(new_obj['pcd_np'])
            # new_obj['bbox'] = o3d.geometry.OrientedBoundingBox.create_from_points(
                # o3d.utility.Vector3dVector(new_obj['bbox_np']))
            new_obj['bbox'] = o3d.geometry.OrientedBoundingBox.create_from_axis_aligned_bounding_box(o3d.geometry.AxisAlignedBoundingBox(new_obj['bbox_np'][0], new_obj['bbox_np'][1]))
            new_obj['bbox'].color = new_obj['pcd_color_np'][0]
            new_obj['pcd'].colors = o3d.utility.Vector3dVector(new_obj['pcd_color_np'])
            
            del new_obj['pcd_np']
            del new_obj['bbox_np']
            del new_obj['pcd_color_np']
            
            self.append(new_obj)