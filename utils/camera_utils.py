import torch
import os
import atexit
import json
from torch import nn
import numpy as np
from scipy.ndimage import label
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from utils.slam_utils import image_gradient, image_gradient_mask
from RAFT.raft import RAFT
from RAFT.utils import flow_viz
from RAFT.utils.utils import InputPadder
from GMA.network import RAFTGMA
from flow_utils import *
from PIL import Image, ImageDraw, ImageFont
import torch.nn.functional as F
from utils.normal_utils import intrins_to_intrins_inv, get_cam_coords, d2n_tblr
import time


class raft_param():
    def __init__(self):
        # self.dataset_path =  "/path/to/dataset"
        self.model = "pretrained/raft-things.pth"
        self.small = False  #
        self.mixed_precision = False  #

# grand adaptation: official code loads a private RAFT copy into EVERY Camera
# (~21MB GPU each) and frontend.cameras retains all frames -> ~3GB duplicate
# weights by frame ~140, structural OOM on 8GB. generate_flow only uses the
# model under torch.no_grad() in eval mode and pose optimizers take explicit
# param lists, so one shared singleton is result-identical.
_RAFT_SINGLETON = None

def _shared_raft(device):
    global _RAFT_SINGLETON
    if _RAFT_SINGLETON is None:
        args = raft_param()
        m = torch.nn.DataParallel(RAFT(args))
        m.load_state_dict(torch.load(args.model))
        _RAFT_SINGLETON = m.module
        _RAFT_SINGLETON.eval()
    return _RAFT_SINGLETON.to(device)


# ---- flow-study instrumentation (env-gated; all unset = official behavior) ----
# FLOW4D_FLOW_ITERS: RAFT update iterations (official hardcodes 20).
# FLOW4D_FLOW_REGION: "" | mask_hi_dyn | mask_lo_dyn | mag_hi_top | mag_lo_top.
#   mask_*: dynamic(~motion_mask)/static split; mag_*: top MAG_PCT% flow magnitude.
#   hi_* arms give the region HIGH-precision flow, rest LOW; lo_* the inverse.
# FLOW4D_FLOW_LO_ITERS / FLOW4D_FLOW_LO_SCALE: low-precision arm knobs.
# FLOW4D_FLOW_PROFILE: output JSON prefix; per-pid files merged by the evaluator.
_FLOW_ITERS = int(os.environ.get("FLOW4D_FLOW_ITERS", "20"))
_FLOW_REGION = os.environ.get("FLOW4D_FLOW_REGION", "")
_FLOW_LO_ITERS = int(os.environ.get("FLOW4D_FLOW_LO_ITERS", "4"))
_FLOW_LO_SCALE = int(os.environ.get("FLOW4D_FLOW_LO_SCALE", "2"))
_FLOW_MAG_PCT = float(os.environ.get("FLOW4D_FLOW_MAG_PCT", "25"))
_FLOW_PROFILE = os.environ.get("FLOW4D_FLOW_PROFILE", "")
# mask_* region source: grand unified GT dynamic masks ({uid:06d}.npy, >0 =
# dynamic, same definition as dyn_metrics.py). Oracle region allocation --
# disclosed; unset = fall back to the dataset/YOLO motion_mask prior.
_FLOW_REGION_MASK_DIR = os.environ.get("FLOW4D_FLOW_REGION_MASK_DIR", "")
_REGION_NPY_CACHE = {}
# ---- innovation Phase-1 proxy gates (env-gated; all unset = official) ----
# FLOW4D_FLOW_GATE: closed-loop residual-gated flow (depth+pose induced flow
#   replaces RAFT where the photometric warp residual is small; whole-frame
#   RAFT skip when the explained fraction exceeds FLOW4D_GATE_SKIP).
# FLOW4D_SEG_EM: render-residual soft mask replaces YOLO prior + IRLS seg.
_FLOW_GATE = os.environ.get("FLOW4D_FLOW_GATE", "4") == "1"
_FLOW_GATE_MODE = int(os.environ.get("FLOW4D_FLOW_GATE", "4"))
_GATE_TAU = float(os.environ.get("FLOW4D_GATE_TAU", "0.06"))
_GATE_SKIP = float(os.environ.get("FLOW4D_GATE_SKIP", "0.98"))
# innovation-1 Step-2 (NVOFA ASIC arbitration, modes 3/4): hardware cost is
# uint8 (lower = more confident); grad on 0-255 luma; agreement in pixels.
_OFA_COST_TAU = float(os.environ.get("FLOW4D_OFA_COST_TAU", "30"))
_OFA_GRAD_TAU = float(os.environ.get("FLOW4D_OFA_GRAD_TAU", "3.0"))
_OFA_AGREE_PX = float(os.environ.get("FLOW4D_OFA_AGREE_PX", "2.0"))
_OFA_SESSIONS = {}


def _ofa_session(W, H):
    """Lazy per-resolution NVOFA session (1x1 grid = full-res flow + HW cost).
    Returns None when the extension/driver is unavailable (caller falls back
    to the RAFT blend path)."""
    key = (W, H)
    if key in _OFA_SESSIONS:
        return _OFA_SESSIONS[key]
    try:
        import sys
        p = "/home/xht/ofa-video/scripts/nvofa_ext"
        if p not in sys.path:
            sys.path.insert(0, p)
        import nvofa_ext
        _OFA_SESSIONS[key] = nvofa_ext.OFSession(W, H, 1, 10, True)
    except Exception as e:
        print("NVOFA unavailable, fallback to RAFT blend:", e)
        _OFA_SESSIONS[key] = None
    return _OFA_SESSIONS[key]
_SEG_EM = os.environ.get("FLOW4D_SEG_EM", "0") == "1"
_SEG_EM_MODE = int(os.environ.get("FLOW4D_SEG_EM", "0"))
FLOW_PROFILE_PHASE = "online"  # backend sets "refinement" at color_refinement entry
_PROFILE_STATS = {}


def _profile_add(category, precision, ms, n_raft, region_frac=None, big_frac=None):
    key = f"{FLOW_PROFILE_PHASE}|{category}|{precision}"
    e = _PROFILE_STATS.setdefault(key, dict(n_calls=0, n_raft=0, ms=0.0,
                                            region_frac_sum=0.0, region_n=0,
                                            big_frac_sum=0.0, big_n=0))
    e["n_calls"] += 1
    e["n_raft"] += n_raft
    e["ms"] += ms
    if region_frac is not None:
        e["region_frac_sum"] += region_frac
        e["region_n"] += 1
    if big_frac is not None:
        e["big_frac_sum"] += big_frac
        e["big_n"] += 1


def _dump_flow_profile():
    if not _FLOW_PROFILE or not _PROFILE_STATS:
        return
    path = f"{_FLOW_PROFILE}.pid{os.getpid()}.json"
    with open(path, "w") as f:
        json.dump(dict(pid=os.getpid(),
                       config=dict(iters=_FLOW_ITERS,
                                   scale=int(os.environ.get("FLOW4D_FLOW_SCALE", "1")),
                                   region=_FLOW_REGION, lo_iters=_FLOW_LO_ITERS,
                                   lo_scale=_FLOW_LO_SCALE, mag_pct=_FLOW_MAG_PCT,
                                   region_mask_dir=_FLOW_REGION_MASK_DIR),
                       stats=_PROFILE_STATS), f, indent=1)


atexit.register(_dump_flow_profile)


class Camera(nn.Module):
    def __init__(
        self,
        uid,
        color,
        depth,
        gt_T,
        projection_matrix,
        fx,
        fy,
        cx,
        cy,
        fovx,
        fovy,
        image_height,
        image_width,
        time,
        motion_mask=None,
        device="cuda:0",
    ):
        super(Camera, self).__init__()
        self.uid = uid
        self.device = device

        T = torch.eye(4, device=device)
        self.R = T[:3, :3]
        self.T = T[:3, 3]
        self.R_gt = gt_T[:3, :3]
        self.T_gt = gt_T[:3, 3]

        self.original_image = color
        self.depth = depth
        self.depth_mask = np.isfinite(depth) & (depth > 0.0)
        # self.disps = torch.where(depth>0, 1.0/depth, depth)
        self.grad_mask = None

        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.FoVx = fovx
        self.FoVy = fovy
        self.image_height = image_height
        self.image_width = image_width
        self.time = time
        self.fid = torch.Tensor(np.array([time])).to(device)
        self.cam_rot_delta = nn.Parameter(
            torch.zeros(3, requires_grad=True, device=device)
        )
        self.cam_trans_delta = nn.Parameter(
            torch.zeros(3, requires_grad=True, device=device)
        )

        self.exposure_a = nn.Parameter(
            torch.tensor([0.0], requires_grad=True, device=device)
        )
        self.exposure_b = nn.Parameter(
            torch.tensor([0.0], requires_grad=True, device=device)
        )

        self.projection_matrix = projection_matrix.to(device=device)
        self.motion_mask = motion_mask
        self.rendered_mask = None
        self.save_mask = False
        self.flow = None
        self.flow_back=None
        self.mask_fwd=None
        self.mask_bwd=None

        self.flow_mini = None
        self.flow_back_mini = None
        self.mask_fwd_mini = None
        self.mask_bwd_mini = None

        self.intrinsic = torch.from_numpy(np.array([[fx, 0, cx],
              [0, fy, cy],
              [0, 0, 1]])).to(device)
        self.intrins_inv = intrins_to_intrins_inv(self.intrinsic).float().unsqueeze(0).to(0)


        self.model = _shared_raft(self.device)

    @staticmethod
    def init_from_dataset(dataset, idx, projection_matrix, model=None):
        gt_color, gt_depth, gt_pose, motion_mask = dataset[idx]
        time = (idx) / (dataset.num_imgs - 1)
        #if model is not None:   
        
        return Camera(
            idx,
            gt_color,
            gt_depth,
            gt_pose,
            projection_matrix,
            dataset.fx,
            dataset.fy,
            dataset.cx,
            dataset.cy,
            dataset.fovx,
            dataset.fovy,
            dataset.height,
            dataset.width,
            time,
            motion_mask,
            device=dataset.device,
        )

    @staticmethod
    def init_from_gui(uid, T, FoVx, FoVy, fx, fy, cx, cy, H, W, dataset):
        time = (uid) / (dataset.num_imgs - 1)
        gt_color, gt_depth, gt_pose, motion_mask = dataset[uid]
        projection_matrix = getProjectionMatrix2(
            znear=0.01, zfar=100.0, fx=fx, fy=fy, cx=cx, cy=cy, W=W, H=H
        ).transpose(0, 1)
        return Camera(
            uid, None, None, T, projection_matrix, fx, fy, cx, cy, FoVx, FoVy, H, W, time, None, device=dataset.device
        )
            
    @property
    def world_view_transform(self):
        return getWorld2View2(self.R, self.T).transpose(0, 1)
    

    @property
    def w2c(self):
        return getWorld2View2(self.R, self.T)

    @property
    def full_proj_transform(self):
        return (
            self.world_view_transform.unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0)
            )
        ).squeeze(0)
        
    @property
    def novel_proj_transform(self):
        return (
            (self.world_view_transform+
            torch.tensor([[0.0, 0.0, 0.0, 0.0],[0.0, 0.0, 0.0, 0.0],[0.0, 0.0, 0.0, 10.0],[0.0, 0.0, 0.0, 0.0]], 
            device=self.world_view_transform.device)).unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0)
            )
        ).squeeze(0)
        
    @property
    def camera_center(self):
        return self.world_view_transform.inverse()[3, :3]

    def update_RT(self, R, t):
        self.R = R.to(device=self.device)
        self.T = t.to(device=self.device)
    
    def update_RT_vel(self, cameras, idx, step=1):
        if idx < step*2:
            self.R = cameras[idx-step].R.to(device=self.device)
            self.T = cameras[idx-step].T.to(device=self.device)
        else:
            R_prev = F.normalize(cameras[idx-step*2].R.to(device=self.device))
            R_curr = F.normalize(cameras[idx-step].R.to(device=self.device))
            self.R = F.normalize(R_curr + (R_curr - R_prev)).to(device=self.device)
            
            T_prev = cameras[idx-step*2].T.to(device=self.device)
            T_curr = cameras[idx-step].T.to(device=self.device)
            self.T = (T_curr + (T_curr - T_prev)).to(device=self.device)
    
    def get_mask_inlier(self):
        result_mask = torch.ones_like(self.motion_mask, dtype=torch.bool, device=self.device)
        motion_mask = ~self.motion_mask.cpu()
        labeled_mask, num_features = label(motion_mask.numpy())
        for region in range(1, num_features + 1):
            current_region = (labeled_mask == region)
            if np.any(current_region[0, :]) or np.any(current_region[-1, :]) or \
               np.any(current_region[:, 0]) or np.any(current_region[:, -1]):
                continue
            else:
                result_mask[current_region] = False
        return ~result_mask
    
    def get_mask_outlier(self):
        result_mask = torch.ones_like(self.motion_mask, dtype=torch.bool, device=self.device)
        motion_mask = ~self.motion_mask.cpu()
        labeled_mask, num_features = label(motion_mask.numpy())
        for region in range(1, num_features + 1):
            current_region = (labeled_mask == region)
            if np.any(current_region[0, :]) or np.any(current_region[-1, :]) or \
               np.any(current_region[:, 0]) or np.any(current_region[:, -1]):
                result_mask[current_region] = False
        return ~result_mask
    
    def render_mask(self, dataset, image):
        if self.uid==0:
            return None
        if _SEG_EM_MODE >= 1:
            # innovation-2 proxy: YOLO prior disabled; segmentation comes from
            # the render-residual soft mask in the frontend instead.
            return None
        if self.rendered_mask is not None:
            return self.rendered_mask
        combined_mask = torch.zeros((image.shape[1], image.shape[2]), device=self.device, dtype=torch.bool)
        if dataset.yolo_model is not None:
            results = dataset.yolo_model.predict(source=image.clamp(0.0, 1.0).unsqueeze(0), classes=[0], save=False, stream=False, show=False, verbose=False, device=self.device)
            for result in results:
                masks = result.masks
                if masks is not None:
                    for mask in masks.data:
                        mask = mask.to(torch.bool)
                        combined_mask |= mask
            if dataset.seg_chair:
                results = dataset.yolo_model.predict(source=image.clamp(0.0, 1.0).unsqueeze(0), classes=[0], save=False, stream=False, show=False, verbose=False, device=self.device)
                for result in results:
                    masks = result.masks
                    if masks is not None:
                        for mask in masks.data:
                            mask = mask.to(torch.bool)
                            combined_mask |= mask
            self.rendered_mask = torch.logical_not(combined_mask)
            return self.rendered_mask
        else:
            return None
    
    def compute_grad_mask(self, config):
        edge_threshold = config["Training"]["edge_threshold"]

        gray_img = self.original_image.mean(dim=0, keepdim=True)
        gray_grad_v, gray_grad_h = image_gradient(gray_img)
        mask_v, mask_h = image_gradient_mask(gray_img)
        gray_grad_v = gray_grad_v * mask_v
        gray_grad_h = gray_grad_h * mask_h
        img_grad_intensity = torch.sqrt(gray_grad_v**2 + gray_grad_h**2)

        if config["Dataset"]["type"] == "replica":
            row, col = 32, 32
            multiplier = edge_threshold
            _, h, w = self.original_image.shape
            for r in range(row):
                for c in range(col):
                    block = img_grad_intensity[
                        :,
                        r * int(h / row) : (r + 1) * int(h / row),
                        c * int(w / col) : (c + 1) * int(w / col),
                    ]
                    th_median = block.median()
                    block[block > (th_median * multiplier)] = 1
                    block[block <= (th_median * multiplier)] = 0
            self.grad_mask = img_grad_intensity
        else:
            median_img_grad_intensity = img_grad_intensity.median()
            self.grad_mask = (
                img_grad_intensity > median_img_grad_intensity * edge_threshold
            )

        
        gt_image = self.original_image.cuda()
        _, h, w = self.original_image.cuda().shape
        mask_shape = (1, h, w)
        rgb_boundary_threshold = 0.05
        rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(
            *mask_shape
        )
        self.rgb_pixel_mask = rgb_pixel_mask * self.grad_mask

        self.rgb_pixel_mask = rgb_pixel_mask
        self.rgb_pixel_mask_mapping = rgb_pixel_mask

        if self.depth is not None:
            # print('self.depth.sum(): ', self.depth.sum())
            self.gt_depth = torch.from_numpy(self.depth).to(
                dtype=torch.float32, device=self.device
            )[None]

            depth = self.gt_depth.unsqueeze(0)
            points = get_cam_coords(self.intrins_inv, depth)
            normal, valid_mask = d2n_tblr(points, d_min=1e-3, d_max=1000.0)
            normal = normal * valid_mask
            self.normal = normal
            self.normal_raw = self.normal.squeeze(0).permute(1, 2, 0).cpu().numpy()
            self.mask = valid_mask

        if self.mask is not None:
            self.rgb_pixel_mask = self.rgb_pixel_mask * self.mask
            self.rgb_pixel_mask_mapping = self.rgb_pixel_mask_mapping
            
    def get_pointcloud(self, depth, dataset, w2c, indices):
        CX = dataset.cx
        CY = dataset.cy
        FX = dataset.fx
        FY = dataset.fy

        # Compute indices of sampled pixels
        xx = (indices[:, 1] - CX) / FX
        yy = (indices[:, 0] - CY) / FY
        depth_z = depth[0, indices[:, 0], indices[:, 1]]

        # Initialize point cloud
        pts_cam = torch.stack((xx * depth_z, yy * depth_z, depth_z), dim=-1)
        pts4 = torch.cat([pts_cam, torch.ones_like(pts_cam[:, :1])], dim=1)

        #w2c = getWorld2View2(viewpoint.R, viewpoint.T)
        c2w = torch.inverse(w2c)
        pts = (c2w @ pts4.T).T[:, :3]

        # Remove points at camera origin
        A = torch.abs(torch.round(pts, decimals=4))
        B = torch.zeros((1, 3)).cuda().float()
        _, idx, counts = torch.cat([A, B], dim=0).unique(
            dim=0, return_inverse=True, return_counts=True)
        mask = torch.isin(idx, torch.where(counts.gt(1))[0])
        invalid_pt_idx = mask[:len(A)]
        valid_pt_idx = ~invalid_pt_idx
        pts = pts[valid_pt_idx]

        return pts
    
    def reproject_mask(self, dataset, cam_0):
        #if self.uid==0:  # ��0֡��ȥ����̬���巴����Ч������� 
        #    return None
        gt_depth_0 = torch.from_numpy(np.copy(cam_0.depth)).to(
            dtype=torch.float32, device=self.device
        )[None]
        W, H = dataset.width, dataset.height
        
        if torch.all(~((gt_depth_0[0] > 0) & (~cam_0.motion_mask))):
            return torch.ones((H, W), device=self.device, dtype=torch.bool)
            
        valid_depth_indices = torch.where((gt_depth_0[0] > 0) & (~cam_0.motion_mask))  # ��ȡgt_depth_0 ����0������
        valid_depth_indices = torch.stack(valid_depth_indices, dim=1)
        w2c = getWorld2View2(cam_0.R, cam_0.T)
        pts = self.get_pointcloud(gt_depth_0, dataset, w2c, valid_depth_indices)
        curr_w2c = getWorld2View2(self.R, self.T)
        pts4 = torch.cat([pts, torch.ones_like(pts[:, :1])], dim=1)
        transformed_pts = (curr_w2c @ pts4.T).T[:, :3]

        intrinsics = torch.eye(3).to(device=self.device)
        intrinsics[0][2] = dataset.cx
        intrinsics[1][2] = dataset.cy
        intrinsics[0][0] = dataset.fx
        intrinsics[1][1] = dataset.fy
        points_2d = torch.matmul(intrinsics, transformed_pts.transpose(0, 1))
        points_2d = points_2d.transpose(0, 1)
        points_z = points_2d[:, 2:] + 1e-5
        points_2d = points_2d / points_z
        projected_pts = points_2d[:, :2].long()
        valid_projected_pts = projected_pts[(projected_pts[:, 0] >= 0) & (projected_pts[:, 0] < W) & (projected_pts[:, 1] >= 0) & (projected_pts[:, 1] < H)]
        rendered_mask = torch.zeros((H, W), device=self.device, dtype=torch.bool)
        rendered_mask[valid_projected_pts[:, 1], valid_projected_pts[:, 0]] = True
        
        import torch.nn.functional as F
        kernel = torch.ones((3, 3), device=self.device, dtype=torch.bool)  # ʹ�� 3x3 �ľ�����
        for _ in range(3):
            dilated_mask = F.conv2d(rendered_mask.unsqueeze(0).unsqueeze(0).float(), kernel.unsqueeze(0).unsqueeze(0).float(), padding=1)
            # �����ת���� bool ���ͣ���ȥ�������ά��
            rendered_mask = dilated_mask.squeeze().bool()
        
        if not self.save_mask and False:
            import matplotlib.pyplot as plt
            import os
            mask_image = (~rendered_mask.cpu().numpy().astype('uint8'))*255
            plt.imshow(mask_image)
            plt.axis("off")
            os.makedirs("results/render_mask/", exist_ok=True)
            plt.savefig(f"results/render_mask/mask_{self.uid}.png", bbox_inches="tight", pad_inches=0)
            self.save_mask = True
            
        return ~rendered_mask
        
    def keyframe_selection_overlap(self, dataset, cam, time, pixels=1600, pose_window=3):
        intrinsics = torch.eye(3).to(device=self.device)
        intrinsics[0][2] = dataset.cx
        intrinsics[1][2] = dataset.cy
        intrinsics[0][0] = dataset.fx
        intrinsics[1][1] = dataset.fy
        W, H = dataset.width, dataset.height
        gt_depth_0 = torch.from_numpy(np.copy(self.depth)).to(
            dtype=torch.float32, device=self.device
        )[None]

        valid_depth_indices = torch.where((gt_depth_0[0] > 0))
        valid_depth_indices = torch.stack(valid_depth_indices, dim=1)
        w2c = getWorld2View2(self.R, self.T)
        pts = self.get_pointcloud(gt_depth_0, dataset, w2c, valid_depth_indices)
        list_keyframe = []
        for cam_idx, viewpoint in cam.items():
            if cam_idx >= time:
                continue 
            est_w2c = getWorld2View2(viewpoint.R, viewpoint.T)
            pts4 = torch.cat([pts, torch.ones_like(pts[:, :1])], dim=1)
            transformed_pts = (est_w2c @ pts4.T).T[:, :3]
            # Project the 3D pointcloud to the keyframe's image space
            points_2d = torch.matmul(intrinsics, transformed_pts.transpose(0, 1))
            points_2d = points_2d.transpose(0, 1)
            points_z = points_2d[:, 2:] + 1e-5
            points_2d = points_2d / points_z
            projected_pts = points_2d[:, :2]
            # Filter out the points that are outside the image
            edge = 20
            mask = (projected_pts[:, 0] < W - edge) * (projected_pts[:, 0] > edge) * \
                   (projected_pts[:, 1] < H - edge) * (projected_pts[:, 1] > edge)
            mask = mask & (points_z[:, 0] > 0)
            # Compute the percentage of points that are inside the image
            percent_inside = mask.sum() / projected_pts.shape[0]
            list_keyframe.append(
                {'id': cam_idx, 'percent_inside': percent_inside})

            # Sort the keyframes based on the percentage of points that are inside the image
        list_keyframe = sorted(
            list_keyframe, key=lambda i: i['percent_inside'], reverse=True)
        # Select the keyframes with percentage of points inside the image > 0
        selected_keyframe_list = [keyframe_dict['id']
                                  for keyframe_dict in list_keyframe if keyframe_dict['percent_inside'] > 0.0]
        selected_keyframe_list = list(np.random.permutation(
            np.array(selected_keyframe_list))[:8-pose_window])

        return selected_keyframe_list
        
    def _raft_pair(self, image, image_last, iters, fs, need_fwd):
        """flow-study refactor of the official RAFT body: one fwd/bwd pass at
        the given iters / input scale. Returns full-res normalized [-1,1] coords
        (flow_fwd last->cur, or None when not need_fwd; flow_back cur->last).
        With iters=20, fs=FLOW4D_FLOW_SCALE this is bit-identical to official."""
        with torch.no_grad():
            image_copy = image.detach().clone()*255
            image_last_copy = image_last.detach().clone()*255
            # grand adaptation (same pattern as DynaGSLAM DYNA_FLOW_SCALE):
            # 1080p full-res RAFT corr volume OOMs on 8GB. Scale RAFT inputs
            # only; weights/iters untouched. Outputs below are normalized
            # [-1,1] coords, so interpolating them back to full res needs no
            # magnitude rescale. Unset env = official full-res behavior.
            image_copy, image_last_copy = image_copy[None], image_last_copy[None]
            if fs > 1:
                image_copy = F.interpolate(image_copy, scale_factor=1.0/fs, mode="bilinear", align_corners=False, recompute_scale_factor=False)
                image_last_copy = F.interpolate(image_last_copy, scale_factor=1.0/fs, mode="bilinear", align_corners=False, recompute_scale_factor=False)
            padder = InputPadder(image_last_copy.shape)
            image_last_copy, image_copy = padder.pad(image_last_copy, image_copy)

            _, flow_bwd = self.model(image_copy, image_last_copy, iters=iters, test_mode=True)  # image->image_last
            flow_bwd = padder.unpad(flow_bwd[0]).permute(1, 2, 0)
            coor1to2_flow_back = flow_bwd / torch.tensor(flow_bwd.shape[:2][::-1], dtype=torch.float32).cuda() * 2
            if fs > 1:
                # normalized coords: bilinear upsample to full res, no magnitude rescale
                coor1to2_flow_back = F.interpolate(coor1to2_flow_back.permute(2, 0, 1)[None], size=image.shape[1:], mode="bilinear", align_corners=False)[0].permute(1, 2, 0)

            coor1to2_flow = None
            if need_fwd:
                _, flow_fwd = self.model(image_last_copy, image_copy, iters=iters, test_mode=True)  # image_last->image
                flow_fwd = padder.unpad(flow_fwd[0]).permute(1, 2, 0)
                coor1to2_flow = flow_fwd / torch.tensor(flow_fwd.shape[:2][::-1], dtype=torch.float32).cuda() * 2
                if fs > 1:
                    coor1to2_flow = F.interpolate(coor1to2_flow.permute(2, 0, 1)[None], size=image.shape[1:], mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        return coor1to2_flow, coor1to2_flow_back

    def _study_region(self, flow_back, hw):
        """flow-study region mask (True = the named region). mask_*: dynamic =
        ~motion_mask (motion_mask True=static, official semantics); the mask is
        read BEFORE tracking mutates it, i.e. the dataset/YOLO prior. mag_*:
        top MAG_PCT% pixels by HIGH-precision flow magnitude (in pixels)."""
        H, W = hw
        if _FLOW_REGION.startswith("mask"):
            if _FLOW_REGION_MASK_DIR:
                if self.uid not in _REGION_NPY_CACHE:
                    p = os.path.join(_FLOW_REGION_MASK_DIR, f"{self.uid:06d}.npy")
                    m = np.load(p) > 0 if os.path.exists(p) else None
                    if m is not None and m.shape != (H, W):
                        m = cv2.resize(m.astype(np.uint8), (W, H),
                                       interpolation=cv2.INTER_NEAREST) > 0
                    _REGION_NPY_CACHE[self.uid] = m
                m = _REGION_NPY_CACHE[self.uid]
                if m is not None:
                    return torch.from_numpy(m).to(device=flow_back.device)
            if self.motion_mask is None:
                return torch.zeros(H, W, dtype=torch.bool, device=flow_back.device)
            return ~self.motion_mask.to(device=flow_back.device).bool()
        mag = torch.sqrt((flow_back[..., 0] * (W / 2.0)) ** 2
                         + (flow_back[..., 1] * (H / 2.0)) ** 2)
        thr = torch.quantile(mag.reshape(-1).float(), 1.0 - _FLOW_MAG_PCT / 100.0)
        return mag >= thr

    def generate_flow(self, image, image_last, tracking=False, ds=1, return_full=False):
        if not tracking:
            if self.flow is not None:
                return self.flow.float(), self.flow_back.float()

        # Step-4 zero-RAFT backend: when OFA mode is active, replace the
        # expensive RAFT pair (~200ms) with two OFA ASIC calls (~10ms total).
        # Same output format (ratio-normalized [H,W,2]) and fp16 cache.
        if not tracking and _FLOW_GATE_MODE >= 3:
            H, W = image.shape[1:]
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _t0 = time.perf_counter()
            ofa_b = self._ofa_flow(image, image_last)       # cur->prev (backward)
            ofa_f = self._ofa_flow(image_last, image)       # prev->cur (forward)
            if ofa_b is not None and ofa_f is not None:
                scale = torch.tensor([2.0 / W, 2.0 / H], device=image.device)
                coor1to2_flow_back = ofa_b[0] * scale       # [H,W,2] ratio-norm
                coor1to2_flow = ofa_f[0] * scale
                if _FLOW_PROFILE:
                    torch.cuda.synchronize()
                    _profile_add("mapping", "ofa",
                                 (time.perf_counter() - _t0) * 1000.0, 0)
                if ds != 1:
                    coor1to2_flow = F.interpolate(coor1to2_flow.permute(2,0,1)[None], scale_factor=1.0/ds, mode='bilinear', align_corners=False)[0].permute(1,2,0)
                    coor1to2_flow_back = F.interpolate(coor1to2_flow_back.permute(2,0,1)[None], scale_factor=1.0/ds, mode='bilinear', align_corners=False)[0].permute(1,2,0)
                self.flow = coor1to2_flow.half()
                self.flow_back = coor1to2_flow_back.half()
                if not return_full:
                    return self.flow.float(), self.flow_back.float()
                return coor1to2_flow, coor1to2_flow_back
            # OFA unavailable: fall through to RAFT below

        fs = int(os.environ.get("FLOW4D_FLOW_SCALE", "1"))
        need_fwd = not tracking
        category = "tracking" if tracking else "mapping"
        n_raft = 2 if need_fwd else 1
        if _FLOW_PROFILE:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        coor1to2_flow, coor1to2_flow_back = self._raft_pair(
            image, image_last, _FLOW_ITERS, fs, need_fwd)
        if _FLOW_PROFILE:
            torch.cuda.synchronize()
            _profile_add(category, "base", (time.perf_counter() - _t0) * 1000.0, n_raft)

        if _FLOW_REGION:
            # mixed-precision arm: low-precision pass + region blend. The blend
            # mask lives in the CURRENT frame grid: exact for flow_back; for
            # flow_fwd (last-frame grid) it is an approximation (disclosed).
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _t1 = time.perf_counter()
            lo_flow, lo_back = self._raft_pair(
                image, image_last, _FLOW_LO_ITERS, _FLOW_LO_SCALE, need_fwd)
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _profile_add(category, "lo", (time.perf_counter() - _t1) * 1000.0, n_raft)
            region = self._study_region(coor1to2_flow_back, image.shape[1:])
            hi_in_region = _FLOW_REGION in ("mask_hi_dyn", "mag_hi_top")
            m = region if hi_in_region else ~region
            coor1to2_flow_back = torch.where(m[..., None], coor1to2_flow_back, lo_back)
            if need_fwd:
                coor1to2_flow = torch.where(m[..., None], coor1to2_flow, lo_flow)
            if _FLOW_PROFILE:
                _profile_add(category, "blend", 0.0, 0,
                             region_frac=float(region.float().mean()))

        if ds != 1:
            assert ds > 1 and isinstance(ds, int)
            coor1to2_flow_final = F.interpolate(coor1to2_flow.permute(2,0,1).unsqueeze(0), scale_factor=1/ds, mode='bilinear', align_corners=False).squeeze(0).permute(1,2,0)
            coor1to2_flow_back_final = F.interpolate(coor1to2_flow_back.permute(2,0,1).unsqueeze(0), scale_factor=1/ds, mode='bilinear', align_corners=False).squeeze(0).permute(1,2,0)   
        elif not tracking:
            coor1to2_flow_final = coor1to2_flow
            coor1to2_flow_back_final = coor1to2_flow_back

        if not tracking:
            # grand adaptation (user-approved 12-11): memoized flows stored in
            # fp16 -- backend retains every keyframe's cache (~5.5MB/frame fp32),
            # structural OOM on 8GB for long sequences. Upcast on read keeps
            # downstream dtypes; ~1e-3 sub-pixel quantization disclosed in report.
            self.flow = coor1to2_flow_final.half()
            self.flow_back = coor1to2_flow_back_final.half()
            if not return_full:
                return self.flow.float(), self.flow_back.float()
            else:
                return coor1to2_flow, coor1to2_flow_back
        else:
            return coor1to2_flow_back
    
    def induced_flow_back(self, prev_cam):
        """Innovation-1/4 building block: analytic backward flow (cur->prev)
        induced by depth + camera poses, in the same normalized [-1,1] grid
        units as generate_flow. Static-scene assumption; returns (flow, valid)."""
        H, W = self.image_height, self.image_width
        depth = torch.from_numpy(self.depth).to(self.device).squeeze().float()
        ys, xs = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32),
            torch.arange(W, device=self.device, dtype=torch.float32), indexing='ij')
        z = depth.clamp_min(1e-6)
        Pc = torch.stack([(xs - self.cx) / self.fx * z,
                          (ys - self.cy) / self.fy * z, z], dim=-1)
        R_cur, T_cur = self.R.float(), self.T.float()
        R_prev, T_prev = prev_cam.R.float(), prev_cam.T.float()
        Pw = (Pc - T_cur) @ R_cur          # R^T (Pc - T)
        Pp = Pw @ R_prev.t() + T_prev
        zp = Pp[..., 2]
        up = Pp[..., 0] / zp.clamp_min(1e-6) * self.fx + self.cx
        vp = Pp[..., 1] / zp.clamp_min(1e-6) * self.fy + self.cy
        fpx = torch.stack([up - xs, vp - ys], dim=-1)
        scale = torch.tensor([(W - 1) / 2.0, (H - 1) / 2.0], device=self.device)
        f_ind = fpx / scale
        valid = (torch.isfinite(depth) & (depth > 0) & (zp > 0.05)
                 & (up >= 0) & (up < W) & (vp >= 0) & (vp < H))
        return f_ind.float(), valid, up.float(), vp.float()

    def generate_flow_gated(self, image, image_last, prev_cam):
        """Innovation-1 proxy (FLOW4D_FLOW_GATE=1): closed-loop residual-gated
        backward flow. The 3D map already explains most pixels, so RAFT is
        only needed where the depth+pose induced flow fails to explain the
        photometric change. Frame-level skip when explained frac >= GATE_SKIP.
        Profiling: skipped frames log n_raft=0 under tracking|gate_skip; the
        RAFT fallback goes through generate_flow (tracking|base) as usual."""
        if _FLOW_PROFILE:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        f_ind, valid, up, vp = self.induced_flow_back(prev_cam)
        H, W = image.shape[1:]
        gx = (2.0 * up / (W - 1) - 1).clamp(-1.5, 1.5)
        gy = (2.0 * vp / (H - 1) - 1).clamp(-1.5, 1.5)
        grid = torch.stack([gx, gy], dim=-1)[None]
        warped = F.grid_sample(image_last[None], grid, mode='bilinear',
                               padding_mode='border', align_corners=True)[0]
        E = (image - warped).abs().mean(dim=0)
        static = valid & (E < _GATE_TAU)
        frac = float(static.float().mean())
        if _FLOW_GATE_MODE >= 3:
            # Step-2 NVOFA ASIC path (no frame skip: mode 3 is the pure-OFA
            # ablation, mode 4 the tri-modal physical arbitration).
            ofa = self._ofa_flow(image, image_last)
            if ofa is None:
                flow_raft = self.generate_flow(image, image_last, tracking=True)
                return torch.where(static[..., None], f_ind, flow_raft)
            ofa_px, cost = ofa
            sx, sy = (W - 1) / 2.0, (H - 1) / 2.0
            ofa_norm = torch.stack([ofa_px[..., 0] / sx, ofa_px[..., 1] / sy], dim=-1)
            if _FLOW_GATE_MODE == 3:
                if _FLOW_PROFILE:
                    torch.cuda.synchronize()
                    _profile_add("tracking", "ofa_raw",
                                 (time.perf_counter() - _t0) * 1000.0, 0)
                return ofa_norm
            # mode 4: tri-modal arbitration on (HW cost, |f_ofa-f_ind|, grad).
            f_ind_px = torch.stack([f_ind[..., 0] * sx, f_ind[..., 1] * sy], dim=-1)
            agree = (ofa_px - f_ind_px).norm(dim=-1) < _OFA_AGREE_PX
            gray = image.mean(dim=0) * 255.0
            gx = torch.zeros_like(gray); gy = torch.zeros_like(gray)
            gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
            gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
            textured = (gx.abs() + gy.abs()) > _OFA_GRAD_TAU
            confident = cost < _OFA_COST_TAU
            rigid = valid & agree                     # sub-pixel exact 3D flow
            big = confident & textured & ~agree       # OFA-seeded large motion
            amb_fallback = torch.where(valid[..., None], f_ind, ofa_norm)
            out = torch.where(rigid[..., None], f_ind, amb_fallback)
            if bool(big.any()):
                refined = self._local_corr_refine(image, image_last, ofa_norm, big)
                out = torch.where(big[..., None], refined, out)
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _profile_add("tracking", "ofa_arb",
                             (time.perf_counter() - _t0) * 1000.0, 0,
                             region_frac=float(rigid.float().mean()),
                             big_frac=float(big.float().mean()))
            return out
        if frac >= _GATE_SKIP:
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _profile_add("tracking", "gate_skip",
                             (time.perf_counter() - _t0) * 1000.0, 0,
                             region_frac=frac)
            return f_ind
        if _FLOW_GATE_MODE >= 2:
            # Phase-2 full paradigm: NO RAFT at all. Unexplained regions get
            # sparse local-correlation refinement seeded by the induced flow
            # (winner-take-all photometric search over a 5x5 shift volume,
            # 2 sweeps + sub-pixel gradient polish), O(50 warps) vs RAFT.
            out = self._local_corr_refine(image, image_last, f_ind, ~static)
            if _FLOW_PROFILE:
                torch.cuda.synchronize()
                _profile_add("tracking", "gate_p2",
                             (time.perf_counter() - _t0) * 1000.0, 0,
                             region_frac=frac)
            return out
        flow_raft = self.generate_flow(image, image_last, tracking=True)
        out = torch.where(static[..., None], f_ind, flow_raft)
        if _FLOW_PROFILE:
            _profile_add("tracking", "gate_blend", 0.0, 0, region_frac=frac)
        return out

    def _ofa_flow(self, image, image_last):
        """NVOFA backward flow (cur->prev) in pixels + HW cost (uint8, lower =
        more confident). Inputs are float [0,1] CHW; the ASIC takes uint8 HWC.
        Returns None when OFA is unavailable."""
        H, W = image.shape[1:]
        sess = _ofa_session(W, H)
        if sess is None:
            return None
        cur8 = (image.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
        prev8 = (image_last.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
        f_px, cost = sess.execute(cur8, prev8)
        return f_px, cost

    def _local_corr_refine(self, image, image_last, f_init, refine_mask,
                           iters=2, radius=2):
        """Phase-2 innovation-1: sparse local correlation refinement. For
        pixels in refine_mask, search integer shifts in [-radius,radius]^2
        (normalized grid units) minimizing the photometric warp residual,
        then one sub-pixel gradient polish. Static pixels keep f_init."""
        H, W = image.shape[1:]
        ys, xs = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32),
            torch.arange(W, device=self.device, dtype=torch.float32), indexing='ij')
        gx0 = 2.0 * xs / (W - 1) - 1
        gy0 = 2.0 * ys / (H - 1) - 1
        sx, sy = (W - 1) / 2.0, (H - 1) / 2.0
        f = f_init.clone()

        def warp_err(flow):
            gx = gx0 + flow[..., 0] * 2.0 / (W - 1) * sx
            gy = gy0 + flow[..., 1] * 2.0 / (H - 1) * sy
            grid = torch.stack([gx, gy], dim=-1)[None]
            w = F.grid_sample(image_last[None], grid, mode='bilinear',
                              padding_mode='border', align_corners=True)[0]
            return (image - w).abs().mean(dim=0), w

        best_E, _ = warp_err(f)
        for _ in range(iters):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    f_try = f.clone()
                    f_try[..., 0] += dx / sx
                    f_try[..., 1] += dy / sy
                    E_try, _ = warp_err(f_try)
                    imp = refine_mask & (E_try < best_E)
                    f = torch.where(imp[..., None], f_try, f)
                    best_E = torch.where(imp, E_try, best_E)
        # sub-pixel polish: one clamped gradient step on the refined region
        E, w = warp_err(f)
        gy_img, gx_img = torch.gradient(w.mean(dim=0))
        g2 = gx_img ** 2 + gy_img ** 2 + 1e-6
        step_x = ((image - w).mean(dim=0) * gx_img / g2).clamp(-1.0, 1.0)
        step_y = ((image - w).mean(dim=0) * gy_img / g2).clamp(-1.0, 1.0)
        f[..., 0] += torch.where(refine_mask, step_x / sx, torch.zeros_like(step_x))
        f[..., 1] += torch.where(refine_mask, step_y / sy, torch.zeros_like(step_y))
        return f

    def merge_images_with_text(self, imgs, texts=None):
        # Ensure all are RGB
        imgs = [im.convert("RGB") for im in imgs]
        if texts is None:
            texts = [f"Image {i+1}" for i in range(len(imgs))]

        # Get sizes
        widths, heights = zip(*(im.size for im in imgs))
        max_h = max(heights)

        margin = 40
        text_space = 40
        out_w = sum(widths) + margin * (len(imgs) + 1)
        out_h = max_h + margin * 2 + text_space

        merged = Image.new("RGB", (out_w, out_h), "white")

        # Draw images
        x_offset = margin
        draw = ImageDraw.Draw(merged)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()

        for im, txt, w, h in zip(imgs, texts, widths, heights):
            merged.paste(im, (x_offset, margin))
            tx = x_offset + (w - draw.textlength(txt, font=font)) // 2
            ty = margin + h + 10
            draw.text((tx, ty), txt, fill="black", font=font)
            x_offset += w + margin

        return merged
    
    def save_flow(self, flow_start, flow, gt, save_path='fwd.png'):
        if flow_start is not None:
            flow_start_image = Image.fromarray(flow_viz.flow_to_image(flow_start.detach().cpu().numpy()))
            flow_image = Image.fromarray(flow_viz.flow_to_image(flow.detach().cpu().numpy()))
            gt_image = Image.fromarray(flow_viz.flow_to_image(gt.detach().cpu().numpy()))
            merged_image = self.merge_images_with_text([flow_start_image, flow_image, gt_image], ["Start Flow", "Optimized Flow", "Ground Truth Flow"])
        else:
            flow_image = Image.fromarray(flow_viz.flow_to_image(flow.detach().cpu().numpy()))
            gt_image = Image.fromarray(flow_viz.flow_to_image(gt.detach().cpu().numpy()))
            merged_image = self.merge_images_with_text([flow_image, gt_image], ["Optimized Flow", "Ground Truth Flow"])
        merged_image.save(save_path)
    
    def warp_flow(self, img, flow):
        h, w = flow.shape[:2]
        flow_new = flow.copy()
        flow_new[:,:,0] += np.arange(w)
        flow_new[:,:,1] += np.arange(h)[:,np.newaxis]
    
        res = cv2.remap(img, flow_new, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        return res

    def compute_fwdbwd_mask(self, fwd_flow, bwd_flow):
        alpha_1 = 0.5
        alpha_2 = 0.5
    
        bwd2fwd_flow = self.warp_flow(bwd_flow, fwd_flow)
        fwd_lr_error = np.linalg.norm(fwd_flow + bwd2fwd_flow, axis=-1)
        fwd_mask = fwd_lr_error < alpha_1  * (np.linalg.norm(fwd_flow, axis=-1) \
                    + np.linalg.norm(bwd2fwd_flow, axis=-1)) + alpha_2
    
        fwd2bwd_flow = self.warp_flow(fwd_flow, bwd_flow)
        bwd_lr_error = np.linalg.norm(bwd_flow + fwd2bwd_flow, axis=-1)
    
        bwd_mask = bwd_lr_error < alpha_1  * (np.linalg.norm(bwd_flow, axis=-1) \
                    + np.linalg.norm(fwd2bwd_flow, axis=-1)) + alpha_2
    
        return fwd_mask, bwd_mask
    
    def clean(self):
        self.original_image = None
        self.depth = None
        self.grad_mask = None
        self.motion_mask = None

        self.cam_rot_delta = None
        self.cam_trans_delta = None

        self.exposure_a = None
        self.exposure_b = None
    
    def clean_key(self):
        self.grad_mask = None
