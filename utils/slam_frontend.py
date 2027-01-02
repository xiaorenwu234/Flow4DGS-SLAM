import time
import math

import numpy as np
import torch
import torch.multiprocessing as mp

from gaussian_splatting.gaussian_renderer import render, get_dynamic_mask, render_flow
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from gui import gui_utils
from utils.camera_utils import Camera
from utils.eval_utils import eval_ate, save_gaussians
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.slam_utils import get_loss_tracking, get_median_depth, get_loss_network, pearson_loss
from gaussian_splatting.utils.loss_utils import l1_loss, ssim
import os
import gc
import json
import atexit
import matplotlib.pyplot as plt
import random
from utils.slam_backend import segment_motion_parametric, fit_twist_weighted, pixels_to_flow_units, flow_to_pixels
import torch.nn.functional as F
from utils.pose_utils import SE3_exp, scale_se3_step, SO3_exp, so3_log


def flow_to_pixels(flow_norm, H, W, mode='grid'):
    if mode == 'pixel':
        return flow_norm
    if mode == 'grid':
        sx, sy = (W - 1) / 2.0, (H - 1) / 2.0
    elif mode == 'ratio':
        sx, sy = float(W), float(H)
    else:
        raise ValueError("flow_mode must be 'grid' | 'ratio' | 'pixel'")
    scale = torch.tensor([sx, sy], device=flow_norm.device, dtype=flow_norm.dtype)[:, None, None]
    return flow_norm * scale

def build_interaction_matrix(depth, K):
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    y, x = torch.meshgrid(torch.arange(H, device=depth.device, dtype=depth.dtype),
                          torch.arange(W, device=depth.device, dtype=depth.dtype), indexing='ij')
    u, v = x, y
    Z = depth.clamp_min(1e-6)
    du_dt = torch.stack([-fx/Z, torch.zeros_like(Z), (u-cx)/Z], dim=-1)
    dv_dt = torch.stack([ torch.zeros_like(Z), -fy/Z, (v-cy)/Z], dim=-1)
    du_dw = torch.stack([ (u-cx)*(v-cy)/fy, -(fx + (u-cx)*(u-cx)/fx), (v-cy) ], dim=-1)
    dv_dw = torch.stack([ (fy + (v-cy)*(v-cy)/fy), -(u-cx)*(v-cy)/fx, -(u-cx) ], dim=-1)
    L_top = torch.cat([du_dt, du_dw], dim=-1)
    L_bot = torch.cat([dv_dt, dv_dw], dim=-1)
    L = torch.stack([L_top, L_bot], dim=2).reshape(-1, 6)  # [2HW,6]
    return L

def predict_rigid_flow_px(depth, K, xi):
    H, W = depth.shape
    L = build_interaction_matrix(depth, K)                # [2HW,6]
    fhat = (L @ xi).reshape(H, W, 2).permute(2,0,1)       # [2,H,W] in pixels
    return fhat

def robust_median_residual(flow_meas_px, rigid_flow_px, valid_mask):
    """Median L2 residual over valid pixels."""
    resid = (flow_meas_px - rigid_flow_px).pow(2).sum(0).sqrt()
    rv = resid[valid_mask]
    if rv.numel() == 0:
        return torch.tensor(float('inf'), device=flow_meas_px.device)
    return rv.median()

def warp_mask_from_tminus1(flow_t_to_tm1, mask_tm1, mode='bilinear', padding_mode='zeros'):
    """
    Backward-warp mask at t-1 into frame t using flow from t -> t-1.

    Args:
        flow_t_to_tm1: Tensor of shape [H, W, 2] or [B, H, W, 2], pixel units (u,v).
                       u is x-displacement (cols), v is y-displacement (rows).
        mask_tm1:     Tensor of shape [H, W], [1, H, W], or [B, 1, H, W].
                      Values will be sampled from this (e.g., {0,1} motion mask at t-1).
        mode:         'bilinear' (default) or 'nearest' for sampling.
        padding_mode: 'zeros' | 'border' | 'reflection' (what to do when sampling outside).
    Returns:
        mask_t: Tensor of shape [H, W] (if inputs unbatched) or [B, 1, H, W] (if batched).
    """
    # --- Normalize to batched shapes ---
    batched = flow_t_to_tm1.dim() == 4
    if not batched:
        flow = flow_t_to_tm1.unsqueeze(0)       # [1,H,W,2]
    else:
        flow = flow_t_to_tm1                     # [B,H,W,2]

    if mask_tm1.dim() == 2:
        mask = mask_tm1.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    elif mask_tm1.dim() == 3:  # [1,H,W] -> [1,1,H,W]
        mask = mask_tm1.unsqueeze(0) if mask_tm1.size(0) != 1 else mask_tm1.unsqueeze(1)
        if mask.dim() != 4:
            mask = mask_tm1.unsqueeze(0)
    else:
        mask = mask_tm1  # assume [B,1,H,W]

    B, H, W = flow.size(0), flow.size(1), flow.size(2)
    device = flow.device
    dtype = flow.dtype

    # --- Build base grid in normalized coords [-1,1] ---
    # grid_sample expects grid[..., 0] = x in [-1,1], grid[..., 1] = y in [-1,1]
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    base_x = (xx / (W - 1)) * 2 - 1  # [H,W]
    base_y = (yy / (H - 1)) * 2 - 1  # [H,W]
    base_grid = torch.stack([base_x, base_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)  # [B,H,W,2]

    # --- Convert pixel flow to normalized offsets and add to base grid ---
    # flow[...,0] = u (x), flow[...,1] = v (y) in pixels
    norm_flow = torch.empty_like(flow)
    norm_flow[..., 0] = flow[..., 0] * (2.0 / max(W - 1, 1))
    norm_flow[..., 1] = flow[..., 1] * (2.0 / max(H - 1, 1))
    grid = base_grid + norm_flow  # sampling locations in frame t-1 for each pixel in frame t

    # Ensure mask has batch & channel
    if mask.dim() == 3:  # [B,H,W] -> [B,1,H,W]
        mask = mask.unsqueeze(1)
    if mask.size(0) != B:
        # If a single mask is provided but multiple flows, broadcast it
        if mask.size(0) == 1:
            mask = mask.expand(B, -1, -1, -1)
        else:
            raise ValueError("Batch size of mask and flow must match, or mask batch must be 1.")

    # --- Sample: this performs the backward warp ---
    mask_t = F.grid_sample(
        mask, grid, mode=mode, align_corners=True, padding_mode=padding_mode
    )  # [B,1,H,W]

    # Squeeze if inputs were unbatched
    if not batched:
        return mask_t[0, 0]  # [H,W]
    return mask_t  # [B,1,H,W]

def _skew(omega):
    wx, wy, wz = omega[...,0], omega[...,1], omega[...,2]
    O = torch.zeros((*omega.shape[:-1], 3, 3), device=omega.device, dtype=omega.dtype)
    O[..., 0,1] = -wz; O[..., 0,2] =  wy
    O[..., 1,0] =  wz; O[..., 1,2] = -wx
    O[..., 2,0] = -wy; O[..., 2,1] =  wx
    return O




def vis_render_process(gaussians, pipeline_params, background, viewpoint, cur_frame_idx, save_dir, out_dir="track", mask=None):
    with torch.no_grad():
        render_pkg = render(
            viewpoint, gaussians, pipeline_params, background, mask=mask)
        viz_im = torch.clip(render_pkg["render"].permute(1, 2, 0).detach().cpu(), 0, 1)
        
        fig, ax = plt.subplots(figsize=(8, 8))  # the size of the figure
        cax = ax.imshow(viz_im)
        ax.axis('off')
        # save the figure
        os.makedirs(save_dir, exist_ok=True)
        process_dir = os.path.join(save_dir, out_dir)
        os.makedirs(process_dir, exist_ok=True)
        save_path = os.path.join(process_dir, f"{cur_frame_idx}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0, dpi=300)
        plt.close()
        return
        

        

class FrontEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.background = None
        self.pipeline_params = None
        self.frontend_queue = None
        self.backend_queue = None
        self.q_main2vis = None
        self.q_vis2main = None

        self.initialized = False
        self.kf_indices = []
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []

        self.reset = True
        self.requested_init = False
        self.requested_keyframe = 0
        self.use_every_n_frames = 1

        self.gaussians = None
        self.cameras = dict()
        self.device = "cuda:0"
        self.pause = False
        self.dynamic_model = config["model_params"].get("dynamic_model", False)
        self.insertion = config["model_params"].get("insertion", False)
        self.flow_mask = config["model_params"].get("flow_mask", False)
        self.flow_cam = config["model_params"].get("flow_cam", False)
        self.flow_cam_thres = config["model_params"].get("flow_cam_thres", 5.0)
        self.flow_cam_maxt = config["model_params"].get("flow_cam_maxt", 0.01)
        self.flow_cam_maxr = config["model_params"].get("flow_cam_maxr", 0.1)

        self.dynamic_objects = 0

        # innovation-2 proxy: accumulate mask IoU vs GT motion_mask (BONN) and
        # dump to FLOW4D_EXPORT_DIR at process exit (eval_run reads it).
        self._seg_em_inter = 0
        self._seg_em_union = 0
        self._seg_em_n = 0
        self._temporal_logodds = None  # Direction-1: persistent dynamic belief
        self._prev_dyn_mask = None  # Innovation B: prev frame dynamic silhouette
        if os.environ.get("FLOW4D_SEG_EM", "2") != "0":
            atexit.register(self._dump_seg_em_iou)

    def _seg_em_mask(self, viewpoint, rp=None):
        """Innovation-2 proxy (FLOW4D_SEG_EM=1): soft dynamic mask from the
        static-map render residual, replacing YOLO prior + 30-iter IRLS
        (segment_motion_parametric). p_stat=sigmoid((tau-E)/scale); box
        smoothing (9x9 avg-pool) as the lightweight spatial regularizer.
        rp: optional precomputed static render (same call form) to reuse --
        in the GT path the tail render is identical, so no extra render.
        Returns (dynamic_bool_mask, residual E, p_stat)."""
        if rp is None:
            with torch.no_grad():
                rp = render(viewpoint, self.gaussians, self.pipeline_params,
                            self.background, dynamic=False, dx=None, ds=None, dr=None)
        gt = viewpoint.original_image.cuda()
        gt_d = torch.from_numpy(viewpoint.depth).cuda().squeeze().float()
        valid_d = (gt_d > 0.01) & (rp["opacity"].squeeze() > 0.5)
        E_d = (rp["depth"].squeeze() - gt_d).abs().clamp(max=1.0)
        tau = float(os.environ.get("FLOW4D_SEG_EM_TAU", "0.08"))
        # 大改2-P1: Adaptive tau decay — early frames use high threshold
        # to prevent mass misclassification before map converges.
        if int(os.environ.get("FLOW4D_ADAPTIVE_TAU", "0")) >= 1:
            tau_max = float(os.environ.get("FLOW4D_TAU_MAX", "0.35"))
            decay_k = float(os.environ.get("FLOW4D_TAU_DECAY", "8.0"))
            n_kf = len(self.kf_indices)
            tau = tau + (tau_max - tau) * math.exp(-n_kf / decay_k)
        scale = float(os.environ.get("FLOW4D_SEG_EM_SCALE", "0.03"))
        # Phase-2 full EM (FLOW4D_SEG_EM=2): alternate E-step (soft mask from
        # residual) and M-step (closed-form weighted exposure fit on confident
        # static pixels), 3 rounds; mode 1 = single E-step (Phase-1 proxy).
        n_em = 3 if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 2 else 1
        s_exp, o_exp = 1.0, 0.0
        for em_it in range(n_em):
            render_corr = s_exp * rp["render"] + o_exp
            E = (render_corr - gt).abs().mean(dim=0)
            E = E + 0.1 * torch.where(valid_d, E_d, torch.zeros_like(E_d))
            p_stat = torch.sigmoid((tau - E) / scale)
            if em_it < n_em - 1:
                ws = (p_stat > 0.9).float()
                x = rp["render"].mean(dim=0)
                y = gt.mean(dim=0)
                sw = ws.sum().clamp_min(1.0)
                sx = (ws * x).sum(); sy = (ws * y).sum()
                sx2 = (ws * x * x).sum(); sxy = (ws * x * y).sum()
                denom = (sw * sx2 - sx * sx).clamp_min(1e-6)
                s_exp = float(((sw * sxy - sx * sy) / denom).clamp(0.7, 1.4))
                o_exp = float(((sy - s_exp * sx) / sw).clamp(-0.2, 0.2))
        dyn = (p_stat < 0.5).float()
        dyn = F.avg_pool2d(dyn[None, None], 9, stride=1, padding=4)[0, 0]
        # Innovation A: epistemic opacity gate — unmapped regions (opacity<0.8)
        # have huge RGB residual vs white background but are NOT dynamic.
        # Force static birth; deferred promotion handles true motion later.
        if int(os.environ.get("FLOW4D_OPACITY_GATE", "1")) >= 1:
            _opa = rp["opacity"].squeeze()
            _unmapped = (_opa < 0.8)
            dyn = dyn * (~_unmapped).float()
            p_stat = torch.where(_unmapped, torch.ones_like(p_stat), p_stat)
        # B2: Geometric foreground gate — dynamic birth requires sensor depth
        # significantly closer than rendered static depth (>5cm).
        # Pure RGB residual with consistent depth stays static.
        if int(os.environ.get("FLOW4D_GEOM_DYN_GATE", "0")) >= 1:
            _render_d = rp["depth"].squeeze()
            _depth_diff = _render_d - gt_d  # positive = sensor closer (foreground)
            _geom_fg = (_depth_diff > 0.05) & valid_d  # sensor >5cm closer
            # S2: flow rigid outlier supplement — pixels where NVOFA flow
            # deviates >3px from rigid prediction are also dynamic
            _flow_outlier = torch.zeros_like(_geom_fg)
            if hasattr(viewpoint, '_flow_back_px') and viewpoint._flow_back_px is not None:
                _fb = viewpoint._flow_back_px  # [2,H,W] in pixels
                if _fb.dim() == 3 and _fb.shape[0] == 2:
                    _fb_mag = _fb.norm(dim=0)
                    _static_med = _fb_mag[~(dyn > 0.5)].median() if (~(dyn > 0.5)).any() else torch.tensor(0.0, device=_fb.device)
                    _flow_outlier = (_fb_mag - _static_med).abs() > 3.0
            _opa2 = rp["opacity"].squeeze()
            _new_area = (_opa2 < 0.5)
            _dyn_cond = _geom_fg | _new_area | _flow_outlier
            dyn = dyn * _dyn_cond.float()
            p_stat = torch.where(_dyn_cond, p_stat, torch.ones_like(p_stat))
        return dyn > 0.5, E, p_stat

    def _seg_em_iou_update(self, viewpoint):
        d = os.environ.get("FLOW4D_FLOW_REGION_MASK_DIR", "")
        if not d:
            return
        fp = os.path.join(d, f"{viewpoint.uid:06d}.npy")
        if not os.path.isfile(fp):
            return
        gt_dyn = torch.from_numpy(np.load(fp) > 0).to(viewpoint.motion_mask.device)
        pred_dyn = ~viewpoint.motion_mask
        if gt_dyn.shape != pred_dyn.shape:
            gt_dyn = F.interpolate(gt_dyn[None, None].float(),
                                   size=pred_dyn.shape, mode='nearest')[0, 0].bool()
        self._seg_em_inter += int((gt_dyn & pred_dyn).sum())
        self._seg_em_union += int((gt_dyn | pred_dyn).sum())
        self._seg_em_n += 1

    def _dump_seg_em_iou(self):
        if not self._seg_em_n:
            return
        out_dir = os.environ.get("FLOW4D_EXPORT_DIR", "")
        if not out_dir:
            return
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "seg_em_iou.json"), "w") as f:
            json.dump(dict(mask_iou=self._seg_em_inter / max(1, self._seg_em_union),
                           n_frames=self._seg_em_n,
                           inter=self._seg_em_inter, union=self._seg_em_union), f)

    def set_hyperparams(self):
        self.save_dir = self.config["Results"]["save_dir"]
        self.save_results = self.config["Results"]["save_results"]
        self.save_trj = self.config["Results"]["save_trj"]
        self.save_trj_kf_intv = self.config["Results"]["save_trj_kf_intv"]

        self.tracking_itr_num = self.config["Training"]["tracking_itr_num"]
        self.kf_interval = self.config["Training"]["kf_interval"]
        # Plan B: sparse keyframes via env override
        if os.environ.get("FLOW4D_KF_INTERVAL", ""):
            self.kf_interval = int(os.environ["FLOW4D_KF_INTERVAL"])
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = self.config["Training"]["single_thread"]

    def add_new_keyframe(self, cur_frame_idx, depth=None, opacity=None, init=False):
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        self.kf_indices.append(cur_frame_idx)
        viewpoint = self.cameras[cur_frame_idx]
        gt_img = viewpoint.original_image.cuda()
        valid_rgb = (gt_img.sum(dim=0) > rgb_boundary_threshold)[None]
        if self.monocular:
            if depth is None:
                initial_depth = 2 * torch.ones(1, gt_img.shape[1], gt_img.shape[2])
                initial_depth += torch.randn_like(initial_depth) * 0.3
            else:
                depth = depth.detach().clone()
                opacity = opacity.detach()
                use_inv_depth = False
                if use_inv_depth:
                    inv_depth = 1.0 / depth
                    inv_median_depth, inv_std, valid_mask = get_median_depth(
                        inv_depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        inv_depth > inv_median_depth + inv_std,
                        inv_depth < inv_median_depth - inv_std,
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    inv_depth[invalid_depth_mask] = inv_median_depth
                    inv_initial_depth = inv_depth + torch.randn_like(
                        inv_depth
                    ) * torch.where(invalid_depth_mask, inv_std * 0.5, inv_std * 0.2)
                    initial_depth = 1.0 / inv_initial_depth
                else:
                    median_depth, std, valid_mask = get_median_depth(
                        depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        depth > median_depth + std, depth < median_depth - std
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    depth[invalid_depth_mask] = median_depth
                    initial_depth = depth + torch.randn_like(depth) * torch.where(
                        invalid_depth_mask, std * 0.5, std * 0.2
                    )

                initial_depth[~valid_rgb] = 0 
            return initial_depth.cpu().numpy()[0]
        
        initial_depth = torch.from_numpy(viewpoint.depth).unsqueeze(0)
        initial_depth[~valid_rgb.cpu()] = 0
        if self.dynamic_model:
            initial_depth = initial_depth.detach().clone()  
            if (not self.insertion) or init:
                initial_depth[0][~viewpoint.motion_mask.cpu().numpy()] = 0
        return initial_depth[0].numpy()

    def initialize(self, cur_frame_idx, viewpoint):
        self.initialized = not self.monocular
        self.kf_indices = []
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

        print('SETTING GT POSE DURING INITIALIZATION')

        # Initialise the frame at the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        self.kf_indices = []
        depth_map = self.add_new_keyframe(cur_frame_idx, init=True)
        self.request_init(cur_frame_idx, viewpoint, depth_map)
        self.reset = False

            

    def _temporal_evidence_filter(self, viewpoint, flow_back, p_stat, raw_mask):
        """Direction-1: Temporal Transport Evidence. Warp previous log-odds
        belief via OFA backward flow, then Bayesian update with current
        frame evidence. Only persistent multi-frame motion survives;
        isolated highlights/noise decay automatically."""
        H, W = p_stat.shape
        device = p_stat.device
        alpha = float(os.environ.get("FLOW4D_TEMPORAL_ALPHA", "2.0"))
        decay = float(os.environ.get("FLOW4D_TEMPORAL_DECAY", "0.8"))
        # current evidence: positive for dynamic, negative for static
        evidence = alpha * (1.0 - 2.0 * p_stat)  # [H,W], +alpha if dyn, -alpha if stat
        if self._temporal_logodds is not None and self._temporal_logodds.shape == (H, W):
            # warp prev log-odds to current frame using backward flow
            # flow_back: [H,W,2] ratio-normalized (px*2/[W,H])
            yy, xx = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32), indexing='ij')
            base_x = 2.0 * xx / (W - 1) - 1.0
            base_y = 2.0 * yy / (H - 1) - 1.0
            # backward flow tells where current pixel came from in prev
            grid_x = base_x + flow_back[..., 0] * (W / (W - 1))
            grid_y = base_y + flow_back[..., 1] * (H / (H - 1))
            grid = torch.stack([grid_x, grid_y], dim=-1)[None]  # [1,H,W,2]
            prev_lo = self._temporal_logodds[None, None]  # [1,1,H,W]
            warped = F.grid_sample(prev_lo, grid, mode='bilinear',
                                   padding_mode='zeros', align_corners=True)[0, 0]
            # Bayesian log-odds update with decay
            lo = decay * warped + evidence
        else:
            # first frame: initialize from current evidence
            lo = evidence
        # clamp for numerical stability
        lo = lo.clamp(-6.0, 6.0)
        self._temporal_logodds = lo.detach()
        # final mask: sigmoid(lo) > 0.5 equivalent to lo > 0
        # apply spatial smoothing (same 9x9 as EM)
        dyn_prob = torch.sigmoid(lo)
        dyn_smooth = F.avg_pool2d(dyn_prob[None, None], 9, stride=1, padding=4)[0, 0]
        result = dyn_smooth > 0.5
        # High-confidence bypass: pixels with very low p_stat (strong EM dynamic
        # evidence) promote immediately, bypassing spatial smoothing dilution.
        # Fixes fast/small objects (AV2 cars) that exit view before K-frame window.
        if int(os.environ.get("FLOW4D_TEMPORAL_BYPASS", "0")) >= 1:
            _hi_conf = (p_stat < 0.15)
            result = result | _hi_conf
        return result

    def _static_proof_mask(self, viewpoint):
        """大改1a: Geometric Static-Proof via multi-view sensor depth
        reprojection. A pixel is 'static-proven' if its sensor depth is
        geometrically consistent across >=2 historical keyframes AND
        normalized color matches (immune to exposure/highlights).
        Returns bool mask [H,W]: True = proven static (override dynamic)."""
        if viewpoint.depth is None:
            _h, _w = viewpoint.original_image.shape[1:]
            return torch.zeros(_h, _w, dtype=torch.bool, device='cuda')
        device = viewpoint.original_image.device
        H, W = viewpoint.depth.shape[:2]
        gt_d = torch.from_numpy(viewpoint.depth).cuda().squeeze().float()
        K = viewpoint.intrinsic.cuda().float()
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        # current pose (GT or estimated)
        R_t = viewpoint.R.float().to(device)
        T_t = viewpoint.T.float().to(device)
        # pixel grid
        vv, uu = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32), indexing='ij')
        valid = (gt_d > 0.05) & (gt_d < 10.0)
        # back-project current pixels to 3D camera coords
        z = gt_d.clamp(min=0.01)
        x_cam = (uu - cx) / fx * z
        y_cam = (vv - cy) / fy * z
        P_cam = torch.stack([x_cam, y_cam, z], dim=-1)  # [H,W,3]
        # camera-to-world: P_world = R^T @ (P_cam - T)
        P_world = (P_cam - T_t) @ R_t  # R_t is [3,3], broadcast over [H,W,3]
        # reference keyframes: last 3 with valid depth (excluding current)
        kf_refs = [i for i in self.kf_indices
                   if i != viewpoint.uid and self.cameras[i].depth is not None][-3:]
        if len(kf_refs) < 2:
            return torch.zeros(H, W, dtype=torch.bool, device=device)
        delta_z = float(os.environ.get("FLOW4D_PROOF_DZ", "0.06"))
        ncc_thr = float(os.environ.get("FLOW4D_PROOF_NCC", "0.6"))
        proof_count = torch.zeros(H, W, device=device)
        gt_img = viewpoint.original_image.cuda().float()  # [3,H,W]
        for kf_idx in kf_refs:
            kf = self.cameras[kf_idx]
            kf_d = torch.from_numpy(kf.depth).cuda().squeeze().float()
            R_k = kf.R.float().to(device)
            T_k = kf.T.float().to(device)
            K_k = kf.intrinsic.cuda().float()
            # world-to-kf-camera: P_k = R_k @ P_world + T_k
            P_k = P_world @ R_k.T + T_k  # [H,W,3]
            z_k = P_k[..., 2].clamp(min=0.01)
            u_k = K_k[0, 0] * P_k[..., 0] / z_k + K_k[0, 2]
            v_k = K_k[1, 1] * P_k[..., 1] / z_k + K_k[1, 2]
            # normalized grid for sampling kf depth
            gx = 2.0 * u_k / (W - 1) - 1.0
            gy = 2.0 * v_k / (H - 1) - 1.0
            grid = torch.stack([gx, gy], dim=-1)[None]  # [1,H,W,2]
            kf_d_s = F.grid_sample(kf_d[None, None], grid, mode='nearest',
                                   padding_mode='zeros', align_corners=True)[0, 0]
            in_bounds = (u_k >= 0) & (u_k < W) & (v_k >= 0) & (v_k < H)
            depth_ok = (z_k - kf_d_s).abs() < delta_z
            # color NCC: sample kf image at reprojected coords, compare
            kf_img = kf.original_image.cuda().float()[None]  # [1,3,H,W]
            kf_rgb = F.grid_sample(kf_img, grid, mode='bilinear',
                                   padding_mode='zeros', align_corners=True)[0]  # [3,H,W]
            # normalized color diff (mean-subtracted per-channel → exposure immune)
            cur_mean = gt_img.mean(dim=(1, 2), keepdim=True)
            kf_mean = kf_rgb.mean(dim=(1, 2), keepdim=True)
            cur_n = gt_img - cur_mean
            kf_n = kf_rgb - kf_mean
            # per-pixel cosine similarity of normalized RGB
            dot = (cur_n * kf_n).sum(dim=0)
            norm_c = cur_n.norm(dim=0).clamp(min=1e-6)
            norm_k = kf_n.norm(dim=0).clamp(min=1e-6)
            ncc = dot / (norm_c * norm_k)
            color_ok = ncc > ncc_thr
            proof_count += (valid & in_bounds & depth_ok & color_ok).float()
        # static proof: consistent in >= 2 keyframes
        return proof_count >= 2.0

    def _tracking_gt(self, viewpoint, prev, cur_frame_idx, last_keyframe_idx):
        """grand GT-Pose protocol replacement for tracking(): inject the GT
        pose directly, keep the flow_mask dynamic-motion segmentation (its
        inputs -- images/depth/intrinsic/motion_mask -- do not depend on the
        camera pose, so the mask is identical to the official path), and do
        ONE no-grad render with the same call form as the official tracking()
        tail so run() still gets median_depth / n_touched for keyframing.
        No pose_optimizer, no flow_cam twist estimate, no tracking loop."""
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        # SEG_EM render reuse: one no-grad STATIC-ONLY render serves both the EM
        # mask and the tail median_depth/n_touched readout. Must filter dynamic
        # gaussians (mask=dygs==False) exactly like tracking()'s _post_rp, else
        # stale dynamic points smear the static reference -> inflated motion mask
        # and a collapsed static skeleton (this confounded the GT ceiling probe).
        _fast = int(os.environ.get("FLOW4D_FAST", "0")) >= 1
        _em_rp = None
        if self.flow_mask and int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1:
            with torch.no_grad():
                _em_rp = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background,
                    dynamic=False, dx=None, ds=None, dr=None,
                    mask=(self.gaussians.dygs == False))

        if self.flow_mask:
            if int(os.environ.get("FLOW4D_FLOW_GATE", "4")) >= 1:
                flow_back = viewpoint.generate_flow_gated(
                    viewpoint.original_image.cuda(), prev.original_image.cuda(), prev)
            else:
                flow_back = viewpoint.generate_flow(
                    viewpoint.original_image.cuda(), prev.original_image.cuda(),
                    tracking=True)
            depth_tensor = torch.from_numpy(viewpoint.depth).cuda().squeeze().type(torch.float32)
            # Mirror tracking()'s S2 gate (L1035-1043): store flow_back in pixel
            # units so _seg_em_mask's residual motion gating matches the official
            # path; without it the GT path segments on a different condition.
            _Hf, _Wf = depth_tensor.shape
            if flow_back is not None:
                _fb_px = flow_back.clone()
                if _fb_px.dim() == 3 and _fb_px.shape[-1] == 2:
                    _fb_px[..., 0] *= _Wf / 2.0
                    _fb_px[..., 1] *= _Hf / 2.0
                    viewpoint._flow_back_px = _fb_px.permute(2, 0, 1)  # [2,H,W]
                else:
                    viewpoint._flow_back_px = None
            else:
                viewpoint._flow_back_px = None
            if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1:
                flow_mask, _E, _pstat = self._seg_em_mask(viewpoint, rp=_em_rp)
            else:
                results = segment_motion_parametric(
                    depth_tensor,
                    flow_back.permute(2, 0, 1),
                    viewpoint.intrinsic.cuda(),
                    flow_mode='grid',
                    ds=1,
                    robust_iters=30,
                    k_mad=self.flow_cam_thres,
                    motion_mask=viewpoint.motion_mask.cuda(),
                )
                flow_mask = results['mask_bool']
                _pstat = (~flow_mask).float()

            # Direction-1: Temporal Transport Evidence (FLOW4D_TEMPORAL_SEG=1).
            # Bayesian log-odds filter: warp prev dynamic belief via OFA flow,
            # accumulate evidence across frames. Only persistent motion survives.
            if int(os.environ.get("FLOW4D_TEMPORAL_SEG", "1")) >= 1:
                flow_mask = self._temporal_evidence_filter(
                    viewpoint, flow_back, _pstat, flow_mask)

            # 大改1a: Geometric Static-Proof override (FLOW4D_STATIC_PROOF=1).
            # Mirror tracking() FAST: only re-claim static on keyframe-boundary
            # frames (>=5 since last kf) so the GT path matches the official one.
            if int(os.environ.get("FLOW4D_STATIC_PROOF", "1")) >= 1:
                if not _fast or (cur_frame_idx - last_keyframe_idx) >= 5:
                    _proof = self._static_proof_mask(viewpoint)
                    flow_mask = flow_mask & (~_proof)

            # Innovation B: Causal Disocclusion Carving.
            # Pixels that were inside prev dynamic silhouette but now have
            # opacity>=0.8 are newly-exposed static background, NOT dynamic.
            if int(os.environ.get("FLOW4D_DISOCCLUSION", "1")) >= 1:
                if self._prev_dyn_mask is not None and _em_rp is not None:
                    H, W = flow_mask.shape
                    _pb = flow_back
                    yy, xx = torch.meshgrid(
                        torch.arange(H, device=flow_mask.device, dtype=torch.float32),
                        torch.arange(W, device=flow_mask.device, dtype=torch.float32), indexing='ij')
                    gx = 2.0 * xx / (W - 1) - 1.0 + _pb[..., 0] * (W / (W - 1))
                    gy = 2.0 * yy / (H - 1) - 1.0 + _pb[..., 1] * (H / (H - 1))
                    grid = torch.stack([gx, gy], dim=-1)[None]
                    warped_dyn = F.grid_sample(
                        self._prev_dyn_mask[None, None].float(), grid,
                        mode='nearest', padding_mode='zeros', align_corners=True)[0, 0] > 0.5
                    _opa_now = _em_rp["opacity"].squeeze()
                    disoccluded = warped_dyn & (_opa_now >= 0.8)
                    flow_mask = flow_mask & (~disoccluded)
                self._prev_dyn_mask = flow_mask.detach().clone()

            viewpoint.motion_mask = viewpoint.motion_mask & (~flow_mask)
            if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1:
                self._seg_em_iou_update(viewpoint)

        # Release the per-frame flow pixel buffer (mirror official cleanup).
        if self.flow_mask:
            viewpoint._flow_back_px = None

        if _em_rp is not None:
            render_pkg = _em_rp
        else:
            with torch.no_grad():
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background,
                    dynamic=False, dx=None, ds=None, dr=None,
                    mask=(self.gaussians.dygs == False))
        self.median_depth = get_median_depth(render_pkg["depth"], render_pkg["opacity"])
        return render_pkg

    def _pnp_warm_start(self, viewpoint, prev, cur_frame_idx):
        """Innovation-4: PnP pose from static anchors + NVOFA flow.
        Replaces blind copy-prev with closed-form 3D-2D alignment."""
        import cv2
        try:
            from utils.camera_utils import _ofa_session
            _H, _W = prev.image_height, prev.image_width
            _sess = _ofa_session(_W, _H)
            if _sess is None:
                return
            # Get forward flow (prev->cur) via OFA
            _prev8 = (prev.original_image.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _cur8 = (viewpoint.original_image.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _flow_fwd, _cost = _sess.execute(_prev8, _cur8)  # forward: prev->cur
            # Select static high-confidence anchors
            _static = prev.motion_mask if hasattr(prev, 'motion_mask') and prev.motion_mask is not None else torch.ones(_H, _W, dtype=torch.bool, device='cuda')
            _confident = _cost < 20
            _valid_d = torch.from_numpy(prev.depth).float().cuda() > 0.1 if prev.depth is not None else torch.zeros(_H, _W, dtype=torch.bool, device='cuda')
            _anchor_mask = _static & _confident & _valid_d
            # Subsample ~200 anchors
            _ys, _xs = torch.nonzero(_anchor_mask, as_tuple=True)
            if _ys.numel() < 30:
                return
            _idx = torch.randperm(_ys.numel(), device='cuda')[:200]
            _ay, _ax = _ys[_idx], _xs[_idx]
            # Back-project to 3D world using prev pose
            _d = torch.from_numpy(prev.depth).float().cuda()[_ay, _ax]
            _fx, _fy, _cx, _cy = prev.fx, prev.fy, prev.cx, prev.cy
            _xc = (_ax.float() - _cx) / _fx * _d
            _yc = (_ay.float() - _cy) / _fy * _d
            _pts_cam = torch.stack([_xc, _yc, _d], dim=1)  # (N,3) in prev cam
            # Transform to world: p_world = R^T @ (p_cam - T)
            _R_prev = prev.R.cuda()  # world->cam
            _T_prev = prev.T.cuda()
            _pts_world = (_pts_cam - _T_prev) @ _R_prev  # R^T via right-multiply
            # 2D observations in current frame: prev pixel + forward flow
            _flow_at = _flow_fwd[_ay, _ax]  # (N,2) dx,dy
            _pts_2d_cur = torch.stack([_ax.float() + _flow_at[:,0], _ay.float() + _flow_at[:,1]], dim=1)
            # Filter out-of-bounds
            _in_b = (_pts_2d_cur[:,0] >= 0) & (_pts_2d_cur[:,0] < _W) & (_pts_2d_cur[:,1] >= 0) & (_pts_2d_cur[:,1] < _H)
            if _in_b.sum() < 20:
                return
            _pts_world_np = _pts_world[_in_b].cpu().numpy().astype(np.float64)
            _pts_2d_np = _pts_2d_cur[_in_b].cpu().numpy().astype(np.float64)
            _K = np.array([[_fx, 0, _cx], [0, _fy, _cy], [0, 0, 1]], dtype=np.float64)
            _ok, _rvec, _tvec, _inliers = cv2.solvePnPRansac(_pts_world_np, _pts_2d_np, _K, None, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=3.0, iterationsCount=100)
            if _ok:
                _R_pnp, _ = cv2.Rodrigues(_rvec)
                viewpoint.R = torch.from_numpy(_R_pnp).float().to(viewpoint.device)
                viewpoint.T = torch.from_numpy(_tvec.flatten()).float().to(viewpoint.device)
        except Exception:
            pass  # fallback to copy-prev

    def _sensor_geom_init(self, viewpoint, prev, cur_frame_idx):
        """B1: Sensor Frame-to-Frame geometric initial pose.
        Uses prev sensor RGB+depth + NVOFA (cost<20, static mask) → local 3D-2D PnP
        → relative increment → compose with prev pose. No map, no clamp."""
        import cv2
        try:
            from utils.camera_utils import _ofa_session
            _H, _W = prev.image_height, prev.image_width
            _sess = _ofa_session(_W, _H)
            if _sess is None:
                return False
            _prev8 = (prev.original_image.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _cur8 = (viewpoint.original_image.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _flow_fwd, _cost = _sess.execute(_prev8, _cur8)
            # Static + confident + valid depth
            _static = prev.motion_mask if hasattr(prev, 'motion_mask') and prev.motion_mask is not None else torch.ones(_H, _W, dtype=torch.bool, device='cuda')
            if _static.dim() == 3:
                _static = _static.squeeze(0)
            _anchor_mask = _static & (_cost < 20)
            if prev.depth is not None:
                _d_all = torch.from_numpy(prev.depth).float().cuda()
                if _d_all.dim() == 3:
                    _d_all = _d_all.squeeze(0)
                _anchor_mask = _anchor_mask & (_d_all > 0.1) & (_d_all < 10.0)
            _ys, _xs = torch.nonzero(_anchor_mask, as_tuple=True)
            if _ys.numel() < 30:
                return False
            # Deterministic grid sample ~250
            _stride = max(1, _ys.numel() // 250)
            _idx = torch.arange(0, _ys.numel(), _stride, device='cuda')[:250]
            _ay, _ax = _ys[_idx], _xs[_idx]
            # Back-project to prev LOCAL camera coords (NO stored pose!)
            _d = _d_all[_ay, _ax]
            _fx, _fy, _cx, _cy = prev.fx, prev.fy, prev.cx, prev.cy
            _pts_local = torch.stack([(_ax.float()-_cx)/_fx*_d, (_ay.float()-_cy)/_fy*_d, _d], dim=1)
            # 2D in current frame
            _flow_at = _flow_fwd[_ay, _ax]
            _pts_2d = torch.stack([_ax.float()+_flow_at[:,0], _ay.float()+_flow_at[:,1]], dim=1)
            _in_b = (_pts_2d[:,0]>=0)&(_pts_2d[:,0]<_W)&(_pts_2d[:,1]>=0)&(_pts_2d[:,1]<_H)
            if _in_b.sum() < 20:
                return False
            _pts_local_np = _pts_local[_in_b].cpu().numpy().astype(np.float64)
            _pts_2d_np = _pts_2d[_in_b].cpu().numpy().astype(np.float64)
            _K = np.array([[_fx,0,_cx],[0,_fy,_cy],[0,0,1]], dtype=np.float64)
            cv2.setRNGSeed(42)
            _ok, _rvec, _tvec, _inliers = cv2.solvePnPRansac(
                _pts_local_np, _pts_2d_np, _K, None,
                flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=3.0,
                iterationsCount=100, confidence=0.99)
            if not _ok or _inliers is None or len(_inliers) < 20:
                return False
            # Refine on inliers
            _inl = _inliers.flatten()
            _ok2, _rvec, _tvec = cv2.solvePnP(
                _pts_local_np[_inl], _pts_2d_np[_inl], _K, None,
                _rvec, _tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            _R_rel, _ = cv2.Rodrigues(_rvec)
            _t_rel = _tvec.flatten()
            # Compose: T_cur = T_rel @ T_prev (W2C convention: p_c = R@p_w + T)
            _R_prev = prev.R.detach().cpu().numpy()
            _T_prev = prev.T.detach().cpu().numpy()
            _R_cur = _R_rel @ _R_prev
            _T_cur = _R_rel @ _T_prev + _t_rel
            # Sanity: reject if > 0.5m jump (sensor noise catastrophic)
            if np.linalg.norm(_T_cur - _T_prev) > 0.5:
                return False
            viewpoint.R = torch.from_numpy(_R_cur).float().to(viewpoint.device)
            viewpoint.T = torch.from_numpy(_T_cur).float().to(viewpoint.device)
            return True
        except Exception:
            return False

    def _ar_static_frac(self, prev):
        """Fraction of prev-frame pixels marked static (motion_mask True==static).
        Signal for the adaptive regime gate (FLOW4D_ADAPT_REGIME)."""
        mm = getattr(prev, "motion_mask", None)
        if mm is None or not isinstance(mm, torch.Tensor):
            return 0.0
        if mm.dim() == 3:
            mm = mm.squeeze(0)
        try:
            return float(mm.float().mean().item())
        except Exception:
            return 0.0

    def _map_pnp_warm_start(self, viewpoint, prev, cur_frame_idx):
        """Innovation-1: Map-to-Frame absolute PnP anchoring.
        Render global static map -> NVOFA flow to current frame -> PnP.
        Eliminates sqrt(T) drift by anchoring to global map coordinates."""
        import cv2
        try:
            from utils.camera_utils import _ofa_session
            _H, _W = prev.image_height, prev.image_width
            self._pnp_n_inliers = 0
            self._pnp_anchor_frac = 0.0
            _sess = _ofa_session(_W, _H)
            if _sess is None:
                return
            # Render static map from prev pose (global accumulated gaussians)
            with torch.no_grad():
                _map_rp = render(
                    prev, self.gaussians, self.pipeline_params, self.background,
                    dynamic=False, dx=None, ds=None, dr=None,
                    mask=(self.gaussians.dygs == False))
            _map_img = _map_rp["render"]  # (3,H,W)
            _map_depth = _map_rp["depth"].squeeze()  # (H,W)
            _map_opa = _map_rp["opacity"].squeeze()  # (H,W)
            # NVOFA flow: map_render -> current_frame
            _map8 = (_map_img.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _cur8 = (viewpoint.original_image.clamp(0,1)*255).to(torch.uint8).permute(1,2,0).contiguous()
            _flow_fwd, _cost = _sess.execute(_map8, _cur8)
            # Anchors: high opacity (converged map) + low flow cost + valid depth
            _anchor_mask = (_map_opa > 0.9) & (_cost < 20) & (_map_depth > 0.1)
            _ys, _xs = torch.nonzero(_anchor_mask, as_tuple=True)
            self._pnp_anchor_frac = _ys.numel() / float(_H * _W)
            if _ys.numel() < 30:
                return False
            # Deterministic grid sampling (anti-bifurcation)
            _stride = max(1, _ys.numel() // 200)
            _idx = torch.arange(0, _ys.numel(), _stride, device='cuda')[:200]
            _ay, _ax = _ys[_idx], _xs[_idx]
            # Back-project MAP depth to world (absolute map coordinates)
            _d = _map_depth[_ay, _ax]
            _fx, _fy, _cx, _cy = prev.fx, prev.fy, prev.cx, prev.cy
            _xc = (_ax.float() - _cx) / _fx * _d
            _yc = (_ay.float() - _cy) / _fy * _d
            _pts_cam = torch.stack([_xc, _yc, _d], dim=1)
            _R_prev = prev.R.cuda()
            _T_prev = prev.T.cuda()
            _pts_world = (_pts_cam - _T_prev) @ _R_prev
            # 2D in current frame
            _flow_at = _flow_fwd[_ay, _ax]
            _pts_2d_cur = torch.stack([_ax.float() + _flow_at[:,0], _ay.float() + _flow_at[:,1]], dim=1)
            _in_b = (_pts_2d_cur[:,0] >= 0) & (_pts_2d_cur[:,0] < _W) & (_pts_2d_cur[:,1] >= 0) & (_pts_2d_cur[:,1] < _H)
            if _in_b.sum() < 20:
                return
            _pts_world_np = _pts_world[_in_b].cpu().numpy().astype(np.float64)
            _pts_2d_np = _pts_2d_cur[_in_b].cpu().numpy().astype(np.float64)
            _K = np.array([[_fx, 0, _cx], [0, _fy, _cy], [0, 0, 1]], dtype=np.float64)
            cv2.setRNGSeed(0)
            _ok, _rvec, _tvec, _inliers = cv2.solvePnPRansac(
                _pts_world_np, _pts_2d_np, _K, None,
                flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=3.0, iterationsCount=100)
            if _inliers is not None:
                self._pnp_n_inliers = len(_inliers)
            if _ok and _inliers is not None and len(_inliers) >= 40:
                # Deterministic refine on inliers only
                _inl_idx = _inliers.flatten()
                _ok2, _rvec, _tvec = cv2.solvePnP(
                    _pts_world_np[_inl_idx], _pts_2d_np[_inl_idx], _K, None,
                    _rvec, _tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                _R_pnp, _ = cv2.Rodrigues(_rvec)
                _T_pnp = torch.from_numpy(_tvec.flatten()).float().to(viewpoint.device)
                # Jump rejection: if >0.1m from prev, reject PnP
                if (_T_pnp - prev.T.cuda()).norm().item() > 0.1:
                    return False
                viewpoint.R = torch.from_numpy(_R_pnp).float().to(viewpoint.device)
                viewpoint.T = _T_pnp
                return True
        except Exception:
            pass  # fallback to frame-to-frame PnP
        return False

    def tracking(self, cur_frame_idx, viewpoint, last_keyframe_idx):
        start_time = time.time()
        prev = self.cameras[cur_frame_idx - self.use_every_n_frames]

        # grand GT-Pose protocol (env-gated; unset = official tracking path
        # byte-identical): skip ALL camera-pose tracking (pose_optimizer Adam,
        # flow_cam twist estimate, tracking_itr_num render/optimize loop) and
        # inject the GT pose, so the whole HARD_CAP_MS budget goes to backend
        # mapping / dynamic update. flow_mask segmentation is KEPT.
        if os.environ.get("FLOW4D_GT_POSE", "0") == "1":
            return self._tracking_gt(viewpoint, prev, cur_frame_idx, last_keyframe_idx)

        if int(os.environ.get("FLOW4D_GN_POSE", "0")) >= 1:
            viewpoint.update_RT_vel(self.cameras, cur_frame_idx,
                                    step=self.use_every_n_frames)
        else:
            viewpoint.update_RT(prev.R, prev.T)

        # B1: Sensor geometric initial (FLOW4D_GEOM_TRACK=1)
        _map_pnp_ok = False
        _fast = int(os.environ.get("FLOW4D_FAST", "0")) >= 1
        _geom_track = int(os.environ.get("FLOW4D_GEOM_TRACK", "0")) >= 1
        # 选3 R&D: fully decouple pose from global-map appearance (sensor-only).
        # When ON: skip MapPnP warm-start AND the global-map photometric tracking
        # loop; pose comes purely from _sensor_geom_init + flow_cam relative SE3.
        # Purpose: break the colour<->pose wall (editing map colour must NOT move
        # ATE) so backend can later optimise appearance/multi-view freely.
        _decouple = int(os.environ.get("FLOW4D_FRONTEND_DECOUPLE", "0")) >= 1
        # Clean single-variable probe: keep GEOM_TRACK + MapPnP localisation but
        # SKIP the 8-step global-map photometric loop (n_track=0). Isolates the
        # contribution of the photometric loop alone, unlike _decouple which also
        # removes MapPnP.
        _nophoto = int(os.environ.get("FLOW4D_NO_PHOTO_TRACK", "0")) >= 1
        # Adaptive pose-source regime gate (option-1). Requires FLOW4D_GEOM_TRACK=1.
        # Per-frame decision between two PAIRED states (never half-measures):
        #   Regime S: 100% MapPnP absolute pose + n_track=0 (skip photometric loop
        #             AND flow_cam) -> best for static / valid-map sequences.
        #   Regime D: sensor geom fusion + n_track=8 photometric loop (baseline
        #             GEOM_TRACK behaviour) -> needed for long-dynamic / occlusion,
        #             breaks the self-confirming drift of absolute anchoring.
        # Entry to S demands a STRONG CONJUNCTION (static frac + RANSAC inliers +
        # anchor coverage + sensor<->map agreement) held for _ar_hold consecutive
        # frames; ANY failing frame drops immediately back to D. Default OFF.
        _adapt = int(os.environ.get("FLOW4D_ADAPT_REGIME", "0")) >= 1
        _ar_s_thr = float(os.environ.get("FLOW4D_AR_STATIC_THR", "0.85"))
        _ar_i_thr = int(os.environ.get("FLOW4D_AR_INL_THR", "100"))
        _ar_a_thr = float(os.environ.get("FLOW4D_AR_ANCHOR_THR", "0.05"))
        _ar_dt_thr = float(os.environ.get("FLOW4D_AR_DTMAP_THR", "0.05"))
        _ar_hold = int(os.environ.get("FLOW4D_AR_HOLD", "30"))
        _regime_S = False
        _geom_ok = False
        if _geom_track and cur_frame_idx > 2:
            _geom_ok = self._sensor_geom_init(viewpoint, prev, cur_frame_idx)
            if _geom_ok:
                self._geom_R_saved = viewpoint.R.clone()
                self._geom_T_saved = viewpoint.T.clone()
            # MapPnP: conditional soft fusion,降频 every 5 frames (S3a)
            _map_pnp_freq = int(os.environ.get("FLOW4D_MAP_PNP_FREQ", "1"))
            if cur_frame_idx > 20 and int(os.environ.get("FLOW4D_MAP_PNP", "1")) and not _decouple and (cur_frame_idx % _map_pnp_freq == 0):
                _R_geom = viewpoint.R.clone()
                _T_geom = viewpoint.T.clone()
                _map_pnp_ok = self._map_pnp_warm_start(viewpoint, prev, cur_frame_idx)
                if _map_pnp_ok:
                    _R_pnp_pure = viewpoint.R.clone()
                    _T_pnp_pure = viewpoint.T.clone()
                    _dt_map = (viewpoint.T - _T_geom).norm().item()
                    if _dt_map > 0.03:
                        # Disagree > 3cm: revert to sensor geometric
                        viewpoint.R = _R_geom
                        viewpoint.T = _T_geom
                        _map_pnp_ok = False
                    else:
                        # Soft fusion: 70% geometric + 30% map (R and T consistent)
                        from scipy.spatial.transform import Rotation as _Rot
                        _R_map_np = viewpoint.R.detach().cpu().numpy()
                        _R_geom_np = _R_geom.detach().cpu().numpy()
                        _dR = _R_map_np @ _R_geom_np.T
                        _aa = _Rot.from_matrix(_dR).as_rotvec() * 0.3
                        _R_fused = _Rot.from_rotvec(_aa).as_matrix() @ _R_geom_np
                        viewpoint.R = torch.from_numpy(_R_fused).float().to(viewpoint.device)
                        viewpoint.T = 0.7 * _T_geom + 0.3 * viewpoint.T
                        _R_pnp_saved = viewpoint.R.clone()
                        _T_pnp_saved = viewpoint.T.clone()
                    # Adaptive gate AFTER baseline so Regime D stays byte-identical
                    # to f7bf69d when _adapt is OFF.
                    if _adapt:
                        self._ar_streak = getattr(self, "_ar_streak", 0)
                        self._ar_in_S = getattr(self, "_ar_in_S", False)
                        _sf = self._ar_static_frac(prev)
                        _ni = getattr(self, "_pnp_n_inliers", 0)
                        _af = getattr(self, "_pnp_anchor_frac", 0.0)
                        _elig = (_sf > _ar_s_thr and _ni >= _ar_i_thr
                                 and _af >= _ar_a_thr and _dt_map <= _ar_dt_thr)
                        if _elig:
                            self._ar_streak += 1
                        else:
                            self._ar_streak = 0
                            self._ar_in_S = False
                        if self._ar_streak >= _ar_hold:
                            self._ar_in_S = True
                        if self._ar_in_S:
                            # PAIRED Regime S: pure MapPnP absolute + n_track=0;
                            # _map_pnp_ok stays True so flow_cam is skipped too.
                            viewpoint.R = _R_pnp_pure
                            viewpoint.T = _T_pnp_pure
                            _map_pnp_ok = True
                            _regime_S = True
                        if int(os.environ.get("FLOW4D_AR_DEBUG", "0")) >= 1:
                            print("[AR f%d] sf=%.2f ni=%d af=%.3f dt=%.3f streak=%d S=%d"
                                  % (cur_frame_idx, _sf, _ni, _af, _dt_map,
                                     self._ar_streak, int(self._ar_in_S)), flush=True)
                else:
                    viewpoint.R = _R_geom
                    viewpoint.T = _T_geom
                    if _adapt:
                        self._ar_streak = 0
                        self._ar_in_S = False
        elif int(os.environ.get("FLOW4D_PNP_TRACK", "1")) and cur_frame_idx > 2:
            if cur_frame_idx > 20 and int(os.environ.get("FLOW4D_MAP_PNP", "1")) and not _decouple:
                _map_pnp_ok = self._map_pnp_warm_start(viewpoint, prev, cur_frame_idx)
                if _map_pnp_ok:
                    _R_pnp_saved = viewpoint.R.clone()
                    _T_pnp_saved = viewpoint.T.clone()
            else:
                self._pnp_warm_start(viewpoint, prev, cur_frame_idx)

        opt_params = []
        opt_params.append(
            {
                "params": [viewpoint.cam_rot_delta],
                "lr": self.config["Training"]["lr"]["cam_rot_delta"],
                "name": "rot_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["Training"]["lr"]["cam_trans_delta"],
                "name": "trans_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.exposure_a],
                "lr": 0.0 if int(os.environ.get("FLOW4D_LOCK_EXPOSURE", "0")) else 0.01,
                "name": "exposure_a_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.exposure_b],
                "lr": 0.0 if int(os.environ.get("FLOW4D_LOCK_EXPOSURE", "0")) else 0.01,
                "name": "exposure_b_{}".format(viewpoint.uid),
            }
        )
        
        pose_optimizer = torch.optim.Adam(opt_params, capturable=True)
        
        with torch.no_grad():
            dxyz, d_rot, d_scale = None, None, None
        
        output_dir = os.path.join(self.config["Results"]["save_dir"], "tracking")
        os.makedirs(output_dir, exist_ok=True)
        initial_motion_mask = viewpoint.motion_mask.clone()

        if self.flow_mask:
            if self.save_results:
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, mask=(self.gaussians.dygs==False))

            if int(os.environ.get("FLOW4D_FLOW_GATE", "4")) >= 1:
                flow_back = viewpoint.generate_flow_gated(
                    viewpoint.original_image.cuda(), prev.original_image.cuda(), prev)
            else:
                flow_back = viewpoint.generate_flow(viewpoint.original_image.cuda(), prev.original_image.cuda(),
                                                tracking=True)
            
            depth_tensor = torch.from_numpy(viewpoint.depth).cuda().squeeze().type(torch.float32)
            H, W = depth_tensor.shape
            # S2 fix: store flow_back on viewpoint for _seg_em_mask (pixel units)
            if flow_back is not None:
                _fb_px = flow_back.clone()
                if _fb_px.dim() == 3 and _fb_px.shape[-1] == 2:
                    _fb_px[..., 0] *= W / 2.0
                    _fb_px[..., 1] *= H / 2.0
                    viewpoint._flow_back_px = _fb_px.permute(2, 0, 1)  # [2,H,W]
                else:
                    viewpoint._flow_back_px = None
            else:
                viewpoint._flow_back_px = None
            if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1:
                if _map_pnp_ok and _fast:
                    # Cut-3: skip pre-refinement EM render, but use prev dynamic mask
                    # to exclude known moving objects from tracking gradients.
                    if hasattr(prev, 'motion_mask') and prev.motion_mask is not None:
                        _prev_dyn = ~prev.motion_mask  # True=dynamic in prev
                        if _prev_dyn.shape[-2:] != (H, W):
                            _prev_dyn = torch.nn.functional.interpolate(
                                _prev_dyn.float().unsqueeze(0).unsqueeze(0),
                                size=(H, W), mode='nearest').squeeze().bool()
                        flow_mask = _prev_dyn.to('cuda')
                    else:
                        flow_mask = torch.zeros(H, W, dtype=torch.bool, device='cuda')
                    results = {'mask_bool': flow_mask,
                               'rigid_flow_out': torch.zeros(2, H, W, device='cuda'),
                               'xi': torch.zeros(6, device='cuda'),
                               'resid_px': torch.zeros(H, W, device='cuda')}
                else:
                    flow_mask, E_em, _ = self._seg_em_mask(viewpoint)
                    # results-compatible dict for the downstream flow_cam/save
                    # branches; xi is recomputed by fit_twist_weighted below.
                    results = {'mask_bool': flow_mask,
                               'rigid_flow_out': torch.zeros(2, H, W, device=flow_mask.device),
                               'xi': torch.zeros(6, device=flow_mask.device),
                               'resid_px': E_em}
            else:
                results = segment_motion_parametric(
                                    depth_tensor, 
                                    flow_back.permute(2,0,1), 
                                    viewpoint.intrinsic.cuda(),
                                    flow_mode='grid',
                                    ds=1,
                                    robust_iters=30,
                                    k_mad=self.flow_cam_thres,
                                    motion_mask=viewpoint.motion_mask.cuda()
                                )
            flow_mask = results['mask_bool']
            
            viewpoint.motion_mask = viewpoint.motion_mask & (~flow_mask)
            if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1:
                self._seg_em_iou_update(viewpoint)

            rigid_flow = results['rigid_flow_out'].permute(1,2,0)

            if self.save_results:
                value_np = results['resid_px'].detach().cpu().numpy()

                plt.figure(figsize=(6, 4))
                plt.imshow(value_np, cmap='viridis', origin='upper')
                plt.colorbar(label='Value')
                plt.xlabel('W')
                plt.ylabel('H')
                plt.title('Value Map Heatmap')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"tracking_{viewpoint.uid}_resid_heatmap.png"))


            if self.flow_cam and (not _map_pnp_ok or os.environ.get("FLOW4D_POSE_ARB", "0") == "1"):

                xi = results['xi']                                # [6], on CUDA/float32 already

                depth_valid = (depth_tensor > 0) & torch.isfinite(depth_tensor)

                static_prior = prev.motion_mask.cuda().bool() if hasattr(prev, 'motion_mask') and prev.motion_mask is not None else torch.ones_like(depth_valid, dtype=torch.bool)

                static_from_residual = ~results['mask_bool']
                static_refit_mask = depth_valid & static_prior & static_from_residual  
                valid_extent = static_refit_mask.sum().item() / static_refit_mask.numel()
                static_inliers_ds = F.interpolate(static_refit_mask[None,None].float(), size=(H,W), mode='nearest').squeeze().bool()
                
                flow_px = flow_to_pixels(flow_back.permute(2,0,1), H, W, mode='grid')
                depth_valid = (depth_tensor > 0) & torch.isfinite(depth_tensor)
                depth_ds, depth_valid_ds, flow_px_ds, Kds = depth_tensor, depth_valid, flow_px, viewpoint.intrinsic.cuda()
                torch.cuda.empty_cache()
                xi = fit_twist_weighted(depth_ds, flow_px_ds, Kds, static_inliers_ds, robust=True, iters=30)

                rigid_flow_px = predict_rigid_flow_px(depth_ds, Kds, xi)
                rigid_flow_out = pixels_to_flow_units(rigid_flow_px, H, W, mode='grid')

                rigid_flow_out[:, ~static_inliers_ds] = 0.0

                rigid_flow_out = rigid_flow_out.permute(1,2,0)
                
            
                T_rel = SE3_exp(xi)                        
                R_prev = prev.R.cuda().float()
                t_prev = prev.T.cuda().float()
                T_prev = torch.eye(4, device=R_prev.device, dtype=R_prev.dtype)
                T_prev[:3,:3] = R_prev
                T_prev[:3,  3] = t_prev

                T_new = T_prev @ T_rel                         

                T_curr = T_new

                max_translation = self.flow_cam_maxt * valid_extent  
                max_rot_deg = self.flow_cam_maxr * valid_extent      
                max_rot = torch.deg2rad(torch.tensor(max_rot_deg, device=T_curr.device))

                delta_t = T_curr[:3, 3] - T_prev[:3, 3]
                delta_R = T_curr[:3, :3] @ T_prev[:3, :3].T

                trace = torch.clamp((torch.trace(delta_R) - 1.0) / 2.0, -1.0, 1.0)
                angle = torch.acos(trace)

                trans_norm = torch.norm(delta_t)
                s_t = max_translation / (trans_norm + 1e-10)

                s_r = max_rot / (angle + 1e-10)

                s = torch.clamp(torch.minimum(s_t, s_r), max=1.0)

                delta_t_scaled = torch.clamp(s_t, max=1.0) * delta_t

                w = so3_log(delta_R)
                delta_R_scaled = SO3_exp(s * w) 

                T_curr[:3, :3] = delta_R_scaled @ T_prev[:3, :3]
                T_curr[:3, 3]  = T_prev[:3, 3] + delta_t_scaled

                viewpoint.R = T_curr[:3,:3]
                viewpoint.T = T_curr[:3, 3]

            # Phase-1c: PnP/flow_cam residual arbitration (env-gated)
            if _map_pnp_ok and os.environ.get("FLOW4D_POSE_ARB", "0") == "1":
                with torch.no_grad():
                    _R_fc = viewpoint.R.clone()
                    _T_fc = viewpoint.T.clone()
                    # Render from flow_cam pose at 1/4 res
                    _qW, _qH = viewpoint.image_width//4, viewpoint.image_height//4
                    from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
                    _orig_proj_arb = viewpoint.projection_matrix
                    _orig_W_arb, _orig_H_arb = viewpoint.image_width, viewpoint.image_height
                    viewpoint.projection_matrix = getProjectionMatrix2(
                        0.01, 100.0, viewpoint.cx/4, viewpoint.cy/4,
                        viewpoint.fx/4, viewpoint.fy/4, _qW, _qH
                    ).transpose(0,1).to(viewpoint.device)
                    viewpoint.image_width, viewpoint.image_height = _qW, _qH
                    _gt_q = torch.nn.functional.interpolate(
                        viewpoint.original_image.unsqueeze(0), size=(_qH,_qW),
                        mode='bilinear', align_corners=False).squeeze(0)
                    _rp_fc = render(viewpoint, self.gaussians, self.pipeline_params,
                                    self.background, dynamic=False, dx=None, ds=None, dr=None,
                                    mask=(self.gaussians.dygs==False))
                    # Only compare on high-confidence static pixels
                    _arb_mask = (_rp_fc["opacity"].squeeze() > 0.8)
                    _prev_mm = prev.motion_mask if hasattr(prev, 'motion_mask') and prev.motion_mask is not None else None
                    if _prev_mm is not None:
                        _mm_q = torch.nn.functional.interpolate(
                            _prev_mm.float().unsqueeze(0).unsqueeze(0),
                            size=(_qH,_qW), mode='nearest').squeeze().bool()
                        _arb_mask = _arb_mask & _mm_q
                    if _arb_mask.sum() < 50:
                        _arb_mask = torch.ones(_qH, _qW, dtype=torch.bool, device='cuda')
                    _diff_fc = (_rp_fc["render"] - _gt_q).abs().mean(dim=0)  # (H,W)
                    _l1_fc = _diff_fc[_arb_mask].mean().item()
                    # Render from PnP pose
                    viewpoint.R = _R_pnp_saved
                    viewpoint.T = _T_pnp_saved
                    _rp_pnp = render(viewpoint, self.gaussians, self.pipeline_params,
                                     self.background, dynamic=False, dx=None, ds=None, dr=None,
                                     mask=(self.gaussians.dygs==False))
                    _diff_pnp = (_rp_pnp["render"] - _gt_q).abs().mean(dim=0)
                    _l1_pnp = _diff_pnp[_arb_mask].mean().item()
                    # Pick winner
                    if _l1_fc < _l1_pnp:
                        viewpoint.R = _R_fc
                        viewpoint.T = _T_fc
                    # else: keep PnP pose (already set)
                    # Restore full-res
                    viewpoint.projection_matrix = _orig_proj_arb
                    viewpoint.image_width, viewpoint.image_height = _orig_W_arb, _orig_H_arb



            # print('flow mask tracking time:', time.time() - start_time)
            if self.save_results:# and (cur_frame_idx-last_keyframe_idx==5):
                fig, axes = plt.subplots(1, 4, figsize=(15, 5))
                axes[0].imshow(viewpoint.original_image.permute(1, 2, 0).cpu().numpy())
                axes[0].set_title("Original Image")
                axes[0].axis("off")

                axes[1].imshow(~initial_motion_mask.cpu().numpy(), cmap='gray')
                axes[1].set_title("Initial Motion Mask")
                axes[1].axis("off")

                axes[2].imshow(flow_mask.cpu().numpy(), cmap='gray')
                axes[2].set_title("Refined Flow-based Motion Mask")
                axes[2].axis("off")

                axes[3].imshow((~viewpoint.motion_mask).cpu().numpy(), cmap='gray')
                axes[3].set_title("Final Motion Mask")
                axes[3].axis("off")

                output_dir = os.path.join(self.config["Results"]["save_dir"], "tracking")
                os.makedirs(output_dir, exist_ok=True)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'tracking_{viewpoint.uid}_flowmask.png'), dpi=150)
                plt.close()

        # Phase-2 full analytical GN pose (FLOW4D_GN_POSE=2) was ROLLED BACK
        # after A/B recheck: off_g5p2 dPSNR=-2.34 dB, ATE 0.358 vs 0.051
        # (flow-residual GN accumulates RAFT noise without photometric
        # refinement). The GN_POSE=1 proxy (const-vel init + 40 Adam) is kept.

        loss_tracking_init = 0.0

        # innovation-5 pose proxy (official tracking subset): reduced iteration
        # budget with constant-velocity init. EM_POSE soft-weight variant was
        # ROLLED BACK (off_g2 dPSNR=-4.32 dB, ATE 4x worse; report_innov.md).
        _gn_pose = int(os.environ.get("FLOW4D_GN_POSE", "0")) >= 1
        n_track = self.tracking_itr_num
        if _gn_pose:
            n_track = int(os.environ.get("FLOW4D_POSE_ITERS", "40"))
        if int(os.environ.get("FLOW4D_PNP_TRACK", "1")):
            n_track = int(os.environ.get("FLOW4D_PNP_ITERS", "8"))
        # S3a: when sensor geom init succeeded, fewer photometric steps needed
        if _geom_ok:
            n_track = min(n_track, int(os.environ.get("FLOW4D_GEOM_ITERS", "8")))

        # Cut-2: early stop + reduced steps (FLOW4D_FAST=1)
        if _fast:
            n_track = min(n_track, 12)
        # 选3 decoupled frontend: no global-map photometric refinement.
        if _decouple:
            n_track = 0
        # Clean probe: skip photometric loop only, keep MapPnP localisation.
        if _nophoto:
            n_track = 0
        # Adaptive gate: Regime S pairs pure-MapPnP pose with n_track=0.
        if _regime_S:
            n_track = 0
        _prev_loss = float('inf')

        # Phase-1b: half-resolution tracking proxy (4× faster rasterization)
        _half_track = os.environ.get("FLOW4D_HALF_TRACK", "0") == "1" and _fast
        if _half_track:
            from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
            _orig_proj = viewpoint.projection_matrix
            _orig_W, _orig_H = viewpoint.image_width, viewpoint.image_height
            _orig_img = viewpoint.original_image
            _orig_depth = viewpoint.depth
            _hW, _hH = _orig_W // 2, _orig_H // 2
            _hfx, _hfy = viewpoint.fx / 2, viewpoint.fy / 2
            _hcx, _hcy = viewpoint.cx / 2, viewpoint.cy / 2
            viewpoint.projection_matrix = getProjectionMatrix2(
                0.01, 100.0, _hcx, _hcy, _hfx, _hfy, _hW, _hH
            ).transpose(0, 1).to(viewpoint.device)
            viewpoint.image_width, viewpoint.image_height = _hW, _hH
            viewpoint.original_image = torch.nn.functional.interpolate(
                _orig_img.unsqueeze(0), size=(_hH, _hW), mode='bilinear', align_corners=False
            ).squeeze(0)
            if _orig_depth is not None:
                _d_t = torch.from_numpy(_orig_depth).float().unsqueeze(0).unsqueeze(0)
                viewpoint.depth = torch.nn.functional.interpolate(
                    _d_t, size=(_hH, _hW), mode='nearest'
                ).squeeze().numpy()
            # Downsample masks to half-res
            _orig_grad_mask = viewpoint.grad_mask
            _orig_motion_mask = viewpoint.motion_mask
            if _orig_grad_mask is not None:
                _gm = _orig_grad_mask.float()
                if _gm.dim() == 2:
                    _gm = _gm.unsqueeze(0)
                viewpoint.grad_mask = torch.nn.functional.interpolate(
                    _gm.unsqueeze(0), size=(_hH, _hW), mode='nearest'
                ).squeeze(0).bool()
            if _orig_motion_mask is not None:
                _mm = _orig_motion_mask.float()
                if _mm.dim() == 2:
                    _mm = _mm.unsqueeze(0)
                viewpoint.motion_mask = torch.nn.functional.interpolate(
                    _mm.unsqueeze(0), size=(_hH, _hW), mode='nearest'
                ).squeeze(0).bool()
            n_track = int(os.environ.get("FLOW4D_HALF_ITERS", "20"))  # more steps at 4x lower cost

        # Fix-1: erode static mask (dilate dynamic 3px safety margin)
        _erode_track = os.environ.get("FLOW4D_TRACK_ERODE", "0") == "1"
        _pre_erode_mm = viewpoint.motion_mask
        if _erode_track and viewpoint.motion_mask is not None:
            with torch.no_grad():
                # motion_mask: True=static. Invert→dilate dynamic→invert back
                _mm_2d = viewpoint.motion_mask
                if _mm_2d.dim() == 3:
                    _mm_2d = _mm_2d.squeeze(0)
                _dyn = (~_mm_2d).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
                _dyn_dilated = torch.nn.functional.max_pool2d(_dyn, kernel_size=7, stride=1, padding=3)
                _eroded_static = (_dyn_dilated.squeeze(0).squeeze(0) < 0.5)
                viewpoint.motion_mask = _eroded_static

        # Fix-2: two-phase LR schedule (first 8 steps 2×, last 12 steps 0.5×)
        _lr_sched = os.environ.get("FLOW4D_TRACK_LR_SCHED", "0") == "1"
        _base_lrs = [pg["lr"] for pg in pose_optimizer.param_groups]

        for tracking_itr in range(n_track):
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, mask=(self.gaussians.dygs==False),)
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            
            # remove the dynamic object at frame 0
            with torch.no_grad():
                if self.dynamic_model and self.gaussians.deform_init and False:
                    mask = viewpoint.reproject_mask(self.dataset, self.cameras[last_keyframe_idx])
                else:
                    mask = None


            # Fix-1b: depth outlier rejection (only after map established)
            _depth_outlier_mask = None
            if _erode_track and cur_frame_idx > 30:
                with torch.no_grad():
                    _gt_d = torch.from_numpy(viewpoint.depth).float().to(depth.device)
                    if _gt_d.dim() == 2:
                        _gt_d = _gt_d.unsqueeze(0)
                    _d_diff = (depth.detach() - _gt_d).abs()
                    _depth_outlier_mask = (_d_diff < 0.5).squeeze(0)  # True=keep

            # Fix-2: apply LR schedule
            if _lr_sched:
                _lr_mult = 1.5 if tracking_itr < 8 else 0.7
                for _pg, _blr in zip(pose_optimizer.param_groups, _base_lrs):
                    _pg["lr"] = _blr * _lr_mult

            loss_tracking = get_loss_tracking(
                self.config, 
                image, 
                depth, 
                opacity, 
                viewpoint, 
                rm_dynamic=True, 
                mask=_depth_outlier_mask,
                save_img = False,
            )

            if tracking_itr == 0:
                loss_tracking_init = loss_tracking.item()

            # Cut-2: adaptive early stop (gentler for half-res: min 10, 0.5%)
            _es_min = 10 if _half_track else 3
            _es_thr = 0.005 if _half_track else 0.01
            if _fast and tracking_itr >= _es_min:
                _cur_loss = loss_tracking.item()
                if abs(_prev_loss - _cur_loss) < _es_thr * _prev_loss:
                    break
                _prev_loss = _cur_loss

            loss_tracking.backward()

            with torch.no_grad():
                pose_optimizer.step()
                pose_optimizer.zero_grad()
                if self.gaussians.init_deform == 'mlp':
                    self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                converged = update_pose(viewpoint)

            if converged:
                break

        if n_track == 0:
            # Decoupled path never entered the render loop; produce one no-grad
            # render so median_depth / downstream keyframing have valid tensors.
            with torch.no_grad():
                _d0 = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background,
                    dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot,
                    mask=(self.gaussians.dygs == False))
            depth, opacity = _d0["depth"], _d0["opacity"]
        self.median_depth = get_median_depth(depth, opacity)

        # Restore pre-erosion motion_mask for downstream segmentation
        if _erode_track and _pre_erode_mm is not None:
            viewpoint.motion_mask = _pre_erode_mm

        # Phase-1b: restore full-resolution after half-res tracking
        if _half_track:
            viewpoint.projection_matrix = _orig_proj
            viewpoint.image_width, viewpoint.image_height = _orig_W, _orig_H
            viewpoint.original_image = _orig_img
            viewpoint.depth = _orig_depth
            viewpoint.grad_mask = _orig_grad_mask
            viewpoint.motion_mask = _orig_motion_mask

        # Bug-fix: post-alignment segmentation correction.
        # Re-segment with refined pose to prevent static→dynamic avalanche.
        _post_rp = None
        if int(os.environ.get("FLOW4D_SEG_EM", "2")) >= 1 and self.flow_mask:
            with torch.no_grad():
                _post_rp = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background,
                    dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot,
                    mask=(self.gaussians.dygs == False))
                _post_mask, _, _post_pstat = self._seg_em_mask(viewpoint, rp=_post_rp)
                viewpoint._flow_back_px = None  # free 2.4MB/frame GPU leak
                # Apply STATIC_PROOF: only on keyframes when FAST (saves ~40ms/frame)
                if int(os.environ.get("FLOW4D_STATIC_PROOF", "1")) >= 1:
                    if not _fast or (cur_frame_idx - last_keyframe_idx) >= 5:
                        _proof = self._static_proof_mask(viewpoint)
                        _post_mask = _post_mask & (~_proof)
                # Apply TEMPORAL_SEG: Bayesian persistence filter
                if int(os.environ.get("FLOW4D_TEMPORAL_SEG", "1")) >= 1:
                    _post_mask = self._temporal_evidence_filter(
                        viewpoint, flow_back, _post_pstat, _post_mask)
                # Overwrite with corrected mask (refined pose → accurate seg)
                viewpoint.motion_mask = initial_motion_mask & (~_post_mask)
                self._prev_dyn_mask = _post_mask.detach().clone()

        
        
        # Cut-3: reuse post-alignment render when available (saves 1 full render)
        if _fast and _post_rp is not None:
            render_pkg = _post_rp
        else:
            with torch.no_grad():
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot)
            
        return render_pkg

    def is_keyframe(
        self,
        cur_frame_idx,
        last_keyframe_idx,
        cur_frame_visibility_filter,
        occ_aware_visibility,
    ):
        kf_translation = self.config["Training"]["kf_translation"]
        kf_min_translation = self.config["Training"]["kf_min_translation"]
        kf_overlap = self.config["Training"]["kf_overlap"]
        # Cut-4: widen kf interval (FLOW4D_KF_SCALE > 1 = fewer keyframes)
        _kf_scale = float(os.environ.get("FLOW4D_KF_SCALE", "1.0"))
        kf_translation *= _kf_scale
        kf_min_translation *= _kf_scale

        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        pose_CW = getWorld2View2(curr_frame.R, curr_frame.T)
        last_kf_CW = getWorld2View2(last_kf.R, last_kf.T)
        last_kf_WC = torch.linalg.inv(last_kf_CW)
        dist = torch.norm((pose_CW @ last_kf_WC)[0:3, 3])
        dist_check = dist > kf_translation * self.median_depth
        dist_check2 = dist > kf_min_translation * self.median_depth

        _occ_v = occ_aware_visibility.get(last_keyframe_idx, cur_frame_visibility_filter)
        # A2: align visibility sizes after sparse sync
        if _occ_v.shape[0] != cur_frame_visibility_filter.shape[0]:
            _n = cur_frame_visibility_filter.shape[0]
            if _occ_v.shape[0] > _n:
                _occ_v = _occ_v[:_n]
            else:
                _occ_v = torch.cat([_occ_v, torch.zeros(_n - _occ_v.shape[0], dtype=torch.bool, device=_occ_v.device)])
        union = torch.logical_or(
            cur_frame_visibility_filter, _occ_v
        ).count_nonzero()
        intersection = torch.logical_and(
            cur_frame_visibility_filter, _occ_v
        ).count_nonzero()
        point_ratio_2 = intersection / union
        return (point_ratio_2 < kf_overlap and dist_check2) or dist_check

    def add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            # grand data-association guard: backend map() builds occ_aware_visibility
            # only for the optimized key_opt set (= current_window[:3] + overlap),
            # which can be shorter than current_window when keyframe_selection_overlap
            # returns few covisible frames (spring_0030 fast motion). A window frame
            # absent from occ was not optimized this round -> no measured covisibility;
            # skip it (keep in window, still bounded by the pose-based eviction below)
            # instead of KeyError. Result-identical when every window frame has an occ
            # entry (the supported len(key_opt)==len(current_window) case).
            if kf_idx not in occ_aware_visibility:
                continue
            # A2: align visibility sizes after sparse sync
            _occ_kf = occ_aware_visibility[kf_idx]
            if _occ_kf.shape[0] != cur_frame_visibility_filter.shape[0]:
                _n = cur_frame_visibility_filter.shape[0]
                if _occ_kf.shape[0] > _n:
                    _occ_kf = _occ_kf[:_n]
                else:
                    _occ_kf = torch.cat([_occ_kf, torch.zeros(_n - _occ_kf.shape[0], dtype=torch.bool, device=_occ_kf.device)])
            # szymkiewicz–simpson coefficient
            intersection = torch.logical_and(
                cur_frame_visibility_filter, _occ_kf
            ).count_nonzero()
            denom = min(
                cur_frame_visibility_filter.count_nonzero(),
                _occ_kf.count_nonzero(),
            )
            point_ratio_2 = intersection / denom
            cut_off = (
                self.config["Training"]["kf_cutoff"]
                if "kf_cutoff" in self.config["Training"]
                else 0.4
            )
            if not self.initialized:
                cut_off = 0.4
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.config["Training"]["window_size"]:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))
            
            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame

    def request_keyframe(self, cur_frame_idx, viewpoint, current_window, depthmap, add_new_gaussian=True, dynamic_render=False):
        msg = ["keyframe", cur_frame_idx, viewpoint, current_window, depthmap, add_new_gaussian, dynamic_render]
        self.backend_queue.put(msg)
        self.requested_keyframe += 1

    def reqeust_mapping(self, cur_frame_idx, viewpoint):
        msg = ["map", cur_frame_idx, viewpoint]
        self.backend_queue.put(msg)

    def request_init(self, cur_frame_idx, viewpoint, depth_map):
        msg = ["init", cur_frame_idx, viewpoint, depth_map]
        self.backend_queue.put(msg)
        self.requested_init = True

    def sync_backend(self, data):
        self.gaussians = data[1]
        occ_aware_visibility = data[2]
        keyframes = data[3]
        self.occ_aware_visibility = occ_aware_visibility

        for kf_id, kf_R, kf_T in keyframes:
            self.cameras[kf_id].update_RT(kf_R.clone(), kf_T.clone())

        # grand adaptation (env-gated, FLOW4D_FE_OPT_FREE=1): the frontend uses
        # this synced gaussian copy FORWARD-ONLY (tracking render + the separate
        # pose_optimizer). It never calls gaussians.optimizer.step(), so the
        # clone's Adam moments (exp_avg / exp_avg_sq, ~2x the parameter bytes)
        # and carried grads are dead GPU residency. On dense large scenes (crowd
        # 928f) that dead weight OOMs the frontend tracking backward. Dropping it
        # is result-identical: nothing on the frontend path reads optimizer state
        # or grads. Guarded off by default -> AV2/short behavior unchanged.
        if os.environ.get("FLOW4D_FE_OPT_FREE", "0") == "1":
            _opt = getattr(self.gaussians, "optimizer", None)
            if _opt is not None:
                for _grp in _opt.param_groups:
                    for _p in _grp["params"]:
                        _p.grad = None
                try:
                    _opt.state.clear()
                except Exception:
                    pass
            _def = getattr(self.gaussians, "deform", None)
            if _def is not None and getattr(_def, "optimizer", None) is not None:
                try:
                    _def.optimizer.state.clear()
                except Exception:
                    pass
            gc.collect()
            torch.cuda.empty_cache()

    def cleanup(self, cur_frame_idx):
        if int(os.environ.get("FLOW4D_THREAD_BACKEND", "0")) >= 1:
            return  # thread mode: shared objects, backend still needs images
        self.cameras[cur_frame_idx].clean()
        if cur_frame_idx % 1 == 0:
            torch.cuda.empty_cache()

    def offload_stale_bulk(self, cur_frame_idx):
        if int(os.environ.get("FLOW4D_THREAD_BACKEND", "0")) >= 1:
            return  # thread mode: backend shares objects, must stay on CUDA
        # grand adaptation (env-gated, FLOW4D_ONLINE_OFFLOAD=1): long BONN seqs
        # (>~500 frames) OOM in the frontend tracking backward because self.cameras
        # retains every keyframe's bulk CUDA tensors (original_image + memoized
        # flow/flow_back) forever; the official cleanup only nulls NON-keyframes
        # one frame behind. Frontend tracking only reads current/prev/in-window
        # cameras; eval_rendering pulls GT from dataset[idx] on disk and uses just
        # the small pose tensors. So moving BULK of out-of-window cameras to CPU
        # keeps frontend GPU residency flat in sequence length -- every value the
        # program later reads is bit-identical (recoverable host copy, not a
        # delete; nothing re-reads these on the GPU path). Off by default =>
        # AV2/short-seq behavior byte-for-byte unchanged.
        keep = set(self.current_window)
        keep.add(cur_frame_idx)
        keep.add(cur_frame_idx - self.use_every_n_frames)
        if self.current_window:
            keep.add(self.current_window[0])
        for uid, cam in self.cameras.items():
            if uid >= cur_frame_idx or uid in keep:
                continue
            for attr in ("original_image", "flow", "flow_back", "_flow_back_px"):
                v = getattr(cam, attr, None)
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    setattr(cam, attr, v.cpu())
    
            
    def run(self):
        # init
        cur_frame_idx = 0
        last_keyframe_idx = 0
        # projection_matrix for viewpoints
        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=self.dataset.fx,
            fy=self.dataset.fy,
            cx=self.dataset.cx,
            cy=self.dataset.cy,
            W=self.dataset.width,
            H=self.dataset.height,
        ).transpose(0, 1)
        projection_matrix = projection_matrix.to(device=self.device)
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)
        # 
        dynamic_render=False
        keyframe_list = [0]
        while True:
            if self.q_vis2main.empty():
                if self.pause:
                    continue
            else:
                data_vis2main = self.q_vis2main.get()
                self.pause = data_vis2main.flag_pause
                if self.pause:
                    self.backend_queue.put(["pause"])
                    continue
                else:
                    self.backend_queue.put(["unpause"])

            if self.frontend_queue.empty():
                tic.record()
                if cur_frame_idx >= len(self.dataset):
                    eval_ate(
                        self.cameras,
                        self.kf_indices,
                        self.save_dir,
                        0,
                        final=True,
                        monocular=self.monocular,
                    )
                    if self.save_results:
                        save_gaussians(
                            self.gaussians, self.save_dir, "final", final=True
                        )
                    break

                if self.requested_init:
                    time.sleep(0.01)
                    continue

                if self.single_thread and self.requested_keyframe > 0 and not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                    time.sleep(0.01)
                    continue

                if not self.initialized and self.requested_keyframe > 0:
                    time.sleep(0.01)
                    continue
                if self.requested_keyframe > 0 and (cur_frame_idx - last_keyframe_idx) >= self.kf_interval and not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                    time.sleep(0.01)
                    continue
                    
                # grand adaptation (env-gated, FLOW4D_GRACEFUL_STOP=1): on a
                # frontend CUDA OOM (viewpoint/YOLO init or tracking backward),
                # stop the online loop at the last fully-tracked frame instead
                # of crashing the whole run. Downstream N_frames/eval_rendering/
                # refinement all iterate self.cameras, so metrics are computed
                # over the valid (processed) frames only. OOM is a recoverable
                # allocator error; empty_cache reclaims for the eval passes.
                # Disclosed truncation: coverage < full sequence on huge scenes.
                try:
                    viewpoint = Camera.init_from_dataset(
                        self.dataset, cur_frame_idx, projection_matrix
                    )
                    viewpoint.compute_grad_mask(self.config)

                    self.cameras[cur_frame_idx] = viewpoint

                    if self.reset:
                        self.initialize(cur_frame_idx, viewpoint)
                        self.current_window.append(cur_frame_idx)
                        cur_frame_idx += 1
                        continue

                    self.initialized = self.initialized or (
                        len(self.current_window) == self.window_size
                    )

                    # Tracking
                    start_time = time.time()
                    render_pkg = self.tracking(cur_frame_idx, viewpoint, last_keyframe_idx)
                    tracking_time = time.time() - start_time
                    print('Tracking time: ', tracking_time)
                    # grand adaptation: two processes share one 8GB card; release
                    # reserved-but-free blocks so the backend can allocate (hygiene
                    # only, no algorithm change; ~ms/frame disclosed in report).
                    torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:
                    if os.environ.get("FLOW4D_GRACEFUL_STOP", "0") != "1":
                        raise
                    # drop the partially-processed frame (no valid tracked pose);
                    # keep frames 0..cur_frame_idx-1 which are fully tracked.
                    self.cameras.pop(cur_frame_idx, None)
                    torch.cuda.empty_cache()
                    Log("GRACEFUL_STOP: frontend OOM at frame", cur_frame_idx,
                        "-> truncating to", len(self.cameras), "valid frames")
                    break
                current_window_dict = {}
                current_window_dict[self.current_window[0]] = self.current_window[1:]
                keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]
                if self.dynamic_model and self.gaussians.init_deform == 'mlp':
                    self.gaussians.deform.deform.reg_loss = 0.
                check_time = (cur_frame_idx - last_keyframe_idx) >= self.kf_interval
                # Plan B: micro-mapping between keyframes (amortized optimization)
                _micro_n = int(os.environ.get("FLOW4D_MICRO_MAP", "0"))
                _micro_stride = int(os.environ.get("FLOW4D_MICRO_STRIDE", "1"))
                if _micro_n > 0 and self.initialized and not check_time and cur_frame_idx > 0 and cur_frame_idx % _micro_stride == 0:
                    self.backend_queue.put(["micro_map", cur_frame_idx])
                    # fire-and-forget: backend accumulates micro-steps, no sync needed
                if self.requested_keyframe > 0 and not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                    self.cleanup(cur_frame_idx-1)
                    cur_frame_idx += 1
                    print("skip")
                    continue
                last_keyframe_idx = self.current_window[0]
                curr_visibility = (render_pkg["n_touched"] > 0).bool()  # grand: bool vs int64, result-identical, 8x smaller
                create_kf = self.is_keyframe(
                    cur_frame_idx,
                    last_keyframe_idx,
                    curr_visibility,
                    self.occ_aware_visibility,
                )
                if len(self.current_window) < self.window_size:
                    _occ_last = self.occ_aware_visibility.get(last_keyframe_idx, curr_visibility)
                    # A2: align visibility sizes (ack may have different gaussian count)
                    if _occ_last.shape[0] != curr_visibility.shape[0]:
                        _n = curr_visibility.shape[0]
                        if _occ_last.shape[0] > _n:
                            _occ_last = _occ_last[:_n]
                        else:
                            _occ_last = torch.cat([_occ_last, torch.zeros(_n - _occ_last.shape[0], dtype=torch.bool, device=_occ_last.device)])
                    union = torch.logical_or(
                        curr_visibility, _occ_last
                    ).count_nonzero()
                    intersection = torch.logical_and(
                        curr_visibility, _occ_last
                    ).count_nonzero()
                    point_ratio = intersection / union
                    create_kf = (
                        check_time
                        and point_ratio < self.config["Training"]["kf_overlap"]
                    )
                if self.single_thread and not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                    create_kf = check_time and create_kf
                
                create_kf = ((cur_frame_idx - last_keyframe_idx) >= self.kf_interval) or create_kf or cur_frame_idx == self.dystart
                
                
                
                if self.dataset.dynamic_objects > self.dynamic_objects and cur_frame_idx>0:
                    create_kf = True
                    new_object = True
                else:
                    new_object = False
                    
                if create_kf:
                    keyframe_list.append(cur_frame_idx)
                    self.current_window, removed = self.add_to_window(
                        cur_frame_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )
                    # Plan B: update last_keyframe_idx immediately so next iteration's
                    # check_time uses the new kf (prevents stale-index double trigger)
                    if os.environ.get("FLOW4D_KF_INTERVAL", "") or int(os.environ.get("FLOW4D_MICRO_MAP", "0")) > 0:
                        last_keyframe_idx = cur_frame_idx
                    if self.monocular and not self.initialized and removed is not None:
                        self.reset = True
                        Log(
                            "Keyframes lacks sufficient overlap to initialize the map, resetting."
                        )
                        continue
                    depth_map = self.add_new_keyframe(
                        cur_frame_idx,
                        depth=render_pkg["depth"],
                        opacity=render_pkg["opacity"],
                        init=False,
                    )
                    self.request_keyframe(
                        cur_frame_idx, viewpoint, self.current_window, depth_map, True, dynamic_render
                    )
                    # ASYNC_TRACK: populate visibility locally (backend sync won't arrive in time)
                    if int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                        self.occ_aware_visibility[cur_frame_idx] = curr_visibility
                    
                    temp_log = ("create keyframe:", cur_frame_idx, 
                                "add new gaussian:", True, 
                                "point_ratio:", point_ratio, 
                                "dynamic_render:", dynamic_render)
                    
                    Log(tag="Frontend", *temp_log)
                    if not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                        self.cameras[cur_frame_idx-1].clean_key()
                else:
                    if not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                        self.cleanup(cur_frame_idx-1)
                if os.environ.get("FLOW4D_ONLINE_OFFLOAD", "0") == "1":
                    self.offload_stale_bulk(cur_frame_idx)
                    if cur_frame_idx % self.kf_interval == 0:
                        torch.cuda.empty_cache()
                cur_frame_idx += 1
                self.dynamic_objects = self.dataset.dynamic_objects
                if (
                    # self.save_results
                    # and self.save_trj
                    self.save_trj
                    and create_kf
                    and len(self.kf_indices) % self.save_trj_kf_intv == 0
                ):
                    Log("Evaluating ATE at frame: ", cur_frame_idx)
                    eval_ate(
                        self.cameras,
                        self.kf_indices,
                        self.save_dir,
                        cur_frame_idx,
                        monocular=self.monocular,
                    )
                toc.record()
                torch.cuda.synchronize()
                if create_kf and not int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")) and not int(os.environ.get("FLOW4D_MICRO_MAP", "0")):
                    # throttle at 3fps when keyframe is added
                    duration = tic.elapsed_time(toc)
                    time.sleep(max(0.01, 1.0 / 3.0 - duration / 1000))
            else:
                data = self.frontend_queue.get()
                if data[0] == "sync_backend":
                    self.sync_backend(data)

                elif data[0] == "keyframe":
                    self.sync_backend(data)
                    self.requested_keyframe -= 1

                elif data[0] == "keyframe_ack":
                    # A2: lightweight ack — update visibility + poses, no gaussian clone
                    self.occ_aware_visibility = data[1]
                    for kf_id, kf_R, kf_T in data[2]:
                        if kf_id in self.cameras:
                            self.cameras[kf_id].update_RT(kf_R.clone(), kf_T.clone())
                    self.requested_keyframe -= 1

                elif data[0] == "init":
                    self.sync_backend(data)
                    self.requested_init = False

                elif data[0] == "graceful_stop":
                    # grand: backend map() hit a structural OOM (FLOW4D_GRACEFUL_STOP=1)
                    # and asked us to truncate the online loop. The backend stays
                    # alive to serve sync_backend_final + refinement, so the final
                    # handshake completes and metrics cover the valid frames only
                    # (same coverage protocol as the frontend-side OOM break below).
                    Log("GRACEFUL_STOP: backend map() OOM at frame", cur_frame_idx,
                        "-> truncating to", len(self.cameras), "valid frames")
                    break

                elif data[0] == "stop":
                    Log("Frontend Stopped.")
                    break
