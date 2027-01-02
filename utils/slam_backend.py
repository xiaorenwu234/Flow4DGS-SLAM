import random
import time
import os

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from gaussian_splatting.gaussian_renderer import render, render_flow
from gaussian_splatting.utils.loss_utils import l1_loss, ssim, gradient_loss_flow
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj, clone_obj_cpu
from utils.pose_utils import update_pose
from utils.slam_utils import get_loss_mapping, get_loss_network, pearson_loss
import os
import matplotlib.pyplot as plt 
import numpy as np
from matplotlib.colors import Normalize
# import imageio.v2 as imageio  # or imageio.v3 if needed

from matplotlib.colors import hsv_to_rgb
import torch.nn.functional as F
from matplotlib.patches import Patch
from scipy import ndimage as ndi
import seaborn as sns
from pytorch3d.ops import knn_points

def print_lrs(optimizer, step, every=50):
    if step % every != 0:
        return

    print(f"\n[Iter {step}] Learning rates:")
    for i, group in enumerate(optimizer.param_groups):
        name = group.get("name", f"group_{i}")
        lr = group["lr"]
        print(f"  {name:20s}: {lr:.6e}")


def flow_to_rgb(flow: torch.Tensor, max_magnitude: float = None, percentile: float = 95.0):
    """
    Convert optical flow [H, W, 2] to an RGB image using HSV:
    - Hue encodes direction (angle)
    - Value encodes normalized magnitude (speed)
    - Saturation = 1
    If max_magnitude is None, uses the given percentile of magnitudes for robust scaling.
    Returns uint8 RGB array [H, W, 3].
    """
    # Ensure CPU float32
    flow = flow.detach().to(torch.float32).cpu()
    assert flow.ndim == 3 and flow.shape[-1] == 2, "flow must be [H, W, 2]"
    u, v = flow[..., 0], flow[..., 1]

    # Handle NaNs/Infs
    valid = torch.isfinite(u) & torch.isfinite(v)
    u = torch.where(valid, u, torch.zeros_like(u))
    v = torch.where(valid, v, torch.zeros_like(v))

    # Magnitude & angle
    mag = torch.sqrt(u * u + v * v)                # [H, W]
    ang = torch.atan2(v, u)                        # [-pi, pi]
    H = (ang % (2 * torch.pi)) / (2 * torch.pi)    # [0, 1]
    S = torch.ones_like(H)

    if max_magnitude is None:
        vm = mag[valid]
        if vm.numel() == 0:
            max_magnitude = 1.0
        else:
            max_magnitude = torch.quantile(vm, percentile / 100.0).item()
            if max_magnitude <= 1e-8:
                max_magnitude = 1.0

    V = torch.clamp(mag / max_magnitude, 0, 1)

    hsv = torch.stack([H, S, V], dim=-1).numpy()    # float in [0,1]
    rgb = hsv_to_rgb(hsv)                           # float in [0,1]
    # Set invalid pixels to black
    invalid = ~valid.numpy()
    rgb[invalid] = 0.0

    return (rgb * 255.0).astype(np.uint8)

def show_flow(flow: torch.Tensor, with_quiver: bool = True, step: int = 16, figsize=(7, 5), save_path: str = None):
    """
    Visualize the flow as a color image. Optionally overlay a quiver (arrows) subsampled by `step`.
    """
    rgb = flow_to_rgb(flow)  # [H, W, 3], uint8
    H, W = rgb.shape[:2]

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb, origin='upper')
    ax.set_axis_off()

    if with_quiver:
        # Subsample grid
        yy = np.arange(0, H, step)
        xx = np.arange(0, W, step)
        X, Y = np.meshgrid(xx, yy)

        flow_np = flow.detach().cpu().numpy()
        U = flow_np[yy[:, None], xx[None, :], 0]
        V = flow_np[yy[:, None], xx[None, :], 1]

        # Draw arrows; invert Y so arrows point the same way as image coordinates
        ax.quiver(X, Y, U, -V, angles='xy', scale_units='xy', scale=1.0, width=0.002, alpha=0.7)
        ax.set_ylim(H, 0)  # keep origin at top-left for consistency with the image

    plt.tight_layout()
    if save_path:
        import imageio
        imageio.imwrite(save_path, rgb)  # saves the color visualization (without quiver)
    plt.show()
    return rgb

def vis_render_process(gaussians, pipeline_params, background, viewpoint, cur_frame_idx, save_dir, out_dir="map", mask=None, dynamic=False, dynamic_model='mlp'):
    with torch.no_grad():
        if dynamic:
            if dynamic_model == 'mlp':
                time_input = gaussians.deform.deform.expand_time(viewpoint.fid)
                d_values = gaussians.deform.step(gaussians.get_dygs_xyz.detach(), time_input, 
                                                iteration=0, feature=None, 
                                                motion_mask=gaussians.motion_mask, 
                                                camera_center=viewpoint.camera_center, 
                                                time_interval=gaussians.time_interval)
                dxyz = d_values['d_xyz']
                d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                d_shs = None
            elif dynamic_model == 'offset':
                dxyz = gaussians.get_delta_xyz(gaussians.kf_list.index(viewpoint.uid))
                d_rot = gaussians.get_delta_rotation[gaussians.kf_list.index(viewpoint.uid)]
                d_scale, d_shs = 0, None
        else:
            dxyz, d_rot, d_scale, d_shs = 0, 0, 0, None
        render_pkg = render(
            viewpoint, gaussians, pipeline_params, background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, mask=mask, dc=d_shs)
        viz_im = torch.clip(render_pkg["render"].permute(1, 2, 0).detach().cpu(), 0, 1)
        
        h, w, _ = viz_im.shape
        fig, ax = plt.subplots(figsize=(w/100, h/100), dpi=100) 
        cax = ax.imshow(viz_im)
        ax.axis('off')
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        os.makedirs(save_dir, exist_ok=True)
        process_dir = os.path.join(save_dir, out_dir)
        os.makedirs(process_dir, exist_ok=True)
        save_path = os.path.join(process_dir, f"{cur_frame_idx}.png")
        plt.savefig(save_path)
        plt.close()
        return
    

def flow_to_pixels(flow, H, W, mode='grid'):
    """
    flow: [2,H,W]
    mode: 'grid' | 'ratio' | 'pixel'
    returns: flow_px [2,H,W] in *pixels*
    """
    if mode == 'pixel':
        return flow
    if mode == 'grid':
        sx, sy = (W - 1) / 2.0, (H - 1) / 2.0
    elif mode == 'ratio':
        sx, sy = float(W), float(H)
    else:
        raise ValueError("flow_mode must be 'grid' | 'ratio' | 'pixel'")
    scale = torch.tensor([sx, sy], device=flow.device, dtype=flow.dtype)[:, None, None]
    return flow * scale

def pixels_to_flow_units(flow_px, H, W, mode='grid'):
    """
    Inverse of flow_to_pixels for output consistency.
    """
    if mode == 'pixel':
        return flow_px
    if mode == 'grid':
        sx, sy = (W - 1) / 2.0, (H - 1) / 2.0
    elif mode == 'ratio':
        sx, sy = float(W), float(H)
    else:
        raise ValueError("flow_mode must be 'grid' | 'ratio' | 'pixel'")
    inv_scale = torch.tensor([1.0/sx, 1.0/sy], device=flow_px.device, dtype=flow_px.dtype)[:, None, None]
    return flow_px * inv_scale

def scale_intrinsics(K, sx, sy):
    """
    Scale intrinsics when resizing image by (sx, sy) on width/height.
    K = [[fx, 0, cx],
         [0, fy, cy],
         [0,  0,  1]]
    """
    Kds = K.clone()
    Kds[0,0] = K[0,0] * sx  # fx
    Kds[1,1] = K[1,1] * sy  # fy
    Kds[0,2] = (K[0,2] + 0.0) * sx  # cx
    Kds[1,2] = (K[1,2] + 0.0) * sy  # cy
    return Kds

# ----------------------- core model -----------------------

def _mesh(H, W, device, dtype):
    y, x = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                          torch.arange(W, device=device, dtype=dtype),
                          indexing='ij')
    return x, y  # pixel coords

def build_interaction_matrix(depth, K):
    """
    depth: [H,W] (meters), K: [3,3]
    Returns L: [2*H*W, 6] for all pixels (no masking applied here)
    NOTE: caller must mask out invalid rows.
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    x, y = _mesh(H, W, depth.device, depth.dtype)
    u, v = x, y
    Z = depth.clamp_min(1e-6)

    # translation terms (∝ 1/Z)
    du_dt = torch.stack([ -fx/Z, torch.zeros_like(Z), (u - cx)/Z ], dim=-1)  # [H,W,3]
    dv_dt = torch.stack([ torch.zeros_like(Z), -fy/Z, (v - cy)/Z ], dim=-1)

    # rotation terms (depth-independent)
    du_dw = torch.stack([
        (u - cx)*(v - cy)/fy,                 # wx
        -(fx + (u - cx)*(u - cx)/fx),         # wy
        (v - cy)                              # wz
    ], dim=-1)
    dv_dw = torch.stack([
        (fy + (v - cy)*(v - cy)/fy),
        - (u - cx)*(v - cy)/fx,
        - (u - cx)
    ], dim=-1)

    L_top = torch.cat([du_dt, du_dw], dim=-1)      # [H,W,6]
    L_bot = torch.cat([dv_dt, dv_dw], dim=-1)      # [H,W,6]
    L = torch.stack([L_top, L_bot], dim=2).reshape(-1, 6)  # [2HW,6]
    return L

def fit_twist_weighted(depth, flow_px, K, depth_valid, robust=True, iters=2, plain=False):
    """
    depth: [H,W], flow_px: [2,H,W] in pixels, K: [3,3]
    depth_valid: [H,W] boolean (depth>0)
    Returns xi: [6]
    """
    H, W = depth.shape
    L = build_interaction_matrix(depth, K)                 # [2HW,6]
    f = flow_px.permute(1,2,0).reshape(-1,2).reshape(-1)  # [2HW]

    # validity: depth valid + finite f + finite L rows
    Lfinite = torch.isfinite(L).all(dim=1)
    ffinite = torch.isfinite(f)
    valid = (depth_valid.reshape(-1).repeat_interleave(2)) & Lfinite & ffinite

    Lv = L[valid]             # [M,6]
    fv = f[valid]             # [M]
    if Lv.shape[0] < 1000 or plain:
        # very small support: fall back to unweighted least squares on whatever we have
        A = Lv.T @ Lv
        b = Lv.T @ fv
        return torch.linalg.lstsq(A, b).solution if hasattr(torch.linalg, "lstsq") else torch.linalg.solve(A, b)

    # robust IRLS on residuals r = fv - Lv @ xi
    w = torch.ones_like(fv)
    xi = torch.zeros(6, device=depth.device, dtype=depth.dtype)

    for _ in range(iters):
        # (L^T W L) xi = L^T W f
        Wv = w
        A = (Lv.T * Wv) @ Lv
        b = (Lv.T * Wv) @ fv
        # Solve (prefer solve if well-conditioned; fall back to lstsq)
        try:
            xi = torch.linalg.solve(A, b)
        except RuntimeError:
            xi = torch.linalg.lstsq(A, b).solution

        if not robust:
            break

        r = fv - (Lv @ xi)
        s = 1.4826 * torch.median(r.abs()) + 1e-6   # robust scale (MAD)
        z = r / (2.0 * s)
        w = 1.0 / (1.0 + z*z)                       # Cauchy weights

    return xi

def predict_rigid_flow_px(depth, K, xi):
    """
    Predicts rigid flow (pixels) at full resolution given depth, K, xi.
    """
    H, W = depth.shape
    L = build_interaction_matrix(depth, K)                 # [2HW,6]
    fhat = (L @ xi).reshape(H, W, 2).permute(2,0,1)        # [2,H,W]
    return fhat

# ----------------------- main entry -----------------------

@torch.no_grad()
def segment_motion_parametric(
    depth, flow, K,
    flow_mode='grid',   # 'grid' | 'ratio' | 'pixel'
    ds=2,               # downsample factor for fitting (>=1)
    robust_iters=2,
    k_mad=3.5,
    motion_mask=None,
):
    """
    Efficient motion segmentation via depth–flow parametric fit.

    depth: [H,W]  (meters), zeros invalid
    flow:  [2,H,W] (normalized in [-1,1] or pixels depending on flow_mode)
    K:     [3,3] intrinsics for *full-res* image (pixels)

    Returns dict with:
      mask_bool: [H,W]     True = dynamic
      rigid_flow_out: [2,H,W]  rigid flow in *same units as input flow*
      resid_px: [H,W]      residual magnitude (pixels)
      xi: [6]              estimated twist
    """
    assert depth.ndim == 2 and flow.ndim == 3 and flow.shape[0] == 2
    H, W = depth.shape

    flow_px = flow_to_pixels(flow, H, W, mode=flow_mode)

    depth_valid = (depth > 0) & torch.isfinite(depth)
    if motion_mask is not None:
        depth_valid = depth_valid & motion_mask

    if ds > 1:
        Hds, Wds = H // ds, W // ds
        depth_ds = F.interpolate(depth[None,None].float(), size=(Hds, Wds), mode='nearest').squeeze(0).squeeze(0)
        depth_valid_ds = (depth_ds > 0) & torch.isfinite(depth_ds)
        flow_px_ds = F.interpolate(flow_px[None].float(), size=(Hds, Wds), mode='area').squeeze(0)
        sx, sy = (Wds / W), (Hds / H)
        Kds = scale_intrinsics(K, sx, sy)
    else:
        depth_ds, depth_valid_ds, flow_px_ds, Kds = depth, depth_valid, flow_px, K

    xi = fit_twist_weighted(depth_ds, flow_px_ds, Kds, depth_valid_ds, robust=True, iters=robust_iters,)

    rigid_flow_px = predict_rigid_flow_px(depth, K, xi)

    resid = (flow_px - rigid_flow_px).pow(2).sum(0).sqrt()  
    resid_valid = resid[depth_valid]
    resid[~depth_valid] = 0.0
    if resid_valid.numel() == 0:
        mask_bool = torch.zeros_like(depth, dtype=torch.bool)
        rigid_flow_out = pixels_to_flow_units(rigid_flow_px, H, W, mode=flow_mode)
        return dict(mask_bool=mask_bool, rigid_flow_out=rigid_flow_out, resid_px=resid, xi=xi)

    med = resid_valid.median()
    mad = (resid_valid - med).abs().median().clamp_min(1e-6)
    tau = med + k_mad * 1.4826 * mad

    mask_bool = (resid > tau) & depth_valid

    rigid_flow_out = pixels_to_flow_units(rigid_flow_px, H, W, mode=flow_mode)

    rigid_flow_out[:, ~depth_valid] = 0.0

    return dict(
        mask_bool=mask_bool,
        rigid_flow_out=rigid_flow_out,
        resid_px=resid,
        xi=xi
    )

        
def _sanitize_nan_grads(gaussians, viewspace_list=None):
    # grand: rasterizer backward can emit NaN grads for degenerate gaussians
    # (near-singular covariance; observed on sparse AV2 LiDAR depth). Zero the
    # non-finite grads so Adam cannot poison parameters. Identity on finite grads.
    for group in gaussians.optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    if viewspace_list is not None:
        for v in viewspace_list:
            if v.grad is not None:
                v.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)


class BackEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gaussians = None
        self.pipeline_params = None
        self.opt_params = None
        self.background = None
        self.cameras_extent = None
        self.frontend_queue = None
        self.backend_queue = None
        self.live_mode = False
        self.sc_params = None
        self.pause = False
        # grand: set when a backend map() structural OOM triggers a coordinated
        # graceful truncation (FLOW4D_GRACEFUL_STOP=1); keeps this process alive
        # to serve the final handshake + refinement instead of deadlocking.
        self._graceful_stop = False
        self.device = "cuda"
        self.dtype = torch.float32
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.last_sent = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None
        self.dynamic_model = config["model_params"].get("dynamic_model", False)
        self.flow_offset = config["model_params"].get("flow_offset", False)
        self.insertion = config["model_params"].get("insertion", False)
        self.normal_loss = config["model_params"].get("normal_loss", 0.0)
        self.use_knn = config["model_params"].get("use_knn", False)
        self.knn_n = config["model_params"].get("knn_n", 16)
        self.knn_r = config["model_params"].get("knn_r", 0.2)
        self.depth_check = config["model_params"].get("depth_check", False)
        self.sd = config["model_params"].get("sd", False)

        self.flow_ds = config["Training"].get("flow_ds", 1)
        self.insertion_type = config["model_params"].get("insertion_type", "new")
        self.iters = 200

        # grand adaptation: was hardcoded 640x480; read calibration so 1080p
        # Spring works. Official 480p configs carry the same values (no-op).
        _cal = config["Dataset"].get("Calibration", {})
        w, h = int(_cal.get("width", 640)), int(_cal.get("height", 480))
        self.def_pix = torch.tensor(
            np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5, 1), -1).reshape(-1, 3)).cuda().float()
        self.pix_ones = torch.ones(h * w, 1).cuda().float()

        self.mapping_time = []

    def set_hyperparams(self):
        self.save_results = self.config["Results"]["save_results"]
        
        self.save_dir = self.config["Results"]["save_dir"]
        
        self.init_itr_num = int(os.environ.get("FLOW4D_INIT_ITERS", self.config["Training"]["init_itr_num"]))
        self.init_gaussian_update = self.config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = self.config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = self.config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = (
            self.cameras_extent * self.config["Training"]["init_gaussian_extent"]
        )
        self.mapping_itr_num = self.config["Training"]["mapping_itr_num"]
        # round-6 async dual-rate: env-gated iters/window reduction.
        _map_iters_ov = os.environ.get("FLOW4D_MAP_ITERS", "")
        if _map_iters_ov:
            self.mapping_itr_num = int(_map_iters_ov)
        self.gaussian_update_every = self.config["Training"]["gaussian_update_every"]
        self.dygs_gaussian_update_every = self.config["Training"].get("dygs_gaussian_update_every", self.gaussian_update_every)
        self.gaussian_update_offset = self.config["Training"]["gaussian_update_offset"]
        if self.iters < 100:
            self.gaussian_update_offset = self.iters // 4
        self.gaussian_th = self.config["Training"]["gaussian_th"]
        self.gaussian_extent = (
            self.cameras_extent * self.config["Training"]["gaussian_extent"]
        )
        self.gaussian_reset = self.config["Training"]["gaussian_reset"]
        self.size_threshold = self.config["Training"]["size_threshold"]
        self.window_size = self.config["Training"]["window_size"]
        _win_ov = os.environ.get("FLOW4D_WINDOW_SIZE", "")
        if _win_ov:
            self.window_size = int(_win_ov)
            self.config["Training"]["window_size"] = self.window_size
        self.single_thread = (
            self.config["Training"]["single_thread"]
            if "single_thread" in self.config["Training"]
            else False
        )
    
    def fill_depth_holes_with_motion_nn_np(self, depth: np.ndarray,
                                       new_mask: np.ndarray,
                                       motion_mask: np.ndarray) -> np.ndarray:
        depth = depth.copy()
        new_mask = new_mask.astype(bool)
        motion_mask = motion_mask.astype(bool)

        invalid = (depth == 0) & new_mask
        seeds = motion_mask & (depth != 0)

        if not invalid.any() or not seeds.any():
            return depth

        # Option 1: get only indices
        idx = ndi.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        rr = idx[0][invalid]   # rows of nearest seed
        cc = idx[1][invalid]   # cols of nearest seed

        # Option 2 (equivalent): _, idx = ndi.distance_transform_edt(~seeds, return_indices=True)

        depth[invalid] = depth[rr, cc]
        return depth

    def visualize_depth_filling(self, depth, new_mask, motion_mask):
        filled = self.fill_depth_holes_with_motion_nn_np(depth, new_mask, motion_mask)

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.title("Input Depth Map")
        plt.imshow(depth, cmap='turbo')
        plt.colorbar(label='Depth')
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.title("Filled Depth Map")
        plt.imshow(filled, cmap='turbo')
        plt.colorbar(label='Depth')
        plt.axis('off')

        plt.tight_layout()
        plt.savefig('depth_filling.png')
        plt.close()

        return filled 

    def add_next_kf(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None, flow_back=None, closest_frame=None):
        print(f'START self.gaussians.dygs.shape: {self.gaussians.dygs.shape}, self.gaussians.dygs.sum(): {self.gaussians.dygs.sum()}')
        
        new_mask = None
        if self.insertion and flow_back is not None:
            new_mask = self.insertion_mask(viewpoint, flow_back, closest_frame)
            # Innovation-1: hw_cost information-deficit birth gate
            _hw_birth = int(os.environ.get("FLOW4D_HW_BIRTH_GATE", "1"))
            if _hw_birth > 0 and new_mask is not None and closest_frame is not None:
                from utils.camera_utils import _ofa_session
                _img = viewpoint.original_image
                _cimg = closest_frame.original_image
                _H, _W = _img.shape[1], _img.shape[2]
                _sess = _ofa_session(_W, _H)
                if _sess is not None:
                    _cur8 = (_img.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
                    _prev8 = (_cimg.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
                    _, _cost = _sess.execute(_cur8, _prev8)
                    # only birth where HW matching is confident (low cost)
                    _cost_tau = _hw_birth if _hw_birth > 1 else 40
                    _confident = (_cost < _cost_tau)
                    _n_before = int(new_mask.sum())
                    new_mask = new_mask & _confident
                    _n_after = int(new_mask.sum())
                    if _n_before > _n_after:
                        Log(f"HW-birth-gate: {_n_before} -> {_n_after} pixels (suppressed {_n_before - _n_after})")
            depth_map = self.fill_depth_holes_with_motion_nn_np(depth_map, new_mask.cpu().numpy(), ~viewpoint.motion_mask.cpu().numpy())

            depth_map[(~viewpoint.motion_mask.cpu().numpy()) & (~new_mask.cpu().numpy())] = 0

        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map, new_mask=new_mask
        )
        print(f'AFTER self.gaussians.dygs.shape: {self.gaussians.dygs.shape}, self.gaussians.dygs.sum(): {self.gaussians.dygs.sum()}')
        if frame_idx == self.dystart:
            self.gaussians.extend_from_pcd_seq(
                viewpoint, kf_id=frame_idx, init=True, scale=scale, depthmap=depth_map, add_dygs=True,
            )
            try:
                print(f'AFTER DYSTART self.gaussians.dygs.shape: {self.gaussians.dygs.shape}, self.gaussians.dygs.sum(): {self.gaussians.dygs.sum()}')
            except:
                pass
            
    def add_next_node(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None):
        depth = np.copy(viewpoint.depth)
        depth[viewpoint.get_mask_outlier().cpu().numpy()] = 0
        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth
        )
        if self.dynamic_model=='mlp' and frame_idx>0 and not self.gaussians.deform_init:
            first_init = self.gaussians.create_node_from_depth(viewpoint, self.opt_params, self.sc_params)
            if first_init:
                self.initialize_network(frame_idx, viewpoint)
        elif self.gaussians.deform_init and self.config["Dataset"]["type"] == "CoFusion":
            self.gaussians.create_node_from_depth(viewpoint, self.opt_params, self.sc_params)
        self.initialize_network(frame_idx, viewpoint, update_gaussians=True)

    def reset(self):
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None

        # remove all gaussians
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()
    
    def initialize_network(self, cur_frame_idx, viewpoint, update_gaussians=False):
        if cur_frame_idx == self.dystart:
            inited = self.gaussians.create_node_from_depth(viewpoint, self.opt_params, self.sc_params)
            if not inited:
                return
        time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
        for mapping_iteration in range(100):
            if self.dynamic_model == 'mlp':
                d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, 
                                                    iteration=0, feature=None, 
                                                    motion_mask=self.gaussians.motion_mask, 
                                                    camera_center=viewpoint.camera_center, 
                                                    time_interval=self.gaussians.time_interval)#, detach_node=False)
                dxyz = d_values['d_xyz']
                d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
            else:
                dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                d_rot, d_scale = 0, 0
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot,
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            
            loss_init = get_loss_mapping(
                self.config, image, depth, viewpoint, opacity, initialization=True,
            )
            
            loss_init.backward()
            _sanitize_nan_grads(self.gaussians, [viewspace_point_tensor])

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )
                self.gaussians.deform.optimizer.step()
                self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
                if update_gaussians:
                    self.gaussians.optimizer.step()
                    self.gaussians._scaling.data.clamp_(-10.0, 3.0)  # grand: log-scale sanity clamp
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
        self.occ_aware_visibility[cur_frame_idx] = (n_touched > 0).bool()  # grand: bool vs int64, result-identical (logical ops + n_obs+=1/0), 8x smaller
        
        vis_render_process(self.gaussians, self.pipeline_params, self.background, viewpoint, 
                           viewpoint.uid, self.save_dir, out_dir="mapping", mask=None, dynamic=True,
                           dynamic_model=self.dynamic_model)
        Log("Initialized mlp", tag="Backend")
        
    
    def initialize_map(self, cur_frame_idx, viewpoint):

        for mapping_iteration in range(self.init_itr_num):  # self.init_itr_num
            self.iteration_count += 1
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background,
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            loss_init = get_loss_mapping(
                self.config, image, depth, viewpoint, opacity, initialization=True, rm_dynamic=not (self.dystart==cur_frame_idx)
            )
            loss_init.backward()
            _sanitize_nan_grads(self.gaussians, [viewspace_point_tensor])

            
            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )

                if self.iteration_count == self.init_gaussian_reset or (
                    self.iteration_count == self.opt_params.densify_from_iter
                ):
                    self.gaussians.reset_opacity()

                self.gaussians.optimizer.step()
                # grand: clamp log-scale to a sane range; degenerate gaussians on
                # sparse LiDAR depth can otherwise blow up to inf -> rasterizer OOB.
                # Identity for healthy scales (observed range ~[0.02, 1] m).
                self.gaussians._scaling.data.clamp_(-10.0, 3.0)
                self.gaussians.optimizer.zero_grad(set_to_none=True)

        self.occ_aware_visibility[cur_frame_idx] = (n_touched > 0).bool()  # grand: bool vs int64, result-identical (logical ops + n_obs+=1/0), 8x smaller
        Log("Initialized map", tag="Backend")

        return render_pkg
    
    def find_closest_keyframe(self, uid):
        keys = [key for key in self.viewpoints if key < uid]
        if not keys:
            return None
        closest_key = max(keys)
        return closest_key

    def _sparse_flow_loss(self, cam1, cam2, dxyz1, dxyz2, flow_fwd, flow_back):
        """Innovation-4 proxy (FLOW4D_FLOW_SUP=sparse): O(N_dy) node-level
        projection alignment replacing the 2 full-res render_flow calls per
        iteration. Dynamic gaussian centers are analytically projected into
        both cameras; the induced displacement is matched against the RAFT
        flow bilinearly sampled at the projected pixels (normalized grid
        units, resolution-independent w.r.t. flow_ds)."""
        g = self.gaussians
        dev = g._xyz.device
        dy = g.dygs.to(dev)
        xyz = g._xyz[dy]
        if xyz.shape[0] == 0:
            return torch.zeros((), device=dev)
        x1 = xyz + dxyz1
        x2 = xyz + dxyz2

        def proj(x, cam):
            pc = x @ cam.R.float().t() + cam.T.float()
            z = pc[:, 2]
            u = pc[:, 0] / z.clamp_min(1e-6) * cam.fx + cam.cx
            v = pc[:, 1] / z.clamp_min(1e-6) * cam.fy + cam.cy
            return u, v, z

        u1, v1, z1 = proj(x1, cam1)
        u2, v2, z2 = proj(x2, cam2)
        H, W = cam1.image_height, cam1.image_width
        valid = ((z1 > 0.05) & (z2 > 0.05)
                 & (u1 >= 0) & (u1 < W) & (v1 >= 0) & (v1 < H)
                 & (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H))
        if int(valid.sum()) == 0:
            return torch.zeros((), device=dev)
        sx, sy = (W - 1) / 2.0, (H - 1) / 2.0

        def sample(flow, u, v):
            grid = torch.stack([2.0 * u[valid] / (W - 1) - 1,
                                2.0 * v[valid] / (H - 1) - 1], dim=-1)[None, :, None, :]
            f = flow.permute(2, 0, 1)[None]
            return F.grid_sample(f, grid, mode='bilinear', align_corners=True)[0, :, :, 0].permute(1, 0)

        samp_b = sample(flow_back, u1, v1)
        tgt_b = torch.stack([(u2 - u1)[valid] / sx, (v2 - v1)[valid] / sy], dim=-1)
        samp_f = sample(flow_fwd, u2, v2)
        tgt_f = torch.stack([(u1 - u2)[valid] / sx, (v1 - v2)[valid] / sy], dim=-1)
        return l1_loss(samp_b, tgt_b) + l1_loss(samp_f, tgt_f)

    def _freeze_converged_static(self):
        """Method-2: freeze mature static gaussians outside active window.
        FLOW4D_FREEZE_STATIC=1: register grad hooks to zero gradients for old
        converged static points. They still render but cannot be corrupted."""
        if not int(os.environ.get("FLOW4D_FREEZE_STATIC", "1")):
            return
        if not hasattr(self.gaussians, 'unique_kfIDs') or not hasattr(self.gaussians, 'dygs'):
            return
        _cur = max(self.gaussians.kf_list) if self.gaussians.kf_list else 0
        _mature_age = int(os.environ.get("FLOW4D_FREEZE_AGE", str(5 * self.window_size)))
        _static = ~self.gaussians.dygs
        _old = self.gaussians.unique_kfIDs.to(_static.device) < (_cur - _mature_age)
        _freeze_mask = _static & _old
        _n_freeze = int(_freeze_mask.sum())
        if _n_freeze == 0:
            return
        if not hasattr(self, '_frozen_mask'):
            self._frozen_mask = torch.zeros(self.gaussians._xyz.shape[0], dtype=torch.bool, device=self.gaussians._xyz.device)
            self._freeze_hooks = []
        # A2: read back authoritative mask from GaussianModel (correctly synced after prune/densify)
        _gm_frozen = getattr(self.gaussians, '_frozen_static_mask', None)
        if _gm_frozen is not None and _gm_frozen.shape[0] == self.gaussians._xyz.shape[0]:
            self._frozen_mask = _gm_frozen.clone()
        # Resize if gaussians grew (densification) or shrunk (pruning)
        if self._frozen_mask.shape[0] < _freeze_mask.shape[0]:
            _pad = torch.zeros(_freeze_mask.shape[0] - self._frozen_mask.shape[0], dtype=torch.bool, device=_freeze_mask.device)
            self._frozen_mask = torch.cat([self._frozen_mask, _pad])
        elif self._frozen_mask.shape[0] > _freeze_mask.shape[0]:
            self._frozen_mask = self._frozen_mask[:_freeze_mask.shape[0]]
        _new_freeze = _freeze_mask & ~self._frozen_mask[:_freeze_mask.shape[0]]
        self._frozen_mask[:_freeze_mask.shape[0]] = self._frozen_mask[:_freeze_mask.shape[0]] | _new_freeze
        # Sync frozen mask to gaussian_model for prune protection
        self.gaussians._frozen_static_mask = self._frozen_mask
        # Re-register gradient hooks every call (params replaced after densify/prune)
        for _h in getattr(self, '_freeze_hooks', []):
            _h.remove()
        self._freeze_hooks = []
        _fm = self._frozen_mask
        def _make_hook(mask_ref):
            def _hook(grad):
                n = min(grad.shape[0], mask_ref.shape[0])
                grad[:n][mask_ref[:n]] = 0
                return grad
            return _hook
        for _p in ([self.gaussians._xyz, self.gaussians._rotation]
                   if int(os.environ.get("FLOW4D_FREEZE_GEOM_ONLY", "0")) >= 1
                   else [self.gaussians._xyz, self.gaussians._features_dc,
                         self.gaussians._opacity, self.gaussians._scaling,
                         self.gaussians._rotation]):
            if _p.requires_grad:
                _h = _p.register_hook(_make_hook(self._frozen_mask))
                self._freeze_hooks.append(_h)

    def _analytic_geometry_step(self, vp):
        """Innovation-3: zero-backprop analytic position correction.
        Uses rendered depth vs GT depth to shift gaussians along viewing rays.
        FLOW4D_ANALYTIC_GEO=1: replaces first N gradient steps with closed-form."""
        if not int(os.environ.get("FLOW4D_ANALYTIC_GEO", "1")):
            return
        if not hasattr(vp, 'depth') or vp.depth is None:
            return
        with torch.no_grad():
            _kf_idx = None
            for ki, kf_uid in enumerate(self.gaussians.kf_list):
                if kf_uid == vp.uid:
                    _kf_idx = ki
                    break
            if _kf_idx is None:
                return
            dxyz = self.gaussians.get_delta_xyz(_kf_idx)
            render_pkg = render(vp, self.gaussians, self.pipeline_params,
                                self.background, dynamic=False, dx=dxyz,
                                ds=0, dr=0, do=None, dc=None, uid=vp.uid)
            _rdepth = render_pkg["depth"]  # [1,H,W]
            _gt_d = torch.from_numpy(vp.depth).float().cuda()[None]  # [1,H,W]
            _valid = (_gt_d > 0.01) & (_rdepth > 0.01)
            _depth_err = (_gt_d - _rdepth) * _valid  # positive = gaussians too far
            # Only correct where error is significant but not extreme
            _sig = (_depth_err.abs() > 0.02) & (_depth_err.abs() < 0.5)
            if _sig.sum() < 10:
                return
            # Get visibility: which gaussians are visible from this view
            _vis = render_pkg.get("visibility_filter", None)
            if _vis is None:
                return
            # Project gaussian centers to image, sample depth error
            _xyz = self.gaussians.get_xyz[_vis]  # (M,3)
            _W2C = vp.world_view_transform.cuda()  # (4,4)
            _R = _W2C[:3, :3].T  # world->cam rotation
            _t = _W2C[:3, 3]
            _pts_c = (_xyz @ _R.T) + _t
            _z = _pts_c[:, 2].clamp(min=0.1)
            _u = (vp.fx * _pts_c[:, 0] / _z + vp.cx).long().clamp(0, vp.image_width - 1)
            _v = (vp.fy * _pts_c[:, 1] / _z + vp.cy).long().clamp(0, vp.image_height - 1)
            _err_at_g = _depth_err[0, _v, _u]  # (M,)
            _mask_g = _sig[0, _v, _u]
            if _mask_g.sum() < 5:
                return
            # Shift along viewing ray: dx_world = R_wc @ [0,0,dz]
            _dz = _err_at_g[_mask_g] * 0.3  # damping factor eta=0.3
            _shift_cam = torch.zeros_like(_xyz[_mask_g])
            _shift_cam[:, 2] = _dz
            _shift_world = _shift_cam @ _R  # cam->world (R is world->cam, so @ R = transpose)
            self.gaussians._xyz.data[_vis][_mask_g] += _shift_world

    def _ghost_strip(self, vp):
        """Innovation-4: depth-order violation ghost stripping.
        Prune dynamic gaussians that occlude static pixels with wrong depth.
        FLOW4D_GHOST_STRIP=1: zero extra render, uses micro_map's render."""
        if not int(os.environ.get("FLOW4D_GHOST_STRIP", "1")):
            return
        if not hasattr(vp, 'depth') or vp.depth is None:
            return
        if not hasattr(vp, 'motion_mask') or vp.motion_mask is None:
            return
        with torch.no_grad():
            _static_mask = ~vp.motion_mask  # pixels judged static
            _gt_d = torch.from_numpy(vp.depth).float().cuda()
            # Check dynamic gaussians: project to image, compare depth
            _dy_idx = torch.nonzero(self.gaussians.dygs, as_tuple=False).squeeze(1)
            if _dy_idx.numel() == 0:
                return
            # Use deformed position (base + delta) for current time
            _kf_idx = None
            for ki, kf_uid in enumerate(self.gaussians.kf_list):
                if kf_uid == vp.uid:
                    _kf_idx = ki
                    break
            _dy_xyz = self.gaussians.get_xyz[_dy_idx]
            if _kf_idx is not None:
                _dxyz_all = self.gaussians.get_delta_xyz(_kf_idx)
                if _dxyz_all is not None and _dxyz_all.shape[0] == _dy_idx.shape[0]:
                    _dy_xyz = _dy_xyz + _dxyz_all
            _W2C = vp.world_view_transform.cuda()
            _R = _W2C[:3, :3].T
            _t = _W2C[:3, 3]
            _pts_c = (_dy_xyz @ _R.T) + _t
            _z = _pts_c[:, 2]
            _valid_z = _z > 0.1
            _u = (vp.fx * _pts_c[:, 0] / _z.clamp(min=0.1) + vp.cx).long()
            _v = (vp.fy * _pts_c[:, 1] / _z.clamp(min=0.1) + vp.cy).long()
            _in_bounds = (_u >= 0) & (_u < vp.image_width) & (_v >= 0) & (_v < vp.image_height)
            _ok = _valid_z & _in_bounds
            if _ok.sum() == 0:
                return
            _u_ok, _v_ok, _z_ok = _u[_ok], _v[_ok], _z[_ok]
            _is_static_px = _static_mask[_v_ok, _u_ok]
            _gt_at = _gt_d[_v_ok, _u_ok]
            # Ghost: dynamic gaussian closer than GT depth at a STATIC pixel
            _ghost = _is_static_px & (_gt_at > 0.01) & (_z_ok < _gt_at - 0.15)
            if _ghost.sum() < 3:
                return
            # Track violation count per gaussian
            if not hasattr(self, '_ghost_count'):
                self._ghost_count = torch.zeros(self.gaussians._xyz.shape[0], device="cuda")
            _N_cur = self.gaussians._xyz.shape[0]
            if self._ghost_count.shape[0] < _N_cur:
                _pad = torch.zeros(_N_cur - self._ghost_count.shape[0], device="cuda")
                self._ghost_count = torch.cat([self._ghost_count, _pad])
            elif self._ghost_count.shape[0] > _N_cur:
                self._ghost_count = self._ghost_count[:_N_cur]
            _dy_ok_idx = _dy_idx[_ok]
            self._ghost_count[_dy_ok_idx[_ghost]] += 1
            # Prune after 2 consecutive violations
            _prune_dy = self._ghost_count[_dy_idx] >= 2
            if _prune_dy.sum() > 0:
                _full_mask = torch.zeros(self.gaussians._xyz.shape[0], dtype=torch.bool, device="cuda")
                _full_mask[_dy_idx[_prune_dy]] = True
                self.gaussians.prune_points(_full_mask)
                self._ghost_count = self._ghost_count[~_full_mask]
                # Sync frozen mask after pruning
                if hasattr(self, '_frozen_mask') and self._frozen_mask.shape[0] == _full_mask.shape[0]:
                    self._frozen_mask = self._frozen_mask[~_full_mask]

    def _analytic_color_update(self, vp, render_pkg, kf_idx):
        """Innovation-A: Zero-backprop Gauss-Seidel color projection.
        Rendered color is LINEAR in SH DC. One forward render + scatter update
        replaces dozens of Adam color gradient steps. FLOW4D_ANALYTIC_COLOR=1."""
        if not int(os.environ.get("FLOW4D_ANALYTIC_COLOR", "0")):
            return
        with torch.no_grad():
            _rendered = render_pkg["render"]  # [3,H,W]
            _gt = vp.original_image
            if not _gt.is_cuda:
                _gt = _gt.cuda()
            _residual = _gt - _rendered  # [3,H,W] RGB residual
            _vis = render_pkg.get("visibility_filter", None)
            if _vis is None or _vis.sum() < 10:
                return
            # Project visible gaussian centers to image
            _xyz = self.gaussians.get_xyz[_vis]
            _W2C = vp.world_view_transform.cuda()
            _R = _W2C[:3, :3].T
            _t = _W2C[:3, 3]
            _pts_c = (_xyz @ _R.T) + _t
            _z = _pts_c[:, 2].clamp(min=0.1)
            _H, _W = _residual.shape[1], _residual.shape[2]
            _u = (vp.fx * _pts_c[:, 0] / _z + vp.cx).long().clamp(0, _W - 1)
            _v = (vp.fy * _pts_c[:, 1] / _z + vp.cy).long().clamp(0, _H - 1)
            # Sample residual at each gaussian's projected pixel
            _r_at_g = _residual[:, _v, _u].T  # (M,3)
            # Damped update: eta=0.5, convert RGB->SH_DC (C0=0.28209479177387814)
            _C0 = 0.28209479177387814
            _eta = float(os.environ.get("FLOW4D_COLOR_ETA", "0.5"))
            _delta_sh = _r_at_g * _C0 * _eta
            # Only update where residual is meaningful (avoid noise amplification)
            _mag = _r_at_g.abs().mean(dim=1)
            _active = _mag > 0.005  # skip near-zero residual
            if _active.sum() == 0:
                return
            # Innovation-D: protect occluded static gaussians from color wash
            _protect = torch.zeros(_vis.sum(), dtype=torch.bool, device="cuda")
            if int(os.environ.get("FLOW4D_OCCLUSION_IMMUNE", "0")):
                _dygs_vis = self.gaussians.dygs[_vis]
                _static_vis = ~_dygs_vis
                # Static gaussians behind dynamic ones at same pixel are occluded
                if hasattr(vp, 'motion_mask') and vp.motion_mask is not None:
                    _is_dynamic_px = vp.motion_mask[_v, _u]
                    _protect = _static_vis & _is_dynamic_px
            _update_mask = _active & ~_protect
            if _update_mask.sum() == 0:
                return
            # Scatter update to _features_dc (shape [N,1,3])
            _vis_idx = torch.nonzero(_vis, as_tuple=False).squeeze(1)
            _target_idx = _vis_idx[_update_mask]
            self.gaussians._features_dc.data[_target_idx, 0, :] += _delta_sh[_update_mask]

    def _pg_cache_features(self, kf_idx):
        """Extract ORB + local 3D for a keyframe, store on CPU."""
        import cv2
        if not hasattr(self, '_pg_feat_cache'):
            self._pg_feat_cache = {}
        if kf_idx in self._pg_feat_cache:
            return
        vp = self.viewpoints.get(kf_idx)
        if vp is None or vp.original_image is None or vp.depth is None:
            return
        img_np = (vp.original_image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        if img_np.ndim == 3 and img_np.shape[2] == 3:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_np.squeeze()
        mm = vp.motion_mask
        mask_np = None
        if mm is not None:
            m = mm.cpu().numpy()
            if m.ndim == 3:
                m = m.squeeze(0)
            mask_np = (m * 255).astype(np.uint8)
        orb = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=4)
        kp, desc = orb.detectAndCompute(gray, mask_np)
        if desc is None or len(kp) < 20:
            return
        depth_np = vp.depth
        if depth_np.ndim == 3:
            depth_np = depth_np.squeeze(0)
        dH, dW = depth_np.shape
        H, W = gray.shape
        fx, fy, cx, cy = vp.fx, vp.fy, vp.cx, vp.cy
        pts3d, valid_kp, valid_desc = [], [], []
        for i, p in enumerate(kp):
            u, v = int(p.pt[0]), int(p.pt[1])
            du, dv = u * dW // W, v * dH // H
            if 0 <= dv < dH and 0 <= du < dW:
                z = float(depth_np[dv, du])
                if 0.1 < z < 10.0:
                    pts3d.append([(u - cx) / fx * z, (v - cy) / fy * z, z])
                    valid_kp.append(p)
                    valid_desc.append(desc[i])
        if len(pts3d) < 20:
            return
        self._pg_feat_cache[kf_idx] = (
            valid_kp, np.array(valid_desc), np.array(pts3d, dtype=np.float64))

    def _pose_graph_correction(self, current_kf_idx):
        """Phase C v3: ORB feature-based relative pose graph.
        Measurements are pure Frame-to-Frame in LOCAL camera coords (no stored pose).
        Adjacent + revisit edges (|j-i|>=15). Huber LM. Correct C2W gaussian transform."""
        if os.environ.get("FLOW4D_POSE_GRAPH", "0") != "1":
            return
        import cv2
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation as Rot
        Log(f"PGv3: called for kf={current_kf_idx}")
        # --- Step 1: Use cached features ---
        if not hasattr(self, '_pg_feat_cache'):
            self._pg_feat_cache = {}
        if current_kf_idx not in self._pg_feat_cache:
            self._pg_cache_features(current_kf_idx)
        if current_kf_idx not in self._pg_feat_cache:
            return
        # --- Step 2: Build edges (adjacent + revisit) ---
        kf_indices = sorted(self._pg_feat_cache.keys())
        if len(kf_indices) < 5:
            Log(f"PGv3: only {len(kf_indices)} cached kfs, skip")
            return
        edges = []  # (idx_i, idx_j, R_ij, t_ij, n_inliers)
        cur_pos = kf_indices.index(current_kf_idx) if current_kf_idx in kf_indices else len(kf_indices) - 1
        # Match current against: adjacent + top-3 revisit by pose distance
        targets = []
        if cur_pos >= 1:
            targets.append(kf_indices[cur_pos - 1])  # adjacent
        # Revisit: find kfs with |frame_gap|>=15, rank by translation distance
        vp_cur = self.viewpoints.get(current_kf_idx)
        if vp_cur is not None and cur_pos >= 15:
            T_cur = vp_cur.T.detach().cpu().numpy()
            candidates = []
            for ki in range(max(0, cur_pos - 60), cur_pos - 14):
                idx_c = kf_indices[ki]
                vp_c = self.viewpoints.get(idx_c)
                if vp_c is not None:
                    dist = np.linalg.norm(vp_c.T.detach().cpu().numpy() - T_cur)
                    candidates.append((dist, idx_c))
            candidates.sort()
            for _, idx_c in candidates[:3]:
                if idx_c not in targets:
                    targets.append(idx_c)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        for idx_j in targets:
            if idx_j not in self._pg_feat_cache:
                continue
            kp_i, desc_i, pts3d_i = self._pg_feat_cache[current_kf_idx]
            kp_j, desc_j, pts3d_j = self._pg_feat_cache[idx_j]
            raw_matches = bf.knnMatch(desc_i, desc_j, k=2)
            # Lowe's ratio test
            matches = []
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    matches.append(pair[0])
            if len(matches) < 12:
                continue
            matches = sorted(matches, key=lambda m: m.distance)[:80]
            # 3D-3D correspondences: pts_i (local cam i) <-> pts_j (local cam j)
            P_i = np.array([pts3d_i[m.queryIdx] for m in matches])
            P_j = np.array([pts3d_j[m.trainIdx] for m in matches])
            # Kabsch with RANSAC-like inlier filtering
            # Find R, t such that P_j ≈ R @ P_i + t
            best_inliers = 0
            best_R, best_t = None, None
            for _ in range(20):  # mini-RANSAC
                idx_sample = np.random.choice(len(P_i), min(6, len(P_i)), replace=False)
                Pi_s, Pj_s = P_i[idx_sample], P_j[idx_sample]
                ci, cj = Pi_s.mean(0), Pj_s.mean(0)
                Hi = (Pi_s - ci).T @ (Pj_s - cj)
                U, S, Vt = np.linalg.svd(Hi)
                d = np.linalg.det(Vt.T @ U.T)
                D = np.diag([1, 1, d])
                R_est = Vt.T @ D @ U.T
                t_est = cj - R_est @ ci
                # Count inliers (reproj < 3cm)
                err = np.linalg.norm((R_est @ P_i.T).T + t_est - P_j, axis=1)
                n_in = int((err < 0.03).sum())
                if n_in > best_inliers:
                    best_inliers = n_in
                    # Refit on inliers
                    in_mask = err < 0.03
                    Pi_in, Pj_in = P_i[in_mask], P_j[in_mask]
                    ci2, cj2 = Pi_in.mean(0), Pj_in.mean(0)
                    H2 = (Pi_in - ci2).T @ (Pj_in - cj2)
                    U2, S2, Vt2 = np.linalg.svd(H2)
                    d2 = np.linalg.det(Vt2.T @ U2.T)
                    best_R = Vt2.T @ np.diag([1, 1, d2]) @ U2.T
                    best_t = cj2 - best_R @ ci2
            if best_inliers >= 12 and best_R is not None:
                # Sanity: relative translation should be < 2m for adjacent, < 5m for revisit
                t_norm = np.linalg.norm(best_t)
                max_t = 2.0 if abs(current_kf_idx - idx_j) < 20 else 5.0
                if t_norm < max_t:
                    edges.append((current_kf_idx, idx_j, best_R, best_t, best_inliers))
        n_adj = sum(1 for e in edges if abs(e[0] - e[1]) < 20)
        n_rev = len(edges) - n_adj
        # Accumulate global edges
        if not hasattr(self, '_pg_edges'):
            self._pg_edges = []
        self._pg_edges.extend(edges)
        if len(edges) < 2:
            Log(f"PGv3: only {len(edges)} edges (adj={n_adj}, rev={n_rev}), skip")
            return
        # --- Step 3: Pose graph LM (Huber) ---
        # Collect all kfs involved in edges
        involved = sorted(set([e[0] for e in edges] + [e[1] for e in edges]))
        n_kf = len(involved)
        kf_to_i = {idx: i for i, idx in enumerate(involved)}
        # Init params: [axis_angle(3), T(3)] per kf
        x0 = np.zeros(n_kf * 6)
        for i, idx in enumerate(involved):
            vp = self.viewpoints[idx]
            x0[i*6:i*6+3] = Rot.from_matrix(vp.R.detach().cpu().numpy()).as_rotvec()
            x0[i*6+3:i*6+6] = vp.T.detach().cpu().numpy()
        def residuals(x):
            res = []
            for (idx_i, idx_j, R_ij, t_ij, wt) in edges:
                pi, pj = kf_to_i[idx_i], kf_to_i[idx_j]
                Ri = Rot.from_rotvec(x[pi*6:pi*6+3]).as_matrix()
                Ti = x[pi*6+3:pi*6+6]
                Rj = Rot.from_rotvec(x[pj*6:pj*6+3]).as_matrix()
                Tj = x[pj*6+3:pj*6+6]
                # Predicted: T_j = T_ij @ T_i => R_j_pred = R_ij@R_i, T_j_pred = R_ij@T_i + t_ij
                R_pred = R_ij @ Ri
                T_pred = R_ij @ Ti + t_ij
                # Rotation residual: log(R_pred @ Rj.T)
                e_R = Rot.from_matrix(R_pred @ Rj.T).as_rotvec()
                e_T = T_pred - Tj
                w = np.sqrt(wt) / 5.0
                res.extend(e_R * w)
                res.extend(e_T * w)
            # Gauge: fix first kf (strong prior)
            res.extend((x0[:6] - x[:6]) * 10.0)
            return np.array(res)
        try:
            result = least_squares(residuals, x0, loss='huber', f_scale=0.02,
                                   method='trf', max_nfev=50, verbose=0)
            x_opt = result.x
        except Exception as _lm_e:
            Log(f"PGv3: LM failed: {_lm_e}")
            return
        # --- Step 4: Apply corrections (C2W rigid transform, STATIC only) ---
        n_corrected = 0
        max_corr = 0.0
        for i, idx in enumerate(involved):
            vp = self.viewpoints[idx]
            R_old = vp.R.detach().cpu().numpy()
            T_old = vp.T.detach().cpu().numpy()
            R_new = Rot.from_rotvec(x_opt[i*6:i*6+3]).as_matrix()
            T_new = x_opt[i*6+3:i*6+6]
            dt_norm = np.linalg.norm(T_new - T_old)
            if dt_norm < 0.002:  # skip < 2mm
                continue
            if dt_norm > 0.10:  # reject > 10cm (safety)
                continue
            max_corr = max(max_corr, dt_norm)
            # Update viewpoint
            vp.R = torch.from_numpy(R_new).float().to(vp.R.device)
            vp.T = torch.from_numpy(T_new).float().to(vp.T.device)
            # C2W rigid transform for STATIC gaussians bound to this kf:
            # p_w_new = R_new.T @ R_old @ p_w_old + R_new.T @ (T_old - T_new)
            dR_w = R_new.T @ R_old  # world-frame rotation delta
            dt_w = R_new.T @ (T_old - T_new)  # world-frame translation delta
            kf_mask = (self.gaussians.unique_kfIDs.to(self.gaussians.dygs.device) == idx) & (~self.gaussians.dygs)
            if kf_mask.any():
                dR_t = torch.from_numpy(dR_w).float().to('cuda')
                dt_t = torch.from_numpy(dt_w).float().to('cuda')
                xyz = self.gaussians._xyz.data[kf_mask]
                self.gaussians._xyz.data[kf_mask] = (xyz @ dR_t.T) + dt_t
                # Rotate orientations
                from gaussian_splatting.utils.general_utils import build_rotation
                rot = self.gaussians._rotation.data[kf_mask]
                R_gauss = build_rotation(rot)
                R_gauss_new = dR_t @ R_gauss
                quats = Rot.from_matrix(R_gauss_new.cpu().numpy()).as_quat()  # xyzw
                quats_wxyz = np.roll(quats, 1, axis=1)  # -> wxyz
                self.gaussians._rotation.data[kf_mask] = torch.from_numpy(quats_wxyz).float().to('cuda')
            n_corrected += 1
        Log(f"PoseGraph v3: {len(edges)} edges (adj={n_adj}, rev={n_rev}), "
            f"corrected {n_corrected}/{n_kf} kfs, max_dt={max_corr:.4f}m")

    def _micro_map(self, iters=2):
        """Plan B: lightweight micro-mapping. Single random view per iter,
        no densification/pruning/flow. Amortizes mapping across frames.
        FLOW4D_STREAM_REPLAY=1: global residual replay + SSIM + depth loss
        (eliminates need for offline color_refinement)."""
        if not hasattr(self, 'current_window') or len(self.current_window) == 0:
            return
        from gaussian_splatting.utils.loss_utils import l1_loss, ssim
        import random
        _stream = int(os.environ.get("FLOW4D_STREAM_REPLAY", "1"))
        valid_kfs = []
        for frame_idx in self.current_window:
            if frame_idx not in self.viewpoints:
                continue
            vp = self.viewpoints[frame_idx]
            if not hasattr(vp, 'original_image') or vp.original_image is None:
                continue
            for ki, kf_uid in enumerate(self.gaussians.kf_list):
                if kf_uid == vp.uid:
                    valid_kfs.append((frame_idx, ki))
                    break
        if not valid_kfs:
            return
        # Innovation-3: analytic geometry correction (zero backprop)
        _latest_vp = self.viewpoints[valid_kfs[0][0]]
        self._analytic_geometry_step(_latest_vp)
        # Innovation-4: ghost stripping
        self._ghost_strip(_latest_vp)
        # Method-1: build global replay pool (all historical kfs)
        _replay_pool = []
        if _stream:
            for ki, kf_uid in enumerate(self.gaussians.kf_list):
                if kf_uid in self.viewpoints:
                    vp = self.viewpoints[kf_uid]
                    if hasattr(vp, 'original_image') and vp.original_image is not None:
                        _replay_pool.append((kf_uid, ki))
        for _ in range(iters):
            if _stream and _replay_pool:
                # S3b: residual-weighted replay sampling (instead of uniform)
                if not hasattr(self, '_kf_residual'):
                    self._kf_residual = {}
                _weights = np.array([self._kf_residual.get(uid, 0.05) for uid, _ in _replay_pool])
                _weights = _weights / _weights.sum()
                _pick = np.random.choice(len(_replay_pool), p=_weights)
                _choices = [valid_kfs[0], _replay_pool[_pick]]
            else:
                # original: 50% latest kf, 50% random from window
                if random.random() < 0.5:
                    _choices = [valid_kfs[0]]
                else:
                    _choices = [random.choice(valid_kfs)]
            for frame_idx, kf_idx in _choices:
                vp = self.viewpoints[frame_idx]
                gt_img = vp.original_image
                if not gt_img.is_cuda:
                    gt_img = gt_img.cuda()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                dxyz = self.gaussians.get_delta_xyz(kf_idx)
                # Innovation-1: Active-Tile ROI crop (full-res, only high-residual area)
                _active_tile = int(os.environ.get("FLOW4D_ACTIVE_TILE", "1"))
                _use_crop = False
                if _active_tile and _stream:
                    if not hasattr(self, '_roi_boxes'):
                        self._roi_boxes = {}
                        self._roi_replay_n = {}
                    # no_grad ROI refresh every 4 visits (zero backward memory)
                    _rn = self._roi_replay_n.get(vp.uid, 0)
                    self._roi_replay_n[vp.uid] = _rn + 1
                    if vp.uid in self._roi_boxes and (_rn % 4 == 3):
                        with torch.no_grad():
                            _rp_full = render(vp, self.gaussians, self.pipeline_params,
                                              self.background, dynamic=False, dx=dxyz,
                                              ds=0, dr=0, do=None, dc=None, uid=vp.uid)
                            _res = (gt_img - _rp_full["render"]).abs().mean(dim=0)
                            _H, _W = _res.shape
                            _ts = 16
                            _th, _tw = _H // _ts, _W // _ts
                            _tiles = _res[:_th*_ts, :_tw*_ts].reshape(_th, _ts, _tw, _ts).mean(dim=(1,3))
                            _thresh = _tiles.flatten().quantile(0.7)
                            _hot = _tiles > _thresh
                            if _hot.any():
                                _ys, _xs = torch.nonzero(_hot, as_tuple=True)
                                _rx = max(0, int(_xs.min()) * _ts - 16)
                                _ry = max(0, int(_ys.min()) * _ts - 16)
                                _rw = min(_W - _rx, (int(_xs.max()) + 1) * _ts - int(_xs.min()) * _ts + 32)
                                _rh = min(_H - _ry, (int(_ys.max()) + 1) * _ts - int(_ys.min()) * _ts + 32)
                                self._roi_boxes[vp.uid] = (_rx, _ry, _rw, _rh)
                        del _rp_full
                    if vp.uid in self._roi_boxes:
                        _rx, _ry, _rw, _rh = self._roi_boxes[vp.uid]
                        if _rw > 48 and _rh > 48 and (_rw < vp.image_width * 0.8 or _rh < vp.image_height * 0.8):
                            from types import SimpleNamespace
                            from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
                            import math as _math
                            _cxt, _cyt = vp.cx - _rx, vp.cy - _ry
                            _P = getProjectionMatrix2(0.01, 100.0, _cxt, _cyt, vp.fx, vp.fy, _rw, _rh).transpose(0, 1).to(vp.world_view_transform.device)
                            _wvt = vp.world_view_transform
                            _fpt = (_wvt.unsqueeze(0) @ _P.unsqueeze(0)).squeeze(0)
                            _vp_c = SimpleNamespace(
                                FoVx=2*_math.atan(_rw/(2*vp.fx)), FoVy=2*_math.atan(_rh/(2*vp.fy)),
                                image_height=_rh, image_width=_rw,
                                world_view_transform=_wvt,
                                projection_matrix=_P, full_proj_transform=_fpt,
                                camera_center=vp.camera_center,
                                uid=vp.uid, time=vp.time,
                                cam_rot_delta=getattr(vp, 'cam_rot_delta', None),
                                cam_trans_delta=getattr(vp, 'cam_trans_delta', None))
                            render_pkg = render(_vp_c, self.gaussians, self.pipeline_params,
                                                self.background, dynamic=False, dx=dxyz,
                                                ds=0, dr=0, do=None, dc=None, uid=vp.uid)
                            gt_img = gt_img[:, _ry:_ry+_rh, _rx:_rx+_rw]
                            _use_crop = True
                if not _use_crop:
                    render_pkg = render(vp, self.gaussians, self.pipeline_params,
                                        self.background, dynamic=False, dx=dxyz,
                                        ds=0, dr=0, do=None, dc=None, uid=vp.uid)
                    # Compute per-viewpoint ROI from residual for next replay pass
                    if _active_tile and _stream:
                        with torch.no_grad():
                            _res = (gt_img - render_pkg["render"]).abs().mean(dim=0)  # [H,W]
                            _H, _W = _res.shape
                            _ts = 16
                            _th, _tw = _H // _ts, _W // _ts
                            _tiles = _res[:_th*_ts, :_tw*_ts].reshape(_th, _ts, _tw, _ts).mean(dim=(1,3))
                            _thresh = _tiles.flatten().quantile(0.7)
                            _hot = _tiles > _thresh
                            if _hot.any():
                                _ys, _xs = torch.nonzero(_hot, as_tuple=True)
                                _rx = int(_xs.min()) * _ts
                                _ry = int(_ys.min()) * _ts
                                _rw = (int(_xs.max()) + 1) * _ts - _rx
                                _rh = (int(_ys.max()) + 1) * _ts - _ry
                                # Pad 16px margin
                                _rx = max(0, _rx - 16); _ry = max(0, _ry - 16)
                                _rw = min(_W - _rx, _rw + 32); _rh = min(_H - _ry, _rh + 32)
                                self._roi_boxes[vp.uid] = (_rx, _ry, _rw, _rh)
                            else:
                                self._roi_boxes[vp.uid] = (0, 0, _W, _H)
                _rendered = render_pkg["render"]
                if _stream:
                    # Full loss matching color_refinement: L1 + SSIM + depth
                    # Bug-fix: offset model uses full-image supervision (mask=None)
                    # to avoid zero-gradient on dynamic gaussians (86% of points).
                    _mask = None
                    if _use_crop and _mask is not None:
                        _mask = _mask[_ry:_ry+_rh, _rx:_rx+_rw]
                    Ll1 = l1_loss(_rendered, gt_img, mask=_mask)
                    loss = 0.8 * Ll1 + 0.2 * (1.0 - ssim(_rendered, gt_img, mask=_mask))
                    _depth = render_pkg.get("depth", None)
                    if _depth is not None and hasattr(vp, 'depth') and vp.depth is not None:
                        _gt_d = torch.from_numpy(vp.depth).to(dtype=torch.float32, device=_depth.device)[None]
                        if _use_crop:
                            _gt_d = _gt_d[:, _ry:_ry+_rh, _rx:_rx+_rw]
                        _dmask = (_gt_d > 0.01).view(*_depth.shape)
                        if _mask is not None:
                            _dmask = _mask.view(*_gt_d.shape) * _dmask
                        loss = loss + 0.1 * torch.abs(_depth * _dmask - _gt_d * _dmask).mean()
                else:
                    loss = l1_loss(_rendered, gt_img)
                if loss.requires_grad:
                    # S3b: update per-kf residual EMA for weighted replay
                    if not hasattr(self, '_kf_residual'):
                        self._kf_residual = {}
                    _r_val = float(loss.detach().item())
                    _old = self._kf_residual.get(frame_idx, _r_val)
                    self._kf_residual[frame_idx] = 0.7 * _old + 0.3 * _r_val
                    loss.backward()
                    self.gaussians.optimizer.step()
                # Innovation-A+D: zero-backprop color projection (AFTER grad step)
                self._analytic_color_update(vp, render_pkg, kf_idx)

    def map(self, current_window, prune=False, iters=1, dynamic_network=False, dynamic_render=False, rm_initdy=False):
        if len(current_window) == 0:
            return
        # grand GT-Pose protocol: GT_MAP_ITERS raises the mapping iteration
        # ceiling so HARD_CAP_MS (wall clock) is the binding budget constraint
        # (official iters=50 can exhaust before 200/400ms). Env unset =
        # official iteration count. NOTE: the dyn/static half-split (i<iters/2)
        # scales with iters, so tight caps may truncate before the static
        # stage -- same truncation class as the existing HARD_CAP_MS gate.
        iters = int(os.environ.get("GT_MAP_ITERS", iters))
        # Round-7b: pre-map gaussian cap (split static/dynamic pools).
        _cap = int(os.environ.get("FLOW4D_GAUSSIAN_CAP", "0"))
        if _cap > 0 and self.gaussians.get_xyz.shape[0] > _cap:
            _n = self.gaussians.get_xyz.shape[0]
            _opa = self.gaussians.get_opacity.squeeze()
            _dygs = self.gaussians.dygs
            _n_static = int((~_dygs).sum())
            _n_dynamic = int(_dygs.sum())
            # Elastic cap: dynamic max 24%, unused quota goes to static
            _cap_dynamic = int(_cap * 0.24)
            _cap_static = _cap - min(_n_dynamic, _cap_dynamic)
            _pm = torch.zeros(_n, dtype=torch.bool, device='cuda')
            # Prune dynamic excess within dynamic pool
            if _n_dynamic > _cap_dynamic:
                _dyn_idx = torch.nonzero(_dygs, as_tuple=False).squeeze(1)
                _dyn_opa = _opa[_dyn_idx]
                _, _sort_idx = _dyn_opa.sort()
                _n_del = _n_dynamic - _cap_dynamic
                _pm[_dyn_idx[_sort_idx[:_n_del]]] = True
            # Prune static excess within static pool (protect frozen)
            if _n_static > _cap_static:
                _stat_idx = torch.nonzero(~_dygs, as_tuple=False).squeeze(1)
                _stat_opa = _opa[_stat_idx].clone()
                _frozen = getattr(self, '_frozen_mask', None)
                if _frozen is not None and _frozen.shape[0] == _n:
                    _stat_opa[_frozen[_stat_idx]] = 999.0
                _, _sort_idx = _stat_opa.sort()
                _n_del = _n_static - _cap_static
                _del_idx = _stat_idx[_sort_idx[:_n_del]]
                if _frozen is not None and _frozen.shape[0] == _n:
                    _del_idx = _del_idx[~_frozen[_del_idx]]
                _pm[_del_idx] = True
            if _pm.any():
                self.gaussians.prune_points(_pm)
                # A2: sync backend _frozen_mask after cap prune
                if hasattr(self, '_frozen_mask') and self._frozen_mask.shape[0] == _n:
                    self._frozen_mask = self._frozen_mask[~_pm]
            Log(f"Pre-map cap {_n} -> {self.gaussians.get_xyz.shape[0]} (stat {_n_static}/{_cap_static}, dyn {_n_dynamic}/{_cap_dynamic})")
        # Step-2 velocity: snapshot offset before optimization for incremental velocity
        _vel_offset_before = None
        if int(os.environ.get("FLOW4D_VELOCITY_MODEL", "0")) >= 1:
            _vel_offset_before = self.gaussians._vel_offsets[-1].detach().clone()
        #
        key_opt = []
        if len(current_window) > 3:
            key_opt = self.viewpoints[current_window[0]].keyframe_selection_overlap(self.dataset, self.viewpoints, self.viewpoints[current_window[2]].uid)
        
        key_opt = current_window[:3] + key_opt
        
        self.viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in key_opt]
        random_viewpoint_stack = []
        frames_to_optimize = self.config["Training"]["pose_window"]
        current_window_set = set(key_opt)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx in current_window_set:
                continue
            random_viewpoint_stack.append(viewpoint)
        flow_weights = self.config["Training"]["flow_loss"]
        delta = self.config["Training"]["delta"] if "delta" in self.config["Training"] else 5
        

        motion_start = {}
        rgb_start = {}
        first_uid = self.viewpoint_stack[0].uid

        # grand-protocol time cap (env-gated; unset = official behavior).
        # Truncates this keyframe's mapping iterations by wall clock, same
        # layer as DynaGSLAM's HARD_CAP_MS mapper gate.
        _cap_ms = float(os.environ["HARD_CAP_MS"]) if os.environ.get("HARD_CAP_MS") else None
        _cap_t0 = time.time()

        # grand (env-gated): per-viewpoint gradient accumulation for mapping.
        # Spring 1080p: key_opt + 2 random render/SSIM/flow autograd graphs are
        # all retained until the single summed backward below -> OOM on 8GB.
        # Backward-per-viewpoint frees each graph immediately; gradients are
        # identical to one summed-loss backward (fp add-order only). Restricted
        # to the 'offset' model where loss_network==0 (no shared deform graph
        # needs retain_graph). Off by default => official path byte-identical.
        _map_accum = os.environ.get("FLOW4D_MAP_ACCUM", "0") == "1" and self.dynamic_model == 'offset'
        _active_view = int(os.environ.get("FLOW4D_ACTIVE_VIEW", "1")) >= 1
        _active_thr = float(os.environ.get("FLOW4D_ACTIVE_THR", "0.02"))
        _view_residual = {}  # uid -> last photometric L1
        _map_subsample = int(os.environ.get("FLOW4D_MAP_SUBSAMPLE", "0")) >= 1
        _ba_keep = int(os.environ.get("FLOW4D_BA_KEEP", "1"))  # newest N kf always in BA

        for i in range(iters):
            if _cap_ms is not None and (time.time() - _cap_t0) * 1000.0 > _cap_ms:
                break
            if (self.dynamic_model == 'mlp' and (i>iters//2)) or (self.dynamic_model == 'offset' and iters>1):
                self.iteration_count += 1
            loss_network = 0
            self.last_sent += 1
            dygs_scaling = 0
            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            keyframes_opt = []

            flag = i < iters/2
            static_stage = self.sd and flag


            start_time = time.time()
            
            if i < iters/2:
                dynamic = True
                flow_weights = self.config["Training"]["flow_loss"]
            else:
                dynamic = False
                flow_weights = self.config["Training"]["flow_loss_fine"] if "flow_loss_fine" in self.config["Training"] else self.config["Training"]["flow_loss"]  
                
            # grand numerical-hygiene guard: viewpoint_stack is built from
            # key_opt (= current_window[:3] + overlap-selected kfs), which can
            # be shorter than current_window when keyframe_selection_overlap
            # returns few frames (seen on spring_0030: IndexError at frame ~16).
            # The stack *is* the selected keyframe set, so iterate its real
            # length. Identical to the original when len(key_opt)==len(current_
            # window); only prevents the out-of-range crash otherwise.
            for cam_idx in range(len(self.viewpoint_stack)):
                viewpoint = self.viewpoint_stack[cam_idx]
                # A1: subsample — after first full iter, only newest kf (cam_idx==0)
                if _map_subsample and i > 0 and cam_idx >= _ba_keep:
                    continue
                # Direction-2: Residual-Driven Active View Sampling.
                # Skip converged viewpoints in later iterations; always
                # process the newest keyframe (cam_idx==0) and first pass.
                if (_active_view and i > iters // 4 and cam_idx > 0
                        and viewpoint.uid in _view_residual
                        and _view_residual[viewpoint.uid] < _active_thr):
                    continue
                keyframes_opt.append(viewpoint)
                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, 
                                                        iteration=0, feature=None, 
                                                        motion_mask=self.gaussians.motion_mask, 
                                                        camera_center=viewpoint.camera_center, 
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    elif dynamic_render and self.gaussians.deform_init:
                        with torch.no_grad():
                            time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                            N = time_input.shape[0]
                            ast_noise = torch.randn(1, 1, device=time_input.device).expand(N, -1) * self.gaussians.time_interval * self.gaussians.smooth_term(self.iteration_count) 
                            d_values = self.gaussians.deform.step(self.gaussians.get_xyz.detach(), time_input+ast_noise, 
                                                            iteration=0, feature=None, 
                                                            motion_mask=self.gaussians.motion_mask, 
                                                            camera_center=viewpoint.camera_center, 
                                                            time_interval=self.gaussians.time_interval)
                            dxyz = d_values['d_xyz'].detach()
                            d_rot, d_scale = d_values['d_rotation'].detach(), d_values['d_scaling'].detach()
                            if d_values['d_opacity'] is not None: 
                                d_opac=d_values['d_opacity'].detach()
                            else:
                                d_opac =None
                            if d_values["d_color"] is not None: 
                                d_color = d_values["d_color"].detach()
                            else:
                                d_color=None
                    else:
                        dxyz = 0
                        d_rot, d_scale, d_opac, d_color = None, 0, None, None
                    dygs_scaling += d_scale
                
                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None
                

                
                render_pkg = render(
                    viewpoint, 
                    self.gaussians, 
                    self.pipeline_params, 
                    self.background, 
                    dynamic=False, 
                    dx=dxyz, 
                    ds=d_scale, 
                    dr=d_rot, 
                    do=d_opac, 
                    dc=d_color,
                )
                
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )

                use_mask_loss = False

                if (not static_stage) and 'mask_loss' in self.config['Training'] and self.config["Training"]["mask_loss"] > 0:
                    use_mask_loss = True
                    render_pkg_dygs = render(
                        viewpoint, 
                        self.gaussians, 
                        self.pipeline_params, 
                        torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"), 
                        dynamic=False, 
                        dx=dxyz, 
                        ds=d_scale, 
                        dr=d_rot, 
                        do=d_opac, 
                        dc=d_color,
                        mask=(self.gaussians.dygs==True),
                        render_mask=True,
                    )

                    opacity_np_dygs = render_pkg_dygs["render"][0, :, :].detach().cpu().squeeze(0).numpy()
                    mask_loss = F.binary_cross_entropy(render_pkg_dygs["render"][0:1, :, :], 
                                                       (~viewpoint.motion_mask.unsqueeze(0)).type(torch.float32))
                    

                    loss_mapping = loss_mapping + self.config["Training"]["mask_loss"] * mask_loss


                # print(f"Mapping {viewpoint.uid} with {viewpoint.original_image.shape} image, {viewspace_point_tensor.shape} points, {visibility_filter.sum()} visible points, depth: {depth.mean().item():.3f}")
                # Extract from render_pkg
                image = render_pkg["render"]  # torch.Size([3, H, W]), assumed in [0, 1]
                depth = render_pkg["depth"]   # torch.Size([1, H, W]) or [H, W]
                viewpoint_id = viewpoint.uid  # int or str

                if i==0 and self.save_results:
                    rgb_start[cam_idx] = image.detach().cpu()

                # Setup output directory
                output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
                os.makedirs(output_dir, exist_ok=True)
                
                if iters-1 == i and self.save_results and iters>1:
                    #---------- Save RGB ----------
                    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
                    image_np = image_np.clip(0.0, 1.0)
                    # Scale to [0, 255] and convert to uint8
                    image_np = (image_np * 255.0).astype("uint8")

                    image_start_np = rgb_start[cam_idx].permute(1, 2, 0).numpy()
                    image_start_np = image_start_np.clip(0.0, 1.0)
                    # Scale to [0, 255] and convert to uint8
                    image_start_np = (image_start_np * 255.0).astype("uint8")

                    image_gt_np = viewpoint.original_image.cpu().permute(1, 2, 0).numpy()
                    image_gt_np = (image_gt_np * 255.0).astype("uint8")
                    
                    # ---------- Save Depth ----------
                    depth_np = depth.detach().cpu().squeeze().numpy()
                    depth_viz = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
                    # Setup figure
                    fig, axes = plt.subplots(1, 3+use_mask_loss, figsize=(20, 6))

                    axes[0].imshow(image_start_np)
                    # axes[0].imshow(opacity_np_dygs, cmap='viridis', vmin=0, vmax=1, origin='upper')
                    axes[0].set_title("Rendered RGB Start")
                    axes[0].axis("off")

                    axes[1].imshow(image_np)
                    axes[1].set_title("Rendered RGB")
                    axes[1].axis("off")

                    axes[2].imshow(image_gt_np, cmap='plasma')
                    axes[2].set_title("GT RGB")
                    axes[2].axis("off")

                    if use_mask_loss:

                        axes[3].imshow(opacity_np_dygs, cmap='viridis', vmin=0, vmax=1, origin='upper')
                        axes[3].set_title("Rendered Dynamic Mask")
                        axes[3].axis("off")


                    plt.tight_layout()

                    if cam_idx == 0:
                        post = '_start'
                    else:
                        post = f'_{max(current_window)}'

                    viewpoint_id = viewpoint.uid
                    save_path = os.path.join(output_dir, f"mapping_{viewpoint_id}_loss{post}.png")
                    plt.savefig(save_path)
                    plt.close()

                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None
                    
                if (flow_weights > 0) and ((dynamic_network == 'mlp' and self.gaussians.deform_init) or (dynamic_network == 'offset' and (not static_stage))):
                    flow_start_time = time.time()
                    closest_keyframe = self.find_closest_keyframe(viewpoint.uid)
                    if closest_keyframe is not None:
                        flow, flow_back = viewpoint.generate_flow(viewpoint.original_image.cuda(), self.viewpoints[closest_keyframe].original_image.cuda(), ds=self.flow_ds)
                        if os.environ.get("FLOW4D_FLOW_SUP", "sparse") == "sparse" and self.dynamic_model == 'offset':
                            # innovation-4 proxy: node-level projection alignment
                            # replaces both render_flow calls (and the dense
                            # flow_grad_loss, which needs dense maps -- disclosed).
                            d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                            loss_mapping += flow_weights * self._sparse_flow_loss(
                                viewpoint, self.viewpoints[closest_keyframe], dxyz, d_xyz2, flow, flow_back)
                        else:
                            if self.dynamic_model == 'mlp':
                                time_input = self.gaussians.deform.deform.expand_time(self.viewpoints[closest_keyframe].fid)
                                N = time_input.shape[0]
                                d_value2 = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, 
                                                                iteration=0, feature=None, 
                                                                motion_mask=self.gaussians.motion_mask, 
                                                                camera_center=self.viewpoints[closest_keyframe].camera_center, 
                                                                time_interval=self.gaussians.time_interval)
                                d_xyz2 = d_value2["d_xyz"]
                            elif self.dynamic_model == 'offset':
                                d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                                d_rot2 = 0
                                d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}

                            ## backward flow
                            render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                      ds=self.flow_ds)
                            coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)

                            
                            # using motion_mask
                            dynamic_mask = (~viewpoint.motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()

                            if self.flow_ds > 1:
                                dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_weights*l1_loss(flow_back*dynamic_mask, coor1to2_motion*dynamic_mask)
                            else:
                                loss_mapping += flow_weights*l1_loss(flow_back*dynamic_mask, coor1to2_motion*dynamic_mask)

                            if "flow_grad_loss" in self.config["Training"]:
                                flow_grad_loss = gradient_loss_flow(flow_back, coor1to2_motion, mask=dynamic_mask)
                                flow_grad_weight = self.config["Training"]["flow_grad_loss"]
                                if self.dynamic_model == 'mlp':
                                    loss_network += flow_grad_weight*flow_grad_loss
                                else:
                                    loss_mapping += flow_grad_weight*flow_grad_loss
                            
                            
                            ## forward flow
                            render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                          ds=self.flow_ds)
                            coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                            # using motion_mask
                            dynamic_mask = (~self.viewpoints[closest_keyframe].motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()

                            if self.flow_ds > 1:
                                dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()

                            
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_weights*l1_loss(flow*dynamic_mask, coor2to1_motion*dynamic_mask) 
                            else:
                                loss_mapping += flow_weights*l1_loss(flow*dynamic_mask, coor2to1_motion*dynamic_mask)

                            if "flow_grad_loss" in self.config["Training"]:
                                flow_grad_loss = gradient_loss_flow(flow, coor2to1_motion, mask=dynamic_mask)
                                if self.dynamic_model == 'mlp':
                                    loss_network += flow_grad_weight*flow_grad_loss
                                else:
                                    loss_mapping += flow_grad_weight*flow_grad_loss
                            

                            if i==(0+self.sd*iters//2) and self.save_results:
                                motion_start[cam_idx] = coor2to1_motion.clone().detach()
                            if i==iters-1 and iters>1 and self.save_results:
                                if cam_idx == 0:
                                    viewpoint.save_flow(motion_start[cam_idx], coor2to1_motion, gt=flow, save_path=os.path.join(output_dir, f"mapping_{viewpoint.uid}_flow_start.png"))
                                else:
                                    viewpoint.save_flow(motion_start[cam_idx], coor2to1_motion, gt=flow, save_path=os.path.join(output_dir, f"mapping_{viewpoint.uid}_flow_{max(current_window)}.png"))
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), dynamic=dynamic
                    )
                        
                else:
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render),
                    )
                if dynamic_network and self.gaussians.deform_init and (self.dynamic_model == 'mlp'):
                    loss_network += 1e-3 * self.gaussians.deform.deform.arap_loss(t=viewpoint.fid, delta_t=delta*self.gaussians.time_interval, t_samp_num=4)
                    loss_network += 1e-3 * self.gaussians.deform.deform.elastic_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)
                

                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)
                n_touched_acm.append(n_touched)

                if _map_accum and isinstance(loss_mapping, torch.Tensor):
                    # Innovation: local ARAP displacement smoothness regularization
                    _arap_w = float(os.environ.get("FLOW4D_ARAP_WEIGHT", "0"))
                    if _arap_w > 0 and self.dynamic_model == 'offset' and dxyz is not None and dxyz.shape[0] > 4:
                        _dy_pos = self.gaussians.get_xyz[self.gaussians.dygs].detach()
                        _n_dy_ar = _dy_pos.shape[0]
                        # subsample for large scenes
                        if _n_dy_ar > 1024:
                            _sub = torch.randperm(_n_dy_ar, device=_dy_pos.device)[:1024]
                            _dy_pos = _dy_pos[_sub]
                            _dxyz_sub = dxyz[_sub]
                        else:
                            _dxyz_sub = dxyz
                        _dists = torch.cdist(_dy_pos, _dy_pos)
                        _dists.fill_diagonal_(float('inf'))
                        _, _nn_idx = _dists.topk(4, dim=1, largest=False)
                        _nn_delta = _dxyz_sub[_nn_idx]  # [N, 4, 3]
                        _arap_loss = ((_nn_delta - _dxyz_sub.unsqueeze(1)) ** 2).mean()
                        loss_mapping = loss_mapping + _arap_w * _arap_loss
                    # grand: free this viewpoint's graph now; grads accumulate
                    # into .grad exactly as the official single summed backward.
                    loss_mapping.backward()
                    loss_mapping = 0

                
            _n_random = 1 if (_map_subsample and i > 0) else 2
            random_views = torch.randperm(len(random_viewpoint_stack))[:_n_random]
            random_uids = [random_viewpoint_stack[rv].uid for rv in random_views]
            
            for cam_idx in random_views:
                viewpoint = random_viewpoint_stack[cam_idx]
                
                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, 
                                                        iteration=0, feature=None, 
                                                        motion_mask=self.gaussians.motion_mask, 
                                                        camera_center=viewpoint.camera_center, 
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    elif dynamic_render and self.gaussians.deform_init:
                        with torch.no_grad():
                            time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                            N = time_input.shape[0]
                            ast_noise = torch.randn(1, 1, device=time_input.device).expand(N, -1) * self.gaussians.time_interval * self.gaussians.smooth_term(self.iteration_count) 
                            d_values = self.gaussians.deform.step(self.gaussians.get_xyz.detach(), time_input+ast_noise, 
                                                            iteration=0, feature=None, 
                                                            motion_mask=self.gaussians.motion_mask, 
                                                            camera_center=viewpoint.camera_center, 
                                                            time_interval=self.gaussians.time_interval)
                            dxyz = d_values['d_xyz'].detach()
                            d_rot, d_scale = d_values['d_rotation'].detach(), d_values['d_scaling'].detach()
                            if d_values['d_opacity'] is not None: 
                                d_opac=d_values['d_opacity'].detach()
                            else:
                                d_opac =None
                            if d_values["d_color"] is not None: 
                                d_color = d_values["d_color"].detach()
                            else:
                                d_color=None
                    else:
                        dxyz = 0
                        d_rot, d_scale, d_opac, d_color = None, 0, None, None
                    dygs_scaling += d_scale
                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None
                
                
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, do=d_opac, dc=d_color,
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )

                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None
                if (flow_weights > 0) and ((not static_stage) and ((dynamic_network and self.gaussians.deform_init) or self.dynamic_model == 'offset')):
                    if dynamic or True:
                        closest_keyframe = self.find_closest_keyframe(viewpoint.uid)
                        if closest_keyframe is not None:
                            
                            flow, flow_back = viewpoint.generate_flow(viewpoint.original_image.cuda(), self.viewpoints[closest_keyframe].original_image.cuda(), ds=self.flow_ds)
                            
                            if os.environ.get("FLOW4D_FLOW_SUP", "sparse") == "sparse" and self.dynamic_model == 'offset':
                                # innovation-4: same node-level projection alignment
                                # on the random-viewpoint path (was dense-only).
                                d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                                loss_mapping += flow_weights * self._sparse_flow_loss(
                                    viewpoint, self.viewpoints[closest_keyframe], dxyz, d_xyz2, flow, flow_back)
                            else:
                                if self.dynamic_model == 'mlp':
                                    time_input = self.gaussians.deform.deform.expand_time(self.viewpoints[closest_keyframe].fid)
                                    N = time_input.shape[0]
                                    d_value2 = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, 
                                                                    iteration=0, feature=None, 
                                                                    motion_mask=self.gaussians.motion_mask, 
                                                                    camera_center=self.viewpoints[closest_keyframe].camera_center, 
                                                                    time_interval=self.gaussians.time_interval)
                                    d_xyz2 = d_value2["d_xyz"]
                                elif self.dynamic_model == 'offset':
                                    d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                                    d_rot2 = 0
                                    d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}
                                ## backward flow
                                render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                          ds=self.flow_ds)
                                coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)
                                # using motion_mask
                                dynamic_mask = (~viewpoint.motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                                if self.flow_ds > 1:
                                    dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                                if self.dynamic_model == 'mlp':
                                    loss_network += flow_weights*l1_loss(flow_back*dynamic_mask, coor1to2_motion*dynamic_mask)
                                else:
                                    loss_mapping += flow_weights*l1_loss(flow_back*dynamic_mask, coor1to2_motion*dynamic_mask)

                                ## forward flow
                                render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                              ds=self.flow_ds)
                                coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                                # using motion_mask
                                dynamic_mask = (~self.viewpoints[closest_keyframe].motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                                if self.flow_ds > 1:
                                    dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                                if self.dynamic_model == 'mlp':
                                    loss_network += flow_weights*l1_loss(flow*dynamic_mask, coor2to1_motion*dynamic_mask)
                                else:
                                    loss_mapping += flow_weights*l1_loss(flow*dynamic_mask, coor2to1_motion*dynamic_mask)


                        loss_mapping += get_loss_mapping(
                            self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), dynamic=dynamic,
                        )
                    
                else:
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), mask=mask,
                    )
                
                if dynamic_network and self.gaussians.deform_init and self.dynamic_model == 'mlp':
                    loss_network += 1e-4 * self.gaussians.deform.deform.elastic_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)
                    loss_network += 1e-4 * self.gaussians.deform.deform.arap_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

                # Direction-2: record per-viewpoint photometric residual
                if _active_view:
                    with torch.no_grad():
                        _gt_img = viewpoint.original_image.cuda()
                        _view_residual[viewpoint.uid] = float(
                            (image - _gt_img).abs().mean())

                if _map_accum and isinstance(loss_mapping, torch.Tensor):
                    # grand: free this random viewpoint's graph now (see above).
                    loss_mapping.backward()
                    loss_mapping = 0

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += float(os.environ.get("FLOW4D_ISO_W", "10")) * isotropic_loss.mean()
            
            loss_mapping.backward(retain_graph=True)
            
            gaussian_split = False
            ## Deinsifying / Pruning Gaussians
            with torch.no_grad():
                if not (_map_subsample and i > 0):
                    self.occ_aware_visibility = {}
                # grand numerical-hygiene guard: n_touched_acm is appended once
                # per selected viewpoint (len == len(self.viewpoint_stack)/
                # viewpoint_stack), which can be shorter than current_window when
                # keyframe_selection_overlap returns few frames (spring_0030:
                # IndexError here at frame ~17). Mirror the author's own
                # densification loop that bounds by the acm list length.
                # Identical when the invariant holds; only prevents the crash.
                for idx in range(min(len(current_window), len(n_touched_acm))):
                    kf_idx = current_window[idx]
                    n_touched = n_touched_acm[idx]
                    self.occ_aware_visibility[kf_idx] = (n_touched > 0).bool()  # grand: bool, result-identical

                # # compute the visibility of the gaussians
                # # Only prune on the last iteration and when we have full window
                if prune:
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 3
                        self.gaussians.n_obs.fill_(0)
                        for window_idx, visibility in self.occ_aware_visibility.items():
                            self.gaussians.n_obs += visibility.cpu()
                        to_prune = None
                        if prune_mode == "odometry":
                            to_prune = self.gaussians.n_obs < 3
                            # make sure we don't split the gaussians, break here.
                        if prune_mode == "slam":
                            # only prune keyframes which are relatively new
                            sorted_window = sorted(current_window, reverse=True)
                            mask = self.gaussians.unique_kfIDs >= sorted_window[2]
                            if not self.initialized:
                                mask = self.gaussians.unique_kfIDs >= 0
                            to_prune = torch.logical_and(
                                self.gaussians.n_obs <= prune_coviz, mask
                            )
                        if to_prune is not None and self.monocular:
                            self.gaussians.prune_points(to_prune.cuda())
                            for idx in range(min(len(current_window), len(n_touched_acm))):
                                current_idx = current_window[idx]
                                self.occ_aware_visibility[current_idx] = (
                                    self.occ_aware_visibility[current_idx][~to_prune]
                                )
                        if not self.initialized:
                            self.initialized = True
                            Log("Initialized 4DGS-SLAM", tag="Backend")

                    
                    
                    return False

                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx], visibility_filter_acm[idx]
                    )
                
                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset and (i>(iters//2) or (self.dynamic_model=='offset'))
                )
                # Round-7b: fixed local densification iteration — decouples
                # pruning timing from global kf counter to avoid torch 1.13
                # numel overflow triggered by shifted kf schedules.
                if int(os.environ.get("FLOW4D_FIXED_DENSIFY", "0")) >= 1:
                    update_gaussian = (i == iters - 5)
                # Round-7: disable mid-mapping densification to prevent torch 1.13
                # numel overflow (pruning resizes params while autograd graph alive).
                if int(os.environ.get("FLOW4D_NO_MID_DENSIFY", "1")) >= 1:
                    update_gaussian = False 

                if rm_initdy:
                    update_gaussian = (iters - i-10 == 0)  # 
                

                # TODO
                if update_gaussian:
                    print(f'update gaussians in iteration {self.iteration_count}')
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    # Round-7b: hard cap total gaussians to prevent rasterizer
                    # backward numel overflow on 8GB GPU (torch 1.13).
                    _cap = int(os.environ.get("FLOW4D_GAUSSIAN_CAP", "0"))
                    if _cap > 0 and self.gaussians.get_xyz.shape[0] > _cap:
                        _n = self.gaussians.get_xyz.shape[0]
                        _opa = self.gaussians.get_opacity.squeeze()
                        _, _idx = _opa.sort()
                        _prune_mask = torch.zeros(_n, dtype=torch.bool, device='cuda')
                        _prune_mask[_idx[:_n - _cap]] = True
                        self.gaussians.prune_points(_prune_mask)
                        Log(f"Capped gaussians {_n} -> {_cap}")
                    gaussian_split = True

                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ) and ((i>(iters//2)) or (self.dynamic_model=='offset')):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)
                    gaussian_split = True
                
                

                self.keyframe_optimizers.step()
                self.keyframe_scheduler.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                for cam_idx in range(min(frames_to_optimize, len(self.viewpoint_stack))):
                    viewpoint = self.viewpoint_stack[cam_idx]
                    if viewpoint.uid == 0:
                        continue
                    update_pose(viewpoint)
                
                if self.dynamic_model == 'mlp':
                    if (dynamic_network) and self.gaussians.deform_init:
                        loss_network.backward()
                        self.gaussians.deform.optimizer.step()
                        self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
                        self.keyframe_optimizers.zero_grad(set_to_none=True)
                    
                    if i>(iters//2):
                        self.gaussians.optimizer.step()
                        self.gaussians._scaling.data.clamp_(-10.0, 3.0)  # grand: log-scale sanity clamp
                        self.gaussians.optimizer.zero_grad(set_to_none=True)
                        self.gaussians.update_learning_rate(self.iteration_count)
                    else:
                        self.gaussians.optimizer.zero_grad(set_to_none=True)

                else:
                
                    self.gaussians.optimizer.step()
                    self.gaussians._scaling.data.clamp_(-10.0, 3.0)  # grand: log-scale sanity clamp
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
                    self.gaussians.update_learning_rate(self.iteration_count)
            

        # 大改1b: Dynamic-to-Static Reclamation (FLOW4D_RECLAIM=1).
        # After mapping, dynamic gaussians with near-zero displacement across
        # K recent keyframes are proven static → reclaim to static set.
        if int(os.environ.get("FLOW4D_RECLAIM", "0")) >= 1:
            self._reclaim_static_gaussians()

        # Step-2 velocity model: after optimization, estimate velocity from
        # INCREMENTAL offset change (not total offset) and re-anchor.
        if int(os.environ.get("FLOW4D_VELOCITY_MODEL", "0")) >= 1:
            with torch.no_grad():
                _cur_kf = current_window[-1] if len(current_window) > 0 else 0
                _dt_kf = float(_cur_kf) - self.gaussians._vel_t_ref
                if _dt_kf > 0 and self.gaussians._vel_offsets.shape[1] > 0 and _vel_offset_before is not None:
                    # velocity = (offset_after - offset_before) / dt (EMA blend)
                    _delta_off = self.gaussians._vel_offsets[-1] - _vel_offset_before
                    if _delta_off.shape == self.gaussians._vel_velocity.shape:
                        _v_new = _delta_off / _dt_kf
                        _alpha = 0.7
                        self.gaussians._vel_velocity.mul_(1 - _alpha).add_(_v_new * _alpha)
                self.gaussians._vel_t_ref = float(_cur_kf)
                # Save offset snapshot for eval interpolation (detached, no grad)
                self.gaussians._vel_history.append((_cur_kf, self.gaussians._vel_offsets[-1].detach().clone()))

        return gaussian_split
    
    def _reclaim_static_gaussians(self):
        """大改2-P2: Adaptive percentile-based reclamation.
        Reclaim the bottom P% of dynamic gaussians by displacement magnitude.
        Truly dynamic objects have large consistent motion; pseudo-static
        ones have small optimizer-noise jitter. Percentile adapts to scene scale."""
        g = self.gaussians
        if g.dygs.sum() < 50 or len(g.kf_list) < 3:
            return
        pct = float(os.environ.get("FLOW4D_RECLAIM_PCT", "0.15"))
        K = min(3, len(g.kf_list))
        recent_kfs = g.kf_list[-K:]
        dy_idx = torch.where(g.dygs)[0]
        # delta tensors may be smaller than current N (densification adds gaussians)
        # find minimum delta size across recent keyframes
        min_size = min(g.get_delta_xyz(g.kf_list.index(kf)).shape[0] for kf in recent_kfs)
        valid_dy = dy_idx[dy_idx < min_size]
        if valid_dy.shape[0] < 50:
            return
        max_disp = torch.zeros(valid_dy.shape[0], device=valid_dy.device)
        prev_d = None
        for kf_idx in recent_kfs:
            ki = g.kf_list.index(kf_idx)
            d = g.get_delta_xyz(ki).detach()[valid_dy]
            if prev_d is not None:
                disp = (d - prev_d).norm(dim=-1)
                max_disp = torch.maximum(max_disp, disp)
            prev_d = d
        # percentile threshold: reclaim bottom P% by displacement
        thr_val = torch.quantile(max_disp, pct)
        reclaim_mask = max_disp <= thr_val
        n_reclaim = int(reclaim_mask.sum())
        if n_reclaim > 0:
            reclaim_ids = valid_dy[reclaim_mask]
            g.dygs[reclaim_ids] = False
            Log(f"Reclaimed {n_reclaim} pseudo-dynamic gaussians to static "
                f"(thr={thr_val:.4f}m, remaining dygs={int(g.dygs.sum())})")

    
    def color_refinement(self, dynamic_network=False):
        # grand adaptation: release mapping reserved blocks before refinement
        # (frontend idles holding its own cache on the shared 8GB card).
        torch.cuda.empty_cache()
        Log("Starting color refinement")
        # flow-study: tag subsequent generate_flow profiling as refinement phase
        from utils import camera_utils as _fcu
        _fcu.FLOW_PROFILE_PHASE = "refinement"

            
        flow_weights = self.config["Training"]["flow_loss"]

        iteration_total = int(os.environ.get("FLOW4D_REFINE_ITERS", "1500"))
        if iteration_total == 0:
            print("4DGS-SLAM: color_refinement SKIPPED (FLOW4D_REFINE_ITERS=0)")
            return
        # Unfreeze all static gaussians for refinement (polish needs full access)
        if hasattr(self, '_freeze_hooks') and self._freeze_hooks:
            for _h in self._freeze_hooks:
                _h.remove()
            self._freeze_hooks = []
            self._frozen_mask = torch.zeros_like(self._frozen_mask)
            print("4DGS-SLAM: unfroze static gaussians for refinement")
        # grand (env-gated): per-viewpoint gradient accumulation for refinement.
        # Spring 1080p: 10 retained render/SSIM/flow autograd graphs per iter
        # OOM on 8GB; backward-per-viewpoint frees each graph immediately.
        # Gradients identical to one summed-loss backward (fp add-order only).
        _accum = os.environ.get("FLOW4D_REFINE_ACCUM", "0") == "1"
        for iteration in tqdm(range(1, iteration_total + 1)):
            loss = 0
            viewpoint_idx_stack = list(self.viewpoints.keys())
            viewpoint_list = []
            for _ in range(min(10, len(viewpoint_idx_stack))):
                scaling = 0
                viewpoint_cam_idx = viewpoint_idx_stack.pop(
                    random.randint(0, len(viewpoint_idx_stack) - 1)
                )
                viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
                viewpoint_list.append(viewpoint_cam_idx)
                
                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint_cam.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, #+ast_noise, 
                                                        iteration=0, feature=None, 
                                                        motion_mask=self.gaussians.motion_mask, 
                                                        camera_center=viewpoint_cam.camera_center, 
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    else:
                        dxyz, d_rot, d_scale, d_opac, d_color = 0, 0, 0, None, None
                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint_cam.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None
                    
                render_pkg = render(
                        viewpoint_cam, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, do=d_opac, dc=d_color,
                )
                
                image, depth, visibility_filter, radii = (
                    render_pkg["render"],
                    render_pkg["depth"], 
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                )


                if self.dynamic_model == 'mlp':
                    image = (torch.exp(viewpoint_cam.exposure_a)) * image + viewpoint_cam.exposure_b

                gt_image = viewpoint_cam.original_image.cuda()
                gt_depth = torch.from_numpy(viewpoint_cam.depth).to(
                    dtype=torch.float32, device=image.device
                )[None]
                depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
                if dynamic_network:
                    Ll1 = l1_loss(image, gt_image)
                    loss += (1.0 - self.opt_params.lambda_dssim) * (
                        Ll1
                    ) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image))
                    if self.dynamic_model == 'mlp':
                        loss += 1e-4 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=5*self.gaussians.time_interval, t_samp_num=8)  #1e-1 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=20*self.gaussians.time_interval)

                else:
                    Ll1 = l1_loss(image, gt_image, mask=viewpoint_cam.motion_mask)
                    loss += (1.0 - self.opt_params.lambda_dssim) * (
                        Ll1
                    ) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image, mask=viewpoint_cam.motion_mask))
                    depth_pixel_mask = viewpoint_cam.motion_mask.view(*gt_depth.shape) * depth_pixel_mask
                    
                l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)
                loss += 0.1*l1_depth.mean()  

                if 'mask_loss' in self.config['Training'] and self.config["Training"]["mask_loss"] > 0:
                    use_mask_loss = True
                    render_pkg_dygs = render(
                        viewpoint_cam, 
                        self.gaussians, 
                        self.pipeline_params, 
                        torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"), 
                        dynamic=False, 
                        dx=dxyz, 
                        ds=d_scale, 
                        dr=d_rot, 
                        do=d_opac, 
                        dc=d_color,
                        mask=(self.gaussians.dygs==True),
                        render_mask=True,
                    )

                    opacity_np_dygs = render_pkg_dygs["render"][0, :, :].detach().cpu().squeeze(0).numpy()
                    mask_loss = F.binary_cross_entropy(render_pkg_dygs["render"][0:1, :, :], 
                                                       (~viewpoint_cam.motion_mask.unsqueeze(0)).type(torch.float32),
                                                       weight=viewpoint_cam.motion_mask.unsqueeze(0).type(torch.float32)+1e-6)
                    

                    loss += 0.1 * self.config["Training"]["mask_loss"] * mask_loss
                

                if self.dynamic_model == 'offset' and flow_weights > 0:
                    closest_keyframe = self.find_closest_keyframe(viewpoint_cam.uid)
                    if closest_keyframe is not None:
                        flow, flow_back = viewpoint_cam.generate_flow(viewpoint_cam.original_image.cuda(), self.viewpoints[closest_keyframe].original_image.cuda(), ds=self.flow_ds)
                        
                        d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                        d_rot2 = 0
                        d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}

                        ## backward flow
                        render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint_cam, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                  ds=self.flow_ds)
                        coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)

                        
                        # using motion_mask
                        dynamic_mask = (~viewpoint_cam.motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                        loss += 0.5 * flow_weights*l1_loss(flow_back*dynamic_mask, coor1to2_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(flow_back, coor1to2_motion, mask=dynamic_mask)
                            flow_grad_weight = self.config["Training"]["flow_grad_loss"]
                            loss += 0.1 * flow_grad_weight*flow_grad_loss
                        
                        
                        ## forward flow
                        render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint_cam, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                      ds=self.flow_ds)
                        coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                        # using motion_mask
                        dynamic_mask = (~self.viewpoints[closest_keyframe].motion_mask).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()

                        
                        loss += 0.5 * flow_weights*l1_loss(flow*dynamic_mask, coor2to1_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(flow, coor2to1_motion, mask=dynamic_mask)
                            loss += 0.1 * flow_grad_weight*flow_grad_loss

                if _accum:
                    # grand: free this viewpoint's graph now; grads accumulate
                    # into .grad exactly as the official single summed backward.
                    # Sanitize stays once post-loop (official NaN semantics).
                    loss.backward()
                    loss = 0

            scaling = self.gaussians.get_scaling
            # print('scaling.shape:', scaling.shape)
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss += float(os.environ.get("FLOW4D_ISO_W", "10")) * isotropic_loss.mean()

            # print('viewpoint_list:', viewpoint_list)


            

            
            #if dynamic_network:
            #    loss += 1e-2 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=20*self.gaussians.time_interval)
            loss.backward()
            _sanitize_nan_grads(self.gaussians)
            
            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.optimizer.step()
                self.gaussians._scaling.data.clamp_(-10.0, 3.0)  # grand: log-scale sanity clamp
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(iteration)
                if dynamic_network and self.gaussians.deform_init:
                    self.gaussians.deform.optimizer.step()
                    self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
        Log("Map refinement done")
        torch.cuda.empty_cache()  # grand: hand reserved blocks back for frontend eval

    def push_to_frontend(self, tag=None):
        self.last_sent = 0
        keyframes = []
        for kf_idx in self.current_window:
            kf = self.viewpoints[kf_idx]
            keyframes.append((kf_idx, kf.R.clone(), kf.T.clone()))
        if tag is None:
            tag = "sync_backend"
        if self.dynamic_model == 'mlp':
            self.gaussians.deform.deform.reg_loss = 0.  # Prevent deepcopy errors

        cloned_gaussians = clone_obj(self.gaussians)
        msg = [tag, cloned_gaussians, self.occ_aware_visibility, keyframes]
        self.frontend_queue.put(msg)

    def push_to_frontend_final(self, tag=None):
        self.last_sent = 0
        keyframes = []
        for kf_idx in self.current_window:
            kf = self.viewpoints[kf_idx]
            keyframes.append((kf_idx, kf.R.clone(), kf.T.clone()))
        if tag is None:
            tag = "sync_backend_final"
        if self.dynamic_model == 'mlp':
            self.gaussians.deform.deform.reg_loss = 0.  # Prevent deepcopy errors

        # grand adaptation: OOM-resilient final handshake. This push runs right
        # after a frontend GRACEFUL_STOP OOM, when the shared 8GB card has ~zero
        # headroom; clone_obj's transient GPU doubling OOM-killed the backend
        # here and deadlocked the frontend (crowd b200, 12-15). Retry once after
        # empty_cache, then fall back to a bit-identical host-side clone (the
        # consumer restores device via to_cuda_obj). Healthy path unchanged.
        try:
            cloned_gaussians = clone_obj(self.gaussians)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            try:
                cloned_gaussians = clone_obj(self.gaussians)
            except torch.cuda.OutOfMemoryError:
                Log("FINAL_PUSH_CPU_CLONE: GPU clone OOM -> host clone fallback", tag="Backend")
                cloned_gaussians = clone_obj_cpu(self.gaussians)
        msg = [tag, cloned_gaussians, self.occ_aware_visibility, keyframes, np.mean(self.mapping_time)]
        self.frontend_queue.put(msg)

    def _map_graceful(self, *args, **kwargs):
        # grand adaptation (env-gated FLOW4D_GRACEFUL_STOP=1): backend mapping OOM
        # resilience. On huge no-cap scenes (crowd b9999) the two processes share
        # one 8GB card; backend map() can hit a structural CUDA OOM after the
        # frontend has reserved most memory (backend itself only needs ~20MiB).
        # Letting the backend process die deadlocks the frontend/main on the
        # sync_backend_final handshake (slam.py L242). Instead: keep this process
        # alive, signal the frontend to gracefully truncate the online loop (same
        # coverage protocol as the frontend-side GRACEFUL_STOP OOM break), and
        # serve sync_backend_final / color_refinement over the valid frames.
        # Pure pass-through (result-identical) when no OOM occurs.
        # 12-16 extension: b400 person_tracking2 backend died in map() backward
        # with RuntimeError('numel: integer multiplication overflow') (autograd
        # temp exceeded int32 numel at ~457 frames of gaussian growth) and
        # deadlocked the final handshake like the OOM case. Catch ONLY that
        # message besides OOM; every other RuntimeError still raises so real
        # bugs stay loud. Truncation is disclosed via truncated/stopped_at_frame.
        try:
            return self.map(*args, **kwargs)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if os.environ.get("FLOW4D_GRACEFUL_STOP", "0") != "1":
                raise
            if not isinstance(e, torch.cuda.OutOfMemoryError) and \
                    "numel: integer multiplication overflow" not in str(e):
                raise
            if not self._graceful_stop:
                self._graceful_stop = True
                Log("GRACEFUL_STOP: backend map() failed (%s) -> truncating online loop"
                    % type(e).__name__, tag="Backend")
                self.frontend_queue.put(["graceful_stop"])
            # 12-16: notify FIRST, trim cache second. After a numel overflow the
            # CUDA context can be poisoned (async IMA), so any CUDA call here --
            # even empty_cache -- may raise; letting that kill the process loses
            # the notification and deadlocks the frontend final handshake
            # (person2 b400, reproduced 12-16). The trim is hygiene only.
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return None
    
    

    def rgbd2pcd(self, depth, w2c, k, project_to_cam_w_scale=None):
        """
        depth: [H,W] z-depth in camera coords (meters)
        w2c:   [4,4] world->camera
        k:     [3,3] intrinsics
        self.def_pix: [N,3] homogeneous pixel coords (u, v, 1) at pixel centers
        """
        device = depth.device
        dtype  = torch.float32

        invk = torch.linalg.inv(torch.as_tensor(k,   device=device, dtype=dtype))
        c2w  = torch.linalg.inv(torch.as_tensor(w2c, device=device, dtype=dtype))

        # Unnormalized camera rays; rays[...,2] == 1
        def_pix = self.def_pix.to(device=device, dtype=dtype)          # [N,3] = (u, v, 1)
        rays    = (invk @ def_pix.T).T                                 # [N,3]

        z = depth.reshape(-1).to(dtype)                                # [N]
        pts_cam = rays * z[:, None]                                    # [N,3]; Z_cam == z

        if project_to_cam_w_scale is not None:
            s = project_to_cam_w_scale / pts_cam[:, 2].clamp_min(1e-12)
            pts_cam = pts_cam * s[:, None]

        ones  = torch.ones((pts_cam.shape[0], 1), device=device, dtype=dtype)
        pts4  = torch.cat([pts_cam, ones], dim=-1)                     # [N,4]
        pts_w = (c2w @ pts4.T).T[:, :3]                                # [N,3]
        return pts_w, z > 0.01

    
    def get_uv_coordinates(self, uvz, H, W):
        u = uvz[:, 0]  # x in [-1, 1]
        v = uvz[:, 1]  # y in [-1, 1]

        # Validity mask for finite coords within [-1, 1]
        finite   = torch.isfinite(u) & torch.isfinite(v)
        # in_range = (u >= -1) & (u <= 1) & (v >= -1) & (v <= 1)
        # mask_valid = finite & in_range
        mask_valid = finite

        idx_valid = torch.nonzero(mask_valid, as_tuple=False).squeeze(1)
        if idx_valid.numel() == 0:
            # grand: keep the (lin_idx, idx_valid) tuple contract so callers
            # that unpack (apply_flow_offset L1868/L1910) do not hit a None
            # TypeError. Empty lin_idx flows into the K==0 copy-forward guard.
            return idx_valid.new_empty(0), idx_valid

        u_valid = u[idx_valid]
        v_valid = v[idx_valid]

        # Map NDC [-1,1] -> pixel indices [0..W-1]/[0..H-1], nearest neighbor
        # x = ((u+1)/2)*(W-1), y = ((v+1)/2)*(H-1)
        x = (((u_valid + 1) * 0.5) * (W - 1)).round().long()
        y = (((v_valid + 1) * 0.5) * (H - 1)).round().long()

        # (Paranoia clamp to be safe against tiny numeric drift)
        x = x.clamp(0, W - 1)
        y = y.clamp(0, H - 1)
        
        lin_idx   = y * W + x                    # [K]

        return lin_idx, idx_valid
    
    def insertion_mask(self, viewpoint, flow, closest_viewpoint):
        image = viewpoint.original_image
        closest_image = closest_viewpoint.original_image
        motion_mask = viewpoint.motion_mask
        
        
        alpha = 0.5
        if image.dtype != torch.float32:
            image = image.float()
        if image.max() > 1.0:
            image = image / 255.0
        if image.ndim == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0).contiguous()  # CHW -> HWC

        if closest_image.ndim == 3 and closest_image.shape[0] == 3:
            closest_image = closest_image.permute(1, 2, 0).contiguous()  # CHW -> HWC

        H, W, _ = image.shape
        device = image.device if image.is_cuda else torch.device('cuda:0')
        dtype = image.dtype
        assert motion_mask.shape == (H, W) and flow.shape == (H, W, 2)

        # --- source pixels to warp ---
        src_mask = (motion_mask == 0)

        if self.depth_check:
            dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
            d_rot = 0
            d_scale, d_opac, d_color = 0, None, None

                
            render_pkg = render(
                viewpoint, 
                self.gaussians, 
                self.pipeline_params, 
                self.background, 
                dynamic=False, 
                dx=dxyz, 
                ds=d_scale, 
                dr=d_rot, 
                do=d_opac, 
                dc=d_color,
            )
            
            rendered_depth = render_pkg["depth"].squeeze()  # [H,W]
            depth_map = torch.from_numpy(viewpoint.depth).to(device=device, dtype=dtype)
            # print('render_depth.shape:', rendered_depth.shape, 'depth_map.shape:', depth_map.shape)
            depth_diff = rendered_depth - depth_map
            depth_threshold = 0.05  # meters
            depth_mask = (depth_diff.abs() > depth_threshold)
            src_mask = src_mask & depth_mask

        # --- absolute destination coords ---
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij"
        )

        flow_px = torch.zeros_like(flow, dtype=dtype, device=device)
        flow_px[..., 0] = flow[..., 0] * (W - 1) / 2.0  # NDC to pixels
        flow_px[..., 1] = flow[..., 1] * (H - 1) / 2.0
        xw = xx + flow_px[..., 0]
        yw = yy + flow_px[..., 1]

        # --- out-of-bounds ---
        in_bounds = (xw >= 0) & (xw <= (W - 1)) & (yw >= 0) & (yw <= (H - 1))


        if self.insertion_type == 'new':
            # Additional check that the warped pixel lands on a motion region

            x_norm = (xw / (W - 1)) * 2 - 1
            y_norm = (yw / (H - 1)) * 2 - 1

            # Stack into a grid of shape [1, H, W, 2]
            grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)

            # Prepare motion_mask for sampling: [1, 1, H, W]
            enlarged_closest_motion_mask, _ = self.enlarge_false(closest_viewpoint.motion_mask, pixels=5, outside_is_false=True)
        
            mask = enlarged_closest_motion_mask.unsqueeze(0).unsqueeze(0).to(dtype=dtype)

            # Bilinear sampling
            sampled_mask = F.grid_sample(mask, grid, align_corners=True)

            # Back to [H, W]
            sampled_mask = sampled_mask.squeeze().to(torch.bool)

            out_mask = src_mask & ((~in_bounds) | sampled_mask)
        else:
            out_mask = src_mask & (~in_bounds)

        # --- discrete warped mask ---
        xi = torch.round(xw).to(torch.int64)
        yi = torch.round(yw).to(torch.int64)
        valid = src_mask & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        warped_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
        warped_mask[yi[valid], xi[valid]] = True

        # --- helper to overlay mask on image ---
        def overlay_mask(img, mask, color):
            blended = img.clone()
            overlay = torch.zeros_like(img)
            overlay[..., 0] = color[0]
            overlay[..., 1] = color[1]
            overlay[..., 2] = color[2]
            mask3 = mask.unsqueeze(-1).expand_as(img)
            blended[mask3] = (1 - alpha) * img[mask3] + alpha * overlay[mask3]
            return blended

        # --- apply three colors ---
        img_src    = overlay_mask(image, src_mask,    (1.0, 1.0, 0.0))  # yellow
        img_warped = overlay_mask(closest_image, warped_mask, (0.0, 1.0, 1.0))  # cyan
        img_out    = overlay_mask(image, out_mask,    (1.0, 0.0, 1.0))  # magenta

        # --- visualize side by side ---
        if self.save_results:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, img, title in zip(
                axes,
                [img_src, img_warped, img_out],
                ["motion_mask == 0 (source)", "warped (in-bounds)", "warped out-of-image"]
            ):
                ax.imshow(img.cpu().numpy())
                ax.set_title(title)
                ax.axis("off")

            output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
            os.makedirs(output_dir, exist_ok=True)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion.png'), dpi=150)
            plt.close()

            plt.imshow(closest_viewpoint.motion_mask.cpu().numpy(), cmap='gray')
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion_prev.png'), dpi=150)
            plt.close()

            plt.imshow(out_mask.cpu().numpy(), cmap='gray')
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion_out.png'), dpi=150)
            plt.close()

        return out_mask
    
    def smooth_deformation_knn_radius(
        self,
        points,        # [N, 3]
        deform,        # [N, 3]
        k = 16,                 # max neighbors to consider
        r_max = None,  # maximum neighbor distance (same units as points). None = no cutoff
        weighting = "inv_dist", # "inv_dist" | "gaussian" | "uniform"
        sigma = 0.05,         # for gaussian weighting
        include_self = True,   # keep the point itself (distance 0) as a neighbor
        eps = 1e-8,
    ):
        """
        Smooth a per-point deformation field using KNN with an optional radius cutoff.

        The weight for neighbor j of point i depends on ||x_i - x_j|| (and optionally on r_max).
        If r_max is given, neighbors farther than r_max are ignored (weight = 0).
        If only the self-neighbor remains, the deformation is unchanged for that point.

        Returns:
            deform_smooth: [N, 3]
        """
        assert points.ndim == 2 and points.shape[1] == 3
        assert deform.shape == points.shape

        device = points.device
        dtype = points.dtype
        N = points.shape[0]

        P = points[None, ...]  # [1, N, 3]
        Q = points[None, ...]  # [1, N, 3]

        K_eff = k if include_self else (k + 1)

        knn = knn_points(P, Q, K=K_eff, return_nn=False)
        dists2 = knn.dists.squeeze(0)  
        idx    = knn.idx.squeeze(0)    

        if not include_self:
            dists2 = dists2[:, 1:]
            idx    = idx[:, 1:]

        deform_neighbors = deform[idx, :]  

        if weighting == "uniform":
            w = torch.ones_like(dists2, dtype=dtype, device=device)
        elif weighting == "inv_dist":
            w = 1.0 / (torch.sqrt(dists2 + eps) + eps)
        elif weighting == "gaussian":
            w = torch.exp(-dists2 / (2.0 * (sigma ** 2) + eps))
        else:
            raise ValueError(f"Unknown weighting: {weighting}")

        if r_max is not None:
            r2 = (r_max ** 2)
            mask_in = (dists2 <= r2)  
            w = w * mask_in.to(dtype)

        if include_self:
            w[:, 0] = torch.clamp(w[:, 0], min=eps)

        w_sum = w.sum(dim=-1, keepdim=True) + eps   
        w_norm = w / w_sum                           

        
        deform_smooth = (w_norm[..., None] * deform_neighbors).sum(dim=1)  
        return deform_smooth



    def enlarge_false(self, mask: torch.Tensor, pixels: int = 2, outside_is_false: bool = True):
        """
        Enlarge the False regions of a boolean mask by `pixels` and
        also return a mask marking the newly enlarged pixels.

        Args:
            mask: Bool tensor [H, W]
            pixels: Number of pixels to enlarge the False regions
            outside_is_false: If True, treat out-of-bounds as False

        Returns:
            enlarged_mask: Bool tensor [H, W] after enlarging False regions
            enlarged_region: Bool tensor [H, W], True where newly turned False
        """
        assert mask.dtype == torch.bool and mask.ndim == 2

        k = 2 * pixels + 1
        inv = (~mask).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        if outside_is_false:
            inv = F.pad(inv, (pixels, pixels, pixels, pixels), value=1.0)
            dilated = F.max_pool2d(inv, kernel_size=k, stride=1, padding=0)
        else:
            dilated = F.max_pool2d(inv, kernel_size=k, stride=1, padding=pixels)

        enlarged_mask = ~(dilated.squeeze(0).squeeze(0) > 0.0)

        # Newly enlarged region = previously True but now turned False
        enlarged_region = mask & (~enlarged_mask)

        return enlarged_mask, enlarged_region


    def apply_flow_offset(self, flow, viewpoint, closest_viewpoint, depth_consistent=True):
        """
        Apply flow offset to the gaussians based on the flow between the current viewpoint and the closest keyframe.
        """
        carnonical_xyz = self.gaussians.get_xyz.clone()[self.gaussians.dygs]
        xyz_at_t1 = carnonical_xyz.detach()  # Detach coordinates of Gaussians here

        d_xyz1 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(closest_viewpoint.uid))
        xyz_at_t1 = xyz_at_t1 + d_xyz1

        gaussians_homogeneous_coor_t1 = torch.cat([xyz_at_t1, torch.ones_like(xyz_at_t1[..., :1])], dim=-1)
        full_proj_transform = closest_viewpoint.full_proj_transform
        gaussians_uvz_coor_at_cam1 = gaussians_homogeneous_coor_t1 @ full_proj_transform
        z = gaussians_uvz_coor_at_cam1[..., -1]
        gaussians_uvz_coor_at_cam1 = gaussians_uvz_coor_at_cam1[..., :3] / (gaussians_uvz_coor_at_cam1[..., -1:] + 1e-7)

        H, W, _ = flow.shape
        device = flow.device

        uvz = gaussians_uvz_coor_at_cam1.to(device)

        

        # Gather
        flow_flat = flow.reshape(-1, 2)          # [H*W, 2]
        lin_idx, idx_valid = self.get_uv_coordinates(uvz, H, W)  # [K]


        enlarged_closest_motion_mask, fillin_closest_mask = self.enlarge_false(closest_viewpoint.motion_mask, pixels=5, outside_is_false=True)
        _, fillin_mask = self.enlarge_false(torch.from_numpy(viewpoint.depth).to(device)==0, pixels=5, outside_is_false=True)


        if depth_consistent:
            closest_depth_map = closest_viewpoint.depth.copy()
            closest_depth_map_filled = self.fill_depth_holes_with_motion_nn_np(closest_depth_map, \
                            ((~closest_viewpoint.motion_mask.cpu().numpy())*(closest_depth_map==0)) | \
                                fillin_closest_mask.cpu().numpy(), \
                                ~closest_viewpoint.motion_mask.cpu().numpy()
                                # closest_viewpoint.depth>0
                                )
            uvz_depth = torch.gather(torch.from_numpy(closest_depth_map_filled.reshape(-1)).to(device), 0, lin_idx)  # [K]
            diff = torch.abs(uvz_depth - z[idx_valid])
            depth_mask = (diff < 0.3).squeeze(-1)  # [K]
            idx_valid = idx_valid[depth_mask]
            lin_idx = lin_idx[depth_mask]

        # grand numerical-hygiene guard: when no dynamic gaussian projects
        # depth-consistently into the closest keyframe, idx_valid is empty and
        # the gather/broadcast below raises a [0,1,3] vs [0,0,3] shape error
        # (seen on bonn_balloon_tracking keyframe 10, dygs.sum()==1). K==0 means
        # there is nothing to offset, so use the same copy-forward fallback as
        # the flow_offset-disabled branch (~L2090). No-op for K>0 (result-
        # identical); only prevents the empty-projection crash.
        if idx_valid.numel() == 0:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid)
            return
        
        lin_idx = lin_idx.view(-1)
        idx_2d = lin_idx.unsqueeze(1).expand(-1, 2)  # [K,2]


        flow_at_uv = torch.gather(flow_flat, 0, idx_2d) # [K,2]
        gaussians_uvz_coor_at_cam2 = gaussians_uvz_coor_at_cam1.clone()
        gaussians_uvz_coor_at_cam2[idx_valid] += torch.cat([flow_at_uv, torch.zeros_like(flow_at_uv[:, :1], device=flow_at_uv.device)], dim=-1)


        
        lin_idx2, idx2_valid = self.get_uv_coordinates(gaussians_uvz_coor_at_cam2, H, W)  # [K]
        lin_idx2 = lin_idx2[idx_valid].view(-1)
        idx2_valid = idx2_valid[idx_valid]


        depth_map = viewpoint.depth.copy()
        depth_map_filled = self.fill_depth_holes_with_motion_nn_np(depth_map, 
                    ((~viewpoint.motion_mask.cpu().numpy())*(depth_map==0)) | \
                        fillin_mask.cpu().numpy(), \
                    ~viewpoint.motion_mask.cpu().numpy()
                        # viewpoint.depth>0
                    )


        

        deformed_gaussians_xyz, valid_mask = self.rgbd2pcd(depth=torch.from_numpy(depth_map_filled).to(device), 
                                               w2c=viewpoint.w2c,
                                               k=viewpoint.intrinsic,)
        
        valid_mask = valid_mask.to(device)
                                               
        sampled = torch.gather(valid_mask, 0, lin_idx2)
        sampled_valid_idx = torch.nonzero(sampled, as_tuple=False).squeeze(1)
        idx2_valid = idx2_valid[sampled_valid_idx]
        deformed_gaussians_xyz = deformed_gaussians_xyz[lin_idx2][sampled_valid_idx]

        deformation = deformed_gaussians_xyz - xyz_at_t1[idx2_valid]

        max_motion_mask = torch.norm(deformation, dim=-1) < 1.0
        if max_motion_mask.shape[0] > 0:
            idx2_valid = idx2_valid[max_motion_mask]
            deformation = deformation[max_motion_mask]


            if self.use_knn:
                deformation = self.smooth_deformation_knn_radius(
                    points=xyz_at_t1[idx2_valid],
                    deform=deformation,
                    k=self.knn_n,
                    r_max=self.knn_r,
                    weighting="gaussian",
                    sigma=0.05,
                    include_self=True,
                    eps=1e-8,
                )
            
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid, deformation, idx2_valid, 
                                            max_motion=0.3)

        else:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid, None, idx2_valid, 
                                            max_motion=0.3)


        # --------------------- Visualization ---------------------

        if self.save_results:

            output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            depth_np = depth_map
            depth_viz = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)

            depth_filled_np = depth_map_filled
            depth_filled_viz = (depth_filled_np - depth_filled_np.min()) / (depth_filled_np.max() - depth_filled_np.min() + 1e-8)
            # Setup figure
            fig, axes = plt.subplots(1, 2, figsize=(20, 6))

            axes[0].imshow(depth_viz, cmap='plasma')
            axes[0].set_title("Raw Depth")
            axes[0].axis("off")

            axes[1].imshow(depth_filled_viz, cmap='plasma')
            axes[1].set_title("Filled Depth")
            axes[1].axis("off")

            plt.tight_layout()

            viewpoint_id = viewpoint.uid
            save_path = os.path.join(output_dir, f"mapping_{viewpoint_id}_filldepth.png")
            plt.savefig(save_path)
            plt.close()

            os.makedirs(output_dir, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(20, 6))

            x1 = (((gaussians_uvz_coor_at_cam1[:, 0] + 1) * 0.5) * (W - 1)).round().long()
            y1 = (((gaussians_uvz_coor_at_cam1[:, 1] + 1) * 0.5) * (H - 1)).round().long()

            # (Paranoia clamp to be safe against tiny numeric drift)
            x1 = x1.clamp(0, W - 1)
            y1 = y1.clamp(0, H - 1)



            x2 = (((gaussians_uvz_coor_at_cam2[:, 0] + 1) * 0.5) * (W - 1)).round().long()
            y2 = (((gaussians_uvz_coor_at_cam2[:, 1] + 1) * 0.5) * (H - 1)).round().long()

            # (Paranoia clamp to be safe against tiny numeric drift)
            x2 = x2.clamp(0, W - 1)
            y2 = y2.clamp(0, H - 1)

            mask_viz = torch.zeros(gaussians_uvz_coor_at_cam2.shape[0], dtype=torch.bool, device=device)
            mask_viz[idx2_valid] = True

            axes[0].imshow(closest_viewpoint.original_image.cpu().numpy().transpose(1, 2, 0))
            axes[0].scatter(x1[mask_viz].cpu().numpy(), y1[mask_viz].cpu().numpy(), c='g', s=10, marker='o', alpha=0.2)
            axes[0].scatter(x1[~mask_viz].cpu().numpy(), y1[~mask_viz].cpu().numpy(), c='r', s=10, marker='o', alpha=0.2)
            axes[0].axis("off")

            axes[1].imshow(viewpoint.original_image.cpu().numpy().transpose(1, 2, 0))
            axes[1].scatter(x2[mask_viz].cpu().numpy(), y2[mask_viz].cpu().numpy(), c='g', s=10, marker='o', alpha=0.2)
            axes[1].scatter(x2[~mask_viz].cpu().numpy(), y2[~mask_viz].cpu().numpy(), c='r', s=10, marker='o', alpha=0.2)
            axes[1].axis("off")


            plt.tight_layout()

            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f"mapping_{viewpoint.uid}_debug.png"))
            plt.close()


    
    ## backend thread
    def run(self):
        # grand GT-Pose protocol: seed this spawn child process (spawn does
        # not inherit the parent's RNG state). Env FLOW4D_SEED unset =
        # official unseeded behavior.
        _f4d_seed = os.environ.get("FLOW4D_SEED")
        if _f4d_seed is not None:
            _f4d_seed = int(_f4d_seed)
            random.seed(_f4d_seed)
            np.random.seed(_f4d_seed)
            torch.manual_seed(_f4d_seed)
            torch.cuda.manual_seed_all(_f4d_seed)
            Log(f"FLOW4D_SEED={_f4d_seed} (backend process seeded)", tag="Backend")
        while True:
            if self.backend_queue.empty():
                if self.pause:
                    time.sleep(0.01)
                    continue
                if len(self.current_window) == 0:
                    time.sleep(0.01)
                    continue

                if self.single_thread:
                    time.sleep(0.01)
                    continue
                # ASYNC_TRACK: suppress idle mapping to avoid GPU contention
                if int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                    time.sleep(0.05)
                    continue
                if not self._graceful_stop:
                    self._map_graceful(self.current_window)
                    if self.last_sent >= 10 and not self._graceful_stop:
                        self._map_graceful(self.current_window, prune=True, iters=10)
                        self.push_to_frontend()
            else: # get info from frondend
                data = self.backend_queue.get()
                if data[0] == "stop":
                    break
                elif data[0] == "pause":
                    self.pause = True
                    torch.cuda.empty_cache()  # grand: free card for frontend eval phase
                elif data[0] == "unpause":
                    self.pause = False
                elif data[0] == "sync_backend_final":
                    self.push_to_frontend_final()
                elif data[0] == "micro_map":
                    # Plan B: time-slice micro-mapping (2-3 pure optim iters, no densify)
                    _micro_iters = int(os.environ.get("FLOW4D_MICRO_MAP", "2"))
                    try:
                        self._micro_map(iters=_micro_iters)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        Log("micro_map OOM skipped, cache cleared")
                    # fire-and-forget: no push_to_frontend (avoids cross-process clone overhead)
                elif data[0] == "color_refinement":
                    self.color_refinement(dynamic_network=self.dynamic_model)
                    self.push_to_frontend_final()
                elif data[0] == "init":
                    cur_frame_idx = data[1]
                    viewpoint = data[2]
                    depth_map = data[3]
                    Log("Resetting the system",tag="Backend")
                    self.reset()

                    self.gaussians.kf_list.append(viewpoint.uid)

                    self.viewpoints[cur_frame_idx] = viewpoint
                    self.add_next_kf(
                        cur_frame_idx, viewpoint, depth_map=depth_map, init=True
                    )
                    self.initialize_map(cur_frame_idx, viewpoint)
                    if self.dynamic_model == 'mlp' and self.dystart==0:
                        self.initialize_network(cur_frame_idx, viewpoint)
                    # grand adaptation: release reserved-but-free blocks from
                    # initialize_map (1050 iters) so frontend tracking at frame 1
                    # does not OOM on the shared 8GB card (spring_0032).
                    torch.cuda.empty_cache()
                    self.push_to_frontend("init")

                elif data[0] == "keyframe":
                    cur_frame_idx = data[1]
                    viewpoint = data[2]
                    current_window = data[3]
                    depth_map = data[4]
                    add_new_gaussian = data[5]
                    dynamic_render = data[6]

                    self.viewpoints[cur_frame_idx] = viewpoint
                    # Phase C v3: cache ORB features for EVERY kf, optimize every N
                    if os.environ.get("FLOW4D_POSE_GRAPH", "0") == "1":
                        try:
                            self._pg_cache_features(cur_frame_idx)
                        except Exception:
                            pass
                    if not hasattr(self, '_pg_count'):
                        self._pg_count = 0
                    self._pg_count += 1
                    _pg_interval = int(os.environ.get("FLOW4D_PG_INTERVAL", "10"))
                    if self._pg_count % _pg_interval == 0 and self._pg_count >= 10:
                        try:
                            self._pose_graph_correction(cur_frame_idx)
                        except Exception as _pg_e:
                            Log(f"PoseGraph exc: {_pg_e}")
                    # ASYNC_TRACK: ensure viewpoint images on CUDA (mp.Queue may deliver CPU)
                    if int(os.environ.get("FLOW4D_ASYNC_TRACK", "0")):
                        if hasattr(viewpoint, 'original_image') and viewpoint.original_image is not None and not viewpoint.original_image.is_cuda:
                            viewpoint.original_image = viewpoint.original_image.cuda()
                    self.current_window = current_window
                    flow_back = None
                    closest_keyframe = self.find_closest_keyframe(viewpoint.uid)


                    
                    for cam_idx in range(len(current_window)):
                        if self.viewpoints[current_window[cam_idx]].uid not in self.gaussians.kf_list:
                            self.gaussians.kf_list.append(self.viewpoints[current_window[cam_idx]].uid)
                            self.gaussians.kf_list.sort()
                        

                    if self.dynamic_model == 'offset':

                        flow, flow_back = viewpoint.generate_flow(viewpoint.original_image.cuda(), self.viewpoints[closest_keyframe].original_image.cuda(), 
                                                                      ds=self.flow_ds, return_full=True)
                        
                        if (not self.flow_offset) or (closest_keyframe is None) or (self.dystart >= cur_frame_idx) or (self.gaussians.dygs.sum()==0):
                            self.gaussians.update_delta_xyz(cur_frame_idx, self.viewpoints[closest_keyframe].uid)
                        else:
                            
                            
                            self.apply_flow_offset(flow, viewpoint, self.viewpoints[closest_keyframe])

                            dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid)-1)
                            d_rot, d_scale, d_opac, d_color = 0, 0, None, None

                            render_pkg_dygs = render(
                                viewpoint, 
                                self.gaussians, 
                                self.pipeline_params, 
                                torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"), 
                                dynamic=False, 
                                dx=dxyz, 
                                ds=d_scale, 
                                dr=d_rot, 
                                do=d_opac, 
                                dc=d_color,
                                mask=(self.gaussians.dygs==True),
                                render_mask=True,
                            )

                            render_alpha = render_pkg_dygs["render"][0, :, :].detach().cpu().numpy()
                            depth_map[render_alpha>0.5] = 0.0

                            if self.save_results:
                                dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid)-1)
                                d_rot, d_scale, d_opac, d_color = 0, 0, None, None


                                
                                render_pkg = render(
                                    viewpoint, 
                                    self.gaussians, 
                                    self.pipeline_params, 
                                    self.background, 
                                    dynamic=False, 
                                    dx=dxyz, 
                                    ds=d_scale, 
                                    dr=d_rot, 
                                    do=d_opac, 
                                    dc=d_color,
                                    uid=self.viewpoints[closest_keyframe].uid,
                                )
                                image = render_pkg["render"]  # torch.Size([3, H, W]), assumed in [0, 1]

                                # Setup output directory
                                output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
                                os.makedirs(output_dir, exist_ok=True)
                                #---------- Save RGB ----------
                                image_start_np = image.detach().cpu().permute(1, 2, 0).numpy()
                                image_start_np = image_start_np.clip(0.0, 1.0)
                                # Scale to [0, 255] and convert to uint8
                                image_start_np = (image_start_np * 255.0).astype("uint8")

                                dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                                d_rot, d_scale, d_opac, d_color = 0, 0, None, None

                                
                                render_pkg = render(
                                    viewpoint, 
                                    self.gaussians, 
                                    self.pipeline_params, 
                                    self.background, 
                                    dynamic=False, 
                                    dx=dxyz, 
                                    ds=d_scale, 
                                    dr=d_rot, 
                                    do=d_opac, 
                                    dc=d_color,
                                    uid=self.viewpoints[closest_keyframe].uid,
                                )
                                image = render_pkg["render"]  # torch.Size([3, H, W]), assumed in [0, 1]

                                # Setup output directory
                                output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
                                os.makedirs(output_dir, exist_ok=True)
                                
                                #---------- Save RGB ----------
                                image_after_np = image.detach().cpu().permute(1, 2, 0).numpy()
                                image_after_np = image_after_np.clip(0.0, 1.0)
                                # Scale to [0, 255] and convert to uint8
                                image_after_np = (image_after_np * 255.0).astype("uint8")

                                # ---------- Save Depth ----------
                                
                                fig, axes = plt.subplots(1, 2, figsize=(20, 6))

                                axes[0].imshow(image_start_np)
                                axes[0].set_title("Rendered RGB Start")
                                axes[0].axis("off")

                                axes[1].imshow(image_after_np)
                                axes[1].set_title("Rendered RGB After")
                                axes[1].axis("off")

                                plt.tight_layout()
                                plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_flow_offset.png'), dpi=150)
                                plt.close()

                            
                    if add_new_gaussian:
                        self.add_next_kf(cur_frame_idx, viewpoint, depth_map=depth_map, flow_back=flow_back, closest_frame=self.viewpoints[closest_keyframe])
                    
                    if self.dystart==cur_frame_idx:
                        self.initialize_map(cur_frame_idx, viewpoint)
                        if self.dynamic_model == 'mlp':
                            self.initialize_network(cur_frame_idx, viewpoint)
                    
                    opt_params = []
                    frames_to_optimize = self.config["Training"]["pose_window"]
                    iter_per_kf = self.mapping_itr_num if self.single_thread else 10
                    if not os.environ.get("FLOW4D_MAP_ITERS", ""):
                        iter_per_kf = 70
                    #print(iter_per_kf)
                    if not self.initialized:
                        if (
                            len(self.current_window)
                            == self.config["Training"]["window_size"]
                        ):
                            frames_to_optimize = (
                                self.config["Training"]["window_size"] - 1
                            )
                            iter_per_kf = 50 if self.live_mode else 300
                            Log("Performing initial BA for initialization", tag="Backend")
                        else:
                            iter_per_kf = self.mapping_itr_num
                    for cam_idx in range(len(self.current_window)):
                        if self.current_window[cam_idx] == 0:
                            continue
                        viewpoint = self.viewpoints[current_window[cam_idx]]
                        ratio = 1.0
                        # GT-Pose lock: under FLOW4D_GT_POSE=1, do NOT optimize
                        # keyframe R/T (prevents 2.7° BA rotation sawtooth).
                        _gt_lock = int(os.environ.get("FLOW4D_GT_POSE", "0")) >= 1

                        if cam_idx < frames_to_optimize and not _gt_lock:
                            opt_params.append(
                                {
                                    "params": [viewpoint.cam_rot_delta],
                                    "lr": self.config["Training"]["lr"]["cam_rot_delta"]
                                    * 0.5 * ratio,
                                    "name": "rot_{}".format(viewpoint.uid),
                                }
                            )
                            opt_params.append(
                                {
                                    "params": [viewpoint.cam_trans_delta],
                                    "lr": self.config["Training"]["lr"][
                                        "cam_trans_delta"
                                    ]
                                    * 0.5 * ratio,
                                    "name": "trans_{}".format(viewpoint.uid),
                                }
                            )
                        opt_params.append(
                            {
                                "params": [viewpoint.exposure_a],
                                "lr": 0.01 * ratio, # * (1+('mask_loss' in self.config['Training'])),
                                "name": "exposure_a_{}".format(viewpoint.uid),
                            }
                        )
                        opt_params.append(
                            {
                                "params": [viewpoint.exposure_b],
                                "lr": 0.01 * ratio, # * (1+('mask_loss' in self.config['Training'])),
                                "name": "exposure_b_{}".format(viewpoint.uid),
                            }
                        )
                    self.keyframe_optimizers = torch.optim.Adam(opt_params)

                    target_mult = 1.0 / ratio

                    def lr_lambda(step: int) -> float:
                        # step: 0..sched_T
                        s = step / float(max(1, self.iters))
                        return (1.0 - s) + s * target_mult  # linear interpolation

                    self.keyframe_scheduler = torch.optim.lr_scheduler.LambdaLR(
                        self.keyframe_optimizers,
                        lr_lambda=lr_lambda,
                    )

                    if self.dystart > cur_frame_idx:  #
                        # print('self.gaussians._delta_xyz:', self.gaussians._delta_xyz)
                        self.map_static(self.current_window, iters=int(20))  #
                        self.map_static(self.current_window, prune=True)  #
                    elif add_new_gaussian:
                        # innovation-5 dual-clock info-gain trigger ROLLED BACK
                        # (av2 dPSNR -1.18 dB); full iters restored.
                        start = time.time()
                        self._map_graceful(self.current_window, iters=iter_per_kf, dynamic_network=self.dynamic_model)
                        mapping_time = time.time() - start
                        print("Mapping Time:", mapping_time)
                        # grand adaptation: release reserved-but-free blocks for
                        # the frontend on the shared 8GB card (hygiene only).
                        torch.cuda.empty_cache()
                        self.mapping_time.append(mapping_time)
                        self._freeze_converged_static()
                        if not self._graceful_stop:
                            # Plan B: skip redundant prune=True render for RGB-D
                            # (monocular=False does no pruning, only wastes a full fwd+bwd)
                            _skip_prune = (not self.monocular) and int(os.environ.get("FLOW4D_MICRO_MAP", "0")) > 0
                            if not _skip_prune:
                                start = time.time()
                                self._map_graceful(self.current_window, prune=True, dynamic_network=self.dynamic_model)
                        # Plan B: per-KF densify_and_prune (low MAP_ITERS never hits global周期)
                        _kf_densify_n = int(os.environ.get("FLOW4D_KF_DENSIFY", "0"))
                        _kf_prune_n = int(os.environ.get("FLOW4D_KF_PRUNE_ONLY", "0"))
                        _did_change_count = False
                        if _kf_densify_n > 0 or _kf_prune_n > 0:
                            if not hasattr(self, '_kf_densify_count'):
                                self._kf_densify_count = 0
                            self._kf_densify_count += 1
                            _kfc = self._kf_densify_count
                            if _kf_densify_n > 0 and _kfc % _kf_densify_n == 0:
                                # full densify_and_prune every N kfs
                                self.gaussians.densify_and_prune(
                                    self.opt_params.densify_grad_threshold,
                                    self.gaussian_th,
                                    self.gaussian_extent,
                                    self.size_threshold,
                                )
                                _n_new = self.gaussians.get_xyz.shape[0]
                                for _wk in list(self.occ_aware_visibility.keys()):
                                    _old_v = self.occ_aware_visibility[_wk]
                                    if _old_v.shape[0] > _n_new:
                                        self.occ_aware_visibility[_wk] = _old_v[:_n_new]
                                    elif _old_v.shape[0] < _n_new:
                                        _pad = torch.zeros(_n_new - _old_v.shape[0], dtype=torch.bool, device=_old_v.device)
                                        self.occ_aware_visibility[_wk] = torch.cat([_old_v, _pad])
                                _did_change_count = True
                                Log(f"KF-densify #{_kfc}: {_n_new} gaussians")
                            elif _kf_prune_n > 0 and _kfc % _kf_prune_n == 0:
                                # prune-only: remove low-opacity old points (no clone/split)
                                _opac = self.gaussians.get_opacity.squeeze()
                                _prune_mask = (_opac < 0.4)
                                # protect current-kf newborn points
                                _old_mask = (self.gaussians.unique_kfIDs.to(_prune_mask.device) < cur_frame_idx)
                                _prune_mask = _prune_mask & _old_mask
                                _n_pruned = int(_prune_mask.sum())
                                if _n_pruned > 0:
                                    self.gaussians.prune_points(_prune_mask)
                                    # precise visibility indexing: remove pruned positions
                                    for _wk in list(self.occ_aware_visibility.keys()):
                                        _old_v = self.occ_aware_visibility[_wk]
                                        if _old_v.shape[0] == _prune_mask.shape[0]:
                                            self.occ_aware_visibility[_wk] = _old_v[~_prune_mask]
                                    _did_change_count = True
                                    Log(f"KF-prune #{_kfc}: removed {_n_pruned}, now {self.gaussians.get_xyz.shape[0]} gaussians")
                    torch.cuda.empty_cache()
                    if not self._graceful_stop:
                        # A2: sync on count change, ack otherwise
                        _sync_every = int(os.environ.get("FLOW4D_SYNC_EVERY", "5"))
                        if _sync_every > 0 and not _did_change_count:
                            # lightweight ack: no gaussian clone
                            _kf_poses = [(kf_idx, self.viewpoints[kf_idx].R.clone(), self.viewpoints[kf_idx].T.clone()) for kf_idx in self.current_window]
                            self.frontend_queue.put(["keyframe_ack", self.occ_aware_visibility, _kf_poses])
                        else:
                            self.push_to_frontend("keyframe")
                else:
                    raise Exception("Unprocessed data", data)
        while not self.backend_queue.empty():
            self.backend_queue.get()
        while not self.frontend_queue.empty():
            self.frontend_queue.get()
        return

    def map_static(self, current_window, prune=False, iters=1, dynamic_network=False, dynamic_render=False, rm_initdy=True):
        if len(current_window) == 0:
            return
        # grand GT-Pose protocol: same cap-bound iteration override as map().
        iters = int(os.environ.get("GT_MAP_ITERS", iters))

        viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in current_window]
        random_viewpoint_stack = []
        frames_to_optimize = self.config["Training"]["pose_window"]

        current_window_set = set(current_window)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx in current_window_set:
                continue
            random_viewpoint_stack.append(viewpoint)
        # same env-gated wall cap as map() (static-stage keyframes)
        _cap_ms = float(os.environ["HARD_CAP_MS"]) if os.environ.get("HARD_CAP_MS") else None
        _cap_t0 = time.time()
        for i in range(iters):
            if _cap_ms is not None and (time.time() - _cap_t0) * 1000.0 > _cap_ms:
                break
            self.iteration_count += 1
            self.last_sent += 1
            scaling = 0
            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            keyframes_opt = []

            for cam_idx in range(len(current_window)):
                viewpoint = viewpoint_stack[cam_idx]
                keyframes_opt.append(viewpoint)
                dxyz = 0
                d_rot, d_scale, d_opac, d_color = None, 0, None, None

                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz,
                    ds=d_scale, dr=d_rot, do=d_opac, dc=d_color
                )

                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )
                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None

                
                loss_mapping += get_loss_mapping(
                    self.config, image, depth, viewpoint, opacity,
                    rm_dynamic=True, #mask=mask
                )

                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)
                n_touched_acm.append(n_touched)
                
            for cam_idx in torch.randperm(len(random_viewpoint_stack))[:2]:
                viewpoint = random_viewpoint_stack[cam_idx]

                dxyz = 0
                d_rot, d_scale, d_opac, d_color = None, 0, None, None

                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz,
                    ds=d_scale, dr=d_rot, do=d_opac, dc=d_color
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )
                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None
    
                loss_mapping += get_loss_mapping(
                    self.config, image, depth, viewpoint, opacity,
                    rm_dynamic=True, #mask=mask
                )

                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += float(os.environ.get("FLOW4D_ISO_W", "10")) * isotropic_loss.mean()

            loss_mapping.backward()
            _sanitize_nan_grads(self.gaussians, viewspace_point_tensor_acm)
            gaussian_split = False
            ## Deinsifying / Pruning Gaussians
            with torch.no_grad():
                self.occ_aware_visibility = {}
                # grand numerical-hygiene guard: n_touched_acm is appended once
                # per selected viewpoint (len == len(self.viewpoint_stack)/
                # viewpoint_stack), which can be shorter than current_window when
                # keyframe_selection_overlap returns few frames (spring_0030:
                # IndexError here at frame ~17). Mirror the author's own
                # densification loop that bounds by the acm list length.
                # Identical when the invariant holds; only prevents the crash.
                for idx in range(min(len(current_window), len(n_touched_acm))):
                    kf_idx = current_window[idx]
                    n_touched = n_touched_acm[idx]
                    self.occ_aware_visibility[kf_idx] = (n_touched > 0).bool()  # grand: bool, result-identical

                # # compute the visibility of the gaussians
                # # Only prune on the last iteration and when we have full window
                if prune:
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 3
                        self.gaussians.n_obs.fill_(0)
                        for window_idx, visibility in self.occ_aware_visibility.items():
                            self.gaussians.n_obs += visibility.cpu()
                        to_prune = None
                        if prune_mode == "odometry":
                            to_prune = self.gaussians.n_obs < 3
                            # make sure we don't split the gaussians, break here.
                        if prune_mode == "slam":
                            # only prune keyframes which are relatively new
                            sorted_window = sorted(current_window, reverse=True)
                            mask = self.gaussians.unique_kfIDs >= sorted_window[2]  # ֻprune
                            if not self.initialized:
                                mask = self.gaussians.unique_kfIDs >= 0
                            to_prune = torch.logical_and(
                                self.gaussians.n_obs <= prune_coviz, mask  # prune
                            )
                        if to_prune is not None and self.monocular:
                            self.gaussians.prune_points(to_prune.cuda())
                            for idx in range(min(len(current_window), len(n_touched_acm))):
                                current_idx = current_window[idx]
                                self.occ_aware_visibility[current_idx] = (
                                    self.occ_aware_visibility[current_idx][~to_prune]
                                )
                        if not self.initialized:
                            self.initialized = True
                            Log("Initialized 4DGS-SLAM", tag="Backend")
                        # # make sure we don't split the gaussians, break here.

                    vis_render_process(self.gaussians, self.pipeline_params, self.background,
                                       self.viewpoints[current_window[0]],
                                       self.viewpoints[current_window[0]].uid, self.save_dir, out_dir="map", mask=None,
                                       dynamic=(dynamic_network and self.gaussians.deform_init))

                    return False

                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx], visibility_filter_acm[idx]
                    )

                update_gaussian = (
                        self.iteration_count % self.gaussian_update_every
                        == self.gaussian_update_offset
                )

                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    gaussian_split = True
                    # dygs = self.gaussians.get_dygs_xyz.detach()
                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                        not update_gaussian
                ):
                    Log("Resetting the opacity of non-visible Gaussians", tag="Backend")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)
                    gaussian_split = True

                if True:
                    self.gaussians.optimizer.step()
                    self.gaussians._scaling.data.clamp_(-10.0, 3.0)  # grand: log-scale sanity clamp
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
                    self.gaussians.update_learning_rate(self.iteration_count)
                else:
                    self.gaussians.optimizer.zero_grad(set_to_none=True)

                if True:  # not (dynamic_network or dynamic_render):
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                    for cam_idx in range(min(frames_to_optimize, len(current_window))):
                        viewpoint = viewpoint_stack[cam_idx]
                        if viewpoint.uid == 0:
                            continue
                        update_pose(viewpoint)
                else:
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
        return gaussian_split