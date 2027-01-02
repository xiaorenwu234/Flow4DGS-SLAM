import os
import sys, io, re
import time
from argparse import ArgumentParser
from datetime import datetime
import numpy as np

import torch
import torch.multiprocessing as mp
torch.multiprocessing.set_sharing_strategy('file_system')
import yaml
from munch import munchify

import wandb
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.system_utils import mkdir_p
from gui import gui_utils, slam_gui
from utils.config_utils import load_config
from utils.dataset import load_dataset
from utils.eval_utils import eval_ate, eval_rendering, save_gaussians
from utils.logging_utils import Log
from utils.multiprocessing_utils import to_cuda_obj, clone_obj_cpu
from utils.multiprocessing_utils import FakeQueue
from utils.slam_backend import BackEnd
from utils.slam_frontend import FrontEnd
from arguments import ModelHiddenParams
from argparse import ArgumentParser, Namespace

from ultralytics import YOLO
from contextlib import redirect_stdout, redirect_stderr


class _Pad32YOLO:
    """grand adaptation: ultralytics LoadTensor requires H,W divisible by 32,
    which 1080p Spring (1080) violates. Zero-pad the input up to a multiple
    of 32 and crop returned masks back; a strict no-op for 480p official
    sequences, so official behavior is unchanged there. Only masks.data is
    consumed by the repo.
    FLOW4D_YOLO_MAXSIDE (unset = official full-res): yolov9e-seg OOMs on 8GB
    at 1080p; cap the long side (rounded to /32) and nearest-resize masks
    back, the standard ultralytics imgsz practice. Weights/classes untouched."""

    def __init__(self, model):
        self.model = model

    def predict(self, source, **kw):
        h, w = source.shape[-2:]
        ms = int(os.environ.get("FLOW4D_YOLO_MAXSIDE", "0"))
        if ms and max(h, w) > ms:
            s = ms / float(max(h, w))
            nh, nw = max(32, int(round(h * s / 32)) * 32), max(32, int(round(w * s / 32)) * 32)
            source = torch.nn.functional.interpolate(source, size=(nh, nw), mode="bilinear", align_corners=False)
        ph, pw = (-source.shape[-2]) % 32, (-source.shape[-1]) % 32
        if ph or pw:
            source = torch.nn.functional.pad(source, (0, pw, 0, ph))
        results = self.model.predict(source=source, **kw)
        for r in results:
            if r.masks is not None:
                if ph or pw:
                    r.masks.data = r.masks.data[:, :source.shape[-2] - ph, :source.shape[-1] - pw]
                if r.masks.data.shape[-2:] != (h, w):
                    r.masks.data = torch.nn.functional.interpolate(
                        r.masks.data[None], size=(h, w), mode="nearest")[0]
        return results


def merge_hparams(args, config):
    params = ["ModelHiddenParams"]
    for param in params:
        if param in config.keys():
            for key, value in config[param].items():
                if hasattr(args, key):
                    setattr(args, key, value)
    return args


class Tee(io.TextIOBase):
    def __init__(self, terminal_stream, file_stream):
        self.term = terminal_stream
        self.file = file_stream
        # pretty broad ANSI matcher (CSI ...)
        self._ansi = re.compile(r'\x1B\[[0-9;?]*[ -/]*[@-~]')

    def write(self, data):
        # print to terminal as-is (keep colors)
        self.term.write(data); self.term.flush()
        # write to file with colors stripped and \r -> \n for progress bars
        clean = self._ansi.sub('', data).replace('\r', '\n')
        self.file.write(clean); self.file.flush()
        return len(data)

    def flush(self):
        self.term.flush(); self.file.flush()

    def isatty(self):
        # make libs think this is a TTY so they keep coloring the terminal side
        return True


class SLAM:
    def __init__(self, config, save_dir=None, save_interval=None, load_path=None, iters=200, rigid_loss=4.0):
        #self.yolo_model = YOLO("yolov8s.pt")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        if config["model_params"]["dynamic_model"] == 'offset':
            config['Training']['dystart'] = 0

        self.config = config
        self.save_dir = save_dir

        # with open(os.path.join(self.save_dir, 'outputs.txt'), "w") as f, redirect_stdout(f), redirect_stderr(f):
        with open(os.path.join(self.save_dir, 'outputs.txt'), "w", buffering=1) as f:  # "a" to append; use "w" to overwrite
            tee = Tee(sys.stdout, f)
            # send BOTH stdout and stderr through tee
            with redirect_stdout(tee), redirect_stderr(tee):
        
                model_params = munchify(config["model_params"])
                opt_params = munchify(config["opt_params"])
                pipeline_params = munchify(config["pipeline_params"])
                self.model_params, self.opt_params, self.pipeline_params = (
                    model_params,
                    opt_params,
                    pipeline_params,
                )

                # self.live_mode = self.config["Dataset"]["type"] == "realsense"
                self.monocular = self.config["Dataset"]["sensor_type"] == "monocular"
                self.use_spherical_harmonics = self.config["Training"]["spherical_harmonics"]
                self.use_gui = self.config["Results"]["use_gui"]
                self.interp_type = self.config['model_params'].get('interp_type', 'linear')
                self.eval_rendering = self.config["Results"]["eval_rendering"]

                model_params.sh_degree = 3 if self.use_spherical_harmonics else 0
                
                parser = ArgumentParser(description="Training script parameters")
                hp = ModelHiddenParams(parser)
                
                hp = merge_hparams(hp, self.config)

                self.dataset = load_dataset(
                    model_params, model_params.source_path, config=config
                )

                # self.dataset.num_imgs = 6
                
                self.gaussians = GaussianModel(model_params.sh_degree, config=self.config, args=hp, init_deform=config["model_params"]["dynamic_model"],
                                            nframes=len(self.dataset))
                self.gaussians.init_lr(6.0)
                
                #load the YOLO model (SEG_EM=1: first-frame only, then auto-delete)
                if config['yolo']:
                    self.dataset.yolo_model = _Pad32YOLO(YOLO('pretrained/yolov9e-seg.pt'))
                    self.dataset._yolo_first_only = int(os.environ.get("FLOW4D_SEG_EM", "0")) >= 1
                print("dataset length: ", len(self.dataset))
                
                if "bound" in self.config["Dataset"].keys():
                    xyz_max = self.config["Dataset"]["bound"][1]
                    xyz_min = self.config["Dataset"]["bound"][0]
                else:
                    xyz_max = [8, 8, 8] 
                    xyz_min = [-8, -8, -8]
                
                    
                bg_color = [1, 1, 1]
                self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

                _thread_backend = int(os.environ.get("FLOW4D_THREAD_BACKEND", "0")) >= 1
                if _thread_backend:
                    import queue as _queue
                    import threading as _threading
                    frontend_queue = _queue.Queue()
                    backend_queue = _queue.Queue()
                else:
                    frontend_queue = mp.Queue()
                    backend_queue = mp.Queue()

                q_main2vis = mp.Queue() if self.use_gui else FakeQueue()
                q_vis2main = mp.Queue() if self.use_gui else FakeQueue()

                self.config["Results"]["save_dir"] = save_dir
                self.config["Training"]["monocular"] = self.monocular

                self.frontend = FrontEnd(self.config)
                self.backend = BackEnd(self.config)

                if load_path is not None:
                    ply_path = os.path.join(load_path, "point_cloud", "final", "point_cloud.ply")
                    self.gaussians.load_ply(ply_path)
                    self.gaussians.init_deform = 'offset'
                    offsets_path = os.path.join(load_path, "offsets", "iteration_81500", "offsets.pth")
                    self.gaussians.load_offsets(offsets_path)
                    self.frontend.kf_indices = self.gaussians.kf_list
                    self.frontend.cameras = torch.load(os.path.join(load_path, 'frontend_cameras.pth'))
                    self.backend.gaussians = self.gaussians

                self.gaussians.training_setup(opt_params)
                if config["model_params"]["dynamic_model"] == 'mlp':
                    self.gaussians.deform.train_setting(hp)
                    self.gaussians.time_interval = 1/len(self.dataset)

                self.frontend.dataset = self.dataset
                self.frontend.background = self.background
                self.frontend.pipeline_params = self.pipeline_params
                self.frontend.frontend_queue = frontend_queue
                self.frontend.backend_queue = backend_queue
                self.frontend.q_main2vis = q_main2vis
                self.frontend.q_vis2main = q_vis2main
                self.frontend.dystart = config["Training"]["dystart"] if "dystart" in config["Training"].keys() else 0
                self.frontend.set_hyperparams()
                
                self.backend.dataset = self.dataset
                if load_path is None:
                    self.backend.gaussians = self.gaussians
                self.backend.background = self.background
                self.backend.cameras_extent = 6.0
                self.backend.pipeline_params = self.pipeline_params
                self.backend.opt_params = self.opt_params
                self.backend.frontend_queue = frontend_queue
                self.backend.backend_queue = backend_queue
                self.backend.sc_params = hp
                self.backend.dystart = self.frontend.dystart
                self.backend.iters = iters
                self.backend.set_hyperparams()
                self.backend.rigid_loss = rigid_loss


                

                self.params_gui = gui_utils.ParamsGUI(
                    pipe=self.pipeline_params,
                    background=self.background,
                    gaussians=self.gaussians,
                    q_main2vis=q_main2vis,
                    q_vis2main=q_vis2main,
                )

                if _thread_backend:
                    backend_process = _threading.Thread(target=self.backend.run, daemon=True)
                else:
                    backend_process = mp.Process(target=self.backend.run)
                if self.use_gui:
                    gui_process = mp.Process(target=slam_gui.run, args=(self.params_gui,))
                    gui_process.start()
                    time.sleep(5)

                backend_process.start()

                if load_path is None:
                    self.frontend.run()

                backend_queue.put(["sync_backend_final"])
                while True:
                    if frontend_queue.empty():
                        # 12-17 deadlock guard (same class as the second spin
                        # below): backend may die (CUDA-IMA abort after a numel
                        # overflow truncation) before ever answering this first
                        # sync -- without the liveness check the spin hangs
                        # forever (balloon2 b9999). Finalize with the last
                        # synced frontend state; disclosed via BACKEND_DEAD.
                        if not backend_process.is_alive():
                            Log("BACKEND_DEAD before sync_backend_final -> "
                                "finalizing with last synced state", tag="Eval")
                            mapping_time = None
                            break
                        time.sleep(0.01)
                        continue
                    data = frontend_queue.get()
                    if data[0] == "sync_backend_final" and frontend_queue.empty():
                        mapping_time = data[-1]
                        # A2: restore final backend model (frontend may have skipped last syncs)
                        if len(data) > 1 and data[1] is not None:
                            self.frontend.gaussians = data[1]
                        break

                backend_queue.put(["pause"])

                end.record()
                torch.cuda.synchronize()
                # empty the frontend queue
                N_frames = len(self.frontend.cameras)
                FPS = N_frames / (start.elapsed_time(end) * 0.001)
                Log("Total time", start.elapsed_time(end) * 0.001, tag="Eval")
                Log("Total FPS", N_frames / (start.elapsed_time(end) * 0.001), tag="Eval")
                Log("Mean Mapping Time:", mapping_time, tag="Eval")
                # grand adaptation: phase-boundary allocator hygiene (outside
                # the Total time window); two processes share one 8GB card.
                torch.cuda.empty_cache()

                # grand adaptation: bulk Camera tensors (GT image/depth/flow/
                # masks, numel>=65536) go to CPU for BOTH eval passes and the
                # refinement; restored after the backend join. Small pose /
                # intrinsic tensors stay on GPU (render() consumes only those;
                # eval_rendering reads GT from dataset[idx] on disk).
                _big_offloaded = {}
                if self.eval_rendering:
                    kf_indices = self.frontend.kf_indices
                    if load_path is None:
                        self.gaussians = self.frontend.gaussians
                    # Spring 1080p otherwise OOMs in the before_opt SSIM
                    # (frontend bulk + backend gaussians > 8GB; smoke 12-11).
                    # Result-identical: nothing in eval reads the bulk tensors.
                    for _uid, _cam in self.frontend.cameras.items():
                        _keys = [
                            k for k, v in vars(_cam).items()
                            if isinstance(v, torch.Tensor) and v.is_cuda
                            and v.numel() >= 65536
                        ]
                        for k in _keys:
                            setattr(_cam, k, getattr(_cam, k).cpu())
                        if _keys:
                            _big_offloaded[_uid] = _keys
                    for _cam in self.frontend.cameras.values():
                        _cam.model = None
                    import utils.camera_utils as _cu0
                    _cu0._RAFT_SINGLETON = None
                    torch.cuda.empty_cache()
                    ATE = eval_ate(
                        self.frontend.cameras,
                        self.frontend.kf_indices,
                        self.save_dir,
                        0,
                        final=True,
                        monocular=self.monocular,
                        )

                    rendering_result = eval_rendering(
                        self.frontend.cameras,
                        self.gaussians,
                        self.dataset,
                        self.save_dir,
                        self.pipeline_params,
                        self.background,
                        kf_indices=kf_indices,
                        iteration="before_opt",
                        save_interval=save_interval,
                        interp_type=self.interp_type,
                    )
                    columns = ["tag", "psnr", "ssim", "lpips", "RMSE ATE", "FPS"]
                    metrics_table = wandb.Table(columns=columns)
                    metrics_table.add_data(
                        "Before",
                        rendering_result["mean_psnr"],
                        rendering_result["mean_ssim"],
                        rendering_result["mean_lpips"],
                        ATE,
                        FPS,
                    )
                    
                    if load_path is None:
                        save_gaussians(self.gaussians, self.save_dir, "final_before_opt", final=False)
                    
                        #save deform before
                        if config["model_params"]["dynamic_model"] == 'mlp':
                            self.gaussians.deform.save_weights(self.save_dir, 80000)
                        elif config["model_params"]["dynamic_model"] == 'offset':
                            self.gaussians.save_offsets(self.save_dir, 80000)
                        
                    
                    # re-used the frontend queue to retrive the gaussians from the backend.
                    while not frontend_queue.empty():
                        frontend_queue.get()
                    
                    torch.cuda.empty_cache()  # grand: free card for backend refinement
                    # grand: drop frontend-side GPU assets unused during refinement
                    # (gaussians restored from the backend push below; eval_rendering
                    # uses self.dataset, not the frontend's private dataset/YOLO;
                    # no flow generation in eval). Result-identical hygiene.
                    # 12-17: if the backend dies before the final push (seen on
                    # moving_box b9999: IMA abort mid-online -> both spins hit
                    # BACKEND_DEAD), nobody pushes them back -- so snapshot the
                    # pre-refinement model to HOST first (clone_obj_cpu, proven
                    # on crowd b200; tens of MB, GPU stays freed) and restore it
                    # in the DEAD branch. Healthy path: snapshot unused, GC'd.
                    _deadfb = None
                    if hasattr(self, "gaussians"):
                        try:
                            _deadfb = clone_obj_cpu(self.gaussians)
                        except Exception:
                            _deadfb = None
                        del self.gaussians
                    if hasattr(self.frontend, "gaussians"):
                        del self.frontend.gaussians
                    if getattr(self.frontend.dataset, "yolo_model", None) is not None:
                        # set None, NOT del: dataset.__getitem__ reads the
                        # attribute directly and has an official None branch
                        self.frontend.dataset.yolo_model = None
                    import utils.camera_utils as _cu
                    for _cam in self.frontend.cameras.values():
                        _cam.model = None
                    _cu._RAFT_SINGLETON = None
                    # grand adaptation: CPU-offload the REMAINING (small) frontend
                    # Camera GPU tensors; the bulk ones are already on CPU above
                    # and stay there through the after_opt eval. Refinement runs
                    # in the backend; moving tensors to host and back is
                    # numerically identical -- the missing lever vs the verified
                    # structural OOM (GPU residency, not data, was the wall).
                    _offloaded = {}
                    for _uid, _cam in self.frontend.cameras.items():
                        _keys = [
                            k for k, v in vars(_cam).items()
                            if isinstance(v, torch.Tensor) and v.is_cuda
                        ]
                        for k in _keys:
                            setattr(_cam, k, getattr(_cam, k).cpu())
                        if _keys:
                            _offloaded[_uid] = _keys
                    torch.cuda.empty_cache()
                    backend_queue.put(["color_refinement"])
                    while True:
                        if frontend_queue.empty():
                            # 12-16 deadlock insurance: a dead backend (killed by
                            # CUDA IMA right after a structural map() failure) will
                            # never push sync_backend_final -- this spin then hangs
                            # forever and blocks the whole eval queue (person2
                            # b400, twice). Finalize with the last synced frontend
                            # state instead (no color refinement for this run;
                            # disclosed via the BACKEND_DEAD log marker).
                            if not backend_process.is_alive():
                                Log("BACKEND_DEAD before final push -> skipping "
                                    "refinement, finalizing with last synced state",
                                    tag="Eval")
                                # 12-17: the hygiene block above DELed both
                                # gaussian refs for refinement VRAM; without a
                                # backend push they would be gone and the
                                # after_opt eval would die with AttributeError
                                # (moving_box b9999). Restore the host
                                # snapshot = unrefined pre-push state.
                                if _deadfb is not None:
                                    self.gaussians = to_cuda_obj(_deadfb)
                                break
                            time.sleep(0.01)
                            continue
                        data = frontend_queue.get()
                        if data[0] == "sync_backend_final" and frontend_queue.empty():
                            gaussians = data[1]
                            # grand: restore device if the final push used the
                            # host-clone OOM fallback (bit-identical round-trip;
                            # no-op when the clone arrived on GPU).
                            self.gaussians = to_cuda_obj(gaussians)
                            mapping_time = data[-1]
                            break

                    torch.cuda.empty_cache()  # grand: free card for after_opt eval
                    # grand: restore frontend Camera tensors offloaded above
                    # before the after_opt eval consumes camera_center etc.
                    for _uid, _keys in _offloaded.items():
                        _cam = self.frontend.cameras[_uid]
                        for k in _keys:
                            setattr(_cam, k, getattr(_cam, k).cuda())
                    _offloaded = None
                    # Skip duplicate eval when REFINE_ITERS=0 (model unchanged)
                    _refine_iters = int(os.environ.get("FLOW4D_REFINE_ITERS", "1500"))
                    if _refine_iters > 0:
                        # grand: restore YOLO for after_opt eval -- dataset[idx]
                        # recomputes motion masks with it; leaving it None would
                        # silently change the eval masks vs before_opt. Reload is
                        # the same construction as init (result-identical); the
                        # refinement phase above ran with it released.
                        if config['yolo'] and getattr(self.dataset, "yolo_model", None) is None:
                            self.dataset.yolo_model = _Pad32YOLO(YOLO('pretrained/yolov9e-seg.pt'))
                        rendering_result = eval_rendering(
                            self.frontend.cameras,
                            self.gaussians,
                            self.dataset,
                            self.save_dir,
                            self.pipeline_params,
                            self.background,
                            kf_indices=kf_indices,
                            iteration="after_opt",
                            save_interval=save_interval,
                            interp_type=self.interp_type,
                        )
                    else:
                        Log("REFINE_ITERS=0: reusing before_opt eval (model unchanged)", tag="Eval")
                    metrics_table.add_data(
                        "After",
                        rendering_result["mean_psnr"],
                        rendering_result["mean_ssim"],
                        rendering_result["mean_lpips"],
                        ATE,
                        FPS,
                    )
                    wandb.log({"Metrics": metrics_table})

                    if load_path is None:
                        save_gaussians(self.gaussians, self.save_dir, "final_after_opt", final=True)
                        #save deform after
                        if config["model_params"]["dynamic_model"] == 'mlp':
                            self.gaussians.deform.save_weights(self.save_dir, 81500)
                        elif config["model_params"]["dynamic_model"] == 'offset':
                            self.gaussians.save_offsets(self.save_dir, 81500)

                backend_queue.put(["stop"])
                backend_process.join()
                Log("Backend stopped and joined the main thread")
                # grand: restore bulk Camera tensors now that the backend's GPU
                # residency is freed (nothing in the eval passes consumed them).
                for _uid, _keys in _big_offloaded.items():
                    _cam = self.frontend.cameras[_uid]
                    for k in _keys:
                        setattr(_cam, k, getattr(_cam, k).cuda())
                _big_offloaded = None
                if self.use_gui:
                    q_main2vis.put(gui_utils.GaussianPacket(finish=True))
                    gui_process.join()
                    Log("GUI Stopped and joined the main thread")

    def run(self):
        pass


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument("--config", type=str)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--dynamic", action="store_true", default=False)  # 4D dynamic
    parser.add_argument("--yolo", type=int, default=1)  # 4D dynamic
    parser.add_argument('--interval', type=int, default=50)
    parser.add_argument('--iters', type=int, default=50)
    parser.add_argument('--exp_name', type=str, default='')
    parser.add_argument('--inherit_from', type=str, default=None)
    parser.add_argument('--load_path', type=str, default=None)
    parser.add_argument('--rigid_loss', type=int, default=4.0)
    parser.add_argument("--save_results", type=int, default=1)

    args = parser.parse_args(sys.argv[1:])

    mp.set_start_method("spawn")

    # grand GT-Pose protocol: fix seeds in the main (frontend) process.
    # Env FLOW4D_SEED unset = official unseeded behavior. The backend spawn
    # child re-seeds at BackEnd.run() entry (spawn does not inherit RNG state),
    # and gaussian_model's local default_rng reads the same env.
    _f4d_seed = os.environ.get("FLOW4D_SEED")
    if _f4d_seed is not None:
        import random
        _f4d_seed = int(_f4d_seed)
        random.seed(_f4d_seed)
        np.random.seed(_f4d_seed)
        torch.manual_seed(_f4d_seed)
        torch.cuda.manual_seed_all(_f4d_seed)
        Log(f"FLOW4D_SEED={_f4d_seed} (main process seeded)")

    with open(args.config, "r") as yml:
        config = yaml.safe_load(yml)

    config = load_config(args.config, inherit_from=args.inherit_from)
    config['yolo'] = bool(args.yolo)
    save_dir = None

    if args.eval:
        Log("Running 4DGS-SLAM in Evaluation Mode")
        Log("Following config will be overriden")
        Log("\tsave_results=True")
        config["Results"]["save_results"] = args.save_results
        # No GUI supported in eval mode
        config["Results"]["use_gui"] = False 
        Log("\teval_rendering=True")
        config["Results"]["eval_rendering"] = True
        Log("\tuse_wandb=True")
        config["Results"]["use_wandb"] = False

        config["Results"]["save_results"] = bool(args.save_results)


    mkdir_p(config["Results"]["save_dir"])
    current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    path = config["Dataset"]["dataset_path"].split("/")
    save_dir = os.path.join(
        config["Results"]["save_dir"], path[-2], args.exp_name, path[-1]+ "_" +current_datetime
    )
    tmp = args.config
    tmp = tmp.split(".")[0]
    config["Results"]["save_dir"] = save_dir
    mkdir_p(save_dir)
    with open(os.path.join(save_dir, "config.yml"), "w") as file:
        documents = yaml.dump(config, file)
    Log("saving results in " + save_dir)
    run = wandb.init(
        project="4DGS-SLAM",
        name=f"{tmp}_{current_datetime}",
        config=config,
        mode=None if config["Results"]["use_wandb"] else "disabled",
    )
    wandb.define_metric("frame_idx")
    wandb.define_metric("ate*", step_metric="frame_idx")

    save_interval = args.interval
    slam = SLAM(config, 
                save_dir=save_dir, 
                save_interval=save_interval, 
                load_path=args.load_path, 
                iters=args.iters,
                rigid_loss=args.rigid_loss)
    
    slam.run()
    wandb.finish()

    # All done
    Log("Done.")
