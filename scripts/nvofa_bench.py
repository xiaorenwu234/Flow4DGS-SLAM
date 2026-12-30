"""NVOFA microbench on RTX 3070 Laptop: direction convention check +
real BONN balloon2 frame pairs, NVOFA (1x1 grid, HW cost) vs RAFT-20 bwd.
Run from Flow4DGS-SLAM dir with the flow4d env python. RAFT is the reference
proxy (no GT flow); disagreement reported overall and on weak-texture pixels.
"""
import os
import sys
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/home/xht/ofa-video/scripts/nvofa_ext")
sys.path.insert(0, "/home/xht/ofa-video/Flow4DGS-SLAM")
import nvofa_ext  # noqa: E402
from utils.camera_utils import _shared_raft, InputPadder  # noqa: E402

DEV = "cuda"
DATA = "/home/xht/video-model/flowgs/data/rgbd_bonn_balloon2/rgb"


def load_pair(i, j):
    fs = sorted(glob.glob(os.path.join(DATA, "*.png")))
    a = np.asarray(Image.open(fs[i]).convert("RGB"))
    b = np.asarray(Image.open(fs[j]).convert("RGB"))
    cur = torch.from_numpy(a).to(DEV)          # H,W,3 uint8
    prev = torch.from_numpy(b).to(DEV)
    return cur, prev


def raft_back(cur, prev, iters=20):
    model = _shared_raft(DEV)
    ic = cur.permute(2, 0, 1)[None].float()
    ip = prev.permute(2, 0, 1)[None].float()
    padder = InputPadder(ip.shape)
    ip, ic = padder.pad(ip, ic)
    with torch.no_grad():
        _, fb = model(ic, ip, iters=iters, test_mode=True)
    fb = padder.unpad(fb[0]).permute(1, 2, 0)   # H,W,2 px, cur->prev
    return fb


def main():
    torch.zeros(1, device=DEV)
    # 1) direction convention: prev = cur shifted +5px in x (content moves +5)
    H, W = 480, 640
    g = torch.rand(H, W, 3, device=DEV)
    g = (F.avg_pool2d(g.permute(2, 0, 1)[None], 3, stride=1, padding=1)[0].permute(1, 2, 0) * 255).to(torch.uint8)
    prev = torch.roll(g, 5, dims=1)
    s = nvofa_ext.OFSession(W, H, 1, 10, True)
    f, c = s.execute(g, prev)
    print("synthetic +5px x-shift: NVOFA mean flow = (%.3f, %.3f) expect ~(+5, 0)"
          % (f[..., 0].mean().item(), f[..., 1].mean().item()))

    # 2) real pairs (frame 60/61 near the balloon motion, 100/101, 140/141)
    fs = sorted(glob.glob(os.path.join(DATA, "*.png")))
    print("n_frames", len(fs))
    sess = {}
    for (i, j) in [(60, 61), (100, 101), (140, 141)]:
        cur, prev = load_pair(i, j)
        h, w = cur.shape[:2]
        key = (w, h)
        if key not in sess:
            sess[key] = nvofa_ext.OFSession(w, h, 1, 10, True)
        s = sess[key]
        # warmup
        for _ in range(3):
            fo, co = s.execute(cur, prev)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(30):
            fo, co = s.execute(cur, prev)
        torch.cuda.synchronize()
        ofa_ms = (time.time() - t0) / 30 * 1000
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10):
            fr = raft_back(cur, prev)
        torch.cuda.synchronize()
        raft_ms = (time.time() - t0) / 10 * 1000
        d = (fo - fr).norm(dim=-1)
        gray = cur.float().mean(-1)[None, None]
        grad = (gray - F.avg_pool2d(gray, 3, 1, 1)).abs()[0, 0]
        weak = grad < 2.0
        print("pair %d/%d: OFA %.2f ms vs RAFT %.2f ms | EPE(OFA,RAFT) mean %.3f p95 %.3f | weak-texture frac %.2f EPE %.3f | cost mean %.1f"
              % (i, j, ofa_ms, raft_ms, d.mean().item(),
                 torch.quantile(d.flatten(), 0.95).item(),
                 weak.float().mean().item(), d[weak].mean().item(),
                 co.float().mean().item()))
    print("BENCH_DONE")


if __name__ == "__main__":
    main()