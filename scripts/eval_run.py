"""Per-run evaluation for the flow study (run with the ml-fastframes eval venv).

1. Parse the run log: official after-refinement PSNR, Total time / FPS /
   Mapping Time, last RMSE ATE (same conventions as baselines/eval_flow4d.py).
2. Merge per-pid flow-profile JSONs (frontend main process + spawned backend):
   CUDA-synced RAFT wall ms by phase (online/refinement) x category
   (tracking/mapping) x precision (base=high arm, lo=low arm).
   flow_share_online = summed flow GPU ms / online wall ms. Frontend/backend
   share ONE GPU, so RAFT calls serialize on it; the sum approximates the GPU
   time fraction occupied by flow (disclosed interpretation).
3. Full/dynamic-region metrics from the per-frame npz exports via the grand
   unified protocol (baselines/dyn_metrics.py, GT motion_mask source).
4. Delete exports after metric extraction (disk is tight) EXCEPT base arm /
   KEEP_EXPORTS=1. Metrics JSON is the durable artifact.

Usage: eval_run.py --arm base --seq bonn_balloon2 --fam bonn --data <dir> --tag base_bonn_balloon2
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import numpy as np

BASE = "/home/xht/ofa-video"
GRAND = "/home/xht/video-model/flowgs"
sys.path.insert(0, os.path.join(GRAND, "baselines"))
from dyn_metrics import DynMetrics, load_dyn_mask, aggregate  # noqa: E402


def parse_log(path):
    txt = open(path, errors="replace").read()
    cut = txt.rfind("Starting color refinement")
    tail = txt[cut:] if cut >= 0 else txt
    psnrs = [float(x) for x in re.findall(
        r"Frame\.uid: \d+, PSNR: (?:tensor\(\[\[)?([\d.]+)", tail)]
    m_t = re.search(r"Total time\s+([\d.eE+-]+)", txt)
    m_f = re.search(r"Total FPS\s+([\d.eE+-]+)", txt)
    maps = [float(x) for x in re.findall(r"Mapping Time:\s+([\d.eE+-]+)", txt)]
    ates = [float(x) for x in re.findall(r"RMSE ATE \[m\]\s+([\d.eE+-]+)", txt)]
    m_tr = re.search(r"Tacking ATE is\s*:\s*([\d.eE+-]+)", txt)
    total_s = float(m_t.group(1)) if m_t else None
    fps = float(m_f.group(1)) if m_f else None
    n = round(total_s * fps) if total_s and fps else len(psnrs)
    m_stop = re.search(r"GRACEFUL_STOP: (?:frontend|backend map\(\)) OOM at frame (\d+)", txt)
    # refinement wall from the final tqdm bar (1500/1500 [MM:SS<...])
    m_rw = re.findall(r"1500/1500 \[(\d+):(\d+)<", txt)
    refine_wall_s = (int(m_rw[-1][0]) * 60 + int(m_rw[-1][1])) if m_rw else None
    return dict(
        psnr_official=sum(psnrs) / len(psnrs) if psnrs else None,
        n_eval_psnr=len(psnrs),
        total_s=total_s, n_frames=n,
        per_frame_ms=total_s * 1000.0 / n if total_s and n else None,
        mapping_ms=sum(maps) / len(maps) * 1000.0 if maps else None,
        ate_rmse=ates[-1] if ates else None,
        ate_tracking=float(m_tr.group(1)) if m_tr else None,
        finished=bool(m_f and psnrs),
        truncated=bool(m_stop),
        refined=cut >= 0,
        refine_wall_s=refine_wall_s,
        oom=("CUDA out of memory" in txt) or ("illegal memory access" in txt),
    )


def merge_profiles(prefix):
    files = sorted(glob.glob(prefix + ".pid*.json"))
    stats, cfg = {}, None
    for fp in files:
        d = json.load(open(fp))
        cfg = d.get("config", cfg)
        for k, e in d.get("stats", {}).items():
            t = stats.setdefault(k, dict(n_calls=0, n_raft=0, ms=0.0,
                                         region_frac_sum=0.0, region_n=0))
            for f in ("n_calls", "n_raft", "ms", "region_frac_sum", "region_n"):
                t[f] += e.get(f, 0)
    out = dict(n_pid_files=len(files), config=cfg, by_key=stats)
    online = {k: v for k, v in stats.items() if k.startswith("online|") and not k.endswith("|blend")}
    refine = {k: v for k, v in stats.items() if k.startswith("refinement|") and not k.endswith("|blend")}
    out["online_flow_ms"] = sum(v["ms"] for v in online.values())
    out["refine_flow_ms"] = sum(v["ms"] for v in refine.values())
    out["online_tracking_flow_ms"] = sum(v["ms"] for k, v in online.items() if "|tracking|" in k)
    out["online_mapping_flow_ms"] = sum(v["ms"] for k, v in online.items() if "|mapping|" in k)
    out["online_base_ms"] = sum(v["ms"] for k, v in online.items() if k.endswith("|base"))
    out["online_lo_ms"] = sum(v["ms"] for k, v in online.items() if k.endswith("|lo"))
    out["n_raft_online"] = sum(v["n_raft"] for v in online.values())
    out["n_raft_refine"] = sum(v["n_raft"] for v in refine.values())
    blends = [v for k, v in stats.items() if k.endswith("|blend") and v["region_n"]]
    if blends:
        out["region_frac_mean"] = sum(v["region_frac_sum"] for v in blends) / sum(v["region_n"] for v in blends)
    return out


def export_metrics(export_dir, seq_dir, fam):
    files = sorted(glob.glob(os.path.join(export_dir, "*.npz")))
    if not files:
        return None
    dm = DynMetrics()
    rows = []
    for fp in files:
        z = np.load(fp)
        idx = int(z["frame_idx"])
        r = z["rgb"].astype(np.float32) / 255.0
        g = z["gt_rgb"].astype(np.float32) / 255.0
        mask = load_dyn_mask(fam, seq_dir, idx, r.shape[:2])
        rd = z["depth"].astype(np.float32) if "depth" in z else None
        gd = z["gt_depth"].astype(np.float32) if "gt_depth" in z else None
        rows.append(dm.compute(r, g, rd, gd, mask))
    return aggregate(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--fam", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    log = parse_log(os.path.join(BASE, "logs", a.tag + ".log"))
    prof = merge_profiles(os.path.join(BASE, "outputs/profiles", a.tag))
    if log["total_s"]:
        prof["flow_share_online"] = prof["online_flow_ms"] / (log["total_s"] * 1000.0)
        if log.get("refine_wall_s"):
            prof["flow_share_full"] = (
                (prof["online_flow_ms"] + prof["refine_flow_ms"])
                / ((log["total_s"] + log["refine_wall_s"]) * 1000.0))
    export_dir = os.path.join(BASE, "outputs/exports", a.tag)
    metrics = export_metrics(export_dir, a.data, a.fam)
    # innovation-2: frontend dumps mask IoU vs GT motion_mask into export_dir
    iou_p = os.path.join(export_dir, "seg_em_iou.json")
    seg_em_iou = json.load(open(iou_p)) if os.path.isfile(iou_p) else None

    out = dict(arm=a.arm, seq=a.seq, fam=a.fam, tag=a.tag, **log,
               profile=prof, metrics=metrics, seg_em_iou=seg_em_iou)
    mp = os.path.join(BASE, "outputs/metrics", a.tag + ".json")
    os.makedirs(os.path.dirname(mp), exist_ok=True)
    with open(mp, "w") as f:
        json.dump(out, f, indent=1)
    print("EVAL", a.tag, "psnr=%s ate=%s flow_share=%s finished=%s" % (
        log["psnr_official"], log["ate_rmse"],
        prof.get("flow_share_online"), log["finished"]))

    if metrics and a.arm != "base" and os.environ.get("KEEP_EXPORTS", "0") != "1":
        shutil.rmtree(export_dir, ignore_errors=True)
        print("exports cleaned", a.tag)


if __name__ == "__main__":
    main()