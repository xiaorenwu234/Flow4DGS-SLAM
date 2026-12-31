#!/bin/bash
# Our method (all innovations ON) on FULL paper sequences.
# Usage: bash scripts/run_ours.sh SEQ_KEY
BASE=/home/xht/ofa-video
REPO=$BASE/Flow4DGS-SLAM
SEQ=$1

case "$SEQ" in
    bonn_balloon)   CFG=configs/rgbd/bonn/ballon.yaml ;;
    bonn_balloon2)  CFG=configs/rgbd/bonn/ballon2.yaml ;;
    bonn_sync)      CFG=configs/rgbd/bonn/synchronous.yaml ;;
    bonn_sync2)     CFG=configs/rgbd/bonn/synchronous2.yaml ;;
    bonn_ps_track)  CFG=configs/rgbd/bonn/bonn_ps_trk.yaml ;;
    bonn_ps_track2) CFG=configs/rgbd/bonn/bonn_ps_trk2.yaml ;;
    bonn_pno_box)   CFG=configs/rgbd/bonn/placing_box.yaml ;;
    tum_sit_static) CFG=configs/rgbd/tum/fr3_sitting_static.yaml ;;
    tum_sit_xyz)    CFG=configs/rgbd/tum/fr3_sitting_xyz.yaml ;;
    tum_sit_rpy)    CFG=configs/rgbd/tum/fr3_sitting_rpy.yaml ;;
    tum_walk_static) CFG=configs/rgbd/tum/fr3_walking_static.yaml ;;
    tum_walk_xyz)   CFG=configs/rgbd/tum/fr3_walking_xyz.yaml ;;
    tum_walk_rpy)   CFG=configs/rgbd/tum/fr3_walking_rpy.yaml ;;
    *) echo "unknown seq $SEQ"; exit 2 ;;
esac

source /home/xht/miniconda3/etc/profile.d/conda.sh
conda activate flow4d

# ---- Our FAST streaming config (4 cuts + skeleton protection) ----
export FLOW4D_FAST=1
export FLOW4D_MAP_ITERS=20
export FLOW4D_WINDOW_SIZE=4
export FLOW4D_MICRO_MAP=2
export FLOW4D_MICRO_STRIDE=2
export FLOW4D_KF_DENSIFY=5
export FLOW4D_REFINE_ITERS=0
export FLOW4D_INIT_ITERS=250
export FLOW4D_GT_POSE=0
export FLOW4D_MAP_SUBSAMPLE=1
export FLOW4D_BA_KEEP=2
export FLOW4D_KF_SCALE=1.4
export FLOW4D_MAP_PNP=1
unset GT_POSE_FILE

# ---- 8GB hygiene ----
export FLOW4D_SEED=0
export FLOW4D_ONLINE_OFFLOAD=1 FLOW4D_FE_OPT_FREE=1
export FLOW4D_REFINE_ACCUM=1 FLOW4D_MAP_ACCUM=1
export FLOW4D_GAUSSIAN_CAP=45000
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export PYTORCH_ALLOC_CONF=max_split_size_mb:128

mkdir -p "$BASE/logs"
TAG=ours_${SEQ}
pkill -9 -f "slam[.]py --config" 2>/dev/null
pkill -9 -f "multiprocessing[.]spawn" 2>/dev/null
sleep 4

echo "=== OURS RUN $TAG $(date +%F_%H:%M) ==="
(cd "$REPO" && python slam.py --config "$CFG" \
    --eval --dynamic --exp_name=ours_ --save_results=0) \
    > "$BASE/logs/${TAG}.log" 2>&1
rc=$?
echo "=== END $TAG rc=$rc $(date +%F_%H:%M) ==="
grep "mean psnr\|Total time\|RMSE ATE\|FPS" "$BASE/logs/${TAG}.log" | tail -6