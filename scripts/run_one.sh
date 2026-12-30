#!/bin/bash
# Flow-study single-run wrapper. Usage: run_one.sh ARM SEQ_KEY
#   ARM: base it12 it8 it4 it2 sc2 sc3 lo mask_hi_dyn mask_lo_dyn mag_hi_top mag_lo_top
#   SEQ_KEY: av2_00a6ffc1 av2_5d062611 av2_abd4fe8d bonn_balloon2 bonn_person2
# All study knobs are env-gated in utils/camera_utils.py; unset = official.
# mask_* arms are BONN-only (AV2 GT dynamic masks are all-zero).
# NOTE: no set -u -- conda activate.d scripts reference unbound vars.
BASE=/home/xht/ofa-video
REPO=$BASE/Flow4DGS-SLAM
DATA_ROOT=/home/xht/video-model/flowgs/data
EVAL_PY=/home/xht/video-model/archive/ml-fastframes/.venv/bin/python
ARM=$1
SEQ=$2

case "$SEQ" in
    av2_00a6ffc1)  CFG=av2_00a6ffc1_tum.yaml;  DATA=$DATA_ROOT/av2_00a6ffc1_tum;  GTSEQ=av2_00a6ffc1;  FAM=av2 ;;
    av2_5d062611)  CFG=av2_5d062611_tum.yaml;  DATA=$DATA_ROOT/av2_5d062611_tum;  GTSEQ=av2_5d062611;  FAM=av2 ;;
    av2_abd4fe8d)  CFG=av2_abd4fe8d_tum.yaml;  DATA=$DATA_ROOT/av2_abd4fe8d_tum;  GTSEQ=av2_abd4fe8d;  FAM=av2 ;;
    bonn_balloon2) CFG=bonn_balloon2_t150.yaml; DATA=$DATA_ROOT/rgbd_bonn_balloon2; GTSEQ=rgbd_bonn_balloon2; FAM=bonn ;;
    bonn_person2)  CFG=bonn_person2_t150.yaml;  DATA=$DATA_ROOT/rgbd_bonn_person_tracking2; GTSEQ=rgbd_bonn_person_tracking2; FAM=bonn ;;
    *) echo "unknown seq $SEQ"; exit 2 ;;
esac
case "$ARM" in
    mask_hi_dyn|mask_lo_dyn)
        if [ "$FAM" != bonn ]; then echo "SKIP $ARM on $SEQ (empty dyn mask)"; exit 0; fi ;;
esac

source /home/xht/miniconda3/etc/profile.d/conda.sh
conda activate flow4d

# ---- arm knobs ----
unset FLOW4D_FLOW_ITERS FLOW4D_FLOW_SCALE FLOW4D_FLOW_REGION FLOW4D_FLOW_REGION_MASK_DIR
unset FLOW4D_FLOW_GATE FLOW4D_SEG_EM FLOW4D_DYN_PRED FLOW4D_FLOW_SUP FLOW4D_DUAL_CLOCK
unset FLOW4D_EM_POSE FLOW4D_GN_POSE
export FLOW4D_FLOW_LO_ITERS=4 FLOW4D_FLOW_LO_SCALE=2 FLOW4D_FLOW_MAG_PCT=25
case "$ARM" in
    base) ;;
    it12) export FLOW4D_FLOW_ITERS=12 ;;
    it8)  export FLOW4D_FLOW_ITERS=8 ;;
    it4)  export FLOW4D_FLOW_ITERS=4 ;;
    it2)  export FLOW4D_FLOW_ITERS=2 ;;
    sc2)  export FLOW4D_FLOW_SCALE=2 ;;
    sc3)  export FLOW4D_FLOW_SCALE=3 ;;
    lo)   export FLOW4D_FLOW_ITERS=4 FLOW4D_FLOW_SCALE=2 ;;
    mask_hi_dyn|mask_lo_dyn)
        export FLOW4D_FLOW_REGION=$ARM FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    mag_hi_top|mag_lo_top)
        export FLOW4D_FLOW_REGION=$ARM ;;
    # ---- innovation proxy ablations (Phase 1, env-gated, default OFF) ----
    g1) export FLOW4D_FLOW_GATE=1 ;;
    g2) export FLOW4D_SEG_EM=1 FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    g3) export FLOW4D_DYN_PRED=1 ;;
    g4) export FLOW4D_FLOW_SUP=sparse ;;
    g5) export FLOW4D_DUAL_CLOCK=1 ;;
    off_base) ;;
    off_g2) export FLOW4D_SEG_EM=1 FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;  # EM_POSE rolled back
    off_g5) export FLOW4D_GN_POSE=1 ;;
    # ---- Phase-2 full paradigms (only Phase-1 keepers) ----
    g1p2) export FLOW4D_FLOW_GATE=2 ;;
    g2p2) export FLOW4D_SEG_EM=2 FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    off_g5p2) export FLOW4D_GN_POSE=1 ;;  # full GN rolled back -> falls back to kept proxy
    comb) export FLOW4D_FLOW_GATE=1 FLOW4D_SEG_EM=1 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    comb_p2) export FLOW4D_FLOW_GATE=2 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    # ---- Step-2 NVOFA ASIC flow (innovation-1 full): mode3 pure OFA ablation,
    # mode4 tri-modal arbitration (HW cost + 3D agreement + texture) ----
    ofa_raw) export FLOW4D_FLOW_GATE=3 ;;
    ofa_arb) export FLOW4D_FLOW_GATE=4 ;;
    # Step-4: zero-RAFT backend (OFA replaces RAFT in mapping) + sparse flow loss
    ofa_zrb) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask ;;
    # ---- Round-4: structural deficit fixes ----
    d1_temp) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_TEMPORAL_SEG=1 ;;
    d2_active) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_ACTIVE_VIEW=1 ;;
    d12_comb) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_TEMPORAL_SEG=1 FLOW4D_ACTIVE_VIEW=1 ;;
    # ---- Round-5: Geometric Static-Proof + Reclamation + GT BA Lock ----
    m1_proof) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_RECLAIM=1 ;;
    m1_tuned) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_RECLAIM=1 FLOW4D_RECLAIM_THR=0.03 FLOW4D_PROOF_NCC=0.4 FLOW4D_PROOF_DZ=0.10 ;;
    m1_tau) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 ;;
    # ---- Round-5b: Adaptive tau + percentile reclamation ----
    m2_vel) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_ADAPTIVE_TAU=1 ;;
    m3_fast) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_MAP_ITERS=25 FLOW4D_WINDOW_SIZE=5 ;;
    m3_vel) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_VELOCITY_INTERP=1 ;;
    m3_both) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_MAP_ITERS=25 FLOW4D_WINDOW_SIZE=5 FLOW4D_VELOCITY_INTERP=1 ;;
    s1_birth) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 ;;
    # Step-2: continuous velocity model (eliminates ParameterList overflow)
    s2_vel) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_VELOCITY_MODEL=1 ;;
    # Step-1 + detach fix: temporal seg without velocity model
    s1_detach) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 ;;
    s1_fast) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=30 FLOW4D_WINDOW_SIZE=5 ;;
    s1_fast2) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=20 FLOW4D_WINDOW_SIZE=4 ;;
    s1_async) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=20 FLOW4D_WINDOW_SIZE=4 FLOW4D_ASYNC_TRACK=1 ;;
    s1_micro) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=10 FLOW4D_WINDOW_SIZE=4 FLOW4D_KF_INTERVAL=10 FLOW4D_MICRO_MAP=2 ;;
    s1_micro2) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=10 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=3 ;;
    s1_micro3) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=5 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 ;;
    s1_micro4) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_KF_DENSIFY=5 ;;
    s1_micro5) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_KF_DENSIFY=5 FLOW4D_MAP_SUBSAMPLE=1 ;;
    s1_micro6) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_KF_DENSIFY=3 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=3 ;;
    s1_micro7) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_KF_DENSIFY=5 FLOW4D_KF_PRUNE_ONLY=2 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=5 FLOW4D_NO_MID_DENSIFY=1 ;;
    s1_hwbirth) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_KF_DENSIFY=5 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=5 FLOW4D_NO_MID_DENSIFY=1 FLOW4D_HW_BIRTH_GATE=1 ;;
    s1_se3) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=5 FLOW4D_NO_MID_DENSIFY=1 FLOW4D_SE3_PRIMITIVES=8 ;;
    s1_arap) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_KF_DENSIFY=5 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=5 FLOW4D_NO_MID_DENSIFY=1 FLOW4D_HW_BIRTH_GATE=1 FLOW4D_ARAP_WEIGHT=0.1 ;;
    s1_hwbirth2) export FLOW4D_FLOW_GATE=4 FLOW4D_SEG_EM=2 FLOW4D_SEG_EM_TAU=0.20 FLOW4D_FLOW_SUP=sparse FLOW4D_FLOW_REGION_MASK_DIR=$DATA/motion_mask FLOW4D_STATIC_PROOF=1 FLOW4D_OPACITY_GATE=1 FLOW4D_DISOCCLUSION=1 FLOW4D_TEMPORAL_SEG=1 FLOW4D_MAP_ITERS=8 FLOW4D_WINDOW_SIZE=4 FLOW4D_MICRO_MAP=2 FLOW4D_MICRO_STRIDE=2 FLOW4D_KF_DENSIFY=5 FLOW4D_MAP_SUBSAMPLE=1 FLOW4D_SYNC_EVERY=5 FLOW4D_NO_MID_DENSIFY=1 FLOW4D_HW_BIRTH_GATE=1 FLOW4D_INIT_ITERS=250 ;;
    *) echo "unknown arm $ARM"; exit 2 ;;
esac

# ---- common protocol: grand GT-Pose protocol (queue_full_matrix.sh Phase 5) ----
# GT poses isolate flow's effect on reconstruction (no pose-drift confound);
# comparable with the existing grand comparison numbers. SEED=0 as grand.
export FLOW4D_SEED=0 FLOW4D_GT_POSE=1
export GT_POSE_FILE=/home/xht/video-model/flowgs/outputs/gt_poses/${GTSEQ}.npz
# official-tracking subset (off_*): NO GT pose, so pose optimizers actually run;
# ATE != 0 and NOT comparable with the grand GT-pose numbers (disclosed separately).
case "$ARM" in
    off_*) export FLOW4D_GT_POSE=0; unset GT_POSE_FILE ;;
esac
export FLOW4D_FLOW_PROFILE=$BASE/outputs/profiles/${ARM}_${SEQ}
export FLOW4D_EXPORT_DIR=$BASE/outputs/exports/${ARM}_${SEQ}
if [ "$FAM" = bonn ]; then export FLOW4D_EXPORT_DEPTH=1; else export FLOW4D_EXPORT_DEPTH=0; fi
# result-identical 8GB hygiene (grand stack, gradient-equivalent accumulation)
export FLOW4D_ONLINE_OFFLOAD=1 FLOW4D_FE_OPT_FREE=1
export FLOW4D_REFINE_ACCUM=1 FLOW4D_MAP_ACCUM=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export PYTORCH_ALLOC_CONF=max_split_size_mb:128
# CUDA_LAUNCH_BLOCKING removed: forward.cu radii<=256 clamp eliminates IMA
unset HARD_CAP_MS FLOW4D_YOLO_MAXSIDE FLOW4D_GRACEFUL_STOP FLOW4D_GAUSSIAN_CAP
mkdir -p "$BASE/logs" "$BASE/outputs/profiles" "$BASE/outputs/metrics"

TAG=${ARM}_${SEQ}
# disk guard (exports are deleted post-eval except base; keep headroom anyway)
free_g=$(df -BG --output=avail /home/xht | tail -1 | tr -dc '0-9')
if [ "$free_g" -lt 3 ]; then echo "DISK_ABORT free=${free_g}G at $TAG"; exit 1; fi
# clear orphan backend from a previous crashed run (single card)
pkill -9 -f "slam[.]py --config" 2>/dev/null
pkill -9 -f "multiprocessing[.]spawn" 2>/dev/null
sleep 2
rm -f "$BASE/outputs/profiles/${TAG}".pid*.json

echo "=== RUN $TAG $(date +%F_%H:%M) ==="
(cd "$REPO" && python slam.py --config configs/flow_study/$CFG \
    --eval --dynamic --exp_name=flowstudy_ --save_results=0) \
    > "$BASE/logs/${TAG}.log" 2>&1
rc=$?
echo "=== END $TAG rc=$rc $(date +%F_%H:%M) ==="

"$EVAL_PY" "$BASE/scripts/eval_run.py" --arm "$ARM" --seq "$SEQ" --fam "$FAM" \
    --data "$DATA" --tag "$TAG"
echo "RUN_ONE_DONE $TAG"