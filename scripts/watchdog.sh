#!/bin/bash
# Watchdog: auto-unblock crashed-hung SLAM runs in the serial study queue.
#
# Failure mode (observed twice): the backend subprocess dies with a CUDA
# illegal-memory-access / numel-overflow in loss_mapping.backward(), becoming a
# zombie; the frontend main process then blocks forever in do_select waiting for
# a backend message that never comes (GPU util ~3%, log frozen). run_one.sh
# waits on the frontend, so the whole serial queue stalls indefinitely (one such
# hang cost 9.7h overnight).
#
# Fix: detect the crash signature in the ACTIVE run's log (newest non-infra log)
# while a frontend is alive, and kill the frontend + helpers so run_one proceeds
# to eval (records finished=False) and the queue advances. Backup: a log frozen
# >600s with a live frontend is also treated as hung.
BASE=/home/xht/ofa-video
LOGDIR=$BASE/logs
INFRA='queue_study|phase2|epe_spring|janitor|watchdog|smoke|fix_sc3|report|driver'
while true; do
    FP=$(pgrep -f "slam.py --config configs/flow_study" | head -1)
    if [ -n "$FP" ]; then
        L=$(ls -t "$LOGDIR"/*.log 2>/dev/null | grep -vE "$INFRA" | head -1)
        if [ -n "$L" ]; then
            crash=$(grep -cE "illegal memory access|numel: integer multiplication overflow" "$L")
            now=$(date +%s); mt=$(stat -c %Y "$L"); stale=$((now - mt))
            if [ "$crash" -gt 0 ] || [ "$stale" -gt 600 ]; then
                echo "$(date +%F_%H:%M:%S) UNBLOCK $L crash=$crash stale=${stale}s -> kill frontend $FP"
                kill -TERM "$FP" 2>/dev/null; sleep 4
                kill -0 "$FP" 2>/dev/null && kill -KILL "$FP" 2>/dev/null
                pkill -KILL -f torch_shm_manager 2>/dev/null
                sleep 3
            fi
        fi
    fi
    sleep 20
done