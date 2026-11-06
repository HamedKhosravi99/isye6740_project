#!/bin/bash
# Role B explore models on castle (used when the HTCondor queue is stalled by fair-share):
# two models at a time, 8 threads each, at reduced priority; then the analysis.
cd /home/hkhosravi7/isye6740_project
source .venv/bin/activate
export HOME=/home/hkhosravi7 HF_HUB_OFFLINE=1
L=Hamed_Role-B/results/logs
run() { OMP_NUM_THREADS=$2 B_THREADS=$2 nice -n 10 python -W ignore Hamed_Role-B/09_explore.py "$1" > "$L/castle_x_$1.log" 2>&1; }
( run xgb 8; run cat 8 ) &
( run qlgbm 8; run ngb 2 ) &
wait
run analysis 4
date '+%F %T' > "$L/castle_explore.done"
