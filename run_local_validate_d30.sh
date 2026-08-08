#!/bin/bash
# Local CPU validation on the d30 working point (VOT 15, ev_demand_scale 2.6).
# Tests: (1) CTDE learns a BIG gain (rise-then-plateau), (2) Independent stays
# at the bottom of the ladder.
cd /Users/xuan.wei/Desktop/vfl/SMPC-V2G
export PYTHONPATH=.
CFG=config/config_scalability_d30.yaml
DATA=data/scalability_data
EP=${EP:-100}
EVAL_INT=${EVAL_INT:-10}
OMP_NUM_THREADS=3

run_one() {
    local name=$1; shift
    echo "[val] START $name @ $(date +%H:%M:%S)"
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then echo "[val] DONE $name rc=0 @ $(date +%H:%M:%S)";
    else echo "[val] FAIL $name rc=$rc (see results/$name.log)"; fi
}

run_one val_ctde_s42 train_ctde_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes $EP --eval-interval $EVAL_INT --warmup-steps 1000 \
    --station-observations --reward-scale 100 \
    --out-dir results/val_ctde_s42 --device cpu &

run_one val_ind_s42 train_independent_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes $EP --eval-interval $EVAL_INT --warmup-steps 1000 \
    --station-observations --reward-scale 100 \
    --out-dir results/val_ind_s42 --device cpu &

wait
echo "[val] ALL DONE @ $(date +%H:%M:%S)"
