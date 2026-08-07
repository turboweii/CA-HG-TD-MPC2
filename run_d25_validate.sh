#!/bin/bash
# d25 quick validation: 1 seed x 3 methods, 200 episodes each.
# Scene: EV 2.4, mu 30, VOT 5, queue $10, price +/-20, toll max 5.
# NEUTRAL -80,558, queue 83. Check: ladder (Ind << PIP < CTDE), learning
# curve rise-to-plateau, magnitudes ~-80k.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d26.yaml
DATA=data/scalability_data
LOG=/tmp/pip_d26.log

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[d26] $name already done, skip" >> $LOG
        return
    fi
    echo "[d26] START $name $(date)" >> $LOG
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[d26] DONE $name $(date)" >> $LOG
    else
        echo "[d26] FAIL $name rc=$rc $(date)" >> $LOG
    fi
}

echo "=== d26 validate: 1 seed x 3 methods (200 ep) ===" >> $LOG
run_one ind_d26_s42 train_independent_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --projected-rewards --reward-scale 100000 --out-dir results/ind_d26_s42 --device cuda
run_one pip_d26_s42 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --out-dir results/pip_d26_s42 --device cuda
run_one ctde_d26_s42 train_ctde_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --reward-scale 100000 --out-dir results/ctde_d26_s42 --device cuda

echo "[d26] ALL DONE $(date)" >> $LOG
