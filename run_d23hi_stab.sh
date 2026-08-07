#!/bin/bash
# Batch 5: stabilized mods (updates-per-step 2) at d23hi — the s123
# mid-training collapse (Q-overestimation-type divergence) suggests the
# critic lags the policy; 2 critic steps per env step stabilizes the loop.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d23hi.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[stab] $name already done, skip" >> /tmp/pip_stab.log
        return
    fi
    echo "[stab] START $name $(date)" >> /tmp/pip_stab.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[stab] DONE $name $(date)" >> /tmp/pip_stab.log
    else
        echo "[stab] FAIL $name rc=$rc $(date)" >> /tmp/pip_stab.log
    fi
}

echo "=== STAB: mods + ups=2 (3 seeds) ===" >> /tmp/pip_stab.log
for s in 42 7 123; do
    run_one pip_d23hi_stab_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --pbrs --n-step 3 --phys-head --updates-per-step 2 \
        --out-dir results/pip_d23hi_stab_s$s --device cuda
done

echo "[stab] ALL DONE $(date)" >> /tmp/pip_stab.log
