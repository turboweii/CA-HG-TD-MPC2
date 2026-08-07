#!/bin/bash
# Batch 6: THE decisive experiment — stabilized mods at d24hi.
# d24hi has the right pressure (CTDE s42 reached -136.4k, 8% better than
# NEUTRAL -147.5k) but training collapses on hard seeds (s7/s123) for ALL
# methods. mods (PBRS + n-step + phys-head) rescued 2/3 seeds at d23hi;
# updates-per-step 2 (critic tracks the policy faster) targets the
# mid-training Q-overestimation collapse. Combined: the stability fix.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d24hi.yaml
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

echo "=== STAB@d24hi: mods + ups=2 (3 seeds) ===" >> /tmp/pip_stab.log
for s in 42 7 123; do
    run_one pip_d24hi_stab_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --pbrs --n-step 3 --phys-head --updates-per-step 2 \
        --out-dir results/pip_d24hi_stab_s$s --device cuda
done

echo "[stab] ALL DONE $(date)" >> /tmp/pip_stab.log
