#!/bin/bash
# Batch 3: the four PIP improvements (PBRS + noise curriculum + n-step TD +
# physics-consistency head) at the d24hi point, against the base PIP runs of
# the d24hi series (pip_d24hi_s*).
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d24hi.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[mods] $name already done, skip" >> /tmp/pip_mods.log
        return
    fi
    echo "[mods] START $name $(date)" >> /tmp/pip_mods.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[mods] DONE $name $(date)" >> /tmp/pip_mods.log
    else
        echo "[mods] FAIL $name rc=$rc $(date)" >> /tmp/pip_mods.log
    fi
}

echo "=== MODS G1: module ablation (dp=0, isolate the 4 modules) ===" >> /tmp/pip_mods.log
for s in 42 7 123 99 777; do
    run_one pip_d24hi_mod_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --pbrs --n-step 3 --phys-head \
        --out-dir results/pip_d24hi_mod_s$s --device cuda
done

echo "=== MODS G2: full method (modules + strong privacy + curriculum) ===" >> /tmp/pip_mods.log
run_one pip_d24hi_mod_dp5 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 5.0 --pbrs --noise-curriculum --n-step 3 --phys-head \
    --out-dir results/pip_d24hi_mod_dp5 --device cuda

echo "[mods] ALL DONE $(date)" >> /tmp/pip_mods.log
