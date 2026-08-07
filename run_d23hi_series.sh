#!/bin/bash
# Batch 4 (fallback point): d23hi (2.3x + mu20 + qh15 + vot10, NEUTRAL
# -138,886, queue 70, served 100%) — the middle ground between d22 (too
# easy, small gaps) and d24hi (too hard, unstable training).
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d23hi.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[d23hi] $name already done, skip" >> /tmp/pip_d23hi.log
        return
    fi
    echo "[d23hi] START $name $(date)" >> /tmp/pip_d23hi.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[d23hi] DONE $name $(date)" >> /tmp/pip_d23hi.log
    else
        echo "[d23hi] FAIL $name rc=$rc $(date)" >> /tmp/pip_d23hi.log
    fi
}

echo "=== D23HI G1: Independent (3 seeds) ===" >> /tmp/pip_d23hi.log
for s in 42 7 123; do
    run_one ind_d23hi_s$s train_independent_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --projected-rewards --reward-scale 100000 --out-dir results/ind_d23hi_s$s --device cuda
done

echo "=== D23HI G2: PIP-SAC + mods (3 seeds) + base control (s42) ===" >> /tmp/pip_d23hi.log
for s in 42 7 123; do
    run_one pip_d23hi_mod_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --pbrs --n-step 3 --phys-head \
        --out-dir results/pip_d23hi_mod_s$s --device cuda
done
run_one pip_d23hi_base_s42 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --out-dir results/pip_d23hi_base_s42 --device cuda

echo "=== D23HI G3: CTDE pure SAC (3 seeds) ===" >> /tmp/pip_d23hi.log
for s in 42 7 123; do
    run_one ctde_d23hi_s$s train_ctde_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --reward-scale 100000 --out-dir results/ctde_d23hi_s$s --device cuda
done

echo "[d23hi] ALL DONE $(date)" >> /tmp/pip_d23hi.log
