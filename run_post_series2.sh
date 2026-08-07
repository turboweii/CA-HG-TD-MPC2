#!/bin/bash
# Post-series batch 2 (fires after batch 1's ALL DONE):
# - dp=1 with physics-consistent post-processing (privacy-utility fix)
# - extra seeds 99/777 for n=5 paired statistics (ind + pip)
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d22.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[post2] $name already done, skip" >> /tmp/pip_post2.log
        return
    fi
    echo "[post2] START $name $(date)" >> /tmp/pip_post2.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[post2] DONE $name $(date)" >> /tmp/pip_post2.log
    else
        echo "[post2] FAIL $name rc=$rc $(date)" >> /tmp/pip_post2.log
    fi
}

echo "=== POST2: dp1 with physics-consistent post-processing ===" >> /tmp/pip_post2.log
run_one pip_d22_dp1_clip train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 1.0 --out-dir results/pip_d22_dp1_clip --device cuda

echo "=== POST2: extra seeds (n=5 paired stats) ===" >> /tmp/pip_post2.log
for s in 99 777; do
    run_one ind_d22_s$s train_independent_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --projected-rewards --reward-scale 100000 --out-dir results/ind_d22_s$s --device cuda
    run_one pip_d22_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --out-dir results/pip_d22_s$s --device cuda
done

echo "[post2] ALL DONE $(date)" >> /tmp/pip_post2.log
