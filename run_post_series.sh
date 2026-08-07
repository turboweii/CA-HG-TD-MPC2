#!/bin/bash
# Post-series batch (after the main d22 series completes):
# 1. smooth-projection ablation (Option 6, PI-TD3-style)
# 2. retrain ind/ctde models at d22 (models were lost in cleanup; needed
#    for the d22 non-IID robustness evaluation)
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d22.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[post] $name already done, skip" >> /tmp/pip_post.log
        return
    fi
    echo "[post] START $name $(date)" >> /tmp/pip_post.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[post] DONE $name $(date)" >> /tmp/pip_post.log
    else
        echo "[post] FAIL $name rc=$rc $(date)" >> /tmp/pip_post.log
    fi
}

echo "=== POST: smooth-projection ablation ===" >> /tmp/pip_post.log
run_one pip_d22_smooth_s42 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --smooth-projection --out-dir results/pip_d22_smooth_s42 --device cuda

echo "=== POST: stabilized PIP (updates-per-step 2; s7 diverged late) ===" >> /tmp/pip_post.log
run_one pip_d22_stab_s42 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --updates-per-step 2 --out-dir results/pip_d22_stab_s42 --device cuda
run_one pip_d22_stab_s7 train_pip_sac.py --config $CFG --data $DATA \
    --seed 7 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --updates-per-step 2 --out-dir results/pip_d22_stab_s7 --device cuda

echo "=== POST: 400-ep DP sweep (clean privacy-utility at d22) ===" >> /tmp/pip_post.log
run_one pip_d22_dp1_400 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 1.0 --out-dir results/pip_d22_dp1_400 --device cuda
run_one pip_d22_dp5_400 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 5.0 --out-dir results/pip_d22_dp5_400 --device cuda

echo "=== POST: model retrains for d22 non-IID eval ===" >> /tmp/pip_post.log
run_one ind_d22_model_s42 train_independent_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --projected-rewards --reward-scale 100000 --out-dir results/ind_d22_model_s42 --device cuda
run_one ctde_d22_model_s42 train_ctde_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --reward-scale 100000 --out-dir results/ctde_d22_model_s42 --device cuda

echo "=== POST: extra seeds for n=5 paired statistics ===" >> /tmp/pip_post.log
for s in 99 777; do
    run_one ind_d22_s$s train_independent_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --projected-rewards --reward-scale 100000 --out-dir results/ind_d22_s$s --device cuda
    run_one pip_d22_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --out-dir results/pip_d22_s$s --device cuda
done

echo "[post] ALL DONE $(date)" >> /tmp/pip_post.log
