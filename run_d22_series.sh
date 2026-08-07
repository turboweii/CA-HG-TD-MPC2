#!/bin/bash
# Full comparison series at the DESIGNED working point (EV penetration 2.2,
# config_scalability_d22.yaml): zero-action queue ~54, NEUTRAL -69,977,
# 99.9% served — the "tight but not catastrophic" point with a large
# coordination space (design intent: 15-30%).
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d22.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[d22] $name already done, skip" >> /tmp/pip_d22.log
        return
    fi
    echo "[d22] START $name $(date)" >> /tmp/pip_d22.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[d22] DONE $name $(date)" >> /tmp/pip_d22.log
    else
        echo "[d22] FAIL $name rc=$rc $(date)" >> /tmp/pip_d22.log
    fi
}

echo "=== D22 GROUP 1: Independent (3 seeds) ===" >> /tmp/pip_d22.log
for s in 42 7 123; do
    run_one ind_d22_s$s train_independent_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --projected-rewards --reward-scale 100000 --out-dir results/ind_d22_s$s --device cuda
done

echo "=== D22 GROUP 2: PIP-SAC dp=0 (3 seeds) ===" >> /tmp/pip_d22.log
for s in 42 7 123; do
    run_one pip_d22_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --out-dir results/pip_d22_s$s --device cuda
done

echo "=== D22 GROUP 3: CTDE (2 seeds) ===" >> /tmp/pip_d22.log
for s in 42 7; do
    run_one ctde_d22_s$s train_ctde_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --reward-scale 100000 --out-dir results/ctde_d22_s$s --device cuda
done

echo "=== D22 GROUP 4: DP sweep ===" >> /tmp/pip_d22.log
run_one pip_d22_dp1 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 1.0 --out-dir results/pip_d22_dp1 --device cuda
run_one pip_d22_dp5 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 5.0 --out-dir results/pip_d22_dp5 --device cuda

echo "=== D22 GROUP 5: R3#4 baselines ===" >> /tmp/pip_d22.log
run_one fed_d22_s42 train_fed_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --signal-eps 0.0 --reward-scale 100000 --out-dir results/fed_d22_s42 --device cuda
run_one mpc_d22_s42 train_mpc_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-sigma 0.0 --reward-scale 100000 --out-dir results/mpc_d22_s42 --device cuda

echo "=== D22 GROUP 6: Instrument ablations ===" >> /tmp/pip_d22.log
run_one pip_d22_abl_pdn train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 1.0 --ablate pdn --out-dir results/pip_d22_abl_pdn --device cuda
run_one pip_d22_abl_tn train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 1.0 --ablate tn --out-dir results/pip_d22_abl_tn --device cuda

echo "[d22] ALL DONE $(date)" >> /tmp/pip_d22.log
