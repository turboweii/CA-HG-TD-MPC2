#!/bin/bash
# Extra baselines (R3#4): FedAvg-style SAC, SMPC-SAC, and instrument
# ablations (price-only / toll-only). Runs after the main series completes.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[extra] $name already done, skip" >> /tmp/pip_extra.log
        return
    fi
    echo "[extra] START $name $(date)" >> /tmp/pip_extra.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[extra] DONE $name $(date)" >> /tmp/pip_extra.log
    else
        echo "[extra] FAIL $name rc=$rc $(date)" >> /tmp/pip_extra.log
    fi
}

echo "=== THIRD SEED (t-test power, priority) ===" >> /tmp/pip_extra.log
run_one ind_nc_s123 train_independent_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 123 --episodes 400 --eval-interval 25 \
    --station-observations --projected-rewards --reward-scale 100000 \
    --out-dir results/ind_nc_s123 --device cuda
run_one pip_nc_s123 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 123 --episodes 400 --eval-interval 25 \
    --station-observations --dp-scale 0.0 --out-dir results/pip_nc_s123 --device cuda
run_one pip_dp1_s7 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --dp-scale 1.0 --out-dir results/pip_dp1_s7 --device cuda
run_one ctde_nc_s123 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 123 --episodes 400 --eval-interval 25 \
    --station-observations --reward-scale 100000 \
    --out-dir results/ctde_nc_s123 --device cuda

echo "=== EXTRA BASELINES (R3#4) ===" >> /tmp/pip_extra.log
run_one fed_nc_s42 train_fed_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 400 --eval-interval 25 \
    --signal-eps 0.0 --out-dir results/fed_nc_s42 --device cuda
run_one mpc_nc_s42 train_mpc_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 400 --eval-interval 25 \
    --dp-sigma 0.0 --out-dir results/mpc_nc_s42 --device cuda

echo "=== INSTRUMENT ABLATIONS (R3#4) ===" >> /tmp/pip_extra.log
run_one pip_abl_pdn train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --dp-scale 1.0 --ablate pdn \
    --out-dir results/pip_abl_pdn --device cuda
run_one pip_abl_tn train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --dp-scale 1.0 --ablate tn \
    --out-dir results/pip_abl_tn --device cuda

echo "[extra] ALL DONE $(date)" >> /tmp/pip_extra.log
