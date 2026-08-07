#!/bin/bash
# PIP-SAC full comparison series (no-cliff point), method-grouped serial.
# Groups: Independent SAC -> CTDE -> PIP-SAC (DP sweep) -> multi-seed.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[series] $name already done, skip" >> /tmp/pip_series.log
        return
    fi
    echo "[series] START $name $(date)" >> /tmp/pip_series.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[series] DONE $name $(date)" >> /tmp/pip_series.log
    else
        echo "[series] FAIL $name rc=$rc $(date)" >> /tmp/pip_series.log
    fi
}

echo "=== GROUP 1: Independent SAC (no-cliff) ===" >> /tmp/pip_series.log
run_one ind_nc_s42 train_independent_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 400 --eval-interval 25 \
    --station-observations --projected-rewards --reward-scale 100000 \
    --out-dir results/ind_nc_s42 --device cuda
run_one ind_nc_s7 train_independent_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --projected-rewards --reward-scale 100000 \
    --out-dir results/ind_nc_s7 --device cuda

echo "=== GROUP 2: CTDE (no-cliff) ===" >> /tmp/pip_series.log
run_one ctde_nc_s42 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 400 --eval-interval 25 \
    --station-observations --reward-scale 100000 \
    --out-dir results/ctde_nc_s42 --device cuda
run_one ctde_nc_s7 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --reward-scale 100000 \
    --out-dir results/ctde_nc_s7 --device cuda

echo "=== GROUP 3: PIP-SAC (no-cliff, DP sweep) ===" >> /tmp/pip_series.log
run_one pip_nc_s42 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 400 --eval-interval 25 \
    --station-observations --dp-scale 0.0 --out-dir results/pip_nc_s42 --device cuda
run_one pip_nc_s7 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --dp-scale 0.0 --out-dir results/pip_nc_s7 --device cuda
run_one pip_dp1 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --dp-scale 1.0 --out-dir results/pip_dp1 --device cuda
run_one pip_dp5 train_pip_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --dp-scale 5.0 --out-dir results/pip_dp5 --device cuda

echo "[series] ALL DONE $(date)" >> /tmp/pip_series.log
