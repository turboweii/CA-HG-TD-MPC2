#!/bin/bash
# Serial runner, method-grouped: independent -> shared CTDE -> SMC.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[series] $name already done, skip" >> /tmp/series_141.log
        return
    fi
    echo "[series] START $name $(date)" >> /tmp/series_141.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[series] DONE $name $(date)" >> /tmp/series_141.log
    else
        echo "[series] FAIL $name rc=$rc $(date)" >> /tmp/series_141.log
    fi
}

echo "=== GROUP 1: Independent SAC ===" >> /tmp/series_141.log
run_one ind_proj_s7 train_independent_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --projected-rewards --reward-scale 100000 \
    --out-dir results/ind_proj_s7 --device cuda

echo "=== GROUP 2: Shared SAC (CTDE) ===" >> /tmp/series_141.log
run_one ctde_s7 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --reward-scale 100000 \
    --out-dir results/ctde_s7 --device cuda

echo "=== GROUP 3: SMPC ===" >> /tmp/series_141.log
run_one smpc_ctde_s7 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 7 --episodes 400 --eval-interval 25 \
    --station-observations --smpc --reward-scale 100000 \
    --out-dir results/smpc_ctde_s7 --device cuda
run_one smpc_ctde_dp01 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --smpc --dp-sigma 0.1 --reward-scale 100000 \
    --out-dir results/smpc_ctde_dp01 --device cuda
run_one smpc_ctde_dp10 train_ctde_sac.py --config config/config_scalability.yaml \
    --data data/scalability_data --seed 42 --episodes 200 --eval-interval 25 \
    --station-observations --smpc --dp-sigma 1.0 --reward-scale 100000 \
    --out-dir results/smpc_ctde_dp10 --device cuda

echo "[series] ALL DONE $(date)" >> /tmp/series_141.log
