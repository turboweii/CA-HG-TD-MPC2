#!/bin/bash
# Headline ladder at the d24hi working point (EV 2.4x, mu 30, queue
# holding $15, value of time $10): NEUTRAL -147,526, queue 85, served
# 100% — the "congested urban corridor with realistic time values"
# scenario, designed to WIDEN the coordination gaps.
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_scalability_d24hi.yaml
DATA=data/scalability_data

run_one() {
    local name=$1; shift
    if [ -f "results/$name.DONE" ]; then
        echo "[d24hi] $name already done, skip" >> /tmp/pip_d24hi.log
        return
    fi
    echo "[d24hi] START $name $(date)" >> /tmp/pip_d24hi.log
    python3 "$@" > "results/$name.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        touch "results/$name.DONE"
        echo "[d24hi] DONE $name $(date)" >> /tmp/pip_d24hi.log
    else
        echo "[d24hi] FAIL $name rc=$rc $(date)" >> /tmp/pip_d24hi.log
    fi
}

echo "=== D24HI G1: Independent (5 seeds) ===" >> /tmp/pip_d24hi.log
for s in 42 7 123 99 777; do
    run_one ind_d24hi_s$s train_independent_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --projected-rewards --reward-scale 100000 --out-dir results/ind_d24hi_s$s --device cuda
done

echo "=== D24HI G2: PIP-SAC dp=0 (5 seeds) ===" >> /tmp/pip_d24hi.log
for s in 42 7 123 99 777; do
    run_one pip_d24hi_s$s train_pip_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --dp-scale 0.0 --out-dir results/pip_d24hi_s$s --device cuda
done

echo "=== D24HI G3: CTDE projection-aware (3 seeds) ===" >> /tmp/pip_d24hi.log
for s in 42 7 123; do
    run_one ctde_d24hi_s$s train_ctde_sac.py --config $CFG --data $DATA \
        --seed $s --episodes 400 --eval-interval 25 --station-observations \
        --reward-scale 100000 --out-dir results/ctde_d24hi_s$s --device cuda
done

echo "=== D24HI G4: privacy point + baselines ===" >> /tmp/pip_d24hi.log
run_one pip_d24hi_dp5 train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-scale 5.0 --out-dir results/pip_d24hi_dp5 --device cuda
run_one fed_d24hi_s42 train_fed_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --signal-eps 0.0 --reward-scale 100000 --out-dir results/fed_d24hi_s42 --device cuda
run_one mpc_d24hi_s42 train_mpc_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 400 --eval-interval 25 --station-observations \
    --dp-sigma 0.0 --reward-scale 100000 --out-dir results/mpc_d24hi_s42 --device cuda

echo "=== D24HI G5: instrument ablations ===" >> /tmp/pip_d24hi.log
run_one pip_d24hi_abl_pdn train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --ablate pdn --out-dir results/pip_d24hi_abl_pdn --device cuda
run_one pip_d24hi_abl_tn train_pip_sac.py --config $CFG --data $DATA \
    --seed 42 --episodes 200 --eval-interval 25 --station-observations \
    --dp-scale 0.0 --ablate tn --out-dir results/pip_d24hi_abl_tn --device cuda

echo "[d24hi] ALL DONE $(date)" >> /tmp/pip_d24hi.log
