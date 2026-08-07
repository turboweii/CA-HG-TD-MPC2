#!/bin/bash
# 10-day dual-protocol robustness evaluation (R3#4) at the d24hi working
# point, on stochastic scenarios (config_d24hi_testdays.yaml):
#   protocol A (default): full PIP method WITH physics safety projection
#   protocol B (--no-projection): information ordering diagnostic — PIP
#       without its safety layer vs CTDE (pure SAC, no safety layer), so the
#       comparison isolates what the feature exchange + joint critic buy.
# Results land in results/<run>_testdays/<method>.jsonl (one line per eval
# seed). Run after d24hi + mods series complete (needs their checkpoints).
cd /home/turbo/llm/SMPC/FL-SAC
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
CFG=config/config_d24hi_testdays.yaml
DATA=data/scalability_data
OUT=results/testdays_summary
mkdir -p $OUT
LOG=/tmp/pip_testdays.log

eval_one() {
    local name=$1; shift
    local out=$1; shift
    echo "[testdays] START $name $(date)" >> $LOG
    python3 eval_scenario_robust.py --run-dir "results/$name" \
        --config $CFG --data $DATA --n-eval 10 --seed-base 1000 \
        --device cuda "$@" > "$OUT/$out.log" 2>&1
    echo "[testdays] DONE $name rc=$? $(date)" >> $LOG
}

echo "=== TESTDAYS (10 stochastic scenarios x 2 protocols) ===" >> $LOG

# NEUTRAL no-coordination reference on the same stochastic scenarios
python3 - <<'PY' >> "$OUT/neutral.log" 2>&1
import sys, yaml, numpy as np
sys.path.insert(0, ".")
from src.environment.coupled_env import CoupledEnvironment
cfg = yaml.safe_load(open("config/config_d24hi_testdays.yaml"))
cfg["power_grid"]["station_observations"] = True
for i in range(10):
    seed = 1000 + i
    np.random.seed(seed)
    env = CoupledEnvironment("data/scalability_data", cfg)
    obs = env.reset()
    done = False
    tot = 0.0
    while not done:
        a_p = np.zeros(env.get_pdn_action_dim(), dtype=np.float32)
        a_t = np.zeros(env.get_tn_action_dim(), dtype=np.float32)
        o2, _, r, done, info = env.step(a_p, a_t)
        tot += r
    print(f"neutral seed {seed}: R={tot:.1f}")
PY
echo "[testdays] neutral done $(date)" >> $LOG

# ---- Protocol B first (cheap, no projection) — information ordering ----
for s in 42 7 123; do
    eval_one pip_d24hi_s$s pip_s${s}_noproj --prefix pip --no-projection
done
for s in 42 7 123; do
    eval_one ctde_d24hi_s$s ctde_s${s} --prefix ctde
done

# ---- Protocol A (full PIP method with projection) ----
for s in 42 7 123; do
    eval_one pip_d24hi_s$s pip_s${s} --prefix pip
done
eval_one pip_d24hi_dp5 pip_dp5 --prefix pip
for s in 42 7 123; do
    eval_one ind_d24hi_s$s ind_s${s} --prefix ind
done

# ---- batch-3 modules (if present) ----
for s in 42 7 123; do
    if [ -f "results/pip_d24hi_mod_s$s/pip_pdn_norm.npz" ]; then
        eval_one pip_d24hi_mod_s$s pip_mod_s${s} --prefix pip
    fi
done
if [ -f "results/pip_d24hi_mod_dp5/pip_pdn_norm.npz" ]; then
    eval_one pip_d24hi_mod_dp5 pip_mod_dp5 --prefix pip
fi

echo "[testdays] ALL DONE $(date)" >> $LOG
