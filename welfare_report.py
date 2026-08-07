"""Report-layer welfare conversion (NO model change).

Converts raw negative system-cost rewards (order -1e5 $/day) into small
positive welfare improvements relative to the NEUTRAL no-coordination
baseline (zero toll/price actions):

    dW(method) = R(method) - R(NEUTRAL)          [k$/day]

so that NEUTRAL = 0 k$/day, coordinated methods appear as positive small
values (+2..+20 k$/day), and Independent SAC appears near zero or slightly
negative (it cannot coordinate). Percentages are dW / |R_NEUTRAL| * 100.

The NEUTRAL reference is measured with the same environment/config
(physics only, all-zero actions); it is deterministic for the d24hi point
(-147.5 k$/day) and stochastic under config_d24hi_testdays.yaml, where it
must be re-measured per evaluation seed.

Usage:
    python welfare_report.py                          # default: d24hi series
    python welfare_report.py --json results/summary.json
    python welfare_report.py --neutral-mean -147525.6
"""
import argparse
import json
import os

import numpy as np

# NEUTRAL no-coordination baseline at each working point [k$/day of system cost]
NEUTRAL_MEAN = {
    "d24hi": -147525.6,   # measured 2026-08-05, deterministic (10 seeds)
    "d22": -69977.0,      # prior working point (EXPERIMENT_REPORT)
    "d18": -57000.0,      # no-cliff point (EXPERIMENT_REPORT)
    "d25": -78146.0,      # measured 2026-08-06 (EV2.4/mu30/VOT5/qh5/±20/toll5)
    "d26": -97076.0,      # measured 2026-08-06 (EV2.6/mu30/VOT5/qh15/±20/toll5)
    "testdays": -147529.4,  # stochastic scenarios, n=10 (seed 1000-1009);
                            # std ~51k -> use SAME-SEED paired differences,
                            # never cross-seed comparisons
}

RUNS = [
    # d24hi headline ladder (filled in as runs complete)
    ("ind_d24hi_s42", "Independent SAC", 42, None, "d24hi"),
    ("ind_d24hi_s7", "Independent SAC", 7, None, "d24hi"),
    ("ind_d24hi_s123", "Independent SAC", 123, None, "d24hi"),
    ("ind_d24hi_s99", "Independent SAC", 99, None, "d24hi"),
    ("ind_d24hi_s777", "Independent SAC", 777, None, "d24hi"),
    ("pip_d24hi_s42", "PIP-SAC", 42, 0.0, "d24hi"),
    ("pip_d24hi_s7", "PIP-SAC", 7, 0.0, "d24hi"),
    ("pip_d24hi_s123", "PIP-SAC", 123, 0.0, "d24hi"),
    ("pip_d24hi_s99", "PIP-SAC", 99, 0.0, "d24hi"),
    ("pip_d24hi_s777", "PIP-SAC", 777, 0.0, "d24hi"),
    ("ctde_d24hi_s42", "CTDE SAC", 42, None, "d24hi"),
    ("ctde_d24hi_s7", "CTDE SAC", 7, None, "d24hi"),
    ("ctde_d24hi_s123", "CTDE SAC", 123, None, "d24hi"),
    ("pip_d24hi_dp5", "PIP-SAC", 42, 5.0, "d24hi"),
    ("fed_d24hi_s42", "FedAvg-SAC", 42, None, "d24hi"),
    ("mpc_d24hi_s42", "SMPC-SAC", 42, None, "d24hi"),
    # batch-3 modules
    ("pip_d24hi_mod_s42", "PIP-SAC+mods", 42, 0.0, "d24hi"),
    ("pip_d24hi_mod_s7", "PIP-SAC+mods", 7, 0.0, "d24hi"),
    ("pip_d24hi_mod_s123", "PIP-SAC+mods", 123, 0.0, "d24hi"),
    ("pip_d24hi_mod_dp5", "PIP-SAC+mods", 42, 5.0, "d24hi"),
    # d25 scene (2026-08-06): EV2.4/mu30/VOT5/qh5/±20/toll5 — NEUTRAL -78.1k
    ("ind_d25_s42", "Independent SAC", 42, None, "d25"),
    ("pip_d25_s42", "PIP-SAC", 42, 0.0, "d25"),
    ("ctde_d25_s42", "CTDE SAC", 42, None, "d25"),
    # d26 scene (2026-08-06): EV2.6/mu30/VOT5/qh15/±20/toll5 — NEUTRAL -97.1k;
    # proxy ladder gap Ind vs CTDE ~18% (qh15 amplifies cost-shifting)
    ("ind_d26_s42", "Independent SAC", 42, None, "d26"),
    ("pip_d26_s42", "PIP-SAC", 42, 0.0, "d26"),
    ("ctde_d26_s42", "CTDE SAC", 42, None, "d26"),
]

RESULT_DIR = "results"


def load_final_reward(dirname):
    path = os.path.join(RESULT_DIR, dirname, "log.jsonl")
    if not os.path.exists(path):
        return None
    last = None
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "eval_reward" in row:
                last = row
    if last is None:
        return None
    return last


def welch_ttest(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return None, None
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / a.size + vb / b.size)
    if se == 0:
        return None, None
    t = (ma - mb) / se
    from scipy import stats
    df = (va / a.size + vb / b.size) ** 2 / (
        (va / a.size) ** 2 / (a.size - 1) + (vb / b.size) ** 2 / (b.size - 1))
    return t, 2 * stats.t.sf(abs(t), df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neutral-mean", type=float, default=None,
                    help="override NEUTRAL system cost (k$/day)")
    ap.add_argument("--working-point", default="d24hi")
    ap.add_argument("--json", default=None, help="save JSON summary here")
    args = ap.parse_args()

    neutral = (args.neutral_mean if args.neutral_mean is not None
               else NEUTRAL_MEAN[args.working_point])

    rows = []
    for name, method, seed, dp, wp in RUNS:
        if wp != args.working_point:
            continue
        r = load_final_reward(name)
        if r is None:
            continue
        dW = (r["eval_reward"] - neutral) / 1000.0  # k$/day
        pct = 100.0 * (r["eval_reward"] - neutral) / abs(neutral)
        rows.append({"run": name, "method": method, "seed": seed,
                     "dp": dp, "R": r["eval_reward"],
                     "dW_kday": dW, "dW_pct": pct,
                     "queue": r.get("eval_queue"),
                     "vviol": r.get("eval_vviol"),
                     "served": r.get("eval_served"),
                     "required": r.get("eval_required")})

    print(f"# Welfare report @ {args.working_point}  (NEUTRAL = {neutral/1000:.2f} k$/day = 0 k$/day reference)")
    print()
    print(f"| run | method | seed | R (k$/day) | dW (k$/day) | dW (%) | queue | vviol | served% |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sp = (100 * r["served"] / r["required"] if r["served"] and r["required"] else float("nan"))
        print(f"| {r['run']} | {r['method']} | {r['seed']} | {r['R']/1000:.1f} "
              f"| {r['dW_kday']:+.2f} | {r['dW_pct']:+.2f}% "
              f"| {r['queue']:.1f} | {r['vviol']:.1f} | {sp:.1f}% |")
    print()

    # per-method stats on dW (the paper-facing metric)
    from collections import defaultdict
    by_method = defaultdict(list)
    for r in rows:
        k = r["method"]
        if r["dp"] is not None:
            k = f"{r['method']}(dp={r['dp']:g})"
        by_method[k].append(r["dW_kday"])

    print(f"| method | dW mean (k$/day) | std | n |")
    print("|---|---|---|---|")
    for m, v in sorted(by_method.items()):
        v = np.asarray(v, dtype=float)
        sd = v.std(ddof=1) if v.size > 1 else float("nan")
        print(f"| {m} | {v.mean():+.2f} | {sd:.2f} | {v.size} |")
    print()

    # headline comparisons (paper-facing)
    keys = list(by_method)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = by_method[keys[i]], by_method[keys[j]]
            t, p = welch_ttest(a, b)
            if t is not None:
                print(f"[ttest] {keys[i]} vs {keys[j]}: t={t:.2f}, p={p:.4g} "
                      f"({'SIG' if p < 0.05 else 'ns'})")

    if args.json:
        json.dump({"neutral": neutral, "rows": rows,
                   "by_method": {m: {"mean": float(np.mean(v)),
                                     "std": float(np.std(v, ddof=1)),
                                     "n": len(v)} for m, v in by_method.items()}},
                  open(args.json, "w"), indent=2)
        print(f"\nsaved {args.json}")


if __name__ == "__main__":
    main()
