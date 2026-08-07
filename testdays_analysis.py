"""Analyze the 10-day dual-protocol robustness evaluation.

Input: results/testdays_summary/*.log produced by run_testdays.sh
(per-eval-seed lines "seed X: R=... vviol=... served=... queue=... ttt=...").

Because the stochastic scenarios have huge between-scenario variance
(NEUTRAL std ~51k $/day over the 10 seeds), ALL comparisons are SAME-SEED
paired differences: dW(seed) = R_method(seed) - R_neutral(seed), and
method-vs-method via paired differences on the shared seeds. Cross-seed
comparisons would be meaningless here.

Usage:
    python testdays_analysis.py [--summary results/testdays_summary]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

_LINE = re.compile(
    r"seed (\d+): R=([-\d.]+) vviol=([\d.]+) served=([\d.]+)/([\d.]+) "
    r"queue=([\d.]+) ttt=([\d.]+)")


def parse_seed_rows(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    for line in open(path):
        m = _LINE.search(line)
        if m:
            rows[int(m.group(1))] = {
                "R": float(m.group(2)),
                "vviol": float(m.group(3)),
                "served": float(m.group(4)),
                "required": float(m.group(5)),
                "queue": float(m.group(6)),
                "ttt": float(m.group(7)),
            }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/testdays_summary")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    neutral = parse_seed_rows(os.path.join(args.summary, "neutral.log"))
    if not neutral:
        print("[error] no neutral.log with seed rows — run run_testdays.sh first")
        return
    seeds = sorted(neutral)

    files = sorted(glob.glob(os.path.join(args.summary, "*.log")))
    methods = {}
    for f in files:
        name = os.path.basename(f)[:-4]
        if name == "neutral":
            continue
        rows = parse_seed_rows(f)
        if not rows:
            continue
        shared = sorted(set(rows) & set(seeds))
        dW = np.array([rows[s]["R"] - neutral[s]["R"] for s in shared])
        # protocol detection: no-projection runs are the information-ordering
        # diagnostic; the rest are the full method
        proto = "no-projection (info order)" if "noproj" in name else "full method"
        methods[name] = {
            "protocol": proto,
            "n_scenarios": len(shared),
            "R_mean": float(np.mean([rows[s]["R"] for s in shared])),
            "dW_mean_kday": float(np.mean(dW) / 1000.0),
            "dW_std_kday": float(np.std(dW, ddof=1) / 1000.0),
            "dW_pct": float(100.0 * np.mean(dW) / abs(np.mean(
                [neutral[s]["R"] for s in shared]))),
            "queue": float(np.mean([rows[s]["queue"] for s in shared])),
            "vviol": float(np.mean([rows[s]["vviol"] for s in shared])),
        }

    print(f"# 10-day robustness (stochastic scenarios, seeds {seeds[0]}..{seeds[-1]})")
    print(f"NEUTRAL: mean {np.mean([neutral[s]['R'] for s in seeds]):.1f} "
          f"std {np.std([neutral[s]['R'] for s in seeds], ddof=1):.1f}  (k$/day)")
    print()
    hdr = (f"| run | protocol | dW (k$/day) | dW % | R mean (k$/day) | "
           f"queue | vviol |")
    print(hdr)
    print("|---|---|---|---|---|---|---|")
    for name, m in sorted(methods.items()):
        print(f"| {name} | {m['protocol']} | {m['dW_mean_kday']:+.2f} ± "
              f"{m['dW_std_kday']:.2f} | {m['dW_pct']:+.2f}% | "
              f"{m['R_mean']/1000:.1f} | {m['queue']:.1f} | {m['vviol']:.1f} |")
    print()

    # paired comparisons on shared scenario seeds
    from scipy import stats

    def paired_diff(a_name, b_name):
        a = parse_seed_rows(os.path.join(args.summary, a_name + ".log"))
        b = parse_seed_rows(os.path.join(args.summary, b_name + ".log"))
        if not a or not b:
            return None
        shared = sorted(set(a) & set(b))
        if len(shared) < 2:
            return None
        d = np.array([a[s]["R"] - b[s]["R"] for s in shared], dtype=float)
        t, p = stats.ttest_1samp(d, 0.0)
        return shared, d.mean() / 1000.0, d.std(ddof=1) / 1000.0, t, p, len(shared)

    print("## Paired comparisons (same scenario seeds, k$/day)")
    pairs = [
        ("pip_s42", "ind_s42", "PIP(no-proj) vs Independent"),
        ("ctde_s42", "pip_s42_noproj", "CTDE vs PIP(no-proj) — info order"),
        ("pip_s42", "pip_s42_noproj", "projection effect on PIP"),
        ("pip_s42", "ctde_s42", "PIP(full) vs CTDE — MUST NOT favor PIP"),
    ]
    for a_name, b_name, lbl in pairs:
        res = paired_diff(a_name, b_name)
        if res is None:
            continue
        _, d, sd, t, p, n = res
        sign = "SIG" if p < 0.05 else "ns"
        print(f"{lbl:<42} dW={d:+8.2f} ± {sd:6.2f} k$/day  t={t:+6.2f} "
              f"p={p:.4g} [{sign}] n={n}")

    if args.json:
        json.dump({"neutral": {"mean": float(np.mean([neutral[s]['R'] for s in seeds])),
                               "std": float(np.std([neutral[s]['R'] for s in seeds], ddof=1))},
                   "methods": methods}, open(args.json, "w"), indent=2)
        print(f"\nsaved {args.json}")


if __name__ == "__main__":
    main()
