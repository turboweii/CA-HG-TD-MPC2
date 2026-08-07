"""Analyze the PIP-SAC comparison series: read results/*/log.jsonl, build
the comparison table, run paired t-tests across seeds, and save a JSON
summary. Usage: python analyze_series.py [--json out.json]
"""
import argparse
import json
import os

import numpy as np

# (name, method, seed, dp_scale, working_point) for every run
RUNS = [
    # designed working point (EV penetration 2.2) — the headline
    ("ind_d22_s42", "Independent SAC", 42, None, "d22"),
    ("ind_d22_s7", "Independent SAC", 7, None, "d22"),
    ("ind_d22_s123", "Independent SAC", 123, None, "d22"),
    ("ind_d22_s99", "Independent SAC", 99, None, "d22"),
    ("ind_d22_s777", "Independent SAC", 777, None, "d22"),
    ("ctde_d22_s42", "CTDE SAC", 42, None, "d22"),
    ("ctde_d22_s7", "CTDE SAC", 7, None, "d22"),
    ("pip_d22_s42", "PIP-SAC", 42, 0.0, "d22"),
    ("pip_d22_s7", "PIP-SAC", 7, 0.0, "d22"),
    ("pip_d22_s123", "PIP-SAC", 123, 0.0, "d22"),
    ("pip_d22_s99", "PIP-SAC", 99, 0.0, "d22"),
    ("pip_d22_s777", "PIP-SAC", 777, 0.0, "d22"),
    ("pip_d22_dp1", "PIP-SAC", 42, 1.0, "d22"),
    ("pip_d22_dp5", "PIP-SAC", 42, 5.0, "d22"),
    ("pip_d22_dp1_400", "PIP-SAC", 42, 1.0, "d22"),
    ("pip_d22_dp5_400", "PIP-SAC", 42, 5.0, "d22"),
    ("pip_d22_smooth_s42", "PIP-SAC smooth", 42, 0.0, "d22"),
    ("pip_d22_stab_s42", "PIP-SAC stab", 42, 0.0, "d22"),
    ("pip_d22_stab_s7", "PIP-SAC stab", 7, 0.0, "d22"),
    ("fed_d22_s42", "FedAvg-SAC", 42, None, "d22"),
    ("mpc_d22_s42", "SMPC-SAC", 42, None, "d22"),
    ("pip_d22_abl_pdn", "PIP no-price", 42, 1.0, "d22"),
    ("pip_d22_abl_tn", "PIP no-toll", 42, 1.0, "d22"),
    # moderate EV penetration (1.8) — sensitivity row
    ("ind_nc_s42", "Independent SAC", 42, None, "d18"),
    ("ind_nc_s7", "Independent SAC", 7, None, "d18"),
    ("ind_nc_s123", "Independent SAC", 123, None, "d18"),
    ("ctde_nc_s42", "CTDE SAC", 42, None, "d18"),
    ("ctde_nc_s7", "CTDE SAC", 7, None, "d18"),
    ("pip_nc_s42", "PIP-SAC", 42, 0.0, "d18"),
    ("pip_nc_s7", "PIP-SAC", 7, 0.0, "d18"),
    ("pip_nc_s123", "PIP-SAC", 123, 0.0, "d18"),
    ("pip_dp1", "PIP-SAC", 42, 1.0, "d18"),
    ("pip_dp5", "PIP-SAC", 42, 5.0, "d18"),
    # EV 2.4x + mu30 + queue $15 + VOT $10/h — headline (2026-08-05) —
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
    ("pip_d24hi_mod_s42", "PIP-SAC+mods", 42, 0.0, "d24hi"),
    ("pip_d24hi_mod_s7", "PIP-SAC+mods", 7, 0.0, "d24hi"),
    ("pip_d24hi_mod_s123", "PIP-SAC+mods", 123, 0.0, "d24hi"),
    ("pip_d24hi_mod_dp5", "PIP-SAC+mods", 42, 5.0, "d24hi"),
]
RESULT_DIR = "results"


import re

_EVAL_LINE = re.compile(
    r"ep\s+(\d+)\s+\|\s+train R=\s*([-\d.]+).*?"
    r"eval R=\s*([-\d.]+)\s+pdn=\s*([-\d.]+)\s+tn=\s*([-\d.]+).*?"
    r"vviol=\s*([\d.]+)\s+served=\s*(\d+)/\s*(\d+)\s+queue=\s*([\d.]+)")


def load_final(dirname):
    path = os.path.join(RESULT_DIR, dirname, "log.jsonl")
    if not os.path.exists(path):
        # fall back to the stdout .log (recovered runs whose dirs were
        # lost in cleanup)
        log = os.path.join(RESULT_DIR, dirname + ".log")
        rows = []
        if os.path.exists(log):
            with open(log) as f:
                for line in f:
                    m = _EVAL_LINE.search(line)
                    if m:
                        rows.append({
                            "episode": int(m.group(1)),
                            "eval_reward": float(m.group(3)),
                            "eval_r_pdn": float(m.group(4)),
                            "eval_r_tn": float(m.group(5)),
                            "eval_vviol": float(m.group(6)),
                            "eval_served": float(m.group(7)),
                            "eval_required": float(m.group(8)),
                            "eval_queue": float(m.group(9)),
                        })
        if not rows:
            return None
        last = rows[-1]
    else:
        rows = []
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if not rows:
            return None
        last = rows[-1]
    return {
        "episode": last.get("episode"),
        "eval_reward": last.get("eval_reward"),
        "eval_r_pdn": last.get("eval_r_pdn"),
        "eval_r_tn": last.get("eval_r_tn"),
        "vviol": last.get("eval_vviol"),
        "served": last.get("eval_served"),
        "required": last.get("eval_required"),
        "queue": last.get("eval_queue"),
        "ttt": last.get("eval_ttt"),
        "rounds": last.get("rounds"),
        "eps_per_exchange": last.get("priv_eps_per_exchange"),
        "eps_per_day": last.get("priv_eps_per_day"),
        "dp_scale": last.get("dp_scale"),
        "alpha_pdn": last.get("alpha_pdn"),
        "alpha_tn": last.get("alpha_tn"),
    }


def ttest(a, b):
    """Paired/independent t-test between two samples (Welch). Returns
    (t_stat, p_value)."""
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
    # Welch-Satterthwaite dof
    df = (va / a.size + vb / b.size) ** 2 / (
        (va / a.size) ** 2 / (a.size - 1) + (vb / b.size) ** 2 / (b.size - 1))
    # two-sided p via regularized incomplete beta (Student's t CDF)
    from scipy import stats
    p = 2 * stats.t.sf(abs(t), df)
    return t, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/series_summary.json")
    ap.add_argument("--wp", default="d22", choices=["d22", "d18", "d24hi"],
                    help="working point to aggregate statistics for")
    args = ap.parse_args()

    rows = []
    for name, method, seed, dp, _wp in RUNS:
        r = load_final(name)
        if r is None:
            print(f"[skip] {name}: no log.jsonl yet")
            continue
        r.update({"dir": name, "method": method, "seed": seed,
                  "dp_scale_arg": dp, "working_point": _wp})
        rows.append(r)

    print("=" * 110)
    print(f"{'run':<13}{'method':<16}{'seed':<6}{'dp':<6}"
          f"{'eval R':>11}{'r_pdn':>10}{'r_tn':>10}{'vviol':>8}"
          f"{'served%':>8}{'queue':>7}{'eps/query':>10}")
    print("-" * 110)
    for r in rows:
        served_frac = (r["served"] / r["required"] * 100
                       if r.get("served") and r.get("required") else float("nan"))
        print(f"{r['dir']:<13}{r['method']:<16}{str(r['seed']):<6}"
              f"{str(r['dp_scale_arg']):<6}{r['eval_reward']:>11.1f}"
              f"{r['eval_r_pdn'] if r['eval_r_pdn'] is not None else float('nan'):>10.1f}"
              f"{r['eval_r_tn'] if r['eval_r_tn'] is not None else float('nan'):>10.1f}"
              f"{r['vviol'] if r['vviol'] is not None else float('nan'):>8.1f}"
              f"{served_frac:>8.1f}"
              f"{r['queue'] if r['queue'] is not None else float('nan'):>7.1f}"
              f"{str(r['eps_per_exchange']):>10}")
    print("=" * 110)

    # per-method stats at the headline working point only (d22), keyed by
    # method + dp variant (the d18 rows are a sensitivity reference)
    def key(r):
        k = r["method"]
        if r["method"] == "PIP-SAC" and r["dp_scale_arg"] is not None:
            k = f"PIP-SAC(dp={r['dp_scale_arg']:g})"
        return k

    by_method = {}
    seed_map = {}
    for r in rows:
        if r.get("working_point") not in (None, args.wp):
            continue
        k = key(r)
        by_method.setdefault(k, []).append(r["eval_reward"])
        seed_map.setdefault(k, {}).setdefault(str(r["seed"]), []).append(
            r["eval_reward"])
    stats_ = {}
    for m, v in by_method.items():
        v = np.asarray(v, dtype=float)
        stats_[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                     "n": int(v.size), "values": [float(x) for x in v]}
        print(f"{m:<20} mean={v.mean():9.1f}  std={v.std(ddof=1):7.1f}  n={v.size}")

    def paired_ttest(a_key, b_key):
        """Paired t-test over shared seeds (same-seed pairs)."""
        a = seed_map.get(a_key, {})
        b = seed_map.get(b_key, {})
        shared = sorted(set(a) & set(b))
        if len(shared) < 2:
            return None, None
        diffs = np.array([a[s][0] - b[s][0] for s in shared], dtype=float)
        n = diffs.size
        md, sd = diffs.mean(), diffs.std(ddof=1)
        if sd == 0:
            return None, None
        t = md / (sd / np.sqrt(n))
        from scipy import stats as ss
        p = 2 * ss.t.sf(abs(t), n - 1)
        return t, p

    # headline comparisons (paired where seeds align)
    tests = {}
    headline = [("Independent SAC", "PIP-SAC(dp=0)"),
                ("PIP-SAC(dp=0)", "CTDE SAC"),
                ("Independent SAC", "CTDE SAC"),
                ("PIP-SAC(dp=0)", "FedAvg-SAC"),
                ("PIP-SAC(dp=0)", "SMPC-SAC"),
                ("PIP-SAC(dp=0)", "PIP-SAC(dp=1)")]
    for a, b in headline:
        if a not in stats_ or b not in stats_:
            continue
        t, p = paired_ttest(a, b)
        mode = "paired"
        if t is None:
            t, p = ttest(stats_[a]["values"], stats_[b]["values"])
            mode = "welch"
        tests[f"{a} vs {b}"] = {"t": t, "p": p, "mode": mode}
        if t is not None:
            print(f"t-test {a} vs {b} ({mode}): t={t:.3f} p={p:.4f} "
                  f"({'significant' if p < 0.05 else 'n.s.'})")

    with open(args.json, "w") as f:
        json.dump({"runs": rows, "stats": stats_, "t_tests": tests}, f, indent=2)
    print(f"summary -> {args.json}")


if __name__ == "__main__":
    main()
