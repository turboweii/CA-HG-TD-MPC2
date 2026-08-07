"""Plot the PIP-SAC comparison series: learning curves, final bars with
error bars, privacy-utility curve, reward breakdown. Requires the series to
be complete (or partially — plots whatever exists).

Usage: python plot_series.py [--out results]
"""
import argparse
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    ("fed_d22_s42", "FedAvg-SAC", 42, None, "d22"),
    ("mpc_d22_s42", "SMPC-SAC", 42, None, "d22"),
    ("pip_d22_abl_pdn", "PIP no-toll", 42, 1.0, "d22"),
    ("pip_d22_abl_tn", "PIP no-price", 42, 1.0, "d22"),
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
    # EV 2.4x + mu30 + queue $15 + VOT $10 — headline (2026-08) —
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
COLORS = {"Independent SAC": "#d62728", "CTDE SAC": "#2ca02c",
          "PIP-SAC": "#1f77b4", "FedAvg-SAC": "#ff7f0e",
          "SMPC-SAC": "#9467bd", "PIP no-toll": "#8c564b",
          "PIP no-price": "#e377c2", "PIP-SAC+mods": "#17becf"}
MARKERS = {"Independent SAC": "s", "CTDE SAC": "^", "PIP-SAC": "o",
           "FedAvg-SAC": "D", "SMPC-SAC": "v", "PIP no-toll": "x",
           "PIP no-price": "x", "PIP-SAC+mods": "*"}


def load_curve(dirname):
    path = os.path.join("results", dirname, "log.jsonl")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        return None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--wp", default="d24hi", choices=["d22", "d18", "d24hi"],
                    help="working point to plot (filters RUNS)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = [r for r in RUNS if r[4] == args.wp]
    curves = {name: load_curve(name) for name, _, _, _, _ in runs}
    curves = {k: v for k, v in curves.items() if v}
    suffix = f"_{args.wp}"

    # ---- learning curves (per-method, per-seed) ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, method, seed, dp, _wp in runs:
        rows = curves.get(name)
        if not rows:
            continue
        eps = [r["episode"] for r in rows]
        vals = [r["eval_reward"] for r in rows]
        lbl = f"{method}" + (f" (s{seed})" if seed else "")
        ax.plot(eps, vals, marker=MARKERS.get(method, "o"), ms=3, lw=1.3,
                color=COLORS.get(method, "#333333"), alpha=0.9, label=lbl)
    NEUTRAL = {"d18": -57116.2, "d22": -69976.9, "d24hi": -147525.6}
    if args.wp in NEUTRAL:
        ax.axhline(NEUTRAL[args.wp], color="gray", ls="--", lw=1,
                   label=f"NEUTRAL {NEUTRAL[args.wp]:,.0f}")
    ax.set_xlabel("episode"); ax.set_ylabel("eval reward (system cost, $)")
    ax.set_title(f"PIP-SAC comparison ({args.wp}): eval system cost vs episode")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"series_learning_curves{suffix}.png"),
                dpi=150)
    plt.close(fig)

    # ---- final bar chart with per-method mean ± std ----
    finals = {}
    for name, method, seed, dp, _wp in runs:
        rows = curves.get(name)
        if not rows:
            continue
        finals.setdefault(method, []).append(rows[-1]["eval_reward"])
    fig, ax = plt.subplots(figsize=(8, 5))
    if "Independent SAC" in finals and "CTDE SAC" in finals and "PIP-SAC" in finals:
        order = ["Independent SAC", "PIP-SAC", "CTDE SAC"]
        means = [np.mean(finals[m]) for m in order]
        stds = [np.std(finals[m], ddof=1) if len(finals[m]) > 1 else 0.0
                for m in order]
        colors = [COLORS[m] for m in order]
        x = np.arange(len(order))
        bars = ax.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.85,
                      edgecolor="black", lw=0.5)
        ax.axhline(NEUTRAL.get(args.wp, -57116.2), color="gray", ls="--", lw=1,
                   label="NEUTRAL")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{m:,.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=10)
        ax.set_ylabel("final eval reward (system cost, $)")
        ax.set_title(f"Final performance ({args.wp}, mean ± std over seeds)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"series_final_bars{suffix}.png"),
                    dpi=150)
    plt.close(fig)

    # ---- privacy-utility curve (dp_scale 0 / 1 / 5) ----
    dp_pts = []
    for name, method, seed, dp, _wp in runs:
        rows = curves.get(name)
        if rows is None or dp is None:
            continue
        last = rows[-1]
        dp_pts.append((dp, last["eval_reward"],
                       last.get("priv_eps_per_exchange")))
    if dp_pts:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        dp_pts.sort()
        xs = [p[0] for p in dp_pts]
        ys = [p[1] for p in dp_pts]
        ax.plot(xs, ys, "o-", color=COLORS["PIP-SAC"], lw=1.8, ms=6)
        for p in dp_pts:
            eps = p[2] if p[2] is not None and p[2] < 1e6 else "∞"
            label = f"ε={eps}/query" if eps != "∞" else "no DP"
            ax.annotate(label, (p[0], p[1]),
                        textcoords="offset points", xytext=(6, -12), fontsize=8)
        ax.set_xlabel("DP noise scale × (physics-calibrated σ)")
        ax.set_ylabel("final eval reward")
        ax.set_title("Privacy–utility trade-off (PIP-SAC)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "series_privacy_utility.png"), dpi=150)
        plt.close(fig)

    # ---- reward breakdown (final, pdn vs tn) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [n for n, *_ in runs if n in curves]
    if names:
        width = 0.38
        pdn = [curves[n][-1].get("eval_r_pdn", 0) for n in names]
        tn = [curves[n][-1].get("eval_r_tn", 0) for n in names]
        x = np.arange(len(names))
        ax.bar(x - width / 2, pdn, width, label="r_pdn", color="#ff9896",
               edgecolor="black", lw=0.4)
        ax.bar(x + width / 2, tn, width, label="r_tn", color="#aec7e8",
               edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("reward component")
        ax.set_title("Final reward breakdown: PDN (grid) vs TN (traffic)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "series_breakdown.png"), dpi=150)
    plt.close(fig)
    print("plots written to", args.out)


if __name__ == "__main__":
    main()
