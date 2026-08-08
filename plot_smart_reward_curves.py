"""Paper-style multi-seed learning curves for the stochastic-day experiment.

The plotted metric is held-out daily welfare improvement relative to a neutral
zero-control policy.  Raw training returns are intentionally not compared:
each seed sees a different stochastic day, so the paired neutral subtraction
is the meaningful, policy-invariant quantity.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS = {
    "Independent (local objectives)": {
        42: "results/smart_final_indlocal_s42/log.jsonl",
        7: "results/smart_final_indlocal_s7/log.jsonl",
        123: "results/smart_final_indlocal_s123/log.jsonl",
    },
    "Full-information CTDE": {
        42: ("results/smart_final_ctde_s42/log.jsonl",
             "results/smart_v6_ctde_s42/log.jsonl"),
        7: "results/smart_final_ctde_s7/log.jsonl",
        123: "results/smart_final_ctde_s123/log.jsonl",
    },
}

ABLATION = {
    "Independent (shared reward; n=1)":
        "results/smart_v6_ind_s42/log.jsonl",
}

STYLE = {
    "Independent (local objectives)": ("#d55e00", "o"),
    "Full-information CTDE": ("#009e73", "^"),
}


def read_curve(path):
    curve = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            ep = row.get("episode")
            value = row.get("eval_dW_cost")
            if ep is not None and value is not None and ep <= 35:
                curve[int(ep)] = float(value)
    return curve


def resolve_path(path_or_candidates):
    if isinstance(path_or_candidates, str):
        return path_or_candidates
    for path in path_or_candidates:
        if os.path.exists(path):
            return path
    return path_or_candidates[0]


def aggregate(seed_paths):
    curves = {seed: read_curve(resolve_path(path))
              for seed, path in seed_paths.items()}
    common_eps = sorted(set.intersection(*(set(c) for c in curves.values())))
    values = np.asarray([
        [curves[seed][ep] for ep in common_eps]
        for seed in sorted(curves)
    ], dtype=float)
    return np.asarray(common_eps), values, curves


def ci95(mean, std, n):
    # Student-t 97.5% critical values for the sample sizes used here.
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return tcrit * std / np.sqrt(n)


def main():
    missing = [resolve_path(path) for paths in RUNS.values()
               for path in paths.values() if not os.path.exists(resolve_path(path))]
    if missing:
        raise FileNotFoundError("Missing completed runs: " + ", ".join(missing))

    fig, (ax, ax_summary) = plt.subplots(
        1, 2, figsize=(12.4, 5.1), gridspec_kw={"width_ratios": [2.25, 1]})
    stats = {
        "metric": "held-out eval welfare improvement vs neutral [k$/day]",
        "curve_band": "mean +/- one sample standard deviation across 3 seeds",
        "final_window": "per-seed mean over episodes 25, 30 and 35",
        "methods": {},
    }

    final_groups = []
    final_labels = []
    final_colors = []
    for label, seed_paths in RUNS.items():
        eps, values, curves = aggregate(seed_paths)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1)
        color, marker = STYLE[label]
        ax.plot(eps, mean, color=color, marker=marker, markersize=4.5,
                linewidth=2.1, label=label)
        ax.fill_between(eps, mean - std, mean + std, color=color, alpha=0.16,
                        linewidth=0)

        final = np.asarray([
            np.mean([curve[ep] for ep in (25, 30, 35)])
            for _, curve in sorted(curves.items())
        ])
        mean_final = float(final.mean())
        std_final = float(final.std(ddof=1))
        stats["methods"][label] = {
            "seeds": sorted(seed_paths),
            "episodes": eps.tolist(),
            "curve_mean": mean.tolist(),
            "curve_std": std.tolist(),
            "final_window_per_seed": final.tolist(),
            "final_window_mean": mean_final,
            "final_window_std": std_final,
            "final_window_ci95_halfwidth": float(
                ci95(mean_final, std_final, len(final))),
        }
        final_groups.append(final)
        final_labels.append(label)
        final_colors.append(color)

    for label, path in ABLATION.items():
        if not os.path.exists(path):
            continue
        curve = read_curve(path)
        eps = np.asarray(sorted(curve))
        values = np.asarray([curve[ep] for ep in eps])
        ax.plot(eps, values, color="#666666", linestyle="--", linewidth=1.6,
                marker="D", markersize=3.8, label=label, alpha=0.9)
        final = float(np.mean([curve[ep] for ep in (25, 30, 35)]))
        stats["methods"][label] = {
            "seeds": [42],
            "final_window_per_seed": [final],
            "final_window_mean": final,
            "warning": "single-seed diagnostic; not a headline comparison",
        }

    ax.axhline(0, color="#333333", linewidth=1.0, linestyle=":")
    ax.axvline(1000 / 96, color="#777777", linewidth=1.0, linestyle=":")
    ax.axvline(2000 / 96, color="#777777", linewidth=1.0, linestyle="--")
    ax.text(1000 / 96 + 0.35, ax.get_ylim()[0] * 0.92,
            "critic starts", color="#666666", fontsize=8, rotation=90,
            va="bottom")
    ax.text(2000 / 96 + 0.35, ax.get_ylim()[0] * 0.92,
            "actors start", color="#666666", fontsize=8, rotation=90,
            va="bottom")
    ax.set_xlabel("Training episode (one sampled day per episode)")
    ax.set_ylabel("Held-out Δ welfare vs neutral [k$/day]"
                  "\n(higher is better)")
    ax.set_title("(a) Learning on stochastic days")
    ax.grid(alpha=0.22)
    ax.legend(loc="best", frameon=True, framealpha=0.93, fontsize=8.5)

    xpos = np.arange(len(final_groups))
    rng = np.random.default_rng(20260807)
    for i, (vals, color) in enumerate(zip(final_groups, final_colors)):
        jitter = rng.uniform(-0.09, 0.09, size=len(vals))
        ax_summary.scatter(np.full(len(vals), i) + jitter, vals, color=color,
                           edgecolor="white", linewidth=0.7, s=46, zorder=3)
        mean = vals.mean()
        std = vals.std(ddof=1)
        ax_summary.errorbar(i, mean, yerr=ci95(mean, std, len(vals)),
                            fmt="_", markersize=18, markeredgewidth=2.3,
                            color="#1a1a1a", capsize=5, linewidth=1.5, zorder=2)
    ax_summary.axhline(0, color="#333333", linewidth=1.0, linestyle=":")
    ax_summary.set_xticks(xpos)
    ax_summary.set_xticklabels(["Independent\n(local)", "CTDE"])
    ax_summary.set_ylabel("Final-window Δ welfare [k$/day]")
    ax_summary.set_title("(b) Episodes 25–35\npoints: seeds; bars: 95% CI")
    ax_summary.grid(axis="y", alpha=0.22)

    fig.suptitle("IEEE-141 PDN / 50-node TN: three-seed held-out evaluation",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/paper_reward_curves_smart_d30.png",
                dpi=300, bbox_inches="tight")
    fig.savefig("results/paper_reward_curves_smart_d30.pdf",
                bbox_inches="tight")
    with open("results/paper_reward_curves_smart_d30_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
