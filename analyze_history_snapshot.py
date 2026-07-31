"""
Quick analysis for training_history.json stability issues.

Usage:
  python analyze_history_snapshot.py --exp e:/FL-SAC/experiments/comparison_20260201_234246
"""

import argparse
import json
from pathlib import Path


def load_history(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def rolling_mean(x, w: int):
    if len(x) < w:
        return None
    return sum(x[-w:]) / w


def summarize(name: str, hist: list, episode_len: int = 96):
    rets = [float(ep.get("episode_return", 0.0)) for ep in hist]
    avgs = [float(ep.get("avg_reward", 0.0)) for ep in hist]
    n = len(rets)
    imin = min(range(n), key=rets.__getitem__)
    imax = max(range(n), key=rets.__getitem__)
    worst_i = min(range(1, n), key=lambda i: rets[i] - rets[i - 1]) if n > 1 else None

    print(f"== {name} ==")
    print(f"episodes: {n}")
    print(f"return min: {rets[imin]:.4f} at ep {imin+1}")
    print(f"return max: {rets[imax]:.4f} at ep {imax+1}")
    if worst_i is not None:
        print(
            f"worst delta: {(rets[worst_i]-rets[worst_i-1]):.4f} at ep {worst_i+1} (from prev)"
        )
    print(f"last50 mean return: {rolling_mean(rets, 50)}")
    print(f"last50 mean avg_reward: {rolling_mean(avgs, 50)}")
    if n:
        ar = avgs[-1]
        er = rets[-1]
        ratio = (er / (ar * episode_len)) if ar else None
        print(f"last: avg_reward={ar:.6f} episode_return={er:.4f} ratio_er_over_ar*len={ratio}")
    return rets


def print_window(hist: list, center_ep_1idx: int, radius: int = 2):
    keys = [
        "episode_return",
        "avg_reward",
        "total_charging_revenue",
        "total_congestion_cost",
        "total_local_gen_cost",
        "total_grid_purchase_cost",
        "total_carbon_cost",
        "total_voltage_violation",
        "avg_alpha",
        "avg_actor_loss",
        "avg_critic_loss",
    ]
    start = max(1, center_ep_1idx - radius)
    end = min(len(hist), center_ep_1idx + radius)
    for ep_idx in range(start, end + 1):
        ep = hist[ep_idx - 1]
        print(f"\nEP {ep_idx}")
        for k in keys:
            if k in ep:
                print(f"  {k}: {ep[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, required=True, help="experiment dir containing vfl/ctde/independent")
    ap.add_argument("--episode-len", type=int, default=96)
    args = ap.parse_args()

    base = Path(args.exp)
    paths = {
        "vfl": base / "vfl" / "training_history.json",
        "ctde": base / "ctde" / "training_history.json",
        "independent": base / "independent" / "training_history.json",
    }

    loaded = {}
    for name, p in paths.items():
        if p.exists():
            loaded[name] = load_history(p)
        else:
            print(f"missing: {p}")

    for name, hist in loaded.items():
        summarize(name, hist, episode_len=args.episode_len)

    if "vfl" in loaded:
        hist = loaded["vfl"]
        rets = [float(ep.get("episode_return", 0.0)) for ep in hist]
        if len(rets) > 1:
            worst_i = min(range(1, len(rets)), key=lambda i: rets[i] - rets[i - 1])
            print("\n=== VFL worst-drop window ===")
            print(f"worst drop occurs at ep {worst_i+1}, delta={(rets[worst_i]-rets[worst_i-1]):.4f}")
            print_window(hist, worst_i + 1, radius=3)

        # first time crossing thresholds after 900/1000
        def first_below(start_ep, thresh):
            for i in range(start_ep - 1, len(rets)):
                if rets[i] < thresh:
                    return i + 1, rets[i]
            return None

        for start_ep, thresh in [(900, 200.0), (1000, 250.0)]:
            res = first_below(start_ep, thresh)
            print(f"\nfirst <{thresh:g} after ep{start_ep}: {res}")


if __name__ == "__main__":
    main()

