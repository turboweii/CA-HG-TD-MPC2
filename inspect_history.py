import json, os, sys
import numpy as np

base = sys.argv[1] if len(sys.argv) > 1 else "experiments/optimized_20260519_132008"
methods = sys.argv[2:] if len(sys.argv) > 2 else ["Independent", "CTDE-SAC", "VFL-SAC-New", "CTDE-TD3"]

for m in methods:
    path = os.path.join(base, m, "training_history.json")
    if not os.path.exists(path):
        print(f"[skip] {path} not found"); continue
    with open(path, "r") as f:
        hist = json.load(f)
    rets = np.array([ep.get("episode_return", np.nan) for ep in hist], dtype=float)
    n = len(rets)
    first10 = rets[:10].mean()
    last10 = rets[-max(1, n // 10):].mean()
    # sparse trajectory
    idx = np.linspace(0, n - 1, 9).astype(int)
    traj = ", ".join(f"e{i}:{rets[i]:.1f}" for i in idx)
    print(f"\n=== {m}  (episodes={n}) ===")
    print(f"  social episode_return: first10={first10:.2f}  last10%={last10:.2f}  "
          f"improvement={last10-first10:+.2f}  min={rets.min():.1f} max={rets.max():.1f}")
    print(f"  trajectory: {traj}")
    # local (per-operator) returns, if present (diagnoses whether agents learned their OWN objective)
    for key in ("pdn_episode_return", "tn_episode_return"):
        if key in hist[0]:
            v = np.array([ep.get(key, np.nan) for ep in hist], dtype=float)
            print(f"  {key}: first10={v[:10].mean():.2f}  last10%={v[-max(1,n//10):].mean():.2f}  "
                  f"improvement={v[-max(1,n//10):].mean()-v[:10].mean():+.2f}")
    # did updates actually happen / change? look at per-episode mean losses if logged
    def epmean(ep, k):
        a = ep.get(k, [])
        return float(np.mean(a)) if isinstance(a, list) and len(a) else np.nan
    for key in ("pdn_actor_losses", "pdn_critic_losses", "pdn_alphas",
                "tn_actor_losses", "tn_critic_losses"):
        if key in hist[0]:
            # find first post-warmup episode that actually has losses logged
            series = np.array([epmean(ep, key) for ep in hist], dtype=float)
            valid = series[~np.isnan(series)]
            if len(valid):
                print(f"  {key}: n_eps_with_updates={len(valid)}  "
                      f"first={valid[0]:.4f}  last={valid[-1]:.4f}  "
                      f"min={valid.min():.4f} max={valid.max():.4f}")
