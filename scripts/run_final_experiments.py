"""
Final experiments: VFL-SAC-New + E1/E2 ablations.
Config matches original paper EXACTLY: lambda_time=0.1, no capacity_scale,
NO LR scheduler, warmup=80000, gamma=0.99, 2500 episodes.

Original baselines (kept as-is from initial submission):
  CTDE-DDPG: $1340    CTDE-TD3: $1330    CTDE-SAC: $1322
  CTDE-PPO:  $1265    VFL-SAC(DP): $1305  Independent: $1190

New experiments (this script):
  1. VFL-SAC-New (bilinear K=20)  — main comparison
  2. E1: K=5                      — sync interval sensitivity
  3. E1: K=100                    — sync interval sensitivity
  4. E2: MLP mixer                — mixer ablation (bilinear = run #1)
"""

import os
import sys
import json
import yaml
import copy
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


def to_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_serializable(x) for x in obj]
    return obj


def load_config(path="config/config_old_env.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_stats(history, label=""):
    returns = [ep["episode_return"] for ep in history]
    final_n = max(10, len(returns) // 10)
    final_avg = float(np.mean(returns[-final_n:]))
    final_std = float(np.std(returns[-final_n:]))
    max_ret = float(np.max(returns))
    first_10 = float(np.mean(returns[:10]))
    print(f"  {label}:")
    print(f"    final_avg = {final_avg:.2f} +/- {final_std:.2f}")
    print(f"    max       = {max_ret:.2f}")
    return {
        "final_avg": final_avg,
        "final_std": final_std,
        "max_return": max_ret,
        "first_10_avg": first_10,
    }


def run_one(config, exp_dir, episodes, label, device="cuda"):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Episodes: {episodes}")
    print(f"  use_lr_scheduler: {config.get('sac',{}).get('use_lr_scheduler', False)}")
    print(f"  mixing_type: {config.get('federated_new',{}).get('mixing_type','?')}")
    print(f"  sync_interval: {config.get('federated_new',{}).get('sync_interval','?')}")
    print(f"{'='*60}")

    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    env = CoupledEnvironment("data", config)
    trainer = SACTrainerNew(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes, save_interval=500)

    trainer.save_checkpoint(os.path.join(exp_dir, "final_checkpoint.pt"))

    with open(os.path.join(exp_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)

    stats = compute_stats(history, label)
    return stats


def main():
    base_config = load_config()
    device = "cuda"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join("experiments", f"final_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    EPISODES = 2500
    summary = {}

    # Pre-fill original baselines for reference
    summary["_baselines"] = {
        "CTDE-DDPG": 1340, "CTDE-TD3": 1330, "CTDE-SAC": 1322,
        "CTDE-PPO": 1265, "VFL-SAC-Old(DP)": 1305, "Independent": 1190,
        "note": "From original submission, unchanged"
    }

    # [1/4] VFL-SAC-New: bilinear mixer, K=20 (the proposed method)
    print("\n" + "#" * 60)
    print("# [1/4] VFL-SAC-New (bilinear, K=20) — Main Method")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    stats = run_one(cfg, os.path.join(base_dir, "vfl_new_bilinear_K20"),
                    EPISODES, "VFL-SAC-New (bilinear, K=20)", device)
    summary["vfl_new_bilinear_K20"] = stats

    # [2/4] E1: K=5
    print("\n" + "#" * 60)
    print("# [2/4] E1: K=5 (sync interval sensitivity)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["sync_interval"] = 5
    stats = run_one(cfg, os.path.join(base_dir, "E1_K5"),
                    EPISODES, "E1: K=5", device)
    summary["E1_K5"] = stats

    # [3/4] E1: K=100
    print("\n" + "#" * 60)
    print("# [3/4] E1: K=100 (sync interval sensitivity)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["sync_interval"] = 100
    stats = run_one(cfg, os.path.join(base_dir, "E1_K100"),
                    EPISODES, "E1: K=100", device)
    summary["E1_K100"] = stats

    # [4/4] E2: MLP mixer (bilinear is run #1)
    print("\n" + "#" * 60)
    print("# [4/4] E2: MLP mixer (mixer ablation)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["mixing_type"] = "mlp"
    stats = run_one(cfg, os.path.join(base_dir, "E2_mlp"),
                    EPISODES, "E2: MLP mixer", device)
    summary["E2_mlp"] = stats

    # Save summary
    with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print final table
    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 65)
    print(f"\n{'Method':<35} {'Final Avg':>10} {'Std':>8} {'Max':>10}")
    print("-" * 65)
    print("  --- Original baselines (unchanged) ---")
    for name, val in summary["_baselines"].items():
        if name != "note":
            print(f"  {name:<33} {val:>10}")
    print("  --- New experiments ---")
    for k in ["vfl_new_bilinear_K20", "E1_K5", "E1_K100", "E2_mlp"]:
        if k in summary:
            s = summary[k]
            print(f"  {k:<33} {s['final_avg']:>10.2f} {s['final_std']:>8.2f} {s['max_return']:>10.2f}")

    # Performance gap analysis
    ctde_sac = 1322
    vfl_new = summary["vfl_new_bilinear_K20"]["final_avg"]
    gap = (ctde_sac - vfl_new) / abs(ctde_sac) * 100 if ctde_sac != 0 else 0
    print(f"\n  VFL-SAC-New vs CTDE-SAC gap: {gap:.2f}%")
    print(f"  VFL-SAC-New vs VFL-SAC-Old improvement: "
          f"{(vfl_new - 1305) / 1305 * 100:.2f}%")

    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
