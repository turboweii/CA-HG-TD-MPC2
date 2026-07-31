"""
Follow-up: run VFL-SAC-New in the same batch as the optimized experiments.
This ensures a fair same-batch comparison with CTDE baselines.

Run AFTER run_optimized_experiments.py finishes.
Saves results into the same experiment directory.
"""

import os
import sys
import json
import yaml
import copy
import glob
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
    improvement = final_avg - first_10
    print(f"  {label}:")
    print(f"    final_avg = {final_avg:.2f} +/- {final_std:.2f}")
    print(f"    max = {max_ret:.2f}, improvement = {improvement:+.2f}")
    return {
        "final_avg": final_avg,
        "final_std": final_std,
        "max_return": max_ret,
        "first_10_avg": first_10,
        "improvement": improvement,
    }


def find_optimized_dir():
    """Find the most recent optimized_* experiment directory."""
    pattern = os.path.join("experiments", "optimized_*")
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        raise FileNotFoundError("No optimized_* experiment directory found. Run run_optimized_experiments.py first.")
    return dirs[-1]


def main():
    base_dir = find_optimized_dir()
    print(f"Found experiment directory: {base_dir}")

    summary_path = os.path.join(base_dir, "all_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
        print(f"Loaded existing summary with {len(summary)} entries")
    else:
        summary = {}

    base_config = load_config()
    device = "cuda"
    EPISODES = 2500

    # VFL-SAC-New (bilinear, K=20, r=4) - the proposed method
    print(f"\n{'#'*60}")
    print(f"# VFL-SAC-New (bilinear, K=20, r=4)")
    print(f"{'#'*60}")

    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    exp_dir = os.path.join(base_dir, "VFL-SAC-New")
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    env = CoupledEnvironment("data", cfg)
    trainer = SACTrainerNew(env, cfg, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=EPISODES, save_interval=500)
    trainer.save_checkpoint(os.path.join(exp_dir, "final_checkpoint.pt"))

    with open(os.path.join(exp_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)

    stats = compute_stats(history, "VFL-SAC-New (bilinear, K=20, r=4)")
    summary["VFL-SAC-New"] = stats

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print combined comparison
    print("\n" + "=" * 60)
    print("COMBINED RESULTS (same batch)")
    print("=" * 60)
    print(f"\n{'Method':<28} {'Final Avg':>10} {'Std':>8}")
    print("-" * 48)
    display_order = ["CTDE-SAC", "CTDE-TD3", "CTDE-DDPG", "CTDE-PPO",
                     "VFL-SAC-New", "VFL-SAC-Old", "Independent",
                     "E3_r1", "E3_r2", "E3_r8"]
    for k in display_order:
        if k in summary:
            s = summary[k]
            print(f"  {k:<26} {s['final_avg']:>10.2f} {s['final_std']:>8.2f}")

    if "CTDE-SAC" in summary and "VFL-SAC-New" in summary:
        ctde = summary["CTDE-SAC"]["final_avg"]
        vfl = summary["VFL-SAC-New"]["final_avg"]
        gap = (ctde - vfl) / abs(ctde) * 100
        print(f"\n  Same-batch gap: CTDE-SAC vs VFL-SAC-New = {gap:+.2f}%")

    print(f"\nUpdated summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
