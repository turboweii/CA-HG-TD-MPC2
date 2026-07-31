"""
Run all remaining experiments with OLD environment parameters.
Uses config_old_env.yaml (lambda_time=0.1, no capacity_scale).

Already completed (from fair_comparison):
  - CTDE-SAC 2500 eps: $1495.24
  - VFL-SAC-New (bilinear K=20) 2500 eps: $1467.06
  - Independent-SAC 2500 eps: $1362.73

This script runs the 7 missing experiments (all 2500 eps):
  Main comparison:
    1. CTDE-TD3
    2. CTDE-DDPG
    3. CTDE-PPO
    4. VFL-SAC-Old (DP embedding fusion)
  E1 K sensitivity (long-range):
    5. K=5
    6. K=100
  E2 Mixer (long-range):
    7. MLP mixer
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
from src.training.sac_trainer import SACTrainer
from src.training.ctde_trainer import CTDESACTrainer
from src.training.ctde_td3_trainer import CTDETD3Trainer
from src.training.ctde_ddpg_trainer import CTDEDDPGTrainer
from src.training.ctde_ppo_trainer import CTDEPPOTrainer
from src.training.independent_trainer import IndependentSACTrainer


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
    print(f"  {label}: final_avg={final_avg:.2f} +/- {final_std:.2f}, max={max_ret:.2f}")
    return {
        "final_avg": final_avg,
        "final_std": final_std,
        "max_return": max_ret,
        "first_10_avg": float(np.mean(returns[:10])),
    }


def run_experiment(config, exp_dir, episodes, label, trainer_cls, device="cuda"):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Episodes: {episodes}, Dir: {exp_dir}")
    print(f"{'='*60}")

    os.makedirs(exp_dir, exist_ok=True)
    cfg = copy.deepcopy(config)

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    env = CoupledEnvironment("data", cfg)
    trainer = trainer_cls(env, cfg, device=device, log_dir=exp_dir)

    train_kwargs = {"num_episodes": episodes}
    if trainer_cls in (SACTrainerNew, SACTrainer):
        train_kwargs["save_interval"] = 999999
    history = trainer.train(**train_kwargs)

    trainer.save_checkpoint(os.path.join(exp_dir, "final_checkpoint.pt"))

    with open(os.path.join(exp_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)

    stats = compute_stats(history, label)
    return history, stats


def main():
    base_config = load_config()
    device = "cuda"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join("experiments", f"full_remaining_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    EPISODES = 2500
    summary = {}

    # Include previous fair_comparison results for completeness
    summary["ctde_sac"] = {"final_avg": 1495.24, "final_std": 1.08,
                           "max_return": 1498.19, "first_10_avg": 1366.14,
                           "source": "fair_comparison_20260516"}
    summary["vfl_new_bilinear_K20"] = {"final_avg": 1467.06, "final_std": 10.75,
                                        "max_return": 1481.50, "first_10_avg": 1359.61,
                                        "source": "fair_comparison_20260516"}
    summary["independent_sac"] = {"final_avg": 1362.73, "final_std": 4.11,
                                   "max_return": 1408.04, "first_10_avg": 1360.63,
                                   "source": "fair_comparison_20260516"}

    # ================================================================
    # 1. CTDE-TD3 (2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [1/7] CTDE-TD3")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    _, stats = run_experiment(cfg, os.path.join(base_dir, "ctde_td3"),
                              EPISODES, "CTDE-TD3", CTDETD3Trainer, device)
    summary["ctde_td3"] = stats

    # ================================================================
    # 2. CTDE-DDPG (2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [2/7] CTDE-DDPG")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    _, stats = run_experiment(cfg, os.path.join(base_dir, "ctde_ddpg"),
                              EPISODES, "CTDE-DDPG", CTDEDDPGTrainer, device)
    summary["ctde_ddpg"] = stats

    # ================================================================
    # 3. CTDE-PPO (2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [3/7] CTDE-PPO")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    _, stats = run_experiment(cfg, os.path.join(base_dir, "ctde_ppo"),
                              EPISODES, "CTDE-PPO", CTDEPPOTrainer, device)
    summary["ctde_ppo"] = stats

    # ================================================================
    # 4. VFL-SAC-Old (DP embedding fusion, 2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [4/7] VFL-SAC-Old (DP embedding)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    _, stats = run_experiment(cfg, os.path.join(base_dir, "vfl_old"),
                              EPISODES, "VFL-SAC-Old (DP)", SACTrainer, device)
    summary["vfl_old"] = stats

    # ================================================================
    # 5. E1: K=5 (long-range, 2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [5/7] E1: K=5 (long-range)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["sync_interval"] = 5
    _, stats = run_experiment(cfg, os.path.join(base_dir, "E1_K5"),
                              EPISODES, "E1: VFL-SAC-New K=5", SACTrainerNew, device)
    summary["E1_K5"] = stats

    # ================================================================
    # 6. E1: K=100 (long-range, 2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [6/7] E1: K=100 (long-range)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["sync_interval"] = 100
    _, stats = run_experiment(cfg, os.path.join(base_dir, "E1_K100"),
                              EPISODES, "E1: VFL-SAC-New K=100", SACTrainerNew, device)
    summary["E1_K100"] = stats

    # ================================================================
    # 7. E2: MLP mixer (long-range, 2500 eps)
    # ================================================================
    print("\n" + "#" * 60)
    print("# [7/7] E2: MLP mixer (long-range)")
    print("#" * 60)
    cfg = copy.deepcopy(base_config)
    cfg["training"]["total_episodes"] = EPISODES
    cfg["federated_new"]["mixing_type"] = "mlp"
    _, stats = run_experiment(cfg, os.path.join(base_dir, "E2_mlp"),
                              EPISODES, "E2: VFL-SAC-New MLP mixer", SACTrainerNew, device)
    summary["E2_mlp"] = stats

    # ================================================================
    # Final summary
    # ================================================================
    with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("ALL 7 EXPERIMENTS COMPLETED")
    print("=" * 60)

    print("\n--- Full Results (including previous fair_comparison) ---")
    print(f"\n{'Method':<35} {'Final Avg':>10} {'Std':>8} {'Max':>10}")
    print("-" * 65)
    order = ["ctde_sac", "ctde_td3", "ctde_ddpg", "ctde_ppo",
             "vfl_new_bilinear_K20", "vfl_old", "independent_sac",
             "E1_K5", "E1_K100", "E2_mlp"]
    for k in order:
        if k in summary:
            s = summary[k]
            src = f" [{s.get('source','')}]" if 'source' in s else ""
            print(f"  {k:<33} {s['final_avg']:>10.2f} {s['final_std']:>8.2f} {s['max_return']:>10.2f}{src}")

    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
