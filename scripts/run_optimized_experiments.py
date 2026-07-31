"""
Optimized experiment batch: 6 baselines + E3 (bilinear rank ablation).

Already completed (from run_final_experiments.py, final_20260518_221221):
  - VFL-SAC-New (bilinear, K=20, r=4): $1451.58
  - E1 K=5:   $1416.44
  - E1 K=100: $1344.01
  - E2 MLP:   $1390.03

This script runs:
  [1-6] 6 baselines (2500 episodes each):
    1. CTDE-SAC
    2. CTDE-TD3
    3. CTDE-DDPG
    4. CTDE-PPO
    5. VFL-SAC-Old (DP)
    6. Independent-SAC
  [7-9] E3: bilinear rank ablation (2500 episodes each):
    7. r=1
    8. r=2
    9. r=8
    (r=4 already done as VFL-SAC-New above)

Config: config_old_env.yaml
  lambda_time=0.1, no capacity_scale, NO LR scheduler, warmup=80000, gamma=0.99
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


def run_one(config, exp_dir, episodes, label, trainer_cls, device="cuda"):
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
        train_kwargs["save_interval"] = 500
    history = trainer.train(**train_kwargs)

    trainer.save_checkpoint(os.path.join(exp_dir, "final_checkpoint.pt"))

    with open(os.path.join(exp_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)

    stats = compute_stats(history, label)
    return stats


def main():
    base_config = load_config()
    device = "cuda"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join("experiments", f"optimized_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    EPISODES = 2500
    summary = {}

    # Pre-fill already-completed results for the final combined report
    summary["_already_completed"] = {
        "source": "final_20260518_221221",
        "VFL-SAC-New_bilinear_K20_r4": {"final_avg": 1451.58, "final_std": 7.53},
        "E1_K5":  {"final_avg": 1416.44, "final_std": 28.10},
        "E1_K100": {"final_avg": 1344.01, "final_std": 17.67},
        "E2_MLP": {"final_avg": 1390.03, "final_std": 16.52},
    }

    experiments = [
        # --- 6 baselines ---
        ("CTDE-SAC", "CTDE-SAC (Centralized Critic)", CTDESACTrainer, {}),
        ("CTDE-TD3", "CTDE-TD3 (Deterministic Policy)", CTDETD3Trainer, {}),
        ("CTDE-DDPG", "CTDE-DDPG (MADDPG-style)", CTDEDDPGTrainer, {}),
        ("CTDE-PPO", "CTDE-PPO (On-Policy)", CTDEPPOTrainer, {}),
        ("VFL-SAC-Old", "VFL-SAC-Old (DP, embedding fusion)", SACTrainer, {}),
        ("Independent", "Independent-SAC (no cooperation)", IndependentSACTrainer, {}),
        # --- E3: bilinear rank ablation ---
        ("E3_r1", "E3: bilinear rank r=1", SACTrainerNew,
         {"federated_new": {"bilinear_rank": 1}}),
        ("E3_r2", "E3: bilinear rank r=2", SACTrainerNew,
         {"federated_new": {"bilinear_rank": 2}}),
        ("E3_r8", "E3: bilinear rank r=8", SACTrainerNew,
         {"federated_new": {"bilinear_rank": 8}}),
    ]

    total = len(experiments)
    for i, (key, label, trainer_cls, overrides) in enumerate(experiments):
        print(f"\n{'#'*60}")
        print(f"# [{i+1}/{total}] {key}")
        print(f"{'#'*60}")

        cfg = copy.deepcopy(base_config)
        cfg["training"]["total_episodes"] = EPISODES
        for section, kv in overrides.items():
            if section not in cfg:
                cfg[section] = {}
            cfg[section].update(kv)

        exp_dir = os.path.join(base_dir, key)
        stats = run_one(cfg, exp_dir, EPISODES, label, trainer_cls, device)
        summary[key] = stats

        with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  [Progress saved: {i+1}/{total} done]")

    # Final combined report
    print("\n" + "=" * 70)
    print("ALL 9 EXPERIMENTS COMPLETED")
    print("=" * 70)

    vfl_new = summary["_already_completed"]["VFL-SAC-New_bilinear_K20_r4"]

    print(f"\n{'Method':<30} {'Final Avg':>10} {'Std':>8}")
    print("-" * 50)

    print("  --- Main Comparison (7 methods) ---")
    main_order = ["CTDE-SAC", "CTDE-TD3", "CTDE-DDPG", "CTDE-PPO"]
    for k in main_order:
        if k in summary:
            s = summary[k]
            print(f"  {k:<28} {s['final_avg']:>10.2f} {s['final_std']:>8.2f}")
    print(f"  {'VFL-SAC-New (r=4,K=20)':<28} {vfl_new['final_avg']:>10.2f} {vfl_new['final_std']:>8.2f}")
    for k in ["VFL-SAC-Old", "Independent"]:
        if k in summary:
            s = summary[k]
            print(f"  {k:<28} {s['final_avg']:>10.2f} {s['final_std']:>8.2f}")

    print("\n  --- E1: Sync interval K ---")
    e1_data = summary["_already_completed"]
    print(f"  {'K=5':<28} {e1_data['E1_K5']['final_avg']:>10.2f} {e1_data['E1_K5']['final_std']:>8.2f}")
    print(f"  {'K=20 (=VFL-New)':<28} {vfl_new['final_avg']:>10.2f} {vfl_new['final_std']:>8.2f}")
    print(f"  {'K=100':<28} {e1_data['E1_K100']['final_avg']:>10.2f} {e1_data['E1_K100']['final_std']:>8.2f}")

    print("\n  --- E2: Mixer type ---")
    print(f"  {'Bilinear (=VFL-New)':<28} {vfl_new['final_avg']:>10.2f} {vfl_new['final_std']:>8.2f}")
    print(f"  {'MLP':<28} {e1_data['E2_MLP']['final_avg']:>10.2f} {e1_data['E2_MLP']['final_std']:>8.2f}")

    print("\n  --- E3: Bilinear rank r ---")
    for k in ["E3_r1", "E3_r2"]:
        if k in summary:
            s = summary[k]
            print(f"  {k:<28} {s['final_avg']:>10.2f} {s['final_std']:>8.2f}")
    print(f"  {'r=4 (=VFL-New)':<28} {vfl_new['final_avg']:>10.2f} {vfl_new['final_std']:>8.2f}")
    if "E3_r8" in summary:
        s = summary["E3_r8"]
        print(f"  {'E3_r8':<28} {s['final_avg']:>10.2f} {s['final_std']:>8.2f}")

    # Gap analysis
    if "CTDE-SAC" in summary:
        ctde = summary["CTDE-SAC"]["final_avg"]
        vfl_avg = vfl_new["final_avg"]
        gap = (ctde - vfl_avg) / abs(ctde) * 100
        print(f"\n  VFL-SAC-New vs CTDE-SAC gap: {gap:+.2f}%")
    if "VFL-SAC-Old" in summary:
        old = summary["VFL-SAC-Old"]["final_avg"]
        new_avg = vfl_new["final_avg"]
        imp = (new_avg - old) / abs(old) * 100
        print(f"  VFL-SAC-New vs VFL-SAC-Old improvement: {imp:+.2f}%")

    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
