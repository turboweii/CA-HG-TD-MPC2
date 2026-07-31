"""
Complete comparison: ALL 7 methods in one batch, identical config.
Config: lambda_time=0.1, no capacity_scale, NO LR scheduler, warmup=80000, gamma=0.99.

Methods:
  1. CTDE-SAC          (centralized critic, upper bound)
  2. CTDE-TD3          (deterministic policy baseline)
  3. CTDE-DDPG         (MADDPG-style baseline)
  4. CTDE-PPO          (on-policy baseline)
  5. VFL-SAC-New       (proposed: bilinear mixer, K=20, HE)
  6. VFL-SAC-Old       (original: DP embedding fusion)
  7. Independent-SAC   (no cooperation, lower bound)

Plus E1/E2 ablations:
  8. E1: K=5
  9. E1: K=100
  10. E2: MLP mixer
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
    base_dir = os.path.join("experiments", f"complete_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    EPISODES = 2500
    summary = {}

    experiments = [
        # (key, label, trainer_class, config_overrides)
        ("CTDE-SAC", "CTDE-SAC (Centralized Critic)", CTDESACTrainer, {}),
        ("CTDE-TD3", "CTDE-TD3 (Deterministic Policy)", CTDETD3Trainer, {}),
        ("CTDE-DDPG", "CTDE-DDPG (MADDPG-style)", CTDEDDPGTrainer, {}),
        ("CTDE-PPO", "CTDE-PPO (On-Policy)", CTDEPPOTrainer, {}),
        ("VFL-SAC-New", "VFL-SAC-New (bilinear, K=20, HE)", SACTrainerNew, {}),
        ("VFL-SAC-Old", "VFL-SAC-Old (DP, embedding fusion)", SACTrainer, {}),
        ("Independent", "Independent-SAC (no cooperation)", IndependentSACTrainer, {}),
        ("E1_K5", "E1: VFL-SAC-New K=5", SACTrainerNew,
         {"federated_new": {"sync_interval": 5}}),
        ("E1_K100", "E1: VFL-SAC-New K=100", SACTrainerNew,
         {"federated_new": {"sync_interval": 100}}),
        ("E2_MLP", "E2: VFL-SAC-New MLP mixer", SACTrainerNew,
         {"federated_new": {"mixing_type": "mlp"}}),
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

        exp_dir = os.path.join(base_dir, key.replace(" ", "_"))
        stats = run_one(cfg, exp_dir, EPISODES, label, trainer_cls, device)
        summary[key] = stats

        with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  [Progress saved: {i+1}/{total} done]")

    # Final report
    print("\n" + "=" * 70)
    print("ALL 10 EXPERIMENTS COMPLETED")
    print("=" * 70)

    print(f"\n{'Method':<25} {'Final Avg':>10} {'Std':>8} {'Max':>10}")
    print("-" * 55)

    print("  --- Main Comparison ---")
    main_keys = ["CTDE-SAC", "CTDE-TD3", "CTDE-DDPG", "CTDE-PPO",
                 "VFL-SAC-New", "VFL-SAC-Old", "Independent"]
    for k in main_keys:
        if k in summary:
            s = summary[k]
            print(f"  {k:<23} {s['final_avg']:>10.2f} {s['final_std']:>8.2f} {s['max_return']:>10.2f}")

    print("\n  --- E1: K sensitivity ---")
    for k in ["E1_K5", "VFL-SAC-New", "E1_K100"]:
        if k in summary:
            s = summary[k]
            lbl = k if k != "VFL-SAC-New" else "E1_K20 (=VFL-New)"
            print(f"  {lbl:<23} {s['final_avg']:>10.2f} {s['final_std']:>8.2f} {s['max_return']:>10.2f}")

    print("\n  --- E2: Mixer ablation ---")
    for k in ["VFL-SAC-New", "E2_MLP"]:
        if k in summary:
            s = summary[k]
            lbl = "Bilinear (=VFL-New)" if k == "VFL-SAC-New" else "MLP"
            print(f"  {lbl:<23} {s['final_avg']:>10.2f} {s['final_std']:>8.2f} {s['max_return']:>10.2f}")

    # Gap analysis
    if "CTDE-SAC" in summary and "VFL-SAC-New" in summary:
        ctde = summary["CTDE-SAC"]["final_avg"]
        vfl = summary["VFL-SAC-New"]["final_avg"]
        gap = (ctde - vfl) / abs(ctde) * 100
        print(f"\n  VFL-SAC-New vs CTDE-SAC gap: {gap:+.2f}%")
    if "VFL-SAC-Old" in summary and "VFL-SAC-New" in summary:
        old = summary["VFL-SAC-Old"]["final_avg"]
        new = summary["VFL-SAC-New"]["final_avg"]
        imp = (new - old) / abs(old) * 100
        print(f"  VFL-SAC-New vs VFL-SAC-Old improvement: {imp:+.2f}%")

    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
