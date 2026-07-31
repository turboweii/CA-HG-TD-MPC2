"""
Fair comparison: CTDE-SAC vs VFL-SAC-New under IDENTICAL config.
Uses OLD environment parameters (lambda_time=0.1, no capacity_scale).
Both methods get LR scheduler, same warmup, same episodes.

Also re-runs E1/E2/E4 with reduced warmup (5000 steps) so 300 eps actually train.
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
    if trainer_cls == SACTrainerNew or trainer_cls == SACTrainer:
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
    base_dir = os.path.join("experiments", f"fair_comparison_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    summary = {}

    # ================================================================
    # PART 1: Fair 2500-episode comparison (same config for all)
    # ================================================================
    print("\n" + "#" * 60)
    print("# PART 1: Fair 2500-ep comparison (LR scheduler ON for all)")
    print("#" * 60)

    cfg_2500 = copy.deepcopy(base_config)
    cfg_2500["training"]["total_episodes"] = 2500

    # 1a. CTDE-SAC
    _, stats = run_experiment(
        cfg_2500,
        os.path.join(base_dir, "ctde_sac_2500"),
        episodes=2500,
        label="CTDE-SAC (2500 eps, LR scheduler ON)",
        trainer_cls=CTDESACTrainer,
        device=device,
    )
    summary["ctde_sac_2500"] = stats

    # 1b. VFL-SAC-New (bilinear, K=20)
    _, stats = run_experiment(
        cfg_2500,
        os.path.join(base_dir, "vfl_new_2500"),
        episodes=2500,
        label="VFL-SAC-New bilinear K=20 (2500 eps, LR scheduler ON)",
        trainer_cls=SACTrainerNew,
        device=device,
    )
    summary["vfl_new_2500"] = stats

    # 1c. Independent-SAC (lower bound)
    _, stats = run_experiment(
        cfg_2500,
        os.path.join(base_dir, "independent_2500"),
        episodes=2500,
        label="Independent-SAC (2500 eps, LR scheduler ON)",
        trainer_cls=IndependentSACTrainer,
        device=device,
    )
    summary["independent_2500"] = stats

    # ================================================================
    # PART 2: E1/E2/E4 with reduced warmup (5000 steps = ~52 episodes)
    # ================================================================
    print("\n" + "#" * 60)
    print("# PART 2: E1/E2/E4 method-specific analyses (warmup=5000)")
    print("#" * 60)

    def make_short_config(overrides=None):
        cfg = copy.deepcopy(base_config)
        cfg["training"]["warmup_steps"] = 5000
        cfg["training"]["total_episodes"] = 300
        cfg["sac"]["use_lr_scheduler"] = False
        if overrides:
            for section, kv in overrides.items():
                if section not in cfg:
                    cfg[section] = {}
                cfg[section].update(kv)
        return cfg

    # E1: K sensitivity
    for K in [5, 20, 100]:
        cfg_k = make_short_config({"federated_new": {"sync_interval": K}})
        _, stats = run_experiment(
            cfg_k,
            os.path.join(base_dir, f"E1_K{K}"),
            episodes=300,
            label=f"E1: K={K} (300 eps, warmup=5000)",
            trainer_cls=SACTrainerNew,
            device=device,
        )
        summary[f"E1_K{K}"] = stats

    # E2: Bilinear vs MLP
    for mixer in ["bilinear", "mlp"]:
        cfg_m = make_short_config({"federated_new": {"mixing_type": mixer}})
        _, stats = run_experiment(
            cfg_m,
            os.path.join(base_dir, f"E2_{mixer}"),
            episodes=300,
            label=f"E2: mixer={mixer} (300 eps, warmup=5000)",
            trainer_cls=SACTrainerNew,
            device=device,
        )
        summary[f"E2_{mixer}"] = stats

    # E4: Stability — VFL-SAC-New vs VFL-SAC-Old
    cfg_e4_new = make_short_config()
    _, stats = run_experiment(
        cfg_e4_new,
        os.path.join(base_dir, "E4_new"),
        episodes=300,
        label="E4: VFL-SAC-New bilinear K=20 (300 eps)",
        trainer_cls=SACTrainerNew,
        device=device,
    )
    summary["E4_new"] = stats

    cfg_e4_old = make_short_config()
    _, stats = run_experiment(
        cfg_e4_old,
        os.path.join(base_dir, "E4_old"),
        episodes=300,
        label="E4: VFL-SAC-Old DP embedding (300 eps)",
        trainer_cls=SACTrainer,
        device=device,
    )
    summary["E4_old"] = stats

    # ================================================================
    # Summary
    # ================================================================
    with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)

    print("\n--- PART 1: 2500-ep Fair Comparison ---")
    for k in ["ctde_sac_2500", "vfl_new_2500", "independent_2500"]:
        if k in summary:
            s = summary[k]
            print(f"  {k:25s}: {s['final_avg']:.2f} +/- {s['final_std']:.2f}")

    if "ctde_sac_2500" in summary and "vfl_new_2500" in summary:
        ctde = summary["ctde_sac_2500"]["final_avg"]
        vfl = summary["vfl_new_2500"]["final_avg"]
        gap = (ctde - vfl) / abs(ctde) * 100 if ctde != 0 else 0
        print(f"  VFL-New vs CTDE gap: {gap:.2f}%")

    print("\n--- PART 2: Method-Specific Analyses ---")
    for k in sorted(summary.keys()):
        if k.startswith("E"):
            s = summary[k]
            print(f"  {k:25s}: {s['final_avg']:.2f} +/- {s['final_std']:.2f}")

    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
