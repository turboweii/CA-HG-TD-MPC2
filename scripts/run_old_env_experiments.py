"""
Run all experiments with OLD environment parameters (lambda_time=0.1, no capacity_scale).
Matches the paper's comparison_final_1 config for consistent reward scale (~$1300 range).

Experiments:
1. VFL-SAC-New 2500 episodes (main comparison with CTDE baselines)
2. E1: K sensitivity (K=5, K=20, K=100) — 300 episodes each
3. E2: Bilinear vs MLP mixer — 300 episodes each
4. E4: Stability comparison (VFL-SAC-New vs VFL-SAC-Old) — 300 episodes each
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


def run_single(config, exp_dir, episodes, label, trainer_cls=SACTrainerNew, device="cuda"):
    """Run a single experiment."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Episodes: {episodes}, Dir: {exp_dir}")
    print(f"{'='*60}")

    os.makedirs(exp_dir, exist_ok=True)

    cfg = copy.deepcopy(config)
    cfg["training"]["total_episodes"] = episodes

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    env = CoupledEnvironment("data", cfg)
    trainer = trainer_cls(env, cfg, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes, save_interval=999999)

    trainer.save_checkpoint(os.path.join(exp_dir, "final_checkpoint.pt"))

    with open(os.path.join(exp_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)

    returns = [ep["episode_return"] for ep in history]
    final_n = max(10, len(returns) // 10)
    final_avg = float(np.mean(returns[-final_n:]))
    max_ret = float(np.max(returns))
    print(f"  -> Final avg (last {final_n}): {final_avg:.2f}, Max: {max_ret:.2f}")
    return history, {"final_avg": final_avg, "max_return": max_ret}


def main():
    base_config = load_config()
    device = "cuda"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join("experiments", f"old_env_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)

    summary = {}

    # ---- 1. VFL-SAC-New 2500 episodes (main comparison) ----
    print("\n" + "#"*60)
    print("# PHASE 1: VFL-SAC-New 2500 episodes (bilinear, K=20, LR decay)")
    print("#"*60)
    cfg_main = copy.deepcopy(base_config)
    _, stats = run_single(
        cfg_main,
        os.path.join(base_dir, "vfl_new_2500"),
        episodes=2500,
        label="VFL-SAC-New (bilinear, K=20, LR decay) — 2500 eps",
        device=device
    )
    summary["vfl_new_2500"] = stats

    # ---- 2. E1: K sensitivity ----
    print("\n" + "#"*60)
    print("# PHASE 2: E1 — Synchronization interval K sensitivity")
    print("#"*60)
    for K in [5, 20, 100]:
        cfg_k = copy.deepcopy(base_config)
        cfg_k["federated_new"]["sync_interval"] = K
        cfg_k["sac"]["use_lr_scheduler"] = False  # short runs, no LR decay needed
        _, stats = run_single(
            cfg_k,
            os.path.join(base_dir, f"E1_K{K}"),
            episodes=300,
            label=f"E1: K={K}",
            device=device
        )
        summary[f"E1_K{K}"] = stats

    # ---- 3. E2: Bilinear vs MLP ----
    print("\n" + "#"*60)
    print("# PHASE 3: E2 — Bilinear vs MLP mixer")
    print("#"*60)
    for mixer in ["bilinear", "mlp"]:
        cfg_m = copy.deepcopy(base_config)
        cfg_m["federated_new"]["mixing_type"] = mixer
        cfg_m["sac"]["use_lr_scheduler"] = False
        _, stats = run_single(
            cfg_m,
            os.path.join(base_dir, f"E2_{mixer}"),
            episodes=300,
            label=f"E2: mixer={mixer}",
            device=device
        )
        summary[f"E2_{mixer}"] = stats

    # ---- 4. E4: Stability — VFL-SAC-New vs VFL-SAC-Old ----
    print("\n" + "#"*60)
    print("# PHASE 4: E4 — Stability comparison")
    print("#"*60)
    # VFL-SAC-New (bilinear K=20)
    cfg_new = copy.deepcopy(base_config)
    cfg_new["sac"]["use_lr_scheduler"] = False
    _, stats = run_single(
        cfg_new,
        os.path.join(base_dir, "E4_new"),
        episodes=300,
        label="E4: VFL-SAC-New (bilinear, K=20)",
        device=device
    )
    summary["E4_new"] = stats

    # VFL-SAC-Old (DP noise, original embedding fusion)
    cfg_old = copy.deepcopy(base_config)
    cfg_old["sac"]["use_lr_scheduler"] = False
    _, stats = run_single(
        cfg_old,
        os.path.join(base_dir, "E4_old"),
        episodes=300,
        label="E4: VFL-SAC-Old (DP, embedding fusion)",
        trainer_cls=SACTrainer,
        device=device
    )
    summary["E4_old"] = stats

    # Save overall summary
    with open(os.path.join(base_dir, "all_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*60)
    for k, v in summary.items():
        print(f"  {k:20s}: final_avg={v['final_avg']:.2f}, max={v['max_return']:.2f}")
    print(f"\nResults saved to: {base_dir}")


if __name__ == "__main__":
    main()
