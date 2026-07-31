import copy
import json
import os
import sys
from datetime import datetime

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


def to_serializable(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def run_once(config, episodes, device, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = CoupledEnvironment("data", config)
    trainer = SACTrainerNew(env, config, device=device, log_dir=out_dir)
    history = trainer.train(num_episodes=episodes, save_interval=999999, verbose=True)
    with open(os.path.join(out_dir, "training_history.json"), "w") as f:
        json.dump(to_serializable(history), f, indent=2)
    returns = [h["episode_return"] for h in history]
    tail = returns[-min(100, len(returns)):]
    return {
        "final_avg_return": float(np.mean(tail)),
        "final_std_return": float(np.std(tail)),
        "num_episodes": len(history),
    }


def main():
    with open("config/config.yaml", "r") as f:
        base_cfg = yaml.safe_load(f)

    device = "cuda"
    root = "results/method_specific_long/method_specific_20260513_215154"
    summary = {}

    # ---- E1_K100 (missing) ----
    print("\n" + "=" * 60)
    print("Running E1_K100 (300 episodes)")
    print("=" * 60)
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["warmup_steps"] = 4000
    cfg["federated_new"]["sync_interval"] = 100
    cfg["federated_new"]["mixing_type"] = "bilinear"
    cfg["federated_new"]["use_dp"] = False
    res = run_once(cfg, 300, device, os.path.join(root, "E1_K100"))
    summary["E1_K100"] = res
    print(f"  -> avg={res['final_avg_return']:.2f}, std={res['final_std_return']:.2f}")

    # ---- E2 bilinear (missing) ----
    print("\n" + "=" * 60)
    print("Running E2_bilinear (300 episodes)")
    print("=" * 60)
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["warmup_steps"] = 4000
    cfg["federated_new"]["sync_interval"] = 20
    cfg["federated_new"]["mixing_type"] = "bilinear"
    cfg["federated_new"]["use_dp"] = False
    res = run_once(cfg, 300, device, os.path.join(root, "E2_bilinear"))
    summary["E2_bilinear"] = res
    print(f"  -> avg={res['final_avg_return']:.2f}, std={res['final_std_return']:.2f}")

    # ---- E2 mlp (missing) ----
    print("\n" + "=" * 60)
    print("Running E2_mlp (300 episodes)")
    print("=" * 60)
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["warmup_steps"] = 4000
    cfg["federated_new"]["sync_interval"] = 20
    cfg["federated_new"]["mixing_type"] = "mlp"
    cfg["federated_new"]["use_dp"] = False
    res = run_once(cfg, 300, device, os.path.join(root, "E2_mlp"))
    summary["E2_mlp"] = res
    print(f"  -> avg={res['final_avg_return']:.2f}, std={res['final_std_return']:.2f}")

    # Save partial summary
    with open(os.path.join(root, "remaining_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPartial summary saved to {os.path.join(root, 'remaining_summary.json')}")

    # ---- Merge with completed E1 results to produce full summary ----
    full_summary = {"E1_k_sensitivity": {}, "E2_mixer_ablation": {}, "E4_stability": {}}
    for k in [1, 5, 10, 20, 50, 100]:
        hpath = os.path.join(root, f"E1_K{k}", "training_history.json")
        if os.path.exists(hpath):
            data = json.load(open(hpath))
            rets = [h["episode_return"] for h in data]
            tail = rets[-min(100, len(rets)):]
            full_summary["E1_k_sensitivity"][f"K={k}"] = {
                "final_avg_return": float(np.mean(tail)),
                "final_std_return": float(np.std(tail)),
                "num_episodes": len(data),
            }
    for mt in ["bilinear", "mlp"]:
        hpath = os.path.join(root, f"E2_{mt}", "training_history.json")
        if os.path.exists(hpath):
            data = json.load(open(hpath))
            rets = [h["episode_return"] for h in data]
            tail = rets[-min(100, len(rets)):]
            full_summary["E2_mixer_ablation"][mt] = {
                "final_avg_return": float(np.mean(tail)),
                "final_std_return": float(np.std(tail)),
                "num_episodes": len(data),
            }
    for k in [1, 20]:
        key = f"K={k}"
        if key in full_summary["E1_k_sensitivity"]:
            full_summary["E4_stability"][key] = full_summary["E1_k_sensitivity"][key]

    with open(os.path.join(root, "method_specific_summary.json"), "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"Full summary saved to {os.path.join(root, 'method_specific_summary.json')}")
    print("\n" + "=" * 60)
    print("Method-specific experiments DONE. Starting 2500-episode VFL-SAC-New run...")
    print("=" * 60)

    # ---- VFL-SAC-New 2500 episodes (full run) ----
    cfg_full = copy.deepcopy(base_cfg)
    cfg_full["federated_new"]["sync_interval"] = 20
    cfg_full["federated_new"]["mixing_type"] = "bilinear"
    cfg_full["federated_new"]["use_dp"] = False
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"experiments/vfl_new_2500ep_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg_full, f)

    res = run_once(cfg_full, 2500, device, os.path.join(exp_dir, "vfl_new"))
    vfl_summary = {"VFL-SAC-New": res}
    with open(os.path.join(exp_dir, "comparison_summary.json"), "w") as f:
        json.dump(vfl_summary, f, indent=2)
    print(f"\n2500-episode summary saved to {os.path.join(exp_dir, 'comparison_summary.json')}")
    print(f"  -> avg={res['final_avg_return']:.2f}, std={res['final_std_return']:.2f}")
    print("ALL EXPERIMENTS COMPLETE.")


if __name__ == "__main__":
    main()
