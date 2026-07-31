import argparse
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


def run_once(config: dict, episodes: int, device: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    env = CoupledEnvironment("data", config)
    trainer = SACTrainerNew(env, config, device=device, log_dir=out_dir)
    history = trainer.train(num_episodes=episodes, save_interval=999999, verbose=True)
    with open(os.path.join(out_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(to_serializable(history), f, indent=2)
    returns = [h["episode_return"] for h in history]
    tail = returns[-min(100, len(returns)) :]
    return {
        "final_avg_return": float(np.mean(tail)),
        "final_std_return": float(np.std(tail)),
        "num_episodes": len(history),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1/E2/E4 analyses for HE-based VFL-SAC")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--warmup-steps", type=int, default=4000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-root", type=str, default="results/method_specific")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["training"]["warmup_steps"] = args.warmup_steps

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = os.path.join(args.output_root, f"method_specific_{timestamp}")
    os.makedirs(root, exist_ok=True)

    summary = {"E1_k_sensitivity": {}, "E2_mixer_ablation": {}, "E4_stability": {}}

    # E1: K sensitivity
    for k in [1, 5, 10, 20, 50, 100]:
        cfg = copy.deepcopy(base_cfg)
        cfg["federated_new"]["sync_interval"] = k
        cfg["federated_new"]["mixing_type"] = "bilinear"
        cfg["federated_new"]["use_dp"] = False
        result = run_once(cfg, args.episodes, args.device, os.path.join(root, f"E1_K{k}"))
        summary["E1_k_sensitivity"][f"K={k}"] = result

    # E2: bilinear vs mlp
    for mixing_type in ["bilinear", "mlp"]:
        cfg = copy.deepcopy(base_cfg)
        cfg["federated_new"]["sync_interval"] = 20
        cfg["federated_new"]["mixing_type"] = mixing_type
        cfg["federated_new"]["use_dp"] = False
        result = run_once(cfg, args.episodes, args.device, os.path.join(root, f"E2_{mixing_type}"))
        summary["E2_mixer_ablation"][mixing_type] = result

    # E4: stability K=1 vs K=20
    for k in [1, 20]:
        key = f"K={k}"
        summary["E4_stability"][key] = summary["E1_k_sensitivity"][key]

    with open(os.path.join(root, "method_specific_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved method-specific summary to {os.path.join(root, 'method_specific_summary.json')}")


if __name__ == "__main__":
    main()
