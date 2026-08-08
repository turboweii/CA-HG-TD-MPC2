"""Reproducible check that training episodes are distinct stochastic days."""

import argparse
import contextlib
import io
import json

import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment


DATA = "data/scalability_data"


def neutral_trace(config_path, seed):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["power_grid"]["station_observations"] = True
    env = CoupledEnvironment(DATA, cfg, seed=seed)
    obs_pdn, obs_tn = env.reset()
    rewards, required = [], []
    for _ in range(cfg["environment"]["episode_length"]):
        a_pdn = np.zeros(env.get_pdn_action_dim(), dtype=np.float32)
        a_tn = np.zeros(env.get_tn_action_dim(), dtype=np.float32)
        obs_pdn, obs_tn, reward, done, info = env.step(a_pdn, a_tn)
        rewards.append(float(reward))
        required.append(float(
            info["traffic"].get("required_charging_demand", 0.0)))
        if done:
            break
    return np.asarray(rewards), np.asarray(required)


def compare(config_path):
    # DataLoader is intentionally verbose; keep stdout machine-readable.
    with contextlib.redirect_stdout(io.StringIO()):
        r1, d1 = neutral_trace(config_path, 101)
        r2, d2 = neutral_trace(config_path, 202)
    return {
        "config": config_path,
        "day1_reward": float(r1.sum()),
        "day2_reward": float(r2.sum()),
        "max_step_reward_difference": float(np.max(np.abs(r1 - r2))),
        "max_step_required_demand_difference": float(np.max(np.abs(d1 - d2))),
        "identical_reward_trace": bool(np.array_equal(r1, r2)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/scenario_diversity.json")
    args = parser.parse_args()
    result = {
        "deterministic_repeated_day": compare(
            "config/config_scalability_d30.yaml"),
        "stochastic_day_distribution": compare(
            "config/config_smart_d30.yaml"),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
