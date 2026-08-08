"""Measure whether a trained CTDE policy reacts to state, not just the clock.

A pure 96-step lookup schedule has zero cross-day action variance at every
fixed step.  This script rolls the same deterministic policy through multiple
held-out stochastic days and reports both the actor's raw output variance and
the deployed (physics-filtered, physical-unit) action variance.

Example:
    python3 analyze_policy_adaptivity.py \
        --run-dir results/smart_v6_ctde_s42 \
        --out results/ctde_action_adaptivity.json
"""

import argparse
import json
import os

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.physics_projection import physics_projection
from src.rl.sac_ctde import CTDESAC


def _summary(x: np.ndarray) -> dict:
    """Summarize cross-day action variation for [day, step, action]."""
    cross_day_std = np.std(x, axis=0)
    total_var = float(np.var(x.reshape(-1, x.shape[-1]), axis=0).mean())
    within_clock_var = float(np.var(x, axis=0).mean())
    return {
        "mean_fixed_step_cross_day_std": float(cross_day_std.mean()),
        "median_fixed_step_cross_day_std": float(np.median(cross_day_std)),
        "max_fixed_step_cross_day_range": float(
            (np.max(x, axis=0) - np.min(x, axis=0)).max()),
        "within_clock_variance_fraction": (
            within_clock_var / total_var if total_var > 0 else 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", default="config/config_smart_d30.yaml")
    parser.add_argument("--data", default="data/scalability_data")
    parser.add_argument("--days", type=int, default=12)
    parser.add_argument("--seed-base", type=int, default=300_000)
    parser.add_argument("--out", default="results/ctde_action_adaptivity.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor-observation", choices=["auto", "local", "full"],
                        default="auto")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["power_grid"]["station_observations"] = True

    probe_env = CoupledEnvironment(args.data, cfg, seed=args.seed_base)
    full_dim = (probe_env.get_pdn_observation_dim()
                + probe_env.get_tn_observation_dim())
    pdn_obs_dim = probe_env.get_pdn_observation_dim()
    pdn_dim = probe_env.get_pdn_action_dim()
    tn_dim = probe_env.get_tn_action_dim()
    metadata_path = os.path.join(args.run_dir, "metadata.json")
    if args.actor_observation != "auto":
        actor_observation = args.actor_observation
    elif os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)
        actor_observation = metadata.get("actor_observation", "full")
    else:
        actor_observation = ("local" if os.path.basename(args.run_dir).startswith("ctde_")
                             else "full")
    agent = CTDESAC(full_dim, pdn_dim, tn_dim,
                    pdn_obs_dim=pdn_obs_dim,
                    actor_observation=actor_observation,
                    device=args.device)
    agent.load(os.path.join(args.run_dir, "ctde"))
    agent.pdn_policy.eval()
    agent.tn_policy.eval()

    norm = np.load(os.path.join(args.run_dir, "norm.npz"))
    mean = norm["full_mean"]
    var = norm["full_var"]

    raw_pdn_days, raw_tn_days = [], []
    price_days, toll_days, rewards = [], [], []
    for day in range(args.days):
        env = CoupledEnvironment(args.data, cfg, seed=args.seed_base + day)
        obs_pdn, obs_tn = env.reset()
        raw_pdn_ep, raw_tn_ep = [], []
        prices_ep, tolls_ep = [], []
        reward = 0.0
        for _ in range(cfg["environment"]["episode_length"]):
            full = np.concatenate([obs_pdn, obs_tn])
            full_n = (full - mean) / np.sqrt(var + 1e-5)
            raw_pdn = agent.act_pdn(full_n, deterministic=True)
            raw_tn = agent.act_tn(full_n, deterministic=True)
            act_pdn, act_tn = physics_projection(
                raw_pdn.copy(), obs_pdn, raw_tn.copy(), obs_tn)

            raw_pdn_ep.append(raw_pdn)
            raw_tn_ep.append(raw_tn)
            prices_ep.append(env._process_pdn_action(act_pdn))
            tolls_ep.append(env._process_tn_action(act_tn))

            obs_pdn, obs_tn, r, done, _ = env.step(act_pdn, act_tn)
            reward += r
            if done:
                break
        raw_pdn_days.append(raw_pdn_ep)
        raw_tn_days.append(raw_tn_ep)
        price_days.append(prices_ep)
        toll_days.append(tolls_ep)
        rewards.append(reward)

    raw_pdn_days = np.asarray(raw_pdn_days)
    raw_tn_days = np.asarray(raw_tn_days)
    price_days = np.asarray(price_days)
    toll_days = np.asarray(toll_days)
    hour8_step = min(32, price_days.shape[1] - 1)

    result = {
        "run_dir": args.run_dir,
        "actor_observation": actor_observation,
        "heldout_days": args.days,
        "seed_base": args.seed_base,
        "interpretation": (
            "A clock-only lookup policy has zero fixed-step cross-day "
            "variance. Non-zero raw-action variance therefore measures "
            "state-conditioned behavior; projected variance additionally "
            "includes the common physics action filter."
        ),
        "raw_actor_pdn_normalized": _summary(raw_pdn_days),
        "raw_actor_tn_normalized": _summary(raw_tn_days),
        "deployed_prices_dollar_per_mwh": _summary(price_days),
        "deployed_tolls_dollar": _summary(toll_days),
        "hour8_price_range": [
            float(price_days[:, hour8_step].min()),
            float(price_days[:, hour8_step].max()),
        ],
        "hour8_toll_range": [
            float(toll_days[:, hour8_step].min()),
            float(toll_days[:, hour8_step].max()),
        ],
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards, ddof=1)),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
