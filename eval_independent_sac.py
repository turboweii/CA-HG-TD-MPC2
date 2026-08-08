"""Evaluate a trained independent-SAC pair and compare against fixed baselines.

Baselines (computed analytically):
  - NEUTRAL:      zero actions (price=base, toll=0)
  - NASH:         the independent optimum found by coordinate descent
                  (33-bus: (0,0,toll=1); 141-bus: (0,0,toll=1) per agent dims)
  - JOINT:        the joint optimum (33-bus: (weak=+1,strong=0,toll=1))

Usage:
    python eval_independent_sac.py --config config/config_physical.yaml \
        --data data --model-dir results/ind_sac_33_seed42 --episodes 5
"""

import argparse
import json
import os

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac import SACAgent
from src.rl.physics_projection import physics_projection


def run_policy(env, pa_fn, ta_fn, episodes=5):
    """Run episodes with the given action functions; average metrics."""
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0, "vviol": 0.0,
            "served": 0.0, "required": 0.0, "queue": 0.0, "ttt": 0.0}
    for _ in range(episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        while not done:
            a_pdn, a_tn = pa_fn(obs_pdn, obs_tn)
            a_pdn, a_tn = physics_projection(
                a_pdn, obs_pdn, a_tn, obs_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            rc = info["reward_components"]
            tn_info = info["traffic"]
            sums["reward"] += r
            sums["r_pdn"] += rc["r_pdn"]
            sums["r_tn"] += rc["r_tn"]
            sums["vviol"] += rc["voltage_violation"]
            sums["served"] += float(np.sum(info["ev_demand"]))
            sums["required"] += float(tn_info.get("required_charging_demand", 0.0))
            sums["queue"] = max(sums["queue"],
                                float(np.sum(env.traffic_network.station_queue_vehicles)))
            sums["ttt"] += tn_info.get("total_travel_time", 0.0)
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
    out = {k: v / episodes for k, v in sums.items() if k != "queue"}
    out["queue"] = sums["queue"]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config_physical.yaml")
    p.add_argument("--data", default="data")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg["power_grid"]["station_observations"] = True  # match training
    env = CoupledEnvironment(args.data, cfg)
    pa_dim = env.get_pdn_action_dim()
    ta_dim = env.get_tn_action_dim()

    # --- trained independent SAC ---
    norm = np.load(os.path.join(args.model_dir, "norm.npz"))
    pdn = SACAgent(env.get_pdn_observation_dim(), pa_dim, device=args.device)
    tn = SACAgent(env.get_tn_observation_dim() + 1, ta_dim,
                  device=args.device)
    pdn.load(os.path.join(args.model_dir, "pdn"))
    tn.load(os.path.join(args.model_dir, "tn"))
    eps = 1e-5
    pdn_scale = np.sqrt(norm["pdn_var"] + eps)
    tn_scale = np.sqrt(norm["tn_var"] + eps)

    def sac_fn(obs_pdn, obs_tn):
        a_pdn = pdn.act((obs_pdn - norm["pdn_mean"]) / pdn_scale,
                        deterministic=True)
        tn_state = np.concatenate([[obs_pdn[0]], obs_tn])
        a_tn = tn.act((tn_state - norm["tn_mean"]) / tn_scale,
                      deterministic=True)
        return a_pdn, a_tn

    print(f"=== INDEPENDENT SAC (trained) ===")
    sac_metrics = run_policy(env, sac_fn, args.episodes)
    for k, v in sac_metrics.items():
        print(f"  {k}: {v:.1f}")

    # --- baselines ---
    def make_const(pa, ta):
        return lambda o1, o2: (np.full(pa_dim, pa), np.full(ta_dim, ta))

    print("\n=== BASELINES ===")
    baselines = {
        "NEUTRAL": make_const(0.0, 0.0),
        "NASH(0,0,toll=1)": make_const(0.0, 1.0),
    }
    for name, fn in baselines.items():
        m = run_policy(env, fn, args.episodes)
        print(f"  {name}: reward={m['reward']:8.1f} r_pdn={m['r_pdn']:7.1f} "
              f"r_tn={m['r_tn']:8.1f} vviol={m['vviol']:6.1f} "
              f"served={m['served']:6.0f} queue={m['queue']:5.0f}")

    # joint-optimum policy if action dims allow the 2-group split
    if pa_dim >= 8:
        def joint_fn(obs_pdn, obs_tn):
            pa = np.full(pa_dim, 0.0)
            pa[:4] = 1.0          # weak stations high price (33-bus design)
            ta = np.full(ta_dim, 1.0)
            return pa, ta
        m = run_policy(env, joint_fn, args.episodes)
        print(f"  JOINT(weak+1,strong0,toll1): reward={m['reward']:8.1f} "
              f"r_pdn={m['r_pdn']:7.1f} r_tn={m['r_tn']:8.1f} "
              f"vviol={m['vviol']:6.1f} served={m['served']:6.0f} "
              f"queue={m['queue']:5.0f}")


if __name__ == "__main__":
    main()
