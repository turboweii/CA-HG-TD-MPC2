"""Non-IID robustness evaluation (R3#4): evaluate trained PIP-SAC policies
under stochastic demand / renewable / load scenarios (uncertainty-enabled
config), over multiple evaluation seeds.

Usage:
    python eval_scenario_robust.py --run-dir results/pip_nc_s42 \
        --config config/config_scalability_non_iid.yaml --n-eval 8
"""
import argparse
import os

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from train_pip_sac import PIPParty, physics_projection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--config", default="config/config_scalability_non_iid.yaml")
    p.add_argument("--data", default="data/scalability_data")
    p.add_argument("--n-eval", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--prefix", default="pip",
                   help="model file prefix (pip for PIP-SAC, ctde for CTDE)")
    p.add_argument("--no-projection", action="store_true",
                   help="evaluate RAW actor outputs without the physics "
                        "safety projection (diagnostic: isolates the "
                        "projection's contribution to each policy)")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg["power_grid"]["station_observations"] = True

    # policy dims: infer from a throwaway env
    tmp = CoupledEnvironment(args.data, cfg)
    pdn_dim, tn_dim = tmp.get_pdn_action_dim(), tmp.get_tn_action_dim()
    pdn_obs_dim = tmp.get_pdn_observation_dim()
    tn_obs_dim = tmp.get_tn_observation_dim()

    def eval_one(env):
        """Run one stochastic episode with the loaded policies."""
        obs_pdn, obs_tn = env.reset()
        done = False
        total = {k: 0.0 for k in
                 ["reward", "r_pdn", "r_tn", "vviol", "served",
                  "required", "queue", "ttt"]}
        while not done:
            if args.prefix == "ctde":
                full = np.concatenate([obs_pdn, obs_tn])
                nf = (full - norm_full[0]) / np.sqrt(norm_full[1] + 1e-5)
                a_pdn = agent.act_pdn(nf, deterministic=True)
                a_tn = agent.act_tn(nf, deterministic=True)
                # CTDE = pure-SAC upper bound: no physics safety layer
            elif args.prefix == "ind":
                n_pdn = (obs_pdn - norm_pdn[0]) / np.sqrt(norm_pdn[1] + 1e-5)
                n_tn = (obs_tn - norm_tn[0]) / np.sqrt(norm_tn[1] + 1e-5)
                a_pdn = pdn.act(n_pdn, deterministic=True)
                a_tn = tn.act(n_tn, deterministic=True)
            else:
                a_pdn = pdn.act(obs_pdn, deterministic=True)
                a_tn = tn.act(obs_tn, deterministic=True)
                if not args.no_projection:
                    a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            rc = info["reward_components"]
            tn_info = info["traffic"]
            total["reward"] += r
            total["r_pdn"] += rc["r_pdn"]
            total["r_tn"] += rc["r_tn"]
            total["vviol"] += rc["voltage_violation"]
            total["served"] += float(np.sum(info["ev_demand"]))
            total["required"] += float(tn_info.get("required_charging_demand", 0.0))
            total["queue"] = max(total["queue"],
                                 float(np.sum(env.traffic_network.station_queue_vehicles)))
            total["ttt"] += tn_info.get("total_travel_time", 0.0)
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
        return total

    if args.prefix == "ctde":
        from src.rl.sac_ctde import CTDESAC
        agent = CTDESAC(pdn_obs_dim + tn_obs_dim, pdn_dim, tn_dim,
                        device=args.device)
        agent.load(os.path.join(args.run_dir, "ctde"))
        agent.pdn_policy.eval()
        agent.tn_policy.eval()
        norm_data = np.load(os.path.join(args.run_dir, "norm.npz"))
        norm_full = (norm_data["full_mean"].astype(np.float64),
                     norm_data["full_var"].astype(np.float64))
    elif args.prefix == "ind":
        # Independent SAC uses SACAgent with EXTERNAL RunningNorm (saved in
        # norm.npz). Loading its state into PIPParty would double-normalize:
        # PIPParty.act() applies its own internal (untrained) RunningNorm on
        # top of the manually normalized obs -> corrupted actions.
        from src.rl.sac import SACAgent
        pdn = SACAgent(pdn_obs_dim, pdn_dim, device=args.device)
        tn = SACAgent(tn_obs_dim, tn_dim, device=args.device)
        pdn.load(os.path.join(args.run_dir, "pdn"))
        tn.load(os.path.join(args.run_dir, "tn"))
        pdn.policy.eval()
        tn.policy.eval()
        norm_data = np.load(os.path.join(args.run_dir, "norm.npz"))
        norm_pdn = (norm_data["pdn_mean"].astype(np.float64),
                    norm_data["pdn_var"].astype(np.float64))
        norm_tn = (norm_data["tn_mean"].astype(np.float64),
                   norm_data["tn_var"].astype(np.float64))
    else:
        pdn = PIPParty("pdn", pdn_obs_dim, pdn_dim, device=args.device)
        tn = PIPParty("tn", tn_obs_dim, tn_dim, device=args.device)
        pdn.load(os.path.join(args.run_dir, args.prefix))
        tn.load(os.path.join(args.run_dir, args.prefix))
        pdn.policy.eval()
        tn.policy.eval()

    results = []
    for i in range(args.n_eval):
        seed = args.seed_base + i
        torch.manual_seed(seed)
        np.random.seed(seed)
        env = CoupledEnvironment(args.data, cfg)
        m = eval_one(env)
        results.append(m)
        print(f"seed {seed}: R={m['reward']:.1f} vviol={m['vviol']:.2f} "
              f"served={m['served']:.0f}/{m['required']:.0f} "
              f"queue={m['queue']:.1f} ttt={m['ttt']:.0f}")

    keys = ["reward", "r_pdn", "r_tn", "vviol", "queue", "ttt"]
    print("\n" + "=" * 60)
    print(f"non-IID robustness of {args.run_dir} "
          f"({args.n_eval} stochastic scenarios)")
    for k in keys:
        vals = np.array([m[k] for m in results], dtype=float)
        print(f"  {k:>8}: {vals.mean():10.2f} ± {vals.std(ddof=1):8.2f}")


if __name__ == "__main__":
    main()
