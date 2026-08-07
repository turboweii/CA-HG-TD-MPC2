"""Train CTDE SAC (centralized critic, full information) on the 141-bus env.

Both actors see the FULL observation; one shared centralized critic learns
the social-welfare value of (full_obs, price_action, toll_action). This is
the "open information" upper bound for the privacy-preserving methods.

Usage:
    python train_ctde_sac.py --config config/config_scalability.yaml \
        --data data/scalability_data --seed 42 --episodes 400 \
        --out-dir results/ctde_sac_141_seed42
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac_ctde import CTDESAC
from src.rl.secretsharing import SecretSharer
from src.rl.rdp import optimal_epsilon


class RunningNorm:
    def __init__(self, dim, eps=1e-5):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.n = 0
        self.eps = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def __call__(self, x):
        var = self.m2 / max(self.n, 1)
        return ((np.asarray(x, dtype=np.float64) - self.mean)
                / np.sqrt(var + self.eps)).astype(np.float32)


def _agg_state(obs_pdn, obs_tn, sharer, rng=None):
    """State aggregation. Plain: concat. SMC: additive secret sharing —
    each party encodes its state, splits into shares, the server sums the
    shares and decodes to the (reconstructed) concatenated state. The server
    sees the state (trusted-server model); parties never see each other's."""
    if sharer is None:
        return np.concatenate([obs_pdn, obs_tn])
    if rng is None:
        rng = np.random.default_rng(0)
    v = np.concatenate([obs_pdn, obs_tn])
    s1, s2 = sharer.share(v, rng)
    return sharer.decode(sharer.add(s1, s2))


def evaluate(env, agent, norm_full, n_episodes=3, reward_scale=1.0, sharer=None):
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0, "vviol": 0.0,
            "served": 0.0, "required": 0.0, "queue": 0.0, "ttt": 0.0}
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        while not done:
            full = _agg_state(obs_pdn, obs_tn, sharer)
            a_pdn = agent.act_pdn(norm_full(full), deterministic=True)
            a_tn = agent.act_tn(norm_full(full), deterministic=True)
            # CTDE is the PURE-SAC full-information upper bound: no physics
            # safety layer (that is a PIP-SAC method component)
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
    out = {k: v / n_episodes for k, v in sums.items() if k != "queue"}
    out["queue"] = sums["queue"]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config_scalability.yaml")
    p.add_argument("--data", default="data/scalability_data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=200_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--reward-scale", type=float, default=100.0)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--station-observations", action="store_true")
    p.add_argument("--smc", "--smpc", action="store_true",
                   help="SMPC mode: states and critic gradients are aggregated "
                        "through additive secret sharing (parties never see "
                        "each other's raw state); optionally add DP noise")
    p.add_argument("--dp-sigma", type=float, default=0.0,
                   help="Gaussian noise std (x clip) on the aggregated critic "
                        "gradient (DP-SGD, RDP budgeted)")
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--out-dir", default="results/ctde_sac")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(open(args.config))
    if args.station_observations:
        cfg["power_grid"]["station_observations"] = True

    env = CoupledEnvironment(args.data, cfg)
    pdn_obs_dim = env.get_pdn_observation_dim()
    tn_obs_dim = env.get_tn_observation_dim()
    full_dim = pdn_obs_dim + tn_obs_dim
    sharer = SecretSharer() if args.smc else None
    pdn_act_dim = env.get_pdn_action_dim()
    tn_act_dim = env.get_tn_action_dim()
    print(f"CTDE: full obs={full_dim} | pdn act={pdn_act_dim} tn act={tn_act_dim}")

    agent = CTDESAC(full_dim, pdn_act_dim, tn_act_dim,
                    buffer_capacity=args.buffer_capacity,
                    lr=args.lr, gamma=args.gamma, dp_sigma=args.dp_sigma,
                    clip_norm=args.clip_norm, device=args.device)
    norm_full = RunningNorm(full_dim)

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "log.jsonl"), "w")
    rs = args.reward_scale
    ep_len = cfg["environment"].get("episode_length", 96)
    global_step = 0
    t_start = time.time()

    for ep in range(1, args.episodes + 1):
        obs_pdn, obs_tn = env.reset()
        ep_reward = 0.0
        for t in range(ep_len):
            full = _agg_state(obs_pdn, obs_tn, sharer)
            a_pdn = agent.act_pdn(norm_full(full))
            a_tn = agent.act_tn(norm_full(full))
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            full2 = _agg_state(obs_pdn2, obs_tn2, sharer)

            n_full = norm_full(full)
            agent.buffer.push(n_full, a_pdn, a_tn, r / rs,
                              norm_full(full2), done)
            norm_full.update(full)

            if global_step >= args.warmup_steps:
                for _ in range(args.updates_per_step):
                    agent.update(args.batch_size)

            ep_reward += r
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_metrics = evaluate(env, agent, norm_full,
                                    args.eval_episodes, rs, sharer)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward,
                "elapsed_s": round(time.time() - t_start, 1),
                "alpha_pdn": round(agent.alpha_pdn(), 4),
                "alpha_tn": round(agent.alpha_tn(), 4),
                **{f"eval_{k}": round(v, 2) for k, v in eval_metrics.items()},
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"ep {ep:4d} | train R={ep_reward:8.1f} | "
                  f"eval R={eval_metrics['reward']:8.1f} "
                  f"pdn={eval_metrics['r_pdn']:7.1f} tn={eval_metrics['r_tn']:8.1f} "
                  f"| vviol={eval_metrics['vviol']:6.1f} "
                  f"served={eval_metrics['served']:6.0f}/{eval_metrics['required']:6.0f} "
                  f"queue={eval_metrics['queue']:5.0f} | α {rec['alpha_pdn']:.3f}/{rec['alpha_tn']:.3f}")

    logf.close()
    agent.save(os.path.join(args.out_dir, "ctde"))
    np.savez(os.path.join(args.out_dir, "norm.npz"),
             full_mean=norm_full.mean, full_var=norm_full.m2 / max(norm_full.n, 1))
    print(f"done in {time.time()-t_start:.0f}s; models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
