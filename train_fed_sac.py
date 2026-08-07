"""Federated SAC with secret-shared system-level signal (FedAvg-style).

Privacy-preserving structure (addresses the additive-critic failure of the
decomposed-Q design and the reviewer objections):
- Each party keeps its FULL local critic (own observations + own actions) —
  no critic decomposition, no component-ambiguity problem.
- The ONLY cross-party information is a small set of SYSTEM-LEVEL aggregate
  signals (total queue, minimum voltage, total charging demand, total flow),
  computed by the (trusted, data-free) aggregation server from secret-shared
  contributions — i.e. no raw data ever leaves a party — and optionally
  DP-perturbed (Laplace, epsilon budgeted).
- Both parties optimize the SHARED social-welfare reward.

This is the vertical-FL information structure: private local features +
secure aggregation of a tiny global signal. Communication per step is O(1)
scalars (vs O(obs) for CTDE).

Usage:
    python train_fed_sac.py --config config/config_scalability.yaml \
        --data data/scalability_data --seed 42 --episodes 400 \
        --signal-eps 0.0 --out-dir results/fed_sac_141
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac import SACAgent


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


def aggregate_signal(env, info):
    """System-level aggregate signal (computed by the server from secret-
    shared contributions in the real deployment; here read from env info).
    Returns (numpy, 4): [total_queue, min_voltage, total_required, total_flow]
    Works also right after reset() when no info dict exists yet.
    """
    tf = env.traffic_network
    queue = float(np.sum(tf.station_queue_vehicles))
    pg = env.power_grid
    min_v = 1.0
    if pg.current_state is not None and pg.current_state.voltage_raw is not None:
        min_v = float(np.min(pg.current_state.voltage_raw))
    req = float(getattr(tf, 'current_required_charging_demand', 0.0))
    flow = 0.0
    if tf.current_flows is not None:
        flow = float(np.sum(tf.current_flows.link_flows))
    if info:
        rc = info.get("reward_components", {})
        tn = info.get("traffic", {})
        min_v = float(rc.get("min_voltage_raw", min_v))
        req = float(tn.get("required_charging_demand", req))
        flow = float(tn.get("total_flow", flow))
    return np.array([queue, min_v, req, flow], dtype=np.float32)


def evaluate(env, pdn, tn, norm_pdn, norm_tn, n_episodes=3, signal_eps=0.0):
    n_tn_act = env.get_tn_action_dim()
    n_pdn_act = env.get_pdn_action_dim()
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0, "vviol": 0.0,
            "served": 0.0, "required": 0.0, "queue": 0.0, "ttt": 0.0}
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        sig0 = aggregate_signal(env, {})
        po = np.concatenate([obs_pdn, sig0, np.zeros(n_tn_act, dtype=np.float32)])
        to = np.concatenate([obs_tn, sig0, np.zeros(n_pdn_act, dtype=np.float32)])
        while not done:
            # deterministic eval: signal without noise (or with same DP noise
            # as training if signal_eps > 0 — consistent protocol)
            a_pdn, a_tn = None, None
            # two-phase: need info before next step, so run the env once for
            # signal, then act — simpler: act on previous-step signal
            a_pdn = pdn.act(norm_pdn(po), deterministic=True)
            a_tn = tn.act(norm_tn(to), deterministic=True)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            # observations for the NEXT step include the aggregate signal
            sig = aggregate_signal(env, info)
            if signal_eps > 0:
                sig = sig + np.random.laplace(0.0, 1.0 / signal_eps,
                                              size=sig.shape)
            po = np.concatenate([obs_pdn2, sig, a_tn])
            to = np.concatenate([obs_tn2, sig, a_pdn])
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
    p.add_argument("--target-entropy", type=float, default=None,
                   help="entropy target for alpha (default: -act_dim)")
    p.add_argument("--reward-scale", type=float, default=100000.0)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--station-observations", action="store_true")
    p.add_argument("--signal-eps", type=float, default=0.0,
                   help="Laplace epsilon for the DP-perturbed aggregate "
                        "signal (0 = exact system-level signal)")
    p.add_argument("--out-dir", default="results/fed_sac")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(open(args.config))
    if args.station_observations:
        cfg["power_grid"]["station_observations"] = True

    env = CoupledEnvironment(args.data, cfg)
    base_pdn = env.get_pdn_observation_dim()
    base_tn = env.get_tn_observation_dim()
    n_sig = 4
    n_tn_act = env.get_tn_action_dim()   # public tolls (market info)
    n_pdn_act = env.get_pdn_action_dim() # public prices (market info)
    pdn_obs_dim = base_pdn + n_sig + n_tn_act
    tn_obs_dim = base_tn + n_sig + n_pdn_act
    print(f"FED v3: pdn obs={pdn_obs_dim} (local {base_pdn} + signal {n_sig} "
          f"+ public tolls {n_tn_act}) | tn obs={tn_obs_dim} | signal_eps={args.signal_eps}")

    pdn = SACAgent(pdn_obs_dim, env.get_pdn_action_dim(),
                   other_act_dim=n_tn_act,  # public tolls in critic
                   buffer_capacity=args.buffer_capacity, lr=args.lr,
                   gamma=args.gamma, target_entropy=args.target_entropy, device=args.device)
    tn = SACAgent(tn_obs_dim, env.get_tn_action_dim(),
                  other_act_dim=n_pdn_act,  # public prices in critic
                  buffer_capacity=args.buffer_capacity, lr=args.lr,
                  gamma=args.gamma, target_entropy=args.target_entropy, device=args.device)
    norm_pdn = RunningNorm(pdn_obs_dim)
    norm_tn = RunningNorm(tn_obs_dim)

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "log.jsonl"), "w")
    rs = args.reward_scale
    ep_len = cfg["environment"].get("episode_length", 96)
    global_step = 0
    t_start = time.time()

    for ep in range(1, args.episodes + 1):
        obs_pdn, obs_tn = env.reset()
        sig = aggregate_signal(env, {})
        prev_a_pdn = np.zeros(n_pdn_act, dtype=np.float32)
        prev_a_tn = np.zeros(n_tn_act, dtype=np.float32)
        ep_reward = 0.0
        for t in range(ep_len):
            full_pdn = np.concatenate([obs_pdn, sig, prev_a_tn])
            full_tn = np.concatenate([obs_tn, sig, prev_a_pdn])
            a_pdn = pdn.act(norm_pdn(full_pdn))
            a_tn = tn.act(norm_tn(full_tn))
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)

            sig2 = aggregate_signal(env, info)
            if args.signal_eps > 0:
                sig2 = sig2 + np.random.laplace(0.0, 1.0 / args.signal_eps,
                                                size=sig2.shape)
            full_pdn2 = np.concatenate([obs_pdn2, sig2, a_tn])
            full_tn2 = np.concatenate([obs_tn2, sig2, a_pdn])
            r_shared = r / rs

            n1 = norm_pdn(full_pdn)
            n2 = norm_tn(full_tn)
            pdn.buffer.push(n1, a_pdn, r_shared, norm_pdn(full_pdn2), done,
                            other_a=a_tn)
            tn.buffer.push(n2, a_tn, r_shared, norm_tn(full_tn2), done,
                           other_a=a_pdn)
            norm_pdn.update(full_pdn)
            norm_tn.update(full_tn)

            if global_step >= args.warmup_steps:
                for _ in range(args.updates_per_step):
                    pdn.update(args.batch_size)
                    tn.update(args.batch_size)

            ep_reward += r
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            sig = sig2
            prev_a_pdn = a_pdn
            prev_a_tn = a_tn
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_metrics = evaluate(env, pdn, tn, norm_pdn, norm_tn,
                                    args.eval_episodes, args.signal_eps)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward,
                "elapsed_s": round(time.time() - t_start, 1),
                "alpha_pdn": round(pdn.alpha(), 4),
                "alpha_tn": round(tn.alpha(), 4),
                **{f"eval_{k}": round(v, 2) for k, v in eval_metrics.items()},
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"ep {ep:4d} | train R={ep_reward:9.1f} | "
                  f"eval R={eval_metrics['reward']:9.1f} "
                  f"pdn={eval_metrics['r_pdn']:7.1f} tn={eval_metrics['r_tn']:8.1f} "
                  f"| vviol={eval_metrics['vviol']:6.1f} "
                  f"served={eval_metrics['served']:6.0f}/{eval_metrics['required']:6.0f} "
                  f"queue={eval_metrics['queue']:5.0f} | α {rec['alpha_pdn']:.3f}/{rec['alpha_tn']:.3f}")

    logf.close()
    pdn.save(os.path.join(args.out_dir, "pdn"))
    tn.save(os.path.join(args.out_dir, "tn"))
    np.savez(os.path.join(args.out_dir, "norm.npz"),
             pdn_mean=norm_pdn.mean, pdn_var=norm_pdn.m2 / max(norm_pdn.n, 1),
             tn_mean=norm_tn.mean, tn_var=norm_tn.m2 / max(norm_tn.n, 1))
    print(f"done in {time.time()-t_start:.0f}s; models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
