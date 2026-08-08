"""Train two independent SAC agents on the coupled environment.

Each agent observes only its local subsystem and has its own replay, actor and
critic.  By default both optimize the same transfer-neutral system reward as
PIP/CTDE; the baseline therefore isolates decentralized information/credit
assignment rather than silently changing the objective.  ``--local-rewards``
is retained as an explicit information-asymmetry ablation.

Usage:
    python train_independent_sac.py --config config/config_physical.yaml \
        --data data --seed 42 --episodes 400 --out-dir results/ind_sac_33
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
from src.rl.physics_projection import physics_projection
from src.utils.benchmarks import (
    measure_neutral_reward, delta_cost_kpd, delta_cost_pct,
)


class RunningNorm:
    """Incremental (Welford) observation normalization."""

    def __init__(self, dim: int, eps: float = 1e-5):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.n = 0
        self.eps = eps

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        var = self.m2 / max(self.n, 1)
        return ((np.asarray(x, dtype=np.float64) - self.mean)
                / np.sqrt(var + self.eps)).astype(np.float32)

    def finalize(self):
        """Freeze the statistics (used at eval time)."""
        return self


def tn_with_time(obs_tn, pdn_time):
    """TN local observation plus the public normalized decision clock."""
    return np.concatenate([[float(pdn_time)], np.asarray(obs_tn)])


def evaluate(env, pdn, tn, norm_pdn, norm_tn, n_episodes=3,
             reward_scale=1.0):
    """Deterministic evaluation; returns averaged metrics."""
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0,
            "vviol": 0.0, "served": 0.0, "required": 0.0,
            "queue": 0.0, "ttt": 0.0}
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        ep_peak_queue = 0.0
        while not done:
            a_pdn = pdn.act(norm_pdn(obs_pdn), deterministic=True)
            a_tn = tn.act(
                norm_tn(tn_with_time(obs_tn, obs_pdn[0])),
                deterministic=True,
            )
            a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            rc = info["reward_components"]
            tn_info = info["traffic"]
            sums["reward"] += r
            sums["r_pdn"] += rc["r_pdn"]
            sums["r_tn"] += rc["r_tn"]
            sums["vviol"] += rc["voltage_violation"]
            sums["served"] += float(np.sum(info["ev_demand"]))
            sums["required"] += float(tn_info.get("required_charging_demand", 0.0))
            ep_peak_queue = max(
                ep_peak_queue,
                float(np.sum(env.traffic_network.station_queue_vehicles)),
            )
            sums["ttt"] += tn_info.get("total_travel_time", 0.0)
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
        sums["queue"] += ep_peak_queue
    out = {k: v / n_episodes for k, v in sums.items() if k != "queue"}
    out["queue"] = sums["queue"] / n_episodes
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config_physical.yaml")
    p.add_argument("--data", default="data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=None,
                   help="held-out scenario stream (default: seed+100000)")
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=200_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--actor-lr", type=float, default=1e-5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target-entropy", type=float, default=None,
                   help="entropy target for alpha (default: -act_dim)")
    p.add_argument("--reward-scale", type=float, default=100.0,
                   help="divide the shared system reward before critic updates")
    p.add_argument("--no-reward-centering", dest="reward_centering",
                   action="store_false",
                   help="ablation: learn absolute reward instead of subtracting "
                        "the action-independent neutral per-step baseline")
    p.set_defaults(reward_centering=True)
    p.add_argument("--init-alpha", type=float, default=0.005)
    p.add_argument("--alpha-min", type=float, default=0.001)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=2000,
                   help="steps before updating (fill the buffer)")
    p.add_argument("--critic-prefit-steps", type=int, default=1000,
                   help="critic-only updates after replay warmup")
    p.add_argument("--policy-delay", type=int, default=4,
                   help="one actor/temperature update per N critic updates")
    p.add_argument("--actor-prox-coef", type=float, default=2.0,
                   help="trust-region penalty to replay behavior actions")
    p.add_argument("--actor-q-scale", type=float, default=1.0,
                   help="adaptive actor Q coefficient numerator")
    p.add_argument("--station-observations", action="store_true",
                   help="enable per-station PDN observation blocks")
    p.add_argument("--local-rewards", "--projected-rewards",
                   dest="local_rewards", action="store_true",
                   help="ablation: independent agents optimize their OWN network-side "
                        "cost projection (PDN: gen+purchase+carbon+voltage+"
                        "loss, NO queue/unserved; TN: travel+congestion, NO "
                        "grid). The missing cross-network costs are exactly "
                        "the information asymmetry that makes independent "
                        "RL degrade vs joint.")
    p.add_argument("--out-dir", default="results/ind_sac")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(open(args.config))
    if args.station_observations:
        cfg["power_grid"]["station_observations"] = True

    eval_seed = args.eval_seed if args.eval_seed is not None \
        else args.seed + 100_000
    env = CoupledEnvironment(args.data, cfg, seed=args.seed)
    eval_env = CoupledEnvironment(args.data, cfg, seed=eval_seed)
    neutral = measure_neutral_reward(
        cfg, args.data, episodes=args.eval_episodes, seed=eval_seed)
    pdn_obs_dim = env.get_pdn_observation_dim()
    tn_obs_dim = env.get_tn_observation_dim() + 1
    pdn_act_dim = env.get_pdn_action_dim()
    tn_act_dim = env.get_tn_action_dim()
    print(f"dims: pdn obs={pdn_obs_dim} act={pdn_act_dim} | "
          f"tn obs={tn_obs_dim} act={tn_act_dim}")

    pdn = SACAgent(pdn_obs_dim, pdn_act_dim, buffer_capacity=args.buffer_capacity,
                   lr=args.lr, gamma=args.gamma,
                   target_entropy=args.target_entropy,
                   init_alpha=args.init_alpha, alpha_min=args.alpha_min,
                   actor_lr=args.actor_lr, policy_delay=args.policy_delay,
                   actor_prox_coef=args.actor_prox_coef,
                   actor_q_scale=args.actor_q_scale,
                   device=args.device)
    tn = SACAgent(tn_obs_dim, tn_act_dim, buffer_capacity=args.buffer_capacity,
                  lr=args.lr, gamma=args.gamma,
                  target_entropy=args.target_entropy,
                  init_alpha=args.init_alpha, alpha_min=args.alpha_min,
                  actor_lr=args.actor_lr, policy_delay=args.policy_delay,
                  actor_prox_coef=args.actor_prox_coef,
                  actor_q_scale=args.actor_q_scale,
                  device=args.device)
    norm_pdn = RunningNorm(pdn_obs_dim)
    norm_tn = RunningNorm(tn_obs_dim)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "log.jsonl")
    logf = open(log_path, "w")
    rs = args.reward_scale

    ep_len = cfg["environment"].get("episode_length", 96)
    reward_center = (neutral / ep_len) if args.reward_centering else 0.0
    global_step = 0
    t_start = time.time()

    for ep in range(1, args.episodes + 1):
        obs_pdn, obs_tn = env.reset()
        ep_reward = ep_reward_pdn = ep_reward_tn = 0.0
        for t in range(ep_len):
            # Observe once, update the online statistics once, then act.  This
            # prevents the very first raw state (flows O(1e2), voltage O(1))
            # from being divided by sqrt(eps) and saturating an untrained actor.
            tn_state = tn_with_time(obs_tn, obs_pdn[0])
            norm_pdn.update(obs_pdn)
            norm_tn.update(tn_state)
            a_pdn = pdn.act(norm_pdn(obs_pdn))
            a_tn = tn.act(norm_tn(tn_state))
            # Project actions by grid/traffic physics before execution; store
            # the PROJECTED actions in the buffer so the critic only sees
            # feasible actions. Same safety layer as PIP/CTDE (fair comparison:
            # the only variable that differs is information sharing).
            a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            rc = info["reward_components"]
            if args.local_rewards:
                # Information-asymmetry objectives: each agent optimizes only
                # its own network-side costs. PDN sees NO queue/unserved
                # (so it over-sheds demand, hurting the system), TN sees NO
                # grid costs (so tolls ignore voltage).
                r_pdn = -(
                    rc["local_gen_cost"] + rc["grid_purchase_cost"]
                    + rc["carbon_cost"] + rc["voltage_violation"]
                    + rc["power_loss_cost"]
                ) / rs
                r_tn = -(
                    rc["travel_cost"] + rc["congestion_cost"]
                ) / rs
            else:
                # Fixed-horizon baseline centering is policy invariant: every
                # trajectory loses the same action-independent constant.  It
                # lets Q learn the relative gain over NEUTRAL instead of a
                # large common absolute-cost offset.
                r_pdn = (r - reward_center) / rs
                r_tn = (r - reward_center) / rs

            # Store raw observations; normalize each sampled batch with one
            # current RunningNorm snapshot.
            pdn.buffer.push(obs_pdn, a_pdn, r_pdn, obs_pdn2, done)
            tn_state2 = tn_with_time(obs_tn2, obs_pdn2[0])
            tn.buffer.push(tn_state, a_tn, r_tn, tn_state2, done)
            if global_step >= args.warmup_steps:
                actor_live = global_step >= (
                    args.warmup_steps + args.critic_prefit_steps)
                for _ in range(args.updates_per_step):
                    pdn.update(args.batch_size, norm_pdn,
                               update_actor=actor_live)
                    tn.update(args.batch_size, norm_tn,
                              update_actor=actor_live)

            ep_reward += r
            ep_reward_pdn += r_pdn
            ep_reward_tn += r_tn
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            # Reuse the same held-out days at every checkpoint so curve changes
            # measure policy learning, not a different random evaluation draw.
            eval_env.seed(eval_seed)
            eval_metrics = evaluate(
                eval_env, pdn, tn, norm_pdn, norm_tn,
                args.eval_episodes, rs)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward,
                "train_r_pdn": ep_reward_pdn * rs,
                "train_r_tn": ep_reward_tn * rs,
                "elapsed_s": round(time.time() - t_start, 1),
                "alpha_pdn": round(pdn.alpha(), 4),
                "alpha_tn": round(tn.alpha(), 4),
                **{f"eval_{k}": round(v, 2) for k, v in eval_metrics.items()},
                "eval_dW_cost": round(delta_cost_kpd(eval_metrics["reward"], neutral), 2),
                "eval_dW_pct": round(delta_cost_pct(eval_metrics["reward"], neutral), 2),
                "neutral": round(neutral, 1),
                "train_reward_center_per_step": round(reward_center, 4),
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"ep {ep:4d} | train R={ep_reward:8.1f} "
                  f"(pdn={ep_reward_pdn*rs:7.1f} tn={ep_reward_tn*rs:8.1f}) | "
                  f"eval R={eval_metrics['reward']:8.1f} "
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
