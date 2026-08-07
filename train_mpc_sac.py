"""Train privacy-preserving VFL-SMPC SAC (v2: secret-shared gradient DP).

Protocol per critic update round:
  1. Both parties compute their LOCAL target-Q share; each sends one secret
     share to the (data-free, trusted) aggregation server.
  2. Server sums the shares -> joint target-Q value (public system-level
     signal; optionally Laplace-perturbed for defense-in-depth).
  3. Both parties compute LOCAL critic gradients from the joint target and
     split them with additive secret sharing; one share each goes to the
     server.
  4. Server recovers ONLY the SUM of the two gradients, adds Gaussian noise
     N(0, dp_sigma^2) [DP-SGD; eps/delta budgeted via RDP], and returns the
     noisy aggregated gradient.
  5. Both parties apply it to their additive critic share (manual SGD step).

No raw states, features, or per-party gradients ever leave a party. The
(eps, delta) guarantee for the chosen dp_sigma and number of rounds is
printed via the RDP accountant.

Usage:
    python train_mpc_sac.py --config config/config_scalability.yaml \
        --data data/scalability_data --seed 42 --episodes 400 \
        --dp-sigma 0.01 --out-dir results/mpc_sac_141
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac_mpc import MPCSACAgent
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


def evaluate(env, pdn, tn, norm_pdn, norm_tn, n_episodes=3):
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0, "vviol": 0.0,
            "served": 0.0, "required": 0.0, "queue": 0.0, "ttt": 0.0}
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        while not done:
            a_pdn = pdn.act(norm_pdn(obs_pdn), deterministic=True)
            a_tn = tn.act(norm_tn(obs_tn), deterministic=True)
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


def aligned_batch(pdn, tn, idx):
    return (pdn.buffer.obs[idx], pdn.buffer.acts[idx],
            pdn.buffer.rews[idx], pdn.buffer.obs2[idx],
            pdn.buffer.dones[idx]), \
           (tn.buffer.obs[idx], tn.buffer.acts[idx],
            tn.buffer.rews[idx], tn.buffer.obs2[idx],
            tn.buffer.dones[idx])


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
    p.add_argument("--reward-scale", type=float, default=100000.0)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--station-observations", action="store_true")
    p.add_argument("--dp-sigma", type=float, default=0.0,
                   help="Gaussian noise std as a MULTIPLE of the gradient "
                        "clip norm C (DP-SGD). eps/delta via RDP accountant.")
    p.add_argument("--clip-norm", type=float, default=1.0,
                   help="DP-SGD gradient clip norm C")
    p.add_argument("--q-noise-eps", type=float, default=0.0,
                   help="Laplace noise on the joint Q value signal "
                        "(defense-in-depth; default 0 = exact value signal)")
    p.add_argument("--out-dir", default="results/mpc_sac")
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
    pdn_act_dim = env.get_pdn_action_dim()
    tn_act_dim = env.get_tn_action_dim()
    print(f"MPC/VFL v2: pdn obs={pdn_obs_dim} act={pdn_act_dim} | "
          f"tn obs={tn_obs_dim} act={tn_act_dim} | "
          f"dp_sigma={args.dp_sigma} q_noise_eps={args.q_noise_eps}")

    pdn = MPCSACAgent("pdn", pdn_obs_dim, pdn_act_dim,
                      buffer_capacity=args.buffer_capacity, lr=args.lr,
                      gamma=args.gamma, dp_sigma=args.dp_sigma,
                      q_dp_epsilon=args.q_noise_eps, device=args.device)
    tn = MPCSACAgent("tn", tn_obs_dim, tn_act_dim,
                     buffer_capacity=args.buffer_capacity, lr=args.lr,
                     gamma=args.gamma, dp_sigma=args.dp_sigma,
                     q_dp_epsilon=args.q_noise_eps, device=args.device)
    pdn.clip_norm = tn.clip_norm = args.clip_norm
    norm_pdn = RunningNorm(pdn_obs_dim)
    norm_tn = RunningNorm(tn_obs_dim)
    sharer = SecretSharer()

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "log.jsonl"), "w")
    rs = args.reward_scale
    ep_len = cfg["environment"].get("episode_length", 96)
    global_step = 0
    rounds = 0
    t_start = time.time()

    for ep in range(1, args.episodes + 1):
        obs_pdn, obs_tn = env.reset()
        ep_reward = 0.0
        for t in range(ep_len):
            a_pdn = pdn.act(norm_pdn(obs_pdn))
            a_tn = tn.act(norm_tn(obs_tn))
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            r_shared = r / rs

            n_pdn = norm_pdn(obs_pdn)
            n_tn = norm_tn(obs_tn)
            pdn.buffer.push(n_pdn, a_pdn, r_shared, norm_pdn(obs_pdn2), done)
            tn.buffer.push(n_tn, a_tn, r_shared, norm_tn(obs_tn2), done)
            norm_pdn.update(obs_pdn)
            norm_tn.update(obs_tn)

            if global_step >= args.warmup_steps:
                for _ in range(args.updates_per_step):
                    bs = args.batch_size
                    rng = np.random.default_rng(global_step * 7 + rounds)
                    cap = min(len(pdn.buffer), len(tn.buffer))
                    if cap < bs:
                        break
                    idx = rng.integers(0, cap, size=bs)
                    batch_pdn, batch_tn = aligned_batch(pdn, tn, idx)
                    sp = batch_pdn[3]; st = batch_tn[3]

                    # 1) joint target-Q via secret-shared aggregation
                    with torch.no_grad():
                        a2p = pdn.policy.sample(
                            torch.as_tensor(sp, device=pdn.device)).cpu().numpy()
                        a2t = tn.policy.sample(
                            torch.as_tensor(st, device=tn.device)).cpu().numpy()
                        lp2p = pdn.policy.log_prob(
                            torch.as_tensor(sp, device=pdn.device),
                            torch.as_tensor(a2p, device=pdn.device)
                        ).cpu().numpy()
                        lp2t = tn.policy.log_prob(
                            torch.as_tensor(st, device=tn.device),
                            torch.as_tensor(a2t, device=tn.device)
                        ).cpu().numpy()
                        qp_next = pdn.joint_q_on(sp, a2p, target=True)
                        qt_next = tn.joint_q_on(st, a2t, target=True)
                    # both send one share to the server; server sums
                    s1_p, s2_p = sharer.share(qp_next, rng)
                    s1_t, s2_t = sharer.share(qt_next, rng)
                    joint_q = sharer.decode(
                        sharer.add(s1_p + s1_t, s2_p + s2_t))
                    if args.q_noise_eps > 0:
                        joint_q = joint_q + np.random.laplace(
                            0.0, 1.0 / args.q_noise_eps, size=joint_q.shape)

                    # 2) local critic gradients -> secret shares to server
                    g_pdn = pdn.critic_grad_shares(
                        batch_pdn, joint_q, other_logp_next=lp2t,
                        other_alpha=tn.alpha(), rng=rng)
                    g_tn = tn.critic_grad_shares(
                        batch_tn, joint_q, other_logp_next=lp2p,
                        other_alpha=pdn.alpha(), rng=rng)

                    # 3) server: sum shares (recovers only the SUM), DP noise
                    agg = sharer.decode(sharer.add(
                        g_pdn + pdn._local_grad_share,
                        g_tn + tn._local_grad_share))
                    if args.dp_sigma > 0:
                        agg = agg + np.random.normal(
                            0.0, args.dp_sigma * args.clip_norm,
                            size=agg.shape)

                    # 4) both parties apply the noisy aggregated gradient
                    pdn.apply_noisy_agg_grad(agg)
                    tn.apply_noisy_agg_grad(agg)

                    # 5) actor updates with joint-Q value signal
                    with torch.no_grad():
                        ap = batch_pdn[1]; at = batch_tn[1]
                        qp_cur = pdn.joint_q_on(batch_pdn[0], ap)
                        qt_cur = tn.joint_q_on(batch_tn[0], at)
                    pdn.update_actor(batch_pdn, other_q=qt_cur)
                    tn.update_actor(batch_tn, other_q=qp_cur)
                    rounds += 1

            ep_reward += r
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_metrics = evaluate(env, pdn, tn, norm_pdn, norm_tn,
                                    args.eval_episodes)
            eps_dp = (optimal_epsilon(args.dp_sigma, max(rounds, 1))
                      if args.dp_sigma > 0 else None)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward, "rounds": rounds,
                "elapsed_s": round(time.time() - t_start, 1),
                "dp_eps_delta1e-5": (round(eps_dp, 2) if eps_dp else None),
                "alpha_pdn": round(pdn.alpha(), 4),
                "alpha_tn": round(tn.alpha(), 4),
                **{f"eval_{k}": round(v, 2) for k, v in eval_metrics.items()},
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            eps_str = f" eps={eps_dp:.2f}" if eps_dp else ""
            print(f"ep {ep:4d} | train R={ep_reward:9.1f} | "
                  f"eval R={eval_metrics['reward']:9.1f} "
                  f"pdn={eval_metrics['r_pdn']:7.1f} tn={eval_metrics['r_tn']:8.1f} "
                  f"| vviol={eval_metrics['vviol']:6.1f} "
                  f"served={eval_metrics['served']:6.0f}/{eval_metrics['required']:6.0f} "
                  f"queue={eval_metrics['queue']:5.0f}{eps_str} | "
                  f"α {rec['alpha_pdn']:.3f}/{rec['alpha_tn']:.3f}")

    logf.close()
    pdn.save(os.path.join(args.out_dir, "mpc"))
    tn.save(os.path.join(args.out_dir, "mpc"))
    np.savez(os.path.join(args.out_dir, "norm.npz"),
             pdn_mean=norm_pdn.mean, pdn_var=norm_pdn.m2 / max(norm_pdn.n, 1),
             tn_mean=norm_tn.mean, tn_var=norm_tn.m2 / max(norm_tn.n, 1))
    if args.dp_sigma > 0:
        print(f"RDP guarantee: eps={optimal_epsilon(args.dp_sigma, max(rounds,1)):.2f} "
              f"(delta=1e-5) after {rounds} rounds")
    print(f"done in {time.time()-t_start:.0f}s; models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
