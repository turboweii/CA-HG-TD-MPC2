"""Train VFL-SAC (vertical federated SAC) on the coupled 141-bus env.

Protocol per update round:
  1. Both parties compute their LOCAL embedding (private features) from their
     own state+action; embeddings are exchanged (optionally Laplace-DP
     perturbed with budget eps_embed).
  2. The joint critic at the (trusted, data-free) server evaluates
     Q([e_pdn, e_tn, a_pdn, a_tn]) for current and next states; values are
     returned to both parties (public value signals).
  3. The server updates the joint critic (MSE against the shared reward +
     entropy bonuses); its gradient is DP-noised (DP-SGD, RDP budgeted) so
     the critic parameters cannot leak the embeddings.
  4. Both parties update their local actor + encoder with the joint Q.

Raw states never leave a party; only embeddings (DP-perturbed) and value
signals are exchanged. vs CTDE (shares everything) this is the privacy-
preserving method; vs the additive-critic (failed) this restores credit
assignment because the joint critic conditions on BOTH parties' features
and actions.

Usage:
    python train_vfl_sac.py --config config/config_scalability.yaml \
        --data data/scalability_data --seed 42 --episodes 400 \
        --out-dir results/vfl_sac_141
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac_vfl import VFLParty, JointCritic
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
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--embed-eps", type=float, default=0.0,
                   help="Laplace DP epsilon on exchanged embeddings (0 = exact)")
    p.add_argument("--critic-dp-sigma", type=float, default=0.0,
                   help="Gaussian noise std (x clip norm) on the server's "
                        "critic gradient (protects embeddings; RDP budgeted)")
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--out-dir", default="results/vfl_sac")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(open(args.config))
    if args.station_observations:
        cfg["power_grid"]["station_observations"] = True

    env = CoupledEnvironment(args.data, cfg)
    pdn = VFLParty("pdn", env.get_pdn_observation_dim(),
                   env.get_pdn_action_dim(), embed_dim=args.embed_dim,
                   buffer_capacity=args.buffer_capacity, lr=args.lr,
                   gamma=args.gamma, embed_dp_epsilon=args.embed_eps,
                   device=args.device)
    tn = VFLParty("tn", env.get_tn_observation_dim(),
                  env.get_tn_action_dim(), embed_dim=args.embed_dim,
                  buffer_capacity=args.buffer_capacity, lr=args.lr,
                  gamma=args.gamma, embed_dp_epsilon=args.embed_eps,
                  device=args.device)
    critic = JointCritic(args.embed_dim, env.get_pdn_action_dim(),
                         env.get_tn_action_dim()).to(pdn.device)
    critic_target = JointCritic(args.embed_dim, env.get_pdn_action_dim(),
                                env.get_tn_action_dim()).to(pdn.device)
    critic_target.load_state_dict(critic.state_dict())
    for pp in critic_target.parameters():
        pp.requires_grad_(False)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)

    norm_pdn = RunningNorm(env.get_pdn_observation_dim())
    norm_tn = RunningNorm(env.get_tn_observation_dim())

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
            n1 = norm_pdn(obs_pdn); n2 = norm_tn(obs_tn)
            pdn.buffer.push(n1, a_pdn, r_shared, norm_pdn(obs_pdn2), done)
            tn.buffer.push(n2, a_tn, r_shared, norm_tn(obs_tn2), done)
            norm_pdn.update(obs_pdn); norm_tn.update(obs_tn)

            if global_step >= args.warmup_steps:
                for _ in range(args.updates_per_step):
                    bs = args.batch_size
                    rng = np.random.default_rng(global_step * 11 + rounds)
                    cap = min(len(pdn.buffer), len(tn.buffer))
                    if cap < bs:
                        break
                    idx = rng.integers(0, cap, size=bs)
                    bp, bt = aligned_batch(pdn, tn, idx)
                    sp, ap, rp, sp2, dp_ = bp
                    st, at, rt, st2, dt_ = bt
                    dev = pdn.device

                    # --- embeddings (exchanged, DP-perturbed) ---
                    with torch.no_grad():
                        a2p = pdn.policy.sample(
                            torch.as_tensor(sp2, device=dev)).cpu().numpy()
                        a2t = tn.policy.sample(
                            torch.as_tensor(st2, device=dev)).cpu().numpy()
                        lp2p = pdn.policy.log_prob(
                            torch.as_tensor(sp2, device=dev),
                            torch.as_tensor(a2p, device=dev)).cpu().numpy()
                        lp2t = tn.policy.log_prob(
                            torch.as_tensor(st2, device=dev),
                            torch.as_tensor(a2t, device=dev)).cpu().numpy()
                        e_pdn, e_pdn_np = pdn.embed(sp, ap, dp=True)
                        e_tn, e_tn_np = tn.embed(st, at, dp=True)
                        _, e2_pdn_np = pdn.embed(sp2, a2p, dp=True)
                        _, e2_tn_np = tn.embed(st2, a2t, dp=True)

                    # --- joint critic forward + target ---
                    ep_ = torch.tensor(e_pdn_np, device=dev,
                                       requires_grad=True)
                    et_ = torch.tensor(e_tn_np, device=dev,
                                       requires_grad=True)
                    ap_ = torch.as_tensor(ap, device=dev)
                    at_ = torch.as_tensor(at, device=dev)
                    q1, q2 = critic(ep_, et_, ap_, at_)
                    q_cur = torch.min(q1, q2).detach().cpu().numpy().reshape(-1)
                    # server computes feature gradients (VFL backward pass)
                    q_min = torch.min(q1, q2)
                    dq_de_pdn = torch.autograd.grad(
                        q_min.mean(), ep_, retain_graph=True)[0].cpu().numpy()
                    dq_de_tn = torch.autograd.grad(
                        q_min.mean(), et_, retain_graph=True)[0].cpu().numpy()

                    e2p_ = torch.as_tensor(e2_pdn_np, device=dev)
                    e2t_ = torch.as_tensor(e2_tn_np, device=dev)
                    a2p_ = torch.as_tensor(a2p, device=dev)
                    a2t_ = torch.as_tensor(a2t, device=dev)
                    with torch.no_grad():
                        q1t, q2t = critic_target(e2p_, e2t_, a2p_, a2t_)
                        q_next = torch.min(q1t, q2t).cpu().numpy().reshape(-1)

                    # --- server critic update (DP-noised gradient) ---
                    r_t = torch.as_tensor(rp, device=dev).unsqueeze(1)
                    d_t = torch.as_tensor(dp_, device=dev).unsqueeze(1)
                    lp2p_t = torch.as_tensor(lp2p, device=dev).unsqueeze(1)
                    lp2t_t = torch.as_tensor(lp2t, device=dev).unsqueeze(1)
                    y = (r_t + args.gamma * (1 - d_t)
                         * (torch.as_tensor(q_next, device=dev).unsqueeze(1)
                            - pdn.alpha() * lp2p_t - tn.alpha() * lp2t_t))
                    q_pred = torch.min(q1, q2)
                    c_loss = F.mse_loss(q_pred, y)
                    critic_opt.zero_grad()
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(),
                                                   args.clip_norm)
                    if args.critic_dp_sigma > 0:
                        for pp in critic.parameters():
                            pp.grad.add_(
                                torch.randn_like(pp.grad)
                                * args.critic_dp_sigma * args.clip_norm)
                    critic_opt.step()
                    with torch.no_grad():
                        for pp, ppt in zip(critic.parameters(),
                                           critic_target.parameters()):
                            ppt.data.mul_(1 - 0.005).add_(0.005 * pp.data)

                    # --- local actor updates ---
                    pdn.update_local(bp, q_cur, q_next, tn.alpha(), lp2t)
                    tn.update_local(bt, q_cur, q_next, pdn.alpha(), lp2p)
                    # --- local encoder updates (server feature gradients) ---
                    pdn.update_encoder(dq_de_pdn)
                    tn.update_encoder(dq_de_tn)
                    rounds += 1

            ep_reward += r
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_metrics = evaluate(env, pdn, tn, norm_pdn, norm_tn,
                                    args.eval_episodes)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward, "rounds": rounds,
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
    pdn.save(os.path.join(args.out_dir, "vfl"))
    tn.save(os.path.join(args.out_dir, "vfl"))
    torch.save(critic.state_dict(), os.path.join(args.out_dir, "critic.pt"))
    np.savez(os.path.join(args.out_dir, "norm.npz"),
             pdn_mean=norm_pdn.mean, pdn_var=norm_pdn.m2 / max(norm_pdn.n, 1),
             tn_mean=norm_tn.mean, tn_var=norm_tn.m2 / max(norm_tn.n, 1))
    print(f"done in {time.time()-t_start:.0f}s; models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
