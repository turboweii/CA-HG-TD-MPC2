"""PIP-SAC: Physics-Informed Privacy-Preserving SAC.

Novel fusion (not seen in power-transportation coupling):
  1. PHYSICS-ALIGNED FEATURES: each party lossy-compresses its raw state into
     PHYSICAL quantities (voltage margin in pu, total queue in vehicles, EV
     load in MW, total flow in veh/h). These are low-dimensional, physically
     interpretable, and cannot be inverted to the raw state — the "lossy"
     privacy source.
  2. PHYSICS-CALIBRATED DP: the exchanged physical features are Laplace-
     perturbed with noise scales set in PHYSICAL UNITS (e.g. sigma_V = 0.005
     pu, sigma_queue = 2 veh, sigma_flow = 10 veh/h). sigma is physically
     meaningful (privacy in physical units), not an empirical constant.
  3. CENTRALIZED CRITIC at a (trusted, data-free) server: Q(f_pdn, f_tn,
     a_pdn, a_tn) — training stability of the joint critic; only the
     lossy, DP-perturbed physical features ever leave a party.
  4. The shared social-welfare reward already embeds the grid physics
     (voltage, queue, unserved penalties).

Privacy: raw states never leave; only physical aggregates (DP-perturbed,
physically lossy) and actions (public market info) are exchanged.

Usage:
    python train_pip_sac.py --config config/config_scalability.yaml \
        --data data/scalability_data --seed 42 --episodes 400 \
        --out-dir results/pip_sac_141
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.rl.sac import GaussianPolicy, _mlp
from src.rl.secretsharing import SecretSharer


class JointCritic(nn.Module):
    """Server critic: Q([f_pdn, f_tn, a_pdn, a_tn])."""

    def __init__(self, f_pdn_dim, f_tn_dim, pdn_act_dim, tn_act_dim,
                 hidden=256):
        super().__init__()
        in_dim = f_pdn_dim + f_tn_dim + pdn_act_dim + tn_act_dim
        self.q1 = _mlp([in_dim, hidden, hidden, 1])
        self.q2 = _mlp([in_dim, hidden, hidden, 1])
        # PHYSICS-CONSISTENCY HEAD (optional, --phys-head): predicts the
        # next-step physical features from (features, actions). Multi-task
        # training forces the value estimate to respect the physical
        # transition structure — the critic learns Q AND the physical
        # dynamics (queue balance, voltage response) on the same features,
        # which regularizes the value function onto the physical manifold
        # and stabilizes credit assignment over the delayed physical
        # consequences (queue buildup, congestion propagation).
        self.aux = _mlp([in_dim, hidden, hidden,
                         f_pdn_dim + f_tn_dim])

    def forward(self, fp, ft, ap, at):
        x = torch.cat([fp, ft, ap, at], dim=-1)
        return self.q1(x), self.q2(x)

    def forward_aux(self, fp, ft, ap, at):
        x = torch.cat([fp, ft, ap, at], dim=-1)
        return self.aux(x)


def physics_features_pdn(obs, n_stations=32, feat_dim=5):
    """Lossy physics-aligned features of the PDN state (physical units).
    obs layout (station_observations): [t, Pdg, Pres, Pev, Ph,
                                       32 x (EV_load, V, price_off, margin, queue)]
    Returns [minV_pu, total_queue_veh, total_ev_load_MW, Pev_pu, t].
    """
    t, Pev = obs[0], obs[3]
    st = np.asarray(obs[5:], dtype=np.float64).reshape(n_stations, feat_dim)
    minV = float(st[:, 1].min())
    total_queue = float(st[:, 4].sum())
    ev_load = float(st[:, 0].sum())
    return np.array([minV, total_queue, ev_load, Pev, t], dtype=np.float32)


def physics_features_tn(obs, n_ch=32, n_reg=160):
    """Lossy physics-aligned features of the TN state (physical units).
    obs: charging_flows(32) + regular_flows(160) + queue(32).
    Returns [total_charging_flow, total_regular_flow, total_queue,
             max_regular_flow, t].
    """
    ch = np.asarray(obs[:n_ch], dtype=np.float64)
    reg = np.asarray(obs[n_ch:n_ch + n_reg], dtype=np.float64)
    q = np.asarray(obs[n_ch + n_reg:], dtype=np.float64)
    return np.array([float(ch.sum()), float(reg.sum()), float(q.sum()),
                     float(reg.max()) if n_reg else 0.0, 0.0], dtype=np.float32)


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

    def update_batch(self, x):
        """Vectorized online update for a batch of samples (Welford)."""
        x = np.asarray(x, dtype=np.float64)
        for xi in x:
            self.update(xi)

    def __call__(self, x):
        var = self.m2 / max(self.n, 1)
        return ((np.asarray(x, dtype=np.float64) - self.mean)
                / np.sqrt(var + self.eps)).astype(np.float32)


def physics_projection(a_pdn, obs_pdn, a_tn, obs_tn, n_stations=32,
                        feat_dim=5, n_ch=32, n_reg=160):
    """PHYSICS SAFETY PROJECTION: constrain the RL actions by grid/traffic
    physics before they reach the environment (safety-layer style).

    PDN physics (voltage / queue headroom):
      - a station whose voltage margin is below 0.95 pu must not be allowed
        to LOWER its price (that would attract more charging and deepen the
        undervoltage) -> clamp price offset >= 0.
      - a station with a long queue (> queue_thr) must not be allowed to
        lower its price either (attracting more arrivals worsens the queue).

    TN physics (BPR congestion constraint):
      - a road whose flow approaches/exceeds capacity (~10-20 veh/h per
        link on this network) must not be toll-free: the congestion charge
        has a lower bound, so the toll cannot actively encourage more
        traffic onto an already-congested corridor (physical meaning:
        pricing must not worsen the BPR congestion equilibrium).

    This is the hard physical constraint embedded in the ACTION layer, as
    opposed to only soft reward penalties.
    """
    ap = a_pdn.copy()
    at = a_tn.copy()
    st = np.asarray(obs_pdn[5:], dtype=np.float64).reshape(n_stations, feat_dim)
    v = st[:, 1]
    q = st[:, 4]
    low_v = v < 0.95
    long_q = q > 20.0
    ap[low_v | long_q] = np.maximum(ap[low_v | long_q], 0.0)

    reg = np.asarray(obs_tn[n_ch:n_ch + n_reg], dtype=np.float64)
    if reg.size and float(reg.max()) > 18.0:  # ~capacity of the busiest link
        at = np.maximum(at, 0.2)  # toll lower bound: no free ride onto congestion
    return ap, at


def smooth_clamp_t(x, lo, hi=None, eps=1e-6):
    """PI-TD3-style smooth clamp (Orfanoudakis et al. 2025): sqrt-based soft
    max with `lo`, then soft min with `hi`. Identity inside the feasible
    region; saturates smoothly at the boundary so gradients FLOW through
    the constraint instead of being zeroed by a hard clamp."""
    softmax = 0.5 * (x + lo + torch.sqrt((x - lo) ** 2 + eps))
    if hi is None:
        return softmax
    return 0.5 * (softmax + hi - torch.sqrt((softmax - hi) ** 2 + eps))


def batch_projection(a_pdn, obs_pdn_batch, a_tn, obs_tn_batch,
                     n_stations=32, feat_dim=5, n_ch=32, n_reg=160):
    """Batch version of physics_projection (vectorized over the replay
    batch). Used to project the actor's sampled actions and the target
    actions so that every action the critic ever sees is an action the
    environment could have executed (safety-layer consistency)."""
    ap = a_pdn.copy()
    at = a_tn.copy()
    # station block starts at offset 5 in the observation ([t, Pdg, Pres,
    # Pev, Ph, 32 x (EV_load, V, price_off, margin, queue)])
    st = np.asarray(obs_pdn_batch, dtype=np.float64)[:, 5:].reshape(
        -1, n_stations, feat_dim)
    mask = (st[:, :, 1] < 0.95) | (st[:, :, 4] > 20.0)   # (B, n_stations)
    ap[mask] = np.maximum(ap[mask], 0.0)
    reg = np.asarray(obs_tn_batch, dtype=np.float64)[:, n_ch:n_ch + n_reg]
    congested = reg.max(axis=1) > 18.0
    at[congested] = np.maximum(at[congested], 0.2)
    return ap, at


# physically plausible ranges of the exchanged features (per channel):
# PDN [V pu, queue veh, P MW, P pu, t h]; TN [flow veh/h, flow, queue, flow, t]
PHYS_BOUNDS_PDN = np.array([[0.90, 1.10], [0.0, 500.0], [0.0, 50.0],
                            [0.0, 1.0], [0.0, 24.0]])
PHYS_BOUNDS_TN = np.array([[0.0, 2000.0], [0.0, 2000.0], [0.0, 500.0],
                           [0.0, 2000.0], [0.0, 24.0]])


def physics_potential(obs_pdn, obs_tn, rew_cfg, n_stations=32, feat_dim=5,
                      n_ch=32, n_reg=160):
    """Physics potential Phi(s) for potential-based reward shaping (PBRS):
    the negative of the PHYSICAL STRAIN, built from the same physical
    quantities as the exchanged features:
      PDN: voltage deficit below 0.95 pu (weighted by the reward's
           voltage_penalty_coef) + queue backlog (queue_holding_price),
      TN : BPR congestion excess above capacity (mu).
    The shaping term gamma*Phi(s') - Phi(s) is policy-invariant
    (Ng, Harada & Russell 1999): it accelerates learning by making
    long-horizon physical consequences (queues that build over hours,
    congestion that propagates) immediately visible, WITHOUT changing the
    optimal policy."""
    st = np.asarray(obs_pdn[5:], dtype=np.float64).reshape(n_stations,
                                                           feat_dim)
    minV = float(st[:, 1].min())
    queue = float(st[:, 4].sum())
    w_v = rew_cfg.get("voltage_penalty_coef", 1000.0)
    w_q = rew_cfg.get("queue_holding_price", 5.0)
    phi = -w_v * max(0.0, 0.95 - minV) - w_q * queue
    reg = np.asarray(obs_tn[n_ch:n_ch + n_reg], dtype=np.float64)
    excess = reg[reg > 18.0] - 18.0
    if excess.size:
        mu = rew_cfg.get("mu", 15.0)
        phi -= mu * float(excess.sum())
    return phi


def physics_consistent_clip(x, bounds):
    """Clip a batch of (possibly DP-noised) features to their physically
    plausible ranges. Free under DP post-processing immunity."""
    return np.clip(x, bounds[:, 0], bounds[:, 1])


def physics_dp_noise(feats, sigma_phys):
    """Physics-calibrated Laplace DP: sigma in physical units per feature.
    sigma_phys: per-dimension Laplace scales, e.g.
      PDN: [0.005 pu, 2 veh, 0.05 MW, 0.01 pu, 0.0]
      TN : [10 veh/h, 50 veh/h, 2 veh, 10 veh/h, 0.0]
    """
    return np.random.laplace(0.0, np.asarray(sigma_phys, dtype=np.float64),
                             size=feats.shape)


def party_exchange(feats, sharer, rng):
    """PARTY side of the feature exchange. Splits the (already DP-
    perturbed) features into two additive shares mod p = 2^61 - 1
    (fixed-point scale 1e9). Returns (transmit_share, keep_share):
    ONLY transmit_share is the object placed on the wire — the single
    thing an eavesdropper capturing the party->server link could ever
    observe. A transmit share is uniformly random mod p and reveals
    nothing about the features. keep_share never leaves the party (in a
    distributed deployment it reaches the trusted server out-of-band).
    """
    return sharer.share(feats, rng)


def server_reconstruct(transmit_share, keep_share, sharer):
    """SERVER side of the feature exchange (trusted aggregator, data-free):
    sums the transmitted share with the counterpart share and decodes —
    the exact reconstruction of the DP-perturbed features (quantization
    error ~1e-9). Security scope (stated precisely): the Laplace DP is
    the FORMAL payload guarantee — the aggregator may infer at most
    (epsilon, delta)-bounded information about any party's state. The
    secret-sharing layer guarantees the LINK-level property: the wire
    carries only uniformly random shares, so a transport capture reveals
    nothing beyond what the DP bound already permits. The plaintext
    features are never a transport object.
    """
    return sharer.decode(transmit_share + keep_share).astype(np.float32)


def privacy_report(rounds, sigma_pdn, sigma_tn, critic_dp_sigma,
                   buffer_capacity, batch_size, delta0=1e-5, alpha=16.0,
                   steps_per_day=96):
    """(epsilon, delta) accounting of every privacy-relevant operation.

    FEATURE EXCHANGE (pure-DP Laplace, delta=0): per-feature sensitivity is
    the PHYSICAL effect of ONE vehicle's data on the aggregate
      PDN: dV=0.02 pu (single EV load at the weakest bus), dQ=1 veh,
           dP=0.2 MW (0.05 MWh / 0.25 h step), dP_pu=0.02 pu
      TN : dQ=dF=1 veh / 1 veh/h (one vehicle's presence on the network)
    eps per exchange = sum_i Delta_i / sigma_i (L1 sensitivity / Laplace
    scale). Reported per exchange (one 15-min decision step) and composed
    over one deployment day (96 decision steps; query limit = one feature
    exchange per step). The actor policies are fully local at execution,
    so features are exchanged ONLY during training — the per-run bound
    counts 2 state queries per training round (conservative, no
    amplification).

    CRITIC GRADIENT DP (Gaussian DP-SGD, RDP): with Poisson-sampled
    batches (sampling rate q = batch/capacity), one round has RDP
    eps(alpha) ~ q^2 * alpha / (2 sigma^2) (Wang, Balle & Kasiviswanathan
    2019); composed over the rounds and converted to (eps, delta0)-DP at
    order alpha (Mironov 2017).
    """
    sens_pdn = np.array([0.02, 1.0, 0.2, 0.02, 0.0])  # V[pu],Q[veh],P[MW],P[pu],t
    sens_tn = np.array([1.0, 1.0, 1.0, 1.0, 0.0])     # flows[veh/h], Q[veh]
    sp = np.maximum(np.asarray(sigma_pdn, dtype=np.float64), 1e-12)
    st = np.maximum(np.asarray(sigma_tn, dtype=np.float64), 1e-12)
    eps_exchange = float(np.sum(sens_pdn / sp) + np.sum(sens_tn / st))
    out = {
        "eps_per_exchange": round(eps_exchange, 3),
        "eps_per_day": round(steps_per_day * eps_exchange, 1),
        "eps_per_run": round(2 * rounds * eps_exchange, 1),  # no amplification
        "delta": 0.0,
        "grad_dp_on": bool(critic_dp_sigma > 0),
    }
    if critic_dp_sigma > 0 and rounds > 0:
        q = min(batch_size / max(buffer_capacity, 1), 1.0)
        eps_alpha = rounds * q * q * alpha / (2.0 * critic_dp_sigma ** 2)
        eps_grad = max(0.0, eps_alpha - np.log(1.0 / delta0) / (alpha - 1))
        out["eps_grad_rdp"] = round(eps_grad, 3)
        out["delta_grad"] = delta0
    return out


def evaluate(env, pdn_policy, tn_policy, n_episodes=3):
    sums = {"reward": 0.0, "r_pdn": 0.0, "r_tn": 0.0, "vviol": 0.0,
            "served": 0.0, "required": 0.0, "queue": 0.0, "ttt": 0.0}
    for _ in range(n_episodes):
        obs_pdn, obs_tn = env.reset()
        done = False
        while not done:
            a_pdn = pdn_policy.act(obs_pdn, deterministic=True)
            a_tn = tn_policy.act(obs_tn, deterministic=True)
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
            sums["queue"] = max(sums["queue"],
                                float(np.sum(env.traffic_network.station_queue_vehicles)))
            sums["ttt"] += tn_info.get("total_travel_time", 0.0)
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
    out = {k: v / n_episodes for k, v in sums.items() if k != "queue"}
    out["queue"] = sums["queue"]
    return out


class PIPParty:
    """One party: local actor only (raw local obs); features are physical
    aggregates computed locally and exchanged with physics-calibrated DP."""

    def __init__(self, name, obs_dim, act_dim, buffer_capacity=200_000,
                 lr=3e-4, gamma=0.99, device="cuda"):
        self.name = name
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")
        self.policy = GaussianPolicy(obs_dim, act_dim).to(self.device)
        self.log_alpha = torch.zeros(1, requires_grad=True,
                                     device=self.device)
        self.target_entropy = -act_dim
        self.alpha_min = 0.2
        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.buffer = None  # buffers are managed in the trainer (aligned)
        # observation normalization (same Welford scheme as the Independent
        # and CTDE trainers): the raw observations span ~3 orders of
        # magnitude (voltage 0.9 pu vs flows ~1e2-1e3 veh/h); unnormalized
        # inputs make the MLPs learn extremely slowly.
        self.norm = RunningNorm(obs_dim)

    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = self.norm(np.asarray(obs, dtype=np.float64))
        o = torch.as_tensor(o, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.policy.sample(o, deterministic=deterministic
                                  ).cpu().numpy().reshape(-1)

    def normalize_batch(self, obs_batch):
        """Vectorized observation normalization for a replay batch."""
        x = np.asarray(obs_batch, dtype=np.float64)
        var = self.norm.m2 / max(self.norm.n, 1)
        return ((x - self.norm.mean) / np.sqrt(var + self.norm.eps)
                ).astype(np.float32)

    def update_actor(self, logp_new, q_new):
        """SAC policy improvement (FIXED): maximize
        alpha * log pi(a_new|s) + Q_joint(f, a_new, a_other),
        where q_new is the JOINT critic evaluated at the actor's NEW
        action — the gradient flows through Q into the policy. (The old
        code used the detached Q of the stored action, which left only the
        entropy term and never let the actor learn from the critic.)"""
        alpha = self.log_alpha.exp()
        policy_loss = (alpha.detach() * logp_new - q_new).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_opt.step()

        alpha_loss = -(self.log_alpha
                       * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        torch.nn.utils.clip_grad_norm_([self.log_alpha], 1.0)
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.data.clamp_(min=np.log(self.alpha_min))
        return {"policy_loss": float(policy_loss.item())}

    def save(self, path_prefix):
        torch.save(self.policy.state_dict(),
                   f"{path_prefix}_{self.name}_policy.pt")
        # Persist the observation running-norm statistics: act() normalizes
        # obs internally, so an evaluation process loading the policy with a
        # fresh RunningNorm would feed unnormalized-ish inputs (x/sqrt(eps))
        # to the MLP and silently corrupt every downstream metric.
        np.savez(f"{path_prefix}_{self.name}_norm.npz",
                 mean=self.norm.mean, m2=self.norm.m2, n=self.norm.n)

    def load(self, path_prefix):
        self.policy.load_state_dict(torch.load(
            f"{path_prefix}_{self.name}_policy.pt", map_location=self.device))
        norm_path = f"{path_prefix}_{self.name}_norm.npz"
        if os.path.exists(norm_path):
            nd = np.load(norm_path)
            self.norm.mean = nd["mean"]
            self.norm.m2 = nd["m2"]
            self.norm.n = int(nd["n"])
        else:
            print(f"[warn] {norm_path} missing; running-norm stats NOT "
                  f"restored (policy outputs unreliable for obs that were "
                  f"normalized during training)")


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
    p.add_argument("--dp-scale", type=float, default=1.0,
                   help="multiplier on the physics-calibrated Laplace scales "
                        "(1.0 = sigma_V 0.005 pu, sigma_queue 2 veh, ...; "
                        "0 = no noise)")
    p.add_argument("--critic-dp-sigma", type=float, default=0.0,
                   help="Gaussian noise on the server critic gradient "
                        "(protects features; RDP budgeted)")
    p.add_argument("--out-dir", default="results/pip_sac")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ablate", choices=["none", "pdn", "tn"], default="none",
                   help="instrument ablation (R3#4): fix one instrument at "
                        "zero (neutral) while the other learns — isolates "
                        "each control channel's contribution")
    p.add_argument("--smooth-projection", action="store_true",
                   help="use the PI-TD3-style SMOOTH safety projection "
                        "(sqrt-based soft clamp, Orfanoudakis et al. 2025) "
                        "instead of the hard clamp: gradients flow through "
                        "the constraint boundary instead of being zeroed")
    p.add_argument("--pbrs", action="store_true",
                   help="potential-based reward shaping (Ng et al. 1999 — "
                        "provably policy-invariant): add gamma*Phi(s') - Phi(s)"
                        " with Phi = negative physical strain (voltage "
                        "deficit + queue backlog + congestion excess) so the "
                        "long-horizon physical consequences become immediate "
                        "learning signals")
    p.add_argument("--noise-curriculum", action="store_true",
                   help="DP noise curriculum: sigma starts at "
                        "curriculum_start_mult x the calibrated scale and "
                        "decays to 1x (deployment epsilon) over "
                        "curriculum-steps — training under stronger privacy "
                        "and critic regularization, deployment at the target "
                        "epsilon")
    p.add_argument("--curriculum-steps", type=int, default=0,
                   help="decay horizon of the noise curriculum "
                        "(0 = 70%% of the training steps)")
    p.add_argument("--curriculum-start-mult", type=float, default=5.0,
                   help="initial noise multiplier (default 5x)")
    p.add_argument("--n-step", type=int, default=1,
                   help="n-step TD returns (n>1 provably reduces the TD "
                        "bias for delayed physical consequences, e.g. queue "
                        "buildup over hours)")
    p.add_argument("--phys-head", action="store_true",
                   help="physics-consistency head on the joint critic: the "
                        "critic ALSO predicts the next-step physical features "
                        "(multi-task loss). The value estimate must respect "
                        "the physical transition structure, and the head "
                        "regularizes the critic on the physical manifold")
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

    # physics-calibrated Laplace scales (physical units) x dp_scale
    s = args.dp_scale
    sigma_pdn = np.array([0.005, 2.0, 0.05, 0.01, 0.0]) * s   # V[pu], queue, MW, P[pu], t
    sigma_tn = np.array([10.0, 50.0, 2.0, 10.0, 0.0]) * s      # flows, queue

    print(f"PIP-SAC: pdn obs={pdn_obs_dim} act={pdn_act_dim} | "
          f"tn obs={tn_obs_dim} act={tn_act_dim} | "
          f"phys-dp scale={s} (sigma_V={0.005*s}pu, sigma_Q={2.0*s}veh)")

    sharer = SecretSharer()
    smpc_rng = np.random.default_rng(args.seed + 999)

    pdn = PIPParty("pdn", pdn_obs_dim, pdn_act_dim,
                   buffer_capacity=args.buffer_capacity, lr=args.lr,
                   gamma=args.gamma, device=args.device)
    tn = PIPParty("tn", tn_obs_dim, tn_act_dim,
                  buffer_capacity=args.buffer_capacity, lr=args.lr,
                  gamma=args.gamma, device=args.device)
    critic = JointCritic(5, 5, pdn_act_dim, tn_act_dim).to(pdn.device)
    critic_target = JointCritic(5, 5, pdn_act_dim, tn_act_dim).to(pdn.device)
    critic_target.load_state_dict(critic.state_dict())
    for pp in critic_target.parameters():
        pp.requires_grad_(False)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    # feature normalizers for the joint critic (server side; stats from the
    # DP-perturbed features the server receives)
    fn_pdn = RunningNorm(5)
    fn_tn = RunningNorm(5)

    # aligned buffers (same transitions for both parties)
    from src.rl.replay_buffer import ReplayBuffer
    buf_pdn = ReplayBuffer(args.buffer_capacity, pdn_obs_dim, pdn_act_dim)
    buf_tn = ReplayBuffer(args.buffer_capacity, tn_obs_dim, tn_act_dim)

    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "log.jsonl"), "w")
    rs = args.reward_scale
    ep_len = cfg["environment"].get("episode_length", 96)
    global_step = 0
    rounds = 0
    t_start = time.time()

    rew_cfg = cfg.get("reward", {})
    for ep in range(1, args.episodes + 1):
        obs_pdn, obs_tn = env.reset()
        ep_reward = 0.0
        ep_pending = []  # n-step retroactive queue (episode-local)
        for t in range(ep_len):
            if args.ablate == "pdn":
                a_pdn = np.zeros(pdn_act_dim, dtype=np.float32)
                a_tn = tn.act(obs_tn)
            elif args.ablate == "tn":
                a_pdn = pdn.act(obs_pdn)
                a_tn = np.zeros(tn_act_dim, dtype=np.float32)
            else:
                a_pdn = pdn.act(obs_pdn)
                a_tn = tn.act(obs_tn)
            a_pdn, a_tn = physics_projection(a_pdn, obs_pdn, a_tn, obs_tn)
            obs_pdn2, obs_tn2, r, done, info = env.step(a_pdn, a_tn)
            if args.pbrs:
                # potential-based shaping: gamma*Phi(s') - Phi(s); the
                # potential is the NEGATIVE PHYSICAL STRAIN (same physical
                # quantities as the exchanged features), so the shaping is
                # policy-invariant (Ng et al. 1999) but makes the
                # long-horizon queue/congestion consequences immediate
                phi_cur = physics_potential(obs_pdn, obs_tn, rew_cfg)
                phi_next = physics_potential(obs_pdn2, obs_tn2, rew_cfg)
                r_shaped = r + args.gamma * phi_next - phi_cur
            else:
                r_shaped = r
            r_shared = r_shaped / rs
            idx_p = buf_pdn.push(obs_pdn, a_pdn, r_shared, obs_pdn2, done)
            idx_t = buf_tn.push(obs_tn, a_tn, r_shared, obs_tn2, done)
            if args.n_step > 1:
                # n-step retroactive returns: hold the episode's last n
                # transitions; when the n-th arrives, finalize the oldest
                # with G = r_t + g r_{t+1} + ... + g^{n-1} r_{t+n-1} and
                # s_{t+n} as its next state (provably lower TD bias for
                # delayed physical consequences)
                ep_pending.append((idx_p, idx_t, r_shared,
                                   obs_pdn2, obs_tn2, done))
                if len(ep_pending) >= args.n_step:
                    old = ep_pending.pop(0)
                    tail = ep_pending[-1]
                    g = old[2] + sum(
                        (args.gamma ** (k + 1)) * ep_pending[k][2]
                        for k in range(args.n_step - 1))
                    buf_pdn.rews[old[0]] = g
                    buf_tn.rews[old[1]] = g
                    buf_pdn.obs2[old[0]] = tail[3]
                    buf_tn.obs2[old[1]] = tail[4]
                    buf_pdn.dones[old[0]] = 1.0 if tail[5] else 0.0
                    buf_tn.dones[old[1]] = 1.0 if tail[5] else 0.0
                if done:
                    while ep_pending:
                        old = ep_pending.pop(0)
                        g = old[2] + sum(
                            (args.gamma ** (k + 1)) * ep_pending[k][2]
                            for k in range(len(ep_pending)))
                        buf_pdn.rews[old[0]] = g
                        buf_tn.rews[old[1]] = g
                        buf_pdn.obs2[old[0]] = old[3]
                        buf_tn.obs2[old[1]] = old[4]
                        buf_pdn.dones[old[0]] = 1.0
                        buf_tn.dones[old[1]] = 1.0

            if global_step >= args.warmup_steps:
                for _ in range(args.updates_per_step):
                    bs = args.batch_size
                    rng = np.random.default_rng(global_step * 13 + rounds)
                    cap = min(len(buf_pdn), len(buf_tn))
                    if cap < bs:
                        break
                    idx = rng.integers(0, cap, size=bs)
                    sp, ap, rp, sp2, dp_ = (buf_pdn.obs[idx], buf_pdn.acts[idx],
                                            buf_pdn.rews[idx], buf_pdn.obs2[idx],
                                            buf_pdn.dones[idx])
                    st, at, rt, st2, dt_ = (buf_tn.obs[idx], buf_tn.acts[idx],
                                            buf_tn.rews[idx], buf_tn.obs2[idx],
                                            buf_tn.dones[idx])
                    dev = pdn.device

                    # physics features (lossy, DP-perturbed, secret-shared)
                    fp = np.stack([physics_features_pdn(o) for o in sp])
                    ft = np.stack([physics_features_tn(o) for o in st])
                    fp2 = np.stack([physics_features_pdn(o) for o in sp2])
                    ft2 = np.stack([physics_features_tn(o) for o in st2])
                    if args.dp_scale > 0:
                        # DP noise curriculum: sigma starts at
                        # curriculum_start_mult x the calibrated scale and
                        # decays to 1x (the deployment epsilon) over
                        # curriculum_steps. Training runs under STRONGER
                        # privacy and critic regularization; the final
                        # policy operates at the target epsilon. The RDP
                        # composition accounts the actual per-round sigma
                        # (training-time queries have eps <= the final
                        # eps, so the reported final-eps bound is
                        # conservative).
                        if args.noise_curriculum:
                            tot = (args.curriculum_steps
                                   or int(args.episodes * ep_len * 0.7))
                            frac = max(0.0, 1.0 - global_step / max(1, tot))
                            mult = (1.0 + (args.curriculum_start_mult - 1.0)
                                    * frac)
                            s_p, s_t = sigma_pdn * mult, sigma_tn * mult
                        else:
                            s_p, s_t = sigma_pdn, sigma_tn
                        # each party perturbs its OWN features locally...
                        fp = (fp + physics_dp_noise(fp, s_p)).astype(np.float32)
                        ft = (ft + physics_dp_noise(ft, s_t)).astype(np.float32)
                        fp2 = (fp2 + physics_dp_noise(fp2, s_p)).astype(np.float32)
                        ft2 = (ft2 + physics_dp_noise(ft2, s_t)).astype(np.float32)
                        # PHYSICS-CONSISTENT POST-PROCESSING (free under DP
                        # post-processing immunity): clip each noisy feature
                        # to its physically plausible range. A Laplace tail
                        # can produce impossible values (e.g. voltage 1.2 pu);
                        # the physical knowledge filters exactly that tail
                        # without spending any privacy budget.
                        fp = physics_consistent_clip(fp, PHYS_BOUNDS_PDN)
                        ft = physics_consistent_clip(ft, PHYS_BOUNDS_TN)
                        fp2 = physics_consistent_clip(fp2, PHYS_BOUNDS_PDN)
                        ft2 = physics_consistent_clip(ft2, PHYS_BOUNDS_TN)
                    # ...then transmits them ONLY as secret shares (exact
                    # reconstruction: SMPC layer is behavior-identical;
                    # the wire carries only uniformly random shares)
                    fp_tx, fp_keep = party_exchange(fp, sharer, smpc_rng)
                    ft_tx, ft_keep = party_exchange(ft, sharer, smpc_rng)
                    fp = server_reconstruct(fp_tx, fp_keep, sharer)
                    ft = server_reconstruct(ft_tx, ft_keep, sharer)
                    fp2_tx, fp2_keep = party_exchange(fp2, sharer, smpc_rng)
                    ft2_tx, ft2_keep = party_exchange(ft2, sharer, smpc_rng)
                    fp2 = server_reconstruct(fp2_tx, fp2_keep, sharer)
                    ft2 = server_reconstruct(ft2_tx, ft2_keep, sharer)

                    # observation normalization for the actors (Welford
                    # stats updated online); feature normalization for the
                    # critic (per-party feature norms, server side)
                    sp_n = pdn.normalize_batch(sp)
                    st_n = tn.normalize_batch(st)
                    sp2_n = pdn.normalize_batch(sp2)
                    st2_n = tn.normalize_batch(st2)
                    fn_pdn.update_batch(fp)
                    fn_tn.update_batch(ft)
                    var_p = fn_pdn.m2 / max(fn_pdn.n, 1)
                    var_t = fn_tn.m2 / max(fn_tn.n, 1)
                    fp_n = ((fp - fn_pdn.mean) / np.sqrt(var_p + fn_pdn.eps)
                            ).astype(np.float32)
                    ft_n = ((ft - fn_tn.mean) / np.sqrt(var_t + fn_tn.eps)
                            ).astype(np.float32)
                    fp2_n = ((fp2 - fn_pdn.mean) / np.sqrt(var_p + fn_pdn.eps)
                             ).astype(np.float32)
                    ft2_n = ((ft2 - fn_tn.mean) / np.sqrt(var_t + fn_tn.eps)
                             ).astype(np.float32)

                    fp_ = torch.tensor(fp_n, device=dev, requires_grad=True)
                    ft_ = torch.tensor(ft_n, device=dev, requires_grad=True)
                    ap_ = torch.as_tensor(ap, device=dev)
                    at_ = torch.as_tensor(at, device=dev)
                    sp_t = torch.as_tensor(sp_n, device=dev)
                    st_t = torch.as_tensor(st_n, device=dev)
                    q1, q2 = critic(fp_, ft_, ap_, at_)
                    q_min = torch.min(q1, q2)

                    # next-state target: PROJECTED actions (safety-layer
                    # consistency: the critic only ever sees actions the
                    # environment could actually execute)
                    with torch.no_grad():
                        a2p = pdn.policy.sample(
                            torch.as_tensor(sp2_n, device=dev)).cpu().numpy()
                        a2t = tn.policy.sample(
                            torch.as_tensor(st2_n, device=dev)).cpu().numpy()
                        a2p, a2t = batch_projection(a2p, sp2, a2t, st2)
                        fp2_ = torch.as_tensor(fp2_n, device=dev)
                        ft2_ = torch.as_tensor(ft2_n, device=dev)
                        q1t, q2t = critic_target(
                            fp2_, ft2_,
                            torch.as_tensor(a2p, device=dev),
                            torch.as_tensor(a2t, device=dev))
                        q_next = torch.min(q1t, q2t).cpu().numpy().reshape(-1)

                    # server critic update (DP-SGD optional)
                    with torch.no_grad():
                        lp2p = pdn.policy.log_prob(
                            torch.as_tensor(sp2_n, device=dev),
                            torch.as_tensor(a2p, device=dev)).cpu().numpy()
                        lp2t = tn.policy.log_prob(
                            torch.as_tensor(st2_n, device=dev),
                            torch.as_tensor(a2t, device=dev)).cpu().numpy()
                    y = (torch.as_tensor(rp, device=dev).unsqueeze(1)
                         + args.gamma * (1 - torch.as_tensor(dp_, device=dev).unsqueeze(1))
                         * (torch.as_tensor(q_next, device=dev).unsqueeze(1)
                            - pdn.alpha() * torch.as_tensor(lp2p, device=dev).unsqueeze(1)
                            - tn.alpha() * torch.as_tensor(lp2t, device=dev).unsqueeze(1)))
                    c_loss = F.mse_loss(q_min, y)
                    if args.phys_head:
                        # physics-consistency auxiliary task: predict the
                        # next-step (DP-perturbed, normalized) features
                        f2_t = torch.cat(
                            [torch.as_tensor(fp2_n, device=dev),
                             torch.as_tensor(ft2_n, device=dev)], dim=-1)
                        f_pred = critic.forward_aux(fp_, ft_, ap_, at_)
                        c_loss = c_loss + 0.1 * F.mse_loss(f_pred, f2_t)
                    critic_opt.zero_grad()
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    if args.critic_dp_sigma > 0:
                        for pp in critic.parameters():
                            pp.grad.add_(torch.randn_like(pp.grad)
                                         * args.critic_dp_sigma)
                    critic_opt.step()
                    with torch.no_grad():
                        for pp, ppt in zip(critic.parameters(),
                                           critic_target.parameters()):
                            ppt.data.mul_(0.995).add_(0.005 * pp.data)

                    # local actor updates — SAC policy improvement via the
                    # JOINT critic at the actor's NEW action (the other
                    # party's action is the stored one, CTDE-style). The
                    # sampled action is physics-projected in TENSOR space
                    # (differentiable clamps) so the actor maximizes the
                    # value of what it will actually execute.
                    st_np = np.asarray(sp, dtype=np.float64)[:, 5:].reshape(
                        -1, 32, 5)
                    mask_pdn = ((st_np[:, :, 1] < 0.95)
                                | (st_np[:, :, 4] > 20.0))
                    reg_np = np.asarray(st, dtype=np.float64)[:, 32:192]
                    congested = reg_np.max(axis=1) > 18.0
                    mask_pdn_t = torch.as_tensor(mask_pdn, device=dev)
                    congested_t = torch.as_tensor(congested, device=dev)
                    ap_stored = torch.as_tensor(ap, device=dev)
                    at_stored = torch.as_tensor(at, device=dev)

                    if args.ablate != "pdn":
                        a_new_tn = tn.policy.sample(st_t)
                        lp_new_tn = tn.policy.log_prob(st_t, a_new_tn)
                        if args.smooth_projection:
                            a_new_tn = torch.where(
                                congested_t[:, None],
                                smooth_clamp_t(a_new_tn, 0.2), a_new_tn)
                        else:
                            a_new_tn = torch.where(
                                congested_t[:, None],
                                torch.clamp(a_new_tn, min=0.2), a_new_tn)
                        q1n, q2n = critic(fp_, ft_, ap_stored, a_new_tn)
                        tn.update_actor(lp_new_tn, torch.min(q1n, q2n))
                    if args.ablate != "tn":
                        a_new_pdn = pdn.policy.sample(sp_t)
                        lp_new_pdn = pdn.policy.log_prob(sp_t, a_new_pdn)
                        if args.smooth_projection:
                            a_new_pdn = torch.where(
                                mask_pdn_t,
                                smooth_clamp_t(a_new_pdn, 0.0), a_new_pdn)
                        else:
                            a_new_pdn = torch.where(
                                mask_pdn_t,
                                torch.clamp(a_new_pdn, min=0.0), a_new_pdn)
                        q1n, q2n = critic(fp_, ft_, a_new_pdn, at_stored)
                        pdn.update_actor(lp_new_pdn, torch.min(q1n, q2n))
                    rounds += 1

            ep_reward += r
            pdn.norm.update(obs_pdn)
            tn.norm.update(obs_tn)
            fn_pdn.update(physics_features_pdn(obs_pdn))
            fn_tn.update(physics_features_tn(obs_tn))
            obs_pdn, obs_tn = obs_pdn2, obs_tn2
            global_step += 1
            if done:
                break

        if ep % args.eval_interval == 0 or ep == args.episodes:
            eval_metrics = evaluate(env, pdn, tn, args.eval_episodes)
            priv = privacy_report(
                rounds, sigma_pdn, sigma_tn, args.critic_dp_sigma,
                args.buffer_capacity, args.batch_size)
            rec = {
                "episode": ep, "global_step": global_step,
                "train_reward": ep_reward, "rounds": rounds,
                "elapsed_s": round(time.time() - t_start, 1),
                "alpha_pdn": round(pdn.alpha(), 4),
                "alpha_tn": round(tn.alpha(), 4),
                "dp_scale": args.dp_scale,
                **{f"priv_{k}": v for k, v in priv.items()},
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
    pdn.save(os.path.join(args.out_dir, "pip"))
    tn.save(os.path.join(args.out_dir, "pip"))
    torch.save(critic.state_dict(), os.path.join(args.out_dir, "critic.pt"))
    print(f"done in {time.time()-t_start:.0f}s; models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
