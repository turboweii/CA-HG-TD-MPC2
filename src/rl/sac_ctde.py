"""Centralized-critic SAC for the two-agent coupled environment.

``actor_observation="local"`` is standard CTDE: decentralized actors receive
only their own observation (plus the public clock for TN), while the joint
critic receives the full state during training.  ``"full"`` is centralized
training *and execution* and is therefore the open-information upper bound.

Buffer stores (s_full, a_pdn, a_tn, r, s2_full, done).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sac import GaussianPolicy, TwinQ, _mlp
from .physics_projection import batch_projection


class CTDEReplayBuffer:
    def __init__(self, capacity, obs_dim, pdn_act_dim, tn_act_dim):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.obs2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a_pdn = np.zeros((capacity, pdn_act_dim), dtype=np.float32)
        self.a_tn = np.zeros((capacity, tn_act_dim), dtype=np.float32)
        self.rews = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s, a_pdn, a_tn, r, s2, done):
        i = self.ptr
        self.obs[i] = s
        self.a_pdn[i] = a_pdn
        self.a_tn[i] = a_tn
        self.rews[i] = r
        self.obs2[i] = s2
        self.dones[i] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (self.obs[idx], self.a_pdn[idx], self.a_tn[idx],
                self.rews[idx], self.obs2[idx], self.dones[idx])

    def __len__(self):
        return self.size


class CTDESAC:
    """One shared centralized critic + two actors (PDN prices, TN tolls)."""

    def __init__(self, full_dim, pdn_act_dim, tn_act_dim,
                 buffer_capacity=200_000, lr=3e-4, gamma=0.99, tau=0.005,
                 clip_norm=1.0, target_entropy_scale=1.0,
                 init_alpha=0.005, alpha_min=0.001, actor_lr=None,
                 policy_delay=1, actor_prox_coef=0.0, actor_q_scale=1.0,
                 pdn_obs_dim=None, actor_observation="full",
                 device="cuda"):
        self.full_dim = full_dim
        self.pdn_act_dim = pdn_act_dim
        self.tn_act_dim = tn_act_dim
        self.gamma = gamma
        self.tau = tau
        self.clip_norm = float(clip_norm)
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")

        self.q = TwinQ(full_dim, pdn_act_dim + tn_act_dim).to(self.device)
        self.q_target = TwinQ(full_dim, pdn_act_dim + tn_act_dim).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        if init_alpha <= 0 or alpha_min <= 0:
            raise ValueError("init_alpha and alpha_min must be positive")
        log_alpha0 = np.log(float(init_alpha))
        self.log_alpha_pdn = torch.tensor(
            [log_alpha0], dtype=torch.float32, requires_grad=True,
            device=self.device)
        self.log_alpha_tn = torch.tensor(
            [log_alpha0], dtype=torch.float32, requires_grad=True,
            device=self.device)
        self.alpha_min = float(alpha_min)
        self.target_entropy_pdn = -float(target_entropy_scale) * pdn_act_dim
        self.target_entropy_tn = -float(target_entropy_scale) * tn_act_dim
        self.policy_delay = max(1, int(policy_delay))
        self.actor_prox_coef = float(actor_prox_coef)
        self.actor_q_scale = float(actor_q_scale)
        if actor_observation not in {"full", "local"}:
            raise ValueError("actor_observation must be 'full' or 'local'")
        self.actor_observation = actor_observation
        self.pdn_obs_dim = int(pdn_obs_dim or full_dim)
        self.tn_obs_dim = int(full_dim - self.pdn_obs_dim)
        if actor_observation == "local" and self.tn_obs_dim <= 0:
            raise ValueError("local CTDE requires pdn_obs_dim < full_dim")

        pdn_actor_dim = full_dim if actor_observation == "full" \
            else self.pdn_obs_dim
        # TN's local sensor vector has no clock; the first PDN channel is the
        # public normalized time-of-day signal, appended to the TN actor obs.
        tn_actor_dim = full_dim if actor_observation == "full" \
            else self.tn_obs_dim + 1

        self.pdn_policy = GaussianPolicy(pdn_actor_dim, pdn_act_dim).to(self.device)
        self.tn_policy = GaussianPolicy(tn_actor_dim, tn_act_dim).to(self.device)
        actor_lr = lr if actor_lr is None else actor_lr
        self.pdn_opt = torch.optim.Adam(
            self.pdn_policy.parameters(), lr=actor_lr)
        self.tn_opt = torch.optim.Adam(
            self.tn_policy.parameters(), lr=actor_lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.alpha_pdn_opt = torch.optim.Adam([self.log_alpha_pdn], lr=lr)
        self.alpha_tn_opt = torch.optim.Adam([self.log_alpha_tn], lr=lr)

        self.buffer = CTDEReplayBuffer(buffer_capacity, full_dim,
                                       pdn_act_dim, tn_act_dim)
        self._update_steps = 0

    @torch.no_grad()
    def act_pdn(self, obs_full, deterministic=False):
        o = torch.as_tensor(obs_full, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.pdn_policy.sample(self._pdn_actor_obs(o), deterministic=deterministic
                                      ).cpu().numpy().reshape(-1)

    @torch.no_grad()
    def act_tn(self, obs_full, deterministic=False):
        o = torch.as_tensor(obs_full, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.tn_policy.sample(self._tn_actor_obs(o), deterministic=deterministic
                                     ).cpu().numpy().reshape(-1)

    def _pdn_actor_obs(self, full_obs):
        if self.actor_observation == "full":
            return full_obs
        return full_obs[..., :self.pdn_obs_dim]

    def _tn_actor_obs(self, full_obs):
        if self.actor_observation == "full":
            return full_obs
        return torch.cat([full_obs[..., :1],
                          full_obs[..., self.pdn_obs_dim:]], dim=-1)

    def alpha_pdn(self):
        return self.log_alpha_pdn.exp().item()

    def alpha_tn(self):
        return self.log_alpha_tn.exp().item()

    def update(self, batch_size=256, normalize_fn=None, update_actor=True):
        if len(self.buffer) < batch_size:
            return None
        s, a_pdn, a_tn, r, s2, d = self.buffer.sample(batch_size)
        # Keep raw physical observations for the same safety projection used
        # by data collection and PIP.  Earlier CTDE optimized unprojected
        # actions while its replay contained projected actions, creating an
        # avoidable off-manifold target/actor bias.
        s_raw = np.asarray(s, dtype=np.float32).copy()
        s2_raw = np.asarray(s2, dtype=np.float32).copy()
        if normalize_fn is not None:
            s = normalize_fn(s)
            s2 = normalize_fn(s2)
        s = torch.as_tensor(s, device=self.device)
        a_pdn = torch.as_tensor(a_pdn, device=self.device)
        a_tn = torch.as_tensor(a_tn, device=self.device)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)

        ap = self.log_alpha_pdn.exp()
        at = self.log_alpha_tn.exp()

        # --- Centralized critic ---
        with torch.no_grad():
            a2_pdn, lp2_pdn = self.pdn_policy.sample_with_log_prob(
                self._pdn_actor_obs(s2))
            a2_tn, lp2_tn = self.tn_policy.sample_with_log_prob(
                self._tn_actor_obs(s2))
            a2p_np, a2t_np = batch_projection(
                a2_pdn.cpu().numpy(), s2_raw[:, :self.pdn_obs_dim],
                a2_tn.cpu().numpy(), s2_raw[:, self.pdn_obs_dim:])
            a2_pdn = torch.as_tensor(a2p_np, device=self.device)
            a2_tn = torch.as_tensor(a2t_np, device=self.device)
            q1t, q2t = self.q_target(s2, torch.cat([a2_pdn, a2_tn], dim=-1))
            q_t = torch.min(q1t, q2t) - ap * lp2_pdn - at * lp2_tn
            y = r + self.gamma * (1 - d) * q_t
        q1, q2 = self.q(s, torch.cat([a_pdn, a_tn], dim=-1))
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.clip_norm)
        self.q_opt.step()

        pdn_loss = tn_loss = None
        actor_due = (bool(update_actor)
                     and self._update_steps % self.policy_delay == 0)
        if actor_due:
            # --- delayed actor improvement after critic fitting ---
            pdn_actor_s = self._pdn_actor_obs(s)
            tn_actor_s = self._tn_actor_obs(s)
            a_new_pdn, lp_new_pdn = self.pdn_policy.sample_with_log_prob(
                pdn_actor_s)
            station = s_raw[:, :self.pdn_obs_dim][:, 5:].reshape(-1, 32, 5)
            active = ((station[:, :, 1] < 0.95)
                      | (station[:, :, 4] > 20.0))
            active_t = torch.as_tensor(active, device=self.device)
            a_new_pdn = torch.where(
                active_t, torch.clamp(a_new_pdn, min=0.0), a_new_pdn)
            q1n, q2n = self.q(s, torch.cat([a_new_pdn, a_tn], dim=-1))
            q_pdn = torch.min(q1n, q2n)
            w_pdn = torch.clamp(
                self.actor_q_scale / (q_pdn.detach().abs().mean() + 1e-6),
                max=10.0)
            pdn_loss = (ap.detach() * lp_new_pdn - w_pdn * q_pdn).mean()
            if self.actor_prox_coef > 0:
                mean_pdn = torch.tanh(self.pdn_policy.forward(pdn_actor_s)[0])
                pdn_loss = pdn_loss + self.actor_prox_coef * \
                    F.mse_loss(mean_pdn, a_pdn.detach())
            self.pdn_opt.zero_grad()
            pdn_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pdn_policy.parameters(), 1.0)
            self.pdn_opt.step()

            a_new_tn, lp_new_tn = self.tn_policy.sample_with_log_prob(tn_actor_s)
            q1n, q2n = self.q(s, torch.cat([a_pdn, a_new_tn], dim=-1))
            q_tn = torch.min(q1n, q2n)
            w_tn = torch.clamp(
                self.actor_q_scale / (q_tn.detach().abs().mean() + 1e-6),
                max=10.0)
            tn_loss = (at.detach() * lp_new_tn - w_tn * q_tn).mean()
            if self.actor_prox_coef > 0:
                mean_tn = torch.tanh(self.tn_policy.forward(tn_actor_s)[0])
                tn_loss = tn_loss + self.actor_prox_coef * \
                    F.mse_loss(mean_tn, a_tn.detach())
            self.tn_opt.zero_grad()
            tn_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.tn_policy.parameters(), 1.0)
            self.tn_opt.step()

            alpha_pdn_loss = -(
                self.log_alpha_pdn
                * (lp_new_pdn.detach() + self.target_entropy_pdn)
            ).mean()
            self.alpha_pdn_opt.zero_grad()
            alpha_pdn_loss.backward()
            self.alpha_pdn_opt.step()

            alpha_tn_loss = -(
                self.log_alpha_tn
                * (lp_new_tn.detach() + self.target_entropy_tn)
            ).mean()
            self.alpha_tn_opt.zero_grad()
            alpha_tn_loss.backward()
            self.alpha_tn_opt.step()
            with torch.no_grad():
                floor = np.log(self.alpha_min)
                self.log_alpha_pdn.clamp_(min=floor)
                self.log_alpha_tn.clamp_(min=floor)

        # --- Polyak ---
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(),
                             self.q_target.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        self._update_steps += 1
        return {"q_loss": float(q_loss.item()),
                "pdn_loss": (float(pdn_loss.item())
                             if pdn_loss is not None else None),
                "tn_loss": (float(tn_loss.item())
                            if tn_loss is not None else None),
                "alpha_pdn": float(self.alpha_pdn()),
                "alpha_tn": float(self.alpha_tn())}

    def save(self, path_prefix):
        torch.save(self.pdn_policy.state_dict(), f"{path_prefix}_pdn_policy.pt")
        torch.save(self.tn_policy.state_dict(), f"{path_prefix}_tn_policy.pt")
        torch.save(self.q.state_dict(), f"{path_prefix}_q.pt")

    def load(self, path_prefix):
        self.pdn_policy.load_state_dict(torch.load(
            f"{path_prefix}_pdn_policy.pt", map_location=self.device))
        self.tn_policy.load_state_dict(torch.load(
            f"{path_prefix}_tn_policy.pt", map_location=self.device))
        self.q.load_state_dict(torch.load(
            f"{path_prefix}_q.pt", map_location=self.device))
