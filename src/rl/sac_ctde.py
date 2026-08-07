"""Centralized-critic SAC (CTDE) for the two-agent coupled environment.

Both actors see the FULL observation (power grid + traffic); a SINGLE shared
critic sees (full_obs, a_pdn, a_tn) and learns the shared social-welfare
value. Each actor maximizes its own entropy-regularized Q with the other
actor's action sampled from the current batch — this resolves the credit
assignment / non-stationarity that plagues independent actors with a shared
reward. This is the standard "open information" upper bound.

Buffer stores (s_full, a_pdn, a_tn, r, s2_full, done).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sac import GaussianPolicy, TwinQ, _mlp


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
                 dp_sigma=0.0, clip_norm=1.0, device="cuda"):
        self.full_dim = full_dim
        self.pdn_act_dim = pdn_act_dim
        self.tn_act_dim = tn_act_dim
        self.gamma = gamma
        self.tau = tau
        self.dp_sigma = float(dp_sigma)
        self.clip_norm = float(clip_norm)
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")

        self.pdn_policy = GaussianPolicy(full_dim, pdn_act_dim).to(self.device)
        self.tn_policy = GaussianPolicy(full_dim, tn_act_dim).to(self.device)
        self.q = TwinQ(full_dim, pdn_act_dim + tn_act_dim).to(self.device)
        self.q_target = TwinQ(full_dim, pdn_act_dim + tn_act_dim).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        self.log_alpha_pdn = torch.zeros(1, requires_grad=True,
                                         device=self.device)
        self.log_alpha_tn = torch.zeros(1, requires_grad=True,
                                        device=self.device)

        self.pdn_opt = torch.optim.Adam(self.pdn_policy.parameters(), lr=lr)
        self.tn_opt = torch.optim.Adam(self.tn_policy.parameters(), lr=lr)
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
        return self.pdn_policy.sample(o, deterministic=deterministic
                                      ).cpu().numpy().reshape(-1)

    @torch.no_grad()
    def act_tn(self, obs_full, deterministic=False):
        o = torch.as_tensor(obs_full, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.tn_policy.sample(o, deterministic=deterministic
                                     ).cpu().numpy().reshape(-1)

    def alpha_pdn(self):
        return self.log_alpha_pdn.exp().item()

    def alpha_tn(self):
        return self.log_alpha_tn.exp().item()

    def update(self, batch_size=256):
        if len(self.buffer) < batch_size:
            return None
        s, a_pdn, a_tn, r, s2, d = self.buffer.sample(batch_size)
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
            a2_pdn = self.pdn_policy.sample(s2)
            a2_tn = self.tn_policy.sample(s2)
            lp2_pdn = self.pdn_policy.log_prob(s2, a2_pdn)
            lp2_tn = self.tn_policy.log_prob(s2, a2_tn)
            q1t, q2t = self.q_target(s2, torch.cat([a2_pdn, a2_tn], dim=-1))
            q_t = torch.min(q1t, q2t) - ap * lp2_pdn - at * lp2_tn
            y = r + self.gamma * (1 - d) * q_t
        q1, q2 = self.q(s, torch.cat([a_pdn, a_tn], dim=-1))
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.clip_norm)
        if self.dp_sigma > 0:
            for pp in self.q.parameters():
                pp.grad.add_(torch.randn_like(pp.grad)
                             * self.dp_sigma * self.clip_norm)
        self.q_opt.step()

        # --- PDN actor: alpha*logp - Q(s, a_pdn_new, a_tn_sampled) ---
        a_new_pdn = self.pdn_policy.sample(s)
        lp_new_pdn = self.pdn_policy.log_prob(s, a_new_pdn)
        q1n, q2n = self.q(s, torch.cat([a_new_pdn, a_tn], dim=-1))
        pdn_loss = (ap.detach() * lp_new_pdn
                    - torch.min(q1n, q2n)).mean()
        self.pdn_opt.zero_grad()
        pdn_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.pdn_policy.parameters(), 1.0)
        self.pdn_opt.step()

        # --- TN actor: alpha*logp - Q(s, a_pdn_sampled, a_tn_new) ---
        a_new_tn = self.tn_policy.sample(s)
        lp_new_tn = self.tn_policy.log_prob(s, a_new_tn)
        q1n, q2n = self.q(s, torch.cat([a_pdn, a_new_tn], dim=-1))
        tn_loss = (at.detach() * lp_new_tn
                   - torch.min(q1n, q2n)).mean()
        self.tn_opt.zero_grad()
        tn_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.tn_policy.parameters(), 1.0)
        self.tn_opt.step()

        # --- Entropy coefficients ---
        alpha_pdn_loss = -(self.log_alpha_pdn
                           * (lp_new_pdn.detach() + self.pdn_act_dim)).mean()
        self.alpha_pdn_opt.zero_grad()
        alpha_pdn_loss.backward()
        self.alpha_pdn_opt.step()

        alpha_tn_loss = -(self.log_alpha_tn
                          * (lp_new_tn.detach() + self.tn_act_dim)).mean()
        self.alpha_tn_opt.zero_grad()
        alpha_tn_loss.backward()
        self.alpha_tn_opt.step()

        # --- Polyak ---
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(),
                             self.q_target.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        self._update_steps += 1
        return {"q_loss": float(q_loss.item()),
                "pdn_loss": float(pdn_loss.item()),
                "tn_loss": float(tn_loss.item()),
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
