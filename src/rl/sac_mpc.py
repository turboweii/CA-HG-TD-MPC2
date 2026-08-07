"""Privacy-preserving SAC via secret-shared additive critic (VFL/SMPC style).

Information structure (v2 — addresses reviewer objections):
- Joint critic is ADDITIVELY DECOMPOSED:
      Q(s_pdn, a_pdn, s_tn, a_tn) = Q_pdn(s_pdn, a_pdn) + Q_tn(s_tn, a_tn)
- Each party holds only its own additive share (sees only its own
  observations and actions).
- CRITIC GRADIENTS never leave a party in the clear: each party computes its
  local gradient, splits it with additive secret sharing (mod p), sends only
  ONE share to a (trusted, data-free) aggregation server, which sums the
  shares — recovering only the SUM of both gradients — adds Gaussian DP
  noise (std sigma, budgeted via RDP), and returns the noisy aggregated
  gradient for both parties to apply. No party ever sees the other's raw
  gradient or data.
- The joint Q-target value (sum of both parties' target shares) is treated
  as a public SYSTEM-LEVEL value signal (like a market price) and may be
  additionally DP-perturbed (--q-noise) — raw states/features are never
  shared.

This responds to: noise on GRADIENTS not Q outputs (DP-SGD standard,
reviewer R1#3 / R3#2); quantitative (eps, delta) accounting via RDP
(R1#2); and the QMIX-repackaging objection (R3#1b) — unlike QMIX the local
Q shares are never aggregated into a centralized mixer in the clear.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sac import GaussianPolicy, _mlp
from .replay_buffer import ReplayBuffer
from .secretsharing import SecretSharer


class AdditiveCriticPart(nn.Module):
    """One party's additive share of the joint Q: Q_i(s_i, a_i).

    Split into a LOCAL encoder (different input dims per party) and a SHARED
    value head (identical structure across parties). Only the shared head's
    gradient is secret-shared and DP-noised by the aggregation server — its
    shapes match across parties. The local encoder updates purely locally
    (its gradient carries private feature information and never leaves).
    """

    def __init__(self, obs_dim, act_dim, hidden=256, embed_dim=64):
        super().__init__()
        self.encoder = _mlp([obs_dim + act_dim, hidden, embed_dim])
        self.head = _mlp([embed_dim, hidden, 1])

    def forward(self, obs, act):
        return self.head(self.encoder(torch.cat([obs, act], dim=-1)))


def _flat_params(module: nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().reshape(-1)
                           for p in module.parameters()])


class MPCSACAgent:
    """One party of the VFL-SMPC SAC pair (v2 secret-shared gradient protocol).

    Args:
        name: 'pdn' or 'tn'
        obs_dim / act_dim: local observation/action dims
        dp_sigma: Gaussian noise std added by the server to the AGGREGATED
                  critic gradient (DP-SGD); RDP accounting in the trainer.
        q_dp_epsilon: if > 0, Laplace noise on the exchanged joint Q signal.
    """

    def __init__(self, name, obs_dim, act_dim, buffer_capacity=200_000,
                 lr=3e-4, gamma=0.99, tau=0.005, dp_sigma=0.0,
                 q_dp_epsilon=0.0, device="cuda"):
        self.name = name
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.lr = lr
        self.dp_sigma = float(dp_sigma)
        self.q_dp_epsilon = float(q_dp_epsilon)
        self.clip_norm = 1.0  # DP-SGD gradient clip norm (set by trainer)
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")

        self.policy = GaussianPolicy(obs_dim, act_dim).to(self.device)
        self.q = AdditiveCriticPart(obs_dim, act_dim).to(self.device)
        self.q_target = AdditiveCriticPart(obs_dim, act_dim).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.zeros(1, requires_grad=True,
                                     device=self.device)
        self.target_entropy = -act_dim

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(buffer_capacity, obs_dim, act_dim)
        self._update_steps = 0
        self.sharer = SecretSharer()

    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.policy.sample(o, deterministic=deterministic
                                  ).cpu().numpy().reshape(-1)

    @torch.no_grad()
    def joint_q_on(self, obs, act, target=False, other_q=None):
        """Local joint-Q contribution (own share + optional other's share).

        Returns numpy scalar per sample. If q_dp_epsilon > 0, Laplace noise
        is added to the JOINT value signal (defense-in-depth on top of the
        gradient-level DP)."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        net = self.q_target if target else self.q
        with torch.no_grad():
            q = net(o, a).squeeze(-1).cpu().numpy()
        if other_q is not None:
            q = q + np.asarray(other_q, dtype=np.float64)
        if self.q_dp_epsilon > 0 and q.size > 0:
            q = q + np.random.laplace(0.0, 1.0 / self.q_dp_epsilon,
                                      size=q.shape)
        return q

    # ------------------------------------------------------------------
    # v2 protocol: critic gradients are secret-shared and DP-noised
    # ------------------------------------------------------------------
    def critic_grad_shares(self, batch, joint_q_target, other_logp_next=None,
                           other_alpha=None, rng=None):
        """Compute the LOCAL critic gradient and return its secret share.

        Args:
            batch: (s, a, r, s2, d) local transitions (aligned with the other
                   party's by the trainer)
            joint_q_target: (numpy) JOINT target-Q value on next states
                            (sum of both parties' target shares, from server)
            other_logp_next / other_alpha: other party's entropy terms
            rng: RNG for share splitting

        Returns:
            share2 (numpy int vector) to SEND to the server; the party keeps
            share1 internally and applies the aggregated gradient later.
        """
        s, a, r, s2, d = batch
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)
        alpha = self.log_alpha.exp()

        with torch.no_grad():
            a2 = self.policy.sample(s2)
            logp2 = self.policy.log_prob(s2, a2)
            if other_logp_next is not None and other_alpha is not None:
                bonus = (alpha * logp2
                         + other_alpha * torch.as_tensor(
                             other_logp_next, device=self.device).unsqueeze(1))
            else:
                bonus = alpha * logp2
            y = (r + self.gamma * (1 - d)
                 * (torch.as_tensor(joint_q_target, device=self.device
                                    ).unsqueeze(1) - bonus))

        q_pred = self.q(s, a)
        q_loss = F.mse_loss(q_pred, y)
        self.q.zero_grad()
        q_loss.backward()
        head_grads = _flat_params(self.q.head)
        enc_grads = _flat_params(self.q.encoder)
        self.q.zero_grad()
        # DP-SGD gradient clipping (norm C) — sigma is a MULTIPLE of C
        C = getattr(self, 'clip_norm', 1.0)
        norm = float(np.linalg.norm(head_grads))
        if norm > C:
            head_grads = head_grads * (C / norm)

        # shared head gradient -> secret share (sent to server)
        s1, s2_share = self.sharer.share(head_grads, rng)
        self._local_grad_share = s1          # kept locally
        self._local_enc_grad = enc_grads     # applied locally below
        return s2_share

    def apply_noisy_agg_grad(self, noisy_agg_grad: np.ndarray):
        """Apply the server's noisy aggregated HEAD gradient (manual SGD),
        then the LOCAL encoder gradient (never shared), then Polyak."""
        head_grad = torch.as_tensor(noisy_agg_grad, dtype=torch.float32,
                                    device=self.device)
        with torch.no_grad():
            offset = 0
            for p in self.q.head.parameters():
                n = p.numel()
                p.add_(-self.lr * head_grad[offset:offset + n].view_as(p))
                offset += n
            enc_grad = torch.as_tensor(self._local_enc_grad,
                                       dtype=torch.float32,
                                       device=self.device)
            offset = 0
            for p in self.q.encoder.parameters():
                n = p.numel()
                p.add_(-self.lr * enc_grad[offset:offset + n].view_as(p))
                offset += n
        # Polyak target update
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)
        self._update_steps += 1

    # ------------------------------------------------------------------
    # Actor update: local policy, uses the JOINT Q value signal only
    # ------------------------------------------------------------------
    def update_actor(self, batch, other_q=None):
        """Update the local actor with the joint Q (own share + other's)."""
        s, a, r, s2, d = batch
        s = torch.as_tensor(s, device=self.device)
        alpha = self.log_alpha.exp()
        a_new = self.policy.sample(s)
        logp_new = self.policy.log_prob(s, a_new)
        q_own = self.q(s, a_new)
        if other_q is not None:
            q_own = q_own + torch.as_tensor(other_q, device=self.device
                                            ).unsqueeze(1)
        policy_loss = (alpha.detach() * logp_new - q_own).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_opt.step()

        alpha_loss = -(self.log_alpha
                       * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        return {"policy_loss": float(policy_loss.item())}

    def save(self, path_prefix):
        torch.save(self.policy.state_dict(), f"{path_prefix}_{self.name}_policy.pt")
        torch.save(self.q.state_dict(), f"{path_prefix}_{self.name}_q.pt")

    def load(self, path_prefix):
        self.policy.load_state_dict(torch.load(
            f"{path_prefix}_{self.name}_policy.pt", map_location=self.device))
        self.q.load_state_dict(torch.load(
            f"{path_prefix}_{self.name}_q.pt", map_location=self.device))
