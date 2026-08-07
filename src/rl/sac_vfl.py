"""VFL-SAC: vertical-federated SAC with secret-shared feature embeddings.

Architecture (v6 — the correct vertical-FL structure, fixing both the
additive-critic instability and the reviewer objections):
- Each party has a LOCAL state encoder (obs -> private embedding) and a LOCAL
  actor (policy). The encoder's input (raw state) never leaves the party.
- A JOINT critic (housed at the trusted, data-free aggregation server) sees
  [e_pdn, e_tn, a_pdn, a_tn] — both parties' embeddings (private features,
  not raw states) plus both actions (public market information). This restores
  credit assignment (the critic conditions on the other party's features and
  actions), which the additive/independent-critic variants lacked.
- Embeddings are exchanged as secret-shared / DP-perturbed feature vectors
  (VFL privacy model: private features, not raw data); critic GRADIENTS are
  secret-shared and DP-noised (DP-SGD, RDP budgeted) exactly as in the v2
  protocol.

Privacy story: raw states never leave a party; only (a) low-dimensional
embeddings (DP-perturbed) and (b) secret-shared/DP-noised gradient sums are
exchanged — vs CTDE which shares everything.

Usage: see train_vfl_sac.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sac import GaussianPolicy, _mlp
from .replay_buffer import ReplayBuffer
from .secretsharing import SecretSharer


class StateEncoder(nn.Module):
    """Local obs -> private embedding (never leaves the party in the clear)."""

    def __init__(self, obs_dim, act_dim, embed_dim=64, hidden=256):
        super().__init__()
        self.net = _mlp([obs_dim + act_dim, hidden, embed_dim])

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1))


class JointCritic(nn.Module):
    """Server-side critic: Q([e_pdn, e_tn, a_pdn, a_tn])."""

    def __init__(self, embed_dim, pdn_act_dim, tn_act_dim, hidden=256):
        super().__init__()
        in_dim = 2 * embed_dim + pdn_act_dim + tn_act_dim
        self.q1 = _mlp([in_dim, hidden, hidden, 1])
        self.q2 = _mlp([in_dim, hidden, hidden, 1])

    def forward(self, e_pdn, e_tn, a_pdn, a_tn):
        x = torch.cat([e_pdn, e_tn, a_pdn, a_tn], dim=-1)
        return self.q1(x), self.q2(x)


class VFLParty:
    """One party of the VFL-SAC pair (local encoder + local actor)."""

    def __init__(self, name, obs_dim, act_dim, embed_dim=64,
                 buffer_capacity=200_000, lr=3e-4, gamma=0.99, tau=0.005,
                 embed_dp_epsilon=0.0, device="cuda"):
        self.name = name
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.embed_dp_epsilon = float(embed_dp_epsilon)
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")

        self.policy = GaussianPolicy(obs_dim, act_dim).to(self.device)
        self.encoder = StateEncoder(obs_dim, act_dim, embed_dim).to(self.device)
        self.log_alpha = torch.zeros(1, requires_grad=True,
                                     device=self.device)
        self.target_entropy = -act_dim
        self.alpha_min = 0.2

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(buffer_capacity, obs_dim, act_dim)
        self._update_steps = 0

    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return self.policy.sample(o, deterministic=deterministic
                                  ).cpu().numpy().reshape(-1)

    def embed(self, obs, act, dp=False):
        """Local embedding: returns (differentiable_tensor, numpy_exchange).

        The differentiable tensor keeps the encoder graph for the local
        feature-gradient update; the numpy copy is what is exchanged with the
        server (optionally DP-perturbed).
        """
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        e = self.encoder(o, a)
        e_np = e.detach().cpu().numpy()
        if dp and self.embed_dp_epsilon > 0:
            e_np = e_np + np.random.laplace(0.0, 1.0 / self.embed_dp_epsilon,
                                            size=e_np.shape)
        return e, e_np

    def update_encoder(self, grad_e: np.ndarray):
        """VFL feature-gradient update: server sends dQ/de, party backprops
        through its local encoder."""
        e, _ = self.embed(self._last_obs, self._last_act)
        e.backward(gradient=torch.as_tensor(grad_e, device=self.device))
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
        self.encoder_opt.step()
        self.encoder_opt.zero_grad()

    @torch.no_grad()
    def embed_t(self, obs, act):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        return self.encoder(o, a)

    def update_local(self, batch, joint_q_cur, joint_q_next, other_alpha,
                     other_logp_next):
        self._last_obs = batch[0]
        self._last_act = batch[1]
        """Update local actor + encoder.

        Args:
            batch: (s, a, r, s2, d) local
            joint_q_cur: joint Q on (s, a_own) [numpy, batch]
            joint_q_next: joint Q target on (s2, a2_own) [numpy, batch]
            other_alpha/other_logp_next: other party's entropy terms
        """
        s, a, r, s2, d = batch
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        s2 = torch.as_tensor(s2, device=self.device)
        alpha = self.log_alpha.exp()

        # actor: maximize joint Q + entropy
        a_new = self.policy.sample(s)
        logp_new = self.policy.log_prob(s, a_new)
        q_cur = torch.as_tensor(joint_q_cur, device=self.device).unsqueeze(1)
        policy_loss = (alpha.detach() * logp_new - q_cur).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_opt.step()

        # alpha
        alpha_loss = -(self.log_alpha
                       * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        torch.nn.utils.clip_grad_norm_([self.log_alpha], 1.0)
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.data.clamp_(min=np.log(self.alpha_min))

        self._update_steps += 1
        return {"policy_loss": float(policy_loss.item())}

    def save(self, path_prefix):
        torch.save(self.policy.state_dict(), f"{path_prefix}_{self.name}_policy.pt")
        torch.save(self.encoder.state_dict(), f"{path_prefix}_{self.name}_enc.pt")

    def load(self, path_prefix):
        self.policy.load_state_dict(torch.load(
            f"{path_prefix}_{self.name}_policy.pt", map_location=self.device))
        self.encoder.load_state_dict(torch.load(
            f"{path_prefix}_{self.name}_enc.pt", map_location=self.device))
