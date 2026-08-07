"""Soft Actor-Critic agent (Haarnoja et al. 2018) with automatic temperature.

Continuous actions in [-1, 1] (tanh-squashed Gaussian policy), twin Q
networks with target networks, and entropy coefficient auto-tuning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .replay_buffer import ReplayBuffer


def _mlp(sizes, activation=nn.ReLU, out_activation=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else out_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy: action = tanh(mean + std * z)."""

    def __init__(self, obs_dim, act_dim, hidden=256, log_std_init=-1.0):
        super().__init__()
        self.net = _mlp([obs_dim, hidden, hidden, 2 * act_dim])
        # Bias the log_std outputs toward log_std_init (std ~0.37). With the
        # default std=1 the tanh-squashed exploration is nearly uniform and
        # concentrated at the +/-1 extremes, so the all-zero (neutral/JOINT)
        # action region is almost never sampled, its Q is poorly estimated,
        # and SAC collapses to a bang-bang local optimum worse than doing
        # nothing. A small initial std keeps exploration near the neutral
        # region so the critic learns its value.
        with torch.no_grad():
            self.net[-2].bias[act_dim:] = log_std_init

    def forward(self, obs):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        # Floor at -5 (std >= ~0.007): a collapsed std makes log-probs explode
        # (logp ~ -(u-mean)^2/std^2), which with auto-alpha drives alpha -> inf
        # -> NaN under large-magnitude rewards. Standard -20 floor is unsafe
        # here; reward scaling in the trainer handles the magnitude.
        log_std = log_std.clamp(-5.0, 2.0)
        return mean, log_std

    def sample(self, obs, deterministic=False):
        mean, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        z = torch.randn_like(std)
        return torch.tanh(mean + std * z)

    def log_prob(self, obs, action):
        """Log-prob of a (already tanh-squashed) action under the policy."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        # atanh with clamp: tanh saturation gives float32-exact +/-1.0, and
        # log1p(-1.0) = log(0) = -inf would poison logp -> inf Q target -> NaN
        # loss. Clamping keeps u finite (standard SAC practice).
        u = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        logp = -0.5 * (((u - mean) / (std + 1e-6)) ** 2
                       + 2 * log_std + np.log(2 * np.pi))
        logp = logp - torch.log(1 - action ** 2 + 1e-6)
        return logp.sum(-1, keepdim=True)


class TwinQ(nn.Module):
    def __init__(self, obs_dim, act_dim, other_act_dim=0, hidden=256):
        super().__init__()
        self.q1 = _mlp([obs_dim + act_dim + other_act_dim, hidden, hidden, 1])
        self.q2 = _mlp([obs_dim + act_dim + other_act_dim, hidden, hidden, 1])

    def forward(self, obs, act, other_act=None):
        x = [obs, act]
        if other_act is not None:
            x.append(other_act)
        return self.q1(torch.cat(x, dim=-1)), self.q2(torch.cat(x, dim=-1))


class SACAgent:
    """Single SAC agent for one actor (PDN or TN) with its own reward.

    Args:
        obs_dim: observation dimension
        act_dim: action dimension (continuous, [-1, 1])
        buffer_capacity: replay buffer size
        lr / gamma / tau: standard SAC hyperparameters
        target_entropy: auto-tuned alpha target (default -act_dim)
    """

    def __init__(self, obs_dim, act_dim, other_act_dim=0,
                 buffer_capacity=200_000, lr=3e-4, gamma=0.99, tau=0.005,
                 target_entropy=None, device="cuda"):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.other_act_dim = int(other_act_dim)
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device if torch.cuda.is_available()
                                   else "cpu")

        self.policy = GaussianPolicy(obs_dim, act_dim).to(self.device)
        self.q = TwinQ(obs_dim, act_dim, self.other_act_dim).to(self.device)
        self.q_target = TwinQ(obs_dim, act_dim, self.other_act_dim).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.zeros(1, requires_grad=True,
                                     device=self.device)
        self.target_entropy = (
            -act_dim if target_entropy is None else float(target_entropy)
        )
        # Alpha floor: prevents entropy collapse (policy determinization)
        # which, under independent critics with a shared reward, drives
        # strategies to extreme actions and degrades long-run performance.
        self.alpha_min = 0.2

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(buffer_capacity, obs_dim, act_dim,
                                   self.other_act_dim)
        self._update_steps = 0

    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        a = self.policy.sample(obs_t, deterministic=deterministic)
        return a.cpu().numpy().reshape(-1)

    def update(self, batch_size=256):
        """One gradient step on a batch; returns dict of loss stats."""
        if len(self.buffer) < batch_size:
            return None
        s, a, r, s2, d, a_other = self.buffer.sample(batch_size)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)
        a_other = torch.as_tensor(a_other, device=self.device)
        a2_other = a_other  # other's next action is the same stored one (we
        # only have one-step lookahead of the other's public action; using the
        # stored transition's other-action is a consistent approximation)

        alpha = self.log_alpha.exp()

        # --- Critic loss: MSE to target Q with entropy bonus ---
        with torch.no_grad():
            a2 = self.policy.sample(s2)
            logp2 = self.policy.log_prob(s2, a2)
            q1t, q2t = self.q_target(s2, a2, a2_other if self.other_act_dim else None)
            q_target = torch.min(q1t, q2t) - alpha * logp2
            y = r + self.gamma * (1 - d) * q_target
        q1, q2 = self.q(s, a, a_other if self.other_act_dim else None)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.q_opt.step()

        # --- Actor loss: alpha * logp - min Q ---
        # IMPORTANT: re-forward the critic AFTER its optimizer step, so the
        # autograd graph points at the updated parameters (backwarding a graph
        # built before an inplace param update raises version errors).
        a_new = self.policy.sample(s)
        logp_new = self.policy.log_prob(s, a_new)
        q1n, q2n = self.q(s, a_new, a_other if self.other_act_dim else None)
        q_min = torch.min(q1n, q2n)
        policy_loss = (alpha.detach() * logp_new - q_min).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_opt.step()

        # --- Alpha loss ---
        alpha_loss = -(self.log_alpha
                       * (logp_new.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        torch.nn.utils.clip_grad_norm_([self.log_alpha], 1.0)
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.data.clamp_(min=np.log(self.alpha_min))

        # --- Polyak target update ---
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(),
                             self.q_target.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        self._update_steps += 1
        return {
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": float(self.alpha()),
            "entropy": float(-logp_new.mean().item()),
        }

    def save(self, path_prefix: str):
        torch.save(self.policy.state_dict(), f"{path_prefix}_policy.pt")
        torch.save(self.q.state_dict(), f"{path_prefix}_q.pt")

    def load(self, path_prefix: str):
        self.policy.load_state_dict(
            torch.load(f"{path_prefix}_policy.pt", map_location=self.device))
        self.q.load_state_dict(
            torch.load(f"{path_prefix}_q.pt", map_location=self.device))
