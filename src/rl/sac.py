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
        action, _ = self.sample_with_log_prob(obs, deterministic)
        return action

    def sample_with_log_prob(self, obs, deterministic=False):
        """Draw a reparameterized action and its exact squashed log-density.

        Keeping the pre-tanh sample avoids the lossy
        ``atanh(tanh(u))`` round trip at saturated actions.  Continuous
        densities may legitimately have positive log-density, so callers must
        not clamp log-p to zero.
        """
        mean, log_std = self.forward(obs)
        if deterministic:
            u = mean
        else:
            u = mean + log_std.exp() * torch.randn_like(mean)
        action = torch.tanh(u)
        normal_logp = -0.5 * (
            ((u - mean) / log_std.exp()) ** 2
            + 2.0 * log_std + np.log(2.0 * np.pi)
        )
        # Stable log(1 - tanh(u)^2), as used by standard SAC implementations.
        log_det = 2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))
        logp = (normal_logp - log_det).sum(dim=-1, keepdim=True)
        return action, logp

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
                 target_entropy=None, init_alpha=0.005, alpha_min=0.001,
                 actor_lr=None, policy_delay=1, actor_prox_coef=0.0,
                 actor_q_scale=1.0, device="cuda"):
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

        if init_alpha <= 0 or alpha_min <= 0:
            raise ValueError("init_alpha and alpha_min must be positive")
        self.log_alpha = torch.tensor(
            [np.log(float(init_alpha))], dtype=torch.float32,
            requires_grad=True, device=self.device)
        self.target_entropy = (
            -act_dim if target_entropy is None else float(target_entropy)
        )
        # With 40 joint action dimensions, alpha=1 makes the entropy bonus tens
        # of reward units per step and can completely dominate the physical
        # cost signal.  A small positive floor retains exploration without
        # forcing the policy to optimize entropy instead of system welfare.
        self.alpha_min = float(alpha_min)
        self.policy_delay = max(1, int(policy_delay))
        self.actor_prox_coef = float(actor_prox_coef)
        self.actor_q_scale = float(actor_q_scale)

        self.policy_opt = torch.optim.Adam(
            self.policy.parameters(), lr=lr if actor_lr is None else actor_lr)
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

    def update(self, batch_size=256, normalize_fn=None, update_actor=True):
        """One gradient step on a batch; returns dict of loss stats."""
        if len(self.buffer) < batch_size:
            return None
        s, a, r, s2, d, a_other = self.buffer.sample(batch_size)
        # Replay remains in raw physical coordinates.  Applying one current
        # normalizer snapshot to the sampled batch avoids mixing transitions
        # encoded under different historical running statistics.
        if normalize_fn is not None:
            s = normalize_fn(s)
            s2 = normalize_fn(s2)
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
            a2, logp2 = self.policy.sample_with_log_prob(s2)
            q1t, q2t = self.q_target(s2, a2, a2_other if self.other_act_dim else None)
            q_target = torch.min(q1t, q2t) - alpha * logp2
            y = r + self.gamma * (1 - d) * q_target
        q1, q2 = self.q(s, a, a_other if self.other_act_dim else None)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.q_opt.step()

        policy_loss = None
        entropy = None
        actor_due = (bool(update_actor)
                     and self._update_steps % self.policy_delay == 0)
        if actor_due:
            # Re-forward after the critic step.  Delaying this branch gives the
            # critic time to fit the replay distribution before the high-
            # dimensional actor follows its local Q tangent.
            a_new, logp_new = self.policy.sample_with_log_prob(s)
            q1n, q2n = self.q(
                s, a_new, a_other if self.other_act_dim else None)
            q_min = torch.min(q1n, q2n)
            # Reward units and scenario severity change |Q| by orders of
            # magnitude.  Normalize only the actor's Q coefficient (the critic
            # still learns the true Bellman target), as in TD3+BC, so policy
            # step size is not an accidental function of reward scale.
            q_weight = torch.clamp(
                self.actor_q_scale / (q_min.detach().abs().mean() + 1e-6),
                max=10.0)
            policy_loss = (
                alpha.detach() * logp_new - q_weight * q_min).mean()
            if self.actor_prox_coef > 0:
                mean_action = torch.tanh(self.policy.forward(s)[0])
                policy_loss = policy_loss + self.actor_prox_coef * \
                    F.mse_loss(mean_action, a.detach())
            self.policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.policy_opt.step()

            # Temperature is a policy-side variable and stays frozen during
            # critic prefit/delayed steps.
            alpha_loss = -(
                self.log_alpha
                * (logp_new.detach() + self.target_entropy)
            ).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            torch.nn.utils.clip_grad_norm_([self.log_alpha], 1.0)
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.data.clamp_(min=np.log(self.alpha_min))
            entropy = float(-logp_new.mean().item())

        # --- Polyak target update ---
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(),
                             self.q_target.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        self._update_steps += 1
        return {
            "q_loss": float(q_loss.item()),
            "policy_loss": (float(policy_loss.item())
                            if policy_loss is not None else None),
            "alpha": float(self.alpha()),
            "entropy": entropy,
        }

    def save(self, path_prefix: str):
        torch.save(self.policy.state_dict(), f"{path_prefix}_policy.pt")
        torch.save(self.q.state_dict(), f"{path_prefix}_q.pt")

    def load(self, path_prefix: str):
        self.policy.load_state_dict(
            torch.load(f"{path_prefix}_policy.pt", map_location=self.device))
        self.q.load_state_dict(
            torch.load(f"{path_prefix}_q.pt", map_location=self.device))
