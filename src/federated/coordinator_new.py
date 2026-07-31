"""
VFL-SAC-New Coordinator: Q-Value Fusion based Federated Learning

Key difference from original VFL-SAC:
- Noise is added to 1D Q-values instead of 64D embeddings
- Much better privacy-utility trade-off
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import copy

from ..models.actor import Actor, PDNActor, TNActor
from ..models.critic_vfl_new import FederatedQValueNetwork


class QValuePrivacy:
    """
    Differential Privacy for Q-values.
    
    Since Q-values are 1-dimensional, noise has much smaller impact
    compared to adding noise to high-dimensional embeddings.
    """
    
    def __init__(self, noise_std: float = 0.1, q_scale: float = 10.0):
        """
        Initialize Q-value privacy mechanism.
        
        Args:
            noise_std: Noise standard deviation (relative to q_scale)
            q_scale: Expected scale of Q-values (for normalization)
        """
        self.noise_std = noise_std
        self.q_scale = q_scale
    
    def add_noise(self, q_value: torch.Tensor, seed: Optional[int] = None) -> torch.Tensor:
        """
        Add Gaussian noise to Q-value.
        
        Args:
            q_value: Q-value tensor [batch, 1]
            seed: Optional seed for reproducible noise
            
        Returns:
            Noisy Q-value
        """
        if self.noise_std <= 0:
            return q_value
        
        if seed is not None:
            # Deterministic noise for variance reduction
            devices = []
            if q_value.is_cuda and q_value.device.index is not None:
                devices = [q_value.device.index]
            with torch.random.fork_rng(devices=devices, enabled=True):
                torch.manual_seed(int(seed))
                if q_value.is_cuda:
                    torch.cuda.manual_seed_all(int(seed))
                noise = torch.randn_like(q_value) * self.noise_std * self.q_scale
        else:
            noise = torch.randn_like(q_value) * self.noise_std * self.q_scale
        
        return q_value + noise
    
    def set_noise_std(self, noise_std: float) -> None:
        """Update noise standard deviation"""
        self.noise_std = noise_std


class FederatedQValueCoordinator:
    """
    Coordinator for VFL-SAC-New using Q-value fusion.
    
    Key differences from original FederatedCoordinator:
    1. Each agent computes local Q-values
    2. Noise is added to Q-values (1D) instead of embeddings (64D)
    3. Q-values are then fused using a mixer network
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 mixing_type: str = 'mlp',
                 mixer_hidden_dim: int = 64,
                 bilinear_rank: int = 4,
                 dp_noise_std: float = 0.1,
                 q_scale: float = 10.0,
                 use_dp: bool = True,
                 critic_noise_mode: str = "fresh",
                 critic_noise_seed: int = 0,
                 target_noise_mode: str = "fresh",
                 target_noise_seed: int = 0,
                 dp_adaptive: bool = False,
                 dp_rho_total: float = 2.0,
                 dp_delta: float = 1e-5,
                 dp_sensitivity: float = 1.0,
                 dp_q_clip: float = 10.0,
                 dp_z_min: float = 1.0,
                 dp_z_max: float = 50.0,
                 dp_cmv_beta: float = 0.01,
                 dp_alloc_clip: float = 4.0,
                 dp_budget_lr: float = 0.3,
                 dp_releases_per_episode: int = 192,
                 tau: float = 0.005,
                 device: str = 'cpu'):
        """
        Initialize Q-value fusion coordinator.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            hidden_dims: Hidden dimensions for local critics
            mixing_type: Type of Q-value mixing ('sum', 'weighted', 'mlp', 'bilinear')
            mixer_hidden_dim: Hidden dimension for mixer
            bilinear_rank: Bilinear interaction rank when mixing_type='bilinear'
            dp_noise_std: Differential privacy noise std (relative to q_scale)
            q_scale: Expected scale of Q-values
            use_dp: Whether to enable DP noise on local Q-values
            critic_noise_mode: "fresh" | "fixed_per_step" | "none"
            critic_noise_seed: Base seed for fixed noise
            target_noise_mode: "fresh" | "fixed_per_step" | "none"
            target_noise_seed: Base seed for target noise
            tau: Soft update coefficient
            device: Computation device
        """
        self.device = torch.device(device)
        self.tau = tau
        self.critic_noise_mode = critic_noise_mode
        self.critic_noise_seed = int(critic_noise_seed)
        self.target_noise_mode = target_noise_mode
        self.target_noise_seed = int(target_noise_seed)
        self.use_dp = use_dp
        
        # Dimensions
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        
        # Create Q-value network
        self.q_network = FederatedQValueNetwork(
            pdn_obs_dim, tn_obs_dim,
            pdn_action_dim, tn_action_dim,
            hidden_dims=hidden_dims,
            mixing_type=mixing_type,
            mixer_hidden_dim=mixer_hidden_dim,
            bilinear_rank=bilinear_rank
        ).to(self.device)
        
        # Target network
        self.target_q_network = copy.deepcopy(self.q_network)
        for param in self.target_q_network.parameters():
            param.requires_grad = False
        
        # Q-value privacy mechanisms (one for each agent)
        self.pdn_privacy = QValuePrivacy(noise_std=dp_noise_std, q_scale=q_scale)
        self.tn_privacy = QValuePrivacy(noise_std=dp_noise_std, q_scale=q_scale)

        # ---- privacy-budget constraint + KKT spatio-temporal allocation ----
        # Each gradient step releases the (clipped) 1-D local Q-values through the
        # Gaussian mechanism with multiplier z_t = sigma_t / Delta. The per-release
        # zCDP cost is rho_t = Delta^2 / (2 sigma_t^2) = 1 / (2 z_t^2). A fixed
        # per-episode budget rho_total is split across releases with rho_t ~ sqrt(CMV_t)
        # (KKT water-filling); an EMA baseline normalizes CMV and a per-episode integral
        # controller (budget_scale) drives the realized spend to rho_total.
        self.dp_adaptive = bool(dp_adaptive)
        self.dp_rho_total = float(dp_rho_total)
        self.dp_delta = float(dp_delta)
        self.dp_sensitivity = float(dp_sensitivity)
        self.dp_q_clip = float(dp_q_clip)
        self.dp_z_min = float(dp_z_min)
        self.dp_z_max = float(dp_z_max)
        self.dp_cmv_beta = float(dp_cmv_beta)
        self.dp_alloc_clip = float(dp_alloc_clip)
        self.dp_budget_lr = float(dp_budget_lr)
        self.dp_releases_per_episode = max(1, int(dp_releases_per_episode))
        # adaptive state
        self.cmv_ema: Optional[float] = None
        self.budget_scale: float = 1.0
        self._ep_rho_spent: float = 0.0
        self._ep_releases: int = 0
        self.last_episode_rho: float = 0.0
        self.last_episode_eps: float = float('inf')
        self.last_z: float = float(dp_noise_std)
        self.last_cmv: float = 0.0
        if self.use_dp:
            # sigma = z * Delta, where Delta = dp_sensitivity.  Fold sensitivity into
            # q_scale so noise_std carries the multiplier z for both adaptive and uniform.
            self.pdn_privacy.q_scale = self.dp_sensitivity
            self.tn_privacy.q_scale = self.dp_sensitivity
            if not self.dp_adaptive:
                # Uniform allocation: same total rho_total, spread evenly across releases.
                # rho_per = rho_total / N,  z = sqrt(1 / (2 rho_per)) = sqrt(N / (2 rho_total))
                z_uniform = float(np.sqrt(
                    self.dp_releases_per_episode / (2.0 * self.dp_rho_total)))
                z_uniform = float(np.clip(z_uniform, self.dp_z_min, self.dp_z_max))
                self.pdn_privacy.noise_std = z_uniform
                self.tn_privacy.noise_std = z_uniform
                self.last_z = z_uniform

        # Training state
        self.training_step = 0
    
    def compute_q_values(self,
                         pdn_obs: torch.Tensor,
                         tn_obs: torch.Tensor,
                         pdn_action: torch.Tensor,
                         tn_action: torch.Tensor,
                         add_noise: bool = True,
                         seed: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute global Q-values with optional noise on local Q-values.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            add_noise: Whether to add DP noise to local Q-values
            seed: Optional seed for reproducible noise
            
        Returns:
            q1, q2: Global twin Q-values
        """
        # Get local Q-values
        pdn_q1, pdn_q2, tn_q1, tn_q2 = self.q_network.get_local_q_values(
            pdn_obs, tn_obs, pdn_action, tn_action
        )
        
        # Add noise to local Q-values (only 1D each!)
        if add_noise and self.use_dp:
            pdn_q1 = self.pdn_privacy.add_noise(pdn_q1, seed=seed)
            pdn_q2 = self.pdn_privacy.add_noise(pdn_q2, seed=seed + 1 if seed else None)
            tn_q1 = self.tn_privacy.add_noise(tn_q1, seed=seed + 2 if seed else None)
            tn_q2 = self.tn_privacy.add_noise(tn_q2, seed=seed + 3 if seed else None)
        
        # Fuse Q-values
        q1, q2 = self.q_network(
            pdn_obs, tn_obs, pdn_action, tn_action,
            pdn_q1, pdn_q2, tn_q1, tn_q2
        )
        
        return q1, q2
    
    def compute_target_q(self,
                         pdn_obs: torch.Tensor,
                         tn_obs: torch.Tensor,
                         pdn_action: torch.Tensor,
                         tn_action: torch.Tensor) -> torch.Tensor:
        """
        Compute target Q-value using target network.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            
        Returns:
            min_q: Minimum global Q-value from target network
        """
        with torch.no_grad():
            # Get local Q-values from target network
            pdn_q1, pdn_q2, tn_q1, tn_q2 = self.target_q_network.get_local_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action
            )
            
            # Match the training-forward release: clip the local Q before noising so the
            # bootstrap target is computed on the same clipped+noised quantity the global
            # critic regresses on (consistency + correct DP sensitivity).
            if self.use_dp:
                c = self.dp_q_clip
                if c and c > 0:
                    pdn_q1 = torch.clamp(pdn_q1, -c, c)
                    pdn_q2 = torch.clamp(pdn_q2, -c, c)
                    tn_q1 = torch.clamp(tn_q1, -c, c)
                    tn_q2 = torch.clamp(tn_q2, -c, c)

            # Target noise control
            mode = (self.target_noise_mode or "fresh").lower()
            if mode == "none":
                pass
            elif mode == "fixed_per_step" and self.use_dp:
                seed = self.target_noise_seed + int(self.training_step)
                pdn_q1 = self.pdn_privacy.add_noise(pdn_q1, seed=seed)
                pdn_q2 = self.pdn_privacy.add_noise(pdn_q2, seed=seed + 1)
                tn_q1 = self.tn_privacy.add_noise(tn_q1, seed=seed + 2)
                tn_q2 = self.tn_privacy.add_noise(tn_q2, seed=seed + 3)
            elif self.use_dp:
                # fresh noise
                pdn_q1 = self.pdn_privacy.add_noise(pdn_q1)
                pdn_q2 = self.pdn_privacy.add_noise(pdn_q2)
                tn_q1 = self.tn_privacy.add_noise(tn_q1)
                tn_q2 = self.tn_privacy.add_noise(tn_q2)
            
            # Compute min Q
            min_q = self.target_q_network.min_q(
                pdn_obs, tn_obs, pdn_action, tn_action,
                pdn_q1, pdn_q2, tn_q1, tn_q2
            )
        
        return min_q
    
    def soft_update_target(self, tau: Optional[float] = None) -> None:
        """Soft update target network."""
        if tau is None:
            tau = self.tau
        
        for target_param, param in zip(
            self.target_q_network.parameters(),
            self.q_network.parameters()
        ):
            target_param.data.copy_(
                tau * param.data + (1 - tau) * target_param.data
            )
    
    def get_q_network_parameters(self) -> list:
        """Get all parameters from Q-value network for optimization"""
        return list(self.q_network.parameters())

    def set_mixer_trainable(self, trainable: bool) -> None:
        """Enable/disable gradient updates for mixer parameters."""
        for mixer in (self.q_network.mixer_q1, self.q_network.mixer_q2):
            for param in mixer.parameters():
                param.requires_grad = trainable

    # ---------------------------------------------- privacy budget (KKT) ----
    def allocate_privacy(self, cmv_value: float) -> float:
        """
        Set the per-release Gaussian-noise multiplier z_t for the current Q-release
        via KKT water-filling and account its zCDP cost.

        KKT: minimize Sum g_t^2 * Delta^2 / (2 rho_t)  s.t.  Sum rho_t <= rho_total,
        where g_t = CMV_t = |dQ_g/dq| is the global value's sensitivity to the release.
        This convex program has the closed-form water-filling solution
        rho_t proportional to CMV_t. We normalize CMV by its running EMA (so the average
        allocation is rho_total / releases_per_episode) and scale by a per-episode
        integral controller (budget_scale) that drives the realized spend onto rho_total.

        Returns the chosen multiplier z_t. No-op (returns last z) unless DP+adaptive.
        """
        if not (self.use_dp and self.dp_adaptive):
            return self.last_z
        cmv = max(float(cmv_value), 1e-8)
        s = cmv
        if self.cmv_ema is None:
            self.cmv_ema = s
        else:
            self.cmv_ema = ((1.0 - self.dp_cmv_beta) * self.cmv_ema
                            + self.dp_cmv_beta * s)
        alloc = s / max(self.cmv_ema, 1e-8)
        alloc = float(np.clip(alloc, 1.0 / self.dp_alloc_clip, self.dp_alloc_clip))
        rho_avg = self.dp_rho_total / self.dp_releases_per_episode
        rho_t = max(rho_avg * alloc * self.budget_scale, 1e-9)
        # rho = 1/(2 z^2) => z = sqrt(1/(2 rho))
        z = float(np.sqrt(1.0 / (2.0 * rho_t)))
        z = float(np.clip(z, self.dp_z_min, self.dp_z_max))
        rho_real = 1.0 / (2.0 * z * z)
        self._ep_rho_spent += rho_real
        self._ep_releases += 1
        self.last_z = z
        self.last_cmv = cmv
        # sigma = z * Delta, with q_scale already set to Delta in adaptive mode
        self.pdn_privacy.noise_std = z
        self.tn_privacy.noise_std = z
        return z

    def begin_episode(self) -> None:
        """Reset the per-episode privacy accumulators."""
        self._ep_rho_spent = 0.0
        self._ep_releases = 0

    def zcdp_to_eps(self, rho: float) -> float:
        """Convert a zCDP budget rho to an (eps, delta)-DP epsilon."""
        if rho <= 0:
            return 0.0
        return float(rho + 2.0 * np.sqrt(rho * np.log(1.0 / self.dp_delta)))

    def end_episode(self) -> dict:
        """Close the episode: report realized (rho, eps) and update the controller."""
        if not self.use_dp:
            return {'episode_rho': 0.0, 'episode_eps': 0.0,
                    'budget_scale': self.budget_scale}

        if self.dp_adaptive:
            if self._ep_releases == 0:
                return {'episode_rho': 0.0, 'episode_eps': 0.0,
                        'budget_scale': self.budget_scale}
            rho = self._ep_rho_spent
            self.last_episode_rho = rho
            self.last_episode_eps = self.zcdp_to_eps(rho)
            # integral controller: realized rho -> rho_total
            err = self.dp_rho_total / max(rho, 1e-9)
            self.budget_scale = float(np.clip(
                self.budget_scale * (err ** self.dp_budget_lr), 0.02, 50.0))
        else:
            # Uniform: analytical budget = N / (2 z^2), equals rho_total by construction.
            z = self.last_z
            rho = self.dp_releases_per_episode / (2.0 * z * z)
            self.last_episode_rho = rho
            self.last_episode_eps = self.zcdp_to_eps(rho)

        return {'episode_rho': self.last_episode_rho,
                'episode_eps': self.last_episode_eps,
                'budget_scale': self.budget_scale}
    
    def save_state(self, path: str) -> None:
        """Save coordinator state"""
        state = {
            'q_network': self.q_network.state_dict(),
            'target_q_network': self.target_q_network.state_dict(),
            'training_step': self.training_step
        }
        torch.save(state, path)
    
    def load_state(self, path: str) -> None:
        """Load coordinator state"""
        state = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(state['q_network'])
        self.target_q_network.load_state_dict(state['target_q_network'])
        self.training_step = state['training_step']


class FederatedQValueTrainingManager:
    """
    Training manager for VFL-SAC-New.
    
    Similar to original FederatedTrainingManager but uses Q-value fusion.
    """
    
    def __init__(self,
                 coordinator: FederatedQValueCoordinator,
                 pdn_actor: Actor,
                 tn_actor: Actor,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 alpha_lr: float = 3e-4,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 target_entropy: Optional[float] = None,
                 auto_alpha: bool = True,
                 use_gradient_clipping: bool = True,
                 max_grad_norm: float = 10.0,
                 policy_delay: int = 2,
                 device: str = 'cpu'):
        """Initialize training manager."""
        self.device = torch.device(device)
        self.coordinator = coordinator
        self.pdn_actor = pdn_actor.to(self.device)
        self.tn_actor = tn_actor.to(self.device)
        
        # Hyperparameters
        self.gamma = gamma
        self.tau = tau
        joint_action_dim = pdn_actor.action_dim + tn_actor.action_dim
        if target_entropy is None:
            self.target_entropy = -joint_action_dim
        else:
            self.target_entropy = target_entropy
        self.auto_alpha = auto_alpha
        
        # TD3-style delayed policy update
        self.policy_delay = policy_delay
        self.update_counter = 0
        
        # Gradient clipping
        self.use_gradient_clipping = use_gradient_clipping
        self.max_grad_norm = max_grad_norm
        
        # Temperature parameter
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        
        # Optimizers
        self.pdn_actor_optimizer = torch.optim.Adam(
            self.pdn_actor.parameters(), lr=actor_lr
        )
        self.tn_actor_optimizer = torch.optim.Adam(
            self.tn_actor.parameters(), lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.coordinator.get_q_network_parameters(), lr=critic_lr
        )
        
        if self.auto_alpha:
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
    
    @property
    def alpha(self) -> torch.Tensor:
        """Current temperature parameter"""
        return self.log_alpha.exp()
    
    def _release_local_q(self, q: torch.Tensor, privacy: 'QValuePrivacy',
                         seed: Optional[int]) -> torch.Tensor:
        """
        Privatized cross-operator release of a 1-D local Q-value: clip to bound the
        sensitivity, detach (so the global/mixer loss does not flow back into the local
        critic), then pass through the Gaussian mechanism. This is the only quantity
        each operator reveals to the coordinator.
        """
        q = q.detach()
        # Clipping + noise are the DP release mechanism: only apply them when DP is on.
        # With DP off, the mixer must see the true (detached) local Q so that the global
        # critic, the bootstrap target, and the actor all query the mixer on the SAME
        # input distribution. Clipping here (but not in the target/actor paths) trained
        # the mixer on [-c, c] while it was evaluated far outside that range, causing the
        # MLP to extrapolate and the critic to diverge.
        if self.coordinator.use_dp:
            c = self.coordinator.dp_q_clip
            if c and c > 0:
                q = torch.clamp(q, -c, c)
            q = privacy.add_noise(q, seed=seed)
        return q

    def update_critic(self,
                      pdn_obs: torch.Tensor,
                      tn_obs: torch.Tensor,
                      pdn_action: torch.Tensor,
                      tn_action: torch.Tensor,
                      reward: torch.Tensor,
                      next_pdn_obs: torch.Tensor,
                      next_tn_obs: torch.Tensor,
                      done: torch.Tensor,
                      update_mixer: bool = True,
                      r_pdn: Optional[torch.Tensor] = None,
                      r_tn: Optional[torch.Tensor] = None) -> dict:
        """
        Update critic networks (paper-aligned).

          * Each LOCAL critic is regressed on its OWN operator reward (r_pdn / r_tn)
            with its own entropy term.
          * The GLOBAL critic (bilinear mixer) is regressed on social welfare (reward),
            consuming the privatized, detached local Q-releases, so it learns only the
            coordination correction.
          * The per-release privacy budget is allocated by KKT (allocate_privacy).

        Falls back to the legacy shared-reward objective when r_pdn / r_tn are absent.
        """
        coord = self.coordinator
        local_mode = (r_pdn is not None and r_tn is not None)

        # ---- KKT spatio-temporal privacy-budget allocation for this release ----
        if coord.use_dp and coord.dp_adaptive:
            cmv = coord.q_network.coordination_marginal_value(
                pdn_obs, tn_obs, pdn_action, tn_action)
            coord.allocate_privacy(float(cmv))

        with torch.no_grad():
            next_pdn_action, next_pdn_log_prob, _ = self.pdn_actor.sample(next_pdn_obs)
            next_tn_action, next_tn_log_prob, _ = self.tn_actor.sample(next_tn_obs)

            # global (social-welfare) target through the mixed target Q
            next_q_global = coord.compute_target_q(
                next_pdn_obs, next_tn_obs, next_pdn_action, next_tn_action)
            total_log_prob = next_pdn_log_prob + next_tn_log_prob
            target_q_global = reward + (1 - done) * self.gamma * (
                next_q_global - self.alpha * total_log_prob.unsqueeze(-1))

            if local_mode:
                t_pdn_q1, t_pdn_q2, t_tn_q1, t_tn_q2 = \
                    coord.target_q_network.get_local_q_values(
                        next_pdn_obs, next_tn_obs, next_pdn_action, next_tn_action)
                next_q_pdn = torch.min(t_pdn_q1, t_pdn_q2)
                next_q_tn = torch.min(t_tn_q1, t_tn_q2)
                target_pdn = r_pdn + (1 - done) * self.gamma * (
                    next_q_pdn - self.alpha * next_pdn_log_prob.unsqueeze(-1))
                target_tn = r_tn + (1 - done) * self.gamma * (
                    next_q_tn - self.alpha * next_tn_log_prob.unsqueeze(-1))

        coord.set_mixer_trainable(update_mixer)
        self.critic_optimizer.zero_grad()

        mode = (coord.critic_noise_mode or "fresh").lower()
        if coord.use_dp and mode == "fixed_per_step":
            base_seed = coord.critic_noise_seed + int(coord.training_step)
            s0, s1, s2, s3 = base_seed, base_seed + 1, base_seed + 2, base_seed + 3
        else:
            s0 = s1 = s2 = s3 = None

        if local_mode:
            (pdn_q1, pdn_q2, tn_q1, tn_q2,
             pdn_h1, pdn_h2, tn_h1, tn_h2) = coord.q_network.get_local_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action, return_hidden=True)

            rel_pdn_q1 = self._release_local_q(pdn_q1, coord.pdn_privacy, s0)
            rel_pdn_q2 = self._release_local_q(pdn_q2, coord.pdn_privacy, s1)
            rel_tn_q1 = self._release_local_q(tn_q1, coord.tn_privacy, s2)
            rel_tn_q2 = self._release_local_q(tn_q2, coord.tn_privacy, s3)

            q1 = coord.q_network.mixer_q1(
                torch.cat([rel_pdn_q1, rel_tn_q1], dim=-1),
                pdn_hidden=pdn_h1.detach(), tn_hidden=tn_h1.detach())
            q2 = coord.q_network.mixer_q2(
                torch.cat([rel_pdn_q2, rel_tn_q2], dim=-1),
                pdn_hidden=pdn_h2.detach(), tn_hidden=tn_h2.detach())

            global_loss = ((q1 - target_q_global) ** 2
                           + (q2 - target_q_global) ** 2).mean()
            local_loss = (((pdn_q1 - target_pdn) ** 2 + (pdn_q2 - target_pdn) ** 2).mean()
                          + ((tn_q1 - target_tn) ** 2 + (tn_q2 - target_tn) ** 2).mean())
            critic_loss = global_loss + local_loss
        else:
            if not coord.use_dp:
                q1, q2 = coord.compute_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action, add_noise=False)
            elif mode == "fixed_per_step":
                q1, q2 = coord.compute_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action, add_noise=True, seed=s0)
            else:
                q1, q2 = coord.compute_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action, add_noise=True)
            critic_loss = ((q1 - target_q_global) ** 2
                           + (q2 - target_q_global) ** 2).mean()

        critic_loss.backward()

        if self.use_gradient_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                coord.q_network.parameters(), max_norm=self.max_grad_norm)
        else:
            critic_grad_norm = 0.0

        self.critic_optimizer.step()
        coord.set_mixer_trainable(True)

        with torch.no_grad():
            td_residual = 0.5 * (
                (q1 - target_q_global).abs().mean()
                + (q2 - target_q_global).abs().mean()
            ).item()
            # Local Q scalars for redundancy diagnostics (no grad side effects).
            lp1, lp2, lt1, lt2 = coord.q_network.get_local_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action)
            local_q_pdn = torch.min(lp1, lp2)
            local_q_tn = torch.min(lt1, lt2)

        return {
            'critic_loss': critic_loss.item(),
            'q1_mean': q1.mean().item(),
            'q2_mean': q2.mean().item(),
            'critic_grad_norm': critic_grad_norm if isinstance(critic_grad_norm, float) else critic_grad_norm.item(),
            'dp_z': coord.last_z,
            'dp_cmv': coord.last_cmv,
            'td_residual': td_residual,
            'target_q_mean': target_q_global.mean().item(),
            'local_q_pdn_mean': local_q_pdn.mean().item(),
            'local_q_tn_mean': local_q_tn.mean().item(),
            'local_q_corr': float(torch.corrcoef(
                torch.stack([local_q_pdn.reshape(-1), local_q_tn.reshape(-1)])
            )[0, 1].item()) if local_q_pdn.numel() > 1 else float('nan'),
        }
    
    def update_actors(self,
                      pdn_obs: torch.Tensor,
                      tn_obs: torch.Tensor) -> dict:
        """Update both actor networks."""
        # Sample actions
        pdn_action, pdn_log_prob, _ = self.pdn_actor.sample(pdn_obs)
        tn_action, tn_log_prob, _ = self.tn_actor.sample(tn_obs)
        
        # Compute Q-value for actor update (no noise)
        q1, q2 = self.coordinator.compute_q_values(
            pdn_obs, tn_obs, pdn_action, tn_action,
            add_noise=False
        )
        min_q = torch.min(q1, q2)
        
        # Actor losses
        total_log_prob = pdn_log_prob + tn_log_prob
        actor_loss = (self.alpha * total_log_prob - min_q.squeeze(-1)).mean()
        
        # Update actors
        self.pdn_actor_optimizer.zero_grad()
        self.tn_actor_optimizer.zero_grad()
        actor_loss.backward()
        
        if self.use_gradient_clipping:
            pdn_actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.pdn_actor.parameters(),
                max_norm=self.max_grad_norm
            )
            tn_actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.tn_actor.parameters(),
                max_norm=self.max_grad_norm
            )
        else:
            pdn_actor_grad_norm = 0.0
            tn_actor_grad_norm = 0.0
        
        self.pdn_actor_optimizer.step()
        self.tn_actor_optimizer.step()
        
        return {
            'actor_loss': actor_loss.item(),
            'pdn_log_prob': pdn_log_prob.mean().item(),
            'tn_log_prob': tn_log_prob.mean().item(),
            'pdn_actor_grad_norm': pdn_actor_grad_norm if isinstance(pdn_actor_grad_norm, float) else pdn_actor_grad_norm.item(),
            'tn_actor_grad_norm': tn_actor_grad_norm if isinstance(tn_actor_grad_norm, float) else tn_actor_grad_norm.item()
        }
    
    def update_temperature(self,
                           pdn_obs: torch.Tensor,
                           tn_obs: torch.Tensor) -> dict:
        """Update temperature parameter."""
        if not self.auto_alpha:
            return {'alpha': self.alpha.item()}
        
        with torch.no_grad():
            _, pdn_log_prob, _ = self.pdn_actor.sample(pdn_obs)
            _, tn_log_prob, _ = self.tn_actor.sample(tn_obs)
            total_log_prob = pdn_log_prob + tn_log_prob
        
        # Temperature loss
        alpha_loss = -(self.log_alpha * (total_log_prob + self.target_entropy).detach()).mean()
        
        # Update
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        # Clamp alpha
        with torch.no_grad():
            self.log_alpha.data = torch.clamp(self.log_alpha.data, min=np.log(0.01), max=np.log(10.0))
        
        return {
            'alpha': self.alpha.item(),
            'alpha_loss': alpha_loss.item()
        }
    
    def update(self,
               pdn_obs: torch.Tensor,
               tn_obs: torch.Tensor,
               pdn_action: torch.Tensor,
               tn_action: torch.Tensor,
               reward: torch.Tensor,
               next_pdn_obs: torch.Tensor,
               next_tn_obs: torch.Tensor,
              done: torch.Tensor,
              allow_sync: bool = True,
              r_pdn: Optional[torch.Tensor] = None,
              r_tn: Optional[torch.Tensor] = None) -> dict:
        """Complete update step with TD3-style delayed policy update."""
        info = {}
        self.update_counter += 1
        self.coordinator.training_step += 1
        
        # Always update critic
        critic_info = self.update_critic(
            pdn_obs, tn_obs, pdn_action, tn_action,
            reward, next_pdn_obs, next_tn_obs, done,
            update_mixer=allow_sync,
            r_pdn=r_pdn, r_tn=r_tn
        )
        info.update(critic_info)
        
        # Delayed policy update
        if self.update_counter % self.policy_delay == 0:
            actor_info = self.update_actors(pdn_obs, tn_obs)
            info.update(actor_info)
            
            alpha_info = self.update_temperature(pdn_obs, tn_obs)
            info.update(alpha_info)
            
            self.coordinator.soft_update_target(self.tau)
        else:
            info['actor_loss'] = 0.0
            info['pdn_log_prob'] = 0.0
            info['tn_log_prob'] = 0.0
            info['alpha'] = self.alpha.item()
            info['alpha_loss'] = 0.0
        
        return info
    
    def save_state(self, path: str) -> None:
        """Save training state"""
        state = {
            'pdn_actor': self.pdn_actor.state_dict(),
            'tn_actor': self.tn_actor.state_dict(),
            'log_alpha': self.log_alpha.data,
            'pdn_actor_optimizer': self.pdn_actor_optimizer.state_dict(),
            'tn_actor_optimizer': self.tn_actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }
        if self.auto_alpha:
            state['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        torch.save(state, path)
    
    def load_state(self, path: str) -> None:
        """Load training state"""
        state = torch.load(path, map_location=self.device)
        self.pdn_actor.load_state_dict(state['pdn_actor'])
        self.tn_actor.load_state_dict(state['tn_actor'])
        self.log_alpha.data = state['log_alpha']
        self.pdn_actor_optimizer.load_state_dict(state['pdn_actor_optimizer'])
        self.tn_actor_optimizer.load_state_dict(state['tn_actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        if self.auto_alpha and 'alpha_optimizer' in state:
            self.alpha_optimizer.load_state_dict(state['alpha_optimizer'])
