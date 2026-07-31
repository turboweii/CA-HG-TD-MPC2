"""
Privacy-compliant Embedding VFL coordinator.

Only releases L2-clipped embeddings (no raw cross-domain obs/actions) to the
fusion critic. DP uses whole-vector L2 sensitivity + fixed per-episode zCDP budget.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..models.actor import PDNActor, TNActor
from ..models.embedding import PrivateFederatedValueNetwork
from ..utils.privacy_accountant import ZCDPAccountant
from .privacy import DifferentialPrivacy


class FederatedEmbeddingCoordinator:
    """Coordinator for private embedding fusion VFL-SAC."""

    def __init__(
        self,
        pdn_obs_dim: int,
        tn_obs_dim: int,
        pdn_action_dim: int,
        tn_action_dim: int,
        embedding_dim: int = 64,
        embedding_hidden_dims: Tuple[int, ...] = (128, 128),
        fusion_hidden_dims: Tuple[int, ...] = (256, 256),
        use_dp: bool = False,
        dp_rho_total: float = 20.0,
        dp_delta: float = 1e-5,
        dp_clip_norm: float = 1.0,
        dp_releases_per_episode: int = 192,
        critic_noise_mode: str = "fixed_per_step",
        critic_noise_seed: int = 100,
        target_noise_mode: str = "fixed_per_step",
        target_noise_seed: int = 100,
        tau: float = 0.005,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.tau = tau
        self.embedding_dim = embedding_dim
        self.use_dp = bool(use_dp)
        self.dp_rho_total = float(dp_rho_total)
        self.dp_delta = float(dp_delta)
        self.dp_clip_norm = float(dp_clip_norm)
        self.dp_releases_per_episode = max(1, int(dp_releases_per_episode))
        self.critic_noise_mode = critic_noise_mode
        self.critic_noise_seed = int(critic_noise_seed)
        self.target_noise_mode = target_noise_mode
        self.target_noise_seed = int(target_noise_seed)
        self.training_step = 0

        # Whole-vector L2 sensitivity = clip_norm.
        # Uniform zCDP: rho_per = rho_total / releases_per_episode
        # sigma = Delta / sqrt(2 * rho_per)
        rho_per = self.dp_rho_total / self.dp_releases_per_episode
        if self.use_dp:
            sigma = ZCDPAccountant.sigma_for_rho(rho_per, self.dp_clip_norm)
        else:
            sigma = 0.0
        self.dp_noise_std = float(sigma)
        self.last_z = (
            self.dp_noise_std / max(self.dp_clip_norm, 1e-12) if self.use_dp else 0.0
        )
        self.last_episode_rho = 0.0
        self.last_episode_eps = 0.0
        self._ep_rho_spent = 0.0
        self._ep_releases = 0
        self.accountant = ZCDPAccountant(delta=self.dp_delta)

        self.value_network = PrivateFederatedValueNetwork(
            pdn_obs_dim,
            tn_obs_dim,
            pdn_action_dim,
            tn_action_dim,
            embedding_dim=embedding_dim,
            embedding_hidden_dims=embedding_hidden_dims,
            fusion_hidden_dims=fusion_hidden_dims,
            normalize_embedding=True,
        ).to(self.device)
        self.target_value_network = copy.deepcopy(self.value_network)
        for p in self.target_value_network.parameters():
            p.requires_grad = False

        clip = self.dp_clip_norm if self.use_dp else None
        self.pdn_privacy = DifferentialPrivacy(
            noise_std=self.dp_noise_std, clip_norm=clip
        )
        self.tn_privacy = DifferentialPrivacy(
            noise_std=self.dp_noise_std, clip_norm=clip
        )

    def communication_dim(self) -> int:
        """Floats released per twin-Q forward (both agents, once)."""
        return 2 * self.embedding_dim

    def _release_embedding(
        self,
        emb: torch.Tensor,
        privacy: DifferentialPrivacy,
        seed: Optional[int],
        account: bool = True,
    ) -> torch.Tensor:
        if not self.use_dp:
            return emb
        released = privacy.encrypt(emb, seed=seed)
        if account:
            rho = self.accountant.spend(self.dp_noise_std, self.dp_clip_norm)
            self._ep_rho_spent += rho
            self._ep_releases += 1
        return released

    def end_episode_privacy(self) -> Dict[str, float]:
        stats = {
            "episode_rho": float(self._ep_rho_spent),
            "episode_eps": float(
                self.accountant.epsilon() if self._ep_releases > 0 else 0.0
            ),
            "budget_scale": 1.0,
        }
        self.last_episode_rho = stats["episode_rho"]
        self.last_episode_eps = stats["episode_eps"]
        self._ep_rho_spent = 0.0
        self._ep_releases = 0
        self.accountant.reset()
        return stats

    def get_embeddings(
        self,
        pdn_obs: torch.Tensor,
        tn_obs: torch.Tensor,
        pdn_action: torch.Tensor,
        tn_action: torch.Tensor,
        add_noise: bool = True,
        seed: Optional[int] = None,
        account: bool = True,
        network: Optional[PrivateFederatedValueNetwork] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        net = network or self.value_network
        pdn_emb, tn_emb = net.get_embeddings(pdn_obs, tn_obs, pdn_action, tn_action)
        if add_noise and self.use_dp:
            s0 = seed
            s1 = None if seed is None else seed + 1
            pdn_emb = self._release_embedding(pdn_emb, self.pdn_privacy, s0, account)
            tn_emb = self._release_embedding(tn_emb, self.tn_privacy, s1, account)
        return pdn_emb, tn_emb

    def compute_q_values(
        self,
        pdn_obs: torch.Tensor,
        tn_obs: torch.Tensor,
        pdn_action: torch.Tensor,
        tn_action: torch.Tensor,
        add_noise: bool = True,
        seed: Optional[int] = None,
        account: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pdn_emb, tn_emb = self.get_embeddings(
            pdn_obs,
            tn_obs,
            pdn_action,
            tn_action,
            add_noise=add_noise,
            seed=seed,
            account=account,
        )
        return self.value_network(
            pdn_obs, tn_obs, pdn_action, tn_action, pdn_emb, tn_emb
        )

    def compute_target_q(
        self,
        pdn_obs: torch.Tensor,
        tn_obs: torch.Tensor,
        pdn_action: torch.Tensor,
        tn_action: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            mode = (self.target_noise_mode or "fresh").lower()
            seed = None
            add_noise = self.use_dp and mode != "none"
            if add_noise and mode == "fixed_per_step":
                seed = self.target_noise_seed + int(self.training_step)
            pdn_emb, tn_emb = self.get_embeddings(
                pdn_obs,
                tn_obs,
                pdn_action,
                tn_action,
                add_noise=add_noise,
                seed=seed,
                account=False,
                network=self.target_value_network,
            )
            return self.target_value_network.min_q(
                pdn_obs, tn_obs, pdn_action, tn_action, pdn_emb, tn_emb
            )

    def soft_update_target(self, tau: Optional[float] = None) -> None:
        tau = self.tau if tau is None else tau
        for tp, p in zip(
            self.target_value_network.parameters(), self.value_network.parameters()
        ):
            tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)


class FederatedEmbeddingTrainingManager:
    """SAC updates for private embedding VFL."""

    def __init__(
        self,
        coordinator: FederatedEmbeddingCoordinator,
        pdn_actor: PDNActor,
        tn_actor: TNActor,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: Optional[float] = None,
        auto_alpha: bool = True,
        use_gradient_clipping: bool = True,
        max_grad_norm: float = 1.0,
        policy_delay: int = 2,
        device: str = "cpu",
    ):
        self.coordinator = coordinator
        self.pdn_actor = pdn_actor
        self.tn_actor = tn_actor
        self.gamma = gamma
        self.tau = tau
        self.auto_alpha = auto_alpha
        self.use_gradient_clipping = use_gradient_clipping
        self.max_grad_norm = max_grad_norm
        self.policy_delay = max(1, int(policy_delay))
        self.device = torch.device(device)
        self.update_counter = 0

        self.pdn_actor_optimizer = torch.optim.Adam(
            self.pdn_actor.parameters(), lr=actor_lr
        )
        self.tn_actor_optimizer = torch.optim.Adam(
            self.tn_actor.parameters(), lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.coordinator.value_network.parameters(), lr=critic_lr
        )

        n_act = pdn_actor.action_dim + tn_actor.action_dim
        if target_entropy is None:
            target_entropy = -float(n_act)
        self.target_entropy = float(target_entropy)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def update_critic(
        self,
        pdn_obs,
        tn_obs,
        pdn_action,
        tn_action,
        reward,
        next_pdn_obs,
        next_tn_obs,
        done,
    ) -> dict:
        with torch.no_grad():
            next_pdn_action, next_pdn_log_prob, _ = self.pdn_actor.sample(next_pdn_obs)
            next_tn_action, next_tn_log_prob, _ = self.tn_actor.sample(next_tn_obs)
            next_q = self.coordinator.compute_target_q(
                next_pdn_obs, next_tn_obs, next_pdn_action, next_tn_action
            )
            total_lp = next_pdn_log_prob + next_tn_log_prob
            target_q = reward + (1 - done) * self.gamma * (
                next_q - self.alpha * total_lp.unsqueeze(-1)
            )

        self.critic_optimizer.zero_grad()
        mode = (self.coordinator.critic_noise_mode or "fresh").lower()
        seed = None
        add_noise = self.coordinator.use_dp and mode != "none"
        if add_noise and mode == "fixed_per_step":
            seed = self.coordinator.critic_noise_seed + int(
                self.coordinator.training_step
            )
        q1, q2 = self.coordinator.compute_q_values(
            pdn_obs,
            tn_obs,
            pdn_action,
            tn_action,
            add_noise=add_noise,
            seed=seed,
            account=True,
        )
        critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
        critic_loss.backward()
        if self.use_gradient_clipping:
            gnorm = torch.nn.utils.clip_grad_norm_(
                self.coordinator.value_network.parameters(), self.max_grad_norm
            )
        else:
            gnorm = 0.0
        self.critic_optimizer.step()

        with torch.no_grad():
            td_residual = 0.5 * (
                (q1 - target_q).abs().mean() + (q2 - target_q).abs().mean()
            ).item()

        return {
            "critic_loss": critic_loss.item(),
            "q1_mean": q1.mean().item(),
            "q2_mean": q2.mean().item(),
            "critic_grad_norm": float(gnorm) if not isinstance(gnorm, float) else gnorm,
            "td_residual": td_residual,
            "target_q_mean": target_q.mean().item(),
            "dp_z": self.coordinator.last_z,
        }

    def update_actors(self, pdn_obs, tn_obs) -> dict:
        pdn_action, pdn_log_prob, _ = self.pdn_actor.sample(pdn_obs)
        tn_action, tn_log_prob, _ = self.tn_actor.sample(tn_obs)
        q1, q2 = self.coordinator.compute_q_values(
            pdn_obs,
            tn_obs,
            pdn_action,
            tn_action,
            add_noise=False,
            account=False,
        )
        min_q = torch.min(q1, q2)
        actor_loss = (
            self.alpha * (pdn_log_prob + tn_log_prob) - min_q.squeeze(-1)
        ).mean()
        self.pdn_actor_optimizer.zero_grad()
        self.tn_actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.use_gradient_clipping:
            pdn_g = torch.nn.utils.clip_grad_norm_(
                self.pdn_actor.parameters(), self.max_grad_norm
            )
            tn_g = torch.nn.utils.clip_grad_norm_(
                self.tn_actor.parameters(), self.max_grad_norm
            )
        else:
            pdn_g = tn_g = 0.0
        self.pdn_actor_optimizer.step()
        self.tn_actor_optimizer.step()
        return {
            "actor_loss": actor_loss.item(),
            "pdn_log_prob": pdn_log_prob.mean().item(),
            "tn_log_prob": tn_log_prob.mean().item(),
            "pdn_actor_grad_norm": float(pdn_g),
            "tn_actor_grad_norm": float(tn_g),
        }

    def update_temperature(self, pdn_obs, tn_obs) -> dict:
        if not self.auto_alpha:
            return {"alpha": self.alpha.item()}
        with torch.no_grad():
            _, pdn_lp, _ = self.pdn_actor.sample(pdn_obs)
            _, tn_lp, _ = self.tn_actor.sample(tn_obs)
            total_lp = pdn_lp + tn_lp
        alpha_loss = -(
            self.log_alpha * (total_lp + self.target_entropy).detach()
        ).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            self.log_alpha.data.clamp_(min=math.log(0.01), max=math.log(10.0))
        return {"alpha": self.alpha.item(), "alpha_loss": alpha_loss.item()}

    def update(
        self,
        pdn_obs,
        tn_obs,
        pdn_action,
        tn_action,
        reward,
        next_pdn_obs,
        next_tn_obs,
        done,
        allow_sync: bool = True,
        r_pdn=None,
        r_tn=None,
    ) -> dict:
        del allow_sync, r_pdn, r_tn  # API parity with Q-VFL manager
        info = {}
        self.update_counter += 1
        self.coordinator.training_step += 1
        critic_info = self.update_critic(
            pdn_obs,
            tn_obs,
            pdn_action,
            tn_action,
            reward,
            next_pdn_obs,
            next_tn_obs,
            done,
        )
        info.update(critic_info)
        if self.update_counter % self.policy_delay == 0:
            info.update(self.update_actors(pdn_obs, tn_obs))
            info.update(self.update_temperature(pdn_obs, tn_obs))
            self.coordinator.soft_update_target(self.tau)
        else:
            info["actor_loss"] = 0.0
            info["alpha"] = self.alpha.item()
        return info
