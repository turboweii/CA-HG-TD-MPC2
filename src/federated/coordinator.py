"""
Federated Coordinator for VFL-SAC
Manages communication and training coordination between PDN and TN agents.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import copy

from .privacy import DifferentialPrivacy
from ..models.actor import Actor, PDNActor, TNActor
from ..models.embedding import EmbeddingNetwork, FederatedValueNetwork


@dataclass
class AgentState:
    """State of an agent in the federation"""
    name: str
    observation: torch.Tensor
    action: torch.Tensor
    embedding: torch.Tensor
    noisy_embedding: torch.Tensor


class EMABuffer:
    """
    Exponential Moving Average Buffer for embedding stabilization.
    
    z̃^{k+1} = (1-ρ)z̃^k + ρz^k
    """
    
    def __init__(self, embedding_dim: int, rho: float = 0.02):
        """
        Initialize EMA buffer.
        
        Args:
            embedding_dim: Dimension of embedding
            rho: EMA coefficient (0.01 ~ 0.05)
        """
        self.embedding_dim = embedding_dim
        self.rho = rho
        self.ema_embedding: Optional[torch.Tensor] = None
    
    def update(self, embedding: torch.Tensor) -> torch.Tensor:
        """
        Update EMA and return smoothed embedding.
        
        Args:
            embedding: Current embedding
            
        Returns:
            EMA-smoothed embedding
        """
        if self.ema_embedding is None:
            self.ema_embedding = embedding.clone().detach()
        else:
            self.ema_embedding = (1 - self.rho) * self.ema_embedding + self.rho * embedding.detach()
        
        return self.ema_embedding.clone()
    
    def get(self) -> Optional[torch.Tensor]:
        """Get current EMA embedding"""
        return self.ema_embedding
    
    def reset(self) -> None:
        """Reset EMA buffer"""
        self.ema_embedding = None


class FederatedCoordinator:
    """
    Coordinator for Vertical Federated Learning with SAC.
    
    Manages:
    - Embedding exchange between agents
    - Differential privacy protection
    - EMA stabilization
    - Critic network updates
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 embedding_dim: int = 64,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 dp_noise_std: float = 1.0,
                 dp_use_clip: bool = False,
                 dp_clip_norm: Optional[float] = None,
                 critic_noise_mode: str = "fresh",
                 critic_noise_seed: int = 0,
                 target_noise_mode: str = "fresh",
                 target_noise_seed: int = 0,
                 ema_rho: float = 0.02,
                 use_ema: bool = True,
                 use_stop_gradient: bool = False,
                 device: str = 'cpu'):
        """
        Initialize federated coordinator.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            embedding_dim: Embedding dimension
            hidden_dims: Hidden layer dimensions for fusion network
            dp_noise_std: Differential privacy noise standard deviation
            ema_rho: EMA coefficient for stability
            use_ema: Whether to use EMA stabilization
            use_stop_gradient: Whether to use stop_gradient for privacy protection
            device: Device for computation
        """
        self.device = torch.device(device)
        self.use_stop_gradient = use_stop_gradient
        self.use_ema = use_ema
        self.critic_noise_mode = critic_noise_mode
        self.critic_noise_seed = int(critic_noise_seed)
        self.target_noise_mode = target_noise_mode
        self.target_noise_seed = int(target_noise_seed)
        
        # Dimensions
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        self.embedding_dim = embedding_dim
        
        # Create federated value network (includes embeddings and fusion)
        self.value_network = FederatedValueNetwork(
            pdn_obs_dim, tn_obs_dim,
            pdn_action_dim, tn_action_dim,
            embedding_dim, hidden_dims
        ).to(self.device)
        
        # Target network
        self.target_value_network = copy.deepcopy(self.value_network)
        for param in self.target_value_network.parameters():
            param.requires_grad = False
        
        # Differential privacy mechanisms
        clip_norm = dp_clip_norm if dp_use_clip else None
        self.pdn_privacy = DifferentialPrivacy(noise_std=dp_noise_std, clip_norm=clip_norm)
        self.tn_privacy = DifferentialPrivacy(noise_std=dp_noise_std, clip_norm=clip_norm)
        
        # EMA buffers for stability
        self.pdn_ema = EMABuffer(embedding_dim, rho=ema_rho)
        self.tn_ema = EMABuffer(embedding_dim, rho=ema_rho)
        
        # Training state
        self.training_step = 0
    
    def get_embeddings(self,
                       pdn_obs: torch.Tensor,
                       tn_obs: torch.Tensor,
                       pdn_action: torch.Tensor,
                       tn_action: torch.Tensor,
                       add_noise: bool = True,
                       seed: Optional[int] = None,
                       use_ema: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get embeddings from both agents with privacy protection.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            add_noise: Whether to add differential privacy noise
            use_ema: Whether to apply EMA smoothing
            
        Returns:
            pdn_emb: PDN embedding (noisy if add_noise)
            tn_emb: TN embedding (noisy if add_noise)
        """
        # Get raw embeddings
        pdn_emb, tn_emb = self.value_network.get_embeddings(
            pdn_obs, tn_obs, pdn_action, tn_action
        )
        
        # Apply differential privacy
        if add_noise:
            pdn_emb_noisy = self.pdn_privacy.encrypt(pdn_emb, seed=seed)
            tn_emb_noisy = self.tn_privacy.encrypt(tn_emb, seed=seed)
        else:
            pdn_emb_noisy = pdn_emb
            tn_emb_noisy = tn_emb
        
        # Apply EMA for stability
        if use_ema:
            # Update EMA with batch mean
            pdn_emb_ema = self.pdn_ema.update(pdn_emb_noisy.mean(dim=0, keepdim=True))
            tn_emb_ema = self.tn_ema.update(tn_emb_noisy.mean(dim=0, keepdim=True))
            
            # Use EMA-smoothed embedding (keep batch dimension)
            pdn_emb_out = pdn_emb_noisy
            tn_emb_out = tn_emb_noisy
        else:
            pdn_emb_out = pdn_emb_noisy
            tn_emb_out = tn_emb_noisy
        
        # Stop gradient if needed for privacy protection
        if self.use_stop_gradient:
            # PDN doesn't see TN gradient, TN doesn't see PDN gradient
            pdn_emb_out = pdn_emb_out.detach()
            tn_emb_out = tn_emb_out.detach()
        
        return pdn_emb_out, tn_emb_out
    
    def compute_q_values(self,
                         pdn_obs: torch.Tensor,
                         tn_obs: torch.Tensor,
                         pdn_action: torch.Tensor,
                         tn_action: torch.Tensor,
                         add_noise: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Q-values using federated value network.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            add_noise: Whether to add differential privacy noise
            
        Returns:
            q1, q2: Twin Q-values
        """
        # Get embeddings
        pdn_emb, tn_emb = self.get_embeddings(
            pdn_obs, tn_obs, pdn_action, tn_action,
            add_noise=add_noise, seed=None, use_ema=self.use_ema
        )
        
        # Compute Q-values
        q1, q2 = self.value_network(
            pdn_obs, tn_obs,
            pdn_action, tn_action,
            pdn_emb, tn_emb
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
            min_q: Minimum Q-value from target network
        """
        with torch.no_grad():
            # Get embeddings from target network
            pdn_emb, tn_emb = self.target_value_network.get_embeddings(
                pdn_obs, tn_obs, pdn_action, tn_action
            )
            
            # Target noise control:
            # - "fresh": add new noise each call (strong privacy, higher variance)
            # - "fixed_per_step": deterministic noise per coordinator.training_step (lower variance)
            # - "none": no noise for target (lowest variance; privacy depends on threat model)
            mode = (self.target_noise_mode or "fresh").lower()
            if mode == "none":
                pass
            elif mode == "fixed_per_step":
                seed = self.target_noise_seed + int(self.training_step)
                pdn_emb = self.pdn_privacy.encrypt(pdn_emb, seed=seed)
                tn_emb = self.tn_privacy.encrypt(tn_emb, seed=seed)
            else:
                # default: fresh noise
                pdn_emb = self.pdn_privacy.encrypt(pdn_emb)
                tn_emb = self.tn_privacy.encrypt(tn_emb)
            
            # Compute min Q
            min_q = self.target_value_network.min_q(
                pdn_obs, tn_obs,
                pdn_action, tn_action,
                pdn_emb, tn_emb
            )
        
        return min_q
    
    def soft_update_target(self, tau: float = 0.005) -> None:
        """
        Soft update target network.
        
        θ_target = τ * θ + (1 - τ) * θ_target
        
        Args:
            tau: Soft update coefficient
        """
        for target_param, param in zip(
            self.target_value_network.parameters(),
            self.value_network.parameters()
        ):
            target_param.data.copy_(
                tau * param.data + (1 - tau) * target_param.data
            )
    
    def get_value_network_parameters(self) -> list:
        """Get all parameters from value network for optimization"""
        return list(self.value_network.parameters())
    
    def get_pdn_embedding_parameters(self) -> list:
        """Get PDN embedding network parameters"""
        return list(self.value_network.pdn_embedding.parameters())
    
    def get_tn_embedding_parameters(self) -> list:
        """Get TN embedding network parameters"""
        return list(self.value_network.tn_embedding.parameters())
    
    def get_fusion_parameters(self) -> list:
        """Get fusion network parameters"""
        params = []
        params.extend(list(self.value_network.fusion_q1.parameters()))
        params.extend(list(self.value_network.fusion_q2.parameters()))
        return params
    
    def reset_ema_buffers(self) -> None:
        """Reset EMA buffers"""
        self.pdn_ema.reset()
        self.tn_ema.reset()
    
    def save_state(self, path: str) -> None:
        """Save coordinator state"""
        state = {
            'value_network': self.value_network.state_dict(),
            'target_value_network': self.target_value_network.state_dict(),
            'training_step': self.training_step
        }
        torch.save(state, path)
    
    def load_state(self, path: str) -> None:
        """Load coordinator state"""
        state = torch.load(path, map_location=self.device)
        self.value_network.load_state_dict(state['value_network'])
        self.target_value_network.load_state_dict(state['target_value_network'])
        self.training_step = state['training_step']


class FederatedTrainingManager:
    """
    Manager for federated training coordination.
    
    Handles the alternating update protocol and gradient flow control.
    """
    
    def __init__(self,
                 coordinator: FederatedCoordinator,
                 pdn_actor: Actor,
                 tn_actor: Actor,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 alpha_lr: float = 3e-4,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 target_entropy: float = -2.0,
                 auto_alpha: bool = True,
                 use_gradient_clipping: bool = True,
                 max_grad_norm: float = 10.0,
                 policy_delay: int = 2,
                 device: str = 'cpu'):
        """
        Initialize training manager.
        
        Args:
            coordinator: Federated coordinator
            pdn_actor: PDN actor network
            tn_actor: TN actor network
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            alpha_lr: Temperature learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            target_entropy: Target entropy for temperature tuning
            auto_alpha: Whether to use automatic temperature tuning
            use_gradient_clipping: Whether to clip gradients
            max_grad_norm: Maximum gradient norm for clipping
            policy_delay: TD3-style delayed policy update (update actor every N critic updates)
            device: Device for computation
        """
        self.device = torch.device(device)
        self.coordinator = coordinator
        self.pdn_actor = pdn_actor.to(self.device)
        self.tn_actor = tn_actor.to(self.device)
        
        # Hyperparameters
        self.gamma = gamma
        self.tau = tau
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
            self.coordinator.get_value_network_parameters(), lr=critic_lr
        )
        
        if self.auto_alpha:
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
    
    @property
    def alpha(self) -> torch.Tensor:
        """Current temperature parameter"""
        return self.log_alpha.exp()
    
    def update_critic(self,
                      pdn_obs: torch.Tensor,
                      tn_obs: torch.Tensor,
                      pdn_action: torch.Tensor,
                      tn_action: torch.Tensor,
                      reward: torch.Tensor,
                      next_pdn_obs: torch.Tensor,
                      next_tn_obs: torch.Tensor,
                      done: torch.Tensor) -> dict:
        """
        Update critic network.
        
        Args:
            pdn_obs: PDN observation batch
            tn_obs: TN observation batch
            pdn_action: PDN action batch
            tn_action: TN action batch
            reward: Reward batch
            next_pdn_obs: Next PDN observation batch
            next_tn_obs: Next TN observation batch
            done: Done flag batch
            
        Returns:
            Dictionary with critic loss info
        """
        with torch.no_grad():
            # Sample next actions
            next_pdn_action, next_pdn_log_prob, _ = self.pdn_actor.sample(next_pdn_obs)
            next_tn_action, next_tn_log_prob, _ = self.tn_actor.sample(next_tn_obs)
            
            # Compute target Q
            next_q = self.coordinator.compute_target_q(
                next_pdn_obs, next_tn_obs,
                next_pdn_action, next_tn_action
            )
            
            # Entropy bonus
            total_log_prob = next_pdn_log_prob + next_tn_log_prob
            target_q = reward + (1 - done) * self.gamma * (
                next_q - self.alpha * total_log_prob.unsqueeze(-1)
            )
        
        # Compute current Q-values
        # Noise control for critic update embeddings
        mode = (self.coordinator.critic_noise_mode or "fresh").lower()
        if mode == "none":
            q1, q2 = self.coordinator.compute_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action,
                add_noise=False
            )
        elif mode == "fixed_per_step":
            seed = self.coordinator.critic_noise_seed + int(self.coordinator.training_step)
            pdn_emb, tn_emb = self.coordinator.get_embeddings(
                pdn_obs, tn_obs, pdn_action, tn_action,
                add_noise=True, seed=seed, use_ema=self.coordinator.use_ema
            )
            q1, q2 = self.coordinator.value_network(
                pdn_obs, tn_obs, pdn_action, tn_action, pdn_emb, tn_emb
            )
        else:
            # default: fresh noise
            q1, q2 = self.coordinator.compute_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action,
                add_noise=True
            )
        
        # Critic loss
        critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
        
        # Update
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # Gradient clipping to prevent critic loss explosion
        if self.use_gradient_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.coordinator.value_network.parameters(), 
                max_norm=self.max_grad_norm
            )
        else:
            critic_grad_norm = 0.0
        
        self.critic_optimizer.step()
        
        return {
            'critic_loss': critic_loss.item(),
            'q1_mean': q1.mean().item(),
            'q2_mean': q2.mean().item(),
            'critic_grad_norm': critic_grad_norm if isinstance(critic_grad_norm, float) else critic_grad_norm.item()
        }
    
    def update_actors(self,
                      pdn_obs: torch.Tensor,
                      tn_obs: torch.Tensor) -> dict:
        """
        Update both actor networks.
        
        Args:
            pdn_obs: PDN observation batch
            tn_obs: TN observation batch
            
        Returns:
            Dictionary with actor loss info
        """
        # Sample actions
        pdn_action, pdn_log_prob, _ = self.pdn_actor.sample(pdn_obs)
        tn_action, tn_log_prob, _ = self.tn_actor.sample(tn_obs)
        
        # Compute Q-value for actor update
        q1, q2 = self.coordinator.compute_q_values(
            pdn_obs, tn_obs, pdn_action, tn_action,
            add_noise=False  # No noise for actor update
        )
        min_q = torch.min(q1, q2)
        
        # Actor losses
        total_log_prob = pdn_log_prob + tn_log_prob
        actor_loss = (self.alpha * total_log_prob - min_q.squeeze(-1)).mean()
        
        # Update actors
        self.pdn_actor_optimizer.zero_grad()
        self.tn_actor_optimizer.zero_grad()
        actor_loss.backward()
        
        # Gradient clipping for actors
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
        """
        Update temperature parameter.
        
        Args:
            pdn_obs: PDN observation batch
            tn_obs: TN observation batch
            
        Returns:
            Dictionary with temperature info
        """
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
        
        # Clamp alpha to reasonable range to prevent over-exploration
        # Alpha range: [0.01, 10.0] -> log_alpha range: [-4.6, 2.3]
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
               done: torch.Tensor) -> dict:
        """
        Complete update step with TD3-style delayed policy update.
        
        Critic is updated every call, but actors and temperature are only
        updated every policy_delay calls. This allows the critic to stabilize
        before updating the actors.
        
        Args:
            All batch tensors for training
            
        Returns:
            Dictionary with all training info
        """
        info = {}
        self.update_counter += 1
        # Keep a persistent step counter on the coordinator for deterministic target noise
        self.coordinator.training_step += 1
        
        # Always update critic
        critic_info = self.update_critic(
            pdn_obs, tn_obs, pdn_action, tn_action,
            reward, next_pdn_obs, next_tn_obs, done
        )
        info.update(critic_info)
        
        # Delayed policy update: only update actors every policy_delay steps
        if self.update_counter % self.policy_delay == 0:
            # Update actors
            actor_info = self.update_actors(pdn_obs, tn_obs)
            info.update(actor_info)
            
            # Update temperature
            alpha_info = self.update_temperature(pdn_obs, tn_obs)
            info.update(alpha_info)
            
            # Soft update target (only when actors are updated)
            self.coordinator.soft_update_target(self.tau)
        else:
            # No actor update this step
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
