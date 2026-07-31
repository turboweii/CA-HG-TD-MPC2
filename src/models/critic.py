"""
Critic Network for SAC
Implements twin Q-networks for value estimation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class QNetwork(nn.Module):
    """
    Single Q-network for state-action value estimation.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize Q-network.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # Build network
        layers = []
        in_dim = obs_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, 1))
        
        self.net = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
    
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to get Q-value.
        
        Args:
            obs: Observation tensor
            action: Action tensor
            
        Returns:
            Q-value tensor
        """
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class Critic(nn.Module):
    """
    Twin Q-networks (Clipped Double Q-learning).
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize twin Q-networks.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dims)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dims)
    
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get both Q-values.
        
        Args:
            obs: Observation tensor
            action: Action tensor
            
        Returns:
            q1, q2: Q-values from both networks
        """
        q1 = self.q1(obs, action)
        q2 = self.q2(obs, action)
        return q1, q2
    
    def q1_forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Get Q-value from first network only"""
        return self.q1(obs, action)
    
    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Get minimum Q-value (for target computation)"""
        q1, q2 = self.forward(obs, action)
        return torch.min(q1, q2)


class FederatedCritic(nn.Module):
    """
    Federated Critic for VFL-SAC.
    
    Uses embeddings from both agents and fuses them to compute Q-values.
    Q_φ_j = F_θ_F,j(z̃_t^α ⊕ z̃_t^β ⊕ o_t^α ⊕ o_t^β ⊕ a_t^α ⊕ a_t^β)
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 pdn_embedding_dim: int,
                 tn_embedding_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize federated critic.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            pdn_embedding_dim: PDN embedding dimension
            tn_embedding_dim: TN embedding dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        
        # Total input dimension
        # z̃_α ⊕ z̃_β ⊕ o_α ⊕ o_β ⊕ a_α ⊕ a_β
        input_dim = (pdn_embedding_dim + tn_embedding_dim + 
                     pdn_obs_dim + tn_obs_dim + 
                     pdn_action_dim + tn_action_dim)
        
        # Build twin Q-networks
        self.q1 = self._build_q_network(input_dim, hidden_dims)
        self.q2 = self._build_q_network(input_dim, hidden_dims)
        
        # Initialize weights
        self._init_weights()
    
    def _build_q_network(self, input_dim: int, 
                         hidden_dims: Tuple[int, ...]) -> nn.Sequential:
        """Build a single Q-network"""
        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
    
    def forward(self,
                pdn_embedding: torch.Tensor,
                tn_embedding: torch.Tensor,
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get both Q-values.
        
        Args:
            pdn_embedding: PDN agent embedding (z̃_α)
            tn_embedding: TN agent embedding (z̃_β)
            pdn_obs: PDN observation (o_α)
            tn_obs: TN observation (o_β)
            pdn_action: PDN action (a_α)
            tn_action: TN action (a_β)
            
        Returns:
            q1, q2: Q-values from both networks
        """
        # Concatenate all inputs
        x = torch.cat([
            pdn_embedding, tn_embedding,
            pdn_obs, tn_obs,
            pdn_action, tn_action
        ], dim=-1)
        
        q1 = self.q1(x)
        q2 = self.q2(x)
        
        return q1, q2
    
    def min_q(self,
              pdn_embedding: torch.Tensor,
              tn_embedding: torch.Tensor,
              pdn_obs: torch.Tensor,
              tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor) -> torch.Tensor:
        """Get minimum Q-value"""
        q1, q2 = self.forward(
            pdn_embedding, tn_embedding,
            pdn_obs, tn_obs,
            pdn_action, tn_action
        )
        return torch.min(q1, q2)
