"""
Centralized Critic for CTDE (Centralized Training Decentralized Execution)
Full information sharing without privacy protection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import numpy as np


class CentralizedCritic(nn.Module):
    """
    Centralized Twin Q-networks for CTDE paradigm.
    
    Full information sharing:
    Q(s, a) where s = [o_pdn, o_tn], a = [a_pdn, a_tn]
    
    No embeddings, no privacy protection - direct concatenation.
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize centralized critic.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        
        # Total input dimension: all observations + all actions
        input_dim = pdn_obs_dim + tn_obs_dim + pdn_action_dim + tn_action_dim
        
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
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get both Q-values.
        
        Args:
            pdn_obs: PDN observation (o_pdn)
            tn_obs: TN observation (o_tn)
            pdn_action: PDN action (a_pdn)
            tn_action: TN action (a_tn)
            
        Returns:
            q1, q2: Q-values from both networks
        """
        # Direct concatenation - full information sharing
        x = torch.cat([pdn_obs, tn_obs, pdn_action, tn_action], dim=-1)
        
        q1 = self.q1(x)
        q2 = self.q2(x)
        
        return q1, q2
    
    def q1_forward(self,
                   pdn_obs: torch.Tensor,
                   tn_obs: torch.Tensor,
                   pdn_action: torch.Tensor,
                   tn_action: torch.Tensor) -> torch.Tensor:
        """Get Q-value from first network only"""
        x = torch.cat([pdn_obs, tn_obs, pdn_action, tn_action], dim=-1)
        return self.q1(x)
    
    def min_q(self,
              pdn_obs: torch.Tensor,
              tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor) -> torch.Tensor:
        """Get minimum Q-value (for target computation)"""
        q1, q2 = self.forward(pdn_obs, tn_obs, pdn_action, tn_action)
        return torch.min(q1, q2)


class IndependentCritic(nn.Module):
    """
    Independent Critic for single-agent SAC.
    
    Each agent has its own critic that only sees local information.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize independent critic.
        
        Args:
            obs_dim: Observation dimension (local)
            action_dim: Action dimension (local)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        input_dim = obs_dim + action_dim
        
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
    
    def forward(self, obs: torch.Tensor, 
                action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get both Q-values.
        
        Args:
            obs: Local observation
            action: Local action
            
        Returns:
            q1, q2: Q-values from both networks
        """
        x = torch.cat([obs, action], dim=-1)
        q1 = self.q1(x)
        q2 = self.q2(x)
        return q1, q2
    
    def q1_forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Get Q-value from first network only"""
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x)
    
    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Get minimum Q-value"""
        q1, q2 = self.forward(obs, action)
        return torch.min(q1, q2)


class StructuredCentralizedCritic(nn.Module):
    """Full-information twin critic with domain encoders and joint fusion.

    Unlike scalar-Q VFL, the fusion layers receive the complete PDN and TN
    hidden vectors (each tower maps obs+action -> local_hidden_dim, then a
    joint fusion MLP mixes the two hidden vectors). The split is an
    optimization inductive bias only; there is no privacy boundary inside this
    centralized critic. API matches ``CentralizedCritic`` (forward / q1_forward
    / min_q take pdn_obs, tn_obs, pdn_action, tn_action).
    """

    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 local_hidden_dim: int = 256,
                 fusion_hidden_dim: int = 266):
        super().__init__()
        self.pdn_obs_dim = int(pdn_obs_dim)
        self.tn_obs_dim = int(tn_obs_dim)
        self.pdn_action_dim = int(pdn_action_dim)
        self.tn_action_dim = int(tn_action_dim)
        self.local_hidden_dim = int(local_hidden_dim)
        self.fusion_hidden_dim = int(fusion_hidden_dim)

        self.q1 = self._build_tower()
        self.q2 = self._build_tower()
        self._init_weights()

    def _build_tower(self) -> nn.ModuleDict:
        return nn.ModuleDict({
            'pdn': nn.Sequential(
                nn.Linear(
                    self.pdn_obs_dim + self.pdn_action_dim,
                    self.local_hidden_dim,
                ),
                nn.ReLU(),
            ),
            'tn': nn.Sequential(
                nn.Linear(
                    self.tn_obs_dim + self.tn_action_dim,
                    self.local_hidden_dim,
                ),
                nn.ReLU(),
            ),
            'fusion': nn.Sequential(
                nn.Linear(
                    2 * self.local_hidden_dim, self.fusion_hidden_dim
                ),
                nn.ReLU(),
                nn.Linear(self.fusion_hidden_dim, 1),
            ),
        })

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)

    @staticmethod
    def _tower_forward(tower: nn.ModuleDict,
                       pdn_obs: torch.Tensor,
                       tn_obs: torch.Tensor,
                       pdn_action: torch.Tensor,
                       tn_action: torch.Tensor) -> torch.Tensor:
        pdn_hidden = tower['pdn'](
            torch.cat([pdn_obs, pdn_action], dim=-1)
        )
        tn_hidden = tower['tn'](
            torch.cat([tn_obs, tn_action], dim=-1)
        )
        return tower['fusion'](torch.cat([pdn_hidden, tn_hidden], dim=-1))

    def forward(self, pdn_obs: torch.Tensor, tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self._tower_forward(
                self.q1, pdn_obs, tn_obs, pdn_action, tn_action
            ),
            self._tower_forward(
                self.q2, pdn_obs, tn_obs, pdn_action, tn_action
            ),
        )

    def q1_forward(self, pdn_obs: torch.Tensor, tn_obs: torch.Tensor,
                   pdn_action: torch.Tensor,
                   tn_action: torch.Tensor) -> torch.Tensor:
        return self._tower_forward(
            self.q1, pdn_obs, tn_obs, pdn_action, tn_action
        )

    def min_q(self, pdn_obs: torch.Tensor, tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(pdn_obs, tn_obs, pdn_action, tn_action)
        return torch.min(q1, q2)
