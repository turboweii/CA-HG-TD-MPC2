"""
Embedding Networks for Federated SAC
Implements value embeddings for privacy-preserving Q-value computation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class EmbeddingNetwork(nn.Module):
    """
    Value Embedding Network.
    
    Converts local observation and action to a privacy-preserving embedding.
    z_t = g_θ(o_t, a_t) ∈ R^d
    
    Uses LayerNorm to normalize embeddings, making DP noise scale meaningful.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 embedding_dim: int = 64,
                 hidden_dims: Tuple[int, ...] = (128, 128),
                 normalize_embedding: bool = True):
        """
        Initialize embedding network.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            embedding_dim: Output embedding dimension
            hidden_dims: Hidden layer dimensions
            normalize_embedding: Whether to normalize embeddings (recommended for DP)
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim
        self.normalize_embedding = normalize_embedding
        
        # Build network
        layers = []
        in_dim = obs_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, embedding_dim))
        
        self.net = nn.Sequential(*layers)
        
        # LayerNorm for embedding normalization (makes DP noise scale meaningful)
        # After LayerNorm, embeddings have mean≈0, std≈1, so noise_std has clear meaning
        if normalize_embedding:
            self.layer_norm = nn.LayerNorm(embedding_dim)
        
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
        Forward pass to get embedding.
        
        Args:
            obs: Observation tensor
            action: Action tensor
            
        Returns:
            embedding: Normalized embedding tensor (mean≈0, std≈1 per sample)
        """
        x = torch.cat([obs, action], dim=-1)
        embedding = self.net(x)
        
        # Normalize embedding so DP noise has meaningful scale
        # After this, noise_std=0.1 means ~10% noise relative to embedding magnitude
        if self.normalize_embedding:
            embedding = self.layer_norm(embedding)
        
        return embedding


class FusionNetwork(nn.Module):
    """
    Fusion Network for combining embeddings from multiple agents.
    
    F_θ_F(z̃_α ⊕ z̃_β ⊕ o_α ⊕ o_β ⊕ a_α ⊕ a_β) -> Q

    NOTE: This legacy fusion head consumes full cross-domain observations
    and actions. Prefer PrivateEmbeddingFusion for privacy-compliant VFL.
    """
    
    def __init__(self,
                 pdn_embedding_dim: int,
                 tn_embedding_dim: int,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize fusion network.
        
        Args:
            pdn_embedding_dim: PDN embedding dimension
            tn_embedding_dim: TN embedding dimension
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # Total input dimension
        input_dim = (pdn_embedding_dim + tn_embedding_dim +
                     pdn_obs_dim + tn_obs_dim +
                     pdn_action_dim + tn_action_dim)
        
        # Build network
        layers = []
        in_dim = input_dim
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
    
    def forward(self,
                pdn_embedding: torch.Tensor,
                tn_embedding: torch.Tensor,
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to get Q-value.
        
        Args:
            pdn_embedding: PDN embedding
            tn_embedding: TN embedding
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            
        Returns:
            Q-value tensor
        """
        x = torch.cat([
            pdn_embedding, tn_embedding,
            pdn_obs, tn_obs,
            pdn_action, tn_action
        ], dim=-1)
        
        return self.net(x)


class PrivateEmbeddingFusion(nn.Module):
    """
    Privacy-compliant fusion: Q = f(z_pdn, z_tn) only.

    The coordinator never receives raw cross-domain observations or actions.
    Actors still execute on local observations only.
    """

    def __init__(self,
                 pdn_embedding_dim: int,
                 tn_embedding_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        super().__init__()
        layers = []
        in_dim = pdn_embedding_dim + tn_embedding_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self,
                pdn_embedding: torch.Tensor,
                tn_embedding: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([pdn_embedding, tn_embedding], dim=-1))


class PrivateFederatedValueNetwork(nn.Module):
    """Twin-Q federated value network that fuses only privatized embeddings."""

    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 embedding_dim: int = 64,
                 embedding_hidden_dims: Tuple[int, ...] = (128, 128),
                 fusion_hidden_dims: Tuple[int, ...] = (256, 256),
                 normalize_embedding: bool = True):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.pdn_embedding = EmbeddingNetwork(
            pdn_obs_dim, pdn_action_dim, embedding_dim,
            hidden_dims=embedding_hidden_dims,
            normalize_embedding=normalize_embedding,
        )
        self.tn_embedding = EmbeddingNetwork(
            tn_obs_dim, tn_action_dim, embedding_dim,
            hidden_dims=embedding_hidden_dims,
            normalize_embedding=normalize_embedding,
        )
        self.fusion_q1 = PrivateEmbeddingFusion(
            embedding_dim, embedding_dim, fusion_hidden_dims)
        self.fusion_q2 = PrivateEmbeddingFusion(
            embedding_dim, embedding_dim, fusion_hidden_dims)

    def get_embeddings(self,
                       pdn_obs: torch.Tensor,
                       tn_obs: torch.Tensor,
                       pdn_action: torch.Tensor,
                       tn_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.pdn_embedding(pdn_obs, pdn_action),
                self.tn_embedding(tn_obs, tn_action))

    def forward(self,
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor,
                pdn_emb: Optional[torch.Tensor] = None,
                tn_emb: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if pdn_emb is None or tn_emb is None:
            pdn_emb, tn_emb = self.get_embeddings(
                pdn_obs, tn_obs, pdn_action, tn_action)
        return (self.fusion_q1(pdn_emb, tn_emb),
                self.fusion_q2(pdn_emb, tn_emb))

    def min_q(self,
              pdn_obs: torch.Tensor,
              tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor,
              pdn_emb: Optional[torch.Tensor] = None,
              tn_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        q1, q2 = self.forward(
            pdn_obs, tn_obs, pdn_action, tn_action, pdn_emb, tn_emb)
        return torch.min(q1, q2)


class FederatedValueNetwork(nn.Module):
    """
    Complete Federated Value Network.
    
    Combines embedding networks for both agents and fusion network.
    Implements twin Q-networks for SAC.
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 embedding_dim: int = 64,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize federated value network.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            embedding_dim: Embedding dimension for both agents
            hidden_dims: Hidden layer dimensions for fusion network
        """
        super().__init__()
        
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        self.embedding_dim = embedding_dim
        
        # Embedding networks for each agent
        self.pdn_embedding = EmbeddingNetwork(
            pdn_obs_dim, pdn_action_dim, embedding_dim
        )
        self.tn_embedding = EmbeddingNetwork(
            tn_obs_dim, tn_action_dim, embedding_dim
        )
        
        # Twin fusion networks (for double Q-learning)
        self.fusion_q1 = FusionNetwork(
            embedding_dim, embedding_dim,
            pdn_obs_dim, tn_obs_dim,
            pdn_action_dim, tn_action_dim,
            hidden_dims
        )
        self.fusion_q2 = FusionNetwork(
            embedding_dim, embedding_dim,
            pdn_obs_dim, tn_obs_dim,
            pdn_action_dim, tn_action_dim,
            hidden_dims
        )
    
    def get_embeddings(self,
                       pdn_obs: torch.Tensor,
                       tn_obs: torch.Tensor,
                       pdn_action: torch.Tensor,
                       tn_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get embeddings from both agents.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            
        Returns:
            pdn_emb: PDN embedding
            tn_emb: TN embedding
        """
        pdn_emb = self.pdn_embedding(pdn_obs, pdn_action)
        tn_emb = self.tn_embedding(tn_obs, tn_action)
        return pdn_emb, tn_emb
    
    def forward(self,
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor,
                pdn_emb: Optional[torch.Tensor] = None,
                tn_emb: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get twin Q-values.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            pdn_emb: Pre-computed PDN embedding (optional)
            tn_emb: Pre-computed TN embedding (optional)
            
        Returns:
            q1, q2: Twin Q-values
        """
        # Get embeddings if not provided
        if pdn_emb is None or tn_emb is None:
            pdn_emb, tn_emb = self.get_embeddings(
                pdn_obs, tn_obs, pdn_action, tn_action
            )
        
        # Get Q-values from fusion networks
        q1 = self.fusion_q1(
            pdn_emb, tn_emb,
            pdn_obs, tn_obs,
            pdn_action, tn_action
        )
        q2 = self.fusion_q2(
            pdn_emb, tn_emb,
            pdn_obs, tn_obs,
            pdn_action, tn_action
        )
        
        return q1, q2
    
    def min_q(self,
              pdn_obs: torch.Tensor,
              tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor,
              pdn_emb: Optional[torch.Tensor] = None,
              tn_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get minimum Q-value"""
        q1, q2 = self.forward(
            pdn_obs, tn_obs,
            pdn_action, tn_action,
            pdn_emb, tn_emb
        )
        return torch.min(q1, q2)
    
    def get_pdn_embedding_network(self) -> EmbeddingNetwork:
        """Get PDN embedding network (for federated training)"""
        return self.pdn_embedding
    
    def get_tn_embedding_network(self) -> EmbeddingNetwork:
        """Get TN embedding network (for federated training)"""
        return self.tn_embedding
