"""
VFL-SAC-New: Q-Value Fusion based Federated Critic

Instead of fusing embeddings, each agent computes a local Q-value,
then we fuse the Q-values with differential privacy noise.

Key advantages:
- Noise is added to 1D Q-values instead of 64D embeddings
- Much smaller noise accumulation effect
- Better privacy-utility trade-off
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np

from ..federated.secure_factorized import factorized_fusion_smpc


class LocalCritic(nn.Module):
    """
    Local Critic Network for each agent.
    
    Computes local Q-value using only local observation and action.
    Q_local = f(obs_local, action_local)
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize local critic.
        
        Args:
            obs_dim: Local observation dimension
            action_dim: Local action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        self.hidden_dim = hidden_dims[-1]

        # Build Q1 network as feature extractor + head
        q1_layers = []
        in_dim = obs_dim + action_dim
        for hidden_dim in hidden_dims:
            q1_layers.append(nn.Linear(in_dim, hidden_dim))
            q1_layers.append(nn.ReLU())
            in_dim = hidden_dim
        self.q1_body = nn.Sequential(*q1_layers)
        self.q1_head = nn.Linear(in_dim, 1)

        # Build Q2 network (twin Q for SAC)
        q2_layers = []
        in_dim = obs_dim + action_dim
        for hidden_dim in hidden_dims:
            q2_layers.append(nn.Linear(in_dim, hidden_dim))
            q2_layers.append(nn.ReLU())
            in_dim = hidden_dim
        self.q2_body = nn.Sequential(*q2_layers)
        self.q2_head = nn.Linear(in_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
    
    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        return_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get twin local Q-values.
        
        Args:
            obs: Local observation
            action: Local action
            
        Returns:
            q1, q2: Twin local Q-values (each shape: [batch, 1])
        """
        x = torch.cat([obs, action], dim=-1)
        h1 = self.q1_body(x)
        h2 = self.q2_body(x)
        q1 = self.q1_head(h1)
        q2 = self.q2_head(h2)
        if return_hidden:
            return q1, q2, h1, h2
        return q1, q2


class QValueMixer(nn.Module):
    """
    Q-Value Mixer Network.
    
    Combines local Q-values from multiple agents into a global Q-value.
    Supports different mixing strategies:
    - 'sum': Q_global = Q_pdn + Q_tn (VDN style)
    - 'weighted': Q_global = w_pdn * Q_pdn + w_tn * Q_tn
    - 'mlp': Q_global = MLP(Q_pdn, Q_tn) (QMIX style, but without monotonicity constraint)
    - 'bilinear': Q_global = q_pdn + q_tn + Σ λ_r(u_r^T h_pdn)(v_r^T h_tn) + b
    """
    
    def __init__(self,
                 num_agents: int = 2,
                 mixing_type: str = 'mlp',
                 hidden_dim: int = 64,
                 bilinear_rank: int = 4,
                 bilinear_input_dim: int = 256):
        """
        Initialize Q-value mixer.
        
        Args:
            num_agents: Number of agents
            mixing_type: Type of mixing ('sum', 'weighted', 'mlp', 'bilinear')
            hidden_dim: Hidden dimension for MLP mixer
            bilinear_rank: Number of bilinear interaction factors
            bilinear_input_dim: Hidden feature dimension used by bilinear mixer
        """
        super().__init__()
        
        self.num_agents = num_agents
        self.mixing_type = mixing_type
        
        if mixing_type == 'weighted':
            # Learnable weights for each agent
            self.weights = nn.Parameter(torch.ones(num_agents) / num_agents)
        elif mixing_type == 'mlp':
            # MLP mixer
            self.mixer = nn.Sequential(
                nn.Linear(num_agents, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            self._init_weights()
        elif mixing_type in ('bilinear', 'secure_factorized'):
            # secure_factorized reuses the bilinear low-rank parameters
            # (u, v, lam, bias) but evaluates the fusion under additive secret
            # sharing + Beaver triples instead of plaintext (see forward()).
            self.bilinear_rank = bilinear_rank
            self.bilinear_input_dim = bilinear_input_dim
            self.u = nn.Parameter(torch.randn(bilinear_rank, bilinear_input_dim) * 0.02)
            self.v = nn.Parameter(torch.randn(bilinear_rank, bilinear_input_dim) * 0.02)
            self.lam = nn.Parameter(torch.ones(bilinear_rank))
            self.bias = nn.Parameter(torch.zeros(1))
    
    def _init_weights(self):
        """Initialize network weights"""
        if self.mixing_type == 'mlp':
            for m in self.mixer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        q_values: torch.Tensor,
        pdn_hidden: Optional[torch.Tensor] = None,
        tn_hidden: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Mix local Q-values into global Q-value.
        
        Args:
            q_values: Tensor of shape [batch, num_agents] containing local Q-values
            
        Returns:
            q_global: Global Q-value of shape [batch, 1]
        """
        if self.mixing_type == 'sum':
            # VDN: simple sum
            return q_values.sum(dim=-1, keepdim=True)
        elif self.mixing_type == 'weighted':
            # Weighted sum with learnable weights
            weights = F.softmax(self.weights, dim=0)
            return (q_values * weights).sum(dim=-1, keepdim=True)
        elif self.mixing_type == 'mlp':
            # MLP mixer
            return self.mixer(q_values)
        elif self.mixing_type in ('bilinear', 'secure_factorized'):
            if pdn_hidden is None or tn_hidden is None:
                raise ValueError(
                    "bilinear/secure_factorized mixing requires "
                    "pdn_hidden and tn_hidden."
                )
            # Per-party low-rank coordination factors: z_r = u_r^T h_pdn ,
            # w_r = v_r^T h_tn  (shape [batch, R]).
            proj_pdn = torch.matmul(pdn_hidden, self.u.t())  # [batch, R]
            proj_tn = torch.matmul(tn_hidden, self.v.t())    # [batch, R]
            if self.mixing_type == 'secure_factorized':
                # SMPC low-rank fusion. Bound each party's factors to (-1, 1)
                # (fixed-point MPC sensitivity domain), then form the additive
                # base (q_pdn + q_tn) under additive secret sharing and each
                # rank-1 cross product z_pdn,r * z_tn,r with a Beaver triple.
                # The joint Q is never opened; this single-process simulator
                # reconstructs it only because PyTorch training is centralized.
                z_pdn = torch.tanh(proj_pdn)
                z_tn = torch.tanh(proj_tn)
                return factorized_fusion_smpc(
                    q_values, z_pdn, z_tn, self.lam, self.bias
                )
            # Plain bilinear reference: Q = q_pdn + q_tn + Σ λ_r z_r w_r + b
            base = q_values.sum(dim=-1, keepdim=True)
            interactions = (proj_pdn * proj_tn) * self.lam.unsqueeze(0)
            inter_term = interactions.sum(dim=-1, keepdim=True)
            return base + inter_term + self.bias
        else:
            raise ValueError(f"Unknown mixing type: {self.mixing_type}")

    def interaction_term(
        self,
        pdn_hidden: torch.Tensor,
        tn_hidden: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """
        Bilinear coupling term Sigma_r lam_r (u_r . h_pdn)(v_r . h_tn), shape [batch, 1].

        This term is the part of the global Q that depends jointly on BOTH operators'
        states, i.e. the quantity that the cross-operator coordination signal carries.
        Its magnitude is used as the coordination marginal value (CMV) that drives the
        KKT privacy-budget allocation. Returns None for non-bilinear mixers.
        """
        if self.mixing_type not in ('bilinear', 'secure_factorized'):
            return None
        proj_pdn = torch.matmul(pdn_hidden, self.u.t())
        proj_tn = torch.matmul(tn_hidden, self.v.t())
        if self.mixing_type == 'secure_factorized':
            proj_pdn = torch.tanh(proj_pdn)
            proj_tn = torch.tanh(proj_tn)
        interactions = (proj_pdn * proj_tn) * self.lam.unsqueeze(0)
        return interactions.sum(dim=-1, keepdim=True)


class FederatedQValueNetwork(nn.Module):
    """
    Federated Q-Value Network using Q-value fusion.
    
    Each agent has a local critic that computes Q_local.
    Local Q-values are then fused (with optional DP noise) to get Q_global.
    
    This approach adds noise to 1D Q-values instead of 64D embeddings,
    significantly reducing the noise accumulation effect.
    """
    
    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 mixing_type: str = 'mlp',
                 mixer_hidden_dim: int = 64,
                 bilinear_rank: int = 4):
        """
        Initialize federated Q-value network.
        
        Args:
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            hidden_dims: Hidden dimensions for local critics
            mixing_type: Type of Q-value mixing ('sum', 'weighted', 'mlp', 'bilinear')
            mixer_hidden_dim: Hidden dimension for MLP mixer
            bilinear_rank: Number of interaction factors for bilinear mixer
        """
        super().__init__()
        
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        self.local_hidden_dim = hidden_dims[-1]
        
        # Local critics for each agent
        self.pdn_critic = LocalCritic(pdn_obs_dim, pdn_action_dim, hidden_dims)
        self.tn_critic = LocalCritic(tn_obs_dim, tn_action_dim, hidden_dims)
        
        # Q-value mixers (one for Q1, one for Q2)
        self.mixer_q1 = QValueMixer(
            num_agents=2,
            mixing_type=mixing_type,
            hidden_dim=mixer_hidden_dim,
            bilinear_rank=bilinear_rank,
            bilinear_input_dim=self.local_hidden_dim
        )
        self.mixer_q2 = QValueMixer(
            num_agents=2,
            mixing_type=mixing_type,
            hidden_dim=mixer_hidden_dim,
            bilinear_rank=bilinear_rank,
            bilinear_input_dim=self.local_hidden_dim
        )
    
    def get_local_q_values(
        self,
        pdn_obs: torch.Tensor,
        tn_obs: torch.Tensor,
        pdn_action: torch.Tensor,
        tn_action: torch.Tensor,
        return_hidden: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get local Q-values from each agent.
        
        Returns:
            pdn_q1, pdn_q2: PDN local Q-values
            tn_q1, tn_q2: TN local Q-values
        """
        if return_hidden:
            pdn_q1, pdn_q2, pdn_h1, pdn_h2 = self.pdn_critic(
                pdn_obs, pdn_action, return_hidden=True
            )
            tn_q1, tn_q2, tn_h1, tn_h2 = self.tn_critic(
                tn_obs, tn_action, return_hidden=True
            )
            return pdn_q1, pdn_q2, tn_q1, tn_q2, pdn_h1, pdn_h2, tn_h1, tn_h2
        pdn_q1, pdn_q2 = self.pdn_critic(pdn_obs, pdn_action)
        tn_q1, tn_q2 = self.tn_critic(tn_obs, tn_action)
        return pdn_q1, pdn_q2, tn_q1, tn_q2
    
    def forward(self,
                pdn_obs: torch.Tensor,
                tn_obs: torch.Tensor,
                pdn_action: torch.Tensor,
                tn_action: torch.Tensor,
                pdn_q1: Optional[torch.Tensor] = None,
                pdn_q2: Optional[torch.Tensor] = None,
                tn_q1: Optional[torch.Tensor] = None,
                tn_q2: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get global twin Q-values.
        
        Args:
            pdn_obs, tn_obs: Observations
            pdn_action, tn_action: Actions
            pdn_q1, pdn_q2, tn_q1, tn_q2: Pre-computed local Q-values (optional, for noise injection)
            
        Returns:
            q1_global, q2_global: Global twin Q-values
        """
        # Get local Q-values if not provided
        need_hidden = self.mixer_q1.mixing_type in ('bilinear', 'secure_factorized')
        pdn_h1 = pdn_h2 = tn_h1 = tn_h2 = None
        if pdn_q1 is None or tn_q1 is None:
            if need_hidden:
                pdn_q1, pdn_q2, tn_q1, tn_q2, pdn_h1, pdn_h2, tn_h1, tn_h2 = self.get_local_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action, return_hidden=True
                )
            else:
                pdn_q1, pdn_q2, tn_q1, tn_q2 = self.get_local_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action
                )
        elif need_hidden:
            _, _, _, _, pdn_h1, pdn_h2, tn_h1, tn_h2 = self.get_local_q_values(
                pdn_obs, tn_obs, pdn_action, tn_action, return_hidden=True
            )
        
        # Stack local Q-values: [batch, 2]
        q1_local = torch.cat([pdn_q1, tn_q1], dim=-1)
        q2_local = torch.cat([pdn_q2, tn_q2], dim=-1)
        
        # Mix to get global Q-values
        q1_global = self.mixer_q1(q1_local, pdn_hidden=pdn_h1, tn_hidden=tn_h1)
        q2_global = self.mixer_q2(q2_local, pdn_hidden=pdn_h2, tn_hidden=tn_h2)
        
        return q1_global, q2_global
    
    def min_q(self,
              pdn_obs: torch.Tensor,
              tn_obs: torch.Tensor,
              pdn_action: torch.Tensor,
              tn_action: torch.Tensor,
              pdn_q1: Optional[torch.Tensor] = None,
              pdn_q2: Optional[torch.Tensor] = None,
              tn_q1: Optional[torch.Tensor] = None,
              tn_q2: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get minimum global Q-value (for SAC target)"""
        q1, q2 = self.forward(
            pdn_obs, tn_obs, pdn_action, tn_action,
            pdn_q1, pdn_q2, tn_q1, tn_q2
        )
        return torch.min(q1, q2)

    def coordination_marginal_value(self,
                                    pdn_obs: torch.Tensor,
                                    tn_obs: torch.Tensor,
                                    pdn_action: torch.Tensor,
                                    tn_action: torch.Tensor) -> torch.Tensor:
        """
        Coordination marginal value CMV = E[ (|dQ_g/dq_pdn| + |dQ_g/dq_tn|) / 2 ] over
        the batch (a scalar tensor): the sensitivity of the global (mixed) value to each
        operator's released local Q-value. This is exactly the utility-sensitivity
        coefficient g_t in the convex KKT privacy-allocation program, so the optimal
        per-release budget is rho_t proportional to CMV_t.

        Works for any differentiable mixer that consumes the local Q-values directly
        (mlp / weighted / sum); for 'sum' the gradient is constant (=1 => uniform
        allocation). The bilinear mixer feeds q only additively (the coupling lives in
        the hidden features), so for it we fall back to the interaction-term magnitude.
        """
        if self.mixer_q1.mixing_type in ('bilinear', 'secure_factorized'):
            with torch.no_grad():
                (_, _, _, _,
                 pdn_h1, _, tn_h1, _) = self.get_local_q_values(
                    pdn_obs, tn_obs, pdn_action, tn_action, return_hidden=True
                )
                inter = self.mixer_q1.interaction_term(pdn_h1, tn_h1)
            return inter.abs().mean()

        pdn_q1, _, tn_q1, _ = self.get_local_q_values(
            pdn_obs, tn_obs, pdn_action, tn_action
        )
        q_in = torch.stack(
            [pdn_q1.detach().reshape(-1), tn_q1.detach().reshape(-1)], dim=-1
        )
        q_in.requires_grad_(True)
        with torch.enable_grad():
            q_global = self.mixer_q1(q_in)
            grad = torch.autograd.grad(q_global.sum(), q_in, create_graph=False)[0]
        return grad.abs().mean()
