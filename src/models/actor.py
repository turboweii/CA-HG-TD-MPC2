"""
Actor Network for SAC
Implements Gaussian policy with reparameterization trick.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Optional
import numpy as np


LOG_STD_MAX = 2
LOG_STD_MIN = -20
EPSILON = 1e-6


class Actor(nn.Module):
    """
    Gaussian Actor Network for continuous action spaces.
    
    Outputs mean and log_std of action distribution.
    Uses tanh squashing for bounded actions.
    """
    
    def __init__(self, 
                 obs_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 action_low: Optional[np.ndarray] = None,
                 action_high: Optional[np.ndarray] = None):
        """
        Initialize actor network.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
            action_low: Lower bound of action space
            action_high: Upper bound of action space
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Action bounds
        if action_low is None:
            action_low = -np.ones(action_dim)
        if action_high is None:
            action_high = np.ones(action_dim)
        
        self.register_buffer('action_low', torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer('action_high', torch.tensor(action_high, dtype=torch.float32))
        self.register_buffer('action_scale', (self.action_high - self.action_low) / 2)
        self.register_buffer('action_bias', (self.action_high + self.action_low) / 2)
        
        # Build network
        layers = []
        in_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        
        self.trunk = nn.Sequential(*layers)
        
        # Mean and log_std heads
        self.mean_head = nn.Linear(in_dim, action_dim)
        self.log_std_head = nn.Linear(in_dim, action_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        
        # Small initialization for output layers
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get mean and log_std.
        
        Args:
            obs: Observation tensor
            
        Returns:
            mean: Action mean
            log_std: Log standard deviation
        """
        features = self.trunk(obs)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        
        # Clamp log_std
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        
        return mean, log_std
    
    def sample(self, obs: torch.Tensor, 
               deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy with reparameterization trick.
        
        Args:
            obs: Observation tensor
            deterministic: Whether to use mean action
            
        Returns:
            action: Sampled action (scaled to action bounds)
            log_prob: Log probability of action
            mean: Mean of distribution (for logging)
        """
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        
        if deterministic:
            # Use mean action
            action_tanh = torch.tanh(mean)
            log_prob = torch.zeros(obs.shape[0], device=obs.device)
        else:
            # Reparameterization trick
            normal = Normal(mean, std)
            x_t = normal.rsample()  # Sample with gradient
            action_tanh = torch.tanh(x_t)
            
            # Compute log probability with tanh squashing correction
            log_prob = normal.log_prob(x_t)
            # Enforcing Action Bound
            log_prob -= torch.log(1 - action_tanh.pow(2) + EPSILON)
            log_prob = log_prob.sum(dim=-1)
        
        # Scale to action bounds
        action = action_tanh * self.action_scale + self.action_bias
        
        return action, log_prob, mean
    
    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of action.
        
        Args:
            obs: Observation tensor
            action: Action tensor
            
        Returns:
            log_prob: Log probability
        """
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        
        # Invert scaling
        action_unscaled = (action - self.action_bias) / self.action_scale
        action_unscaled = torch.clamp(action_unscaled, -0.999, 0.999)
        
        # Invert tanh
        x_t = torch.atanh(action_unscaled)
        
        # Compute log probability
        normal = Normal(mean, std)
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action_unscaled.pow(2) + EPSILON)
        log_prob = log_prob.sum(dim=-1)
        
        return log_prob
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Get action for a single observation (for evaluation).
        
        Args:
            obs: Observation array
            deterministic: Whether to use mean action
            
        Returns:
            action: Action array
        """
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs_tensor = obs_tensor.cuda()
            
            action, _, _ = self.sample(obs_tensor, deterministic=deterministic)
            return action.cpu().numpy().squeeze(0)


class PDNActor(Actor):
    """Actor for Power Distribution Network (charging price)"""
    
    def __init__(self, obs_dim: int, action_dim: int, 
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 price_offset_min: float = -10.0,
                 price_offset_max: float = 10.0):
        """
        Initialize PDN actor.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Number of FCS (charging price decisions)
            hidden_dims: Hidden layer dimensions
            price_offset_min: Minimum price offset
            price_offset_max: Maximum price offset
        """
        # IMPORTANT:
        # The environment (`CoupledEnvironment`) expects *normalized* actions in [-1, 1]
        # and then maps them to real-world ranges (price offsets / tolls).
        #
        # So the policy should output normalized actions in [-1, 1] consistently,
        # otherwise we'd "double scale" (policy scales + env scales) and distort
        # the effective action space.
        action_low = -np.ones(action_dim, dtype=np.float32)
        action_high = np.ones(action_dim, dtype=np.float32)
        super().__init__(obs_dim, action_dim, hidden_dims, action_low, action_high)


class TNActor(Actor):
    """Actor for Traffic Network (congestion toll)"""
    
    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 toll_min: float = 0.0,
                 toll_max: float = 5.0):
        """
        Initialize TN actor.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Number of toll links
            hidden_dims: Hidden layer dimensions
            toll_min: Minimum toll
            toll_max: Maximum toll
        """
        # See note in `PDNActor`: keep policy outputs normalized in [-1, 1].
        action_low = -np.ones(action_dim, dtype=np.float32)
        action_high = np.ones(action_dim, dtype=np.float32)
        super().__init__(obs_dim, action_dim, hidden_dims, action_low, action_high)


class HierarchicalPDNActor(Actor):
    """Grid coordinator plus parameter-shared charging-station agents.

    The grid coordinator encodes the aggregate PDN features and broadcasts a
    latent coordination signal.  Every station agent combines that signal with
    its own per-station features [EV load, local voltage, previous price] and a
    station identity embedding.  A global component plus local residuals yields
    one action per station.  Parameter sharing keeps the model scalable while
    station identities allow heterogeneous network locations.

    The actor is action-agnostic: it outputs per-station values in [-1, 1] and
    the environment maps them to charging-price offsets (or any other PDN
    action). The PDN observation must be laid out as
    [global(5), per-station-flattened-station-major].
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 global_obs_dim: int = 5,
                 station_feature_dim: int = 3,
                 coordinator_dim: int = 128,
                 station_hidden_dim: int = 64,
                 station_embedding_dim: int = 16,
                 pool_station_features: bool = False,
                 price_offset_min: float = -10.0,
                 price_offset_max: float = 10.0):
        super().__init__(
            obs_dim, action_dim, hidden_dims,
            -np.ones(action_dim, dtype=np.float32),
            np.ones(action_dim, dtype=np.float32),
        )
        expected = global_obs_dim + action_dim * station_feature_dim
        if obs_dim != expected:
            raise ValueError(
                f"hierarchical PDN actor expects obs_dim={expected} "
                f"(global={global_obs_dim}, stations={action_dim}x"
                f"{station_feature_dim}), got {obs_dim}"
            )

        # Remove the flat actor modules registered by Actor.__init__.
        del self.trunk
        del self.mean_head
        del self.log_std_head

        self.global_obs_dim = int(global_obs_dim)
        self.station_feature_dim = int(station_feature_dim)
        self.pool_station_features = bool(pool_station_features)
        coordinator_input_dim = global_obs_dim + (
            station_hidden_dim if self.pool_station_features else 0
        )
        self.coordinator = nn.Sequential(
            nn.Linear(coordinator_input_dim, coordinator_dim),
            nn.ReLU(),
            nn.Linear(coordinator_dim, coordinator_dim),
            nn.ReLU(),
        )
        self.station_encoder = nn.Sequential(
            nn.Linear(station_feature_dim, station_hidden_dim),
            nn.ReLU(),
            nn.Linear(station_hidden_dim, station_hidden_dim),
            nn.ReLU(),
        )
        self.station_embedding = nn.Embedding(
            action_dim, station_embedding_dim
        )
        station_input_dim = (
            coordinator_dim + station_hidden_dim + station_embedding_dim
        )
        self.station_mean_head = nn.Sequential(
            nn.Linear(station_input_dim, station_hidden_dim),
            nn.ReLU(),
            nn.Linear(station_hidden_dim, 1),
        )
        self.station_log_std_head = nn.Sequential(
            nn.Linear(station_input_dim, station_hidden_dim),
            nn.ReLU(),
            nn.Linear(station_hidden_dim, 1),
        )
        self.grid_mean_head = nn.Linear(coordinator_dim, 1)
        self.grid_log_std_head = nn.Linear(coordinator_dim, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        for head in (
            self.station_mean_head[-1], self.station_log_std_head[-1],
            self.grid_mean_head, self.grid_log_std_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.normal_(self.station_embedding.weight, std=0.02)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        global_obs = obs[:, :self.global_obs_dim]
        local_obs = obs[:, self.global_obs_dim:].reshape(
            batch_size, self.action_dim, self.station_feature_dim
        )
        local_features = self.station_encoder(local_obs.reshape(
            batch_size * self.action_dim, self.station_feature_dim
        )).reshape(batch_size, self.action_dim, -1)
        coordinator_input = global_obs
        if self.pool_station_features:
            coordinator_input = torch.cat(
                [global_obs, local_features.mean(dim=1)], dim=-1
            )
        context = self.coordinator(coordinator_input)
        context_expanded = context.unsqueeze(1).expand(
            -1, self.action_dim, -1
        )
        station_ids = torch.arange(
            self.action_dim, device=obs.device
        ).unsqueeze(0).expand(batch_size, -1)
        identities = self.station_embedding(station_ids)
        station_input = torch.cat(
            [context_expanded, local_features, identities], dim=-1
        )
        residual_mean = self.station_mean_head(station_input).squeeze(-1)
        residual_log_std = self.station_log_std_head(
            station_input
        ).squeeze(-1)
        mean = self.grid_mean_head(context) + residual_mean
        log_std = self.grid_log_std_head(context) + residual_log_std
        return mean, torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)


def build_pdn_actor(obs_dim: int, action_dim: int,
                    hidden_dims: Tuple[int, ...], config: dict) -> Actor:
    """Construct the configured PDN actor while preserving flat defaults."""
    sac = config.get('sac', {})
    action = config.get('action', config.get('action_space', {}))
    actor_type = str(sac.get('pdn_actor_type', 'flat')).lower()
    pdn_hidden_dims = tuple(
        int(value)
        for value in sac.get('pdn_actor_hidden_dims', hidden_dims)
    )
    common = dict(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=pdn_hidden_dims,
        price_offset_min=action.get('price_offset_min', -10.0),
        price_offset_max=action.get('price_offset_max', 10.0),
    )
    if actor_type == 'hierarchical_station':
        return HierarchicalPDNActor(
            **common,
            global_obs_dim=int(sac.get('pdn_global_obs_dim', 5)),
            station_feature_dim=int(
                sac.get('pdn_station_feature_dim', 3)
            ),
            coordinator_dim=int(sac.get('pdn_coordinator_dim', 128)),
            station_hidden_dim=int(
                sac.get('pdn_station_hidden_dim', 64)
            ),
            station_embedding_dim=int(
                sac.get('pdn_station_embedding_dim', 16)
            ),
            pool_station_features=bool(
                sac.get('pdn_pool_station_features', False)
            ),
        )
    if actor_type != 'flat':
        raise ValueError(f"Unknown sac.pdn_actor_type={actor_type!r}")
    return PDNActor(**common)
