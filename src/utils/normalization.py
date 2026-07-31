"""
Normalization utilities for state observation.
Implements running mean and standard deviation normalization.
"""

import numpy as np
from typing import Optional, Tuple


class RunningMeanStd:
    """
    Computes running mean and standard deviation.
    Uses Welford's online algorithm for numerical stability.
    """
    
    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-8):
        """
        Initialize running statistics.
        
        Args:
            shape: Shape of the data
            epsilon: Small constant for numerical stability
        """
        self.shape = shape
        self.epsilon = epsilon
        
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon  # Small initial count to avoid division by zero
    
    def update(self, x: np.ndarray) -> None:
        """
        Update running statistics with new batch of data.
        
        Args:
            x: New data batch, shape (batch_size, *shape) or shape
        """
        if x.ndim == len(self.shape):
            x = x.reshape(1, *self.shape)
        
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        
        self._update_from_moments(batch_mean, batch_var, batch_count)
    
    def _update_from_moments(self, batch_mean: np.ndarray, 
                             batch_var: np.ndarray, 
                             batch_count: int) -> None:
        """
        Update statistics from batch moments using parallel algorithm.
        """
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        # New mean
        new_mean = self.mean + delta * batch_count / total_count
        
        # New variance (using parallel algorithm)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / total_count
        new_var = m2 / total_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = total_count
    
    def normalize(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        """
        Normalize data using running statistics.
        
        Args:
            x: Data to normalize
            update: Whether to update running statistics
            
        Returns:
            Normalized data
        """
        if update:
            self.update(x)
        
        return (x - self.mean) / np.sqrt(self.var + self.epsilon)
    
    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """
        Denormalize data using running statistics.
        
        Args:
            x: Normalized data
            
        Returns:
            Denormalized data
        """
        return x * np.sqrt(self.var + self.epsilon) + self.mean
    
    def get_state(self) -> dict:
        """Get current state for saving"""
        return {
            'mean': self.mean.copy(),
            'var': self.var.copy(),
            'count': self.count
        }
    
    def set_state(self, state: dict) -> None:
        """Set state from saved data"""
        self.mean = state['mean']
        self.var = state['var']
        self.count = state['count']


class ObservationNormalizer:
    """
    Normalizer for multi-agent observations.
    Maintains separate running statistics for each agent.
    """
    
    def __init__(self, obs_dims: dict, epsilon: float = 1e-8):
        """
        Initialize observation normalizer.
        
        Args:
            obs_dims: Dictionary mapping agent name to observation dimension
            epsilon: Small constant for numerical stability
        """
        self.normalizers = {}
        for agent_name, dim in obs_dims.items():
            self.normalizers[agent_name] = RunningMeanStd(
                shape=(dim,), epsilon=epsilon
            )
    
    def normalize(self, observations: dict, update: bool = True) -> dict:
        """
        Normalize observations for all agents.
        
        Args:
            observations: Dictionary mapping agent name to observation
            update: Whether to update running statistics
            
        Returns:
            Normalized observations
        """
        normalized = {}
        for agent_name, obs in observations.items():
            if agent_name in self.normalizers:
                normalized[agent_name] = self.normalizers[agent_name].normalize(
                    obs, update=update
                )
            else:
                normalized[agent_name] = obs
        return normalized
    
    def get_state(self) -> dict:
        """Get current state for saving"""
        return {
            name: norm.get_state() 
            for name, norm in self.normalizers.items()
        }
    
    def set_state(self, state: dict) -> None:
        """Set state from saved data"""
        for name, norm_state in state.items():
            if name in self.normalizers:
                self.normalizers[name].set_state(norm_state)
