"""
Reward scaling utilities for stable SAC training.
"""

import numpy as np
from typing import Optional


class RewardScaler:
    """
    Scales rewards to a target range for stable training.
    Supports: 'constant' (recommended), 'fixed', 'adaptive', 'running'.
    """
    
    def __init__(self, 
                 target_min: float = -50.0, 
                 target_max: float = 50.0,
                 method: str = 'constant',
                 window_size: int = 1000,
                 scale_factor: float = 100.0):
        """
        Initialize reward scaler.
        
        Args:
            target_min: Minimum target reward (unused for 'constant' method)
            target_max: Maximum target reward (unused for 'constant' method)
            method: 'constant' divides by scale_factor (recommended for multi-agent),
                    'adaptive' uses lifetime min/max (NOT recommended: one-way ratchet),
                    'running' uses recent window z-score,
                    'fixed' uses manually-set min/max range.
            window_size: Window size for running statistics
            scale_factor: Divisor for 'constant' method
        """
        self.target_min = target_min
        self.target_max = target_max
        self.method = method
        self.window_size = window_size
        self.scale_factor = scale_factor
        
        # For adaptive scaling
        self.observed_min = float('inf')
        self.observed_max = float('-inf')
        
        # For running statistics
        self.running_mean = 0.0
        self.running_var = 1.0
        self.count = 0
        self.reward_history = []
        
        # Fixed scaling parameters (to be set manually if using fixed method)
        self.fixed_min: Optional[float] = None
        self.fixed_max: Optional[float] = None
    
    def set_fixed_range(self, min_val: float, max_val: float) -> None:
        """
        Set fixed scaling range.
        
        Args:
            min_val: Minimum expected reward
            max_val: Maximum expected reward
        """
        self.fixed_min = min_val
        self.fixed_max = max_val
    
    def scale(self, reward: float, update: bool = True) -> float:
        """
        Scale reward to target range.
        
        Args:
            reward: Original reward
            update: Whether to update statistics
            
        Returns:
            Scaled reward
        """
        if self.method == 'constant':
            return reward / self.scale_factor
        elif self.method == 'fixed':
            return self._scale_fixed(reward)
        elif self.method == 'adaptive':
            return self._scale_adaptive(reward, update)
        elif self.method == 'running':
            return self._scale_running(reward, update)
        else:
            return reward
    
    def _scale_fixed(self, reward: float) -> float:
        """Scale using fixed range"""
        if self.fixed_min is None or self.fixed_max is None:
            return reward
        
        # Clip to fixed range first
        clipped = np.clip(reward, self.fixed_min, self.fixed_max)
        
        # Scale to target range
        normalized = (clipped - self.fixed_min) / (self.fixed_max - self.fixed_min + 1e-8)
        scaled = normalized * (self.target_max - self.target_min) + self.target_min
        
        return scaled
    
    def _scale_adaptive(self, reward: float, update: bool = True) -> float:
        """Scale using observed min/max"""
        if update:
            self.observed_min = min(self.observed_min, reward)
            self.observed_max = max(self.observed_max, reward)
        
        # Use observed range
        if self.observed_min == self.observed_max:
            return 0.0
        
        normalized = (reward - self.observed_min) / (self.observed_max - self.observed_min + 1e-8)
        scaled = normalized * (self.target_max - self.target_min) + self.target_min
        
        return scaled
    
    def _scale_running(self, reward: float, update: bool = True) -> float:
        """Scale using running mean and variance"""
        if update:
            self.count += 1
            self.reward_history.append(reward)
            
            # Keep only recent history
            if len(self.reward_history) > self.window_size:
                self.reward_history.pop(0)
            
            # Update running statistics
            if len(self.reward_history) >= 2:
                self.running_mean = np.mean(self.reward_history)
                self.running_var = np.var(self.reward_history) + 1e-8
        
        # Z-score normalization
        if self.running_var > 0:
            z_score = (reward - self.running_mean) / np.sqrt(self.running_var)
        else:
            z_score = 0.0
        
        # Clip to reasonable range and scale
        z_clipped = np.clip(z_score, -3, 3)
        scaled = z_clipped * (self.target_max - self.target_min) / 6 + \
                 (self.target_max + self.target_min) / 2
        
        return scaled
    
    def scale_batch(self, rewards: np.ndarray, update: bool = True) -> np.ndarray:
        """
        Scale a batch of rewards.
        
        Args:
            rewards: Array of rewards
            update: Whether to update statistics
            
        Returns:
            Scaled rewards
        """
        scaled = np.array([self.scale(r, update=update) for r in rewards])
        return scaled
    
    def get_state(self) -> dict:
        """Get current state for saving"""
        return {
            'observed_min': self.observed_min,
            'observed_max': self.observed_max,
            'running_mean': self.running_mean,
            'running_var': self.running_var,
            'count': self.count,
            'fixed_min': self.fixed_min,
            'fixed_max': self.fixed_max
        }
    
    def set_state(self, state: dict) -> None:
        """Set state from saved data"""
        self.observed_min = state['observed_min']
        self.observed_max = state['observed_max']
        self.running_mean = state['running_mean']
        self.running_var = state['running_var']
        self.count = state['count']
        self.fixed_min = state.get('fixed_min')
        self.fixed_max = state.get('fixed_max')
