"""
Replay Buffer for Experience Replay
Stores transitions for off-policy learning.
"""

import numpy as np
import torch
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class Transition:
    """Single transition in replay buffer"""
    pdn_obs: np.ndarray
    tn_obs: np.ndarray
    pdn_action: np.ndarray
    tn_action: np.ndarray
    reward: float
    next_pdn_obs: np.ndarray
    next_tn_obs: np.ndarray
    done: bool


class ReplayBuffer:
    """
    Experience Replay Buffer for Federated SAC.
    
    Stores transitions with separate observations for PDN and TN agents.
    Supports sliding window sampling to only use recent policy data.
    """
    
    def __init__(self,
                 capacity: int,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 window_size: Optional[int] = None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            window_size: Sliding window size for sampling (None = use all data)
        """
        self.capacity = capacity
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim
        self.window_size = window_size  # Only sample from recent W transitions
        
        # Preallocate storage
        self.pdn_obs = np.zeros((capacity, pdn_obs_dim), dtype=np.float32)
        self.tn_obs = np.zeros((capacity, tn_obs_dim), dtype=np.float32)
        self.pdn_actions = np.zeros((capacity, pdn_action_dim), dtype=np.float32)
        self.tn_actions = np.zeros((capacity, tn_action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        # CMDP terms are stored separately so replayed transitions can be
        # re-evaluated with the *current* dual variables instead of the lambda
        # values that happened to be active when the sample was collected.
        self.base_rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.constraint_v = np.zeros((capacity, 1), dtype=np.float32)
        self.constraint_b = np.zeros((capacity, 1), dtype=np.float32)
        # Per-operator (local) rewards for paper-aligned local-critic training.
        # Default to the shared reward when callers do not provide them.
        self.r_pdn = np.zeros((capacity, 1), dtype=np.float32)
        self.r_tn = np.zeros((capacity, 1), dtype=np.float32)
        self.next_pdn_obs = np.zeros((capacity, pdn_obs_dim), dtype=np.float32)
        self.next_tn_obs = np.zeros((capacity, tn_obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        
        self.ptr = 0
        self.size = 0
    
    def add(self,
            pdn_obs: np.ndarray,
            tn_obs: np.ndarray,
            pdn_action: np.ndarray,
            tn_action: np.ndarray,
            reward: float,
            next_pdn_obs: np.ndarray,
            next_tn_obs: np.ndarray,
            done: bool,
            r_pdn: Optional[float] = None,
            r_tn: Optional[float] = None,
            base_reward: Optional[float] = None,
            constraint_v: float = 0.0,
            constraint_b: float = 0.0) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            pdn_action: PDN action
            tn_action: TN action
            reward: Shared (social-welfare) reward
            next_pdn_obs: Next PDN observation
            next_tn_obs: Next TN observation
            done: Done flag
            r_pdn: Local power-operator reward (defaults to shared reward)
            r_tn: Local transport-operator reward (defaults to shared reward)
            base_reward: Reward before adaptive constraint penalties
            constraint_v: Normalized voltage constraint cost
            constraint_b: Normalized branch-flow constraint cost
        """
        self.pdn_obs[self.ptr] = pdn_obs
        self.tn_obs[self.ptr] = tn_obs
        self.pdn_actions[self.ptr] = pdn_action
        self.tn_actions[self.ptr] = tn_action
        self.rewards[self.ptr] = reward
        self.base_rewards[self.ptr] = (
            reward if base_reward is None else base_reward
        )
        self.constraint_v[self.ptr] = constraint_v
        self.constraint_b[self.ptr] = constraint_b
        self.r_pdn[self.ptr] = reward if r_pdn is None else r_pdn
        self.r_tn[self.ptr] = reward if r_tn is None else r_tn
        self.next_pdn_obs[self.ptr] = next_pdn_obs
        self.next_tn_obs[self.ptr] = next_tn_obs
        self.dones[self.ptr] = float(done)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def add_transition(self, transition: Transition) -> None:
        """Add a Transition object to the buffer"""
        self.add(
            transition.pdn_obs,
            transition.tn_obs,
            transition.pdn_action,
            transition.tn_action,
            transition.reward,
            transition.next_pdn_obs,
            transition.next_tn_obs,
            transition.done
        )
    
    def sample(self, batch_size: int, 
               device: str = 'cpu') -> Dict[str, torch.Tensor]:
        """
        Sample a batch of transitions.
        
        If window_size is set, only samples from the most recent W transitions
        (sliding window replay). This ensures training uses data from recent policies.
        
        Args:
            batch_size: Number of transitions to sample
            device: Device for tensors
            
        Returns:
            Dictionary of batched tensors
        """
        # Determine valid sampling range
        if self.window_size is not None and self.size > self.window_size:
            # Sliding window: only sample from most recent window_size transitions
            valid_size = self.window_size
            
            # Calculate valid indices (most recent window_size entries)
            # Buffer is circular, so we need to handle wraparound
            if self.size >= self.capacity:
                # Buffer is full, ptr points to oldest entry
                # Valid range is [ptr - window_size, ptr) with wraparound
                start_idx = (self.ptr - valid_size) % self.capacity
                if start_idx < self.ptr:
                    # No wraparound needed
                    valid_indices = np.arange(start_idx, self.ptr)
                else:
                    # Wraparound: indices from start_idx to capacity, then 0 to ptr
                    valid_indices = np.concatenate([
                        np.arange(start_idx, self.capacity),
                        np.arange(0, self.ptr)
                    ])
            else:
                # Buffer not full yet, ptr is at size position
                # Valid range is [size - window_size, size)
                start_idx = max(0, self.size - valid_size)
                valid_indices = np.arange(start_idx, self.size)
            
            # Sample from valid indices
            sampled_positions = np.random.randint(0, len(valid_indices), size=batch_size)
            indices = valid_indices[sampled_positions]
        else:
            # No sliding window or not enough data yet: sample from all
            indices = np.random.randint(0, self.size, size=batch_size)
        
        return {
            'pdn_obs': torch.tensor(self.pdn_obs[indices], device=device),
            'tn_obs': torch.tensor(self.tn_obs[indices], device=device),
            'pdn_action': torch.tensor(self.pdn_actions[indices], device=device),
            'tn_action': torch.tensor(self.tn_actions[indices], device=device),
            'reward': torch.tensor(self.rewards[indices], device=device),
            'base_reward': torch.tensor(
                self.base_rewards[indices], device=device
            ),
            'constraint_v': torch.tensor(
                self.constraint_v[indices], device=device
            ),
            'constraint_b': torch.tensor(
                self.constraint_b[indices], device=device
            ),
            'r_pdn': torch.tensor(self.r_pdn[indices], device=device),
            'r_tn': torch.tensor(self.r_tn[indices], device=device),
            'next_pdn_obs': torch.tensor(self.next_pdn_obs[indices], device=device),
            'next_tn_obs': torch.tensor(self.next_tn_obs[indices], device=device),
            'done': torch.tensor(self.dones[indices], device=device)
        }
    
    def __len__(self) -> int:
        """Return current size of buffer"""
        return self.size
    
    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples"""
        return self.size >= min_size
    
    def clear(self) -> None:
        """Clear the buffer"""
        self.ptr = 0
        self.size = 0
    
    def save(self, path: str) -> None:
        """Save buffer to file"""
        np.savez(
            path,
            pdn_obs=self.pdn_obs[:self.size],
            tn_obs=self.tn_obs[:self.size],
            pdn_actions=self.pdn_actions[:self.size],
            tn_actions=self.tn_actions[:self.size],
            rewards=self.rewards[:self.size],
            base_rewards=self.base_rewards[:self.size],
            constraint_v=self.constraint_v[:self.size],
            constraint_b=self.constraint_b[:self.size],
            r_pdn=self.r_pdn[:self.size],
            r_tn=self.r_tn[:self.size],
            next_pdn_obs=self.next_pdn_obs[:self.size],
            next_tn_obs=self.next_tn_obs[:self.size],
            dones=self.dones[:self.size],
            ptr=self.ptr,
            size=self.size
        )
    
    def load(self, path: str) -> None:
        """Load buffer from file"""
        data = np.load(path)
        size = int(data['size'])
        
        self.pdn_obs[:size] = data['pdn_obs']
        self.tn_obs[:size] = data['tn_obs']
        self.pdn_actions[:size] = data['pdn_actions']
        self.tn_actions[:size] = data['tn_actions']
        self.rewards[:size] = data['rewards']
        if 'base_rewards' in data:
            self.base_rewards[:size] = data['base_rewards']
            self.constraint_v[:size] = data['constraint_v']
            self.constraint_b[:size] = data['constraint_b']
        else:
            self.base_rewards[:size] = data['rewards']
            self.constraint_v[:size] = 0.0
            self.constraint_b[:size] = 0.0
        if 'r_pdn' in data:
            self.r_pdn[:size] = data['r_pdn']
            self.r_tn[:size] = data['r_tn']
        else:
            self.r_pdn[:size] = data['rewards']
            self.r_tn[:size] = data['rewards']
        self.next_pdn_obs[:size] = data['next_pdn_obs']
        self.next_tn_obs[:size] = data['next_tn_obs']
        self.dones[:size] = data['dones']
        self.ptr = int(data['ptr'])
        self.size = size


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer.
    
    Samples transitions based on TD-error priority.
    """
    
    def __init__(self,
                 capacity: int,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int,
                 alpha: float = 0.6,
                 beta_start: float = 0.4,
                 beta_frames: int = 100000):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum buffer size
            pdn_obs_dim: PDN observation dimension
            tn_obs_dim: TN observation dimension
            pdn_action_dim: PDN action dimension
            tn_action_dim: TN action dimension
            alpha: Priority exponent
            beta_start: Initial importance sampling weight
            beta_frames: Frames to anneal beta
        """
        super().__init__(capacity, pdn_obs_dim, tn_obs_dim, 
                         pdn_action_dim, tn_action_dim)
        
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        
        # Priority storage
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.max_priority = 1.0
    
    @property
    def beta(self) -> float:
        """Current beta value for importance sampling"""
        return min(1.0, self.beta_start + (1.0 - self.beta_start) * 
                   self.frame / self.beta_frames)
    
    def add(self, *args, **kwargs) -> None:
        """Add transition with max priority"""
        idx = self.ptr
        super().add(*args, **kwargs)
        self.priorities[idx] = self.max_priority
    
    def sample(self, batch_size: int, 
               device: str = 'cpu') -> Tuple[Dict[str, torch.Tensor], 
                                              np.ndarray, np.ndarray]:
        """
        Sample a batch with priorities.
        
        Returns:
            batch: Dictionary of batched tensors
            indices: Sampled indices
            weights: Importance sampling weights
        """
        self.frame += 1
        
        # Calculate sampling probabilities
        probs = self.priorities[:self.size] ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(self.size, size=batch_size, 
                                   replace=False, p=probs)
        
        # Calculate importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        batch = {
            'pdn_obs': torch.tensor(self.pdn_obs[indices], device=device),
            'tn_obs': torch.tensor(self.tn_obs[indices], device=device),
            'pdn_action': torch.tensor(self.pdn_actions[indices], device=device),
            'tn_action': torch.tensor(self.tn_actions[indices], device=device),
            'reward': torch.tensor(self.rewards[indices], device=device),
            'r_pdn': torch.tensor(self.r_pdn[indices], device=device),
            'r_tn': torch.tensor(self.r_tn[indices], device=device),
            'next_pdn_obs': torch.tensor(self.next_pdn_obs[indices], device=device),
            'next_tn_obs': torch.tensor(self.next_tn_obs[indices], device=device),
            'done': torch.tensor(self.dones[indices], device=device)
        }
        
        return batch, indices, torch.tensor(weights, device=device, dtype=torch.float32)
    
    def update_priorities(self, indices: np.ndarray, 
                          priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.
        
        Args:
            indices: Indices of transitions
            priorities: New priority values
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6
            self.max_priority = max(self.max_priority, priority)
