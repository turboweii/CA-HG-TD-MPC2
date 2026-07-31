"""
Independent SAC Trainer for Decoupled Operation
Each agent operates independently with its own reward function.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
import copy
import os

from ..environment.coupled_env import CoupledEnvironment
from ..models.actor import PDNActor, TNActor, build_pdn_actor
from ..models.critic_ctde import IndependentCritic
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from ..utils.lagrangian import LagrangianManager


class IndependentReplayBuffer:
    """Replay buffer for independent agent with sliding window support"""
    
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, 
                 window_size: Optional[int] = None):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.window_size = window_size  # Sliding window for recent data
        
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        
        self.ptr = 0
        self.size = 0
    
    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int, device: str = 'cpu') -> dict:
        # Sliding window: only sample from recent data
        if self.window_size is not None and self.size > self.window_size:
            valid_size = self.window_size
            if self.size >= self.capacity:
                start_idx = (self.ptr - valid_size) % self.capacity
                if start_idx < self.ptr:
                    valid_indices = np.arange(start_idx, self.ptr)
                else:
                    valid_indices = np.concatenate([
                        np.arange(start_idx, self.capacity),
                        np.arange(0, self.ptr)
                    ])
            else:
                start_idx = max(0, self.size - valid_size)
                valid_indices = np.arange(start_idx, self.size)
            
            sampled_positions = np.random.randint(0, len(valid_indices), size=batch_size)
            indices = valid_indices[sampled_positions]
        else:
            indices = np.random.randint(0, self.size, size=batch_size)
        
        return {
            'obs': torch.tensor(self.obs[indices], device=device),
            'action': torch.tensor(self.action[indices], device=device),
            'reward': torch.tensor(self.reward[indices], device=device),
            'next_obs': torch.tensor(self.next_obs[indices], device=device),
            'done': torch.tensor(self.done[indices], device=device)
        }
    
    def is_ready(self, batch_size: int) -> bool:
        return self.size >= batch_size


class IndependentSACAgent:
    """
    Single SAC agent for independent operation.
    Supports TD3-style delayed policy update and sliding window replay.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 action_low: np.ndarray,
                 action_high: np.ndarray,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 alpha_lr: float = 3e-4,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 target_entropy: Optional[float] = None,
                 auto_alpha: bool = True,
                 buffer_size: int = 100000,
                 window_size: Optional[int] = None,
                 policy_delay: int = 1,
                 use_gradient_clipping: bool = True,
                 max_grad_norm: float = 10.0,
                 device: str = 'cpu',
                 name: str = 'agent',
                 actor: Optional[torch.nn.Module] = None):
        """Initialize independent SAC agent"""
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.name = name
        self.action_dim = action_dim
        
        # TD3-style delayed policy update
        self.policy_delay = policy_delay
        self.update_counter = 0
        
        # Gradient clipping
        self.use_gradient_clipping = use_gradient_clipping
        self.max_grad_norm = max_grad_norm
        
        # Create actor (use the injected actor if provided, else flat default).
        from ..models.actor import Actor
        self.actor = (
            actor if actor is not None
            else Actor(obs_dim, action_dim, hidden_dims, action_low, action_high)
        ).to(self.device)
        
        # Create critic
        self.critic = IndependentCritic(obs_dim, action_dim, hidden_dims).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # Entropy temperature
        self.auto_alpha = auto_alpha
        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy
        
        if auto_alpha:
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = 0.2
        
        # Replay buffer with sliding window support
        self.buffer = IndependentReplayBuffer(buffer_size, obs_dim, action_dim, window_size)
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Get action from actor"""
        return self.actor.get_action(obs, deterministic)
    
    def random_action(self) -> np.ndarray:
        """Get random action"""
        return np.random.uniform(
            self.actor.action_low.cpu().numpy(),
            self.actor.action_high.cpu().numpy()
        )
    
    def add_experience(self, obs, action, reward, next_obs, done):
        """Add experience to buffer"""
        self.buffer.add(obs, action, reward, next_obs, done)
    
    def update(self, batch_size: int) -> dict:
        """Perform one update step with TD3-style delayed policy update"""
        if not self.buffer.is_ready(batch_size):
            return {}
        
        self.update_counter += 1
        batch = self.buffer.sample(batch_size, device=str(self.device))
        
        obs = batch['obs']
        action = batch['action']
        reward = batch['reward']
        next_obs = batch['next_obs']
        done = batch['done']
        
        # Always update critic
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_obs)
            next_q = self.critic_target.min_q(next_obs, next_action)
            target_q = reward + self.gamma * (1 - done) * (
                next_q - self.alpha * next_log_prob.unsqueeze(-1)
            )
        
        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # Gradient clipping for critic
        if self.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), 
                max_norm=self.max_grad_norm
            )
        
        self.critic_optimizer.step()
        
        # Delayed policy update: only update actor every policy_delay steps
        actor_loss_val = 0.0
        alpha_loss_val = 0.0
        
        if self.update_counter % self.policy_delay == 0:
            # Update actor
            new_action, log_prob, _ = self.actor.sample(obs)
            q1_new, q2_new = self.critic(obs, new_action)
            min_q = torch.min(q1_new, q2_new)
            
            actor_loss = (self.alpha * log_prob.unsqueeze(-1) - min_q).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            
            # Gradient clipping for actor
            if self.use_gradient_clipping:
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 
                    max_norm=self.max_grad_norm
                )
            
            self.actor_optimizer.step()
            actor_loss_val = actor_loss.item()
            
            # Update alpha
            if self.auto_alpha:
                alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
                
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                
                self.alpha = self.log_alpha.exp().item()
                alpha_loss_val = alpha_loss.item()
            
            # Soft update target (only when actor is updated)
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
        
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss_val,
            'alpha': self.alpha
        }
    
    def get_state_dict(self) -> dict:
        """Get state dict for saving"""
        state = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }
        if self.auto_alpha:
            state['log_alpha'] = self.log_alpha.item()
            state['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        return state
    
    def load_state_dict(self, state: dict):
        """Load state dict"""
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.critic_target.load_state_dict(state['critic_target'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        if self.auto_alpha and 'log_alpha' in state:
            self.log_alpha.data.fill_(state['log_alpha'])
            self.alpha = self.log_alpha.exp().item()
            self.alpha_optimizer.load_state_dict(state['alpha_optimizer'])


class IndependentSACTrainer:
    """
    Independent SAC Trainer for decoupled operation.
    
    Each agent (PDN and TN) operates independently with its own:
    - Critic (local information only)
    - Reward function (individual objectives)
    - Replay buffer
    
    The physical coupling still exists in the environment.
    """
    
    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 device: str = 'cpu',
                 log_dir: Optional[str] = None):
        """Initialize independent SAC trainer"""
        self.env = env
        self.config = config or self._default_config()
        self.device = torch.device(device)
        self.log_dir = log_dir
        
        # Load configuration
        self._load_config()
        
        # Get environment dimensions
        self.pdn_obs_dim = env.get_pdn_observation_dim()
        self.tn_obs_dim = env.get_tn_observation_dim()
        self.pdn_action_dim = env.get_pdn_action_dim()
        self.tn_action_dim = env.get_tn_action_dim()
        
        # Create independent agents with stability features
        self.pdn_agent = IndependentSACAgent(
            self.pdn_obs_dim, self.pdn_action_dim,
            # IMPORTANT: policy/env action interface uses normalized actions in [-1, 1]
            action_low=-np.ones(self.pdn_action_dim, dtype=np.float32),
            action_high=np.ones(self.pdn_action_dim, dtype=np.float32),
            hidden_dims=self.hidden_dims,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            alpha_lr=self.alpha_lr,
            gamma=self.gamma,
            tau=self.tau,
            target_entropy=-self.pdn_action_dim,  # SAC standard: -|A| (was +|A|, caused alpha to diverge to 1e20)
            auto_alpha=self.auto_alpha,
            buffer_size=self.buffer_size,
            window_size=self.window_size,  # Sliding window replay
            policy_delay=self.policy_delay,  # TD3-style delayed policy update
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            device=device,
            name='pdn',
            actor=build_pdn_actor(
                self.pdn_obs_dim, self.pdn_action_dim,
                self.hidden_dims, self.config
            ),
        )
        
        self.tn_agent = IndependentSACAgent(
            self.tn_obs_dim, self.tn_action_dim,
            # IMPORTANT: policy/env action interface uses normalized actions in [-1, 1]
            action_low=-np.ones(self.tn_action_dim, dtype=np.float32),
            action_high=np.ones(self.tn_action_dim, dtype=np.float32),
            hidden_dims=self.hidden_dims,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            alpha_lr=self.alpha_lr,
            gamma=self.gamma,
            tau=self.tau,
            target_entropy=-self.tn_action_dim,  # SAC standard: -|A| (was +|A|, caused alpha to diverge to 1e20)
            auto_alpha=self.auto_alpha,
            buffer_size=self.buffer_size,
            window_size=self.window_size,  # Sliding window replay
            policy_delay=self.policy_delay,  # TD3-style delayed policy update
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            device=device,
            name='tn'
        )
        
        # Learning rate schedulers
        if self.use_lr_scheduler:
            from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
            
            if self.lr_scheduler_type == 'step':
                # Step decay for both agents
                self.pdn_actor_scheduler = StepLR(
                    self.pdn_agent.actor_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                self.pdn_critic_scheduler = StepLR(
                    self.pdn_agent.critic_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                self.tn_actor_scheduler = StepLR(
                    self.tn_agent.actor_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                self.tn_critic_scheduler = StepLR(
                    self.tn_agent.critic_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                if self.auto_alpha:
                    self.pdn_alpha_scheduler = StepLR(
                        self.pdn_agent.alpha_optimizer,
                        step_size=self.lr_step_size,
                        gamma=self.lr_gamma
                    )
                    self.tn_alpha_scheduler = StepLR(
                        self.tn_agent.alpha_optimizer,
                        step_size=self.lr_step_size,
                        gamma=self.lr_gamma
                    )
            elif self.lr_scheduler_type == 'exponential':
                # Exponential decay
                self.pdn_actor_scheduler = ExponentialLR(
                    self.pdn_agent.actor_optimizer,
                    gamma=self.lr_decay_rate
                )
                self.pdn_critic_scheduler = ExponentialLR(
                    self.pdn_agent.critic_optimizer,
                    gamma=self.lr_decay_rate
                )
                self.tn_actor_scheduler = ExponentialLR(
                    self.tn_agent.actor_optimizer,
                    gamma=self.lr_decay_rate
                )
                self.tn_critic_scheduler = ExponentialLR(
                    self.tn_agent.critic_optimizer,
                    gamma=self.lr_decay_rate
                )
                if self.auto_alpha:
                    self.pdn_alpha_scheduler = ExponentialLR(
                        self.pdn_agent.alpha_optimizer,
                        gamma=self.lr_decay_rate
                    )
                    self.tn_alpha_scheduler = ExponentialLR(
                        self.tn_agent.alpha_optimizer,
                        gamma=self.lr_decay_rate
                    )
            elif self.lr_scheduler_type == 'cosine':
                # Cosine annealing
                self.pdn_actor_scheduler = CosineAnnealingLR(
                    self.pdn_agent.actor_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                self.pdn_critic_scheduler = CosineAnnealingLR(
                    self.pdn_agent.critic_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                self.tn_actor_scheduler = CosineAnnealingLR(
                    self.tn_agent.actor_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                self.tn_critic_scheduler = CosineAnnealingLR(
                    self.tn_agent.critic_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                if self.auto_alpha:
                    self.pdn_alpha_scheduler = CosineAnnealingLR(
                        self.pdn_agent.alpha_optimizer,
                        T_max=self.num_episodes,
                        eta_min=self.min_lr
                    )
                    self.tn_alpha_scheduler = CosineAnnealingLR(
                        self.tn_agent.alpha_optimizer,
                        T_max=self.num_episodes,
                        eta_min=self.min_lr
                    )
            else:
                raise ValueError(f"Unknown lr_scheduler_type: {self.lr_scheduler_type}")
        else:
            self.pdn_actor_scheduler = None
            self.pdn_critic_scheduler = None
            self.tn_actor_scheduler = None
            self.tn_critic_scheduler = None
            self.pdn_alpha_scheduler = None
            self.tn_alpha_scheduler = None
        
        # Normalization
        self.obs_normalizer = ObservationNormalizer({
            'pdn': self.pdn_obs_dim,
            'tn': self.tn_obs_dim
        })
        
        reward_scale_factor = self.config.get('normalization', {}).get(
            'reward_scale_factor', 100.0)
        shared_scaler = RewardScaler(method='constant',
                                     scale_factor=reward_scale_factor)
        self.pdn_reward_scaler = shared_scaler
        self.tn_reward_scaler  = shared_scaler
        
        # Lagrangian constraint manager (CMDP: voltage + branch-flow), off-policy API.
        lag_cfg = self.config.get('lagrangian', {})
        self.use_lagrangian = lag_cfg.get('enabled', False)
        if self.use_lagrangian:
            reward_cfg = self.config.get('reward', {})
            v_coef = reward_cfg.get('voltage_penalty_coef', 1.0)
            self.lagrangian = LagrangianManager(
                lambda_v_init=lag_cfg.get('lambda_v_init', 1.0),
                lambda_b_init=lag_cfg.get('lambda_b_init', 1.0),
                dual_lr=lag_cfg.get('dual_lr', 0.05),
                lambda_max=lag_cfg.get('lambda_max', 500.0),
                c_v_scale=lag_cfg.get('c_v_scale', 10000.0),
                c_b_scale=lag_cfg.get('c_b_scale', 10.0),
                voltage_penalty_coef=v_coef,
                branch_measure_scale=lag_cfg.get('branch_measure_scale', 100.0),
                branch_reward_coef=reward_cfg.get('branch_violation_coef', 0.0),
                budget_v=lag_cfg.get('budget_v', 0.0),
                budget_b=lag_cfg.get('budget_b', 0.0),
            )
        
        # Training state
        self.total_steps = 0
        self.total_episodes = 0
        self.training_info: List[dict] = []
    
    def _default_config(self) -> dict:
        """Get default training configuration"""
        return {
            'training': {
                'episodes': 1500,
                'episode_length': 96,  # 96 steps per day (15-min resolution)
                'batch_size': 64,
                'buffer_size': 200000,
                'warmup_steps': 20000,
                'gradient_steps': 2,
                'eval_interval': 10,
                'save_interval': 500,
            },
            'sac': {
                'actor_lr': 3e-4,
                'critic_lr': 3e-4,
                'alpha_lr': 3e-4,
                'gamma': 0.99,
                'tau': 0.005,
                'hidden_dims': [256, 256],
                'auto_alpha': True,
            },
            'normalization': {
                'reward_scale_min': -1.0,
                'reward_scale_max': 1.0,
            },
            'action_space': {
                'price_offset_min': -10.0,
                'price_offset_max': 10.0,
                'toll_min': 0.0,
                'toll_max': 5.0,
            }
        }
    
    def _load_config(self):
        """Load configuration parameters"""
        training = self.config.get('training', {})
        sac = self.config.get('sac', {})
        norm = self.config.get('normalization', {})
        action = self.config.get('action_space', {})
        
        # Gradient clipping parameters
        self.use_gradient_clipping = sac.get('use_gradient_clipping', True)
        self.max_grad_norm = sac.get('max_grad_norm', 10.0)
        
        # Training parameters
        self.num_episodes = training.get('episodes', 1500)
        self.episode_length = training.get('episode_length', 96)  # 15-min resolution
        self.batch_size = training.get('batch_size', 64)
        self.buffer_size = training.get('buffer_size', 100000)
        self.warmup_steps = training.get('warmup_steps', 10000)
        self.gradient_steps = training.get('gradient_steps', 2)
        self.eval_interval = training.get('eval_interval', 10)
        self.save_interval = training.get('save_interval', 500)
        
        # Sliding window replay
        self.use_sliding_window = training.get('use_sliding_window', False)
        if self.use_sliding_window:
            self.window_size = training.get('replay_window_size', 200000)
        else:
            self.window_size = None
        
        # TD3-style delayed policy update
        self.use_policy_delay = sac.get('use_policy_delay', False)
        if self.use_policy_delay:
            self.policy_delay = sac.get('policy_delay', 2)
        else:
            self.policy_delay = 1
        
        # SAC parameters
        self.actor_lr = sac.get('actor_lr', 3e-4)
        self.critic_lr = sac.get('critic_lr', 3e-4)
        self.alpha_lr = sac.get('alpha_lr', 3e-4)
        self.gamma = sac.get('gamma', 0.99)
        self.tau = sac.get('tau', 0.005)
        self.hidden_dims = tuple(sac.get('hidden_dims', [256, 256]))
        self.auto_alpha = sac.get('auto_alpha', True)
        
        # Learning rate scheduler parameters
        self.use_lr_scheduler = sac.get('use_lr_scheduler', False)
        self.lr_scheduler_type = sac.get('lr_scheduler_type', 'step')
        self.lr_step_size = sac.get('lr_step_size', 500)
        self.lr_gamma = sac.get('lr_gamma', 0.5)
        self.lr_decay_start = sac.get('lr_decay_start', 800)
        self.lr_decay_rate = sac.get('lr_decay_rate', 0.9995)
        self.min_lr = sac.get('min_lr', 1e-5)
        
        # Normalization
        self.reward_scale_min = norm.get('reward_scale_min', -1.0)
        self.reward_scale_max = norm.get('reward_scale_max', 1.0)
        
        # Action space
        self.price_offset_min = action.get('price_offset_min', -10.0)
        self.price_offset_max = action.get('price_offset_max', 10.0)
        self.toll_min = action.get('toll_min', 0.0)
        self.toll_max = action.get('toll_max', 5.0)
        
        # Reward formulation (must match env for fair comparison)
        reward = self.config.get('reward', {})
        self.reward_formulation = reward.get('formulation', 'legacy')
    
    def _normalize_observations(self, pdn_obs: np.ndarray, 
                                 tn_obs: np.ndarray,
                                 update: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize observations"""
        normalized = self.obs_normalizer.normalize(
            {'pdn': pdn_obs, 'tn': tn_obs},
            update=update
        )
        return normalized['pdn'], normalized['tn']
    
    def _compute_independent_rewards(self, info: dict,
                                      global_reward: float = 0.0) -> Tuple[float, float]:
        """
        Compute independent rewards for each agent.
        
        Legacy mode: both agents receive the SAME global social welfare R
            (the env step() return value). This ensures a fair comparison
            with CTDE/VFL which also train on global R.
        Operator-split mode: each agent receives its own profit objective
            (r_pdn for IPSO, r_tn for ITSO).
        """
        if self.reward_formulation == 'operator_split':
            rc = info.get('reward_components', {})
            if 'r_pdn' in rc and 'r_tn' in rc:
                return rc['r_pdn'], rc['r_tn']

        return global_reward, global_reward
    
    def train(self, num_episodes: Optional[int] = None, 
              show_progress: bool = True) -> List[dict]:
        """Train both agents independently"""
        if num_episodes is None:
            num_episodes = self.num_episodes
        
        print(f"\n{'='*60}")
        print("Starting Independent SAC Training (Decoupled Operation)")
        print(f"Total Episodes: {num_episodes}")
        print(f"Episode Length: {self.episode_length}")
        print(f"Warmup Steps: {self.warmup_steps}")
        print(f"Batch Size: {self.batch_size}")
        print(f"Lagrangian CMDP: {self.use_lagrangian}")
        if self.use_lagrangian:
            print(f"  λ_V init={self.lagrangian.lambda_v:.1f}, "
                  f"λ_B init={self.lagrangian.lambda_b:.1f}, "
                  f"dual_lr={self.lagrangian.dual_lr}")
        print(f"{'='*60}")
        
        episode_iterator = range(num_episodes)
        if show_progress:
            episode_iterator = tqdm(episode_iterator, desc="Independent Training")
        
        for episode in episode_iterator:
            episode_info = self._run_episode(
                is_warmup=(self.total_steps < self.warmup_steps)
            )
            
            self.training_info.append(episode_info)
            self.total_episodes += 1
            
            # Learning rate decay (after warmup and starting from lr_decay_start)
            if (episode + 1) >= self.lr_decay_start and self.use_lr_scheduler:
                # Apply scheduler step for both agents
                if self.pdn_actor_scheduler:
                    self.pdn_actor_scheduler.step()
                    self.pdn_critic_scheduler.step()
                    self.tn_actor_scheduler.step()
                    self.tn_critic_scheduler.step()
                    if self.auto_alpha:
                        self.pdn_alpha_scheduler.step()
                        self.tn_alpha_scheduler.step()
                    
                    # Ensure learning rates don't go below minimum
                    for param_group in self.pdn_agent.actor_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    for param_group in self.pdn_agent.critic_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    for param_group in self.tn_agent.actor_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    for param_group in self.tn_agent.critic_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    if self.auto_alpha:
                        for param_group in self.pdn_agent.alpha_optimizer.param_groups:
                            param_group['lr'] = max(param_group['lr'], self.min_lr)
                        for param_group in self.tn_agent.alpha_optimizer.param_groups:
                            param_group['lr'] = max(param_group['lr'], self.min_lr)
            
            # Evaluation
            if (episode + 1) % self.eval_interval == 0:
                eval_info = self.evaluate()
                if show_progress:
                    msg = (f"Episode {episode + 1}: "
                           f"Social Return={eval_info['social_return']:.2f}, "
                           f"PDN Return={eval_info['pdn_return']:.2f}, "
                           f"TN Return={eval_info['tn_return']:.2f}")
                    if self.use_lagrangian and (episode + 1) % 50 == 0:
                        msg += (f" | λ_V={episode_info.get('lambda_v',0):.1f}"
                                f" λ_B={episode_info.get('lambda_b',0):.1f}")
                    tqdm.write(msg)
            
            # Save checkpoint
            if self.log_dir and (episode + 1) % self.save_interval == 0:
                self.save_checkpoint(os.path.join(
                    self.log_dir, f"checkpoint_{episode + 1}.pt"
                ))
        
        return self.training_info
    
    def _run_episode(self, is_warmup: bool = False) -> dict:
        """Run one training episode"""
        pdn_obs, tn_obs = self.env.reset()
        
        # Normalize observations (will also update running stats)
        pdn_obs_norm, tn_obs_norm = self._normalize_observations(pdn_obs, tn_obs, update=True)
        
        episode_info = {
            'social_rewards': [],
            'pdn_rewards': [],
            'tn_rewards': [],
            'pdn_critic_losses': [],
            'pdn_actor_losses': [],
            'tn_critic_losses': [],
            'tn_actor_losses': [],
            'pdn_alphas': [],
            'tn_alphas': [],
            'charging_revenues': [],
            'local_gen_costs': [],
            'grid_purchase_costs': [],
            'congestion_costs': [],
            'carbon_costs': [],
            'voltage_violations': [],
            'branch_violations': [],
        }
        
        social_reward_total = 0.0
        pdn_reward_total = 0.0
        tn_reward_total = 0.0
        
        for step in range(self.episode_length):
            # Get actions
            if is_warmup:
                pdn_action = self.pdn_agent.random_action()
                tn_action = self.tn_agent.random_action()
            else:
                pdn_action = self.pdn_agent.get_action(pdn_obs_norm, deterministic=False)
                tn_action = self.tn_agent.get_action(tn_obs_norm, deterministic=False)
            
            # Step environment (still coupled physically)
            next_pdn_obs, next_tn_obs, social_reward, done, info = self.env.step(
                pdn_action, tn_action
            )
            
            # Compute independent rewards
            pdn_reward, tn_reward = self._compute_independent_rewards(
                info, global_reward=social_reward)
            
            # Lagrangian constraint adjustment (grid constraints → PDN reward).
            # transition_terms(record=True) feeds the per-episode constraint
            # accumulators for dual ascent; apply_current_multipliers re-imposes
            # the live dual variables on the PDN reward.
            if self.use_lagrangian:
                rc = info.get('reward_components', {})
                v_viol = float(rc.get('voltage_violation', 0.0))
                b_viol = float(rc.get('branch_violation', 0.0))
                base_reward, c_v_step, c_b_step = (
                    self.lagrangian.transition_terms(
                        pdn_reward, v_viol, b_viol, record=True
                    )
                )
                pdn_reward = self.lagrangian.apply_current_multipliers(
                    base_reward, c_v_step, c_b_step
                )

            # Scale rewards
            pdn_reward_scaled = self.pdn_reward_scaler.scale(pdn_reward)
            tn_reward_scaled = self.tn_reward_scaler.scale(tn_reward)
            
            social_reward_total += social_reward
            pdn_reward_total += pdn_reward
            tn_reward_total += tn_reward
            
            # Normalize next observations
            next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                next_pdn_obs, next_tn_obs
            )
            
            # Store experiences (each agent stores its own)
            self.pdn_agent.add_experience(
                pdn_obs_norm, pdn_action, pdn_reward_scaled, next_pdn_obs_norm, done
            )
            self.tn_agent.add_experience(
                tn_obs_norm, tn_action, tn_reward_scaled, next_tn_obs_norm, done
            )
            
            self.total_steps += 1
            
            # Training updates
            if not is_warmup:
                for _ in range(self.gradient_steps):
                    # Update PDN agent
                    pdn_update = self.pdn_agent.update(self.batch_size)
                    if pdn_update:
                        episode_info['pdn_critic_losses'].append(pdn_update.get('critic_loss', 0))
                        episode_info['pdn_actor_losses'].append(pdn_update.get('actor_loss', 0))
                        episode_info['pdn_alphas'].append(pdn_update.get('alpha', 0))
                    
                    # Update TN agent
                    tn_update = self.tn_agent.update(self.batch_size)
                    if tn_update:
                        episode_info['tn_critic_losses'].append(tn_update.get('critic_loss', 0))
                        episode_info['tn_actor_losses'].append(tn_update.get('actor_loss', 0))
                        episode_info['tn_alphas'].append(tn_update.get('alpha', 0))
            
            # Record info
            episode_info['social_rewards'].append(social_reward)
            episode_info['pdn_rewards'].append(pdn_reward)
            episode_info['tn_rewards'].append(tn_reward)
            
            rc = info.get('reward_components', {})
            episode_info['charging_revenues'].append(rc.get('charging_revenue', 0))
            episode_info['local_gen_costs'].append(rc.get('local_gen_cost', 0))
            episode_info['grid_purchase_costs'].append(rc.get('grid_purchase_cost', 0))
            episode_info['congestion_costs'].append(rc.get('congestion_cost', 0))
            episode_info['carbon_costs'].append(rc.get('carbon_cost', 0))
            episode_info['voltage_violations'].append(rc.get('voltage_violation', 0))
            episode_info['branch_violations'].append(rc.get('branch_violation', 0))
            
            # Update state
            pdn_obs_norm = next_pdn_obs_norm
            tn_obs_norm = next_tn_obs_norm
            
            if done:
                break
        
        # Compute episode statistics
        episode_info['episode_return'] = social_reward_total  # Social welfare for comparison
        episode_info['pdn_episode_return'] = pdn_reward_total
        episode_info['tn_episode_return'] = tn_reward_total
        episode_info['avg_reward'] = np.mean(episode_info['social_rewards'])
        episode_info['avg_pdn_reward'] = np.mean(episode_info['pdn_rewards'])
        episode_info['avg_tn_reward'] = np.mean(episode_info['tn_rewards'])
        episode_info['total_steps'] = self.total_steps
        
        # Average losses
        episode_info['avg_pdn_critic_loss'] = np.mean(episode_info['pdn_critic_losses']) if episode_info['pdn_critic_losses'] else 0
        episode_info['avg_pdn_actor_loss'] = np.mean(episode_info['pdn_actor_losses']) if episode_info['pdn_actor_losses'] else 0
        episode_info['avg_tn_critic_loss'] = np.mean(episode_info['tn_critic_losses']) if episode_info['tn_critic_losses'] else 0
        episode_info['avg_tn_actor_loss'] = np.mean(episode_info['tn_actor_losses']) if episode_info['tn_actor_losses'] else 0
        
        # For compatibility with plotting
        episode_info['rewards'] = episode_info['social_rewards']
        episode_info['avg_critic_loss'] = (episode_info['avg_pdn_critic_loss'] + episode_info['avg_tn_critic_loss']) / 2
        episode_info['avg_actor_loss'] = (episode_info['avg_pdn_actor_loss'] + episode_info['avg_tn_actor_loss']) / 2
        episode_info['avg_alpha'] = (np.mean(episode_info['pdn_alphas']) if episode_info['pdn_alphas'] else 0 +
                                      np.mean(episode_info['tn_alphas']) if episode_info['tn_alphas'] else 0) / 2
        
        # Total components
        episode_info['total_charging_revenue'] = np.sum(episode_info['charging_revenues'])
        episode_info['total_local_gen_cost'] = np.sum(episode_info['local_gen_costs'])
        episode_info['total_grid_purchase_cost'] = np.sum(episode_info['grid_purchase_costs'])
        episode_info['total_congestion_cost'] = np.sum(episode_info['congestion_costs'])
        episode_info['total_carbon_cost'] = np.sum(episode_info['carbon_costs'])
        episode_info['total_voltage_violation'] = np.sum(episode_info['voltage_violations'])
        episode_info['total_branch_violation'] = np.sum(episode_info['branch_violations'])
        if self.use_lagrangian:
            lag_stats = self.lagrangian.end_episode(update_dual=not is_warmup)
            episode_info.update({
                'lambda_v': lag_stats['lambda_v'],
                'lambda_b': lag_stats['lambda_b'],
                'avg_c_v': lag_stats['avg_c_v'],
                'avg_c_b': lag_stats['avg_c_b'],
            })
        
        return episode_info
    
    def evaluate(self, num_episodes: int = 1) -> dict:
        """Evaluate current policies"""
        total_social = 0.0
        total_pdn = 0.0
        total_tn = 0.0
        
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_obs_norm, tn_obs_norm = self._normalize_observations(pdn_obs, tn_obs, update=False)
            
            for _ in range(self.episode_length):
                pdn_action = self.pdn_agent.get_action(pdn_obs_norm, deterministic=True)
                tn_action = self.tn_agent.get_action(tn_obs_norm, deterministic=True)
                
                next_pdn_obs, next_tn_obs, social_reward, done, info = self.env.step(
                    pdn_action, tn_action
                )
                
                pdn_reward, tn_reward = self._compute_independent_rewards(
                    info, global_reward=social_reward)
                
                total_social += social_reward
                total_pdn += pdn_reward
                total_tn += tn_reward
                
                next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                    next_pdn_obs, next_tn_obs, update=False
                )
                pdn_obs_norm = next_pdn_obs_norm
                tn_obs_norm = next_tn_obs_norm
                
                if done:
                    break
        
        return {
            'social_return': total_social / num_episodes,
            'pdn_return': total_pdn / num_episodes,
            'tn_return': total_tn / num_episodes
        }
    
    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint"""
        checkpoint = {
            'pdn_agent': self.pdn_agent.get_state_dict(),
            'tn_agent': self.tn_agent.get_state_dict(),
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'obs_normalizer': self.obs_normalizer.get_state(),
            'pdn_reward_scaler': self.pdn_reward_scaler.get_state(),
            'tn_reward_scaler': self.tn_reward_scaler.get_state(),
            'lagrangian': (self.lagrangian.state_dict()
                           if self.use_lagrangian else None),
            'config': self.config
        }
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.pdn_agent.load_state_dict(checkpoint['pdn_agent'])
        self.tn_agent.load_state_dict(checkpoint['tn_agent'])
        
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_episodes = checkpoint.get('total_episodes', 0)
        
        if 'obs_normalizer' in checkpoint:
            self.obs_normalizer.set_state(checkpoint['obs_normalizer'])
        if 'pdn_reward_scaler' in checkpoint:
            self.pdn_reward_scaler.set_state(checkpoint['pdn_reward_scaler'])
        if 'tn_reward_scaler' in checkpoint:
            self.tn_reward_scaler.set_state(checkpoint['tn_reward_scaler'])
        if self.use_lagrangian and checkpoint.get('lagrangian') is not None:
            self.lagrangian.load_state_dict(checkpoint['lagrangian'])
        
        print(f"Checkpoint loaded from {path}")
