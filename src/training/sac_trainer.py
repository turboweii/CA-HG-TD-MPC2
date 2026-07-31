"""
SAC Trainer for Federated Learning
Implements the VFL-CTDE training procedure.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
import copy
import os

from ..environment.coupled_env import CoupledEnvironment
from ..models.actor import PDNActor, TNActor
from ..federated.coordinator import FederatedCoordinator, FederatedTrainingManager
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from .replay_buffer import ReplayBuffer


class SACTrainer:
    """
    Soft Actor-Critic Trainer for Federated Learning.
    
    Implements the VFL-CTDE (Vertical Federated Learning with Centralized 
    Training and Decentralized Execution) training procedure.
    """
    
    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 device: str = 'cpu',
                 log_dir: Optional[str] = None):
        """
        Initialize SAC trainer.
        
        Args:
            env: Coupled environment
            config: Training configuration
            device: Device for computation
            log_dir: Directory for logging
        """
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
        
        # Create actors
        self.pdn_actor = PDNActor(
            self.pdn_obs_dim, self.pdn_action_dim,
            hidden_dims=self.hidden_dims,
            price_offset_min=self.price_offset_min,
            price_offset_max=self.price_offset_max
        ).to(self.device)
        
        self.tn_actor = TNActor(
            self.tn_obs_dim, self.tn_action_dim,
            hidden_dims=self.hidden_dims,
            toll_min=self.toll_min,
            toll_max=self.toll_max
        ).to(self.device)
        
        # Create federated coordinator
        self.coordinator = FederatedCoordinator(
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim,
            embedding_dim=self.embedding_dim,
            hidden_dims=self.hidden_dims,
            dp_noise_std=self.dp_noise_std,
            dp_use_clip=self.dp_use_clip,
            dp_clip_norm=self.dp_clip_norm,
            critic_noise_mode=self.critic_noise_mode,
            critic_noise_seed=self.critic_noise_seed,
            target_noise_mode=self.target_noise_mode,
            target_noise_seed=self.target_noise_seed,
            ema_rho=self.ema_rho,
            use_ema=self.use_ema,
            use_stop_gradient=self.use_stop_gradient,
            device=device
        )
        
        # Create training manager with TD3-style delayed policy update
        self.training_manager = FederatedTrainingManager(
            self.coordinator,
            self.pdn_actor,
            self.tn_actor,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            alpha_lr=self.alpha_lr,
            gamma=self.gamma,
            tau=self.tau,
            target_entropy=self.target_entropy,
            auto_alpha=self.auto_alpha,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            policy_delay=self.policy_delay,
            device=device
        )
        
        # Learning rate schedulers
        if self.use_lr_scheduler:
            from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
            
            if self.lr_scheduler_type == 'step':
                # Step decay: lr = lr * gamma every step_size episodes
                self.pdn_actor_scheduler = StepLR(
                    self.training_manager.pdn_actor_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                self.tn_actor_scheduler = StepLR(
                    self.training_manager.tn_actor_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                self.critic_scheduler = StepLR(
                    self.training_manager.critic_optimizer,
                    step_size=self.lr_step_size,
                    gamma=self.lr_gamma
                )
                if self.auto_alpha:
                    self.alpha_scheduler = StepLR(
                        self.training_manager.alpha_optimizer,
                        step_size=self.lr_step_size,
                        gamma=self.lr_gamma
                    )
            elif self.lr_scheduler_type == 'exponential':
                # Exponential decay: lr = lr * gamma every episode
                self.pdn_actor_scheduler = ExponentialLR(
                    self.training_manager.pdn_actor_optimizer,
                    gamma=self.lr_decay_rate
                )
                self.tn_actor_scheduler = ExponentialLR(
                    self.training_manager.tn_actor_optimizer,
                    gamma=self.lr_decay_rate
                )
                self.critic_scheduler = ExponentialLR(
                    self.training_manager.critic_optimizer,
                    gamma=self.lr_decay_rate
                )
                if self.auto_alpha:
                    self.alpha_scheduler = ExponentialLR(
                        self.training_manager.alpha_optimizer,
                        gamma=self.lr_decay_rate
                    )
            elif self.lr_scheduler_type == 'cosine':
                # Cosine annealing
                self.pdn_actor_scheduler = CosineAnnealingLR(
                    self.training_manager.pdn_actor_optimizer,
                    T_max=self.total_episodes_target,
                    eta_min=self.min_lr
                )
                self.tn_actor_scheduler = CosineAnnealingLR(
                    self.training_manager.tn_actor_optimizer,
                    T_max=self.total_episodes_target,
                    eta_min=self.min_lr
                )
                self.critic_scheduler = CosineAnnealingLR(
                    self.training_manager.critic_optimizer,
                    T_max=self.total_episodes_target,
                    eta_min=self.min_lr
                )
                if self.auto_alpha:
                    self.alpha_scheduler = CosineAnnealingLR(
                        self.training_manager.alpha_optimizer,
                        T_max=self.total_episodes_target,
                        eta_min=self.min_lr
                    )
            else:
                raise ValueError(f"Unknown lr_scheduler_type: {self.lr_scheduler_type}")
        else:
            self.pdn_actor_scheduler = None
            self.tn_actor_scheduler = None
            self.critic_scheduler = None
            self.alpha_scheduler = None
        
        # Create replay buffer with optional sliding window
        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim,
            window_size=self.replay_window_size
        )
        
        # Normalization and scaling
        self.obs_normalizer = ObservationNormalizer({
            'pdn': self.pdn_obs_dim,
            'tn': self.tn_obs_dim
        })
        self.reward_scaler = RewardScaler(
            target_min=self.reward_scale_min,
            target_max=self.reward_scale_max,
            method='adaptive'
        )
        
        # Training state
        self.total_steps = 0
        self.total_episodes = 0
        self.training_info: List[dict] = []
    
    def _default_config(self) -> dict:
        """Get default training configuration"""
        return {
            'sac': {
                'actor_lr': 3e-4,
                'critic_lr': 3e-4,
                'alpha_lr': 3e-4,
                'gamma': 0.99,
                'tau': 0.005,
                'target_entropy': -2,
                'auto_alpha': True,
                'hidden_dims': [256, 256],
                'embedding_dim': 64
            },
            'training': {
                'total_episodes': 1500,
                'episode_length': 96,  # 96 steps per day (15-min resolution)
                'batch_size': 32,
                'replay_buffer_size': 200000,
                'warmup_steps': 20000,
                'gradient_steps_per_env_step': 2
            },
            'federated': {
                'dp_noise_std': 1.0,
                'ema_rho': 0.02,
                'use_ema': True,
                'use_stop_gradient': False
            },
            'normalization': {
                'normalize_states': True,
                'reward_scale_min': -50.0,
                'reward_scale_max': 50.0
            },
            'action': {
                'price_offset_min': -10.0,
                'price_offset_max': 10.0,
                'toll_min': 0.0,
                'toll_max': 5.0
            }
        }
    
    def _load_config(self) -> None:
        """Load configuration parameters"""
        sac_config = self.config.get('sac', {})
        training_config = self.config.get('training', {})
        federated_config = self.config.get('federated', {})
        norm_config = self.config.get('normalization', {})
        action_config = self.config.get('action', {})
        
        # SAC parameters
        self.actor_lr = sac_config.get('actor_lr', 3e-4)
        self.critic_lr = sac_config.get('critic_lr', 3e-4)
        self.alpha_lr = sac_config.get('alpha_lr', 3e-4)
        self.gamma = sac_config.get('gamma', 0.99)
        self.tau = sac_config.get('tau', 0.005)
        self.target_entropy = sac_config.get('target_entropy', -2)
        # Optional entropy schedule (disabled by default).
        # If you want it, set BOTH keys in config:
        # - sac.entropy_decay_start
        # - sac.target_entropy_late
        self.target_entropy_late = sac_config.get('target_entropy_late', None)
        self.entropy_decay_start = sac_config.get('entropy_decay_start', None)
        self.auto_alpha = sac_config.get('auto_alpha', True)
        self.hidden_dims = tuple(sac_config.get('hidden_dims', [256, 256]))
        self.embedding_dim = sac_config.get('embedding_dim', 64)
        
        # Learning rate scheduler parameters
        self.use_lr_scheduler = sac_config.get('use_lr_scheduler', False)
        self.lr_scheduler_type = sac_config.get('lr_scheduler_type', 'step')
        self.lr_step_size = sac_config.get('lr_step_size', 500)
        self.lr_gamma = sac_config.get('lr_gamma', 0.5)
        self.lr_decay_start = sac_config.get('lr_decay_start', 1000)
        self.lr_decay_rate = sac_config.get('lr_decay_rate', 0.9995)
        self.min_lr = sac_config.get('min_lr', 1e-5)
        
        # Gradient clipping parameters
        self.use_gradient_clipping = sac_config.get('use_gradient_clipping', True)
        self.max_grad_norm = sac_config.get('max_grad_norm', 10.0)
        
        # Training parameters
        self.total_episodes_target = training_config.get('total_episodes', 1500)
        self.episode_length = training_config.get('episode_length', 96)  # 15-min resolution
        self.batch_size = training_config.get('batch_size', 32)
        self.buffer_size = training_config.get('replay_buffer_size', 100000)
        self.warmup_steps = training_config.get('warmup_steps', 10000)
        self.gradient_steps = training_config.get('gradient_steps_per_env_step', 2)
        
        # Sliding window replay (only use recent data from recent policies)
        self.use_sliding_window = training_config.get('use_sliding_window', False)
        if self.use_sliding_window:
            self.replay_window_size = training_config.get('replay_window_size', 200000)
        else:
            self.replay_window_size = None  # Disabled: use all data
        
        # TD3-style delayed policy update
        self.use_policy_delay = sac_config.get('use_policy_delay', False)
        if self.use_policy_delay:
            self.policy_delay = sac_config.get('policy_delay', 2)
        else:
            self.policy_delay = 1  # Disabled: update every step
        
        # Federated parameters
        self.dp_noise_std = federated_config.get('dp_noise_std', 1.0)
        self.dp_use_clip = federated_config.get('dp_use_clip', False)
        self.dp_clip_norm = federated_config.get('dp_clip_norm', 1.0)
        self.critic_noise_mode = federated_config.get('critic_noise_mode', 'fresh')
        self.critic_noise_seed = federated_config.get('critic_noise_seed', 0)
        self.target_noise_mode = federated_config.get('target_noise_mode', 'fresh')
        self.target_noise_seed = federated_config.get('target_noise_seed', 0)
        self.ema_rho = federated_config.get('ema_rho', 0.02)
        self.use_ema = federated_config.get('use_ema', True)
        self.use_stop_gradient = federated_config.get('use_stop_gradient', False)
        
        # Noise decay parameters
        self.use_noise_decay = federated_config.get('use_noise_decay', False)
        self.noise_decay_start = federated_config.get('noise_decay_start', 800)
        self.noise_decay_rate = federated_config.get('noise_decay_rate', 0.5)
        self.noise_decay_episodes = federated_config.get('noise_decay_episodes', 500)
        self.min_noise_std = federated_config.get('min_noise_std', 0.05)
        self.initial_noise_std = self.dp_noise_std  # Store initial value for decay calculation
        
        # Normalization parameters
        self.normalize_states = norm_config.get('normalize_states', True)
        self.reward_scale_min = norm_config.get('reward_scale_min', -50.0)
        self.reward_scale_max = norm_config.get('reward_scale_max', 50.0)
        
        # Action parameters
        self.price_offset_min = action_config.get('price_offset_min', -10.0)
        self.price_offset_max = action_config.get('price_offset_max', 10.0)
        self.toll_min = action_config.get('toll_min', 0.0)
        self.toll_max = action_config.get('toll_max', 5.0)
    
    def _normalize_observations(self, pdn_obs: np.ndarray, 
                                 tn_obs: np.ndarray,
                                 update: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize observations"""
        if not self.normalize_states:
            return pdn_obs, tn_obs
        
        normalized = self.obs_normalizer.normalize(
            {'pdn': pdn_obs, 'tn': tn_obs},
            update=update
        )
        return normalized['pdn'], normalized['tn']
    
    def _scale_reward(self, reward: float, update: bool = True) -> float:
        """Scale reward to target range"""
        return self.reward_scaler.scale(reward, update=update)
    
    def _get_action(self, pdn_obs: np.ndarray, tn_obs: np.ndarray,
                    deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get actions from both actors.
        
        Args:
            pdn_obs: PDN observation
            tn_obs: TN observation
            deterministic: Whether to use mean action
            
        Returns:
            pdn_action: PDN action
            tn_action: TN action
        """
        pdn_action = self.pdn_actor.get_action(pdn_obs, deterministic)
        tn_action = self.tn_actor.get_action(tn_obs, deterministic)
        return pdn_action, tn_action
    
    def _random_action(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get random actions for warmup"""
        # IMPORTANT: policy/env action interface uses normalized actions in [-1, 1]
        pdn_action = np.random.uniform(-1.0, 1.0, size=(self.pdn_action_dim,)).astype(np.float32)
        tn_action = np.random.uniform(-1.0, 1.0, size=(self.tn_action_dim,)).astype(np.float32)
        return pdn_action, tn_action
    
    def train(self, 
              num_episodes: Optional[int] = None,
              eval_interval: int = 10,
              save_interval: int = 100,
              verbose: bool = True) -> List[dict]:
        """
        Main training loop.
        
        Args:
            num_episodes: Number of episodes to train (overrides config if provided)
            eval_interval: Episodes between evaluations
            save_interval: Episodes between checkpoints
            verbose: Whether to print progress
            
        Returns:
            List of training info dictionaries
        """
        # Use provided num_episodes or default from config
        total_episodes = num_episodes if num_episodes is not None else self.total_episodes_target
        
        if verbose:
            print("=" * 60)
            print("Starting FL-SAC Training")
            print(f"Total Episodes: {total_episodes}")
            print(f"Episode Length: {self.episode_length}")
            print(f"Warmup Steps: {self.warmup_steps}")
            print(f"Batch Size: {self.batch_size}")
            print("=" * 60)
        
        episode_iterator = range(total_episodes)
        if verbose:
            episode_iterator = tqdm(episode_iterator, desc="Training")
        
        for episode in episode_iterator:
            episode_info = self._run_episode(
                is_warmup=(self.total_steps < self.warmup_steps)
            )
            
            self.training_info.append(episode_info)
            self.total_episodes += 1
            
            # Evaluation
            if (episode + 1) % eval_interval == 0:
                eval_info = self.evaluate(num_episodes=10)
                if verbose:
                    tqdm.write(f"Episode {episode + 1}: "
                              f"Return={eval_info['episode_return']:.2f}, "
                              f"Avg Reward={eval_info['avg_reward']:.4f}")
            
            # Save checkpoint
            if (episode + 1) % save_interval == 0 and self.log_dir:
                self.save_checkpoint(os.path.join(
                    self.log_dir, f"checkpoint_{episode + 1}.pt"
                ))
            
            # Learning rate decay (after warmup and starting from lr_decay_start)
            if (episode + 1) >= self.lr_decay_start and self.use_lr_scheduler:
                # Apply scheduler step
                if self.pdn_actor_scheduler:
                    self.pdn_actor_scheduler.step()
                    self.tn_actor_scheduler.step()
                    self.critic_scheduler.step()
                    if self.auto_alpha and self.alpha_scheduler:
                        self.alpha_scheduler.step()
                    
                    # Ensure learning rates don't go below minimum
                    for param_group in self.training_manager.pdn_actor_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    for param_group in self.training_manager.tn_actor_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    for param_group in self.training_manager.critic_optimizer.param_groups:
                        param_group['lr'] = max(param_group['lr'], self.min_lr)
                    if self.auto_alpha:
                        for param_group in self.training_manager.alpha_optimizer.param_groups:
                            param_group['lr'] = max(param_group['lr'], self.min_lr)
            
            # Optional: dynamic target entropy (only if explicitly enabled/configured)
            if (self.entropy_decay_start is not None and
                self.target_entropy_late is not None and
                (episode + 1) >= self.entropy_decay_start):
                self.training_manager.target_entropy = self.target_entropy_late
            
            # Noise decay (annealing) for differential privacy
            if self.use_noise_decay and (episode + 1) >= self.noise_decay_start:
                # Calculate how many decay intervals have passed
                episodes_since_decay_start = (episode + 1) - self.noise_decay_start
                num_decay_intervals = episodes_since_decay_start // self.noise_decay_episodes
                
                # Apply exponential decay: noise_std = initial * (decay_rate ^ num_intervals)
                current_noise_std = self.initial_noise_std * (self.noise_decay_rate ** num_decay_intervals)
                current_noise_std = max(current_noise_std, self.min_noise_std)
                
                # Update noise std in coordinator's privacy modules
                self.coordinator.pdn_privacy.set_noise_std(current_noise_std)
                self.coordinator.tn_privacy.set_noise_std(current_noise_std)
                
                # Log noise decay at interval boundaries
                if episodes_since_decay_start % self.noise_decay_episodes == 0 and verbose:
                    tqdm.write(f"Episode {episode + 1}: Noise std decayed to {current_noise_std:.4f}")
        
        return self.training_info
    
    def _run_episode(self, is_warmup: bool = False) -> dict:
        """
        Run one training episode.
        
        Args:
            is_warmup: Whether in warmup phase
            
        Returns:
            Episode info dictionary
        """
        # Reset environment
        pdn_obs, tn_obs = self.env.reset()
        
        # Normalize observations
        pdn_obs_norm, tn_obs_norm = self._normalize_observations(pdn_obs, tn_obs)
        
        episode_reward = 0.0
        episode_info = {
            'rewards': [],
            'critic_losses': [],
            'actor_losses': [],
            'alphas': [],
            # Reward components
            'charging_revenues': [],
            'local_gen_costs': [],
            'grid_purchase_costs': [],
            'congestion_costs': [],
            'carbon_costs': [],
            'voltage_violations': [],
            # Additional info
            'grid_purchases': [],
            'avg_voltages': [],
            'min_voltages': [],
            'max_voltages': []
        }
        
        for step in range(self.episode_length):
            # Get action
            if is_warmup:
                pdn_action, tn_action = self._random_action()
            else:
                pdn_action, tn_action = self._get_action(
                    pdn_obs_norm, tn_obs_norm, deterministic=False
                )
            
            # Step environment
            next_pdn_obs, next_tn_obs, reward, done, info = self.env.step(
                pdn_action, tn_action
            )
            
            # Scale reward
            scaled_reward = self._scale_reward(reward)
            episode_reward += reward  # Track unscaled for logging
            
            # Normalize next observations
            next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                next_pdn_obs, next_tn_obs
            )
            
            # Store transition
            self.replay_buffer.add(
                pdn_obs_norm, tn_obs_norm,
                pdn_action, tn_action,
                scaled_reward,
                next_pdn_obs_norm, next_tn_obs_norm,
                done
            )
            
            self.total_steps += 1
            
            # Training updates
            if (not is_warmup and 
                self.replay_buffer.is_ready(self.batch_size)):
                for _ in range(self.gradient_steps):
                    batch = self.replay_buffer.sample(
                        self.batch_size, device=str(self.device)
                    )
                    
                    update_info = self.training_manager.update(
                        batch['pdn_obs'], batch['tn_obs'],
                        batch['pdn_action'], batch['tn_action'],
                        batch['reward'],
                        batch['next_pdn_obs'], batch['next_tn_obs'],
                        batch['done']
                    )
                    
                    episode_info['critic_losses'].append(
                        update_info.get('critic_loss', 0)
                    )
                    episode_info['actor_losses'].append(
                        update_info.get('actor_loss', 0)
                    )
                    episode_info['alphas'].append(
                        update_info.get('alpha', 0)
                    )
            
            episode_info['rewards'].append(reward)
            
            # Record reward components
            reward_components = info.get('reward_components', {})
            episode_info['charging_revenues'].append(reward_components.get('charging_revenue', 0))
            episode_info['local_gen_costs'].append(reward_components.get('local_gen_cost', 0))
            episode_info['grid_purchase_costs'].append(reward_components.get('grid_purchase_cost', 0))
            episode_info['congestion_costs'].append(reward_components.get('congestion_cost', 0))
            episode_info['carbon_costs'].append(reward_components.get('carbon_cost', 0))
            episode_info['voltage_violations'].append(reward_components.get('voltage_violation', 0))
            episode_info['grid_purchases'].append(reward_components.get('grid_purchase', 0))
            episode_info['avg_voltages'].append(reward_components.get('avg_voltage', 1.0))
            episode_info['min_voltages'].append(reward_components.get('min_voltage', 1.0))
            episode_info['max_voltages'].append(reward_components.get('max_voltage', 1.0))
            
            # Update state
            pdn_obs_norm = next_pdn_obs_norm
            tn_obs_norm = next_tn_obs_norm
            
            if done:
                break
        
        # Compute episode statistics
        episode_info['episode_return'] = episode_reward
        episode_info['avg_reward'] = np.mean(episode_info['rewards'])
        episode_info['avg_critic_loss'] = np.mean(episode_info['critic_losses']) if episode_info['critic_losses'] else 0
        episode_info['avg_actor_loss'] = np.mean(episode_info['actor_losses']) if episode_info['actor_losses'] else 0
        episode_info['avg_alpha'] = np.mean(episode_info['alphas']) if episode_info['alphas'] else 0
        episode_info['total_steps'] = self.total_steps
        episode_info['noise_std'] = self.coordinator.pdn_privacy.noise_std  # Track current noise level
        
        # Compute average reward components
        episode_info['total_charging_revenue'] = np.sum(episode_info['charging_revenues'])
        episode_info['total_local_gen_cost'] = np.sum(episode_info['local_gen_costs'])
        episode_info['total_grid_purchase_cost'] = np.sum(episode_info['grid_purchase_costs'])
        episode_info['total_congestion_cost'] = np.sum(episode_info['congestion_costs'])
        episode_info['total_carbon_cost'] = np.sum(episode_info['carbon_costs'])
        episode_info['total_voltage_violation'] = np.sum(episode_info['voltage_violations'])
        episode_info['avg_grid_purchase'] = np.mean(episode_info['grid_purchases'])
        episode_info['avg_voltage'] = np.mean(episode_info['avg_voltages'])
        episode_info['min_voltage_episode'] = np.min(episode_info['min_voltages'])
        episode_info['max_voltage_episode'] = np.max(episode_info['max_voltages'])
        
        return episode_info
    
    def evaluate(self, num_episodes: int = 1) -> dict:
        """
        Evaluate current policy.
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation info dictionary
        """
        total_return = 0.0
        all_rewards = []
        
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_obs_norm, tn_obs_norm = self._normalize_observations(
                pdn_obs, tn_obs, update=False
            )
            
            episode_reward = 0.0
            
            for step in range(self.episode_length):
                # Get deterministic action
                pdn_action, tn_action = self._get_action(
                    pdn_obs_norm, tn_obs_norm, deterministic=True
                )
                
                # Step environment
                next_pdn_obs, next_tn_obs, reward, done, info = self.env.step(
                    pdn_action, tn_action
                )
                
                episode_reward += reward
                all_rewards.append(reward)
                
                # Normalize next observations
                next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                    next_pdn_obs, next_tn_obs, update=False
                )
                
                pdn_obs_norm = next_pdn_obs_norm
                tn_obs_norm = next_tn_obs_norm
                
                if done:
                    break
            
            total_return += episode_reward
        
        return {
            'episode_return': total_return / num_episodes,
            'avg_reward': np.mean(all_rewards),
            'std_reward': np.std(all_rewards)
        }
    
    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'pdn_actor': self.pdn_actor.state_dict(),
            'tn_actor': self.tn_actor.state_dict(),
            'coordinator': self.coordinator.value_network.state_dict(),
            'target_coordinator': self.coordinator.target_value_network.state_dict(),
            'log_alpha': self.training_manager.log_alpha.data,
            'obs_normalizer': self.obs_normalizer.get_state(),
            'reward_scaler': self.reward_scaler.get_state()
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.total_steps = checkpoint['total_steps']
        self.total_episodes = checkpoint['total_episodes']
        self.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
        self.tn_actor.load_state_dict(checkpoint['tn_actor'])
        self.coordinator.value_network.load_state_dict(checkpoint['coordinator'])
        self.coordinator.target_value_network.load_state_dict(checkpoint['target_coordinator'])
        self.training_manager.log_alpha.data = checkpoint['log_alpha']
        self.obs_normalizer.set_state(checkpoint['obs_normalizer'])
        self.reward_scaler.set_state(checkpoint['reward_scaler'])
        print(f"Checkpoint loaded from {path}")
    
    def get_actors(self) -> Tuple[PDNActor, TNActor]:
        """Get trained actors for deployment"""
        return self.pdn_actor, self.tn_actor
