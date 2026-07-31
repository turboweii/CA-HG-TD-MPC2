"""
VFL-SAC-New Trainer: Q-Value Fusion based Federated SAC

Key differences from original VFL-SAC:
- Uses Q-value fusion instead of embedding fusion
- Noise is added to 1D Q-values (2 total) instead of 64D embeddings (128 total)
- Much better privacy-utility trade-off
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
import copy
import os

from ..environment.coupled_env import CoupledEnvironment
from ..models.actor import PDNActor, TNActor, build_pdn_actor
from ..federated.coordinator_new import FederatedQValueCoordinator, FederatedQValueTrainingManager
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from ..utils.lagrangian import LagrangianManager
from .replay_buffer import ReplayBuffer


class SACTrainerNew:
    """
    VFL-SAC-New Trainer using Q-Value Fusion.
    
    Instead of fusing embeddings, each agent computes local Q-values,
    which are then fused with optional DP noise.
    Supports periodic cross-domain synchronization for stability.
    """
    
    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 device: str = 'cpu',
                 log_dir: Optional[str] = None):
        """
        Initialize VFL-SAC-New trainer.
        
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
        
        # Create actors. build_pdn_actor defaults to a flat PDNActor and selects
        # the hierarchical station actor when sac.pdn_actor_type is set.
        self.pdn_actor = build_pdn_actor(
            self.pdn_obs_dim, self.pdn_action_dim,
            self.hidden_dims, self.config
        ).to(self.device)
        
        self.tn_actor = TNActor(
            self.tn_obs_dim, self.tn_action_dim,
            hidden_dims=self.hidden_dims,
            toll_min=self.toll_min,
            toll_max=self.toll_max
        ).to(self.device)
        
        # Create Q-value fusion coordinator
        self.coordinator = FederatedQValueCoordinator(
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim,
            hidden_dims=self.hidden_dims,
            mixing_type=self.mixing_type,
            mixer_hidden_dim=self.mixer_hidden_dim,
            bilinear_rank=self.bilinear_rank,
            dp_noise_std=self.dp_noise_std,
            q_scale=self.q_scale,
            use_dp=self.use_dp,
            critic_noise_mode=self.critic_noise_mode,
            critic_noise_seed=self.critic_noise_seed,
            target_noise_mode=self.target_noise_mode,
            target_noise_seed=self.target_noise_seed,
            dp_adaptive=self.dp_adaptive,
            dp_rho_total=self.dp_rho_total,
            dp_delta=self.dp_delta,
            dp_sensitivity=self.dp_sensitivity,
            dp_q_clip=self.dp_q_clip,
            dp_z_min=self.dp_z_min,
            dp_z_max=self.dp_z_max,
            dp_cmv_beta=self.dp_cmv_beta,
            dp_alloc_clip=self.dp_alloc_clip,
            dp_budget_lr=self.dp_budget_lr,
            dp_releases_per_episode=self.dp_releases_per_episode,
            device=device
        )
        
        # Create training manager
        self.training_manager = FederatedQValueTrainingManager(
            self.coordinator,
            self.pdn_actor,
            self.tn_actor,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            alpha_lr=self.alpha_lr,
            gamma=self.gamma,
            tau=self.tau,
            target_entropy=None,  # auto: -(pdn_action_dim + tn_action_dim)
            auto_alpha=self.auto_alpha,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            policy_delay=self.policy_delay,
            device=device
        )
        
        # Create replay buffer
        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim,
            window_size=None  # No sliding window
        )
        
        # Normalization and scaling
        self.obs_normalizer = ObservationNormalizer({
            'pdn': self.pdn_obs_dim,
            'tn': self.tn_obs_dim
        })
        # All reward streams share ONE constant-divisor scaler so local critics and the
        # global mixer always see the same unit scale (prevents scale-drift between the
        # three TD targets that killed training with independent adaptive scalers).
        reward_scale_factor = self.config.get('normalization', {}).get(
            'reward_scale_factor', 100.0)
        self.reward_scaler = RewardScaler(method='constant',
                                          scale_factor=reward_scale_factor)
        self.pdn_reward_scaler = self.reward_scaler   # same instance
        self.tn_reward_scaler  = self.reward_scaler   # same instance
        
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
        
        # Learning rate schedulers
        if self.use_lr_scheduler:
            from torch.optim.lr_scheduler import StepLR, ExponentialLR, CosineAnnealingLR
            
            if self.lr_scheduler_type == 'step':
                self.pdn_actor_scheduler = StepLR(
                    self.training_manager.pdn_actor_optimizer,
                    step_size=self.lr_step_size, gamma=self.lr_gamma
                )
                self.tn_actor_scheduler = StepLR(
                    self.training_manager.tn_actor_optimizer,
                    step_size=self.lr_step_size, gamma=self.lr_gamma
                )
                self.critic_scheduler = StepLR(
                    self.training_manager.critic_optimizer,
                    step_size=self.lr_step_size, gamma=self.lr_gamma
                )
                if self.auto_alpha:
                    self.alpha_scheduler = StepLR(
                        self.training_manager.alpha_optimizer,
                        step_size=self.lr_step_size, gamma=self.lr_gamma
                    )
            elif self.lr_scheduler_type == 'cosine':
                T_max = self.total_episodes_target - self.lr_decay_start
                self.pdn_actor_scheduler = CosineAnnealingLR(
                    self.training_manager.pdn_actor_optimizer,
                    T_max=max(T_max, 1), eta_min=self.min_lr
                )
                self.tn_actor_scheduler = CosineAnnealingLR(
                    self.training_manager.tn_actor_optimizer,
                    T_max=max(T_max, 1), eta_min=self.min_lr
                )
                self.critic_scheduler = CosineAnnealingLR(
                    self.training_manager.critic_optimizer,
                    T_max=max(T_max, 1), eta_min=self.min_lr
                )
                if self.auto_alpha:
                    self.alpha_scheduler = CosineAnnealingLR(
                        self.training_manager.alpha_optimizer,
                        T_max=max(T_max, 1), eta_min=self.min_lr
                    )
            else:
                raise ValueError(f"Unknown lr_scheduler_type: {self.lr_scheduler_type}")
        else:
            self.pdn_actor_scheduler = None
            self.tn_actor_scheduler = None
            self.critic_scheduler = None
            self.alpha_scheduler = None
        
        # Training state
        self.total_steps = 0
        self.total_episodes = 0
        self._sync_counter = 0
        self._sync_events = 0
        self.training_info: List[dict] = []
    
    def _default_config(self) -> dict:
        """Get default training configuration"""
        return {
            'sac': {
                'actor_lr': 5e-5,
                'critic_lr': 3e-4,
                'alpha_lr': 3e-4,
                'gamma': 0.99,
                'tau': 0.005,
                'target_entropy': -2,
                'auto_alpha': True,
                'hidden_dims': [256, 256],
                'use_gradient_clipping': True,
                'max_grad_norm': 5.0,
                'use_policy_delay': True,
                'policy_delay': 2,
            },
            'training': {
                'total_episodes': 1500,
                'episode_length': 96,
                'batch_size': 256,
                'replay_buffer_size': 1000000,
                'warmup_steps': 80000,
                'gradient_steps_per_env_step': 2
            },
            'federated_new': {
                'use_dp': False,
                'dp_noise_std': 0.1,  # Lower noise since it's on Q-values
                'q_scale': 10.0,
                'mixing_type': 'bilinear',
                'mixer_hidden_dim': 64,
                'bilinear_rank': 4,
                'sync_interval': 20,
                'critic_noise_mode': 'fixed_per_step',
                'critic_noise_seed': 100,
                'target_noise_mode': 'fixed_per_step',
                'target_noise_seed': 100,
                'use_noise_decay': True,
                'noise_decay_start': 800,
                'noise_decay_rate': 0.5,
                'noise_decay_episodes': 500,
                'min_noise_std': 0.01,
            },
            'normalization': {
                'normalize_states': True,
                'reward_scale_min': -12.5,
                'reward_scale_max': 12.5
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
        # Use 'federated_new' for VFL-SAC-new, fallback to 'federated' for compatibility
        federated_config = self.config.get('federated_new', self.config.get('federated', {}))
        norm_config = self.config.get('normalization', {})
        action_config = self.config.get('action', {})
        
        # SAC parameters
        self.actor_lr = sac_config.get('actor_lr', 5e-5)
        self.critic_lr = sac_config.get('critic_lr', 3e-4)
        self.alpha_lr = sac_config.get('alpha_lr', 3e-4)
        self.gamma = sac_config.get('gamma', 0.99)
        self.tau = sac_config.get('tau', 0.005)
        self.target_entropy = sac_config.get('target_entropy', -2)
        self.auto_alpha = sac_config.get('auto_alpha', True)
        self.hidden_dims = tuple(sac_config.get('hidden_dims', [256, 256]))
        
        # LR scheduler
        self.use_lr_scheduler = sac_config.get('use_lr_scheduler', False)
        self.lr_scheduler_type = sac_config.get('lr_scheduler_type', 'step')
        self.lr_step_size = sac_config.get('lr_step_size', 500)
        self.lr_gamma = sac_config.get('lr_gamma', 0.5)
        self.lr_decay_start = sac_config.get('lr_decay_start', 1200)
        self.min_lr = sac_config.get('min_lr', 1e-5)
        
        # Gradient clipping
        self.use_gradient_clipping = sac_config.get('use_gradient_clipping', True)
        self.max_grad_norm = sac_config.get('max_grad_norm', 5.0)
        
        # Policy delay
        self.use_policy_delay = sac_config.get('use_policy_delay', True)
        if self.use_policy_delay:
            self.policy_delay = sac_config.get('policy_delay', 2)
        else:
            self.policy_delay = 1
        
        # Training parameters
        self.total_episodes_target = training_config.get('total_episodes', 1500)
        self.episode_length = training_config.get('episode_length', 96)
        self.batch_size = training_config.get('batch_size', 256)
        self.buffer_size = training_config.get('replay_buffer_size', 1000000)
        self.warmup_steps = training_config.get('warmup_steps', 80000)
        self.gradient_steps = training_config.get('gradient_steps_per_env_step', 2)
        
        # Federated parameters (Q-value fusion specific)
        self.dp_noise_std = federated_config.get('dp_noise_std', 0.1)
        self.q_scale = federated_config.get('q_scale', 10.0)
        self.mixing_type = federated_config.get('mixing_type', 'mlp')
        self.mixer_hidden_dim = federated_config.get('mixer_hidden_dim', 64)
        self.bilinear_rank = federated_config.get('bilinear_rank', 4)
        self.sync_interval = max(1, int(federated_config.get('sync_interval', 20)))
        self.use_dp = federated_config.get('use_dp', False)
        self.critic_noise_mode = federated_config.get('critic_noise_mode', 'fixed_per_step')
        self.critic_noise_seed = federated_config.get('critic_noise_seed', 100)
        self.target_noise_mode = federated_config.get('target_noise_mode', 'fixed_per_step')
        self.target_noise_seed = federated_config.get('target_noise_seed', 100)
        # Paper-aligned per-operator local rewards: each local critic trains on its
        # own reward (r_pdn / r_tn); the mixer (global critic) trains on social welfare.
        self.local_rewards = federated_config.get('local_rewards', False)
        # Privacy budget constraint + KKT spatio-temporal allocation
        self.dp_adaptive = federated_config.get('dp_adaptive', False)
        self.dp_rho_total = federated_config.get('dp_rho_total', 2.0)
        self.dp_delta = federated_config.get('dp_delta', 1e-5)
        self.dp_sensitivity = federated_config.get('dp_sensitivity', 1.0)
        self.dp_q_clip = federated_config.get('dp_q_clip', 10.0)
        self.dp_z_min = federated_config.get('dp_z_min', 1.0)
        self.dp_z_max = federated_config.get('dp_z_max', 50.0)
        self.dp_cmv_beta = federated_config.get('dp_cmv_beta', 0.01)
        self.dp_alloc_clip = federated_config.get('dp_alloc_clip', 4.0)
        self.dp_budget_lr = federated_config.get('dp_budget_lr', 0.3)
        self.dp_releases_per_episode = max(1, self.episode_length * self.gradient_steps)
        
        # Noise decay parameters
        self.use_noise_decay = federated_config.get('use_noise_decay', True)
        self.noise_decay_start = federated_config.get('noise_decay_start', 800)
        self.noise_decay_rate = federated_config.get('noise_decay_rate', 0.5)
        self.noise_decay_episodes = federated_config.get('noise_decay_episodes', 500)
        self.min_noise_std = federated_config.get('min_noise_std', 0.01)
        self.initial_noise_std = self.dp_noise_std
        
        # Normalization parameters
        self.normalize_states = norm_config.get('normalize_states', True)
        self.reward_scale_min = norm_config.get('reward_scale_min', -12.5)
        self.reward_scale_max = norm_config.get('reward_scale_max', 12.5)
        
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
        """Get actions from both actors."""
        pdn_action = self.pdn_actor.get_action(pdn_obs, deterministic)
        tn_action = self.tn_actor.get_action(tn_obs, deterministic)
        return pdn_action, tn_action
    
    def _random_action(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get random actions for warmup"""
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
            num_episodes: Number of episodes to train
            eval_interval: Episodes between evaluations
            save_interval: Episodes between checkpoints
            verbose: Whether to print progress
            
        Returns:
            List of training info dictionaries
        """
        total_episodes = num_episodes if num_episodes is not None else self.total_episodes_target
        
        if verbose:
            print("=" * 60)
            print("Starting VFL-SAC-New Training (Q-Value Fusion)")
            print(f"Total Episodes: {total_episodes}")
            print(f"Episode Length: {self.episode_length}")
            print(f"Warmup Steps: {self.warmup_steps}")
            print(f"Batch Size: {self.batch_size}")
            print(f"Mixing Type: {self.mixing_type}")
            print(f"Periodic Sync Interval K: {self.sync_interval}")
            print(f"DP Enabled: {self.use_dp}")
            print(f"Gradient Steps/Env Step: {self.gradient_steps}")
            print(f"DP Releases/Episode: {self.dp_releases_per_episode}")
            if self.use_dp:
                print(f"DP rho_total: {self.dp_rho_total}")
                print(f"DP adaptive (KKT): {self.dp_adaptive}")
                z_unif = (self.dp_releases_per_episode / (2.0 * self.dp_rho_total)) ** 0.5
                sigma_unif = z_unif * self.dp_sensitivity
                print(f"Uniform noise sigma: {sigma_unif:.3f} (z={z_unif:.3f})")
                print(f"Noise/Signal ratio: {sigma_unif / self.coordinator.dp_q_clip:.1%}")
            print(f"Lagrangian CMDP: {self.use_lagrangian}")
            if self.use_lagrangian:
                print(f"  λ_V init={self.lagrangian.lambda_v:.1f}, "
                      f"λ_B init={self.lagrangian.lambda_b:.1f}, "
                      f"dual_lr={self.lagrangian.dual_lr}")
            print("=" * 60)
        
        episode_iterator = range(total_episodes)
        if verbose:
            episode_iterator = tqdm(episode_iterator, desc="VFL-New Training")
        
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
                    msg = (f"Episode {episode + 1}: "
                           f"Return={eval_info['episode_return']:.2f}, "
                           f"Avg Reward={eval_info['avg_reward']:.4f}")
                    if self.use_dp and (episode + 1) % 100 == 0:
                        dp = episode_info
                        msg += (f" | DP rho={dp.get('dp_episode_rho',0):.3f}"
                                f" eps={dp.get('dp_episode_eps',0):.2f}"
                                f" z={self.coordinator.last_z:.3f}")
                    if self.use_lagrangian and (episode + 1) % 50 == 0:
                        msg += (f" | λ_V={episode_info.get('lambda_v',0):.1f}"
                                f" λ_B={episode_info.get('lambda_b',0):.1f}"
                                f" c_V={episode_info.get('avg_c_v',0):.3f}"
                                f" c_B={episode_info.get('avg_c_b',0):.3f}")
                    tqdm.write(msg)
            
            # Save checkpoint
            if (episode + 1) % save_interval == 0 and self.log_dir:
                self.save_checkpoint(os.path.join(
                    self.log_dir, f"checkpoint_{episode + 1}.pt"
                ))
            
            # Noise decay
            if self.use_dp and self.use_noise_decay and (episode + 1) >= self.noise_decay_start:
                episodes_since_decay_start = (episode + 1) - self.noise_decay_start
                num_decay_intervals = episodes_since_decay_start // self.noise_decay_episodes
                
                current_noise_std = self.initial_noise_std * (self.noise_decay_rate ** num_decay_intervals)
                current_noise_std = max(current_noise_std, self.min_noise_std)
                
                # Update noise std in coordinator
                self.coordinator.pdn_privacy.set_noise_std(current_noise_std)
                self.coordinator.tn_privacy.set_noise_std(current_noise_std)
                
                if episodes_since_decay_start % self.noise_decay_episodes == 0 and verbose:
                    tqdm.write(f"Episode {episode + 1}: Noise std decayed to {current_noise_std:.4f}")
            
            # Learning rate decay
            if self.use_lr_scheduler and (episode + 1) >= self.lr_decay_start:
                if self.pdn_actor_scheduler:
                    self.pdn_actor_scheduler.step()
                if self.tn_actor_scheduler:
                    self.tn_actor_scheduler.step()
                if self.critic_scheduler:
                    self.critic_scheduler.step()
                if self.auto_alpha and self.alpha_scheduler:
                    self.alpha_scheduler.step()
                
                for param_group in self.training_manager.pdn_actor_optimizer.param_groups:
                    param_group['lr'] = max(param_group['lr'], self.min_lr)
                for param_group in self.training_manager.tn_actor_optimizer.param_groups:
                    param_group['lr'] = max(param_group['lr'], self.min_lr)
                for param_group in self.training_manager.critic_optimizer.param_groups:
                    param_group['lr'] = max(param_group['lr'], self.min_lr)
                
                if (episode + 1) == self.lr_decay_start and verbose:
                    tqdm.write(f"Episode {episode + 1}: LR scheduler activated")
        
        return self.training_info
    
    def _run_episode(self, is_warmup: bool = False) -> dict:
        """Run one training episode."""
        pdn_obs, tn_obs = self.env.reset()
        pdn_obs_norm, tn_obs_norm = self._normalize_observations(pdn_obs, tn_obs)
        # Reset the per-episode privacy-budget accumulators (KKT allocation).
        self.coordinator.begin_episode()
        
        episode_reward = 0.0
        episode_info = {
            'rewards': [],
            'critic_losses': [],
            'actor_losses': [],
            'alphas': [],
            'charging_revenues': [],
            'local_gen_costs': [],
            'grid_purchase_costs': [],
            'congestion_costs': [],
            'carbon_costs': [],
            'voltage_violations': [],
            'branch_violations': [],
            'grid_purchases': [],
            'avg_voltages': [],
            'min_voltages': [],
            'max_voltages': [],
            'sync_events': 0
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
            
            # Lagrangian constraint adjustment (CMDP, off-policy API)
            rc = info.get('reward_components', {})
            base_reward = reward
            c_v_step = 0.0
            c_b_step = 0.0
            if self.use_lagrangian:
                v_viol = float(rc.get('voltage_violation', 0.0))
                b_viol = float(rc.get('branch_violation', 0.0))
                base_reward, c_v_step, c_b_step = (
                    self.lagrangian.transition_terms(
                        reward, v_viol, b_viol, record=True
                    )
                )
                reward_for_training = (
                    self.lagrangian.apply_current_multipliers(
                        base_reward, c_v_step, c_b_step
                    )
                )
            else:
                reward_for_training = reward

            # Scale reward
            scaled_reward = self._scale_reward(reward_for_training)
            episode_reward += reward
            
            # Per-operator local rewards (paper-aligned local-critic training)
            if self.local_rewards:
                r_pdn = float(rc.get('r_pdn', reward))
                r_tn = float(rc.get('r_tn', reward))
                scaled_r_pdn = self.pdn_reward_scaler.scale(r_pdn)
                scaled_r_tn = self.tn_reward_scaler.scale(r_tn)
            else:
                scaled_r_pdn = scaled_r_tn = scaled_reward
            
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
                done,
                r_pdn=scaled_r_pdn,
                r_tn=scaled_r_tn,
                base_reward=base_reward,
                constraint_v=c_v_step,
                constraint_b=c_b_step,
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
                        batch['done'],
                        allow_sync=(self._sync_counter + 1) >= self.sync_interval,
                        r_pdn=batch.get('r_pdn'),
                        r_tn=batch.get('r_tn')
                    )
                    self._sync_counter += 1
                    if self._sync_counter >= self.sync_interval:
                        self._sync_counter = 0
                        self._sync_events += 1
                        episode_info['sync_events'] += 1
                    
                    episode_info['critic_losses'].append(
                        update_info.get('critic_loss', 0)
                    )
                    episode_info['actor_losses'].append(
                        update_info.get('actor_loss', 0)
                    )
                    episode_info['alphas'].append(
                        update_info.get('alpha', 0)
                    )
                    if 'local_q_corr' in update_info:
                        episode_info.setdefault('local_q_corrs', []).append(
                            update_info['local_q_corr'])
                    if 'td_residual' in update_info:
                        episode_info.setdefault('td_residuals', []).append(
                            update_info['td_residual'])
            
            episode_info['rewards'].append(reward)
            
            # Record reward components
            reward_components = info.get('reward_components', {})
            episode_info['charging_revenues'].append(reward_components.get('charging_revenue', 0))
            episode_info['local_gen_costs'].append(reward_components.get('local_gen_cost', 0))
            episode_info['grid_purchase_costs'].append(reward_components.get('grid_purchase_cost', 0))
            episode_info['congestion_costs'].append(reward_components.get('congestion_cost', 0))
            episode_info['carbon_costs'].append(reward_components.get('carbon_cost', 0))
            episode_info['voltage_violations'].append(reward_components.get('voltage_violation', 0))
            episode_info['branch_violations'].append(reward_components.get('branch_violation', 0))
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
        episode_info['avg_local_q_corr'] = (
            float(np.nanmean(episode_info['local_q_corrs']))
            if episode_info.get('local_q_corrs') else float('nan'))
        episode_info['avg_td_residual'] = (
            float(np.mean(episode_info['td_residuals']))
            if episode_info.get('td_residuals') else 0.0)
        episode_info['total_steps'] = self.total_steps
        episode_info['noise_std'] = self.coordinator.pdn_privacy.noise_std if self.use_dp else 0.0
        episode_info['total_sync_events'] = self._sync_events
        # Close the privacy episode: realized zCDP rho, reported epsilon, controller state
        dp_stats = self.coordinator.end_episode()
        episode_info['dp_episode_rho'] = dp_stats['episode_rho']
        episode_info['dp_episode_eps'] = dp_stats['episode_eps']
        episode_info['dp_budget_scale'] = dp_stats['budget_scale']
        episode_info['dp_last_z'] = self.coordinator.last_z
        episode_info['dp_last_cmv'] = self.coordinator.last_cmv
        
        # Compute average reward components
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
        episode_info['avg_grid_purchase'] = np.mean(episode_info['grid_purchases'])
        episode_info['avg_voltage'] = np.mean(episode_info['avg_voltages'])
        episode_info['min_voltage_episode'] = np.min(episode_info['min_voltages'])
        episode_info['max_voltage_episode'] = np.max(episode_info['max_voltages'])
        
        return episode_info
    
    def evaluate(self, num_episodes: int = 1) -> dict:
        """Evaluate current policy."""
        total_return = 0.0
        all_rewards = []
        
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_obs_norm, tn_obs_norm = self._normalize_observations(
                pdn_obs, tn_obs, update=False
            )
            
            episode_reward = 0.0
            
            for step in range(self.episode_length):
                pdn_action, tn_action = self._get_action(
                    pdn_obs_norm, tn_obs_norm, deterministic=True
                )
                
                next_pdn_obs, next_tn_obs, reward, done, info = self.env.step(
                    pdn_action, tn_action
                )
                
                episode_reward += reward
                all_rewards.append(reward)
                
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
    
    def collect_q_diagnosis(self, n_batches: int = 40) -> dict:
        """
        Offline Q redundancy diagnostics from the replay buffer.
        Records local Qs, mixed Q, TD targets, residuals; no gradient changes.
        """
        import json
        if not self.replay_buffer.is_ready(min(self.batch_size, 64)):
            return {'error': 'buffer_not_ready', 'n': 0}

        bs = min(self.batch_size, 256)
        q_pdn_all, q_tn_all, q_mix_all, tgt_all, rew_all = [], [], [], [], []
        q_sum_err, q_mlp_pred = [], []

        self.coordinator.q_network.eval()
        with torch.no_grad():
            for _ in range(n_batches):
                batch = self.replay_buffer.sample(bs, device=str(self.device))
                pdn_q1, pdn_q2, tn_q1, tn_q2 = \
                    self.coordinator.q_network.get_local_q_values(
                        batch['pdn_obs'], batch['tn_obs'],
                        batch['pdn_action'], batch['tn_action'])
                q_pdn = torch.min(pdn_q1, pdn_q2)
                q_tn = torch.min(tn_q1, tn_q2)
                q1, q2 = self.coordinator.compute_q_values(
                    batch['pdn_obs'], batch['tn_obs'],
                    batch['pdn_action'], batch['tn_action'],
                    add_noise=False)
                q_mix = torch.min(q1, q2)

                next_pa, next_plp, _ = self.pdn_actor.sample(batch['next_pdn_obs'])
                next_ta, next_tlp, _ = self.tn_actor.sample(batch['next_tn_obs'])
                next_q = self.coordinator.compute_target_q(
                    batch['next_pdn_obs'], batch['next_tn_obs'], next_pa, next_ta)
                alpha = self.training_manager.alpha
                target = batch['reward'] + (1 - batch['done']) * self.gamma * (
                    next_q - alpha * (next_plp + next_tlp).unsqueeze(-1))

                q_pdn_all.append(q_pdn.reshape(-1).cpu().numpy())
                q_tn_all.append(q_tn.reshape(-1).cpu().numpy())
                q_mix_all.append(q_mix.reshape(-1).cpu().numpy())
                tgt_all.append(target.reshape(-1).cpu().numpy())
                rew_all.append(batch['reward'].reshape(-1).cpu().numpy())
                q_sum_err.append((q_mix - (q_pdn + q_tn)).abs().reshape(-1).cpu().numpy())

        self.coordinator.q_network.train()
        q_pdn = np.concatenate(q_pdn_all)
        q_tn = np.concatenate(q_tn_all)
        q_mix = np.concatenate(q_mix_all)
        tgt = np.concatenate(tgt_all)
        rew = np.concatenate(rew_all)
        mix_minus_sum = np.concatenate(q_sum_err)

        def _r2(y, yhat):
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2) + 1e-12
            return float(1.0 - ss_res / ss_tot)

        def _fit_linear(X, y):
            # X: [n, k], returns predictions and R^2
            A = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            pred = A @ coef
            return pred, _r2(y, pred), coef

        # Incremental predictive power for TD target
        pred_pdn, r2_pdn, _ = _fit_linear(q_pdn.reshape(-1, 1), tgt)
        pred_tn, r2_tn, _ = _fit_linear(q_tn.reshape(-1, 1), tgt)
        pred_sum, r2_sum, _ = _fit_linear((q_pdn + q_tn).reshape(-1, 1), tgt)
        pred_both, r2_both, _ = _fit_linear(
            np.stack([q_pdn, q_tn], axis=1), tgt)
        pred_mix, r2_mix, _ = _fit_linear(q_mix.reshape(-1, 1), tgt)

        # Shuffle / permutation test
        rng = np.random.RandomState(0)
        q_tn_shuf = q_tn[rng.permutation(len(q_tn))]
        _, r2_shuf_tn, _ = _fit_linear(
            np.stack([q_pdn, q_tn_shuf], axis=1), tgt)
        q_pdn_shuf = q_pdn[rng.permutation(len(q_pdn))]
        _, r2_shuf_pdn, _ = _fit_linear(
            np.stack([q_pdn_shuf, q_tn], axis=1), tgt)

        # Effective rank of [q_pdn, q_tn]
        M = np.stack([q_pdn, q_tn], axis=1)
        M = M - M.mean(axis=0, keepdims=True)
        s = np.linalg.svd(M, compute_uv=False)
        s = s / (s.sum() + 1e-12)
        eff_rank = float(np.exp(-np.sum(s * np.log(s + 1e-12))))

        pearson = float(np.corrcoef(q_pdn, q_tn)[0, 1]) if len(q_pdn) > 2 else float('nan')
        try:
            from scipy.stats import spearmanr
            spearman = float(spearmanr(q_pdn, q_tn).correlation)
        except Exception:
            spearman = float('nan')

        # VIF for two predictors
        r = pearson if abs(pearson) < 1 else 0.999
        vif = float(1.0 / max(1e-8, 1.0 - r * r))

        result = {
            'n': int(len(q_pdn)),
            'pearson_q_pdn_q_tn': pearson,
            'spearman_q_pdn_q_tn': spearman,
            'vif': vif,
            'effective_rank': eff_rank,
            'r2_td_pdn_only': r2_pdn,
            'r2_td_tn_only': r2_tn,
            'r2_td_sum': r2_sum,
            'r2_td_linear_both': r2_both,
            'r2_td_mixed_q': r2_mix,
            'delta_r2_second_q': float(r2_both - max(r2_pdn, r2_tn)),
            'r2_shuffle_tn': r2_shuf_tn,
            'r2_shuffle_pdn': r2_shuf_pdn,
            'delta_r2_vs_shuffle_tn': float(r2_both - r2_shuf_tn),
            'mean_abs_mix_minus_sum': float(np.mean(mix_minus_sum)),
            'rel_mix_minus_sum': float(
                np.mean(mix_minus_sum) / (np.mean(np.abs(q_mix)) + 1e-8)),
            'q_pdn_mean': float(np.mean(q_pdn)),
            'q_tn_mean': float(np.mean(q_tn)),
            'q_mix_mean': float(np.mean(q_mix)),
            'td_target_mean': float(np.mean(tgt)),
            'td_residual_mse': float(np.mean((q_mix - tgt) ** 2)),
            'reward_mean': float(np.mean(rew)),
            'mixing_type': self.mixing_type,
        }

        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            # Persist a subsample for scatter plots
            idx = np.linspace(0, len(q_pdn) - 1, num=min(2000, len(q_pdn)), dtype=int)
            dump = {
                'summary': result,
                'q_pdn': q_pdn[idx].tolist(),
                'q_tn': q_tn[idx].tolist(),
                'q_mix': q_mix[idx].tolist(),
                'td_target': tgt[idx].tolist(),
            }
            with open(os.path.join(self.log_dir, 'q_diagnosis.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(dump, f, indent=2)
        return result

    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint"""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        
        checkpoint = {
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'pdn_actor': self.pdn_actor.state_dict(),
            'tn_actor': self.tn_actor.state_dict(),
            'q_network': self.coordinator.q_network.state_dict(),
            'target_q_network': self.coordinator.target_q_network.state_dict(),
            'log_alpha': self.training_manager.log_alpha.data,
            'obs_normalizer': self.obs_normalizer.get_state(),
            'reward_scaler': self.reward_scaler.get_state(),
            'lagrangian': (self.lagrangian.state_dict()
                           if self.use_lagrangian else None)
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_episodes = checkpoint.get('total_episodes', 0)
        
        self.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
        self.tn_actor.load_state_dict(checkpoint['tn_actor'])
        self.coordinator.q_network.load_state_dict(checkpoint['q_network'])
        self.coordinator.target_q_network.load_state_dict(checkpoint['target_q_network'])
        self.training_manager.log_alpha.data = checkpoint['log_alpha']
        
        if 'obs_normalizer' in checkpoint:
            self.obs_normalizer.set_state(checkpoint['obs_normalizer'])
        if 'reward_scaler' in checkpoint:
            self.reward_scaler.set_state(checkpoint['reward_scaler'])
        if self.use_lagrangian and checkpoint.get('lagrangian') is not None:
            self.lagrangian.load_state_dict(checkpoint['lagrangian'])
        
        print(f"Checkpoint loaded from {path}")
