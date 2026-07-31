"""
CTDE-SAC Trainer (Centralized Training Decentralized Execution)
Full information sharing without privacy protection.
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
from ..models.critic_ctde import CentralizedCritic, StructuredCentralizedCritic
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from ..utils.lagrangian import LagrangianManager
from .replay_buffer import ReplayBuffer


class CTDETrainingManager:
    """
    Training manager for CTDE-SAC.
    
    Uses centralized critic with full information sharing.
    No privacy protection mechanisms.
    """
    
    def __init__(self,
                 critic: CentralizedCritic,
                 pdn_actor: PDNActor,
                 tn_actor: TNActor,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 alpha_lr: float = 3e-4,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 target_entropy: Optional[float] = None,
                 auto_alpha: bool = True,
                 use_gradient_clipping: bool = True,
                 max_grad_norm: float = 10.0,
                 policy_delay: int = 2,
                 device: str = 'cpu'):
        """
        Initialize CTDE training manager.
        """
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.update_counter = 0
        
        # Gradient clipping
        self.use_gradient_clipping = use_gradient_clipping
        self.max_grad_norm = max_grad_norm
        
        # Networks
        self.critic = critic.to(self.device)
        self.critic_target = copy.deepcopy(critic).to(self.device)
        self.pdn_actor = pdn_actor.to(self.device)
        self.tn_actor = tn_actor.to(self.device)
        
        # Optimizers
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr
        )
        self.pdn_actor_optimizer = torch.optim.Adam(
            self.pdn_actor.parameters(), lr=actor_lr
        )
        self.tn_actor_optimizer = torch.optim.Adam(
            self.tn_actor.parameters(), lr=actor_lr
        )
        
        # Entropy temperature (alpha)
        self.auto_alpha = auto_alpha
        joint_action_dim = pdn_actor.action_dim + tn_actor.action_dim
        
        if target_entropy is None:
            self.target_entropy = -joint_action_dim
        else:
            self.target_entropy = target_entropy
        
        if auto_alpha:
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = 0.2
    
    def update(self,
               pdn_obs: torch.Tensor,
               tn_obs: torch.Tensor,
               pdn_action: torch.Tensor,
               tn_action: torch.Tensor,
               reward: torch.Tensor,
               next_pdn_obs: torch.Tensor,
               next_tn_obs: torch.Tensor,
               done: torch.Tensor) -> dict:
        """
        Perform one update step with TD3-style delayed policy update.
        """
        # Move to device
        pdn_obs = pdn_obs.to(self.device)
        tn_obs = tn_obs.to(self.device)
        pdn_action = pdn_action.to(self.device)
        tn_action = tn_action.to(self.device)
        reward = reward.to(self.device)
        next_pdn_obs = next_pdn_obs.to(self.device)
        next_tn_obs = next_tn_obs.to(self.device)
        done = done.to(self.device)
        
        self.update_counter += 1
        
        # Update critic (every step)
        critic_loss = self._update_critic(
            pdn_obs, tn_obs, pdn_action, tn_action,
            reward, next_pdn_obs, next_tn_obs, done
        )
        
        actor_loss = 0.0
        alpha_loss = 0.0
        
        # Delayed policy update: actor, temperature, and target only every d steps
        if self.update_counter % self.policy_delay == 0:
            actor_loss, log_prob = self._update_actors(pdn_obs, tn_obs)
            if self.auto_alpha:
                alpha_loss = self._update_alpha(log_prob)
            self._soft_update_target()
        
        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss,
            'alpha': self.alpha,
            'alpha_loss': alpha_loss
        }
    
    def _update_critic(self,
                       pdn_obs, tn_obs, pdn_action, tn_action,
                       reward, next_pdn_obs, next_tn_obs, done) -> float:
        """Update critic networks"""
        with torch.no_grad():
            # Sample next actions
            next_pdn_action, next_pdn_log_prob, _ = self.pdn_actor.sample(next_pdn_obs)
            next_tn_action, next_tn_log_prob, _ = self.tn_actor.sample(next_tn_obs)
            
            # Target Q-value
            next_q = self.critic_target.min_q(
                next_pdn_obs, next_tn_obs, next_pdn_action, next_tn_action
            )
            
            # Joint entropy
            next_log_prob = next_pdn_log_prob + next_tn_log_prob
            target_q = reward + self.gamma * (1 - done) * (
                next_q - self.alpha * next_log_prob.unsqueeze(-1)
            )
        
        # Current Q-values
        q1, q2 = self.critic(pdn_obs, tn_obs, pdn_action, tn_action)
        
        # Critic loss
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # Gradient clipping
        if self.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), 
                max_norm=self.max_grad_norm
            )
        
        self.critic_optimizer.step()
        
        return critic_loss.item()
    
    def _update_actors(self, pdn_obs, tn_obs) -> Tuple[float, torch.Tensor]:
        """Update actor networks"""
        # Sample actions
        pdn_action, pdn_log_prob, _ = self.pdn_actor.sample(pdn_obs)
        tn_action, tn_log_prob, _ = self.tn_actor.sample(tn_obs)
        
        # Q-value for current actions
        q1, q2 = self.critic(pdn_obs, tn_obs, pdn_action, tn_action)
        min_q = torch.min(q1, q2)
        
        # Joint log probability
        log_prob = pdn_log_prob + tn_log_prob
        
        # Actor loss: maximize Q - alpha * log_prob
        actor_loss = (self.alpha * log_prob.unsqueeze(-1) - min_q).mean()
        
        # Update both actors
        self.pdn_actor_optimizer.zero_grad()
        self.tn_actor_optimizer.zero_grad()
        actor_loss.backward()
        
        # Gradient clipping for actors
        if self.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.pdn_actor.parameters(), 
                max_norm=self.max_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                self.tn_actor.parameters(), 
                max_norm=self.max_grad_norm
            )
        
        self.pdn_actor_optimizer.step()
        self.tn_actor_optimizer.step()
        
        return actor_loss.item(), log_prob.detach()
    
    def _update_alpha(self, log_prob: torch.Tensor) -> float:
        """Update entropy temperature"""
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        self.alpha = self.log_alpha.exp().item()
        
        return alpha_loss.item()
    
    def _soft_update_target(self):
        """Soft update target networks"""
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )


class CTDESACTrainer:
    """
    CTDE-SAC Trainer.
    
    Centralized Training Decentralized Execution with full information sharing.
    Used as a baseline to show the performance upper bound.
    """
    
    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 device: str = 'cpu',
                 log_dir: Optional[str] = None):
        """Initialize CTDE-SAC trainer"""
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
        
        # Create actors (decentralized). build_pdn_actor defaults to flat and
        # selects the hierarchical station actor when configured.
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
        
        # Create centralized critic (full information sharing).
        # 'structured': domain encoders + joint fusion (full-rank cross-domain
        # coupling). 'flat': single joint MLP over the concatenated state.
        sac_cfg = self.config.get('sac', {})
        ctde_critic_type = str(sac_cfg.get('ctde_critic_type', 'flat')).lower()
        if ctde_critic_type == 'structured':
            local_hidden = int(sac_cfg.get('ctde_local_hidden_dim', 256))
            fusion_hidden = int(sac_cfg.get('ctde_fusion_hidden_dim', 266))
            self.critic = StructuredCentralizedCritic(
                self.pdn_obs_dim, self.tn_obs_dim,
                self.pdn_action_dim, self.tn_action_dim,
                local_hidden_dim=local_hidden,
                fusion_hidden_dim=fusion_hidden,
            ).to(self.device)
            self.critic_hidden_dims = (local_hidden, fusion_hidden)
        else:
            self.critic = CentralizedCritic(
                self.pdn_obs_dim, self.tn_obs_dim,
                self.pdn_action_dim, self.tn_action_dim,
                hidden_dims=self.hidden_dims
            ).to(self.device)
        
        # Create training manager
        self.training_manager = CTDETrainingManager(
            self.critic,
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
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                self.tn_actor_scheduler = CosineAnnealingLR(
                    self.training_manager.tn_actor_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                self.critic_scheduler = CosineAnnealingLR(
                    self.training_manager.critic_optimizer,
                    T_max=self.num_episodes,
                    eta_min=self.min_lr
                )
                if self.auto_alpha:
                    self.alpha_scheduler = CosineAnnealingLR(
                        self.training_manager.alpha_optimizer,
                        T_max=self.num_episodes,
                        eta_min=self.min_lr
                    )
            else:
                raise ValueError(f"Unknown lr_scheduler_type: {self.lr_scheduler_type}")
        else:
            self.pdn_actor_scheduler = None
            self.tn_actor_scheduler = None
            self.critic_scheduler = None
            self.alpha_scheduler = None
        
        # Create replay buffer
        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim
        )
        
        # Normalization and scaling
        self.obs_normalizer = ObservationNormalizer({
            'pdn': self.pdn_obs_dim,
            'tn': self.tn_obs_dim
        })
        reward_scale_factor = self.config.get('normalization', {}).get(
            'reward_scale_factor', 100.0)
        self.reward_scaler = RewardScaler(method='constant',
                                          scale_factor=reward_scale_factor)
        
        # Lagrangian constraint manager (CMDP: voltage + branch-flow). Uses the
        # off-policy-correct API: transition_terms stores the constraint costs,
        # and replay_reward re-applies the *current* dual variables each update.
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
                'target_entropy': 2,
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
        
        # TD3-style delayed policy update
        self.use_policy_delay = sac.get('use_policy_delay', True)
        self.policy_delay = sac.get('policy_delay', 2) if self.use_policy_delay else 1

        # Gradient clipping parameters
        self.use_gradient_clipping = sac.get('use_gradient_clipping', True)
        self.max_grad_norm = sac.get('max_grad_norm', 10.0)
        norm = self.config.get('normalization', {})
        action = self.config.get('action_space', {})
        
        # Training parameters
        self.num_episodes = training.get('episodes', 1500)
        self.episode_length = training.get('episode_length', 96)  # 15-min resolution
        self.batch_size = training.get('batch_size', 64)
        self.buffer_size = training.get('buffer_size', 100000)
        self.warmup_steps = training.get('warmup_steps', 10000)
        self.gradient_steps = training.get('gradient_steps', 2)
        self.eval_interval = training.get('eval_interval', 10)
        self.save_interval = training.get('save_interval', 500)
        
        # SAC parameters
        self.actor_lr = sac.get('actor_lr', 3e-4)
        self.critic_lr = sac.get('critic_lr', 3e-4)
        self.alpha_lr = sac.get('alpha_lr', 3e-4)
        self.gamma = sac.get('gamma', 0.99)
        self.tau = sac.get('tau', 0.005)
        self.hidden_dims = tuple(sac.get('hidden_dims', [256, 256]))
        self.auto_alpha = sac.get('auto_alpha', True)
        self.target_entropy = sac.get('target_entropy', 2)
        self.embedding_dim = sac.get('embedding_dim', 64)  # Not used in CTDE
        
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
    
    def _normalize_observations(self, pdn_obs: np.ndarray, 
                                 tn_obs: np.ndarray,
                                 update: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Normalize observations"""
        normalized = self.obs_normalizer.normalize(
            {'pdn': pdn_obs, 'tn': tn_obs},
            update=update
        )
        return normalized['pdn'], normalized['tn']
    
    def _scale_reward(self, reward: float) -> float:
        """Scale reward"""
        return self.reward_scaler.scale(reward)
    
    def _get_action(self, pdn_obs: np.ndarray, tn_obs: np.ndarray,
                    deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Get action from actors"""
        pdn_action = self.pdn_actor.get_action(pdn_obs, deterministic)
        tn_action = self.tn_actor.get_action(tn_obs, deterministic)
        return pdn_action, tn_action
    
    def _random_action(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get random action for warmup"""
        # IMPORTANT: policy/env action interface uses normalized actions in [-1, 1]
        pdn_action = np.random.uniform(-1.0, 1.0, self.pdn_action_dim).astype(np.float32)
        tn_action = np.random.uniform(-1.0, 1.0, self.tn_action_dim).astype(np.float32)
        return pdn_action, tn_action
    
    def train(self, num_episodes: Optional[int] = None, 
              show_progress: bool = True) -> List[dict]:
        """Train the agent"""
        if num_episodes is None:
            num_episodes = self.num_episodes
        
        print(f"\n{'='*60}")
        print("Starting CTDE-SAC Training (Centralized Critic)")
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
            episode_iterator = tqdm(episode_iterator, desc="CTDE Training")
        
        for episode in episode_iterator:
            episode_info = self._run_episode(
                is_warmup=(self.total_steps < self.warmup_steps)
            )
            
            self.training_info.append(episode_info)
            self.total_episodes += 1
            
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
            
            # Evaluation
            if (episode + 1) % self.eval_interval == 0:
                eval_info = self.evaluate()
                if show_progress:
                    msg = (f"Episode {episode + 1}: "
                           f"Return={eval_info['episode_return']:.2f}, "
                           f"Avg Reward={eval_info['avg_reward']:.4f}")
                    if self.use_lagrangian and (episode + 1) % 50 == 0:
                        msg += (f" | λ_V={episode_info.get('lambda_v',0):.1f}"
                                f" λ_B={episode_info.get('lambda_b',0):.1f}"
                                f" c_V={episode_info.get('avg_c_v',0):.3f}"
                                f" c_B={episode_info.get('avg_c_b',0):.3f}")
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
            
            # Lagrangian constraint adjustment (CMDP). transition_terms undoes
            # the env's fixed voltage/branch penalties and returns the base
            # reward plus normalized constraint costs; apply_current_multipliers
            # re-imposes them with the live dual variables. The base reward and
            # constraint costs are stored so replay can re-apply current lambda.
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

            # Normalize next observations
            next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                next_pdn_obs, next_tn_obs
            )

            # Store transition (CMDP terms stored for off-policy replay)
            self.replay_buffer.add(
                pdn_obs_norm, tn_obs_norm,
                pdn_action, tn_action,
                scaled_reward,
                next_pdn_obs_norm, next_tn_obs_norm,
                done,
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
        episode_info['total_steps'] = self.total_steps
        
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
        """Evaluate current policy"""
        total_return = 0.0
        all_rewards = []
        
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_obs_norm, tn_obs_norm = self._normalize_observations(pdn_obs, tn_obs, update=False)
            
            episode_reward = 0.0
            
            for _ in range(self.episode_length):
                pdn_action, tn_action = self._get_action(
                    pdn_obs_norm, tn_obs_norm, deterministic=True
                )
                
                next_pdn_obs, next_tn_obs, reward, done, _ = self.env.step(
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
    
    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint"""
        checkpoint = {
            'pdn_actor': self.pdn_actor.state_dict(),
            'tn_actor': self.tn_actor.state_dict(),
            'critic': self.training_manager.critic.state_dict(),
            'critic_target': self.training_manager.critic_target.state_dict(),
            'pdn_actor_optimizer': self.training_manager.pdn_actor_optimizer.state_dict(),
            'tn_actor_optimizer': self.training_manager.tn_actor_optimizer.state_dict(),
            'critic_optimizer': self.training_manager.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'obs_normalizer': self.obs_normalizer.get_state(),
            'reward_scaler': self.reward_scaler.get_state(),
            'lagrangian': (self.lagrangian.state_dict()
                           if self.use_lagrangian else None),
            'config': self.config
        }
        
        if self.training_manager.auto_alpha:
            checkpoint['log_alpha'] = self.training_manager.log_alpha.item()
            checkpoint['alpha_optimizer'] = self.training_manager.alpha_optimizer.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
        self.tn_actor.load_state_dict(checkpoint['tn_actor'])
        self.training_manager.critic.load_state_dict(checkpoint['critic'])
        self.training_manager.critic_target.load_state_dict(checkpoint['critic_target'])
        self.training_manager.pdn_actor_optimizer.load_state_dict(checkpoint['pdn_actor_optimizer'])
        self.training_manager.tn_actor_optimizer.load_state_dict(checkpoint['tn_actor_optimizer'])
        self.training_manager.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_episodes = checkpoint.get('total_episodes', 0)
        
        if 'obs_normalizer' in checkpoint:
            self.obs_normalizer.set_state(checkpoint['obs_normalizer'])
        if 'reward_scaler' in checkpoint:
            self.reward_scaler.set_state(checkpoint['reward_scaler'])
        if self.use_lagrangian and checkpoint.get('lagrangian') is not None:
            self.lagrangian.load_state_dict(checkpoint['lagrangian'])
        
        if self.training_manager.auto_alpha and 'log_alpha' in checkpoint:
            self.training_manager.log_alpha.data.fill_(checkpoint['log_alpha'])
            self.training_manager.alpha = self.training_manager.log_alpha.exp().item()
            self.training_manager.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
        
        print(f"Checkpoint loaded from {path}")
