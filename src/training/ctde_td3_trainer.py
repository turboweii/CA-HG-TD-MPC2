"""
CTDE-TD3 Trainer (Centralized Training Decentralized Execution with TD3)
Full information sharing without privacy protection.

Twin Delayed DDPG (TD3) variant:
- Deterministic policy with Gaussian exploration noise
- Twin Q-networks (clipped double Q-learning)
- Delayed policy updates
- Target policy smoothing
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
import copy
import os

from ..environment.coupled_env import CoupledEnvironment
from ..models.actor import PDNActor, TNActor
from ..models.critic_ctde import CentralizedCritic
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from .replay_buffer import ReplayBuffer


class CTDETD3TrainingManager:
    """
    Training manager for CTDE-TD3.

    Uses centralized critic with full information sharing.
    TD3 improvements over DDPG:
    1. Twin Q-networks (clipped double Q-learning)
    2. Delayed policy updates
    3. Target policy smoothing
    """

    def __init__(self,
                 critic: CentralizedCritic,
                 pdn_actor: PDNActor,
                 tn_actor: TNActor,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 policy_delay: int = 2,
                 target_noise_std: float = 0.2,
                 target_noise_clip: float = 0.5,
                 use_gradient_clipping: bool = True,
                 max_grad_norm: float = 10.0,
                 device: str = 'cpu'):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.target_noise_std = target_noise_std
        self.target_noise_clip = target_noise_clip

        # Gradient clipping
        self.use_gradient_clipping = use_gradient_clipping
        self.max_grad_norm = max_grad_norm

        # Networks
        self.critic = critic.to(self.device)
        self.critic_target = copy.deepcopy(critic).to(self.device)
        self.pdn_actor = pdn_actor.to(self.device)
        self.tn_actor = tn_actor.to(self.device)
        self.pdn_actor_target = copy.deepcopy(pdn_actor).to(self.device)
        self.tn_actor_target = copy.deepcopy(tn_actor).to(self.device)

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

        # Update counter for delayed policy update
        self.update_count = 0

    def _get_deterministic_action(self, actor, obs):
        """Get deterministic action from actor (tanh(mean))."""
        mean, _ = actor(obs)
        return torch.tanh(mean)

    def update(self,
               pdn_obs: torch.Tensor,
               tn_obs: torch.Tensor,
               pdn_action: torch.Tensor,
               tn_action: torch.Tensor,
               reward: torch.Tensor,
               next_pdn_obs: torch.Tensor,
               next_tn_obs: torch.Tensor,
               done: torch.Tensor) -> dict:
        # Move to device
        pdn_obs = pdn_obs.to(self.device)
        tn_obs = tn_obs.to(self.device)
        pdn_action = pdn_action.to(self.device)
        tn_action = tn_action.to(self.device)
        reward = reward.to(self.device)
        next_pdn_obs = next_pdn_obs.to(self.device)
        next_tn_obs = next_tn_obs.to(self.device)
        done = done.to(self.device)

        self.update_count += 1

        # --- Critic update (every step) ---
        critic_loss = self._update_critic(
            pdn_obs, tn_obs, pdn_action, tn_action,
            reward, next_pdn_obs, next_tn_obs, done
        )

        actor_loss = 0.0

        # --- Delayed policy update ---
        if self.update_count % self.policy_delay == 0:
            actor_loss = self._update_actors(pdn_obs, tn_obs)
            # Soft update ALL target networks
            self._soft_update_target()

        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss,
            'alpha': 0.0,   # No entropy temperature in TD3
            'alpha_loss': 0.0
        }

    def _update_critic(self,
                       pdn_obs, tn_obs, pdn_action, tn_action,
                       reward, next_pdn_obs, next_tn_obs, done) -> float:
        with torch.no_grad():
            # Target policy smoothing: add clipped noise to target actions
            next_pdn_action = self._get_deterministic_action(
                self.pdn_actor_target, next_pdn_obs
            )
            next_tn_action = self._get_deterministic_action(
                self.tn_actor_target, next_tn_obs
            )

            # Add smoothing noise
            pdn_noise = (torch.randn_like(next_pdn_action) * self.target_noise_std
                         ).clamp(-self.target_noise_clip, self.target_noise_clip)
            tn_noise = (torch.randn_like(next_tn_action) * self.target_noise_std
                        ).clamp(-self.target_noise_clip, self.target_noise_clip)

            next_pdn_action = (next_pdn_action + pdn_noise).clamp(-1.0, 1.0)
            next_tn_action = (next_tn_action + tn_noise).clamp(-1.0, 1.0)

            # Clipped double Q-learning
            next_q = self.critic_target.min_q(
                next_pdn_obs, next_tn_obs, next_pdn_action, next_tn_action
            )
            target_q = reward + self.gamma * (1 - done) * next_q

        # Current Q-values
        q1, q2 = self.critic(pdn_obs, tn_obs, pdn_action, tn_action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), max_norm=self.max_grad_norm
            )
        self.critic_optimizer.step()

        return critic_loss.item()

    def _update_actors(self, pdn_obs, tn_obs) -> float:
        # Deterministic policy gradient
        pdn_action = self._get_deterministic_action(self.pdn_actor, pdn_obs)
        tn_action = self._get_deterministic_action(self.tn_actor, tn_obs)

        # Use Q1 only for actor update (as in original TD3)
        q1 = self.critic.q1_forward(pdn_obs, tn_obs, pdn_action, tn_action)
        actor_loss = -q1.mean()

        self.pdn_actor_optimizer.zero_grad()
        self.tn_actor_optimizer.zero_grad()
        actor_loss.backward()

        if self.use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(
                self.pdn_actor.parameters(), max_norm=self.max_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                self.tn_actor.parameters(), max_norm=self.max_grad_norm
            )

        self.pdn_actor_optimizer.step()
        self.tn_actor_optimizer.step()

        return actor_loss.item()

    def _soft_update_target(self):
        for param, target_param in zip(
            self.critic.parameters(), self.critic_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        for param, target_param in zip(
            self.pdn_actor.parameters(), self.pdn_actor_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        for param, target_param in zip(
            self.tn_actor.parameters(), self.tn_actor_target.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )


class CTDETD3Trainer:
    """
    CTDE-TD3 Trainer.

    Centralized Training Decentralized Execution with TD3.
    Uses deterministic policy with Gaussian exploration noise,
    twin Q-networks, delayed policy updates, and target policy smoothing.
    """

    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 device: str = 'cpu',
                 log_dir: Optional[str] = None):
        self.env = env
        self.config = config or self._default_config()
        self.device = torch.device(device)
        self.log_dir = log_dir

        self._load_config()

        # Environment dimensions
        self.pdn_obs_dim = env.get_pdn_observation_dim()
        self.tn_obs_dim = env.get_tn_observation_dim()
        self.pdn_action_dim = env.get_pdn_action_dim()
        self.tn_action_dim = env.get_tn_action_dim()

        # Create actors (reuse SAC actor architecture, used deterministically)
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

        # Centralized critic
        self.critic = CentralizedCritic(
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim,
            hidden_dims=self.hidden_dims
        ).to(self.device)

        # Training manager
        self.training_manager = CTDETD3TrainingManager(
            self.critic, self.pdn_actor, self.tn_actor,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            gamma=self.gamma,
            tau=self.tau,
            policy_delay=self.policy_delay,
            target_noise_std=self.target_noise_std,
            target_noise_clip=self.target_noise_clip,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            device=device
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim
        )

        # Normalization and scaling
        self.obs_normalizer = ObservationNormalizer({
            'pdn': self.pdn_obs_dim, 'tn': self.tn_obs_dim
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

    # ------------------------------------------------------------------ config
    def _default_config(self) -> dict:
        return {
            'training': {
                'episodes': 1500, 'episode_length': 96,
                'batch_size': 64, 'buffer_size': 200000,
                'warmup_steps': 20000, 'gradient_steps': 2,
                'eval_interval': 10, 'save_interval': 500,
            },
            'sac': {   # reuse sac config section for hyper-params
                'actor_lr': 3e-4, 'critic_lr': 3e-4,
                'gamma': 0.99, 'tau': 0.005,
                'hidden_dims': [256, 256],
                'policy_delay': 2,
            },
            'normalization': {
                'reward_scale_min': -1.0, 'reward_scale_max': 1.0,
            },
            'action_space': {
                'price_offset_min': -10.0, 'price_offset_max': 10.0,
                'toll_min': 0.0, 'toll_max': 5.0,
            }
        }

    def _load_config(self):
        training = self.config.get('training', {})
        sac = self.config.get('sac', {})
        norm = self.config.get('normalization', {})
        action = self.config.get('action_space', {})

        self.use_gradient_clipping = sac.get('use_gradient_clipping', True)
        self.max_grad_norm = sac.get('max_grad_norm', 10.0)

        self.num_episodes = training.get('episodes', 1500)
        self.episode_length = training.get('episode_length', 96)
        self.batch_size = training.get('batch_size', 64)
        self.buffer_size = training.get('buffer_size', 100000)
        self.warmup_steps = training.get('warmup_steps', 10000)
        self.gradient_steps = training.get('gradient_steps', 2)
        self.eval_interval = training.get('eval_interval', 10)
        self.save_interval = training.get('save_interval', 500)

        self.actor_lr = sac.get('actor_lr', 3e-4)
        self.critic_lr = sac.get('critic_lr', 3e-4)
        self.gamma = sac.get('gamma', 0.99)
        self.tau = sac.get('tau', 0.005)
        self.hidden_dims = tuple(sac.get('hidden_dims', [256, 256]))

        # TD3-specific
        self.policy_delay = sac.get('policy_delay', 2)
        self.explore_noise_std = 0.1   # Gaussian exploration noise
        self.target_noise_std = 0.2    # Target policy smoothing noise
        self.target_noise_clip = 0.5   # Clip for target noise

        self.reward_scale_min = norm.get('reward_scale_min', -1.0)
        self.reward_scale_max = norm.get('reward_scale_max', 1.0)

        self.price_offset_min = action.get('price_offset_min', -10.0)
        self.price_offset_max = action.get('price_offset_max', 10.0)
        self.toll_min = action.get('toll_min', 0.0)
        self.toll_max = action.get('toll_max', 5.0)

    # ------------------------------------------------------------ helpers
    def _normalize_observations(self, pdn_obs, tn_obs, update=True):
        normalized = self.obs_normalizer.normalize(
            {'pdn': pdn_obs, 'tn': tn_obs}, update=update
        )
        return normalized['pdn'], normalized['tn']

    def _scale_reward(self, reward):
        return self.reward_scaler.scale(reward)

    def _get_action(self, pdn_obs, tn_obs, deterministic=False):
        """Deterministic action + optional Gaussian exploration noise."""
        pdn_action = self.pdn_actor.get_action(pdn_obs, deterministic=True)
        tn_action = self.tn_actor.get_action(tn_obs, deterministic=True)

        if not deterministic:
            pdn_action = pdn_action + np.random.normal(
                0, self.explore_noise_std, size=pdn_action.shape
            ).astype(np.float32)
            tn_action = tn_action + np.random.normal(
                0, self.explore_noise_std, size=tn_action.shape
            ).astype(np.float32)
            pdn_action = np.clip(pdn_action, -1.0, 1.0)
            tn_action = np.clip(tn_action, -1.0, 1.0)

        return pdn_action, tn_action

    def _random_action(self):
        pdn_action = np.random.uniform(-1.0, 1.0, self.pdn_action_dim).astype(np.float32)
        tn_action = np.random.uniform(-1.0, 1.0, self.tn_action_dim).astype(np.float32)
        return pdn_action, tn_action

    # ------------------------------------------------------------ train
    def train(self, num_episodes=None, show_progress=True):
        if num_episodes is None:
            num_episodes = self.num_episodes

        print(f"\n{'='*60}")
        print("Starting CTDE-TD3 Training (Deterministic Policy)")
        print(f"Total Episodes: {num_episodes}")
        print(f"Episode Length: {self.episode_length}")
        print(f"Warmup Steps: {self.warmup_steps}")
        print(f"Policy Delay: {self.policy_delay}")
        print(f"{'='*60}")

        episode_iterator = range(num_episodes)
        if show_progress:
            episode_iterator = tqdm(episode_iterator, desc="CTDE-TD3 Training")

        for episode in episode_iterator:
            episode_info = self._run_episode(
                is_warmup=(self.total_steps < self.warmup_steps)
            )
            self.training_info.append(episode_info)
            self.total_episodes += 1

            if (episode + 1) % self.eval_interval == 0:
                eval_info = self.evaluate()
                if show_progress:
                    tqdm.write(
                        f"Episode {episode + 1}: "
                        f"Return={eval_info['episode_return']:.2f}, "
                        f"Avg Reward={eval_info['avg_reward']:.4f}"
                    )

            if self.log_dir and (episode + 1) % self.save_interval == 0:
                self.save_checkpoint(os.path.join(
                    self.log_dir, f"checkpoint_{episode + 1}.pt"
                ))

        return self.training_info

    def _run_episode(self, is_warmup=False):
        pdn_obs, tn_obs = self.env.reset()
        pdn_obs_norm, tn_obs_norm = self._normalize_observations(
            pdn_obs, tn_obs, update=True
        )

        episode_reward = 0.0
        episode_info = {
            'rewards': [], 'critic_losses': [], 'actor_losses': [],
            'alphas': [],
            'charging_revenues': [], 'local_gen_costs': [],
            'grid_purchase_costs': [], 'congestion_costs': [],
            'carbon_costs': [], 'voltage_violations': [],
            'grid_purchases': [], 'avg_voltages': [],
            'min_voltages': [], 'max_voltages': []
        }

        for step in range(self.episode_length):
            if is_warmup:
                pdn_action, tn_action = self._random_action()
            else:
                pdn_action, tn_action = self._get_action(
                    pdn_obs_norm, tn_obs_norm, deterministic=False
                )

            next_pdn_obs, next_tn_obs, reward, done, info = self.env.step(
                pdn_action, tn_action
            )
            scaled_reward = self._scale_reward(reward)
            episode_reward += reward

            next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                next_pdn_obs, next_tn_obs
            )

            self.replay_buffer.add(
                pdn_obs_norm, tn_obs_norm,
                pdn_action, tn_action,
                scaled_reward,
                next_pdn_obs_norm, next_tn_obs_norm, done
            )
            self.total_steps += 1

            if not is_warmup and self.replay_buffer.is_ready(self.batch_size):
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
                    episode_info['critic_losses'].append(update_info.get('critic_loss', 0))
                    episode_info['actor_losses'].append(update_info.get('actor_loss', 0))
                    episode_info['alphas'].append(0.0)

            episode_info['rewards'].append(reward)

            rc = info.get('reward_components', {})
            episode_info['charging_revenues'].append(rc.get('charging_revenue', 0))
            episode_info['local_gen_costs'].append(rc.get('local_gen_cost', 0))
            episode_info['grid_purchase_costs'].append(rc.get('grid_purchase_cost', 0))
            episode_info['congestion_costs'].append(rc.get('congestion_cost', 0))
            episode_info['carbon_costs'].append(rc.get('carbon_cost', 0))
            episode_info['voltage_violations'].append(rc.get('voltage_violation', 0))
            episode_info['grid_purchases'].append(rc.get('grid_purchase', 0))
            episode_info['avg_voltages'].append(rc.get('avg_voltage', 1.0))
            episode_info['min_voltages'].append(rc.get('min_voltage', 1.0))
            episode_info['max_voltages'].append(rc.get('max_voltage', 1.0))

            pdn_obs_norm = next_pdn_obs_norm
            tn_obs_norm = next_tn_obs_norm
            if done:
                break

        episode_info['episode_return'] = episode_reward
        episode_info['avg_reward'] = np.mean(episode_info['rewards'])
        episode_info['avg_critic_loss'] = (
            np.mean(episode_info['critic_losses']) if episode_info['critic_losses'] else 0
        )
        episode_info['avg_actor_loss'] = (
            np.mean(episode_info['actor_losses']) if episode_info['actor_losses'] else 0
        )
        episode_info['avg_alpha'] = 0.0
        episode_info['total_steps'] = self.total_steps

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

    def evaluate(self, num_episodes=1):
        total_return = 0.0
        all_rewards = []
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_obs_norm, tn_obs_norm = self._normalize_observations(
                pdn_obs, tn_obs, update=False
            )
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

    def save_checkpoint(self, path):
        checkpoint = {
            'pdn_actor': self.pdn_actor.state_dict(),
            'tn_actor': self.tn_actor.state_dict(),
            'pdn_actor_target': self.training_manager.pdn_actor_target.state_dict(),
            'tn_actor_target': self.training_manager.tn_actor_target.state_dict(),
            'critic': self.training_manager.critic.state_dict(),
            'critic_target': self.training_manager.critic_target.state_dict(),
            'pdn_actor_optimizer': self.training_manager.pdn_actor_optimizer.state_dict(),
            'tn_actor_optimizer': self.training_manager.tn_actor_optimizer.state_dict(),
            'critic_optimizer': self.training_manager.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'obs_normalizer': self.obs_normalizer.get_state(),
            'reward_scaler': self.reward_scaler.get_state(),
            'config': self.config
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
        self.tn_actor.load_state_dict(checkpoint['tn_actor'])
        self.training_manager.pdn_actor_target.load_state_dict(checkpoint['pdn_actor_target'])
        self.training_manager.tn_actor_target.load_state_dict(checkpoint['tn_actor_target'])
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
        print(f"Checkpoint loaded from {path}")
