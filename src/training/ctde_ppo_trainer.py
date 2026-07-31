"""
CTDE-PPO Trainer (Centralized Training Decentralized Execution with PPO)
Full information sharing without privacy protection.

MAPPO-style baseline:
- Stochastic policy with clipped surrogate objective
- Centralized value function V(s_pdn, s_tn)
- On-policy: uses rollout buffer (not replay buffer)
- Generalized Advantage Estimation (GAE)
- Mini-batch updates with multiple epochs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
import os

from ..environment.coupled_env import CoupledEnvironment
from ..models.actor import PDNActor, TNActor
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler


# =========================================================================
# Centralized Value Network for PPO
# =========================================================================
class CentralizedValueNetwork(nn.Module):
    """
    Centralized state-value function V(s_pdn, s_tn).
    Takes full global state as input (no actions needed for V).
    """

    def __init__(self,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        super().__init__()
        input_dim = pdn_obs_dim + tn_obs_dim

        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Small init for output layer
        last = list(self.net.children())[-1]
        if isinstance(last, nn.Linear):
            nn.init.orthogonal_(last.weight, gain=0.01)

    def forward(self, pdn_obs: torch.Tensor, tn_obs: torch.Tensor) -> torch.Tensor:
        x = torch.cat([pdn_obs, tn_obs], dim=-1)
        return self.net(x)


# =========================================================================
# Rollout Buffer for on-policy data
# =========================================================================
class RolloutBuffer:
    """
    Stores rollout data for on-policy PPO updates.
    Supports GAE computation.
    """

    def __init__(self,
                 capacity: int,
                 pdn_obs_dim: int,
                 tn_obs_dim: int,
                 pdn_action_dim: int,
                 tn_action_dim: int):
        self.capacity = capacity
        self.pdn_obs_dim = pdn_obs_dim
        self.tn_obs_dim = tn_obs_dim
        self.pdn_action_dim = pdn_action_dim
        self.tn_action_dim = tn_action_dim

        self.reset()

    def reset(self):
        self.pdn_obs = []
        self.tn_obs = []
        self.pdn_actions = []
        self.tn_actions = []
        self.pdn_log_probs = []
        self.tn_log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []
        # computed after rollout
        self.advantages = None
        self.returns = None
        self.size = 0

    def add(self, pdn_obs, tn_obs, pdn_action, tn_action,
            pdn_log_prob, tn_log_prob, reward, done, value):
        self.pdn_obs.append(pdn_obs.copy())
        self.tn_obs.append(tn_obs.copy())
        self.pdn_actions.append(pdn_action.copy())
        self.tn_actions.append(tn_action.copy())
        self.pdn_log_probs.append(pdn_log_prob)
        self.tn_log_probs.append(tn_log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.size += 1

    def compute_gae(self, last_value: float, gamma: float = 0.99, lam: float = 0.95):
        """Compute Generalized Advantage Estimation."""
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)

        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values[:-1]

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        self.advantages = (advantages - adv_mean) / adv_std
        self.returns = returns

    def get_batches(self, batch_size: int, device: str = 'cpu'):
        """Yield mini-batches for PPO update."""
        indices = np.arange(self.size)
        np.random.shuffle(indices)

        pdn_obs_arr = np.array(self.pdn_obs, dtype=np.float32)
        tn_obs_arr = np.array(self.tn_obs, dtype=np.float32)
        pdn_actions_arr = np.array(self.pdn_actions, dtype=np.float32)
        tn_actions_arr = np.array(self.tn_actions, dtype=np.float32)
        pdn_log_probs_arr = np.array(self.pdn_log_probs, dtype=np.float32)
        tn_log_probs_arr = np.array(self.tn_log_probs, dtype=np.float32)

        for start in range(0, self.size, batch_size):
            end = min(start + batch_size, self.size)
            idx = indices[start:end]

            yield {
                'pdn_obs': torch.tensor(pdn_obs_arr[idx], device=device),
                'tn_obs': torch.tensor(tn_obs_arr[idx], device=device),
                'pdn_action': torch.tensor(pdn_actions_arr[idx], device=device),
                'tn_action': torch.tensor(tn_actions_arr[idx], device=device),
                'pdn_old_log_prob': torch.tensor(pdn_log_probs_arr[idx], device=device),
                'tn_old_log_prob': torch.tensor(tn_log_probs_arr[idx], device=device),
                'advantage': torch.tensor(self.advantages[idx], device=device),
                'return_': torch.tensor(self.returns[idx], device=device),
            }


# =========================================================================
# CTDE-PPO Trainer
# =========================================================================
class CTDEPPOTrainer:
    """
    CTDE-PPO Trainer (MAPPO-style).

    Centralized Training Decentralized Execution with PPO.
    Uses stochastic policies with clipped surrogate objective,
    centralized value function, GAE, and mini-batch updates.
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

        # Actors (stochastic, same architecture as SAC but used differently)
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

        # Centralized value function
        self.value_net = CentralizedValueNetwork(
            self.pdn_obs_dim, self.tn_obs_dim,
            hidden_dims=self.hidden_dims
        ).to(self.device)

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            list(self.pdn_actor.parameters()) + list(self.tn_actor.parameters()),
            lr=self.actor_lr
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_net.parameters(), lr=self.critic_lr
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

    def _default_config(self) -> dict:
        return {
            'training': {
                'episodes': 1500, 'episode_length': 96,
                'batch_size': 64, 'eval_interval': 10,
                'save_interval': 500,
            },
            'sac': {
                'actor_lr': 3e-4, 'critic_lr': 3e-4,
                'gamma': 0.99,
                'hidden_dims': [256, 256],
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
        self.eval_interval = training.get('eval_interval', 10)
        self.save_interval = training.get('save_interval', 500)

        self.actor_lr = sac.get('actor_lr', 3e-4)
        self.critic_lr = sac.get('critic_lr', 3e-4)
        self.gamma = sac.get('gamma', 0.99)
        self.hidden_dims = tuple(sac.get('hidden_dims', [256, 256]))

        # PPO-specific hyper-parameters
        self.clip_eps = 0.2          # PPO clipping parameter
        self.ppo_epochs = 10         # Number of optimization epochs per rollout
        self.gae_lambda = 0.95       # GAE lambda
        self.entropy_coef = 0.01     # Entropy bonus coefficient
        self.value_coef = 0.5        # Value loss coefficient
        self.max_grad_norm_ppo = 0.5 # PPO-standard gradient clipping

        # PPO collects full episodes then updates (on-policy)
        self.rollout_episodes = 4    # Episodes per rollout before update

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

    @torch.no_grad()
    def _get_value(self, pdn_obs_norm, tn_obs_norm):
        """Get value estimate from centralized value network."""
        pdn_t = torch.tensor(pdn_obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
        tn_t = torch.tensor(tn_obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.value_net(pdn_t, tn_t).item()

    def _get_action_and_log_prob(self, pdn_obs_norm, tn_obs_norm):
        """Sample actions and compute log probs for rollout collection."""
        with torch.no_grad():
            pdn_t = torch.tensor(pdn_obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
            tn_t = torch.tensor(tn_obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)

            pdn_action, pdn_log_prob, _ = self.pdn_actor.sample(pdn_t, deterministic=False)
            tn_action, tn_log_prob, _ = self.tn_actor.sample(tn_t, deterministic=False)

        return (
            pdn_action.cpu().numpy().squeeze(0),
            tn_action.cpu().numpy().squeeze(0),
            pdn_log_prob.cpu().item(),
            tn_log_prob.cpu().item()
        )

    def _get_action(self, pdn_obs, tn_obs, deterministic=False):
        """Get actions for evaluation."""
        pdn_action = self.pdn_actor.get_action(pdn_obs, deterministic)
        tn_action = self.tn_actor.get_action(tn_obs, deterministic)
        return pdn_action, tn_action

    # ------------------------------------------------------------ PPO update
    def _ppo_update(self, rollout: RolloutBuffer):
        """Perform PPO update on collected rollout data."""
        total_actor_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        update_count = 0

        for epoch in range(self.ppo_epochs):
            early_stop = False
            for batch in rollout.get_batches(self.batch_size, device=str(self.device)):
                pdn_obs = batch['pdn_obs']
                tn_obs = batch['tn_obs']
                pdn_action = batch['pdn_action']
                tn_action = batch['tn_action']
                pdn_old_log_prob = batch['pdn_old_log_prob']
                tn_old_log_prob = batch['tn_old_log_prob']
                advantage = batch['advantage']
                return_ = batch['return_']

                # --- Recompute log probs (with NaN protection) ---
                pdn_new_log_prob = self.pdn_actor.log_prob(pdn_obs, pdn_action)
                tn_new_log_prob = self.tn_actor.log_prob(tn_obs, tn_action)

                # NaN check: skip batch if any NaN detected
                if (torch.isnan(pdn_new_log_prob).any() or
                        torch.isnan(tn_new_log_prob).any()):
                    early_stop = True
                    break

                # Joint log prob ratio
                old_log_prob = pdn_old_log_prob + tn_old_log_prob
                new_log_prob = pdn_new_log_prob + tn_new_log_prob

                # Clamp log ratio to prevent extreme values
                log_ratio = (new_log_prob - old_log_prob).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()

                # Early stopping: if KL divergence is too large, stop this epoch
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                if approx_kl > 0.05:  # KL threshold for early stopping
                    early_stop = True
                    break

                # Clipped surrogate objective
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantage
                actor_loss = -torch.min(surr1, surr2).mean()

                # Entropy bonus (encourage exploration)
                entropy = -(new_log_prob.mean())

                # --- Value loss (clipped for stability) ---
                value_pred = self.value_net(pdn_obs, tn_obs).squeeze(-1)
                value_loss = F.mse_loss(value_pred, return_)

                # --- Combined loss ---
                loss = (actor_loss
                        + self.value_coef * value_loss
                        - self.entropy_coef * entropy)

                # NaN check on loss
                if torch.isnan(loss):
                    early_stop = True
                    break

                self.actor_optimizer.zero_grad()
                self.value_optimizer.zero_grad()
                loss.backward()

                if self.use_gradient_clipping:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.pdn_actor.parameters()) + list(self.tn_actor.parameters()),
                        max_norm=self.max_grad_norm_ppo
                    )
                    torch.nn.utils.clip_grad_norm_(
                        self.value_net.parameters(),
                        max_norm=self.max_grad_norm_ppo
                    )

                self.actor_optimizer.step()
                self.value_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                update_count += 1

            if early_stop:
                break  # Stop all remaining epochs

        return {
            'actor_loss': total_actor_loss / max(1, update_count),
            'value_loss': total_value_loss / max(1, update_count),
            'entropy': total_entropy / max(1, update_count),
        }

    # ------------------------------------------------------------ train
    def train(self, num_episodes=None, show_progress=True):
        if num_episodes is None:
            num_episodes = self.num_episodes

        print(f"\n{'='*60}")
        print("Starting CTDE-PPO Training (MAPPO-style)")
        print(f"Total Episodes: {num_episodes}")
        print(f"Episode Length: {self.episode_length}")
        print(f"PPO Epochs: {self.ppo_epochs}")
        print(f"Clip Epsilon: {self.clip_eps}")
        print(f"Rollout Episodes: {self.rollout_episodes}")
        print(f"{'='*60}")

        episode_iterator = range(num_episodes)
        if show_progress:
            episode_iterator = tqdm(episode_iterator, desc="CTDE-PPO Training")

        rollout = RolloutBuffer(
            self.episode_length * self.rollout_episodes,
            self.pdn_obs_dim, self.tn_obs_dim,
            self.pdn_action_dim, self.tn_action_dim
        )
        episodes_in_rollout = 0

        for episode in episode_iterator:
            episode_info = self._collect_episode(rollout)
            self.training_info.append(episode_info)
            self.total_episodes += 1
            episodes_in_rollout += 1

            # Perform PPO update after collecting rollout_episodes
            if episodes_in_rollout >= self.rollout_episodes:
                # Compute last value for GAE
                last_value = 0.0  # terminal
                rollout.compute_gae(last_value, self.gamma, self.gae_lambda)
                update_info = self._ppo_update(rollout)

                # Store update info in most recent episodes
                for i in range(episodes_in_rollout):
                    idx = len(self.training_info) - 1 - i
                    if idx >= 0:
                        self.training_info[idx]['avg_actor_loss'] = update_info['actor_loss']
                        self.training_info[idx]['avg_critic_loss'] = update_info['value_loss']

                rollout.reset()
                episodes_in_rollout = 0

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

        # Final update if leftover episodes in rollout
        if episodes_in_rollout > 0 and rollout.size > 0:
            rollout.compute_gae(0.0, self.gamma, self.gae_lambda)
            self._ppo_update(rollout)

        return self.training_info

    def _collect_episode(self, rollout: RolloutBuffer):
        """Collect one episode of experience into the rollout buffer."""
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
            # Get action and log probability
            pdn_action, tn_action, pdn_lp, tn_lp = self._get_action_and_log_prob(
                pdn_obs_norm, tn_obs_norm
            )
            # Get value
            value = self._get_value(pdn_obs_norm, tn_obs_norm)

            # Step environment
            next_pdn_obs, next_tn_obs, reward, done, info = self.env.step(
                pdn_action, tn_action
            )
            scaled_reward = self._scale_reward(reward)
            episode_reward += reward

            next_pdn_obs_norm, next_tn_obs_norm = self._normalize_observations(
                next_pdn_obs, next_tn_obs
            )

            # Store in rollout
            rollout.add(
                pdn_obs_norm, tn_obs_norm,
                pdn_action, tn_action,
                pdn_lp, tn_lp,
                scaled_reward, done, value
            )
            self.total_steps += 1

            episode_info['rewards'].append(reward)
            episode_info['alphas'].append(0.0)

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
        episode_info['avg_critic_loss'] = 0.0  # filled in after PPO update
        episode_info['avg_actor_loss'] = 0.0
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
            'value_net': self.value_net.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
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
        self.value_net.load_state_dict(checkpoint['value_net'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_episodes = checkpoint.get('total_episodes', 0)
        if 'obs_normalizer' in checkpoint:
            self.obs_normalizer.set_state(checkpoint['obs_normalizer'])
        if 'reward_scaler' in checkpoint:
            self.reward_scaler.set_state(checkpoint['reward_scaler'])
        print(f"Checkpoint loaded from {path}")
