"""
Stable Embedding-SAC trainer: private embedding fusion + Lagrangian + fixed reward scale.
Aligned with SACTrainerNew / config_coupling_vfl_stable.yaml.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from ..environment.coupled_env import CoupledEnvironment
from ..federated.coordinator_embedding import (
    FederatedEmbeddingCoordinator,
    FederatedEmbeddingTrainingManager,
)
from ..models.actor import PDNActor, TNActor
from ..utils.lagrangian import LagrangianManager
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from .replay_buffer import ReplayBuffer


class EmbeddingSACTrainer:
    """VFL-SAC with privacy-compliant multi-dimensional embeddings."""

    def __init__(
        self,
        env: CoupledEnvironment,
        config: Optional[dict] = None,
        device: str = "cpu",
        log_dir: Optional[str] = None,
    ):
        self.env = env
        self.config = config or {}
        self.device = torch.device(device)
        self.log_dir = log_dir
        self._load_config()

        self.pdn_obs_dim = env.get_pdn_observation_dim()
        self.tn_obs_dim = env.get_tn_observation_dim()
        self.pdn_action_dim = env.get_pdn_action_dim()
        self.tn_action_dim = env.get_tn_action_dim()

        self.pdn_actor = PDNActor(
            self.pdn_obs_dim,
            self.pdn_action_dim,
            hidden_dims=self.hidden_dims,
            price_offset_min=self.price_offset_min,
            price_offset_max=self.price_offset_max,
        ).to(self.device)
        self.tn_actor = TNActor(
            self.tn_obs_dim,
            self.tn_action_dim,
            hidden_dims=self.hidden_dims,
            toll_min=self.toll_min,
            toll_max=self.toll_max,
        ).to(self.device)

        releases = max(1, self.episode_length * self.gradient_steps)
        self.coordinator = FederatedEmbeddingCoordinator(
            self.pdn_obs_dim,
            self.tn_obs_dim,
            self.pdn_action_dim,
            self.tn_action_dim,
            embedding_dim=self.embedding_dim,
            embedding_hidden_dims=self.embedding_hidden_dims,
            fusion_hidden_dims=self.fusion_hidden_dims,
            use_dp=self.use_dp,
            dp_rho_total=self.dp_rho_total,
            dp_delta=self.dp_delta,
            dp_clip_norm=self.dp_clip_norm,
            dp_releases_per_episode=releases,
            critic_noise_mode=self.critic_noise_mode,
            critic_noise_seed=self.critic_noise_seed,
            target_noise_mode=self.target_noise_mode,
            target_noise_seed=self.target_noise_seed,
            tau=self.tau,
            device=device,
        )
        self.training_manager = FederatedEmbeddingTrainingManager(
            self.coordinator,
            self.pdn_actor,
            self.tn_actor,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            alpha_lr=self.alpha_lr,
            gamma=self.gamma,
            tau=self.tau,
            target_entropy=None,
            auto_alpha=self.auto_alpha,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm,
            policy_delay=self.policy_delay,
            device=device,
        )

        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.pdn_obs_dim,
            self.tn_obs_dim,
            self.pdn_action_dim,
            self.tn_action_dim,
            window_size=None,
        )
        self.obs_normalizer = ObservationNormalizer(
            {"pdn": self.pdn_obs_dim, "tn": self.tn_obs_dim}
        )
        scale = self.config.get("normalization", {}).get("reward_scale_factor", 100.0)
        self.reward_scaler = RewardScaler(method="constant", scale_factor=scale)

        lag_cfg = self.config.get("lagrangian", {})
        self.use_lagrangian = lag_cfg.get("enabled", False)
        if self.use_lagrangian:
            v_coef = self.config.get("reward", {}).get("voltage_penalty_coef", 1.0)
            self.lagrangian = LagrangianManager(
                lambda_v_init=lag_cfg.get("lambda_v_init", 1.0),
                lambda_b_init=lag_cfg.get("lambda_b_init", 1.0),
                dual_lr=lag_cfg.get("dual_lr", 0.05),
                lambda_max=lag_cfg.get("lambda_max", 500.0),
                c_v_scale=lag_cfg.get("c_v_scale", 10000.0),
                c_b_scale=lag_cfg.get("c_b_scale", 10.0),
                voltage_penalty_coef=v_coef,
                branch_penalty_coef=100.0,
            )

        self._init_schedulers()
        self.total_steps = 0
        self.total_episodes = 0
        self.training_info: List[dict] = []
        self.q_diag_samples: List[dict] = []

    def _load_config(self) -> None:
        sac = self.config.get("sac", {})
        train = self.config.get("training", {})
        fed = self.config.get("federated_embedding", self.config.get("federated", {}))
        action = self.config.get("action", {})

        self.actor_lr = sac.get("actor_lr", 5e-5)
        self.critic_lr = sac.get("critic_lr", 1e-4)
        self.alpha_lr = sac.get("alpha_lr", 1e-4)
        self.gamma = sac.get("gamma", 0.99)
        self.tau = sac.get("tau", 0.002)
        self.auto_alpha = sac.get("auto_alpha", True)
        self.hidden_dims = tuple(sac.get("hidden_dims", [256, 256]))
        self.embedding_dim = int(sac.get("embedding_dim", 16))
        self.embedding_hidden_dims = tuple(
            sac.get("embedding_hidden_dims", [128, 128])
        )
        self.fusion_hidden_dims = tuple(sac.get("fusion_hidden_dims", [256, 256]))
        self.use_lr_scheduler = sac.get("use_lr_scheduler", False)
        self.lr_scheduler_type = sac.get("lr_scheduler_type", "cosine")
        self.lr_decay_start = sac.get("lr_decay_start", 500)
        self.min_lr = sac.get("min_lr", 1e-5)
        self.use_gradient_clipping = sac.get("use_gradient_clipping", True)
        self.max_grad_norm = sac.get("max_grad_norm", 1.0)
        self.policy_delay = (
            sac.get("policy_delay", 3) if sac.get("use_policy_delay", True) else 1
        )

        self.total_episodes_target = train.get("total_episodes", 2500)
        self.episode_length = train.get("episode_length", 96)
        self.batch_size = train.get("batch_size", 512)
        self.buffer_size = train.get("replay_buffer_size", 1000000)
        self.warmup_steps = train.get("warmup_steps", 100000)
        self.gradient_steps = train.get(
            "gradient_steps_per_env_step", train.get("gradient_steps", 2)
        )

        self.use_dp = fed.get("use_dp", False)
        self.dp_rho_total = fed.get("dp_rho_total", 20.0)
        self.dp_delta = fed.get("dp_delta", 1e-5)
        self.dp_clip_norm = fed.get("dp_clip_norm", 1.0)
        self.critic_noise_mode = fed.get("critic_noise_mode", "fixed_per_step")
        self.critic_noise_seed = fed.get("critic_noise_seed", 100)
        self.target_noise_mode = fed.get("target_noise_mode", "fixed_per_step")
        self.target_noise_seed = fed.get("target_noise_seed", 100)

        self.price_offset_min = action.get("price_offset_min", -10.0)
        self.price_offset_max = action.get("price_offset_max", 10.0)
        self.toll_min = action.get("toll_min", 0.0)
        self.toll_max = action.get("toll_max", 10.0)
        self.normalize_states = self.config.get("normalization", {}).get(
            "normalize_states", True
        )

    def _init_schedulers(self) -> None:
        self.pdn_actor_scheduler = None
        self.tn_actor_scheduler = None
        self.critic_scheduler = None
        self.alpha_scheduler = None
        if not self.use_lr_scheduler:
            return
        from torch.optim.lr_scheduler import CosineAnnealingLR

        t_max = max(self.total_episodes_target - self.lr_decay_start, 1)
        self.pdn_actor_scheduler = CosineAnnealingLR(
            self.training_manager.pdn_actor_optimizer, T_max=t_max, eta_min=self.min_lr
        )
        self.tn_actor_scheduler = CosineAnnealingLR(
            self.training_manager.tn_actor_optimizer, T_max=t_max, eta_min=self.min_lr
        )
        self.critic_scheduler = CosineAnnealingLR(
            self.training_manager.critic_optimizer, T_max=t_max, eta_min=self.min_lr
        )
        if self.auto_alpha:
            self.alpha_scheduler = CosineAnnealingLR(
                self.training_manager.alpha_optimizer, T_max=t_max, eta_min=self.min_lr
            )

    def _normalize_observations(
        self, pdn_obs, tn_obs, update: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.normalize_states:
            return pdn_obs, tn_obs
        out = self.obs_normalizer.normalize(
            {"pdn": pdn_obs, "tn": tn_obs}, update=update
        )
        return out["pdn"], out["tn"]

    def _get_action(self, pdn_obs, tn_obs, deterministic: bool = False):
        return (
            self.pdn_actor.get_action(pdn_obs, deterministic),
            self.tn_actor.get_action(tn_obs, deterministic),
        )

    def _random_action(self):
        return (
            np.random.uniform(-1, 1, self.pdn_action_dim).astype(np.float32),
            np.random.uniform(-1, 1, self.tn_action_dim).astype(np.float32),
        )

    def train(
        self,
        num_episodes: Optional[int] = None,
        eval_interval: int = 10,
        save_interval: int = 100,
        verbose: bool = True,
    ) -> List[dict]:
        total = num_episodes if num_episodes is not None else self.total_episodes_target
        if verbose:
            print("=" * 60)
            print("Starting Private Embedding VFL-SAC Training")
            print(f"embedding_dim={self.embedding_dim}  use_dp={self.use_dp}")
            print(f"comm_dim/release={self.coordinator.communication_dim()}")
            if self.use_dp:
                print(
                    f"DP rho_total={self.dp_rho_total}  "
                    f"sigma={self.coordinator.dp_noise_std:.4f}  "
                    f"clip={self.dp_clip_norm}"
                )
            print("=" * 60)
        it = range(total)
        if verbose:
            it = tqdm(it, desc="Emb-VFL")
        for episode in it:
            ep = self._run_episode(is_warmup=(self.total_steps < self.warmup_steps))
            self.training_info.append(ep)
            self.total_episodes += 1
            if (episode + 1) % eval_interval == 0 and verbose:
                ev = self.evaluate(num_episodes=5)
                tqdm.write(
                    f"Episode {episode + 1}: Return={ev['episode_return']:.2f}"
                )
            if (episode + 1) % save_interval == 0 and self.log_dir:
                self.save_checkpoint(
                    os.path.join(self.log_dir, f"checkpoint_{episode + 1}.pt")
                )
            if self.use_lr_scheduler and self.total_episodes > self.lr_decay_start:
                for sch in (
                    self.pdn_actor_scheduler,
                    self.tn_actor_scheduler,
                    self.critic_scheduler,
                    self.alpha_scheduler,
                ):
                    if sch is not None:
                        sch.step()
        if self.log_dir:
            self._save_training_history()
        return self.training_info

    def _run_episode(self, is_warmup: bool = False) -> dict:
        pdn_obs, tn_obs = self.env.reset()
        pdn_n, tn_n = self._normalize_observations(pdn_obs, tn_obs)
        episode_reward = 0.0
        info = {
            "rewards": [],
            "critic_losses": [],
            "actor_losses": [],
            "alphas": [],
            "td_residuals": [],
            "charging_revenues": [],
            "congestion_costs": [],
            "carbon_costs": [],
            "voltage_violations": [],
            "branch_violations": [],
        }
        for _ in range(self.episode_length):
            if is_warmup:
                pa, ta = self._random_action()
            else:
                pa, ta = self._get_action(pdn_n, tn_n, deterministic=False)
            npo, nto, reward, done, env_info = self.env.step(pa, ta)
            rc = env_info.get("reward_components", {})
            if self.use_lagrangian:
                reward_tr = self.lagrangian.lagrangian_reward(
                    reward,
                    float(rc.get("voltage_violation", 0.0)),
                    float(rc.get("branch_violation", 0.0)),
                )
            else:
                reward_tr = reward
            scaled = self.reward_scaler.scale(reward_tr)
            episode_reward += reward
            npn, ntn = self._normalize_observations(npo, nto)
            self.replay_buffer.add(
                pdn_n, tn_n, pa, ta, scaled, npn, ntn, done
            )
            self.total_steps += 1
            if (not is_warmup) and self.replay_buffer.is_ready(self.batch_size):
                for _gs in range(self.gradient_steps):
                    batch = self.replay_buffer.sample(
                        self.batch_size, device=str(self.device)
                    )
                    u = self.training_manager.update(
                        batch["pdn_obs"],
                        batch["tn_obs"],
                        batch["pdn_action"],
                        batch["tn_action"],
                        batch["reward"],
                        batch["next_pdn_obs"],
                        batch["next_tn_obs"],
                        batch["done"],
                    )
                    info["critic_losses"].append(u.get("critic_loss", 0.0))
                    info["actor_losses"].append(u.get("actor_loss", 0.0))
                    info["alphas"].append(u.get("alpha", 0.0))
                    info["td_residuals"].append(u.get("td_residual", 0.0))
            info["rewards"].append(reward)
            info["charging_revenues"].append(rc.get("charging_revenue", 0))
            info["congestion_costs"].append(rc.get("congestion_cost", 0))
            info["carbon_costs"].append(rc.get("carbon_cost", 0))
            info["voltage_violations"].append(rc.get("voltage_violation", 0))
            info["branch_violations"].append(rc.get("branch_violation", 0))
            pdn_n, tn_n = npn, ntn
            if done:
                break

        dp = self.coordinator.end_episode_privacy()
        out = {
            "episode_return": episode_reward,
            "avg_reward": float(np.mean(info["rewards"])) if info["rewards"] else 0.0,
            "avg_critic_loss": float(np.mean(info["critic_losses"]))
            if info["critic_losses"]
            else 0.0,
            "avg_actor_loss": float(np.mean(info["actor_losses"]))
            if info["actor_losses"]
            else 0.0,
            "avg_alpha": float(np.mean(info["alphas"])) if info["alphas"] else 0.0,
            "avg_td_residual": float(np.mean(info["td_residuals"]))
            if info["td_residuals"]
            else 0.0,
            "total_steps": self.total_steps,
            "dp_episode_rho": dp["episode_rho"],
            "dp_episode_eps": dp["episode_eps"],
            "embedding_dim": self.embedding_dim,
            "comm_dim": self.coordinator.communication_dim(),
            "total_charging_revenue": float(np.sum(info["charging_revenues"])),
            "total_congestion_cost": float(np.sum(info["congestion_costs"])),
            "total_carbon_cost": float(np.sum(info["carbon_costs"])),
            "total_voltage_violation": float(np.sum(info["voltage_violations"])),
            "total_branch_violation": float(np.sum(info["branch_violations"])),
        }
        if self.use_lagrangian:
            out.update(self.lagrangian.end_episode())
        return out

    def evaluate(self, num_episodes: int = 10) -> dict:
        rets, rewards = [], []
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_n, tn_n = self._normalize_observations(pdn_obs, tn_obs, update=False)
            ep_r, step_rs = 0.0, []
            for _s in range(self.episode_length):
                pa, ta = self._get_action(pdn_n, tn_n, deterministic=True)
                npo, nto, r, done, _ = self.env.step(pa, ta)
                ep_r += r
                step_rs.append(r)
                pdn_n, tn_n = self._normalize_observations(npo, nto, update=False)
                if done:
                    break
            rets.append(ep_r)
            rewards.extend(step_rs)
        return {
            "episode_return": float(np.mean(rets)),
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
        }

    def collect_q_diagnosis(self, n_batches: int = 20) -> dict:
        """No-gradient diagnostic dump of embeddings and TD targets."""
        if not self.replay_buffer.is_ready(self.batch_size):
            return {"error": "buffer_not_ready"}
        rows = []
        self.coordinator.value_network.eval()
        with torch.no_grad():
            for _ in range(n_batches):
                batch = self.replay_buffer.sample(
                    self.batch_size, device=str(self.device)
                )
                pdn_emb, tn_emb = self.coordinator.value_network.get_embeddings(
                    batch["pdn_obs"],
                    batch["tn_obs"],
                    batch["pdn_action"],
                    batch["tn_action"],
                )
                q1, q2 = self.coordinator.value_network(
                    batch["pdn_obs"],
                    batch["tn_obs"],
                    batch["pdn_action"],
                    batch["tn_action"],
                    pdn_emb,
                    tn_emb,
                )
                q = torch.min(q1, q2)
                rows.append(
                    {
                        "pdn_emb_norm": pdn_emb.norm(dim=-1).cpu().numpy(),
                        "tn_emb_norm": tn_emb.norm(dim=-1).cpu().numpy(),
                        "pdn_emb_mean": pdn_emb.mean(dim=-1).cpu().numpy(),
                        "tn_emb_mean": tn_emb.mean(dim=-1).cpu().numpy(),
                        "q_global": q.squeeze(-1).cpu().numpy(),
                        "reward": batch["reward"].squeeze(-1).cpu().numpy(),
                    }
                )
        self.coordinator.value_network.train()
        # Stack
        out = {}
        for k in rows[0]:
            out[k] = np.concatenate([r[k] for r in rows])
        # Simple correlation between agent embedding means
        if len(out["pdn_emb_mean"]) > 2:
            out["corr_emb_mean"] = float(
                np.corrcoef(out["pdn_emb_mean"], out["tn_emb_mean"])[0, 1]
            )
        else:
            out["corr_emb_mean"] = float("nan")
        # Convert arrays for JSON later
        summary = {
            "n": int(len(out["q_global"])),
            "corr_emb_mean": out["corr_emb_mean"],
            "q_mean": float(np.mean(out["q_global"])),
            "q_std": float(np.std(out["q_global"])),
            "pdn_emb_norm_mean": float(np.mean(out["pdn_emb_norm"])),
            "tn_emb_norm_mean": float(np.mean(out["tn_emb_norm"])),
            "embedding_dim": self.embedding_dim,
            "comm_dim": self.coordinator.communication_dim(),
        }
        return summary

    def _save_training_history(self) -> None:
        import json

        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, "training_history.json")
        slim = []
        for ep in self.training_info:
            slim.append(
                {
                    k: (float(v) if isinstance(v, (float, np.floating, int)) else v)
                    for k, v in ep.items()
                    if not isinstance(v, (list, dict))
                }
            )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(slim, f, indent=2)

    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "pdn_actor": self.pdn_actor.state_dict(),
                "tn_actor": self.tn_actor.state_dict(),
                "value_network": self.coordinator.value_network.state_dict(),
                "target_value_network": self.coordinator.target_value_network.state_dict(),
                "log_alpha": self.training_manager.log_alpha.data,
                "obs_normalizer": self.obs_normalizer.get_state(),
                "reward_scaler": self.reward_scaler.get_state(),
                "embedding_dim": self.embedding_dim,
            },
            path,
        )
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.total_steps = ckpt.get("total_steps", 0)
        self.total_episodes = ckpt.get("total_episodes", 0)
        self.pdn_actor.load_state_dict(ckpt["pdn_actor"])
        self.tn_actor.load_state_dict(ckpt["tn_actor"])
        self.coordinator.value_network.load_state_dict(ckpt["value_network"])
        self.coordinator.target_value_network.load_state_dict(
            ckpt["target_value_network"]
        )
        self.training_manager.log_alpha.data = ckpt["log_alpha"]
        if "obs_normalizer" in ckpt:
            self.obs_normalizer.set_state(ckpt["obs_normalizer"])
        if "reward_scaler" in ckpt:
            self.reward_scaler.set_state(ckpt["reward_scaler"])
        print(f"Checkpoint loaded from {path}")
