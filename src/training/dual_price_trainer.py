"""
Dual-Price (ADMM consensus) Coordination Trainer.

Goal
----
Replace the old global Q^tot + mixer with two purely-LOCAL critics (one per
operator) and coordinate them through an ADMM consensus on the physical coupling
variable z (per-FCS charging power).  Only a low-dimensional dual price lambda
and the consensus references z_tilde are exchanged between the two operators
every K steps, so the scheme is privacy-friendly (lambda / z_tilde can be DP
protected) and never shares per-step global rewards or raw observations.

Three modes share the SAME local-critic architecture and differ ONLY in the
per-step reward (and, for 'dual', in PDN's extra planning action z^alpha):

  - 'independent' : agent m trained on its own local reward r^m only.
  - 'dual'        : full ADMM consensus (see below).
  - 'global'      : both agents trained on social welfare r = r^alpha + r^beta
                    (decentralised critics but shared global reward -> reference).

ADMM consensus (the proposed method)
------------------------------------
Constraint: PDN's *planned* charging load z^alpha must equal TN's *induced*
charging load z^beta at every coupled bus j.  z^alpha is an internal planning
action component of the PDN policy (alpha^alpha_t = (a^alpha_t, z^alpha_t)); it
does NOT enter the environment (PDN cannot see TN-private real load).  z^beta_t
is the actual charging power induced by the TN policy and the public prices.

Augmented per-step rewards (lambda, z_tilde frozen during the inner RL loop):

  r_tilde^alpha = r^alpha - sum_j lambda_j z^alpha_j - (rho/2) sum_j (z^alpha_j - z_tilde^beta_j)^2
  r_tilde^beta  = r^beta  + sum_j lambda_j z^beta_j  - (rho/2) sum_j (z^beta_j  - z_tilde^alpha_j)^2

Outer (slow) updates every K steps -- the only inter-operator communication:
  z_bar^alpha, z_bar^beta = period means of z^alpha, z^beta
  lambda      <- clip( lambda + rho_dual (z_bar^alpha - z_bar^beta) )   (dual ascent)
  z_tilde^*   <- EMA( z_bar^* )                                          (consensus refs)

Base local reward decomposition (exact; r^alpha + r^beta == env social welfare,
each domain accounting for ITS OWN components only):
  r^alpha (PDN) = total_revenue - total_gen_cost - carbon_energy_cost - voltage_violation
  r^beta  (TN)  = - congestion_cost - carbon_gv_cost
  z (coupling)  = e_bar * ev_demand   (charging power per FCS, MW)
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple

from ..environment.coupled_env import CoupledEnvironment
from ..utils.normalization import ObservationNormalizer
from ..utils.reward_scaling import RewardScaler
from .independent_trainer import IndependentSACAgent


class DualPriceTrainer:
    """Trainer supporting independent / dual(ADMM) / global coordination modes."""

    VALID_MODES = ('independent', 'dual', 'global')

    def __init__(self,
                 env: CoupledEnvironment,
                 config: Optional[dict] = None,
                 mode: str = 'dual',
                 device: str = 'cpu',
                 log_dir: Optional[str] = None,
                 seed: Optional[int] = None):
        assert mode in self.VALID_MODES, f"mode must be one of {self.VALID_MODES}"
        self.env = env
        self.config = config or {}
        self.mode = mode
        self.device = torch.device(device)
        self.log_dir = log_dir

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self._load_config()

        # Environment dimensions
        self.pdn_obs_dim = env.get_pdn_observation_dim()
        self.tn_obs_dim = env.get_tn_observation_dim()
        self.pdn_action_dim = env.get_pdn_action_dim()
        self.tn_action_dim = env.get_tn_action_dim()
        self.n_c = self.pdn_action_dim  # number of FCS = coupling dimension
        self.e_bar = float(getattr(env, 'e_bar', 0.05))
        self.carbon_price = float(getattr(env, 'carbon_price', 5.0))

        # In 'dual' mode the PDN policy gets n_c extra planning outputs (z^alpha),
        # and BOTH policies observe the broadcast coordination signals so they can
        # actually react to them: PDN sees [z_tilde^beta, lambda], TN sees
        # [z_tilde^alpha, lambda]  (2*n_c extra observation features each).
        self.use_planning = (self.mode == 'dual')
        self.coord_feat_dim = 2 * self.n_c if self.use_planning else 0
        self.pdn_full_action_dim = self.pdn_action_dim + (self.n_c if self.use_planning else 0)
        self.pdn_in_dim = self.pdn_obs_dim + self.coord_feat_dim
        self.tn_in_dim = self.tn_obs_dim + self.coord_feat_dim

        # Two local SAC agents (twin critics, TD3-delay). Identical for all modes
        # except PDN's action dim (planning head) and the coordination features
        # appended to observations (both only in 'dual').
        self.pdn_agent = IndependentSACAgent(
            self.pdn_in_dim, self.pdn_full_action_dim,
            action_low=-np.ones(self.pdn_full_action_dim, dtype=np.float32),
            action_high=np.ones(self.pdn_full_action_dim, dtype=np.float32),
            hidden_dims=self.hidden_dims,
            actor_lr=self.actor_lr, critic_lr=self.critic_lr, alpha_lr=self.alpha_lr,
            gamma=self.gamma, tau=self.tau,
            target_entropy=-self.pdn_full_action_dim, auto_alpha=self.auto_alpha,
            buffer_size=self.buffer_size, policy_delay=self.policy_delay,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm, device=device, name='pdn')
        self.tn_agent = IndependentSACAgent(
            self.tn_in_dim, self.tn_action_dim,
            action_low=-np.ones(self.tn_action_dim, dtype=np.float32),
            action_high=np.ones(self.tn_action_dim, dtype=np.float32),
            hidden_dims=self.hidden_dims,
            actor_lr=self.actor_lr, critic_lr=self.critic_lr, alpha_lr=self.alpha_lr,
            gamma=self.gamma, tau=self.tau,
            target_entropy=-self.tn_action_dim, auto_alpha=self.auto_alpha,
            buffer_size=self.buffer_size, policy_delay=self.policy_delay,
            use_gradient_clipping=self.use_gradient_clipping,
            max_grad_norm=self.max_grad_norm, device=device, name='tn')

        # Normalization / reward scaling
        self.obs_normalizer = ObservationNormalizer({'pdn': self.pdn_obs_dim,
                                                      'tn': self.tn_obs_dim})
        self.pdn_reward_scaler = RewardScaler(self.reward_scale_min,
                                              self.reward_scale_max, method='adaptive')
        self.tn_reward_scaler = RewardScaler(self.reward_scale_min,
                                             self.reward_scale_max, method='adaptive')

        # ----- ADMM consensus state (exchanged every K steps) -----
        self.lambda_ = np.zeros(self.n_c, dtype=np.float64)        # dual price
        self.ztilde_alpha = np.zeros(self.n_c, dtype=np.float64)   # PDN plan ref (broadcast)
        self.ztilde_beta = np.zeros(self.n_c, dtype=np.float64)    # TN load ref (broadcast)
        # adaptive scale mapping planning action [-1,1] -> [0, z_scale] (MW per FCS)
        self.z_scale = np.full(self.n_c, self.z_init_scale, dtype=np.float64)
        self._win_za: List[np.ndarray] = []
        self._win_zb: List[np.ndarray] = []
        self._sync_counter = 0
        self._sync_events = 0
        self._last_consensus_res = 0.0

        self.total_steps = 0
        self.total_episodes = 0
        self.training_info: List[dict] = []

    # ------------------------------------------------------------------ config
    def _load_config(self) -> None:
        sac = self.config.get('sac', {})
        training = self.config.get('training', {})
        norm = self.config.get('normalization', {})
        dual = self.config.get('dual', {})

        self.actor_lr = sac.get('actor_lr', 3e-4)
        self.critic_lr = sac.get('critic_lr', 3e-4)
        self.alpha_lr = sac.get('alpha_lr', 3e-4)
        self.gamma = sac.get('gamma', 0.99)
        self.tau = sac.get('tau', 0.005)
        self.auto_alpha = sac.get('auto_alpha', True)
        self.hidden_dims = tuple(sac.get('hidden_dims', [256, 256]))
        self.use_gradient_clipping = sac.get('use_gradient_clipping', True)
        self.max_grad_norm = sac.get('max_grad_norm', 5.0)
        self.policy_delay = sac.get('policy_delay', 2) if sac.get('use_policy_delay', True) else 1

        self.num_episodes = training.get('episodes', training.get('total_episodes', 400))
        self.episode_length = training.get('episode_length', 96)
        self.batch_size = training.get('batch_size', 256)
        self.buffer_size = training.get('buffer_size', training.get('replay_buffer_size', 1000000))
        self.warmup_steps = training.get('warmup_steps', 4800)
        self.gradient_steps = training.get('gradient_steps', training.get('gradient_steps_per_env_step', 1))
        self.eval_interval = training.get('eval_interval', 20)

        self.reward_scale_min = norm.get('reward_scale_min', -12.5)
        self.reward_scale_max = norm.get('reward_scale_max', 12.5)

        # ----- ADMM hyperparameters -----
        self.sync_interval = max(1, int(dual.get('sync_interval', 20)))   # K (env steps)
        self.rho = float(dual.get('rho', 0.5))            # quadratic penalty weight
        self.rho_dual = float(dual.get('rho_dual', dual.get('rho', 0.5)))  # dual ascent step
        self.lambda_max = float(dual.get('lambda_max', 10.0))
        self.ema_z = float(dual.get('ema_z', 0.5))         # consensus-ref EMA
        self.z_init_scale = float(dual.get('z_init_scale', 2.0))  # MW per FCS (initial)

    # ------------------------------------------------------------- reward split
    def _decompose_rewards(self, info: dict) -> Tuple[float, float, np.ndarray]:
        rc = info.get('reward_components', {})
        carbon_energy_cost = rc.get('carbon_emission_energy', 0.0) * self.carbon_price
        carbon_gv_cost = rc.get('carbon_emission_gv', 0.0) * self.carbon_price

        r_alpha = (rc.get('total_revenue', 0.0)
                   - rc.get('total_gen_cost', 0.0)
                   - carbon_energy_cost
                   - rc.get('voltage_violation', 0.0))
        r_beta = -(rc.get('congestion_cost', 0.0)) - carbon_gv_cost

        ev_demand = np.asarray(info.get('ev_demand', np.zeros(self.n_c)),
                               dtype=np.float64).reshape(-1)
        z = np.zeros(self.n_c, dtype=np.float64)
        m = min(self.n_c, ev_demand.shape[0])
        z[:m] = ev_demand[:m] * self.e_bar
        return float(r_alpha), float(r_beta), z

    def _split_pdn_action(self, full_action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (env_action, z_alpha). z_alpha in [0, z_scale] (MW per FCS)."""
        env_action = full_action[:self.pdn_action_dim]
        if not self.use_planning:
            return env_action, np.zeros(self.n_c, dtype=np.float64)
        raw = full_action[self.pdn_action_dim:self.pdn_action_dim + self.n_c]
        z_alpha = (np.asarray(raw, dtype=np.float64) + 1.0) * 0.5 * self.z_scale
        return env_action, z_alpha

    def _augmented_rewards(self, r_alpha: float, r_beta: float,
                           z_alpha: np.ndarray, z_beta: np.ndarray) -> Tuple[float, float]:
        if self.mode == 'independent':
            return r_alpha, r_beta
        if self.mode == 'global':
            g = r_alpha + r_beta
            return g, g
        # ----- ADMM augmented rewards -----
        pen_alpha = 0.5 * self.rho * float(np.sum((z_alpha - self.ztilde_beta) ** 2))
        pen_beta = 0.5 * self.rho * float(np.sum((z_beta - self.ztilde_alpha) ** 2))
        pdn_r = r_alpha - float(np.dot(self.lambda_, z_alpha)) - pen_alpha
        tn_r = r_beta + float(np.dot(self.lambda_, z_beta)) - pen_beta
        return pdn_r, tn_r

    # --------------------------------------------------------------- dual update
    def _admm_outer_update(self) -> Optional[dict]:
        """Every K steps: dual ascent on lambda + refresh consensus references."""
        if self.mode != 'dual' or len(self._win_zb) == 0:
            return None
        zbar_a = np.mean(np.asarray(self._win_za), axis=0)
        zbar_b = np.mean(np.asarray(self._win_zb), axis=0)

        # dual ascent on the consensus residual (z^alpha - z^beta)
        self.lambda_ = np.clip(self.lambda_ + self.rho_dual * (zbar_a - zbar_b),
                               -self.lambda_max, self.lambda_max)
        # refresh broadcast consensus references (EMA for stability)
        b = self.ema_z
        self.ztilde_alpha = (1 - b) * self.ztilde_alpha + b * zbar_a
        self.ztilde_beta = (1 - b) * self.ztilde_beta + b * zbar_b

        self._sync_events += 1
        self._last_consensus_res = float(np.linalg.norm(zbar_a - zbar_b))
        self._win_za.clear()
        self._win_zb.clear()
        return {
            'lambda_norm': float(np.linalg.norm(self.lambda_)),
            'consensus_res': self._last_consensus_res,
        }

    # -------------------------------------------------------------- normalize
    def _normalize(self, pdn_obs, tn_obs, update=True):
        """Normalize base observations, then (dual mode) append the broadcast
        coordination features so the policies can react to lambda / z_tilde."""
        out = self.obs_normalizer.normalize({'pdn': pdn_obs, 'tn': tn_obs}, update=update)
        pdn_n, tn_n = out['pdn'], out['tn']
        if not self.use_planning:
            return pdn_n, tn_n
        zsc = np.where(self.z_scale > 1e-6, self.z_scale, 1.0)
        lam_n = (self.lambda_ / self.lambda_max).astype(np.float32)
        pdn_coord = np.concatenate([(self.ztilde_beta / zsc).astype(np.float32), lam_n])
        tn_coord = np.concatenate([(self.ztilde_alpha / zsc).astype(np.float32), lam_n])
        pdn_in = np.concatenate([pdn_n, pdn_coord]).astype(np.float32)
        tn_in = np.concatenate([tn_n, tn_coord]).astype(np.float32)
        return pdn_in, tn_in

    # ------------------------------------------------------------------- train
    def train(self, num_episodes: Optional[int] = None,
              show_progress: bool = True) -> List[dict]:
        from tqdm import tqdm
        n = num_episodes if num_episodes is not None else self.num_episodes
        print(f"\n{'='*60}\nDual-Price Trainer  mode={self.mode}\n"
              f"episodes={n} warmup_steps={self.warmup_steps} "
              f"K={self.sync_interval} rho={self.rho} batch={self.batch_size}\n{'='*60}")
        it = tqdm(range(n), desc=f"Stage0[{self.mode}]") if show_progress else range(n)
        for ep in it:
            info = self._run_episode(is_warmup=(self.total_steps < self.warmup_steps))
            self.training_info.append(info)
            self.total_episodes += 1
            if (ep + 1) % self.eval_interval == 0:
                ev = self.evaluate()
                msg = f"Ep {ep+1}: social_return={ev['social_return']:.2f}"
                if self.mode == 'dual':
                    msg += (f"  |lambda|={np.linalg.norm(self.lambda_):.3f}"
                            f"  consensus_res={self._last_consensus_res:.4f}")
                if show_progress:
                    tqdm.write(msg)
        return self.training_info

    def _run_episode(self, is_warmup: bool = False) -> dict:
        pdn_obs, tn_obs = self.env.reset()
        pdn_n, tn_n = self._normalize(pdn_obs, tn_obs, update=True)

        social_total = 0.0
        ra_total = 0.0
        rb_total = 0.0
        pdn_losses, tn_losses = [], []
        consensus_res = []

        for _ in range(self.episode_length):
            if is_warmup:
                pdn_full = self.pdn_agent.random_action()
                tn_a = self.tn_agent.random_action()
            else:
                pdn_full = self.pdn_agent.get_action(pdn_n, deterministic=False)
                tn_a = self.tn_agent.get_action(tn_n, deterministic=False)

            env_action, z_alpha = self._split_pdn_action(pdn_full)
            next_pdn, next_tn, social_r, done, info = self.env.step(env_action, tn_a)
            r_alpha, r_beta, z_beta = self._decompose_rewards(info)

            # adapt planning-action scale to observed coupling magnitude (warmup)
            if self.use_planning and is_warmup:
                self.z_scale = np.maximum(self.z_scale, 1.5 * z_beta)

            pdn_r, tn_r = self._augmented_rewards(r_alpha, r_beta, z_alpha, z_beta)

            social_total += social_r
            ra_total += r_alpha
            rb_total += r_beta

            if self.mode == 'dual':
                self._win_za.append(z_alpha)
                self._win_zb.append(z_beta)

            pdn_rs = self.pdn_reward_scaler.scale(pdn_r)
            tn_rs = self.tn_reward_scaler.scale(tn_r)

            next_pdn_n, next_tn_n = self._normalize(next_pdn, next_tn)
            self.pdn_agent.add_experience(pdn_n, pdn_full, pdn_rs, next_pdn_n, done)
            self.tn_agent.add_experience(tn_n, tn_a, tn_rs, next_tn_n, done)

            self.total_steps += 1

            if not is_warmup:
                for _ in range(self.gradient_steps):
                    pu = self.pdn_agent.update(self.batch_size)
                    tu = self.tn_agent.update(self.batch_size)
                    if pu:
                        pdn_losses.append(pu.get('critic_loss', 0.0))
                    if tu:
                        tn_losses.append(tu.get('critic_loss', 0.0))

                # ADMM outer (slow) update
                self._sync_counter += 1
                if self._sync_counter >= self.sync_interval:
                    self._sync_counter = 0
                    d = self._admm_outer_update()
                    if d is not None:
                        consensus_res.append(d['consensus_res'])

            pdn_n, tn_n = next_pdn_n, next_tn_n
            if done:
                break

        return {
            'episode_return': social_total,        # TRUE social welfare (comparable)
            'pdn_local_return': ra_total,
            'tn_local_return': rb_total,
            'avg_pdn_critic_loss': float(np.mean(pdn_losses)) if pdn_losses else 0.0,
            'avg_tn_critic_loss': float(np.mean(tn_losses)) if tn_losses else 0.0,
            'total_steps': self.total_steps,
            'sync_events': self._sync_events,
            'lambda_norm': float(np.linalg.norm(self.lambda_)),
            'consensus_residual': float(np.mean(consensus_res)) if consensus_res else self._last_consensus_res,
        }

    def evaluate(self, num_episodes: int = 3) -> dict:
        total_social = 0.0
        for _ in range(num_episodes):
            pdn_obs, tn_obs = self.env.reset()
            pdn_n, tn_n = self._normalize(pdn_obs, tn_obs, update=False)
            for _ in range(self.episode_length):
                pdn_full = self.pdn_agent.get_action(pdn_n, deterministic=True)
                tn_a = self.tn_agent.get_action(tn_n, deterministic=True)
                env_action, _ = self._split_pdn_action(pdn_full)
                next_pdn, next_tn, social_r, done, info = self.env.step(env_action, tn_a)
                total_social += social_r
                pdn_n, tn_n = self._normalize(next_pdn, next_tn, update=False)
                if done:
                    break
        return {'social_return': total_social / num_episodes}
