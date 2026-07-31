"""
Train + deterministic-eval for a SINGLE experiment variant.
Designed to be launched as independent parallel processes.

Variants:
  vfl_nodp / vfl_dp_kkt / vfl_dp_uniform : Q-value VFL-SAC
  q_sum                                 : Q-VFL with sum mixer (No DP)
  q_mlp                                 : Q-VFL with MLP mixer (No DP) [=vfl_nodp alias]
  embedding_nodp / embedding_dp         : private embedding VFL
  ctde / independent                    : baselines
"""

import argparse, copy, json, math, os, sys, time
from datetime import datetime

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew
from src.training.ctde_trainer import CTDESACTrainer
from src.training.independent_trainer import IndependentSACTrainer
from src.training.embedding_trainer import EmbeddingSACTrainer


VARIANT_INFO = {
    'vfl_nodp':       ('VFL-SAC (No DP)',        SACTrainerNew),
    'vfl_dp_kkt':     ('VFL-SAC (DP+KKT)',       SACTrainerNew),
    'vfl_dp_uniform': ('VFL-SAC (DP+Uniform)',   SACTrainerNew),
    'vfl_smpc':       ('VFL-SAC (SMPC secret-shared low-rank critic)', SACTrainerNew),
    'q_sum':          ('VFL-SAC Q-sum (No DP)',  SACTrainerNew),
    'q_mlp':          ('VFL-SAC Q-MLP (No DP)',  SACTrainerNew),
    'embedding_nodp': ('Emb-VFL (No DP)',        EmbeddingSACTrainer),
    'embedding_dp':   ('Emb-VFL (Fixed DP)',     EmbeddingSACTrainer),
    'ctde':           ('CTDE-SAC',               CTDESACTrainer),
    'ctde_structured': ('CTDE-SAC (structured two-tower critic)', CTDESACTrainer),
    'independent':    ('Independent-SAC',        IndependentSACTrainer),
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_variant_overrides(cfg, variant, embedding_dim=None):
    fed = cfg.setdefault('federated_new', {})
    emb = cfg.setdefault('federated_embedding', {})
    sac = cfg.setdefault('sac', {})

    if variant == 'vfl_nodp' or variant == 'q_mlp':
        fed['use_dp'] = False
        fed['mixing_type'] = 'mlp'
    elif variant == 'q_sum':
        fed['use_dp'] = False
        fed['mixing_type'] = 'sum'
    elif variant == 'vfl_smpc':
        # SMPC: secret-shared low-rank critic. Privacy comes from additive
        # secret sharing + Beaver triples over the bounded coordination
        # factors, NOT from Gaussian DP noise, so use_dp must be False (the
        # coordinator adds noise only when use_dp is True). mixing_type routes
        # the low-rank fusion through factorized_fusion_smpc in the mixer.
        fed['use_dp'] = False
        fed['mixing_type'] = 'secure_factorized'
        fed.setdefault('bilinear_rank', 4)
    elif variant == 'vfl_dp_kkt':
        fed['use_dp'] = True
        fed['dp_adaptive'] = True
        fed['use_noise_decay'] = False
    elif variant == 'vfl_dp_uniform':
        fed['use_dp'] = True
        fed['dp_adaptive'] = False
        fed['use_noise_decay'] = False
    elif variant == 'embedding_nodp':
        emb['use_dp'] = False
        if embedding_dim is not None:
            sac['embedding_dim'] = int(embedding_dim)
    elif variant == 'embedding_dp':
        emb['use_dp'] = True
        emb['dp_rho_total'] = fed.get('dp_rho_total', 20.0)
        emb['dp_delta'] = fed.get('dp_delta', 1.0e-5)
        emb.setdefault('dp_clip_norm', 1.0)
        emb.setdefault('critic_noise_mode', 'fixed_per_step')
        emb.setdefault('target_noise_mode', 'fixed_per_step')
        if embedding_dim is not None:
            sac['embedding_dim'] = int(embedding_dim)
    elif variant == 'ctde_structured':
        # Two-tower domain-encoder critic with full-rank joint fusion
        # (full information, plaintext). Capacity-matched to the VFL critic.
        sac['ctde_critic_type'] = 'structured'
        sac.setdefault('ctde_local_hidden_dim', 256)
        sac.setdefault('ctde_fusion_hidden_dim', 266)
    return cfg


def train_one(variant, trainer, episodes):
    if variant.startswith('vfl') or variant.startswith('q_') or variant.startswith('embedding'):
        return trainer.train(num_episodes=episodes, save_interval=999999)
    return trainer.train(num_episodes=episodes)


def det_action(variant, trainer, pdn_n, tn_n):
    if variant == 'independent':
        pa = trainer.pdn_agent.get_action(pdn_n, deterministic=True)
        ta = trainer.tn_agent.get_action(tn_n, deterministic=True)
        return pa, ta
    return trainer._get_action(pdn_n, tn_n, deterministic=True)


def deterministic_eval(variant, trainer, env, episode_length, k, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = []
    for ep in range(k):
        pdn_obs, tn_obs = env.reset()
        pn, tn_ = trainer._normalize_observations(pdn_obs, tn_obs, update=False)
        R = vp = bp = rev = cong = carbon = co2 = 0.0
        travel_t = ploss = toll_rev = 0.0
        minv = 1e9
        max_flow = 0.0
        viol = bviol = nsteps = 0
        for _ in range(episode_length):
            pa, ta = det_action(variant, trainer, pn, tn_)
            npo, nto, r, done, info = env.step(pa, ta)
            rc = info.get('reward_components', {})
            pw = info.get('power', {})
            R += float(r)
            vp += float(rc.get('voltage_violation', 0.0))
            bp += float(rc.get('branch_violation', 0.0))
            rev += float(rc.get('charging_revenue', 0.0))
            cong += float(rc.get('congestion_cost', 0.0))
            carbon += float(rc.get('carbon_cost', 0.0))
            co2 += float(rc.get('carbon_emission', 0.0))
            travel_t += float(rc.get('travel_cost', 0.0))
            ploss += float(rc.get('power_loss_cost', 0.0))
            toll_rev += float(rc.get('toll_revenue', 0.0))
            mv = float(rc.get('min_voltage', 1.0))
            minv = min(minv, mv)
            mf = float(pw.get('max_branch_p_flow', 0.0))
            max_flow = max(max_flow, mf)
            if mv < 0.95 - 1e-6:
                viol += 1
            if float(pw.get('branch_violation', 0.0)) > 1e-6:
                bviol += 1
            nsteps += 1
            pn, tn_ = trainer._normalize_observations(npo, nto, update=False)
            if done:
                break
        rows.append({
            'return': R, 'volt_pen': vp, 'branch_pen': bp,
            'min_voltage': minv, 'max_branch_flow': max_flow,
            'viol_steps': viol / max(nsteps, 1),
            'branch_viol_steps': bviol / max(nsteps, 1),
            'revenue': rev, 'congestion': cong,
            'carbon_cost': carbon, 'carbon_emission': co2,
            'travel_cost': travel_t, 'power_loss_cost': ploss,
            'toll_revenue': toll_rev,
        })
    return rows


def summarize(rows):
    out = {}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k + '_mean'] = float(np.mean(vals))
        out[k + '_std'] = float(np.std(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=list(VARIANT_INFO.keys()))
    ap.add_argument('--episodes', type=int, default=2500)
    ap.add_argument('--eval-episodes', type=int, default=30)
    ap.add_argument('--eval-seed', type=int, default=2024)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--config', type=str, default='config/config_coupling_vfl_stable.yaml')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--output-dir', type=str, default='experiments')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--embedding-dim', type=int, default=None)
    ap.add_argument('--diagnose-q', action='store_true')
    args = ap.parse_args()

    set_seed(args.seed)
    name, cls = VARIANT_INFO[args.variant]

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['training']['episodes'] = args.episodes
    cfg['training']['total_episodes'] = args.episodes
    cfg['training']['warmup_steps'] = args.warmup
    cfg = apply_variant_overrides(cfg, args.variant, args.embedding_dim)

    tag = args.tag or datetime.now().strftime('%Y%m%d_%H%M%S')
    var_name = args.variant
    if args.variant.startswith('embedding') and args.embedding_dim:
        var_name = f'{args.variant}_d{args.embedding_dim}'
    out_dir = os.path.join(args.output_dir, f'parallel_{tag}', var_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f)
    with open(os.path.join(out_dir, 'run_meta.json'), 'w') as f:
        json.dump({
            'variant': args.variant, 'seed': args.seed,
            'episodes': args.episodes, 'warmup': args.warmup,
            'embedding_dim': args.embedding_dim or cfg.get('sac', {}).get('embedding_dim'),
            'device': args.device,
        }, f, indent=2)

    t0 = time.time()
    print('=' * 60)
    print(f'[{var_name}] {name}')
    print(f'  episodes={args.episodes}  eval={args.eval_episodes}  '
          f'seed={args.seed}  device={args.device}')
    print(f'  output={out_dir}')
    if args.variant.startswith('vfl') or args.variant.startswith('q_'):
        fed = cfg.get('federated_new', {})
        print(f'  use_dp={fed.get("use_dp")}  mixing={fed.get("mixing_type")}  '
              f'dp_adaptive={fed.get("dp_adaptive")}')
    if args.variant.startswith('embedding'):
        emb = cfg.get('federated_embedding', {})
        print(f'  embedding_dim={cfg["sac"].get("embedding_dim")}  '
              f'use_dp={emb.get("use_dp")}  clip={emb.get("dp_clip_norm", 1.0)}')
    lag_cfg = cfg.get('lagrangian', {})
    print(f'  lagrangian={lag_cfg.get("enabled", False)}')
    print('=' * 60, flush=True)

    env = CoupledEnvironment('data', cfg)
    trainer = cls(env, cfg, device=args.device, log_dir=out_dir)

    print(f'\n[{var_name}] Training {args.episodes} episodes ...', flush=True)
    train_one(args.variant, trainer, args.episodes)
    trainer.save_checkpoint(os.path.join(out_dir, 'final_checkpoint.pt'))

    # Persist episode history if present
    if hasattr(trainer, 'training_info') and trainer.training_info:
        slim = []
        for ep in trainer.training_info:
            slim.append({
                k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v)
                for k, v in ep.items()
                if not isinstance(v, (list, dict, np.ndarray))
            })
        with open(os.path.join(out_dir, 'training_history.json'), 'w') as f:
            json.dump(slim, f)

    diag = None
    if args.diagnose_q and hasattr(trainer, 'collect_q_diagnosis'):
        print(f'\n[{var_name}] Running Q/embedding diagnosis ...', flush=True)
        diag = trainer.collect_q_diagnosis()
        with open(os.path.join(out_dir, 'q_diagnosis_summary.json'), 'w') as f:
            # strip non-json arrays if any
            json.dump({k: v for k, v in diag.items()
                       if not isinstance(v, np.ndarray)}, f, indent=2)
        print(json.dumps({k: v for k, v in diag.items()
                          if isinstance(v, (int, float, str, bool)) or v is None},
                         indent=2))

    train_time = time.time() - t0
    episode_length = getattr(trainer, 'episode_length',
                             cfg['training'].get('episode_length', 96))
    print(f'\n[{var_name}] Deterministic eval ({args.eval_episodes} eps) ...', flush=True)
    rows = deterministic_eval(args.variant, trainer, env, episode_length,
                              args.eval_episodes, args.eval_seed)
    with open(os.path.join(out_dir, 'eval_rows.json'), 'w') as f:
        json.dump(rows, f, indent=2)

    s = summarize(rows)
    dp_rho = getattr(getattr(trainer, 'coordinator', None), 'last_episode_rho', 0.0)
    dp_eps = getattr(getattr(trainer, 'coordinator', None), 'last_episode_eps', 0.0)
    s['dp_rho_last'] = dp_rho
    s['dp_eps_last'] = dp_eps
    s['train_time_s'] = train_time
    s['seed'] = args.seed
    if args.embedding_dim:
        s['embedding_dim'] = args.embedding_dim
    if diag is not None:
        s['diag_pearson'] = diag.get('pearson_q_pdn_q_tn', diag.get('corr_emb_mean'))
        s['diag_delta_r2'] = diag.get('delta_r2_second_q')
        s['diag_eff_rank'] = diag.get('effective_rank')

    with open(os.path.join(out_dir, 'eval_summary.json'), 'w') as f:
        json.dump(s, f, indent=2)

    print(f'\n{"=" * 60}')
    print(f'[{var_name}] RESULTS — {name}')
    print(f'{"=" * 60}')
    print(f"  return       = {s['return_mean']:10.1f} +/- {s['return_std']:.1f}")
    print(f"  min_volt     = {s['min_voltage_mean']:.4f}")
    print(f"  viol%        = {s['viol_steps_mean']*100:6.2f}%")
    print(f"  congestion   = {s['congestion_mean']:10.1f}")
    if args.variant.startswith('embedding') or args.variant.startswith('vfl_dp') or args.variant == 'embedding_dp':
        print(f"  DP rho       = {dp_rho:.4f}")
        print(f"  DP eps       = {dp_eps:.4f}")
    print(f"  train_time   = {train_time/3600:.2f}h")
    print(f'\nVARIANT_DONE:{var_name}', flush=True)


if __name__ == '__main__':
    main()
