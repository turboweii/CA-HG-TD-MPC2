"""
DP Ablation: VFL-SAC-New with KKT adaptive privacy allocation vs. uniform allocation.

Both variants share the SAME total per-episode zCDP budget (rho_total) so the
(eps, delta)-DP guarantee is identical.  The only difference is HOW the budget is
distributed across the 192 per-step Q-value releases:

  - KKT   : rho_t proportional to CMV_t  (Coordination Marginal Value)
  - Uniform: rho_t = rho_total / N  (equal split)

This script trains each variant from scratch and then runs deterministic evaluation
with the same demand seeds, reporting both utility metrics and realised privacy cost.
"""

import argparse, copy, json, math, os
from datetime import datetime

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


VARIANTS = [
    ('dp_kkt',     'VFL-SAC (DP+KKT)',     True,  True),
    ('dp_uniform', 'VFL-SAC (DP+Uniform)', True,  False),
]


def make_config(base_cfg, use_dp: bool, dp_adaptive: bool):
    cfg = copy.deepcopy(base_cfg)
    fed = cfg.setdefault('federated_new', {})
    fed['use_dp'] = use_dp
    fed['dp_adaptive'] = dp_adaptive
    fed['use_noise_decay'] = False
    return cfg


def det_action(trainer, pdn_n, tn_n):
    return trainer._get_action(pdn_n, tn_n, deterministic=True)


def deterministic_eval(trainer, env, episode_length, k, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = []
    for _ in range(k):
        pdn_obs, tn_obs = env.reset()
        pn, tn_ = trainer._normalize_observations(pdn_obs, tn_obs, update=False)
        R = vp = rev = cong = carbon = co2 = 0.0
        minv = 1e9
        viol = nsteps = 0
        for _ in range(episode_length):
            pa, ta = det_action(trainer, pn, tn_)
            npo, nto, r, done, info = env.step(pa, ta)
            rc = info.get('reward_components', {})
            R += float(r)
            vp += float(rc.get('voltage_violation', 0.0))
            rev += float(rc.get('charging_revenue', 0.0))
            cong += float(rc.get('congestion_cost', 0.0))
            carbon += float(rc.get('carbon_cost', 0.0))
            co2 += float(rc.get('carbon_emission', 0.0))
            mv = float(rc.get('min_voltage', 1.0))
            minv = min(minv, mv)
            if mv < 0.95 - 1e-6:
                viol += 1
            nsteps += 1
            pn, tn_ = trainer._normalize_observations(npo, nto, update=False)
            if done:
                break
        rows.append({
            'return': R, 'volt_pen': vp, 'min_voltage': minv,
            'viol_steps': viol / max(nsteps, 1),
            'revenue': rev, 'congestion': cong,
            'carbon_cost': carbon, 'carbon_emission': co2,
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
    ap.add_argument('--episodes', type=int, default=800)
    ap.add_argument('--eval-episodes', type=int, default=30)
    ap.add_argument('--eval-seed', type=int, default=2024)
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--config', type=str, default='config/config_operator.yaml')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--output-dir', type=str, default='experiments')
    ap.add_argument('--suffix', type=str, default='')
    args = ap.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        base_cfg = yaml.safe_load(f)
    base_cfg['training']['episodes'] = args.episodes
    base_cfg['training']['warmup_steps'] = args.warmup

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(args.output_dir, f'dp_ablation_{ts}{args.suffix}')
    os.makedirs(base, exist_ok=True)

    rho_total = base_cfg.get('federated_new', {}).get('dp_rho_total', 2.0)
    ep_len = base_cfg.get('training', {}).get('episode_length', 96)
    grad_steps = base_cfg.get('training', {}).get('gradient_steps_per_env_step', 2)
    n_releases = ep_len * grad_steps
    z_uniform = math.sqrt(n_releases / (2.0 * rho_total))

    print('=' * 70)
    print('DP Ablation: KKT vs Uniform privacy allocation')
    print(f'  rho_total={rho_total}  releases/ep={n_releases}  z_uniform={z_uniform:.3f}')
    print(f'  train_eps={args.episodes}  eval_eps={args.eval_episodes}')
    print(f'  output={base}')
    print('=' * 70, flush=True)

    summary = {}
    for tag, name, use_dp, dp_adaptive in VARIANTS:
        cfg = make_config(base_cfg, use_dp, dp_adaptive)
        with open(os.path.join(base, f'config_{tag}.yaml'), 'w', encoding='utf-8') as f:
            yaml.dump(cfg, f)

        print(f'\n### Training {name} (use_dp={use_dp}, dp_adaptive={dp_adaptive}) ...', flush=True)
        env = CoupledEnvironment('data', cfg)
        mdir = os.path.join(base, tag)
        os.makedirs(mdir, exist_ok=True)
        trainer = SACTrainerNew(env, cfg, device=args.device, log_dir=mdir)
        trainer.train(num_episodes=args.episodes, save_interval=999999)
        trainer.save_checkpoint(os.path.join(mdir, 'final_checkpoint.pt'))

        episode_length = getattr(trainer, 'episode_length',
                                 cfg['training'].get('episode_length', 96))
        print(f'### Deterministic eval {name} ({args.eval_episodes} eps) ...', flush=True)
        rows = deterministic_eval(trainer, env, episode_length,
                                  args.eval_episodes, args.eval_seed)
        with open(os.path.join(mdir, 'eval_rows.json'), 'w') as f:
            json.dump(rows, f, indent=2)

        dp_rho = getattr(trainer.coordinator, 'last_episode_rho', 0.0)
        dp_eps = getattr(trainer.coordinator, 'last_episode_eps', float('inf'))

        s = summarize(rows)
        s['dp_rho_last'] = dp_rho
        s['dp_eps_last'] = dp_eps
        summary[name] = s
        print(f"  return    = {s['return_mean']:10.1f} +/- {s['return_std']:.1f}")
        print(f"  min_volt  = {s['min_voltage_mean']:.4f}")
        print(f"  viol%     = {s['viol_steps_mean']*100:6.2f}%")
        print(f"  revenue   = {s['revenue_mean']:10.1f}  congestion={s['congestion_mean']:10.1f}")
        print(f"  carbon$   = {s['carbon_cost_mean']:10.1f}  CO2(ton)  ={s['carbon_emission_mean']:10.3f}")
        print(f"  DP: rho(last_ep)={dp_rho:.4f}  eps(last_ep)={dp_eps:.4f}", flush=True)

    with open(os.path.join(base, 'eval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 70)
    print('DP ABLATION SUMMARY')
    print('=' * 70)
    hdr = (f"{'variant':<24}{'return':>10}{'min_volt':>10}{'viol%':>8}"
           f"{'revenue':>10}{'rho':>8}{'eps':>8}")
    print(hdr)
    for name, s in summary.items():
        print(f"{name:<24}{s['return_mean']:>10.1f}{s['min_voltage_mean']:>10.4f}"
              f"{s['viol_steps_mean']*100:>8.2f}{s['revenue_mean']:>10.1f}"
              f"{s.get('dp_rho_last', 0):>8.3f}{s.get('dp_eps_last', 0):>8.3f}")
    print(f"\nSaved to {base}")
    print('DP_ABLATION_DONE')


if __name__ == '__main__':
    main()
