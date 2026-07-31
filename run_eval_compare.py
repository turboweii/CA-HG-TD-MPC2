"""
Train + deterministic-evaluation comparison of the three core methods:
  - vfl_new      : VFL-SAC-New (local critics + global MLP Q-mixer)
  - ctde         : CTDE-SAC    (centralized critic, performance upper bound)
  - independent  : Independent-SAC (decoupled, no coordination)

Unlike run_comparison.py (which reports noisy *training* returns), this script
evaluates each trained policy with DETERMINISTIC actions over a shared set of
demand realizations (same eval seed for every method) and reports physical
constraint metrics, so we can check that the strengthened voltage penalty stops
selfish policies from "buying" revenue by overloading the grid.

Metrics per eval episode:
  return          : sum of the env social-welfare reward
  volt_pen        : sum of reward_components['voltage_violation'] (penalty units)
  min_voltage     : minimum per-unit node voltage over the episode (coef-independent)
  viol_steps      : fraction of steps with min_voltage < 0.95 (hard-limit breaches)
  revenue         : sum of charging revenue
  congestion      : sum of congestion cost
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew
from src.training.ctde_trainer import CTDESACTrainer
from src.training.independent_trainer import IndependentSACTrainer


METHODS = {
    'vfl_new': ('VFL-SAC-New', SACTrainerNew),
    'ctde': ('CTDE-SAC', CTDESACTrainer),
    'independent': ('Independent-SAC', IndependentSACTrainer),
}


def build_trainer(method, env, config, device, log_dir):
    _, cls = METHODS[method]
    return cls(env, config, device=device, log_dir=log_dir)


def train_trainer(method, trainer, episodes):
    if method in ('vfl_new',):
        return trainer.train(num_episodes=episodes, save_interval=999999)
    return trainer.train(num_episodes=episodes)


def det_action(method, trainer, pdn_n, tn_n):
    if method == 'independent':
        pa = trainer.pdn_agent.get_action(pdn_n, deterministic=True)
        ta = trainer.tn_agent.get_action(tn_n, deterministic=True)
        return pa, ta
    return trainer._get_action(pdn_n, tn_n, deterministic=True)


def deterministic_eval(method, trainer, env, episode_length, k, seed):
    # Re-seed so every method faces the SAME demand realizations during eval.
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = []
    for _ in range(k):
        pdn_obs, tn_obs = env.reset()
        pn, tn_ = trainer._normalize_observations(pdn_obs, tn_obs, update=False)
        R = vp = rev = cong = carbon = co2 = 0.0
        minv = 1e9
        viol = 0
        nsteps = 0
        for _ in range(episode_length):
            pa, ta = det_action(method, trainer, pn, tn_)
            npo, nto, r, done, info = env.step(pa, ta)
            rc = info.get('reward_components', {})
            R += float(r)
            vp += float(rc.get('voltage_violation', 0.0))
            rev += float(rc.get('charging_revenue', 0.0))
            cong += float(rc.get('congestion_cost', 0.0))
            carbon += float(rc.get('carbon_cost', 0.0))           # carbon cost ($)
            co2 += float(rc.get('carbon_emission', 0.0))          # physical emission (ton)
            mv = float(rc.get('min_voltage', 1.0))
            minv = min(minv, mv)
            if mv < 0.95 - 1e-6:
                viol += 1
            nsteps += 1
            pn, tn_ = trainer._normalize_observations(npo, nto, update=False)
            if done:
                break
        rows.append({
            'return': R,
            'volt_pen': vp,
            'min_voltage': minv,
            'viol_steps': viol / max(nsteps, 1),
            'revenue': rev,
            'congestion': cong,
            'carbon_cost': carbon,
            'carbon_emission': co2,
        })
    return rows


def summarize(rows):
    keys = rows[0].keys()
    out = {}
    for kk in keys:
        vals = np.array([r[kk] for r in rows], dtype=float)
        out[kk + '_mean'] = float(np.mean(vals))
        out[kk + '_std'] = float(np.std(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=800, help='training episodes per method')
    ap.add_argument('--eval-episodes', type=int, default=30, help='deterministic eval episodes')
    ap.add_argument('--eval-seed', type=int, default=2024)
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--config', type=str, default='config/config_operator.yaml')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--methods', nargs='+', default=['vfl_new', 'ctde', 'independent'])
    ap.add_argument('--output-dir', type=str, default='experiments')
    ap.add_argument('--suffix', type=str, default='')
    args = ap.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    config['training']['episodes'] = args.episodes
    config['training']['warmup_steps'] = args.warmup

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(args.output_dir, f'eval_compare_{ts}{args.suffix}')
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f)

    print('=' * 70)
    print('Train + Deterministic-Eval Comparison')
    print(f"methods={args.methods}  train_eps={args.episodes}  eval_eps={args.eval_episodes}")
    print(f"voltage_penalty_coef={config['reward'].get('voltage_penalty_coef')}  out={base}")
    print('=' * 70, flush=True)

    summary = {}
    for method in args.methods:
        name, _ = METHODS[method]
        print(f"\n### Training {name} ...", flush=True)
        env = CoupledEnvironment('data', config)
        mdir = os.path.join(base, method)
        os.makedirs(mdir, exist_ok=True)
        trainer = build_trainer(method, env, config, args.device, mdir)
        train_trainer(method, trainer, args.episodes)
        trainer.save_checkpoint(os.path.join(mdir, 'final_checkpoint.pt'))

        episode_length = getattr(trainer, 'episode_length',
                                 config['training'].get('episode_length', 96))
        print(f"### Deterministic eval {name} ({args.eval_episodes} eps) ...", flush=True)
        rows = deterministic_eval(method, trainer, env, episode_length,
                                  args.eval_episodes, args.eval_seed)
        with open(os.path.join(mdir, 'eval_rows.json'), 'w') as f:
            json.dump(rows, f, indent=2)
        summary[name] = summarize(rows)
        s = summary[name]
        print(f"  return    = {s['return_mean']:10.1f} +/- {s['return_std']:.1f}")
        print(f"  min_volt  = {s['min_voltage_mean']:.4f} (std {s['min_voltage_std']:.4f})")
        print(f"  viol_steps= {s['viol_steps_mean']*100:6.2f}%")
        print(f"  volt_pen  = {s['volt_pen_mean']:10.1f}")
        print(f"  revenue   = {s['revenue_mean']:10.1f}  congestion={s['congestion_mean']:10.1f}")
        print(f"  carbon$   = {s['carbon_cost_mean']:10.1f}  CO2(ton)  ={s['carbon_emission_mean']:10.3f}", flush=True)

    with open(os.path.join(base, 'eval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 70)
    print('DETERMINISTIC EVAL SUMMARY')
    print('=' * 70)
    hdr = (f"{'method':<16}{'return':>12}{'min_volt':>10}{'viol%':>8}"
           f"{'revenue':>12}{'congest':>12}{'CO2(ton)':>12}")
    print(hdr)
    for name, s in summary.items():
        print(f"{name:<16}{s['return_mean']:>12.1f}{s['min_voltage_mean']:>10.4f}"
              f"{s['viol_steps_mean']*100:>8.2f}{s['revenue_mean']:>12.1f}"
              f"{s['congestion_mean']:>12.1f}{s['carbon_emission_mean']:>12.3f}")
    print(f"\nSaved to {base}")
    print('EVAL_COMPARE_DONE')


if __name__ == '__main__':
    main()
