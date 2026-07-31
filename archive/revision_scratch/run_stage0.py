"""
Stage 0 go/no-go experiment for the dual-price coordination idea.

Compares, on the SAME 33-node CPTN environment and SAME decentralized-critic
architecture, four information regimes:

  independent : each operator trained on its own local reward only      (lower bound)
  dual        : each operator trained on local reward + exchanged price  (proposed)
  global      : each operator trained on full social-welfare reward      (shared-reward ref)
  ctde        : centralized critic with full joint info                  (upper bound)

Decision criteria (printed at the end):
  H1 (coordination helps)   : dual >> independent
  H2 (approaches reference)  : dual close to global / ctde
  gap-closure %              : (dual - independent) / (global - independent)
  mechanism                  : lambda norms converge, consensus residual small

Run from the FL-SAC directory, e.g.:
  python run_stage0.py --episodes 400 --warmup 4800 --device cpu
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import yaml

from src.environment.coupled_env import CoupledEnvironment
from src.training.dual_price_trainer import DualPriceTrainer
from src.training.ctde_trainer import CTDESACTrainer
from src.training.independent_trainer import IndependentSACTrainer


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def to_serializable(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    return str(obj)


def final_stats(history, frac=0.1):
    returns = [ep['episode_return'] for ep in history]
    n = max(5, int(len(returns) * frac))
    fr = returns[-n:]
    return float(np.mean(fr)), float(np.std(fr)), float(np.max(returns)), returns


def run_dual_mode(mode, config, episodes, device, seed, out_dir):
    env = CoupledEnvironment('data', config)
    trainer = DualPriceTrainer(env, config, mode=mode, device=device,
                               log_dir=out_dir, seed=seed)
    history = trainer.train(num_episodes=episodes)
    with open(os.path.join(out_dir, f'{mode}_history.json'), 'w') as f:
        json.dump(to_serializable(history), f, indent=2)
    extra = {
        'lambda': trainer.lambda_.tolist(),
        'ztilde_alpha': trainer.ztilde_alpha.tolist(),
        'ztilde_beta': trainer.ztilde_beta.tolist(),
        'sync_events': trainer._sync_events,
        'final_consensus_res': trainer._last_consensus_res,
    }
    return history, extra


def run_ctde(config, episodes, device, out_dir):
    env = CoupledEnvironment('data', config)
    trainer = CTDESACTrainer(env, config, device=device, log_dir=out_dir)
    history = trainer.train(num_episodes=episodes)
    with open(os.path.join(out_dir, 'ctde_history.json'), 'w') as f:
        json.dump(to_serializable(history), f, indent=2)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=400)
    p.add_argument('--warmup', type=int, default=4800)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--grad-steps', type=int, default=1)
    p.add_argument('--eval-interval', type=int, default=20)
    p.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--config', type=str, default='config/config.yaml')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--methods', nargs='+',
                   default=['independent', 'dual', 'global', 'ctde'],
                   choices=['independent', 'dual', 'global', 'ctde'])
    p.add_argument('--output-dir', type=str, default='experiments')
    p.add_argument('--suffix', type=str, default='')
    p.add_argument('--elasticity', action='store_true',
                   help='Enable demand elasticity (charging price -> EV behaviour) '
                        'to create real cross-domain coupling')
    p.add_argument('--ev-elasticity', type=float, default=None,
                   help='Override EV price elasticity (more negative = stronger coupling)')
    # Coupling-regime overrides (restore the "conflict" regime without editing config.yaml)
    p.add_argument('--carbon-price', type=float, default=None, help='reward.carbon_price ($/ton)')
    p.add_argument('--mu', type=float, default=None, help='reward.mu congestion weight')
    p.add_argument('--capacity-scale', type=float, default=None, help='traffic.capacity_scale')
    p.add_argument('--price-offset', type=float, default=None,
                   help='action.price_offset_max (and -min) charging-price lever half-width')
    # ADMM knobs
    p.add_argument('--rho', type=float, default=None, help='ADMM quadratic penalty')
    p.add_argument('--rho-dual', type=float, default=None, help='ADMM dual ascent step')
    p.add_argument('--lambda-max', type=float, default=None, help='clip on dual price')
    p.add_argument('--sync-interval', type=int, default=None, help='ADMM outer period K (steps)')
    p.add_argument('--z-scale', type=float, default=None, help='initial planning-action scale (MW)')
    args = p.parse_args()

    config = load_config(args.config)
    if args.elasticity:
        config.setdefault('demand_elasticity', {})
        config['demand_elasticity']['enable'] = True
        if args.ev_elasticity is not None:
            config['demand_elasticity']['ev_price_elasticity'] = args.ev_elasticity
    # Coupling-regime overrides
    if args.carbon_price is not None:
        config.setdefault('reward', {})['carbon_price'] = args.carbon_price
    if args.mu is not None:
        config.setdefault('reward', {})['mu'] = args.mu
    if args.capacity_scale is not None:
        config.setdefault('traffic', {})['capacity_scale'] = args.capacity_scale
    if args.price_offset is not None:
        config.setdefault('action', {})['price_offset_max'] = args.price_offset
        config['action']['price_offset_min'] = -args.price_offset
    config.setdefault('dual', {})
    if args.rho is not None:
        config['dual']['rho'] = args.rho
    if args.rho_dual is not None:
        config['dual']['rho_dual'] = args.rho_dual
    if args.lambda_max is not None:
        config['dual']['lambda_max'] = args.lambda_max
    if args.sync_interval is not None:
        config['dual']['sync_interval'] = args.sync_interval
    if args.z_scale is not None:
        config['dual']['z_init_scale'] = args.z_scale
    # Stage-0 overrides (short, comparable runs)
    config.setdefault('training', {})
    config['training']['episodes'] = args.episodes
    config['training']['total_episodes'] = args.episodes
    config['training']['warmup_steps'] = args.warmup
    config['training']['batch_size'] = args.batch
    config['training']['gradient_steps_per_env_step'] = args.grad_steps
    config['training']['gradient_steps'] = args.grad_steps
    config['training']['eval_interval'] = args.eval_interval
    config.setdefault('dual', {})

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(args.output_dir, f'stage0_{ts}{args.suffix}')
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    print(f"\n{'#'*64}\nStage 0  methods={args.methods}  episodes={args.episodes}"
          f"  warmup={args.warmup}  seed={args.seed}\n  output={base}\n{'#'*64}")

    results = {}
    extras = {}
    for mode in ['independent', 'dual', 'global']:
        if mode in args.methods:
            mdir = os.path.join(base, mode)
            os.makedirs(mdir, exist_ok=True)
            results[mode], extras[mode] = run_dual_mode(
                mode, config, args.episodes, args.device, args.seed, mdir)
    if 'ctde' in args.methods:
        mdir = os.path.join(base, 'ctde')
        os.makedirs(mdir, exist_ok=True)
        results['ctde'] = run_ctde(config, args.episodes, args.device, mdir)

    # ---- summary & verdict
    summary = {}
    for k, hist in results.items():
        m, s, mx, _ = final_stats(hist)
        summary[k] = {'final_avg': m, 'final_std': s, 'max': mx}

    print(f"\n{'='*64}\nStage 0 Summary (final 10% episodes, TRUE social welfare)\n{'='*64}")
    for k in ['independent', 'dual', 'global', 'ctde']:
        if k in summary:
            print(f"  {k:12s}: {summary[k]['final_avg']:9.2f} "
                  f"± {summary[k]['final_std']:6.2f}   (max {summary[k]['max']:.2f})")

    verdict = {}
    if 'independent' in summary and 'dual' in summary:
        ind = summary['independent']['final_avg']
        dual = summary['dual']['final_avg']
        h1 = dual - ind
        h1_pct = h1 / abs(ind) * 100 if ind != 0 else float('nan')
        verdict['H1_dual_minus_independent'] = h1
        verdict['H1_pct'] = h1_pct
        print(f"\n  H1  dual - independent      = {h1:+.2f} ({h1_pct:+.2f}%)")
        ref = None
        if 'global' in summary:
            ref = summary['global']['final_avg']
            ref_name = 'global'
        elif 'ctde' in summary:
            ref = summary['ctde']['final_avg']
            ref_name = 'ctde'
        if ref is not None:
            denom = ref - ind
            closure = (dual - ind) / denom * 100 if abs(denom) > 1e-6 else float('nan')
            verdict['gap_closure_pct_vs_' + ref_name] = closure
            print(f"  H2  gap closure vs {ref_name:6s}  = {closure:.1f}%  "
                  f"(indep {ind:.1f} -> dual {dual:.1f} -> {ref_name} {ref:.1f})")
    if 'dual' in summary and 'ctde' in summary:
        gap = (summary['ctde']['final_avg'] - summary['dual']['final_avg'])
        gap_pct = gap / abs(summary['ctde']['final_avg']) * 100
        verdict['dual_vs_ctde_gap_pct'] = gap_pct
        print(f"      dual vs ctde gap        = {gap_pct:+.2f}%")
    if 'dual' in extras:
        lam = np.linalg.norm(extras['dual']['lambda'])
        cres = extras['dual'].get('final_consensus_res', float('nan'))
        print(f"\n  mechanism  |lambda|={lam:.3f}  consensus_res={cres:.4f}  "
              f"sync_events={extras['dual']['sync_events']}")
        verdict['lambda_norm'] = float(lam)
        verdict['consensus_res'] = float(cres)

    with open(os.path.join(base, 'summary.json'), 'w') as f:
        json.dump(to_serializable({'summary': summary, 'verdict': verdict,
                                   'extras': extras}), f, indent=2)
    print(f"\nSaved summary to {base}/summary.json\n")


if __name__ == '__main__':
    main()
