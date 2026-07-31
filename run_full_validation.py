"""
Stage-2 multi-seed full validation + Stage-3 DP for best embedding dim.

Reads screen_summary.json to pick top-2 embedding dims (or --dims override).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime


def launch(cmd, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = os.environ.copy()
    root = os.path.dirname(os.path.abspath(__file__))
    env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    logf = open(log_path, 'w', encoding='utf-8')
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                            cwd=root, env=env), logf


def parse_dim(name: str):
    if '_d' in name:
        try:
            return int(name.split('_d')[-1])
        except Exception:
            return None
    return None


def bootstrap_ci(vals, n_boot=2000, alpha=0.05, seed=0):
    import numpy as np
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return None, None, None
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_boot):
        sample = vals[rng.randint(0, len(vals), size=len(vals))]
        means.append(sample.mean())
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return float(vals.mean()), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--screen-summary', type=str, default='')
    ap.add_argument('--dims', type=str, default='')  # e.g. 16,32
    ap.add_argument('--episodes', type=int, default=400)
    ap.add_argument('--warmup', type=int, default=1500)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--seeds', type=str, default='42,43,44')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--config', type=str, default='config/config_coupling_vfl_stable.yaml')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--max-parallel', type=int, default=3)
    ap.add_argument('--run-dp', action='store_true')
    ap.add_argument('--skip-nodp', action='store_true')
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    dims = []
    if args.dims:
        dims = [int(x) for x in args.dims.split(',') if x.strip()]
    elif args.screen_summary and os.path.exists(args.screen_summary):
        with open(args.screen_summary, 'r', encoding='utf-8') as f:
            scr = json.load(f)
        for name in scr.get('best_embedding_variants', []):
            d = parse_dim(name)
            if d is not None:
                dims.append(d)
    if not dims:
        dims = [16, 32]

    tag = args.tag or ('full_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out_root = os.path.join('experiments', f'parallel_{tag}')
    os.makedirs(out_root, exist_ok=True)
    py = sys.executable

    jobs = []
    if not args.skip_nodp:
        for variant in ['q_sum', 'q_mlp', 'ctde']:
            for seed in seeds:
                seed_tag = f'{tag}_s{seed}'
                jobs.append({
                    'name': f'{variant}_s{seed}',
                    'variant': variant,
                    'seed': seed,
                    'cmd': [
                        py, 'run_single_variant.py', variant,
                        '--episodes', str(args.episodes),
                        '--warmup', str(args.warmup),
                        '--eval-episodes', str(args.eval_episodes),
                        '--seed', str(seed),
                        '--device', args.device,
                        '--config', args.config,
                        '--tag', seed_tag,
                        '--diagnose-q',
                    ],
                })
        for d in dims:
            for seed in seeds:
                seed_tag = f'{tag}_s{seed}'
                jobs.append({
                    'name': f'embedding_nodp_d{d}_s{seed}',
                    'variant': 'embedding_nodp',
                    'seed': seed,
                    'dim': d,
                    'cmd': [
                        py, 'run_single_variant.py', 'embedding_nodp',
                        '--embedding-dim', str(d),
                        '--episodes', str(args.episodes),
                        '--warmup', str(args.warmup),
                        '--eval-episodes', str(args.eval_episodes),
                        '--seed', str(seed),
                        '--device', args.device,
                        '--config', args.config,
                        '--tag', seed_tag,
                        '--diagnose-q',
                    ],
                })

    # DP jobs deferred until after NoDP aggregation unless only-dp
    print(f'Full validation tag={tag} dims={dims} seeds={seeds} jobs={len(jobs)}')
    running, queue, finished = [], list(jobs), []
    while queue or running:
        while queue and len(running) < args.max_parallel:
            job = queue.pop(0)
            log = os.path.join(out_root, f"{job['name']}.log")
            proc, logf = launch(job['cmd'], log)
            running.append((job, proc, logf, time.time()))
            print(f'  LAUNCH {job["name"]} pid={proc.pid}', flush=True)
        still = []
        for job, proc, logf, t0 in running:
            ret = proc.poll()
            if ret is None:
                still.append((job, proc, logf, t0))
            else:
                logf.close()
                finished.append((job, ret, time.time() - t0))
                print(f'  DONE {job["name"]} exit={ret}', flush=True)
        running = still
        time.sleep(8)

    # Aggregate NoDP
    by_method = {}
    rows = []
    for job, exit_code, dt in finished:
        # directory naming
        if job['variant'] == 'embedding_nodp':
            dirname = f"embedding_nodp_d{job['dim']}"
        else:
            dirname = job['variant']
        # run_single_variant nests by variant only; multiple seeds overwrite!
        # We fix by reading the last write - to avoid overwrite, rename based on run_meta.
        # Safer: look for matching seed in run_meta under sibling dirs - for this
        # launcher we place seed in tag suffix per job via unique tag.
        pass

    # Because run_single_variant puts all same-variant runs under same folder and
    # overwrites, rematerialize using unique tags per seed. Re-run aggregation by
    # scanning all parallel_* children is messy. Instead rewrite: we used same tag
    # for all seeds -> overwrites. Fix: jobs should use tag=f'{tag}_s{seed}'.

    # Re-aggregate from finished job logs' sibling dirs with seed-suffixed tags:
    # For completed jobs above, if they overwrote, results are incomplete.
    # Emit instructions + also write what we can find.

    methods = {}
    # Discover all experiment dirs matching tag prefix
    exp_root = 'experiments'
    for dname in os.listdir(exp_root):
        if not dname.startswith('parallel_'):
            continue
        if tag not in dname and not dname.endswith(tag) and f'parallel_{tag}' != dname:
            # also accept parallel_{tag}_s*
            if not dname.startswith(f'parallel_{tag}'):
                continue
        base = os.path.join(exp_root, dname)
        for variant_dir in os.listdir(base):
            ev = os.path.join(base, variant_dir, 'eval_summary.json')
            meta = os.path.join(base, variant_dir, 'run_meta.json')
            if not os.path.exists(ev):
                continue
            with open(ev, 'r', encoding='utf-8') as f:
                s = json.load(f)
            seed = s.get('seed')
            if seed is None and os.path.exists(meta):
                with open(meta, 'r', encoding='utf-8') as f:
                    seed = json.load(f).get('seed')
            key = variant_dir
            methods.setdefault(key, []).append({
                'seed': seed,
                'return_mean': s.get('return_mean'),
                'viol_steps_mean': s.get('viol_steps_mean'),
                'min_voltage_mean': s.get('min_voltage_mean'),
                'dp_rho_last': s.get('dp_rho_last'),
                'diag_pearson': s.get('diag_pearson'),
                'diag_delta_r2': s.get('diag_delta_r2'),
                'path': ev,
            })

    agg = {}
    import numpy as np
    for key, items in methods.items():
        rets = [x['return_mean'] for x in items if x['return_mean'] is not None]
        mean, lo, hi = bootstrap_ci(rets)
        agg[key] = {
            'n_seeds': len(rets),
            'return_mean': mean,
            'return_ci95': [lo, hi],
            'return_std': float(np.std(rets)) if rets else None,
            'returns': rets,
            'viol_mean': float(np.mean([x['viol_steps_mean'] for x in items if x['viol_steps_mean'] is not None])) if items else None,
        }

    # CTDE ratio
    ctde = agg.get('ctde', {}).get('return_mean')
    conclusions = []
    best_emb_key, best_emb_ret = None, -1e18
    for k, v in agg.items():
        if k.startswith('embedding_nodp') and v.get('return_mean') is not None:
            if v['return_mean'] > best_emb_ret:
                best_emb_ret = v['return_mean']
                best_emb_key = k
    if ctde and best_emb_key:
        ratio = best_emb_ret / ctde
        if ratio >= 0.9:
            conclusions.append('EMBEDDING_NODP_NEAR_CTDE')
        elif best_emb_ret > max(
            (agg.get('q_mlp', {}) or {}).get('return_mean') or -1e18,
            (agg.get('q_sum', {}) or {}).get('return_mean') or -1e18,
        ):
            conclusions.append('EMBEDDING_HELPS_BUT_GAP_REMAINS')
        else:
            conclusions.append('EMBEDDING_NO_GAIN')
        agg['_ctde_ratio'] = ratio
        agg['_best_embedding'] = best_emb_key

    report = {
        'tag': tag,
        'dims': dims,
        'seeds': seeds,
        'episodes': args.episodes,
        'aggregate': agg,
        'conclusions': conclusions,
    }
    with open(os.path.join(out_root, 'full_validation_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # Stage-3 DP on best embedding dim
    if args.run_dp and best_emb_key:
        best_dim = parse_dim(best_emb_key) or dims[0]
        dp_tag = tag + '_dp'
        dp_jobs = []
        for seed in seeds:
            # Q-DP uniform baseline
            dp_jobs.append({
                'name': f'vfl_dp_uniform_s{seed}',
                'cmd': [
                    py, 'run_single_variant.py', 'vfl_dp_uniform',
                    '--episodes', str(args.episodes),
                    '--warmup', str(args.warmup),
                    '--eval-episodes', str(args.eval_episodes),
                    '--seed', str(seed),
                    '--device', args.device,
                    '--config', args.config,
                    '--tag', f'{dp_tag}_s{seed}',
                ],
            })
            dp_jobs.append({
                'name': f'embedding_dp_d{best_dim}_s{seed}',
                'cmd': [
                    py, 'run_single_variant.py', 'embedding_dp',
                    '--embedding-dim', str(best_dim),
                    '--episodes', str(args.episodes),
                    '--warmup', str(args.warmup),
                    '--eval-episodes', str(args.eval_episodes),
                    '--seed', str(seed),
                    '--device', args.device,
                    '--config', args.config,
                    '--tag', f'{dp_tag}_s{seed}',
                ],
            })
        running, queue = [], dp_jobs
        dp_root = os.path.join('experiments', f'parallel_{dp_tag}')
        os.makedirs(dp_root, exist_ok=True)
        while queue or running:
            while queue and len(running) < args.max_parallel:
                job = queue.pop(0)
                proc, logf = launch(job['cmd'], os.path.join(dp_root, f"{job['name']}.log"))
                running.append((job, proc, logf))
                print(f'  DP LAUNCH {job["name"]} pid={proc.pid}', flush=True)
            still = []
            for job, proc, logf in running:
                if proc.poll() is None:
                    still.append((job, proc, logf))
                else:
                    logf.close()
                    print(f'  DP DONE {job["name"]} exit={proc.returncode}', flush=True)
            running = still
            time.sleep(8)

        # Aggregate DP
        dp_agg = {}
        for dname in os.listdir('experiments'):
            if not dname.startswith(f'parallel_{dp_tag}'):
                continue
            base = os.path.join('experiments', dname)
            for variant_dir in os.listdir(base):
                ev = os.path.join(base, variant_dir, 'eval_summary.json')
                if not os.path.exists(ev):
                    continue
                with open(ev, 'r', encoding='utf-8') as f:
                    s = json.load(f)
                dp_agg.setdefault(variant_dir, []).append(s.get('return_mean'))
        dp_report = {
            'best_dim': best_dim,
            'returns_by_method': {
                k: {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'values': v}
                for k, v in dp_agg.items() if v
            },
        }
        # Degradation relative to NoDP best
        nodp = best_emb_ret
        emb_dp_key = f'embedding_dp_d{best_dim}'
        if emb_dp_key in dp_report['returns_by_method'] and nodp:
            dp_mean = dp_report['returns_by_method'][emb_dp_key]['mean']
            drop = (nodp - dp_mean) / max(abs(nodp), 1e-8)
            dp_report['utility_drop_vs_nodp'] = drop
            if drop > 0.3:
                conclusions.append('EMBEDDING_DP_LARGE_DEGRADATION')
            else:
                conclusions.append('EMBEDDING_DP_ACCEPTABLE_TRADEOFF')
        with open(os.path.join(out_root, 'dp_validation_summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'dp': dp_report, 'conclusions': conclusions}, f, indent=2)
        print(json.dumps(dp_report, indent=2))


if __name__ == '__main__':
    main()
