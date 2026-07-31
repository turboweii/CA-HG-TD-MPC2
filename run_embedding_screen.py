"""
Stage-1 short NoDP screening for Q-sum / Q-MLP / Embedding dims / CTDE.

Launches parallel processes and aggregates eval_summary.json.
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
    proc = subprocess.Popen(
        cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=root, env=env
    )
    return proc, logf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=80)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--eval-episodes', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--config', type=str, default='config/config_coupling_vfl_stable.yaml')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--dims', type=str, default='4,8,16,32,64')
    ap.add_argument('--max-parallel', type=int, default=3)
    args = ap.parse_args()

    tag = args.tag or ('screen_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    dims = [int(x) for x in args.dims.split(',') if x.strip()]
    py = sys.executable
    jobs = []
    # Baselines
    for variant in ['q_sum', 'q_mlp', 'ctde']:
        jobs.append({
            'name': variant,
            'cmd': [
                py, 'run_single_variant.py', variant,
                '--episodes', str(args.episodes),
                '--warmup', str(args.warmup),
                '--eval-episodes', str(args.eval_episodes),
                '--seed', str(args.seed),
                '--device', args.device,
                '--config', args.config,
                '--tag', tag,
                '--diagnose-q',
            ],
        })
    for d in dims:
        jobs.append({
            'name': f'embedding_nodp_d{d}',
            'cmd': [
                py, 'run_single_variant.py', 'embedding_nodp',
                '--embedding-dim', str(d),
                '--episodes', str(args.episodes),
                '--warmup', str(args.warmup),
                '--eval-episodes', str(args.eval_episodes),
                '--seed', str(args.seed),
                '--device', args.device,
                '--config', args.config,
                '--tag', tag,
                '--diagnose-q',
            ],
        })

    out_root = os.path.join('experiments', f'parallel_{tag}')
    os.makedirs(out_root, exist_ok=True)
    running = []
    queue = list(jobs)
    finished = []

    print(f'Screen tag={tag}  jobs={len(jobs)}  max_parallel={args.max_parallel}')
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
                finished.append((job['name'], ret, time.time() - t0))
                print(f'  DONE {job["name"]} exit={ret} time={time.time()-t0:.0f}s', flush=True)
        running = still
        time.sleep(5)

    # Aggregate
    summary = []
    for name, exit_code, dt in finished:
        # find dir
        candidate = os.path.join(out_root, name)
        ev = os.path.join(candidate, 'eval_summary.json')
        row = {'name': name, 'exit_code': exit_code, 'time_s': dt}
        if os.path.exists(ev):
            with open(ev, 'r', encoding='utf-8') as f:
                s = json.load(f)
            row.update({
                'return_mean': s.get('return_mean'),
                'return_std': s.get('return_std'),
                'viol_steps_mean': s.get('viol_steps_mean'),
                'min_voltage_mean': s.get('min_voltage_mean'),
                'diag_pearson': s.get('diag_pearson'),
                'diag_delta_r2': s.get('diag_delta_r2'),
                'embedding_dim': s.get('embedding_dim'),
            })
        summary.append(row)

    # Rank embedding dims
    emb_rows = [r for r in summary if r['name'].startswith('embedding_nodp') and r.get('return_mean') is not None]
    emb_rows.sort(key=lambda x: x['return_mean'], reverse=True)
    best = [r['name'] for r in emb_rows[:2]]
    report = {
        'tag': tag,
        'episodes': args.episodes,
        'seed': args.seed,
        'results': summary,
        'best_embedding_variants': best,
        'ctde_return': next((r.get('return_mean') for r in summary if r['name'] == 'ctde'), None),
    }
    with open(os.path.join(out_root, 'screen_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f'Wrote {out_root}/screen_summary.json')


if __name__ == '__main__':
    main()
