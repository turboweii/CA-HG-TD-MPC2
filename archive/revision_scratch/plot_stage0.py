"""
Plot Stage 0 results: learning curves of the four information regimes and the
go/no-go table. Usage:
    python plot_stage0.py experiments/stage0_<timestamp>_s0
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODE_FILES = {
    'independent': 'independent/independent_history.json',
    'dual': 'dual/dual_history.json',
    'global': 'global/global_history.json',
    'ctde': 'ctde/ctde_history.json',
}
COLORS = {'independent': '#888888', 'dual': '#d62728',
          'global': '#1f77b4', 'ctde': '#2ca02c'}
LABELS = {'independent': 'Independent (local reward)',
          'dual': 'Dual-price (proposed)',
          'global': 'Global reward (shared)',
          'ctde': 'CTDE (centralized)'}


def smooth(x, k=11):
    if len(x) < k:
        return np.asarray(x, dtype=float)
    c = np.convolve(x, np.ones(k) / k, mode='valid')
    pad = [c[0]] * (len(x) - len(c))
    return np.asarray(pad + list(c))


def load_returns(base, rel):
    path = os.path.join(base, rel)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        hist = json.load(f)
    return [ep['episode_return'] for ep in hist]


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else None
    if base is None:
        cands = sorted([d for d in os.listdir('experiments')
                        if d.startswith('stage0_')])
        base = os.path.join('experiments', cands[-1]) if cands else None
    assert base and os.path.isdir(base), f"experiment dir not found: {base}"
    print(f"Reading {base}")

    plt.figure(figsize=(8, 5))
    table = {}
    for mode, rel in MODE_FILES.items():
        ret = load_returns(base, rel)
        if ret is None:
            continue
        xs = np.arange(1, len(ret) + 1)
        plt.plot(xs, ret, color=COLORS[mode], alpha=0.18)
        plt.plot(xs, smooth(ret), color=COLORS[mode], lw=2.2, label=LABELS[mode])
        n = max(5, len(ret) // 10)
        table[mode] = (float(np.mean(ret[-n:])), float(np.std(ret[-n:])))

    plt.xlabel('Episode')
    plt.ylabel('Social welfare return')
    plt.title('Stage 0: coordination value vs information regime')
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(base, 'stage0_curves.png')
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")

    print("\nFinal (last 10%) social welfare:")
    order = ['independent', 'dual', 'global', 'ctde']
    for m in order:
        if m in table:
            print(f"  {m:12s}: {table[m][0]:9.2f} ± {table[m][1]:5.2f}")
    if 'independent' in table and 'dual' in table:
        ind, dual = table['independent'][0], table['dual'][0]
        print(f"\n  H1 dual - independent = {dual - ind:+.2f} "
              f"({(dual-ind)/abs(ind)*100:+.2f}%)")
        ref = 'global' if 'global' in table else ('ctde' if 'ctde' in table else None)
        if ref:
            denom = table[ref][0] - ind
            if abs(denom) > 1e-6:
                print(f"  H2 gap closure vs {ref} = "
                      f"{(dual-ind)/denom*100:.1f}%")


if __name__ == '__main__':
    main()
