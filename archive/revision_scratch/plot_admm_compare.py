"""Combined plot: ADMM dual vs independent/ctde + ADMM mechanism convergence."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ELASTIC = 'experiments/stage0_20260602_164320_s0_elastic'
ADMM = 'experiments/stage0_20260602_183258_admm_full'


def load(path, key='episode_return'):
    with open(path) as f:
        h = json.load(f)
    return h


def smooth(x, k=11):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    c = np.convolve(x, np.ones(k) / k, mode='valid')
    return np.concatenate([[c[0]] * (len(x) - len(c)), c])


ind = [e['episode_return'] for e in load(f'{ELASTIC}/independent/independent_history.json')]
ctde = [e['episode_return'] for e in load(f'{ELASTIC}/ctde/ctde_history.json')]
glob = [e['episode_return'] for e in load(f'{ELASTIC}/global/global_history.json')]
dh = load(f'{ADMM}/dual/dual_history.json')
dual = [e['episode_return'] for e in dh]
lam = [e.get('lambda_norm', 0) for e in dh]
cons = [e.get('consensus_residual', 0) for e in dh]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(smooth(ind), color='#888888', lw=2.2, label=f'Independent ({np.mean(ind[-30:]):.0f})')
ax1.plot(smooth(dual), color='#d62728', lw=2.2, label=f'Dual-ADMM ({np.mean(dual[-30:]):.0f})')
ax1.plot(smooth(glob), color='#1f77b4', lw=2.2, label=f'Global ({np.mean(glob[-30:]):.0f})')
ax1.plot(smooth(ctde), color='#2ca02c', lw=2.2, label=f'CTDE ({np.mean(ctde[-30:]):.0f})')
ax1.set_xlabel('Episode'); ax1.set_ylabel('Social welfare return')
ax1.set_title('Social welfare (elasticity ON, same config/seed)')
ax1.legend(loc='lower right', fontsize=9); ax1.grid(alpha=0.3)

ax2b = ax2.twinx()
l1 = ax2.plot(lam, color='#9467bd', lw=2.0, label='|lambda| (dual price)')
l2 = ax2b.plot(cons, color='#ff7f0e', lw=2.0, label='consensus residual')
ax2.set_xlabel('Episode'); ax2.set_ylabel('|lambda|', color='#9467bd')
ax2b.set_ylabel('consensus residual', color='#ff7f0e')
ax2.set_title('ADMM mechanism: dual price & consensus converge')
lns = l1 + l2
ax2.legend(lns, [x.get_label() for x in lns], loc='center right', fontsize=9)
ax2.grid(alpha=0.3)

plt.tight_layout()
out = f'{ADMM}/admm_compare.png'
plt.savefig(out, dpi=150)
print(f'Saved {out}')
print(f'\nFinal social welfare (last 30 ep):')
print(f'  CTDE        : {np.mean(ctde[-30:]):.1f}')
print(f'  Independent : {np.mean(ind[-30:]):.1f}')
print(f'  Global      : {np.mean(glob[-30:]):.1f}')
print(f'  Dual-ADMM   : {np.mean(dual[-30:]):.1f}')
print(f'  consensus residual: {cons[0]:.2f} -> {cons[-1]:.2f}   |lambda|: {lam[-1]:.2f}')
