"""
Offline Q-redundancy analysis from q_diagnosis.json / checkpoints.

Usage:
  python analyze_q_redundancy.py --diagnosis path/to/q_diagnosis.json
  python analyze_q_redundancy.py --run-dir experiments/parallel_xxx/q_mlp
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

import numpy as np


def analyze_arrays(q_pdn, q_tn, q_mix, td_target) -> Dict:
    q_pdn = np.asarray(q_pdn, dtype=float)
    q_tn = np.asarray(q_tn, dtype=float)
    q_mix = np.asarray(q_mix, dtype=float)
    tgt = np.asarray(td_target, dtype=float)

    def r2(y, yhat):
        return float(1.0 - np.sum((y - yhat) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))

    def fit(X, y):
        A = np.concatenate([X, np.ones((len(y), 1))], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        return pred, r2(y, pred)

    pearson = float(np.corrcoef(q_pdn, q_tn)[0, 1])
    _, r2_pdn = fit(q_pdn.reshape(-1, 1), tgt)
    _, r2_tn = fit(q_tn.reshape(-1, 1), tgt)
    _, r2_sum = fit((q_pdn + q_tn).reshape(-1, 1), tgt)
    _, r2_both = fit(np.stack([q_pdn, q_tn], axis=1), tgt)
    _, r2_mix = fit(q_mix.reshape(-1, 1), tgt)

    rng = np.random.RandomState(0)
    _, r2_shuf = fit(np.stack([q_pdn, q_tn[rng.permutation(len(q_tn))]], axis=1), tgt)

    M = np.stack([q_pdn - q_pdn.mean(), q_tn - q_tn.mean()], axis=1)
    s = np.linalg.svd(M, compute_uv=False)
    s = s / (s.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(s * np.log(s + 1e-12))))
    vif = float(1.0 / max(1e-8, 1.0 - pearson ** 2))
    mix_minus_sum = np.abs(q_mix - (q_pdn + q_tn))

    verdict = []
    if abs(pearson) > 0.9:
        verdict.append('HIGH_CORRELATION')
    if (r2_both - max(r2_pdn, r2_tn)) < 0.02:
        verdict.append('LOW_INCREMENTAL_R2')
    if (r2_both - r2_shuf) < 0.02:
        verdict.append('SHUFFLE_INSENSITIVE')
    if np.mean(mix_minus_sum) / (np.mean(np.abs(q_mix)) + 1e-8) < 0.05:
        verdict.append('MLP_NEAR_SUM')
    if not verdict:
        verdict.append('POSSIBLE_COMPLEMENTARY_SIGNAL')

    return {
        'n': int(len(q_pdn)),
        'pearson': pearson,
        'vif': vif,
        'effective_rank': eff_rank,
        'r2_pdn': r2_pdn,
        'r2_tn': r2_tn,
        'r2_sum': r2_sum,
        'r2_both': r2_both,
        'r2_mix': r2_mix,
        'delta_r2_second_q': float(r2_both - max(r2_pdn, r2_tn)),
        'delta_r2_vs_shuffle': float(r2_both - r2_shuf),
        'rel_mix_minus_sum': float(np.mean(mix_minus_sum) / (np.mean(np.abs(q_mix)) + 1e-8)),
        'verdict': verdict,
        'redundant': bool(
            abs(pearson) > 0.9
            and (r2_both - max(r2_pdn, r2_tn)) < 0.02
            and (r2_both - r2_shuf) < 0.02
        ),
    }


def load_diagnosis(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'summary' in data and 'q_pdn' in data:
        return analyze_arrays(
            data['q_pdn'], data['q_tn'], data['q_mix'], data['td_target']
        )
    # already a summary
    return data


def maybe_plot(run_dir: str, data: Dict, diagnosis_path: Optional[str]) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    if diagnosis_path is None or not os.path.exists(diagnosis_path):
        return
    with open(diagnosis_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    if 'q_pdn' not in raw:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(raw['q_pdn'], raw['q_tn'], s=4, alpha=0.4)
    axes[0].set_xlabel('Q_PDN')
    axes[0].set_ylabel('Q_TN')
    axes[0].set_title(f"pearson={data.get('pearson', float('nan')):.3f}")
    axes[1].bar(
        ['pdn', 'tn', 'sum', 'both', 'mix', 'shufΔ'],
        [
            data.get('r2_pdn', 0),
            data.get('r2_tn', 0),
            data.get('r2_sum', 0),
            data.get('r2_both', 0),
            data.get('r2_mix', 0),
            data.get('delta_r2_vs_shuffle', 0),
        ],
    )
    axes[1].set_ylabel('R² / ΔR²')
    axes[1].set_title('TD-target predictive power')
    fig.tight_layout()
    out = os.path.join(run_dir, 'q_redundancy_plots.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diagnosis', type=str, default='')
    ap.add_argument('--run-dir', type=str, default='')
    args = ap.parse_args()

    if args.run_dir:
        diag_path = os.path.join(args.run_dir, 'q_diagnosis.json')
        if not os.path.exists(diag_path):
            diag_path = os.path.join(args.run_dir, 'q_diagnosis_summary.json')
        out_dir = args.run_dir
    else:
        diag_path = args.diagnosis
        out_dir = os.path.dirname(diag_path) or '.'

    result = load_diagnosis(diag_path)
    out_path = os.path.join(out_dir, 'q_redundancy_report.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    q_path = os.path.join(out_dir, 'q_diagnosis.json')
    maybe_plot(out_dir, result, q_path if os.path.exists(q_path) else diag_path)

    print(json.dumps(result, indent=2))
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
