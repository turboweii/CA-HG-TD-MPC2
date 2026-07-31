"""
Plot noise decay side-effect analysis (IEEE style).

Compares VFL-SAC with noise decay vs VFL-SAC without noise decay (baseline),
and optionally vs CTDE-SAC (upper bound without privacy noise).

Generates separate IEEE-compliant figures:
1. Episode return comparison
2. Noise std evolution over training
3. Charging revenue comparison
4. Congestion cost comparison
5. Multi-metric side-effect summary
"""

import argparse
import os
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ============================================================
# IEEE style configuration
# ============================================================
def setup_ieee_style():
    """Configure matplotlib for IEEE double-column journal figures."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 7.5,
        'legend.title_fontsize': 8,
        'lines.linewidth': 1.0,
        'lines.markersize': 4,
        'axes.linewidth': 0.6,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.4,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'legend.framealpha': 0.8,
        'legend.edgecolor': '0.8',
        'legend.fancybox': False,
        'legend.frameon': True,
    })


IEEE_SINGLE_COL_WIDTH = 3.5
IEEE_FIG_HEIGHT_SINGLE = 2.6

# Curve styles
STYLES = {
    'VFL-SAC (w/ decay)': {
        'color': '#D95319',   # Orange-red
        'linestyle': '-',
    },
    'VFL-SAC (w/o decay)': {
        'color': '#7E2F8E',   # Purple
        'linestyle': '-',
    },
    'CTDE-SAC': {
        'color': '#77AC30',   # Green
        'linestyle': '--',
    },
}


def load_history(path: str):
    """Load training history JSON."""
    if not os.path.exists(path):
        print(f"Warning: {path} not found")
        return None
    with open(path, 'r') as f:
        return json.load(f)


def smooth_curve(data, window=20):
    """Moving average smoothing."""
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


def _plot_metric(curves, ylabel, save_path, window=20):
    """
    Generic single-metric plot.
    
    curves: list of (label, episodes_data, style_dict)
    """
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    for label, data, style in curves:
        episodes = range(1, len(data) + 1)
        ax.plot(episodes, data, color=style['color'], alpha=0.12, linewidth=0.4)
        if len(data) > window:
            smooth = smooth_curve(data, window)
            ax.plot(range(window, len(data) + 1), smooth,
                    color=style['color'], linestyle=style['linestyle'],
                    linewidth=1.5, label=label)
        else:
            ax.plot(episodes, data, color=style['color'],
                    linestyle=style['linestyle'], linewidth=1.5, label=label)

    ax.set_xlabel('Episode')
    ax.set_ylabel(ylabel)
    ax.legend(loc='best', borderpad=0.3, handlelength=1.8, handletextpad=0.4)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_noise_std_evolution(histories, save_path, window=20):
    """Plot how noise_std changes over training episodes."""
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    for label, history, style in histories:
        noise_stds = [ep.get('noise_std', 0) for ep in history]
        if all(v == 0 for v in noise_stds):
            continue
        episodes = range(1, len(noise_stds) + 1)
        if len(noise_stds) > window:
            smooth = smooth_curve(noise_stds, window)
            ax.plot(range(window, len(noise_stds) + 1), smooth,
                    color=style['color'], linestyle=style['linestyle'],
                    linewidth=1.5, label=label)
        else:
            ax.plot(episodes, noise_stds, color=style['color'],
                    linestyle=style['linestyle'], linewidth=1.5, label=label)

    ax.set_xlabel('Episode')
    ax.set_ylabel(r'DP Noise Std ($\sigma$)')
    ax.legend(loc='best', borderpad=0.3, handlelength=1.8)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_final_summary_bar(histories_dict, save_path):
    """Bar chart comparing final performance metrics across configurations."""
    methods = list(histories_dict.keys())
    metrics = {
        'Episode Return': lambda h: [ep['episode_return'] for ep in h],
        'Charging Revenue': lambda h: [ep.get('total_charging_revenue', 0) for ep in h],
        'Congestion Cost': lambda h: [ep.get('total_congestion_cost', 0) for ep in h],
    }

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_SINGLE_COL_WIDTH * 2.05, IEEE_FIG_HEIGHT_SINGLE))

    for ax_idx, (metric_name, getter) in enumerate(metrics.items()):
        ax = axes[ax_idx]
        x = np.arange(len(methods))
        vals, errs = [], []

        for method in methods:
            history = histories_dict[method]
            data = getter(history)
            final_n = max(10, len(data) // 10)
            vals.append(np.mean(data[-final_n:]))
            errs.append(np.std(data[-final_n:]))

        colors = [STYLES.get(m, {}).get('color', 'gray') for m in methods]
        bars = ax.bar(x, vals, yerr=errs, color=colors, alpha=0.85,
                      edgecolor='black', linewidth=0.4, capsize=3,
                      error_kw={'linewidth': 0.8}, width=0.55)

        ax.set_xticks(x)
        # Shorten labels for readability
        short_labels = [m.replace('VFL-SAC ', '').replace('(', '').replace(')', '')
                        for m in methods]
        ax.set_xticklabels(short_labels, rotation=0, fontsize=6.5)
        ax.set_ylabel(f'{metric_name} ($)')
        ax.grid(True, alpha=0.3, axis='y', linewidth=0.4)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{val:.0f}', ha='center', va='bottom', fontsize=5.5,
                    fontweight='bold')

    fig.tight_layout(pad=0.4)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Plot noise decay side-effect analysis (IEEE style)')
    parser.add_argument('--decay-dir', type=str, required=True,
                        help='Path to with_noise_decay experiment directory')
    parser.add_argument('--baseline-dir', type=str, required=True,
                        help='Path to baseline VFL-SAC (no decay) directory')
    parser.add_argument('--ctde-dir', type=str, default=None,
                        help='Optional: CTDE-SAC directory for upper bound')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for plots')

    args = parser.parse_args()

    setup_ieee_style()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("Loading experiment data...")
    decay_history = load_history(
        os.path.join(args.decay_dir, 'training_history.json'))
    baseline_history = load_history(
        os.path.join(args.baseline_dir, 'training_history.json'))

    if decay_history is None or baseline_history is None:
        print("Error: could not load required histories!")
        return

    print(f"  VFL-SAC (w/ decay):  {len(decay_history)} episodes")
    print(f"  VFL-SAC (w/o decay): {len(baseline_history)} episodes")

    ctde_history = None
    if args.ctde_dir:
        ctde_history = load_history(
            os.path.join(args.ctde_dir, 'training_history.json'))
        if ctde_history:
            print(f"  CTDE-SAC:            {len(ctde_history)} episodes")

    # Build curve sets
    s_decay = STYLES['VFL-SAC (w/ decay)']
    s_base = STYLES['VFL-SAC (w/o decay)']
    s_ctde = STYLES['CTDE-SAC']

    base_curves = [
        ('VFL-SAC (w/ decay)', decay_history, s_decay),
        ('VFL-SAC (w/o decay)', baseline_history, s_base),
    ]
    if ctde_history:
        base_curves.append(('CTDE-SAC', ctde_history, s_ctde))

    prefix = os.path.join(args.output_dir, 'noise_decay')

    print(f"\nGenerating IEEE-style noise decay plots...")

    # 1. Episode Return
    _plot_metric(
        [(l, [ep['episode_return'] for ep in h], s)
         for l, h, s in base_curves],
        ylabel='Episode Return ($)',
        save_path=f'{prefix}_episode_return.png',
    )

    # 2. Noise std evolution
    plot_noise_std_evolution(
        [(l, h, s) for l, h, s in base_curves],
        save_path=f'{prefix}_noise_std.png',
    )

    # 3. Charging Revenue
    _plot_metric(
        [(l, [ep.get('total_charging_revenue', 0) for ep in h], s)
         for l, h, s in base_curves],
        ylabel='Charging Revenue ($)',
        save_path=f'{prefix}_charging_revenue.png',
    )

    # 4. Congestion Cost
    _plot_metric(
        [(l, [ep.get('total_congestion_cost', 0) for ep in h], s)
         for l, h, s in base_curves],
        ylabel='Congestion Cost ($)',
        save_path=f'{prefix}_congestion_cost.png',
    )

    # 5. Final summary bar
    histories_dict = {
        'VFL-SAC (w/ decay)': decay_history,
        'VFL-SAC (w/o decay)': baseline_history,
    }
    if ctde_history:
        histories_dict['CTDE-SAC'] = ctde_history
    plot_final_summary_bar(histories_dict, f'{prefix}_summary_bar.png')

    print(f"\nAll noise decay plots saved to: {args.output_dir}/")

    # Print numerical comparison
    print("\n" + "="*60)
    print("Noise Decay Side-Effect Summary")
    print("="*60)

    for name, history in [('VFL-SAC (w/ decay)', decay_history),
                           ('VFL-SAC (w/o decay)', baseline_history)]:
        returns = [ep['episode_return'] for ep in history]
        final_n = max(10, len(returns) // 10)
        print(f"\n{name}:")
        print(f"  Final Return: {np.mean(returns[-final_n:]):.2f} "
              f"+/- {np.std(returns[-final_n:]):.2f}")
        print(f"  Max Return:   {np.max(returns):.2f}")

    d_ret = [ep['episode_return'] for ep in decay_history]
    b_ret = [ep['episode_return'] for ep in baseline_history]
    final_n = max(10, len(d_ret) // 10)
    diff = np.mean(d_ret[-final_n:]) - np.mean(b_ret[-final_n:])
    pct = diff / abs(np.mean(b_ret[-final_n:])) * 100
    print(f"\nDifference (decay - baseline): {diff:+.2f} ({pct:+.2f}%)")
    print("="*60)


if __name__ == '__main__':
    main()
