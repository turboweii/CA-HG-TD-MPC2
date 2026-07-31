"""
Plot scalability analysis results for FL-SAC experiments (IEEE style).

Compares algorithm performance across different network scales:
- Original: 12-node TN, ~21-node PDN, 8 FCS
- Scalability: 46-node TN, 141-node PDN, 16 FCS

IEEE figure requirements:
- Single column width: 3.5 inches (88mm)
- Font: Times New Roman (serif), 8-10pt
- DPI: 300+, no titles
"""

import argparse
import os
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ============================================================
# IEEE style configuration (shared with plot_comparison.py)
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
        'legend.fontsize': 7,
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
        'legend.framealpha': 0,
        'legend.edgecolor': '0.8',
        'legend.fancybox': False,
        'legend.frameon': True,
    })


IEEE_SINGLE_COL_WIDTH = 3.5
IEEE_DOUBLE_COL_WIDTH = 7.16
IEEE_FIG_HEIGHT_SINGLE = 2.3


# Method styles
METHOD_STYLES = {
    'VFL-SAC': {'color': '#7E2F8E'},
    'CTDE-SAC': {'color': '#77AC30'},
    'CTDE-TD3': {'color': '#0072BD'},
    'CTDE-DDPG': {'color': '#EDB120'},
    'CTDE-PPO': {'color': '#4DBEEE'},
    'Ind-SAC': {'color': '#D95319'},
}

SCALE_LINESTYLES = {
    'Original': '-',
    'Large-scale': '--',
}


def load_history(exp_dir: str):
    """Load training history from experiment directory"""
    history_path = os.path.join(exp_dir, 'training_history.json')
    if not os.path.exists(history_path):
        return None
    with open(history_path, 'r') as f:
        return json.load(f)


def smooth_curve(data, window=50):
    """Apply moving average smoothing"""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')


def load_results(exp_dir, method_dirs):
    """Load results for all methods from an experiment directory."""
    results = {}
    for method_name, method_dir in method_dirs.items():
        full_path = os.path.join(exp_dir, method_dir)
        if os.path.exists(full_path):
            history = load_history(full_path)
            if history:
                results[method_name] = history
                print(f"  Loaded {method_name}: {len(history)} episodes")
    return results


# ============================================================
# Individual IEEE-compliant plots
# ============================================================

def plot_training_curves_per_method(original_results, scalability_results,
                                     save_dir, window=20):
    """
    For each method, plot original vs scalability training curves
    as a separate IEEE figure.
    """
    saved = []
    methods = ['VFL-SAC', 'CTDE-SAC', 'CTDE-TD3', 'CTDE-DDPG', 'CTDE-PPO', 'Ind-SAC']

    for method in methods:
        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

        color = METHOD_STYLES.get(method, {}).get('color', 'gray')

        for scale_name, results in [('Original', original_results),
                                     ('Large-scale', scalability_results)]:
            if method not in results or results[method] is None:
                continue

            history = results[method]
            returns = [ep['episode_return'] for ep in history]
            episodes = range(1, len(returns) + 1)
            ls = SCALE_LINESTYLES[scale_name]

            ax.plot(episodes, returns, color=color, alpha=0.12, linewidth=0.4)
            if len(returns) > window:
                smooth = smooth_curve(returns, window)
                ax.plot(range(window, len(returns) + 1), smooth,
                        color=color, linestyle=ls, linewidth=1.5,
                        label=scale_name)
            else:
                ax.plot(episodes, returns, color=color, linestyle=ls,
                        linewidth=1.5, label=scale_name)

        ax.set_xlabel('Episode')
        ax.set_ylabel('Episode Return ($)')
        ax.legend(loc='best', borderpad=0.3, handlelength=1.8,
                  handletextpad=0.4)
        ax.grid(True, alpha=0.3, linewidth=0.4)

        fig.tight_layout(pad=0.3)
        safe_name = method.replace('-', '_').replace(' ', '_')
        path = os.path.join(save_dir, f'scalability_{safe_name}_curves.png')
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Saved: {path}")
        plt.close(fig)
        saved.append(path)

    return saved


def plot_final_bar_comparison(original_results, scalability_results,
                               save_dir):
    """Bar chart comparing final performance across scales."""
    methods = ['VFL-SAC', 'CTDE-SAC', 'CTDE-TD3', 'CTDE-DDPG', 'CTDE-PPO', 'Ind-SAC']

    orig_returns, orig_stds = [], []
    scale_returns, scale_stds = [], []

    for method in methods:
        for res_list, ret_list, std_list in [
            (original_results, orig_returns, orig_stds),
            (scalability_results, scale_returns, scale_stds),
        ]:
            if method in res_list and res_list[method]:
                returns = [ep['episode_return'] for ep in res_list[method]]
                final_n = max(10, len(returns) // 10)
                ret_list.append(np.mean(returns[-final_n:]))
                std_list.append(np.std(returns[-final_n:]))
            else:
                ret_list.append(0)
                std_list.append(0)

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    x = np.arange(len(methods))
    width = 0.32

    ax.bar(x - width/2, orig_returns, width, yerr=orig_stds,
           label='Original', color='#4DBEEE', capsize=3, alpha=0.85,
           edgecolor='black', linewidth=0.4, error_kw={'linewidth': 0.8})
    ax.bar(x + width/2, scale_returns, width, yerr=scale_stds,
           label='Large-scale', color='#EDB120', capsize=3, alpha=0.85,
           edgecolor='black', linewidth=0.4, error_kw={'linewidth': 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha='right')
    ax.set_ylabel('Final Episode Return ($)')
    ax.legend(loc='best', borderpad=0.3)
    ax.grid(True, alpha=0.3, axis='y', linewidth=0.4)

    fig.tight_layout(pad=0.3)
    path = os.path.join(save_dir, 'scalability_final_bar.png')
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {path}")
    plt.close(fig)
    return path


def plot_performance_ratio(original_results, scalability_results, save_dir):
    """Bar chart of scalability / original performance ratio."""
    methods = ['VFL-SAC', 'CTDE-SAC', 'CTDE-TD3', 'CTDE-DDPG', 'CTDE-PPO', 'Ind-SAC']

    ratios = []
    for method in methods:
        orig_val, scale_val = 0, 0
        if method in original_results and original_results[method]:
            returns = [ep['episode_return'] for ep in original_results[method]]
            final_n = max(10, len(returns) // 10)
            orig_val = np.mean(returns[-final_n:])
        if method in scalability_results and scalability_results[method]:
            returns = [ep['episode_return'] for ep in scalability_results[method]]
            final_n = max(10, len(returns) // 10)
            scale_val = np.mean(returns[-final_n:])
        ratios.append(scale_val / orig_val if orig_val != 0 else 0)

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    x = np.arange(len(methods))
    colors = [METHOD_STYLES.get(m, {}).get('color', 'gray') for m in methods]

    bars = ax.bar(x, ratios, color=colors, alpha=0.85,
                  edgecolor='black', linewidth=0.4, width=0.5)
    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha='right')
    ax.set_ylabel('Performance Ratio (Large / Original)')
    ax.grid(True, alpha=0.3, axis='y', linewidth=0.4)

    for bar, val in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7,
                fontweight='bold')

    fig.tight_layout(pad=0.3)
    path = os.path.join(save_dir, 'scalability_ratio.png')
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {path}")
    plt.close(fig)
    return path


def plot_single_scale_metrics(results, save_dir, scale_tag, window=20):
    """Plot episode return and avg reward for a single scale as separate figures."""
    saved = []

    metrics = [
        ('episode_return', 'Episode Return ($)',
         lambda ep: ep['episode_return']),
        ('avg_reward', 'Avg. Reward per Step ($)',
         lambda ep: ep['avg_reward']),
    ]

    for key, ylabel, getter in metrics:
        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

        for method, history in results.items():
            if history is None:
                continue
            style = METHOD_STYLES.get(method, {'color': 'gray'})
            data = [getter(ep) for ep in history]
            episodes = range(1, len(data) + 1)

            ax.plot(episodes, data, color=style['color'], alpha=0.15, linewidth=0.5)
            if len(data) > window:
                smooth = smooth_curve(data, window)
                ax.plot(range(window, len(data) + 1), smooth,
                        color=style['color'], linewidth=1.5, label=method)
            else:
                ax.plot(episodes, data, color=style['color'],
                        linewidth=1.5, label=method)

        ax.set_xlabel('Episode')
        ax.set_ylabel(ylabel)
        ax.legend(loc='best', borderpad=0.3, handlelength=1.5,
                  handletextpad=0.4)
        ax.grid(True, alpha=0.3, linewidth=0.4)

        fig.tight_layout(pad=0.3)
        path = os.path.join(save_dir, f'scalability_{scale_tag}_{key}.png')
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Saved: {path}")
        plt.close(fig)
        saved.append(path)

    return saved


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Plot scalability analysis results (IEEE style)')
    parser.add_argument('--original-dir', type=str, default=None,
                        help='Path to original scale experiment directory')
    parser.add_argument('--scalability-dir', type=str, default=None,
                        help='Path to scalability experiment directory')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for plots')

    args = parser.parse_args()

    # Apply IEEE style
    setup_ieee_style()

    os.makedirs(args.output_dir, exist_ok=True)

    method_dirs = {
        'VFL-SAC': 'vfl_new',
        'CTDE-SAC': 'ctde',
        'CTDE-TD3': 'ctde_td3',
        'CTDE-DDPG': 'ctde_ddpg',
        'CTDE-PPO': 'ctde_ppo',
        'Ind-SAC': 'independent'
    }

    original_results = {}
    scalability_results = {}

    if args.original_dir and os.path.exists(args.original_dir):
        print(f"Loading original experiment: {args.original_dir}")
        original_results = load_results(args.original_dir, method_dirs)

    if args.scalability_dir and os.path.exists(args.scalability_dir):
        print(f"Loading scalability experiment: {args.scalability_dir}")
        scalability_results = load_results(args.scalability_dir, method_dirs)

    if not original_results and not scalability_results:
        print("No results found! Please specify valid experiment directories.")
        print("Example:")
        print("  python plot_scalability.py "
              "--original-dir experiments/comparison_final "
              "--scalability-dir experiments/scalability/scalability_final")
        return

    print(f"\nGenerating IEEE-style scalability plots...")

    # Cross-scale comparison (need both)
    if original_results and scalability_results:
        plot_training_curves_per_method(
            original_results, scalability_results, args.output_dir)
        plot_final_bar_comparison(
            original_results, scalability_results, args.output_dir)
        plot_performance_ratio(
            original_results, scalability_results, args.output_dir)

    # Individual scale plots
    if original_results:
        plot_single_scale_metrics(
            original_results, args.output_dir, 'original')

    if scalability_results:
        plot_single_scale_metrics(
            scalability_results, args.output_dir, 'large')

    print(f"\nAll plots saved to: {args.output_dir}/")
    print("Figures are IEEE double-column journal compliant.")


if __name__ == '__main__':
    main()
