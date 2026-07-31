"""
Plot comparison results for FL-SAC experiments.

Creates IEEE double-column journal compliant comparison plots for
VFL-SAC, CTDE-SAC, and Independent-SAC.

IEEE figure requirements:
- Single column width: 3.5 inches (88mm)
- Double column width: 7.16 inches (181mm)
- Font: Times New Roman (serif)
- Font size: 8-10pt for labels, 7-8pt for tick labels
- DPI: 300+ for publication quality
- No titles (captions added in LaTeX)
"""

import argparse
import os
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ============================================================
# IEEE double-column journal figure style configuration
# ============================================================
def setup_ieee_style():
    """Configure matplotlib for IEEE double-column journal figures."""
    plt.rcParams.update({
        # Font settings - Times New Roman (serif family)
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',  # STIX fonts match Times New Roman for math

        # Font sizes (IEEE recommended)
        'font.size': 8,               # Default font size
        'axes.labelsize': 9,          # Axis labels (x, y)
        'axes.titlesize': 9,          # Subplot titles (we won't use titles)
        'xtick.labelsize': 8,         # X-axis tick labels
        'ytick.labelsize': 8,         # Y-axis tick labels
        'legend.fontsize': 7,         # Legend text
        'legend.title_fontsize': 8,   # Legend title

        # Line settings
        'lines.linewidth': 1.0,
        'lines.markersize': 4,

        # Axes settings
        'axes.linewidth': 0.6,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.4,

        # Tick settings
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4,
        'ytick.minor.width': 0.4,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.direction': 'in',
        'ytick.direction': 'in',

        # Figure settings
        'figure.dpi': 150,          # Screen display DPI
        'savefig.dpi': 300,         # Publication quality
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,

        # Legend
        'legend.framealpha': 0,
        'legend.edgecolor': '0.8',
        'legend.fancybox': False,
        'legend.frameon': True,
    })


# IEEE figure size constants (inches)
IEEE_SINGLE_COL_WIDTH = 3.5    # Single column: 88mm = 3.5 inches
IEEE_DOUBLE_COL_WIDTH = 7.16   # Double column: 181mm = 7.16 inches
IEEE_FIG_HEIGHT_SINGLE = 2.3   # Good aspect ratio for single column
IEEE_FIG_HEIGHT_DOUBLE = 2.8   # Good aspect ratio for double column


def load_history(exp_dir: str) -> dict:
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


# Color and style definitions for methods (IEEE-friendly colors)
METHOD_STYLES = {
    'VFL-SAC': {
        'color': '#7E2F8E',       # Purple
        'linestyle': '-',
    },
    'CTDE-SAC': {
        'color': '#77AC30',       # Green
        'linestyle': '-',
    },
    'CTDE-TD3': {
        'color': '#0072BD',       # Blue
        'linestyle': '--',
    },
    'CTDE-DDPG': {
        'color': '#EDB120',       # Gold/Yellow
        'linestyle': '-.',
    },
    'CTDE-PPO': {
        'color': '#4DBEEE',       # Cyan
        'linestyle': ':',
    },
    'Ind-SAC': {
        'color': '#D95319',       # Red/Orange
        'linestyle': '-',
    },
}


def _plot_single_metric(results, metric_key, ylabel, save_path,
                         window=20, figsize=None, getter=None):
    """
    Plot a single metric as an independent IEEE-compliant figure.

    Parameters
    ----------
    results : dict
        {method_name: history_list}
    metric_key : str
        Key in history dict, e.g. 'episode_return'
    ylabel : str
        Y-axis label
    save_path : str
        Full path to save the figure
    window : int
        Smoothing window size
    figsize : tuple
        (width, height) in inches
    getter : callable, optional
        Custom function to extract data: getter(episode_dict) -> value
    """
    if figsize is None:
        figsize = (IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE)

    fig, ax = plt.subplots(figsize=figsize)

    for method, history in results.items():
        if history is None:
            continue

        style = METHOD_STYLES.get(method, {'color': 'gray', 'linestyle': '-'})

        if getter is not None:
            data = [getter(ep) for ep in history]
        else:
            if metric_key not in history[0]:
                continue
            data = [ep.get(metric_key, 0) for ep in history]

        episodes = range(1, len(data) + 1)

        # Raw data with transparency
        ax.plot(episodes, data, color=style['color'], alpha=0.15, linewidth=0.5)

        # Smoothed curve
        if len(data) > window:
            smooth = smooth_curve(data, window)
            ax.plot(range(window, len(data) + 1), smooth,
                    color=style['color'],
                    linestyle=style['linestyle'],
                    linewidth=1.5,
                    label=method)
        else:
            ax.plot(episodes, data,
                    color=style['color'],
                    linestyle=style['linestyle'],
                    linewidth=1.5,
                    label=method)

    ax.set_xlabel('Episode')
    ax.set_ylabel(ylabel)
    # No title - IEEE captions are added in LaTeX

    ax.legend(loc='best', borderpad=0.3, handlelength=1.5,
              handletextpad=0.4, columnspacing=0.8)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)

    return save_path


def plot_comparison_curves_separate(results: dict, save_dir: str, exp_name: str):
    """
    Generate separate IEEE-compliant figures for each comparison metric.

    Each figure is saved as an individual file suitable for direct inclusion
    in an IEEE double-column journal paper.
    """
    saved_paths = []

    # 1. Episode Return (Social Welfare)
    path = _plot_single_metric(
        results,
        metric_key='episode_return',
        ylabel='Episode Return ($)',
        save_path=os.path.join(save_dir, f'{exp_name}_episode_return.png'),
        getter=lambda ep: ep['episode_return'],
    )
    saved_paths.append(path)

    # 2. Average Reward per Step
    path = _plot_single_metric(
        results,
        metric_key='avg_reward',
        ylabel='Avg. Reward per Step ($)',
        save_path=os.path.join(save_dir, f'{exp_name}_avg_reward.png'),
        getter=lambda ep: ep['avg_reward'],
    )
    saved_paths.append(path)

    # 3. Charging Revenue
    path = _plot_single_metric(
        results,
        metric_key='total_charging_revenue',
        ylabel='Charging Revenue ($)',
        save_path=os.path.join(save_dir, f'{exp_name}_charging_revenue.png'),
    )
    saved_paths.append(path)

    # 4. Congestion Cost
    path = _plot_single_metric(
        results,
        metric_key='total_congestion_cost',
        ylabel='Congestion Cost ($)',
        save_path=os.path.join(save_dir, f'{exp_name}_congestion_cost.png'),
    )
    saved_paths.append(path)

    return saved_paths


def plot_final_comparison(results: dict, save_dir: str, exp_name: str):
    """Plot bar chart comparing final performance (IEEE style, no title)."""

    methods = []
    final_returns = []
    std_returns = []

    for method, history in results.items():
        if history is None:
            continue

        returns = [ep['episode_return'] for ep in history]
        final_n = max(10, len(returns) // 10)

        methods.append(method)
        final_returns.append(np.mean(returns[-final_n:]))
        std_returns.append(np.std(returns[-final_n:]))

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    colors = [METHOD_STYLES.get(m, {}).get('color', 'gray') for m in methods]
    x = np.arange(len(methods))
    bar_width = 0.55

    bars = ax.bar(x, final_returns, yerr=std_returns, color=colors,
                  width=bar_width, capsize=3, alpha=0.85,
                  edgecolor='black', linewidth=0.4,
                  error_kw={'linewidth': 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=0)
    ax.set_ylabel('Final Episode Return ($)')
    # No title
    ax.grid(True, alpha=0.3, axis='y', linewidth=0.4)

    # Value labels on bars
    for bar, val in zip(bars, final_returns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f'{val:.0f}', ha='center', va='bottom', fontsize=7,
                fontweight='bold')

    fig.tight_layout(pad=0.3)

    save_path = os.path.join(save_dir, f'{exp_name}_final_comparison.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)

    return save_path


def plot_reward_breakdown(results: dict, save_dir: str, exp_name: str):
    """Plot breakdown of reward components as separate figures (IEEE style)."""
    saved_paths = []

    for method, history in results.items():
        if history is None:
            continue

        final_n = max(10, len(history) // 10)

        components = {
            'Charging\nRevenue': np.mean([h.get('total_charging_revenue', 0) for h in history[-final_n:]]),
            'Local Gen\nCost': -np.mean([h.get('total_local_gen_cost', 0) for h in history[-final_n:]]),
            'Grid Purchase\nCost': -np.mean([h.get('total_grid_purchase_cost', 0) for h in history[-final_n:]]),
            'Congestion\nCost': -np.mean([h.get('total_congestion_cost', 0) for h in history[-final_n:]]),
            'Carbon\nCost': -np.mean([h.get('total_carbon_cost', 0) for h in history[-final_n:]])
        }

        names = list(components.keys())
        values = list(components.values())
        colors_bar = ['#77AC30' if v > 0 else '#D95319' for v in values]

        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

        ax.barh(names, values, color=colors_bar, alpha=0.85,
                edgecolor='black', linewidth=0.4, height=0.6)
        ax.axvline(x=0, color='black', linewidth=0.6)
        ax.set_xlabel('Value ($)')
        # No title
        ax.grid(True, alpha=0.3, axis='x', linewidth=0.4)

        fig.tight_layout(pad=0.3)

        # Sanitize method name for filename
        safe_method = method.replace(' ', '_').replace('-', '_')
        save_path = os.path.join(save_dir, f'{exp_name}_breakdown_{safe_method}.png')
        fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        print(f"Saved: {save_path}")
        plt.close(fig)

        saved_paths.append(save_path)

    return saved_paths


# ============================================================
# Legacy combined plot (kept for backward compatibility)
# ============================================================
def plot_comparison_curves(results: dict, save_dir: str, exp_name: str):
    """Plot comparison of training curves (delegates to separate plots)."""
    return plot_comparison_curves_separate(results, save_dir, exp_name)


def main():
    parser = argparse.ArgumentParser(description='Plot comparison results (IEEE style)')
    parser.add_argument('--exp-dir', type=str, required=True,
                        help='Path to comparison experiment directory')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for plots')
    parser.add_argument('--format', type=str, default='png',
                        choices=['png', 'pdf', 'eps', 'svg'],
                        help='Output figure format (default: png)')

    args = parser.parse_args()

    # Apply IEEE style
    setup_ieee_style()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get experiment name
    exp_name = os.path.basename(args.exp_dir)

    # Load results
    results = {}

    method_dirs = {
        'VFL-SAC': 'vfl_new',
        'CTDE-SAC': 'ctde',
        'CTDE-TD3': 'ctde_td3',
        'CTDE-DDPG': 'ctde_ddpg',
        'CTDE-PPO': 'ctde_ppo',
        'Ind-SAC': 'independent'
    }

    for method_name, method_dir in method_dirs.items():
        full_path = os.path.join(args.exp_dir, method_dir)
        if os.path.exists(full_path):
            history = load_history(full_path)
            if history:
                results[method_name] = history
                print(f"Loaded {method_name}: {len(history)} episodes")

    if not results:
        print("No results found!")
        return

    # Generate separate IEEE-compliant plots
    print(f"\nGenerating IEEE-style comparison plots...")
    plot_comparison_curves_separate(results, args.output_dir, exp_name)
    plot_final_comparison(results, args.output_dir, exp_name)
    plot_reward_breakdown(results, args.output_dir, exp_name)

    print(f"\nAll plots saved to: {args.output_dir}/")
    print(f"Figure format: {args.format}, DPI: 300")
    print(f"Figures are IEEE double-column journal compliant (no titles, proper font sizes).")


if __name__ == '__main__':
    main()
