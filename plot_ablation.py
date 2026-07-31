"""
Visualization for VFL-SAC Ablation Study (IEEE style).

Generates separate IEEE-compliant figures:
1. Training curves comparison (all ablations)
2. Privacy budget (epsilon) level comparison
3. EMA ablation comparison
4. Privacy-utility tradeoff curve (epsilon vs return)
5. Summary bar chart
"""

import os
import json
import math
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from typing import Dict, List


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
        'legend.framealpha': 0.8,
        'legend.edgecolor': '0.8',
        'legend.fancybox': False,
        'legend.frameon': True,
    })


IEEE_SINGLE_COL_WIDTH = 3.5
IEEE_FIG_HEIGHT_SINGLE = 2.6

# ============================================================
# Privacy budget (epsilon) conversion
# ============================================================
# Gaussian Mechanism: epsilon = delta_f * sqrt(2 * ln(1.25 / delta)) / sigma_actual
# where sigma_actual = dp_noise_std * q_scale
# delta_f (sensitivity) ~ q_scale (Q-value range)
# Default: q_scale = 10.0, delta = 1e-5

Q_SCALE = 10.0       # Expected scale of Q-values
DELTA = 1e-5          # DP failure probability
SENSITIVITY = Q_SCALE  # Q-value sensitivity ~ q_scale


def sigma_to_epsilon(sigma: float, sensitivity: float = SENSITIVITY,
                     delta: float = DELTA, q_scale: float = Q_SCALE) -> float:
    """
    Convert noise standard deviation to privacy budget epsilon.
    
    Gaussian Mechanism: epsilon = sensitivity * sqrt(2 * ln(1.25 / delta)) / sigma_actual
    where sigma_actual = sigma * q_scale
    
    Args:
        sigma: dp_noise_std parameter (relative to q_scale)
        sensitivity: L2 sensitivity of Q-value function
        delta: DP failure probability
        q_scale: Q-value scale factor
    
    Returns:
        Privacy budget epsilon (lower = stronger privacy)
    """
    if sigma <= 0:
        return float('inf')  # No noise = no privacy
    
    sigma_actual = sigma * q_scale
    epsilon = sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / sigma_actual
    return epsilon

# Color scheme for ablation configurations
ABLATION_COLORS = {
    'baseline': '#2E86AB',
    'no_ema': '#E94F37',
    'sigma_0.0': '#1A535C',
    'sigma_0.05': '#8AC926',
    'sigma_0.15': '#3CB371',
    'sigma_0.2': '#FF9F1C',
    'sigma_0.25': '#E07B39',
    'sigma_0.5': '#C77DFF',
    'sigma_1.5': '#6A4C93',
    'sigma_2.0': '#D95319',
    'sigma_2.5': '#A0522D',
    'sigma_3.0': '#1A535C',
    'with_noise_decay': '#D95319',
    'fixed_price': '#77AC30',
}


def load_ablation_data(exp_dir: str) -> Dict[str, dict]:
    """Load all ablation experiment data"""
    data = {}

    for name in os.listdir(exp_dir):
        subdir = os.path.join(exp_dir, name)
        if not os.path.isdir(subdir):
            continue

        history_path = os.path.join(subdir, 'training_history.json')
        summary_path = os.path.join(subdir, 'summary.json')

        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)

            summary = {}
            if os.path.exists(summary_path):
                with open(summary_path, 'r') as f:
                    summary = json.load(f)

            data[name] = {
                'history': history,
                'summary': summary
            }
            print(f"Loaded: {name} ({len(history)} episodes)")

    return data


def smooth_curve(values: List[float], window: int = 20) -> np.ndarray:
    """Apply moving average smoothing"""
    values = np.array(values)
    if len(values) < window:
        return values
    smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
    pad_len = len(values) - len(smoothed)
    smoothed = np.concatenate([values[:pad_len], smoothed])
    return smoothed


# ============================================================
# Individual IEEE-compliant plots
# ============================================================

def plot_all_training_curves(data: Dict[str, dict], save_path: str):
    """Plot all ablation training curves in one figure."""
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    for name, exp_data in sorted(data.items()):
        history = exp_data['history']
        returns = [ep['episode_return'] for ep in history]
        smoothed = smooth_curve(returns, window=30)

        color = ABLATION_COLORS.get(name, 'gray')
        ax.plot(smoothed, label=name, color=color, alpha=0.85, linewidth=1.2)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Return ($)')
    ax.legend(loc='best', borderpad=0.3, handlelength=1.5,
              handletextpad=0.4, fontsize=6)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_sigma_comparison(data: Dict[str, dict], save_path: str):
    """Plot training curves for different privacy budget (epsilon) levels."""
    # (name, sigma_value) - will compute epsilon for label
    sigma_configs = [
        ('sigma_0.0', 0.0),
        ('sigma_0.05', 0.05),
        ('baseline', 0.1),
        ('sigma_0.15', 0.15),
        ('sigma_0.2', 0.2),
        ('sigma_0.25', 0.25),
        ('sigma_0.5', 0.5),
        ('sigma_1.5', 1.5),
        ('sigma_2.0', 2.0),
        ('sigma_2.5', 2.5),
        ('sigma_3.0', 3.0),
    ]

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    for name, sigma in sigma_configs:
        if name in data:
            history = data[name]['history']
            returns = [ep['episode_return'] for ep in history]
            smoothed = smooth_curve(returns, window=30)
            color = ABLATION_COLORS.get(name, 'gray')
            
            # Generate label with epsilon
            if sigma <= 0:
                label = r'No noise ($\varepsilon=\infty$)'
            else:
                eps = sigma_to_epsilon(sigma)
                label = rf'$\varepsilon={eps:.1f}$'
            
            ax.plot(smoothed, label=label, color=color, alpha=0.85, linewidth=1.2)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Return ($)')
    ax.legend(loc='best', borderpad=0.3, handlelength=1.5,
              handletextpad=0.4, fontsize=6)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_ema_ablation(data: Dict[str, dict], save_path: str):
    """Plot EMA vs no-EMA comparison with variance bands."""
    if 'baseline' not in data or 'no_ema' not in data:
        print("Skipping EMA ablation: missing baseline or no_ema data")
        return

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    pairs = [
        ('baseline', 'With EMA', ABLATION_COLORS['baseline']),
        ('no_ema', 'Without EMA', ABLATION_COLORS['no_ema']),
    ]

    window = 50
    for name, label, color in pairs:
        history = data[name]['history']
        returns = [ep['episode_return'] for ep in history]
        smoothed = smooth_curve(returns, 30)

        # Rolling std
        rolling_std = []
        for i in range(len(returns)):
            start_idx = max(0, i - window)
            rolling_std.append(np.std(returns[start_idx:i+1]))
        rolling_std = smooth_curve(rolling_std, 30)

        ax.plot(smoothed, label=label, color=color, linewidth=1.5)
        ax.fill_between(range(len(smoothed)),
                        smoothed - rolling_std,
                        smoothed + rolling_std,
                        alpha=0.15, color=color)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Return ($)')
    ax.legend(loc='best', borderpad=0.3, handlelength=1.5)
    ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_privacy_tradeoff(data: Dict[str, dict], save_path: str):
    """Plot privacy-utility tradeoff curve with epsilon on x-axis."""
    sigma_mapping = {
        'sigma_0.0': 0.0,
        'sigma_0.05': 0.05,
        'baseline': 0.1,
        'sigma_0.15': 0.15,
        'sigma_0.2': 0.2,
        'sigma_0.25': 0.25,
        'sigma_0.5': 0.5,
        'sigma_1.5': 1.5,
        'sigma_2.0': 2.0,
        'sigma_2.5': 2.5,
        'sigma_3.0': 3.0,
    }

    epsilon_values, returns, stds, sigma_labels = [], [], [], []

    # Sort by sigma (ascending), which means epsilon descending
    for name, sigma in sorted(sigma_mapping.items(), key=lambda x: x[1]):
        if name in data and sigma > 0:  # Skip sigma=0 (epsilon=inf)
            summary = data[name].get('summary', {})
            if 'final_avg_return' in summary:
                eps = sigma_to_epsilon(sigma)
                epsilon_values.append(eps)
                returns.append(summary['final_avg_return'])
                stds.append(summary.get('final_std_return', 0))
                sigma_labels.append(sigma)

    # Also handle sigma=0 separately (no privacy)
    has_no_noise = 'sigma_0.0' in data and 'final_avg_return' in data['sigma_0.0'].get('summary', {})

    if not epsilon_values:
        print("Skipping privacy tradeoff: no sigma data")
        return

    # Sort by epsilon (ascending = stronger privacy first)
    sorted_idx = np.argsort(epsilon_values)
    epsilon_values = [epsilon_values[i] for i in sorted_idx]
    returns = [returns[i] for i in sorted_idx]
    stds = [stds[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    ax.errorbar(epsilon_values, returns, yerr=stds,
                fmt='s-', color='#2E86AB', capsize=4, capthick=1.2,
                markersize=5, linewidth=1.5)
    ax.fill_between(epsilon_values,
                    [r - s for r, s in zip(returns, stds)],
                    [r + s for r, s in zip(returns, stds)],
                    alpha=0.15, color='#2E86AB')

    # Add no-noise reference line if available
    if has_no_noise:
        no_noise_return = data['sigma_0.0']['summary']['final_avg_return']
        ax.axhline(y=no_noise_return, color='#E94F37', linestyle='--',
                   linewidth=1.0, alpha=0.7, label=r'No noise ($\varepsilon=\infty$)')
        ax.legend(loc='best', borderpad=0.3, handlelength=1.5, fontsize=7)

    ax.set_xlabel(r'Privacy Budget $\varepsilon$')
    ax.set_ylabel('Final Episode Return ($)')
    ax.grid(True, alpha=0.3, linewidth=0.4)
    
    # Add arrow annotation: left = stronger privacy, right = weaker privacy
    ax.annotate('', xy=(min(epsilon_values) * 0.95, ax.get_ylim()[0]),
                xytext=(max(epsilon_values) * 1.02, ax.get_ylim()[0]),
                arrowprops=dict(arrowstyle='<-', color='gray', lw=0.8))

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


def plot_summary_bar(data: Dict[str, dict], save_path: str):
    """Plot summary bar chart of final performance with epsilon labels."""
    # sigma_mapping: (name, sigma_value)
    sigma_order = [
        ('sigma_0.0', 0.0),
        ('sigma_0.05', 0.05),
        ('baseline', 0.1),
        ('sigma_0.15', 0.15),
        ('sigma_0.2', 0.2),
        ('sigma_0.25', 0.25),
        ('sigma_0.5', 0.5),
        ('sigma_1.5', 1.5),
        ('sigma_2.0', 2.0),
        ('sigma_2.5', 2.5),
        ('sigma_3.0', 3.0),
    ]

    names, final_returns, std_returns = [], [], []

    for name, sigma in sigma_order:
        if name in data:
            summary = data[name].get('summary', {})
            if 'final_avg_return' in summary:
                if sigma <= 0:
                    display = r'$\varepsilon=\infty$'
                else:
                    eps = sigma_to_epsilon(sigma)
                    display = rf'$\varepsilon={eps:.1f}$'
                names.append(display)
                final_returns.append(summary['final_avg_return'])
                std_returns.append(summary.get('final_std_return', 0))

    # Also add non-sigma ablations (no_ema, with_noise_decay, etc.)
    extra_order = ['no_ema', 'with_noise_decay']
    extra_display = {'no_ema': 'No EMA', 'with_noise_decay': 'Noise Decay'}
    for name in extra_order:
        if name in data:
            summary = data[name].get('summary', {})
            if 'final_avg_return' in summary:
                names.append(extra_display.get(name, name))
                final_returns.append(summary['final_avg_return'])
                std_returns.append(summary.get('final_std_return', 0))

    if not names:
        print("Skipping summary bar: no data")
        return

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_WIDTH, IEEE_FIG_HEIGHT_SINGLE))

    x = np.arange(len(names))
    # Generate colors based on count
    base_colors = ['#1A535C', '#8AC926', '#2E86AB', '#3CB371',
                   '#FF9F1C', '#E07B39', '#C77DFF', '#6A4C93',
                   '#D95319', '#A0522D', '#E94F37', '#77AC30']
    colors = base_colors[:len(names)]

    bars = ax.bar(x, final_returns, yerr=std_returns, capsize=3,
                  color=colors, alpha=0.85,
                  edgecolor='black', linewidth=0.4,
                  error_kw={'linewidth': 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=6)
    ax.set_ylabel('Final Episode Return ($)')
    ax.grid(True, alpha=0.3, axis='y', linewidth=0.4)

    for bar, val in zip(bars, final_returns):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=5.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {save_path}")
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='Plot VFL-SAC Ablation Results (IEEE style)')
    parser.add_argument('--exp-dir', type=str, required=True,
                        help='Path to ablation experiment directory')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for plots')

    args = parser.parse_args()

    setup_ieee_style()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading ablation data from: {args.exp_dir}")
    data = load_ablation_data(args.exp_dir)

    if not data:
        print("No ablation data found!")
        return

    exp_name = os.path.basename(args.exp_dir.rstrip('/\\'))
    prefix = os.path.join(args.output_dir, exp_name)

    print(f"\nGenerating IEEE-style ablation plots...")

    plot_all_training_curves(data, f'{prefix}_all_curves.png')
    plot_sigma_comparison(data, f'{prefix}_sigma_comparison.png')
    plot_ema_ablation(data, f'{prefix}_ema_ablation.png')
    plot_privacy_tradeoff(data, f'{prefix}_privacy_tradeoff.png')
    plot_summary_bar(data, f'{prefix}_summary_bar.png')

    print(f"\nAll plots saved to: {args.output_dir}/")
    print("Figures are IEEE double-column journal compliant.")


if __name__ == '__main__':
    main()
