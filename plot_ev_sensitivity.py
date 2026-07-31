"""
Visualization for EV Penetration Rate Sensitivity Analysis (IEEE style).

Generates:
1. Training curves for all penetration rates
2. Key metrics vs penetration rate (bar/line charts):
   - Social welfare (total return)
   - EV charging revenue
   - Congestion cost
   - Carbon emission
   - Grid purchase cost
   - Voltage quality (min voltage)
3. Multi-metric radar/spider chart (optional)
4. Stacked cost decomposition chart
"""

import os
import json
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from typing import Dict, List, Optional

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


IEEE_SINGLE_COL = 3.5   # inches
IEEE_DOUBLE_COL = 7.16   # inches
IEEE_HEIGHT = 2.6         # inches

# Colour palette (colour-blind friendly)
COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
]
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']

BASELINE_RATE = 0.187  # highlight in plots


# ============================================================
# Data loading helpers
# ============================================================
def load_sensitivity_results(exp_dir: str) -> dict:
    """Load sensitivity_results.json from experiment directory."""
    path = os.path.join(exp_dir, 'sensitivity_results.json')
    with open(path, 'r') as f:
        return json.load(f)


def load_training_histories(exp_dir: str) -> Dict[str, list]:
    """Load per-rate training histories."""
    histories = {}
    for entry in os.listdir(exp_dir):
        entry_path = os.path.join(exp_dir, entry)
        if os.path.isdir(entry_path) and entry.startswith('ev_'):
            hist_path = os.path.join(entry_path, 'training_history.json')
            if os.path.exists(hist_path):
                with open(hist_path, 'r') as f:
                    histories[entry] = json.load(f)
    return histories


def smooth(data: list, window: int = 20) -> np.ndarray:
    """Simple moving average smoothing."""
    arr = np.array(data, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='valid')


def rate_from_label(label: str) -> float:
    """Extract rate from 'ev_0.187' style label."""
    return float(label.replace('ev_', ''))


# ============================================================
# Plot 1: Training curves
# ============================================================
def plot_training_curves(histories: Dict[str, list], output_dir: str):
    """Training return curves for all penetration rates."""
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL, IEEE_HEIGHT + 0.5))

    sorted_labels = sorted(histories.keys(), key=rate_from_label)

    for i, label in enumerate(sorted_labels):
        history = histories[label]
        returns = [ep.get('episode_return', 0) for ep in history]
        smoothed = smooth(returns, window=30)
        rate = rate_from_label(label)
        lw = 1.5 if abs(rate - BASELINE_RATE) < 0.01 else 0.9
        ls = '-' if abs(rate - BASELINE_RATE) < 0.01 else '-'
        ax.plot(
            range(len(smoothed)), smoothed,
            color=COLORS[i % len(COLORS)],
            linewidth=lw, linestyle=ls,
            label=f'{rate:.1%}',
        )

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Return (Social Welfare)')
    ax.set_title('Training Curves under Different EV Penetration Rates')
    ax.legend(title='EV Rate', ncol=2, loc='lower right')

    plt.tight_layout()
    path = os.path.join(output_dir, 'ev_sensitivity_training_curves.png')
    fig.savefig(path)
    path_pdf = path.replace('.png', '.pdf')
    fig.savefig(path_pdf)
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Plot 2: Metrics vs penetration rate (line + error bar)
# ============================================================
def plot_metrics_vs_rate(results: dict, output_dir: str):
    """Key metrics as a function of EV penetration rate."""

    # Extract data sorted by rate
    sorted_keys = sorted(results.keys(), key=float)
    rates = []
    metrics = {
        'Social Welfare': {'vals': [], 'stds': [], 'key': 'avg_return', 'std_key': 'std_return'},
        'EV Charging Revenue': {'vals': [], 'stds': [], 'key': 'avg_ev_charging_revenue', 'std_key': 'std_ev_charging_revenue'},
        'Congestion Cost': {'vals': [], 'stds': [], 'key': 'avg_congestion_cost', 'std_key': 'std_congestion_cost'},
        'Carbon Emission': {'vals': [], 'stds': [], 'key': 'avg_carbon_emission', 'std_key': 'std_carbon_emission'},
        'Grid Purchase Cost': {'vals': [], 'stds': [], 'key': 'avg_grid_purchase_cost', 'std_key': 'std_grid_purchase_cost'},
        'Min Voltage (p.u.)': {'vals': [], 'stds': [], 'key': 'avg_min_voltage', 'std_key': 'std_min_voltage'},
    }

    for key in sorted_keys:
        r = results[key]
        if 'error' in r:
            continue
        rates.append(float(key))
        ev = r.get('evaluation', {})
        for m_name, m_info in metrics.items():
            m_info['vals'].append(ev.get(m_info['key'], 0))
            m_info['stds'].append(ev.get(m_info['std_key'], 0))

    rates = np.array(rates)

    # 2×3 subplot grid
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_DOUBLE_COL, IEEE_HEIGHT * 2 + 0.8))
    axes = axes.flatten()

    for idx, (m_name, m_info) in enumerate(metrics.items()):
        ax = axes[idx]
        vals = np.array(m_info['vals'])
        stds = np.array(m_info['stds'])

        ax.errorbar(rates * 100, vals, yerr=stds,
                     fmt='-o', color=COLORS[idx], markersize=5,
                     capsize=3, linewidth=1.2, elinewidth=0.8)

        # Highlight baseline
        baseline_idx = np.argmin(np.abs(rates - BASELINE_RATE))
        ax.axvline(x=BASELINE_RATE * 100, color='gray', linestyle='--',
                    linewidth=0.6, alpha=0.6)

        ax.set_xlabel('EV Penetration Rate (%)')
        ax.set_ylabel(m_name)
        ax.set_title(m_name)
        ax.set_xticks(rates * 100)
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ev_sensitivity_metrics.png')
    fig.savefig(path)
    fig.savefig(path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Plot 3: Cost decomposition stacked bar chart
# ============================================================
def plot_cost_decomposition(results: dict, output_dir: str):
    """Stacked bar chart showing cost/revenue composition per rate."""

    sorted_keys = sorted(results.keys(), key=float)
    rates = []
    ev_rev, hh_rev = [], []
    gen_cost, grid_cost, cong_cost, carbon_cost, volt_cost = [], [], [], [], []

    for key in sorted_keys:
        r = results[key]
        if 'error' in r:
            continue
        rates.append(float(key))
        ev = r.get('evaluation', {})
        ev_rev.append(ev.get('avg_ev_charging_revenue', 0))
        hh_rev.append(ev.get('avg_household_revenue', 0))
        gen_cost.append(ev.get('avg_local_gen_cost', 0))
        grid_cost.append(ev.get('avg_grid_purchase_cost', 0))
        cong_cost.append(ev.get('avg_congestion_cost', 0))
        carbon_cost.append(ev.get('avg_carbon_cost', 0))
        volt_cost.append(ev.get('avg_voltage_violation', 0))

    rates_pct = [f'{r:.0%}' for r in rates]
    x = np.arange(len(rates))
    width = 0.35

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL, IEEE_HEIGHT + 0.3))

    # Revenue bars (positive)
    ev_rev = np.array(ev_rev)
    hh_rev = np.array(hh_rev)
    ax.bar(x - width / 2, ev_rev, width, label='EV Charging Revenue', color=COLORS[0], alpha=0.85)
    ax.bar(x - width / 2, hh_rev, width, bottom=ev_rev, label='Household Revenue', color=COLORS[1], alpha=0.85)

    # Cost bars (negative, shown as positive for visual clarity)
    gen_cost = np.array(gen_cost)
    grid_cost = np.array(grid_cost)
    cong_cost = np.array(cong_cost)
    carbon_cost = np.array(carbon_cost)

    bottom = np.zeros(len(rates))
    ax.bar(x + width / 2, gen_cost, width, label='Generation Cost', color=COLORS[2], alpha=0.85)
    bottom += gen_cost
    ax.bar(x + width / 2, grid_cost, width, bottom=bottom, label='Grid Purchase Cost', color=COLORS[3], alpha=0.85)
    bottom += grid_cost
    ax.bar(x + width / 2, cong_cost, width, bottom=bottom, label='Congestion Cost', color=COLORS[4], alpha=0.85)
    bottom += cong_cost
    ax.bar(x + width / 2, carbon_cost, width, bottom=bottom, label='Carbon Cost', color=COLORS[5], alpha=0.85)

    ax.set_xlabel('EV Penetration Rate')
    ax.set_ylabel('Amount ($/episode)')
    ax.set_title('Revenue and Cost Decomposition')
    ax.set_xticks(x)
    ax.set_xticklabels(rates_pct)
    ax.legend(fontsize=6, ncol=3, loc='upper left')
    ax.axhline(y=0, color='black', linewidth=0.4)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ev_sensitivity_cost_decomposition.png')
    fig.savefig(path)
    fig.savefig(path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Plot 4: Dual-axis — Social Welfare + Congestion
# ============================================================
def plot_welfare_vs_congestion(results: dict, output_dir: str):
    """Social welfare and congestion index on dual y-axes."""

    sorted_keys = sorted(results.keys(), key=float)
    rates, welfare, welfare_std, congestion, congestion_std = [], [], [], [], []

    for key in sorted_keys:
        r = results[key]
        if 'error' in r:
            continue
        rates.append(float(key) * 100)
        ev = r.get('evaluation', {})
        welfare.append(ev.get('avg_return', 0))
        welfare_std.append(ev.get('std_return', 0))
        congestion.append(ev.get('avg_congestion_index', 0))
        congestion_std.append(ev.get('std_congestion_index', 0))

    rates = np.array(rates)
    welfare = np.array(welfare)
    congestion = np.array(congestion)

    fig, ax1 = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_HEIGHT))

    color1 = COLORS[0]
    ax1.errorbar(rates, welfare, yerr=welfare_std,
                 fmt='-o', color=color1, markersize=5,
                 capsize=3, linewidth=1.2, elinewidth=0.8, label='Social Welfare')
    ax1.set_xlabel('EV Penetration Rate (%)')
    ax1.set_ylabel('Social Welfare ($/episode)', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = COLORS[3]
    ax2.errorbar(rates, congestion, yerr=congestion_std,
                 fmt='--s', color=color2, markersize=5,
                 capsize=3, linewidth=1.2, elinewidth=0.8, label='Congestion Index')
    ax2.set_ylabel('Avg Congestion Index', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)

    # Baseline
    ax1.axvline(x=BASELINE_RATE * 100, color='gray', linestyle=':', linewidth=0.6, alpha=0.6)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=7)

    ax1.set_title('Social Welfare vs. Congestion')
    plt.tight_layout()
    path = os.path.join(output_dir, 'ev_sensitivity_welfare_congestion.png')
    fig.savefig(path)
    fig.savefig(path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Plot 5: Carbon emission breakdown (energy vs GV)
# ============================================================
def plot_carbon_breakdown(results: dict, output_dir: str):
    """Stacked bar: energy carbon vs GV carbon by penetration rate."""

    sorted_keys = sorted(results.keys(), key=float)
    rates, energy_c, gv_c = [], [], []

    for key in sorted_keys:
        r = results[key]
        if 'error' in r:
            continue
        rates.append(float(key) * 100)
        ev = r.get('evaluation', {})
        energy_c.append(ev.get('avg_carbon_emission_energy', 0))
        gv_c.append(ev.get('avg_carbon_emission_gv', 0))

    x = np.arange(len(rates))
    width = 0.5
    energy_c = np.array(energy_c)
    gv_c = np.array(gv_c)

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_HEIGHT))
    ax.bar(x, energy_c, width, label='Energy (Grid + DG)', color=COLORS[0], alpha=0.85)
    ax.bar(x, gv_c, width, bottom=energy_c, label='GV Tailpipe', color=COLORS[3], alpha=0.85)

    ax.set_xlabel('EV Penetration Rate (%)')
    ax.set_ylabel('Carbon Emission (ton/episode)')
    ax.set_title('Carbon Emission Breakdown')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{r:.0f}%' for r in rates])
    ax.legend(fontsize=7)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ev_sensitivity_carbon_breakdown.png')
    fig.savefig(path)
    fig.savefig(path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Plot EV Penetration Sensitivity Results')
    parser.add_argument('exp_dir', type=str,
                        help='Path to experiment directory (e.g. experiments/ev_sensitivity_20260215_...)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output dir for plots (default: <exp_dir>/plots)')
    args = parser.parse_args()

    setup_ieee_style()

    exp_dir = args.exp_dir
    output_dir = args.output_dir or os.path.join(exp_dir, 'plots')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading results from: {exp_dir}")
    results = load_sensitivity_results(exp_dir)
    histories = load_training_histories(exp_dir)

    print(f"Found {len(results)} rate results, {len(histories)} training histories")
    print(f"Generating plots ...")

    if histories:
        plot_training_curves(histories, output_dir)

    if results:
        plot_metrics_vs_rate(results, output_dir)
        plot_cost_decomposition(results, output_dir)
        plot_welfare_vs_congestion(results, output_dir)
        plot_carbon_breakdown(results, output_dir)

    print(f"\nAll plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
