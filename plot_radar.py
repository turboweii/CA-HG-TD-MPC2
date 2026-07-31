"""
Generate radar chart comparing VFL-SAC, CTDE-SAC, and Independent-SAC.

Uses 6 quantitative metrics:
1. Social Welfare (normalized)
2. Charging Revenue
3. Convergence Speed
4. Stability (inverse of std)
5. Congestion Control (inverse of cost)
6. Carbon Control (inverse of cost)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import argparse


def load_history(exp_dir: str, method: str) -> list:
    """Load training history for a method"""
    path = os.path.join(exp_dir, method, 'training_history.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def compute_metrics(history: list) -> dict:
    """Compute all metrics from training history"""
    if history is None:
        return None
    
    n_episodes = len(history)
    final_n = max(10, n_episodes // 10)  # Last 10% for final metrics
    first_n = min(50, n_episodes // 10)  # First episodes for comparison
    
    # 1. Social Welfare (final average return)
    returns = [ep['episode_return'] for ep in history]
    social_welfare = np.mean(returns[-final_n:])
    
    # 2. Charging Revenue (final average)
    if 'total_charging_revenue' in history[0]:
        revenues = [ep.get('total_charging_revenue', 0) for ep in history]
        charging_revenue = np.mean(revenues[-final_n:])
    else:
        charging_revenue = 0
    
    # 3. Learning Improvement (relative improvement from start to end)
    # Higher improvement = better learning ability
    initial_perf = np.mean(returns[:first_n]) if first_n > 0 else returns[0]
    final_perf = np.mean(returns[-final_n:])
    
    # Improvement ratio (how much better vs initial)
    if initial_perf > 0:
        learning_improvement = (final_perf - initial_perf) / initial_perf
    else:
        learning_improvement = final_perf / 1000  # Fallback
    
    # 4. Stability (inverse of coefficient of variation)
    std_return = np.std(returns[-final_n:])
    mean_return = np.mean(returns[-final_n:])
    if mean_return > 0:
        cv = std_return / mean_return  # Coefficient of variation
        stability = 1.0 / (cv + 0.01)  # Higher stability = lower CV
    else:
        stability = 0
    
    # 5. Congestion Efficiency (social welfare per unit congestion cost)
    # Higher = better balance between welfare and congestion
    if 'total_congestion_cost' in history[0]:
        congestion_costs = [ep.get('total_congestion_cost', 0) for ep in history]
        avg_congestion = np.mean(congestion_costs[-final_n:])
        if avg_congestion > 0:
            congestion_efficiency = social_welfare / avg_congestion
        else:
            congestion_efficiency = social_welfare
    else:
        congestion_efficiency = social_welfare
    
    # 6. Carbon Efficiency (social welfare per unit carbon cost)
    # Higher = better balance between welfare and emissions
    if 'total_carbon_cost' in history[0]:
        carbon_costs = [ep.get('total_carbon_cost', 0) for ep in history]
        avg_carbon = np.mean(carbon_costs[-final_n:])
        if avg_carbon > 0:
            carbon_efficiency = social_welfare / avg_carbon
        else:
            carbon_efficiency = social_welfare
    else:
        carbon_efficiency = social_welfare
    
    return {
        'social_welfare': social_welfare,
        'charging_revenue': charging_revenue,
        'learning_improvement': learning_improvement,
        'stability': stability,
        'congestion_efficiency': congestion_efficiency,
        'carbon_efficiency': carbon_efficiency
    }


def normalize_metrics(all_metrics: dict, min_floor: float = 0.15) -> dict:
    """
    Normalize all metrics to 0-1 range across methods.
    
    Args:
        all_metrics: Raw metrics for each method
        min_floor: Minimum value floor to ensure visibility (default 0.15)
    """
    metric_names = list(list(all_metrics.values())[0].keys())
    normalized = {method: {} for method in all_metrics}
    
    for metric in metric_names:
        values = [all_metrics[m][metric] for m in all_metrics]
        min_val = min(values)
        max_val = max(values)
        
        for method in all_metrics:
            if max_val - min_val > 1e-10:
                # Normalize to min_floor ~ 1.0 range for better visualization
                raw_norm = (all_metrics[method][metric] - min_val) / (max_val - min_val)
                normalized[method][metric] = min_floor + raw_norm * (1.0 - min_floor)
            else:
                normalized[method][metric] = 1.0  # All same, give full score
    
    return normalized


def plot_radar(normalized_metrics: dict, save_path: str, title: str = "Method Comparison"):
    """Create radar chart"""
    
    # Metric labels (display names)
    labels = [
        'Social Welfare',
        'Charging Revenue', 
        'Learning Ability',
        'Stability',
        'Congestion Efficiency',
        'Carbon Efficiency'
    ]
    
    metric_keys = [
        'social_welfare',
        'charging_revenue',
        'learning_improvement', 
        'stability',
        'congestion_efficiency',
        'carbon_efficiency'
    ]
    
    num_vars = len(labels)
    
    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Complete the loop
    
    # Colors for each method
    colors = {
        'VFL-SAC': '#2E86AB',      # Blue
        'CTDE-SAC': '#28A745',     # Green  
        'Independent-SAC': '#DC3545'  # Red
    }
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # Plot each method
    for method, metrics in normalized_metrics.items():
        values = [metrics[k] for k in metric_keys]
        values += values[:1]  # Complete the loop
        
        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=colors.get(method, 'gray'))
        ax.fill(angles, values, alpha=0.25, color=colors.get(method, 'gray'))
    
    # Set the labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=12, fontweight='bold')
    
    # Set y-axis
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=9, color='gray')
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    
    # Title
    plt.title(title, size=16, fontweight='bold', y=1.08)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved radar chart to: {save_path}")
    plt.close()


def print_metrics_table(all_metrics: dict, normalized: dict):
    """Print metrics table"""
    print("\n" + "="*80)
    print("Raw Metrics")
    print("="*80)
    
    headers = ['Metric', 'VFL-SAC', 'CTDE-SAC', 'Independent-SAC']
    print(f"{headers[0]:<25} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15}")
    print("-"*70)
    
    for metric in all_metrics['VFL-SAC'].keys():
        row = f"{metric:<25}"
        for method in ['VFL-SAC', 'CTDE-SAC', 'Independent-SAC']:
            val = all_metrics[method][metric]
            row += f" {val:<15.4f}"
        print(row)
    
    print("\n" + "="*80)
    print("Normalized Metrics (0-1)")
    print("="*80)
    
    print(f"{headers[0]:<25} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15}")
    print("-"*70)
    
    for metric in normalized['VFL-SAC'].keys():
        row = f"{metric:<25}"
        for method in ['VFL-SAC', 'CTDE-SAC', 'Independent-SAC']:
            val = normalized[method][metric]
            row += f" {val:<15.4f}"
        print(row)
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='Generate radar chart comparison')
    parser.add_argument('--exp-dir', type=str, 
                        default='experiments/comparison_20260117_165902',
                        help='Path to comparison experiment directory')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for radar chart')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load training histories
    methods = {
        'VFL-SAC': 'vfl',
        'CTDE-SAC': 'ctde',
        'Independent-SAC': 'independent'
    }
    
    all_metrics = {}
    
    print("Loading training histories...")
    for display_name, dir_name in methods.items():
        history = load_history(args.exp_dir, dir_name)
        if history:
            metrics = compute_metrics(history)
            all_metrics[display_name] = metrics
            print(f"  {display_name}: {len(history)} episodes loaded")
        else:
            print(f"  {display_name}: NOT FOUND")
    
    if len(all_metrics) < 2:
        print("Error: Need at least 2 methods to compare!")
        return
    
    # Normalize metrics
    normalized = normalize_metrics(all_metrics)
    
    # Print metrics table
    print_metrics_table(all_metrics, normalized)
    
    # Generate radar chart
    exp_name = os.path.basename(args.exp_dir)
    save_path = os.path.join(args.output_dir, f'{exp_name}_radar.png')
    
    plot_radar(normalized, save_path, title="FL-SAC Method Comparison")
    
    print(f"\nRadar chart saved to: {save_path}")


if __name__ == '__main__':
    main()
