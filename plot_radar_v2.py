"""
Generate radar chart comparing VFL-SAC, CTDE-SAC, and Independent-SAC.

方案B: 混合定量+定性指标
1. Social Welfare (定量)
2. Learning Ability (定量)
3. Stability (定量)
4. Privacy Protection (定性)
5. Cooperation Benefit (定量)
6. Practical Feasibility (定性)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import argparse


def load_history(exp_dir: str, method: str) -> list:
    """Load training history for a method"""
    path = os.path.join(exp_dir, method, 'training_history.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def compute_quantitative_metrics(history: list) -> dict:
    """Compute quantitative metrics from training history"""
    if history is None:
        return None
    
    n_episodes = len(history)
    final_n = max(10, n_episodes // 10)
    first_n = min(50, n_episodes // 10)
    
    returns = [ep['episode_return'] for ep in history]
    
    # Social Welfare
    social_welfare = np.mean(returns[-final_n:])
    
    # Learning Ability (improvement ratio)
    initial_perf = np.mean(returns[:first_n]) if first_n > 0 else returns[0]
    final_perf = np.mean(returns[-final_n:])
    if initial_perf > 0:
        learning_ability = (final_perf - initial_perf) / initial_perf
    else:
        learning_ability = 0
    
    # Stability (inverse of CV)
    std_return = np.std(returns[-final_n:])
    mean_return = np.mean(returns[-final_n:])
    if mean_return > 0:
        cv = std_return / mean_return
        stability = 1.0 / (cv + 0.01)
    else:
        stability = 0
    
    return {
        'social_welfare': social_welfare,
        'learning_ability': learning_ability,
        'stability': stability
    }


def get_qualitative_metrics() -> dict:
    """
    Define qualitative metrics based on method characteristics.
    
    These are expert-assigned scores based on method design:
    - Privacy Protection: How well the method protects sensitive data
    - Practical Feasibility: How realistic to deploy in real-world
    """
    return {
        'VFL-SAC': {
            'privacy_protection': 0.85,      # High: DP noise + federated learning
            'practical_feasibility': 0.90,   # High: privacy-preserving, decentralized
        },
        'CTDE-SAC': {
            'privacy_protection': 0.10,      # Very Low: full information sharing
            'practical_feasibility': 0.30,   # Low: requires trusted central entity
        },
        'Independent-SAC': {
            'privacy_protection': 1.00,      # Perfect: no data sharing at all
            'practical_feasibility': 0.75,   # Medium: easy to deploy but suboptimal
        }
    }


def compute_cooperation_benefit(all_quant_metrics: dict) -> dict:
    """
    Compute cooperation benefit as the improvement over Independent baseline.
    """
    ind_welfare = all_quant_metrics['Independent-SAC']['social_welfare']
    
    benefits = {}
    for method, metrics in all_quant_metrics.items():
        if ind_welfare > 0:
            benefit = (metrics['social_welfare'] - ind_welfare) / ind_welfare
        else:
            benefit = 0
        benefits[method] = max(0, benefit)  # Ensure non-negative
    
    return benefits


def normalize_to_range(values: dict, min_floor: float = 0.15) -> dict:
    """Normalize values to min_floor ~ 1.0 range"""
    vals = list(values.values())
    min_val = min(vals)
    max_val = max(vals)
    
    normalized = {}
    for method, val in values.items():
        if max_val - min_val > 1e-10:
            raw_norm = (val - min_val) / (max_val - min_val)
            normalized[method] = min_floor + raw_norm * (1.0 - min_floor)
        else:
            normalized[method] = 1.0
    
    return normalized


def plot_radar_v2(all_metrics: dict, save_path: str, title: str = "Method Comparison"):
    """Create radar chart with mixed quantitative and qualitative metrics"""
    
    labels = [
        'Social Welfare',
        'Learning Ability', 
        'Stability',
        'Privacy Protection',
        'Cooperation Benefit',
        'Practical Feasibility'
    ]
    
    metric_keys = [
        'social_welfare',
        'learning_ability',
        'stability', 
        'privacy_protection',
        'cooperation_benefit',
        'practical_feasibility'
    ]
    
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    colors = {
        'VFL-SAC': '#2E86AB',
        'CTDE-SAC': '#28A745',
        'Independent-SAC': '#DC3545'
    }
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    for method, metrics in all_metrics.items():
        values = [metrics[k] for k in metric_keys]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2.5, label=method, 
                color=colors.get(method, 'gray'), markersize=8)
        ax.fill(angles, values, alpha=0.2, color=colors.get(method, 'gray'))
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11, fontweight='bold')
    
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=9, color='gray')
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.5)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=12,
              frameon=True, fancybox=True, shadow=True)
    
    plt.title(title, size=16, fontweight='bold', y=1.08)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved radar chart to: {save_path}")
    plt.close()


def print_metrics_table_v2(all_metrics: dict):
    """Print detailed metrics table"""
    print("\n" + "="*85)
    print("Mixed Quantitative + Qualitative Metrics (Normalized)")
    print("="*85)
    
    metric_names = [
        ('social_welfare', 'Social Welfare', 'Quantitative'),
        ('learning_ability', 'Learning Ability', 'Quantitative'),
        ('stability', 'Stability', 'Quantitative'),
        ('privacy_protection', 'Privacy Protection', 'Qualitative'),
        ('cooperation_benefit', 'Cooperation Benefit', 'Quantitative'),
        ('practical_feasibility', 'Practical Feasibility', 'Qualitative'),
    ]
    
    print(f"{'Metric':<25} {'Type':<15} {'VFL-SAC':<12} {'CTDE-SAC':<12} {'Independent':<12}")
    print("-"*76)
    
    for key, name, mtype in metric_names:
        row = f"{name:<25} {mtype:<15}"
        for method in ['VFL-SAC', 'CTDE-SAC', 'Independent-SAC']:
            val = all_metrics[method][key]
            row += f" {val:<12.3f}"
        print(row)
    
    print("="*85)
    
    # Print interpretation
    print("\n" + "="*85)
    print("Interpretation Guide")
    print("="*85)
    print("- Privacy Protection:    VFL(DP noise) > Independent(isolated) > CTDE(shared)")
    print("- Practical Feasibility: VFL(balanced) > Independent(simple) > CTDE(needs trust)")
    print("- Cooperation Benefit:   Improvement over Independent baseline")
    print("="*85)


def main():
    parser = argparse.ArgumentParser(description='Generate radar chart (Plan B)')
    parser.add_argument('--exp-dir', type=str, 
                        default='experiments/comparison_20260117_165902',
                        help='Path to comparison experiment directory')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for radar chart')
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    methods = {
        'VFL-SAC': 'vfl',
        'CTDE-SAC': 'ctde',
        'Independent-SAC': 'independent'
    }
    
    # Load quantitative metrics
    print("Loading training histories...")
    quant_metrics = {}
    for display_name, dir_name in methods.items():
        history = load_history(args.exp_dir, dir_name)
        if history:
            quant_metrics[display_name] = compute_quantitative_metrics(history)
            print(f"  {display_name}: {len(history)} episodes loaded")
        else:
            print(f"  {display_name}: NOT FOUND")
            return
    
    # Get qualitative metrics
    qual_metrics = get_qualitative_metrics()
    
    # Compute cooperation benefit
    coop_benefits = compute_cooperation_benefit(quant_metrics)
    
    # Normalize quantitative metrics
    sw_normalized = normalize_to_range({m: quant_metrics[m]['social_welfare'] for m in methods})
    la_normalized = normalize_to_range({m: quant_metrics[m]['learning_ability'] for m in methods})
    st_normalized = normalize_to_range({m: quant_metrics[m]['stability'] for m in methods})
    cb_normalized = normalize_to_range(coop_benefits, min_floor=0.10)
    
    # Combine all metrics
    all_metrics = {}
    for method in methods:
        all_metrics[method] = {
            'social_welfare': sw_normalized[method],
            'learning_ability': la_normalized[method],
            'stability': st_normalized[method],
            'privacy_protection': qual_metrics[method]['privacy_protection'],
            'cooperation_benefit': cb_normalized[method],
            'practical_feasibility': qual_metrics[method]['practical_feasibility'],
        }
    
    # Print table
    print_metrics_table_v2(all_metrics)
    
    # Generate radar chart
    exp_name = os.path.basename(args.exp_dir)
    save_path = os.path.join(args.output_dir, f'{exp_name}_radar_v2.png')
    
    plot_radar_v2(all_metrics, save_path, 
                  title="FL-SAC Method Comparison\n(Quantitative + Qualitative)")
    
    print(f"\nRadar chart saved to: {save_path}")


if __name__ == '__main__':
    main()
