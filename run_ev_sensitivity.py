"""
EV Penetration Rate Sensitivity Analysis for VFL-SAC-New

Tests how different EV penetration rates affect system performance:
- Social welfare (total reward)
- EV charging revenue
- Congestion cost
- Carbon emissions
- Power grid costs & voltage quality

Approach:
    Keep total traffic demand constant (146.775 veh/hour).
    Vary the EV/GV demand split to achieve target penetration rates.
    Train VFL-SAC-New for each penetration rate and compare.

Penetration rates tested:
    0.05, 0.10, 0.15, 0.187 (baseline), 0.25, 0.30, 0.40, 0.50
"""

import os
import sys
import json
import yaml
import copy
import argparse
from datetime import datetime
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


# ──────────────────────────────────────────────────────────
# Default penetration rates to test
# ──────────────────────────────────────────────────────────
DEFAULT_PENETRATION_RATES = [0.05, 0.10, 0.15, 0.187, 0.25, 0.30, 0.40, 0.50]


# ──────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────
def convert_to_serializable(obj):
    """Convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        return str(obj)


def load_base_config(config_path: str = 'config/config.yaml') -> dict:
    """Load base configuration from YAML."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def modify_ev_penetration(env: CoupledEnvironment, target_rate: float) -> dict:
    """
    Modify OD demand data to achieve the target EV penetration rate
    while keeping total demand constant.

    Args:
        env: CoupledEnvironment instance (after load_all)
        target_rate: Target EV penetration rate (0 < rate < 1)

    Returns:
        dict with original and modified demand statistics
    """
    od_data = env.data_loader.od_pair_data
    if od_data is None:
        raise ValueError("OD pair data not loaded")

    ev_mask = od_data.is_ev == 1
    gv_mask = od_data.is_ev == 0

    original_ev_demand = od_data.base_demand[ev_mask].copy()
    original_gv_demand = od_data.base_demand[gv_mask].copy()

    total_ev = original_ev_demand.sum()
    total_gv = original_gv_demand.sum()
    total_demand = total_ev + total_gv

    original_rate = total_ev / total_demand

    # Compute new totals
    new_ev_total = total_demand * target_rate
    new_gv_total = total_demand * (1.0 - target_rate)

    # Scale factors (keep OD pattern proportional)
    ev_scale = new_ev_total / total_ev if total_ev > 0 else 1.0
    gv_scale = new_gv_total / total_gv if total_gv > 0 else 1.0

    # Apply scaling
    new_demand = od_data.base_demand.copy()
    new_demand[ev_mask] = original_ev_demand * ev_scale
    new_demand[gv_mask] = original_gv_demand * gv_scale

    # Update both demand and base_demand
    od_data.demand = new_demand.copy()
    od_data.base_demand = new_demand.copy()

    stats = {
        'original_ev_total': float(total_ev),
        'original_gv_total': float(total_gv),
        'original_rate': float(original_rate),
        'target_rate': float(target_rate),
        'actual_rate': float(new_demand[ev_mask].sum() / new_demand.sum()),
        'new_ev_total': float(new_demand[ev_mask].sum()),
        'new_gv_total': float(new_demand[gv_mask].sum()),
        'ev_scale_factor': float(ev_scale),
        'gv_scale_factor': float(gv_scale),
        'total_demand': float(total_demand),
    }
    return stats


# ──────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────
def run_detailed_evaluation(trainer, env, num_eval_episodes: int = 10) -> dict:
    """Run evaluation with detailed metric collection."""
    all_returns = []
    all_congestion = []
    all_components = {
        'ev_charging_revenue': [],
        'household_revenue': [],
        'total_revenue': [],
        'local_gen_cost': [],
        'grid_purchase_cost': [],
        'congestion_cost': [],
        'carbon_cost': [],
        'carbon_emission': [],
        'carbon_emission_energy': [],
        'carbon_emission_gv': [],
        'voltage_violation': [],
        'avg_voltage': [],
        'min_voltage': [],
    }

    episode_length = trainer.episode_length

    for ep in range(num_eval_episodes):
        pdn_obs, tn_obs = env.reset()
        pdn_obs_norm, tn_obs_norm = trainer._normalize_observations(pdn_obs, tn_obs, update=False)

        episode_return = 0.0
        ep_congestion = []
        ep_components = {k: [] for k in all_components}

        for step in range(episode_length):
            pdn_action, tn_action = trainer._get_action(pdn_obs_norm, tn_obs_norm, deterministic=True)
            next_pdn, next_tn, reward, done, info = env.step(pdn_action, tn_action)
            episode_return += reward

            # Record congestion
            traffic_info = info.get('traffic', {})
            ep_congestion.append(traffic_info.get('congestion_index', 1.0))

            # Record reward components
            rc = info.get('reward_components', {})
            for k in ep_components:
                ep_components[k].append(rc.get(k, 0.0))

            next_pdn_norm, next_tn_norm = trainer._normalize_observations(next_pdn, next_tn, update=False)
            pdn_obs_norm, tn_obs_norm = next_pdn_norm, next_tn_norm

            if done:
                break

        all_returns.append(episode_return)
        all_congestion.append(np.mean(ep_congestion))
        for k in all_components:
            # For costs/revenues: sum over episode; for voltage: mean over episode
            if k in ('avg_voltage', 'min_voltage'):
                all_components[k].append(np.mean(ep_components[k]))
            else:
                all_components[k].append(np.sum(ep_components[k]))

    results = {
        'avg_return': float(np.mean(all_returns)),
        'std_return': float(np.std(all_returns)),
        'avg_congestion_index': float(np.mean(all_congestion)),
        'std_congestion_index': float(np.std(all_congestion)),
    }
    for k in all_components:
        results[f'avg_{k}'] = float(np.mean(all_components[k]))
        results[f'std_{k}'] = float(np.std(all_components[k]))

    return results


# ──────────────────────────────────────────────────────────
# Single experiment runner
# ──────────────────────────────────────────────────────────
def run_single_experiment(
    penetration_rate: float,
    base_config: dict,
    num_episodes: int,
    exp_dir: str,
    device: str,
    num_eval_episodes: int = 10,
) -> dict:
    """Train and evaluate VFL-SAC-New for a given EV penetration rate."""

    rate_label = f"ev_{penetration_rate:.3f}"
    output_dir = os.path.join(exp_dir, rate_label)
    os.makedirs(output_dir, exist_ok=True)

    config = copy.deepcopy(base_config)

    print(f"\n{'=' * 70}")
    print(f"  EV Penetration Rate = {penetration_rate:.1%}")
    print(f"{'=' * 70}")

    # 1. Create environment and modify demand
    env = CoupledEnvironment('data', config)
    demand_stats = modify_ev_penetration(env, penetration_rate)

    print(f"  Original rate: {demand_stats['original_rate']:.3f}")
    print(f"  Target rate:   {demand_stats['target_rate']:.3f}")
    print(f"  Actual rate:   {demand_stats['actual_rate']:.3f}")
    print(f"  EV demand:     {demand_stats['new_ev_total']:.2f} (scale {demand_stats['ev_scale_factor']:.3f})")
    print(f"  GV demand:     {demand_stats['new_gv_total']:.2f} (scale {demand_stats['gv_scale_factor']:.3f})")
    print(f"  Total demand:  {demand_stats['total_demand']:.2f}")

    # Save demand stats
    with open(os.path.join(output_dir, 'demand_stats.json'), 'w') as f:
        json.dump(demand_stats, f, indent=2)

    # Save config
    config['ev_sensitivity'] = {'penetration_rate': penetration_rate}
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    # 2. Create trainer
    trainer = SACTrainerNew(env=env, config=config, device=device, log_dir=output_dir)

    # 3. Train
    print(f"\n  Training for {num_episodes} episodes ...")
    history = trainer.train(num_episodes=num_episodes, save_interval=999999)

    # Save training history
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)

    # 4. Evaluate (create fresh env with same demand modification)
    print(f"  Running final evaluation ({num_eval_episodes} episodes) ...")
    env_eval = CoupledEnvironment('data', config)
    modify_ev_penetration(env_eval, penetration_rate)
    eval_results = run_detailed_evaluation(trainer, env_eval, num_eval_episodes)

    # 5. Compute training summary
    returns = [ep.get('episode_return', 0) for ep in history]
    final_n = max(10, len(returns) // 10)

    summary = {
        'penetration_rate': penetration_rate,
        'demand_stats': demand_stats,
        'num_episodes': len(history),
        'final_avg_return': float(np.mean(returns[-final_n:])),
        'final_std_return': float(np.std(returns[-final_n:])),
        'max_return': float(np.max(returns)) if returns else 0,
        'initial_avg_return': float(np.mean(returns[:final_n])) if returns else 0,
        'improvement': float(np.mean(returns[-final_n:]) - np.mean(returns[:final_n])) if returns else 0,
        'evaluation': eval_results,
    }

    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(convert_to_serializable(summary), f, indent=2)

    print(f"\n  Results:")
    print(f"    Final Avg Return:       {summary['final_avg_return']:.2f} +/- {summary['final_std_return']:.2f}")
    print(f"    Eval Avg Return:        {eval_results['avg_return']:.2f} +/- {eval_results['std_return']:.2f}")
    print(f"    Avg Congestion Index:   {eval_results['avg_congestion_index']:.4f}")
    print(f"    Avg EV Charging Rev:    {eval_results.get('avg_ev_charging_revenue', 0):.2f}")
    print(f"    Avg Carbon Emission:    {eval_results.get('avg_carbon_emission', 0):.4f}")
    print(f"    Avg Min Voltage:        {eval_results.get('avg_min_voltage', 0):.4f}")

    return summary


# ──────────────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────────────
def run_sensitivity_analysis(
    penetration_rates: list,
    num_episodes: int,
    exp_dir: str,
    device: str,
    num_eval_episodes: int = 10,
    capacity_scale: float = None,
):
    """Run full sensitivity analysis across all penetration rates."""
    base_config = load_base_config()

    # Override capacity_scale if provided via CLI
    if capacity_scale is not None:
        if 'traffic' not in base_config:
            base_config['traffic'] = {}
        base_config['traffic']['capacity_scale'] = capacity_scale
        print(f"  [Config override] traffic.capacity_scale = {capacity_scale}")

    results = {}

    for rate in penetration_rates:
        try:
            summary = run_single_experiment(
                penetration_rate=rate,
                base_config=base_config,
                num_episodes=num_episodes,
                exp_dir=exp_dir,
                device=device,
                num_eval_episodes=num_eval_episodes,
            )
            results[f"{rate:.3f}"] = summary
        except Exception as e:
            print(f"  ERROR for rate={rate}: {e}")
            import traceback
            traceback.print_exc()
            results[f"{rate:.3f}"] = {'error': str(e)}

    # ── Save overall results ──
    overall_path = os.path.join(exp_dir, 'sensitivity_results.json')
    with open(overall_path, 'w') as f:
        json.dump(convert_to_serializable(results), f, indent=2)

    # ── Print summary table ──
    print_summary_table(results)

    return results


def print_summary_table(results: dict):
    """Print comparison table across penetration rates."""

    print(f"\n{'=' * 120}")
    print("EV PENETRATION RATE SENSITIVITY ANALYSIS — SUMMARY")
    print(f"{'=' * 120}")

    header = (
        f"{'Rate':<8} {'Final Return':<16} {'Eval Return':<16} "
        f"{'Congestion':<12} {'EV Rev':<12} {'Carbon':<12} "
        f"{'Grid Cost':<12} {'Min V':<10}"
    )
    print(header)
    print("-" * 120)

    sorted_keys = sorted(results.keys(), key=lambda x: float(x))

    baseline_return = None
    for key in sorted_keys:
        r = results[key]
        if 'error' in r:
            print(f"{key:<8} ERROR: {r['error'][:80]}")
            continue

        rate = r.get('penetration_rate', float(key))
        final_ret = r.get('final_avg_return', 0)
        final_std = r.get('final_std_return', 0)
        ev = r.get('evaluation', {})
        eval_ret = ev.get('avg_return', 0)
        eval_std = ev.get('std_return', 0)
        congestion = ev.get('avg_congestion_index', 0)
        ev_rev = ev.get('avg_ev_charging_revenue', 0)
        carbon = ev.get('avg_carbon_emission', 0)
        grid_cost = ev.get('avg_grid_purchase_cost', 0)
        min_v = ev.get('avg_min_voltage', 0)

        if abs(rate - 0.187) < 0.01:
            baseline_return = eval_ret
            marker = " *"
        else:
            marker = ""

        print(
            f"{rate:<8.3f} {final_ret:>7.2f}+/-{final_std:<6.2f} "
            f"{eval_ret:>7.2f}+/-{eval_std:<6.2f} "
            f"{congestion:<12.4f} {ev_rev:<12.2f} {carbon:<12.4f} "
            f"{grid_cost:<12.2f} {min_v:<10.4f}{marker}"
        )

    print("-" * 120)
    if baseline_return is not None:
        print(f"  (* = baseline, EV penetration ≈ 18.7%)")

    # Relative changes vs baseline
    if baseline_return is not None and baseline_return != 0:
        print(f"\n  Relative change in eval return vs baseline ({baseline_return:.2f}):")
        for key in sorted_keys:
            r = results[key]
            if 'error' in r:
                continue
            ev = r.get('evaluation', {})
            eval_ret = ev.get('avg_return', 0)
            change = (eval_ret - baseline_return) / abs(baseline_return) * 100
            rate = r.get('penetration_rate', float(key))
            print(f"    Rate {rate:.3f}: {change:+.1f}%")

    print(f"{'=' * 120}\n")


# ──────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='EV Penetration Rate Sensitivity Analysis for VFL-SAC-New'
    )
    parser.add_argument(
        '--rates', type=float, nargs='+',
        default=DEFAULT_PENETRATION_RATES,
        help='EV penetration rates to test (default: 0.05 0.10 0.15 0.187 0.25 0.30 0.40 0.50)'
    )
    parser.add_argument(
        '--episodes', type=int, default=1500,
        help='Training episodes per penetration rate (default: 1500)'
    )
    parser.add_argument(
        '--eval-episodes', type=int, default=10,
        help='Evaluation episodes per penetration rate (default: 10)'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        choices=['cpu', 'cuda', 'auto'],
        help='Compute device (default: auto)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='experiments/ev_sensitivity',
        help='Output directory (default: experiments/ev_sensitivity)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--capacity-scale', type=float, default=None,
        help='Road capacity scaling factor (e.g. 2.0 = double capacity). '
             'Overrides config value if provided.'
    )
    parser.add_argument(
        '--resume-dir', type=str, default=None,
        help='Resume from an existing experiment directory. '
             'Skips rates that already have summary.json.'
    )

    args = parser.parse_args()

    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Capacity scale
    capacity_scale = args.capacity_scale  # None means use config default

    print(f"\n{'=' * 70}")
    print("EV Penetration Rate Sensitivity Analysis")
    print(f"{'=' * 70}")
    print(f"  Rates to test:   {args.rates}")
    print(f"  Episodes/rate:   {args.episodes}")
    print(f"  Eval episodes:   {args.eval_episodes}")
    print(f"  Device:          {device}")
    print(f"  Seed:            {args.seed}")
    print(f"  Capacity scale:  {capacity_scale if capacity_scale else 'from config'}")

    # Determine experiment directory
    if args.resume_dir:
        exp_dir = args.resume_dir
        print(f"  Resuming from:   {exp_dir}")
        # Filter out already-completed rates
        remaining_rates = []
        for rate in args.rates:
            summary_path = os.path.join(exp_dir, f"ev_{rate:.3f}", "summary.json")
            if os.path.exists(summary_path):
                print(f"    Rate {rate:.3f}: already completed, skipping")
            else:
                remaining_rates.append(rate)
        if not remaining_rates:
            print("  All rates already completed! Nothing to do.")
            print("  Merging results ...")
        else:
            print(f"  Remaining rates: {remaining_rates}")
        rates_to_run = remaining_rates
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        exp_dir = f"{args.output_dir}_{timestamp}"
        rates_to_run = args.rates

    os.makedirs(exp_dir, exist_ok=True)
    print(f"  Output dir:    {exp_dir}")

    # Save experiment info
    exp_info = {
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'penetration_rates': args.rates,
        'episodes': args.episodes,
        'eval_episodes': args.eval_episodes,
        'device': device,
        'seed': args.seed,
        'capacity_scale': capacity_scale,
        'method': 'VFL-SAC-New (Q-value fusion)',
        'description': 'Sensitivity analysis: effect of EV penetration rate on system performance',
    }
    with open(os.path.join(exp_dir, 'experiment_info.json'), 'w') as f:
        json.dump(exp_info, f, indent=2)

    # Run remaining rates
    results = run_sensitivity_analysis(
        penetration_rates=rates_to_run,
        num_episodes=args.episodes,
        exp_dir=exp_dir,
        device=device,
        num_eval_episodes=args.eval_episodes,
        capacity_scale=capacity_scale,
    )

    # If resuming, merge with previously completed results
    if args.resume_dir:
        for rate in args.rates:
            rate_key = f"{rate:.3f}"
            if rate_key not in results:
                summary_path = os.path.join(exp_dir, f"ev_{rate:.3f}", "summary.json")
                if os.path.exists(summary_path):
                    with open(summary_path, 'r') as f:
                        results[rate_key] = json.load(f)
        # Save merged results
        overall_path = os.path.join(exp_dir, 'sensitivity_results.json')
        with open(overall_path, 'w') as f:
            json.dump(convert_to_serializable(results), f, indent=2)
        print_summary_table(results)

    print(f"\nAll experiments completed!  Results saved to: {exp_dir}")


if __name__ == '__main__':
    main()
