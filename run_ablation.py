"""
Ablation Study for VFL-SAC-New (Q-value fusion)

Experiments:
1. Noise Decay Ablation: with/without noise decay (verify if noise helps exploration)
2. DP Noise Level Ablation: sigma = 0.0, 0.05, 0.1, 0.2, 0.5
3. Fixed Price Baseline: Fixed electricity price (150 $/MWh), no congestion toll

Note: EMA is not applicable to VFL-SAC-New (Q-value fusion doesn't use EMA like embedding fusion)
For EMA ablation, use run_ablation.py with VFL-SAC (embedding fusion)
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

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


# Ablation configurations for VFL-SAC-New
# Note: VFL-SAC-New uses Q-value fusion which doesn't have EMA (unlike embedding fusion)
# Therefore, EMA ablation is not applicable to VFL-SAC-New
ABLATION_CONFIGS = {
    # Baseline (current best config)
    'baseline': {
        'dp_noise_std': 0.1,
        'use_noise_decay': False,
        'description': 'Baseline VFL-SAC-New (sigma=0.1, no decay)'
    },
    
    # Noise Decay Ablation - verify if noise helps exploration
    'with_noise_decay': {
        'dp_noise_std': 0.1,
        'use_noise_decay': True,
        'description': 'With noise decay (may reduce exploration)'
    },
    
    # DP Noise Level Ablation
    'sigma_0.0': {
        'dp_noise_std': 0.0,
        'use_noise_decay': False,
        'description': 'No noise (performance upper bound, no privacy)'
    },
    'sigma_0.05': {
        'dp_noise_std': 0.05,
        'use_noise_decay': False,
        'description': 'Low noise (sigma=0.05)'
    },
    'sigma_0.15': {
        'dp_noise_std': 0.15,
        'use_noise_decay': False,
        'description': 'Medium-low noise (sigma=0.15)'
    },
    'sigma_0.2': {
        'dp_noise_std': 0.2,
        'use_noise_decay': False,
        'description': 'Medium noise (sigma=0.2)'
    },
    'sigma_0.25': {
        'dp_noise_std': 0.25,
        'use_noise_decay': False,
        'description': 'Medium-high noise (sigma=0.25)'
    },
    'sigma_0.5': {
        'dp_noise_std': 0.5,
        'use_noise_decay': False,
        'description': 'High noise (sigma=0.5)'
    },
}


def load_base_config(config_path: str = 'config/config.yaml') -> dict:
    """Load base configuration"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def create_ablation_config(base_config: dict, ablation_params: dict) -> dict:
    """Create configuration for ablation experiment"""
    config = copy.deepcopy(base_config)
    
    # Update federated_new parameters for VFL-SAC-New
    if 'federated_new' not in config:
        config['federated_new'] = {}
    
    config['federated_new']['dp_noise_std'] = ablation_params['dp_noise_std']
    config['federated_new']['use_noise_decay'] = ablation_params['use_noise_decay']
    
    return config


def compute_link_congestion_levels(env) -> dict:
    """
    Compute congestion level for each road link.
    
    Congestion Level: CL = 1 + 0.15 * (flow/capacity)^4
    
    Returns:
        Dictionary with link-wise congestion statistics
    """
    traffic_network = env.traffic_network
    
    link_congestion = {}
    congestion_levels = []
    
    for i, link_id in enumerate(traffic_network.regular_link_ids):
        link = traffic_network.links[link_id]
        flow = traffic_network.current_flows.link_flows[link_id]
        
        if link.capacity > 0:
            ratio = flow / link.capacity
            cl = 1.0 + 0.15 * (ratio ** 4)
        else:
            cl = 1.0
            ratio = 0.0
        
        link_congestion[f'link_{link_id}'] = {
            'flow': float(flow),
            'capacity': float(link.capacity),
            'flow_capacity_ratio': float(ratio),
            'congestion_level': float(cl)
        }
        congestion_levels.append(cl)
    
    # Compute statistics
    stats = {
        'num_links': len(congestion_levels),
        'avg_congestion_level': float(np.mean(congestion_levels)),
        'max_congestion_level': float(np.max(congestion_levels)),
        'min_congestion_level': float(np.min(congestion_levels)),
        'std_congestion_level': float(np.std(congestion_levels)),
        'links_above_1.5': int(np.sum(np.array(congestion_levels) > 1.5)),
        'links_above_2.0': int(np.sum(np.array(congestion_levels) > 2.0)),
    }
    
    return {
        'statistics': stats,
        'link_details': link_congestion
    }


def run_fixed_price_evaluation(env, config, num_episodes: int = 10, 
                                fixed_price: float = 150.0,
                                fixed_toll: float = 0.0) -> dict:
    """
    Run evaluation with fixed price policy (no learning).
    
    Args:
        env: Environment
        config: Configuration
        num_episodes: Number of evaluation episodes
        fixed_price: Fixed electricity price ($/MWh)
        fixed_toll: Fixed congestion toll ($)
    
    Returns:
        Evaluation results
    """
    print(f"\n{'='*60}")
    print(f"Running Fixed Price Evaluation")
    print(f"Fixed Price: {fixed_price} $/MWh, Fixed Toll: {fixed_toll} $")
    print(f"{'='*60}\n")
    
    episode_length = config.get('training', {}).get('episode_length', 96)
    base_price = config.get('system', {}).get('base_price', 150.0)
    
    # Compute fixed action (price offset to achieve target price)
    price_offset_min = config.get('action', {}).get('price_offset_min', -10.0)
    price_offset_max = config.get('action', {}).get('price_offset_max', 10.0)
    toll_min = config.get('action', {}).get('toll_min', 0.0)
    toll_max = config.get('action', {}).get('toll_max', 5.0)
    
    # Get number of FCS and toll links
    num_fcs = env.traffic_network.data_loader.fcs_data.num_stations
    num_toll_links = len(env.traffic_network.toll_link_ids)
    
    # Compute normalized actions
    target_offset = fixed_price - base_price
    target_offset = np.clip(target_offset, price_offset_min, price_offset_max)
    pdn_action_norm = 2 * (target_offset - price_offset_min) / (price_offset_max - price_offset_min) - 1
    
    target_toll = np.clip(fixed_toll, toll_min, toll_max)
    tn_action_norm = 2 * (target_toll - toll_min) / (toll_max - toll_min) - 1
    
    pdn_action = np.full(num_fcs, pdn_action_norm, dtype=np.float32)
    tn_action = np.full(num_toll_links, tn_action_norm, dtype=np.float32)
    
    all_episode_returns = []
    all_reward_components = {
        'charging_revenues': [],
        'local_gen_costs': [],
        'grid_purchase_costs': [],
        'congestion_costs': [],
        'carbon_costs': [],
        'voltage_violations': []
    }
    all_congestion_stats = []
    
    for ep in range(num_episodes):
        env.reset()
        episode_return = 0.0
        ep_components = {k: [] for k in all_reward_components.keys()}
        ep_congestion = []
        
        for step in range(episode_length):
            _, _, reward, done, info = env.step(pdn_action, tn_action)
            episode_return += reward
            
            # Record reward components
            rc = info.get('reward_components', {})
            ep_components['charging_revenues'].append(rc.get('charging_revenue', 0))
            ep_components['local_gen_costs'].append(rc.get('local_gen_cost', 0))
            ep_components['grid_purchase_costs'].append(rc.get('grid_purchase_cost', 0))
            ep_components['congestion_costs'].append(rc.get('congestion_cost', 0))
            ep_components['carbon_costs'].append(rc.get('carbon_cost', 0))
            ep_components['voltage_violations'].append(rc.get('voltage_violation', 0))
            
            # Record congestion level
            traffic_info = info.get('traffic', {})
            ep_congestion.append(traffic_info.get('congestion_index', 1.0))
            
            if done:
                break
        
        all_episode_returns.append(episode_return)
        for k in all_reward_components:
            all_reward_components[k].append(np.sum(ep_components[k]))
        all_congestion_stats.append(np.mean(ep_congestion))
        
        print(f"  Episode {ep+1}/{num_episodes}: Return = {episode_return:.2f}")
    
    # Compute final congestion details
    final_congestion = compute_link_congestion_levels(env)
    
    results = {
        'fixed_price': fixed_price,
        'fixed_toll': fixed_toll,
        'num_episodes': num_episodes,
        'avg_return': float(np.mean(all_episode_returns)),
        'std_return': float(np.std(all_episode_returns)),
        'returns': [float(r) for r in all_episode_returns],
        'avg_charging_revenue': float(np.mean(all_reward_components['charging_revenues'])),
        'avg_local_gen_cost': float(np.mean(all_reward_components['local_gen_costs'])),
        'avg_grid_purchase_cost': float(np.mean(all_reward_components['grid_purchase_costs'])),
        'avg_congestion_cost': float(np.mean(all_reward_components['congestion_costs'])),
        'avg_carbon_cost': float(np.mean(all_reward_components['carbon_costs'])),
        'avg_voltage_violation': float(np.mean(all_reward_components['voltage_violations'])),
        'avg_congestion_index': float(np.mean(all_congestion_stats)),
        'final_congestion_analysis': final_congestion
    }
    
    # Compute social welfare breakdown
    results['social_welfare_breakdown'] = {
        'total_revenue': results['avg_charging_revenue'],
        'total_costs': (results['avg_local_gen_cost'] + 
                       results['avg_grid_purchase_cost'] + 
                       results['avg_congestion_cost'] + 
                       results['avg_carbon_cost'] + 
                       results['avg_voltage_violation']),
        'net_social_welfare': results['avg_return']
    }
    
    print(f"\nFixed Price Results:")
    print(f"  Avg Return (Social Welfare): {results['avg_return']:.2f} ± {results['std_return']:.2f}")
    print(f"  Avg Congestion Index: {results['avg_congestion_index']:.4f}")
    
    return results


def run_ablation_experiment(
    ablation_name: str,
    ablation_params: dict,
    base_config: dict,
    num_episodes: int,
    exp_dir: str,
    device: str
) -> dict:
    """Run single ablation experiment"""
    
    print(f"\n{'='*60}")
    print(f"Running Ablation: {ablation_name}")
    print(f"Description: {ablation_params['description']}")
    print(f"Parameters: sigma={ablation_params['dp_noise_std']}, "
          f"use_noise_decay={ablation_params['use_noise_decay']}")
    print(f"{'='*60}\n")
    
    # Create output directory
    output_dir = os.path.join(exp_dir, ablation_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Create config for this ablation
    config = create_ablation_config(base_config, ablation_params)
    
    # Save config
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # Create environment
    env = CoupledEnvironment('data', config)
    
    # Create trainer (VFL-SAC-New)
    trainer = SACTrainerNew(
        env=env,
        config=config,
        device=device,
        log_dir=output_dir
    )
    
    # Train
    history = trainer.train(num_episodes=num_episodes, save_interval=999999)
    
    # Save training history
    history_path = os.path.join(output_dir, 'training_history.json')
    
    def convert_to_serializable(obj):
        """Convert numpy types to Python types for JSON serialization"""
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        else:
            return obj
    
    serializable_history = convert_to_serializable(history)
    with open(history_path, 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    # Final evaluation with congestion analysis
    print("\nRunning final evaluation with congestion analysis...")
    env_eval = CoupledEnvironment('data', config)
    eval_results = run_final_evaluation(trainer, env_eval, num_eval_episodes=10)
    
    # Compute summary statistics
    final_n = max(10, len(history) // 10)
    returns = [ep['episode_return'] for ep in history]
    
    summary = {
        'ablation_name': ablation_name,
        'description': ablation_params['description'],
        'dp_noise_std': ablation_params['dp_noise_std'],
        'use_noise_decay': ablation_params['use_noise_decay'],
        'num_episodes': len(history),
        'final_avg_return': float(np.mean(returns[-final_n:])),
        'final_std_return': float(np.std(returns[-final_n:])),
        'max_return': float(max(returns)),
        'initial_avg_return': float(np.mean(returns[:final_n])) if final_n > 0 else 0,
        'improvement': float(np.mean(returns[-final_n:]) - np.mean(returns[:final_n])),
        'evaluation': eval_results
    }
    
    # Save summary
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nAblation {ablation_name} completed!")
    print(f"  Final Avg Return: {summary['final_avg_return']:.4f} ± {summary['final_std_return']:.4f}")
    print(f"  Eval Avg Congestion Index: {eval_results.get('avg_congestion_index', 'N/A'):.4f}")
    
    return summary


def run_final_evaluation(trainer, env, num_eval_episodes: int = 10) -> dict:
    """
    Run final evaluation with detailed congestion analysis.
    """
    all_returns = []
    all_congestion_stats = []
    all_reward_components = {
        'charging_revenues': [],
        'congestion_costs': [],
        'carbon_costs': [],
    }
    
    episode_length = trainer.episode_length
    
    for ep in range(num_eval_episodes):
        pdn_obs, tn_obs = env.reset()
        pdn_obs_norm, tn_obs_norm = trainer._normalize_observations(pdn_obs, tn_obs, update=False)
        
        episode_return = 0.0
        ep_congestion = []
        ep_components = {k: [] for k in all_reward_components.keys()}
        
        for step in range(episode_length):
            # Get deterministic action
            pdn_action, tn_action = trainer._get_action(
                pdn_obs_norm, tn_obs_norm, deterministic=True
            )
            
            # Step
            next_pdn_obs, next_tn_obs, reward, done, info = env.step(pdn_action, tn_action)
            episode_return += reward
            
            # Record congestion
            traffic_info = info.get('traffic', {})
            ep_congestion.append(traffic_info.get('congestion_index', 1.0))
            
            # Record reward components
            rc = info.get('reward_components', {})
            ep_components['charging_revenues'].append(rc.get('charging_revenue', 0))
            ep_components['congestion_costs'].append(rc.get('congestion_cost', 0))
            ep_components['carbon_costs'].append(rc.get('carbon_cost', 0))
            
            # Update observations
            next_pdn_obs_norm, next_tn_obs_norm = trainer._normalize_observations(
                next_pdn_obs, next_tn_obs, update=False
            )
            pdn_obs_norm = next_pdn_obs_norm
            tn_obs_norm = next_tn_obs_norm
            
            if done:
                break
        
        all_returns.append(episode_return)
        all_congestion_stats.append(np.mean(ep_congestion))
        for k in all_reward_components:
            all_reward_components[k].append(np.sum(ep_components[k]))
    
    # Compute final congestion details
    final_congestion = compute_link_congestion_levels(env)
    
    return {
        'avg_return': float(np.mean(all_returns)),
        'std_return': float(np.std(all_returns)),
        'avg_congestion_index': float(np.mean(all_congestion_stats)),
        'std_congestion_index': float(np.std(all_congestion_stats)),
        'avg_charging_revenue': float(np.mean(all_reward_components['charging_revenues'])),
        'avg_congestion_cost': float(np.mean(all_reward_components['congestion_costs'])),
        'avg_carbon_cost': float(np.mean(all_reward_components['carbon_costs'])),
        'final_congestion_analysis': final_congestion
    }


def run_all_ablations(
    ablation_names: list,
    num_episodes: int,
    exp_dir: str,
    device: str,
    run_fixed_price: bool = True
):
    """Run all specified ablation experiments"""
    
    # Load base config
    base_config = load_base_config()
    
    results = {}
    
    # Run fixed price baseline first if requested
    if run_fixed_price:
        print("\n" + "="*70)
        print("FIXED PRICE BASELINE (No Learning)")
        print("="*70)
        
        fixed_price_dir = os.path.join(exp_dir, 'fixed_price')
        os.makedirs(fixed_price_dir, exist_ok=True)
        
        env_fixed = CoupledEnvironment('data', base_config)
        fixed_results = run_fixed_price_evaluation(
            env_fixed, base_config, 
            num_episodes=10,
            fixed_price=150.0,
            fixed_toll=0.0
        )
        
        with open(os.path.join(fixed_price_dir, 'fixed_price_results.json'), 'w') as f:
            json.dump(fixed_results, f, indent=2)
        
        results['fixed_price'] = fixed_results
    
    # Run ablation experiments
    for ablation_name in ablation_names:
        if ablation_name not in ABLATION_CONFIGS:
            print(f"Warning: Unknown ablation '{ablation_name}', skipping...")
            continue
        
        ablation_params = ABLATION_CONFIGS[ablation_name]
        
        try:
            summary = run_ablation_experiment(
                ablation_name=ablation_name,
                ablation_params=ablation_params,
                base_config=base_config,
                num_episodes=num_episodes,
                exp_dir=exp_dir,
                device=device
            )
            results[ablation_name] = summary
        except Exception as e:
            print(f"Error running ablation {ablation_name}: {e}")
            import traceback
            traceback.print_exc()
            results[ablation_name] = {'error': str(e)}
    
    # Save overall results
    overall_path = os.path.join(exp_dir, 'ablation_results.json')
    with open(overall_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print comparison table
    print_comparison_table(results)
    
    return results


def print_comparison_table(results: dict):
    """Print comparison table of ablation results"""
    
    print("\n" + "="*100)
    print("ABLATION STUDY RESULTS (VFL-SAC-New)")
    print("="*100)
    
    # Fixed price baseline
    if 'fixed_price' in results:
        fp = results['fixed_price']
        print(f"\n[Fixed Price Baseline] Price=150$/MWh, Toll=0$")
        print(f"  Avg Return (Social Welfare): {fp['avg_return']:.2f} ± {fp['std_return']:.2f}")
        print(f"  Avg Congestion Index: {fp['avg_congestion_index']:.4f}")
        print(f"  Revenue: {fp['avg_charging_revenue']:.2f}, Congestion Cost: {fp['avg_congestion_cost']:.2f}")
    
    print(f"\n{'Ablation':<20} {'Sigma':<8} {'Decay':<8} {'Final Return':<15} {'Congestion':<12} {'vs Baseline':<12}")
    print("-"*85)
    
    baseline_return = results.get('baseline', {}).get('final_avg_return', 0)
    fixed_return = results.get('fixed_price', {}).get('avg_return', 0)
    
    for name, summary in sorted(results.items()):
        if name == 'fixed_price':
            continue
        if 'error' in summary:
            print(f"{name:<20} ERROR: {summary['error'][:50]}")
            continue
        
        sigma = summary.get('dp_noise_std', 'N/A')
        decay = 'Yes' if summary.get('use_noise_decay', False) else 'No'
        final_return = summary.get('final_avg_return', 0)
        std_return = summary.get('final_std_return', 0)
        
        # Get congestion from evaluation
        eval_results = summary.get('evaluation', {})
        congestion = eval_results.get('avg_congestion_index', 'N/A')
        if isinstance(congestion, float):
            congestion_str = f"{congestion:.4f}"
        else:
            congestion_str = str(congestion)
        
        # Compute change vs baseline
        if baseline_return != 0 and name != 'baseline':
            change = ((final_return - baseline_return) / abs(baseline_return)) * 100
            change_str = f"{change:+.1f}%"
        else:
            change_str = "baseline" if name == 'baseline' else "N/A"
        
        print(f"{name:<20} {sigma:<8} {decay:<8} {final_return:<15.2f} {congestion_str:<12} {change_str:<12}")
    
    print("="*85)
    
    # Analysis
    print("\n--- Analysis ---")
    
    # Fixed price vs baseline
    if 'fixed_price' in results and 'baseline' in results:
        improvement = baseline_return - fixed_return
        improvement_pct = (improvement / abs(fixed_return)) * 100 if fixed_return != 0 else 0
        print(f"VFL-SAC-New vs Fixed Price: {improvement:+.2f} ({improvement_pct:+.1f}% improvement)")
    
    # Noise decay ablation
    if 'baseline' in results and 'with_noise_decay' in results:
        baseline = results['baseline'].get('final_avg_return', 0)
        with_decay = results['with_noise_decay'].get('final_avg_return', 0)
        decay_effect = baseline - with_decay
        print(f"Noise Decay Effect: {decay_effect:+.2f} (no decay - with decay)")
        if decay_effect > 0:
            print("  → Noise decay HURTS performance (noise helps exploration)")
        else:
            print("  → Noise decay HELPS performance")
    
    # Find optimal noise level
    sigma_results = []
    for name, summary in results.items():
        if name.startswith('sigma_') and 'final_avg_return' in summary:
            sigma = summary['dp_noise_std']
            ret = summary['final_avg_return']
            sigma_results.append((sigma, ret, name))
    
    if sigma_results:
        sigma_results.sort(key=lambda x: x[0])
        print("\nPerformance vs Noise Level:")
        for sigma, ret, name in sigma_results:
            print(f"  sigma={sigma}: return={ret:.2f}")
        
        best_sigma = max(sigma_results, key=lambda x: x[1])
        print(f"\n  → Best noise level: sigma={best_sigma[0]} (return={best_sigma[1]:.2f})")


def main():
    parser = argparse.ArgumentParser(description='Run VFL-SAC-New Ablation Study')
    
    parser.add_argument('--ablations', type=str, nargs='+',
                        default=['baseline', 'with_noise_decay',
                                'sigma_0.0', 'sigma_0.05', 'sigma_0.15',
                                'sigma_0.2', 'sigma_0.25', 'sigma_0.5'],
                        help='List of ablation experiments to run')
    parser.add_argument('--episodes', type=int, default=2500,
                        help='Number of training episodes per experiment')
    parser.add_argument('--output-dir', type=str, default='experiments/ablation',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cpu/cuda/auto)')
    parser.add_argument('--no-fixed-price', action='store_true',
                        help='Skip fixed price baseline evaluation')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Create experiment directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = f"{args.output_dir}_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Experiment directory: {exp_dir}")
    
    # Save experiment info
    exp_info = {
        'timestamp': timestamp,
        'ablations': args.ablations,
        'episodes': args.episodes,
        'device': device,
        'method': 'VFL-SAC-New (Q-value fusion)'
    }
    with open(os.path.join(exp_dir, 'experiment_info.json'), 'w') as f:
        json.dump(exp_info, f, indent=2)
    
    # Run ablations
    results = run_all_ablations(
        ablation_names=args.ablations,
        num_episodes=args.episodes,
        exp_dir=exp_dir,
        device=device,
        run_fixed_price=not args.no_fixed_price
    )
    
    print(f"\nAll ablation experiments completed!")
    print(f"Results saved to: {exp_dir}")


if __name__ == '__main__':
    main()
