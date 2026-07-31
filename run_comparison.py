"""
Run comparison experiments for FL-SAC paper.

Compares four methods:
1. VFL-SAC: Vertical Federated Learning with privacy protection (embedding fusion)
2. VFL-SAC-New: VFL with Q-value fusion (improved privacy-utility trade-off)
3. CTDE-SAC: Centralized Training Decentralized Execution (performance upper bound)
4. Independent-SAC: Decoupled operation (no cooperation)
"""

import argparse
import os
import json
import yaml
import numpy as np
from datetime import datetime

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer import SACTrainer
from src.training.sac_trainer_new import SACTrainerNew
from src.training.ctde_trainer import CTDESACTrainer
from src.training.ctde_td3_trainer import CTDETD3Trainer
from src.training.ctde_ddpg_trainer import CTDEDDPGTrainer
from src.training.ctde_ppo_trainer import CTDEPPOTrainer
from src.training.independent_trainer import IndependentSACTrainer


def convert_to_serializable(obj):
    """
    Convert object to JSON-serializable format.
    Handles numpy types, nested lists/dicts, and removes circular references.
    """
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        # Skip non-serializable objects
        return str(obj)


def load_config(config_path: str = 'config/config.yaml') -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_vfl_sac(env, config, exp_dir, episodes, device):
    """Run VFL-SAC experiment"""
    print("\n" + "="*60)
    print("Running VFL-SAC (Federated Learning with Privacy)")
    print("="*60)
    
    trainer = SACTrainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes, save_interval=999999)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history (convert to serializable format)
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_ctde_sac(env, config, exp_dir, episodes, device):
    """Run CTDE-SAC experiment"""
    print("\n" + "="*60)
    print("Running CTDE-SAC (Centralized Critic - No Privacy)")
    print("="*60)
    
    trainer = CTDESACTrainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history (convert to serializable format)
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_independent_sac(env, config, exp_dir, episodes, device):
    """Run Independent-SAC experiment"""
    print("\n" + "="*60)
    print("Running Independent-SAC (Decoupled Operation)")
    print("="*60)
    
    trainer = IndependentSACTrainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history (convert to serializable format)
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_ctde_td3(env, config, exp_dir, episodes, device):
    """Run CTDE-TD3 experiment"""
    print("\n" + "="*60)
    print("Running CTDE-TD3 (Deterministic Policy, Twin Q, Delayed Update)")
    print("="*60)
    
    trainer = CTDETD3Trainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_ctde_ddpg(env, config, exp_dir, episodes, device):
    """Run CTDE-DDPG experiment"""
    print("\n" + "="*60)
    print("Running CTDE-DDPG (MADDPG-style, Single Q, No Delay)")
    print("="*60)
    
    trainer = CTDEDDPGTrainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_ctde_ppo(env, config, exp_dir, episodes, device):
    """Run CTDE-PPO experiment"""
    print("\n" + "="*60)
    print("Running CTDE-PPO (MAPPO-style, On-Policy, Clipped Surrogate)")
    print("="*60)
    
    trainer = CTDEPPOTrainer(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def run_vfl_sac_new(env, config, exp_dir, episodes, device):
    """Run VFL-SAC-New experiment (Q-value fusion)"""
    print("\n" + "="*60)
    print("Running VFL-SAC-New (Q-Value Fusion with Privacy)")
    print("="*60)
    
    trainer = SACTrainerNew(env, config, device=device, log_dir=exp_dir)
    history = trainer.train(num_episodes=episodes, save_interval=999999)
    
    # Save final checkpoint
    trainer.save_checkpoint(os.path.join(exp_dir, 'final_checkpoint.pt'))
    
    # Save training history (convert to serializable format)
    serializable_history = convert_to_serializable(history)
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(serializable_history, f, indent=2)
    
    return history


def compare_results(results: dict, output_dir: str):
    """Compare and summarize results from all methods"""
    print("\n" + "="*60)
    print("Comparison Summary")
    print("="*60)
    
    summary = {}
    
    for method, history in results.items():
        if history is None:
            continue
        
        returns = [ep['episode_return'] for ep in history]
        
        # Get last 10% episodes for final performance
        final_n = max(10, len(returns) // 10)
        final_returns = returns[-final_n:]
        
        summary[method] = {
            'final_avg_return': np.mean(final_returns),
            'final_std_return': np.std(final_returns),
            'max_return': np.max(returns),
            'first_10_avg': np.mean(returns[:10]),
            'improvement': np.mean(final_returns) - np.mean(returns[:10])
        }
        
        print(f"\n{method}:")
        print(f"  Final Avg Return (last {final_n} eps): {summary[method]['final_avg_return']:.2f} ± {summary[method]['final_std_return']:.2f}")
        print(f"  Max Return: {summary[method]['max_return']:.2f}")
        print(f"  Improvement: {summary[method]['improvement']:+.2f}")
    
    # Compare with CTDE as upper bound
    if 'CTDE-SAC' in summary and 'VFL-SAC' in summary:
        ctde_perf = summary['CTDE-SAC']['final_avg_return']
        vfl_perf = summary['VFL-SAC']['final_avg_return']
        gap = (ctde_perf - vfl_perf) / abs(ctde_perf) * 100 if ctde_perf != 0 else 0
        print(f"\nVFL-SAC vs CTDE-SAC gap: {gap:.2f}%")
    
    if 'CTDE-SAC' in summary and 'VFL-SAC-New' in summary:
        ctde_perf = summary['CTDE-SAC']['final_avg_return']
        vfl_new_perf = summary['VFL-SAC-New']['final_avg_return']
        gap = (ctde_perf - vfl_new_perf) / abs(ctde_perf) * 100 if ctde_perf != 0 else 0
        print(f"VFL-SAC-New vs CTDE-SAC gap: {gap:.2f}%")
    
    if 'VFL-SAC' in summary and 'VFL-SAC-New' in summary:
        vfl_perf = summary['VFL-SAC']['final_avg_return']
        vfl_new_perf = summary['VFL-SAC-New']['final_avg_return']
        improvement = (vfl_new_perf - vfl_perf) / abs(vfl_perf) * 100 if vfl_perf != 0 else 0
        print(f"VFL-SAC-New vs VFL-SAC improvement: {improvement:+.2f}%")
    
    if 'Independent-SAC' in summary and 'VFL-SAC' in summary:
        ind_perf = summary['Independent-SAC']['final_avg_return']
        vfl_perf = summary['VFL-SAC']['final_avg_return']
        improvement = (vfl_perf - ind_perf) / abs(ind_perf) * 100 if ind_perf != 0 else 0
        print(f"VFL-SAC vs Independent-SAC improvement: {improvement:.2f}%")
    
    # Save summary
    with open(os.path.join(output_dir, 'comparison_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary saved to {output_dir}/comparison_summary.json")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='Run comparison experiments')
    parser.add_argument('--episodes', type=int, default=500,
                        help='Number of training episodes per method')
    parser.add_argument('--methods', nargs='+', 
                        default=['vfl', 'ctde', 'independent'],
                        choices=['vfl', 'vfl_new', 'ctde', 'ctde_td3', 'ctde_ddpg', 'ctde_ppo',
                                 'independent', 'all'],
                        help='Methods to run (vfl_new = Q-value fusion, ctde_td3/ddpg/ppo = CTDE baselines)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for training')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Path to config file')
    parser.add_argument('--output-dir', type=str, default='experiments',
                        help='Output directory for results')
    parser.add_argument('--suffix', type=str, default='',
                        help='Suffix for experiment names')
    parser.add_argument('--warmup', type=int, default=None,
                        help='Override training.warmup_steps (useful for short runs)')
    parser.add_argument('--elasticity', action='store_true',
                        help='Enable demand elasticity (charging price -> EV demand coupling)')
    parser.add_argument('--ev-elasticity', type=float, default=None,
                        help='Override EV price elasticity (more negative = stronger coupling)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Update episodes in config
    config['training']['episodes'] = args.episodes
    if args.warmup is not None:
        config['training']['warmup_steps'] = args.warmup
    if args.elasticity:
        config.setdefault('demand_elasticity', {})['enable'] = True
        if args.ev_elasticity is not None:
            config['demand_elasticity']['ev_price_elasticity'] = args.ev_elasticity
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_dir = os.path.join(args.output_dir, f'comparison_{timestamp}{args.suffix}')
    os.makedirs(base_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(base_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # Determine methods to run
    if 'all' in args.methods:
        methods = ['vfl', 'vfl_new', 'ctde', 'ctde_td3', 'ctde_ddpg', 'ctde_ppo', 'independent']
    else:
        methods = args.methods
    
    print(f"\n{'='*60}")
    print("FL-SAC Comparison Experiments")
    print(f"{'='*60}")
    print(f"Methods: {methods}")
    print(f"Episodes per method: {args.episodes}")
    print(f"Device: {args.device}")
    print(f"Output directory: {base_dir}")
    print(f"{'='*60}")
    
    results = {}
    
    # Run experiments
    for method in methods:
        # Create environment (fresh for each method)
        print(f"\nInitializing environment for {method}...")
        env = CoupledEnvironment('data', config)
        
        # Create method directory
        method_dir = os.path.join(base_dir, method)
        os.makedirs(method_dir, exist_ok=True)
        
        if method == 'vfl':
            results['VFL-SAC'] = run_vfl_sac(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'vfl_new':
            results['VFL-SAC-New'] = run_vfl_sac_new(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'ctde':
            results['CTDE-SAC'] = run_ctde_sac(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'ctde_td3':
            results['CTDE-TD3'] = run_ctde_td3(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'ctde_ddpg':
            results['CTDE-DDPG'] = run_ctde_ddpg(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'ctde_ppo':
            results['CTDE-PPO'] = run_ctde_ppo(
                env, config, method_dir, args.episodes, args.device
            )
        elif method == 'independent':
            results['Independent-SAC'] = run_independent_sac(
                env, config, method_dir, args.episodes, args.device
            )
    
    # Compare results
    compare_results(results, base_dir)
    
    print(f"\n{'='*60}")
    print("All experiments completed!")
    print(f"Results saved to: {base_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
