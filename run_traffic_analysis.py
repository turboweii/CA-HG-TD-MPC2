"""
Traffic Analysis — Strategy B

Train VFL-SAC-New with enhanced traffic control parameters
(λ=0.3, top_k=10, toll_max=8), then run three comparison scenarios
and generate traffic flow distribution figures.

All outputs go to  experiments/traffic_analysis/  so nothing from the
original comparison_final experiments is overwritten.

Usage:
  python run_traffic_analysis.py --device cuda
  python run_traffic_analysis.py --device cuda --skip-train   # reuse checkpoint
"""

import argparse
import os
import json
import yaml
import numpy as np
import torch
from datetime import datetime

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew

# Reuse comparison logic from run_traffic_comparison.py
from run_traffic_comparison import (
    run_scenario,
    plot_comparison,
    plot_single,
    print_summary,
)


def convert_to_serializable(obj):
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
    return str(obj)


def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ==================================================================
# Training
# ==================================================================
def train_vfl_sac_new(env, config, exp_dir, device, episodes=None):
    """Train VFL-SAC-New and save checkpoint + history."""
    os.makedirs(exp_dir, exist_ok=True)

    if episodes is None:
        episodes = config.get('training', {}).get('total_episodes', 1500)

    trainer = SACTrainerNew(env, config, device=device, log_dir=exp_dir)

    print(f'\nTraining VFL-SAC-New for {episodes} episodes …')
    history = trainer.train(num_episodes=episodes, save_interval=100)

    # Save final checkpoint
    ckpt_path = os.path.join(exp_dir, 'final_checkpoint.pt')
    trainer.save_checkpoint(ckpt_path)
    print(f'Checkpoint saved: {ckpt_path}')

    # Save training history
    hist_path = os.path.join(exp_dir, 'training_history.json')
    with open(hist_path, 'w') as f:
        json.dump(convert_to_serializable(history), f, indent=2)

    return trainer


def load_trained_model(env, config, exp_dir, device):
    """Load an already-trained checkpoint."""
    trainer = SACTrainerNew(env, config, device=device)
    ckpt_path = os.path.join(exp_dir, 'final_checkpoint.pt')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    trainer.pdn_actor.load_state_dict(ckpt['pdn_actor'])
    trainer.tn_actor.load_state_dict(ckpt['tn_actor'])
    trainer.coordinator.q_network.load_state_dict(ckpt['q_network'])
    trainer.coordinator.target_q_network.load_state_dict(
        ckpt['target_q_network'])
    if 'obs_normalizer' in ckpt:
        trainer.obs_normalizer.set_state(ckpt['obs_normalizer'])
    if 'reward_scaler' in ckpt:
        trainer.reward_scaler.set_state(ckpt['reward_scaler'])

    trainer.pdn_actor.eval()
    trainer.tn_actor.eval()
    print(f'Loaded checkpoint: {ckpt_path}')
    return trainer


# ==================================================================
# Main
# ==================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Strategy B: train with enhanced traffic params + compare')
    parser.add_argument('--config', type=str,
                        default='config/traffic_analysis_config.yaml')
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--exp-dir', type=str,
                        default='experiments/traffic_analysis/vfl_new')
    parser.add_argument('--output-dir', type=str,
                        default='results/traffic_analysis')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Override total_episodes from config')
    parser.add_argument('--skip-train', action='store_true',
                        help='Skip training, load existing checkpoint')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Config ----
    print(f'Config : {args.config}')
    config = load_config(args.config)

    # ---- Environment ----
    print(f'Data   : {args.data_dir}')
    env = CoupledEnvironment(args.data_dir, config)

    # Verify toll link count
    num_toll = len(env.data_loader.toll_link_ids)
    print(f'Toll links (directed): {num_toll}  '
          f'(top_k = {config["traffic"].get("toll_top_k", 5)})')
    print(f'TN action dim: {env.get_tn_action_dim()}')

    # ---- Train or Load ----
    if args.skip_train:
        print('\n-- Skipping training, loading checkpoint --')
        trainer = load_trained_model(
            env, config, args.exp_dir, args.device)
    else:
        # Save config alongside checkpoint
        os.makedirs(args.exp_dir, exist_ok=True)
        with open(os.path.join(args.exp_dir, 'config.yaml'), 'w') as f:
            yaml.dump(config, f)

        trainer = train_vfl_sac_new(
            env, config, args.exp_dir, args.device,
            episodes=args.episodes)
        # Switch to eval mode after training
        trainer.pdn_actor.eval()
        trainer.tn_actor.eval()

    # ---- Comparison scenarios ----
    e_bar = config.get('reward', {}).get('e_bar', 0.05)
    dl = env.data_loader

    print('\nRunning scenario (a) VFL-SAC Optimized …')
    data_vfl = run_scenario(trainer, env, mode='vfl')

    print('Running scenario (b) No Optimization (Baseline) …')
    data_base = run_scenario(trainer, env, mode='baseline')

    print('Running scenario (c) Optimized Price, No Toll …')
    data_notoll = run_scenario(trainer, env, mode='no_toll')

    # ---- Save raw data ----
    for tag, d in [('vfl', data_vfl), ('baseline', data_base),
                   ('no_toll', data_notoll)]:
        np.savez(os.path.join(args.output_dir, f'{tag}_flows.npz'),
                 link_flows=d['link_flows'],
                 charging_demand=d['charging_demand'])
    print('Raw flow data saved.')

    # ---- Plots ----
    print('\nGenerating plots …')
    plot_comparison(
        data_vfl, data_base, data_notoll, dl,
        os.path.join(args.output_dir, 'traffic_comparison.png'),
        e_bar=e_bar)

    plot_single(data_vfl, dl,
                os.path.join(args.output_dir, 'flow_vfl_sac.png'),
                'VFL-SAC Optimized (24 h avg)', e_bar=e_bar)
    plot_single(data_base, dl,
                os.path.join(args.output_dir, 'flow_baseline.png'),
                'No Optimization — Baseline (24 h avg)', e_bar=e_bar)
    plot_single(data_notoll, dl,
                os.path.join(args.output_dir, 'flow_no_toll.png'),
                'Optimized Price, No Toll (24 h avg)', e_bar=e_bar)

    # ---- Summary ----
    print('\n' + '=' * 60)
    print('Traffic Analysis (Strategy B) Summary')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  λ_cost = {config["traffic"]["lambda_cost"]}, '
          f'λ_time = {config["traffic"]["lambda_time"]}')
    print(f'  toll_top_k = {config["traffic"].get("toll_top_k", 5)}, '
          f'toll_max = {config["action"]["toll_max"]}')
    print_summary('VFL-SAC', data_vfl, dl, e_bar)
    print_summary('Baseline', data_base, dl, e_bar)
    print_summary('No Toll', data_notoll, dl, e_bar)
    print('=' * 60)
    print(f'\nAll outputs: {args.output_dir}')
    print(f'Checkpoint:  {args.exp_dir}')


if __name__ == '__main__':
    main()
