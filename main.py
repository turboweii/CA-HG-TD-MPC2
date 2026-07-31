"""
FL-SAC: Federated Learning with Soft Actor-Critic
for Power Grid and Traffic Network Coupling Optimization

Main training script.
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from datetime import datetime
import json

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer import SACTrainer


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_experiment(config: dict, experiment_name: str = None) -> str:
    """
    Setup experiment directory.
    
    Args:
        config: Configuration dictionary
        experiment_name: Optional experiment name
        
    Returns:
        Path to experiment directory
    """
    # Create experiments directory
    exp_base = "experiments"
    os.makedirs(exp_base, exist_ok=True)
    
    # Generate experiment name
    if experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"fl_sac_{timestamp}"
    
    exp_dir = os.path.join(exp_base, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(exp_dir, "config.yaml")
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Experiment directory: {exp_dir}")
    return exp_dir


def print_config(config: dict) -> None:
    """Print configuration summary"""
    print("\n" + "=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    
    print("\nSystem Parameters:")
    sys_config = config.get('system', {})
    print(f"  Base MVA: {sys_config.get('base_mva', 10.0)}")
    print(f"  Base kV: {sys_config.get('base_kv', 12.66)}")
    print(f"  Base Price: ${sys_config.get('base_price', 150.0)}/MWh")
    
    print("\nSAC Hyperparameters:")
    sac_config = config.get('sac', {})
    print(f"  Actor LR: {sac_config.get('actor_lr', 3e-4)}")
    print(f"  Critic LR: {sac_config.get('critic_lr', 3e-4)}")
    print(f"  Gamma: {sac_config.get('gamma', 0.99)}")
    print(f"  Tau: {sac_config.get('tau', 0.005)}")
    print(f"  Hidden Dims: {sac_config.get('hidden_dims', [256, 256])}")
    
    print("\nTraining Parameters:")
    train_config = config.get('training', {})
    print(f"  Total Episodes: {train_config.get('total_episodes', 1500)}")
    print(f"  Episode Length: {train_config.get('episode_length', 24)}")
    print(f"  Batch Size: {train_config.get('batch_size', 32)}")
    print(f"  Replay Buffer Size: {train_config.get('replay_buffer_size', 100000)}")
    print(f"  Warmup Steps: {train_config.get('warmup_steps', 10000)}")
    print(f"  Gradient Steps/Env Step: {train_config.get('gradient_steps_per_env_step', 2)}")
    
    print("\nFederated Learning Parameters:")
    fed_config = config.get('federated', {})
    print(f"  DP Noise Std: {fed_config.get('dp_noise_std', 1.0)}")
    print(f"  EMA Rho: {fed_config.get('ema_rho', 0.02)}")
    print(f"  Stop Gradient: {fed_config.get('use_stop_gradient', False)}")
    
    print("\nAction Space:")
    action_config = config.get('action', {})
    print(f"  Price Offset: [{action_config.get('price_offset_min', -10)}, "
          f"{action_config.get('price_offset_max', 10)}] $/MWh")
    print(f"  Toll: [{action_config.get('toll_min', 0)}, "
          f"{action_config.get('toll_max', 5)}] $")
    
    print("\nReward Parameters:")
    reward_config = config.get('reward', {})
    print(f"  e_bar: {reward_config.get('e_bar', 0.05)} MWh/vehicle")
    print(f"  Congestion Weight (mu): ${reward_config.get('mu', 15.0)}/hour")
    print(f"  Carbon Price: ${reward_config.get('carbon_price', 100.0)}/ton")
    
    print("=" * 60 + "\n")


def train(config: dict, exp_dir: str, device: str = 'cpu') -> None:
    """
    Main training function.
    
    Args:
        config: Configuration dictionary
        exp_dir: Experiment directory
        device: Compute device
    """
    print("Initializing environment...")
    env = CoupledEnvironment("data", config)
    
    print(f"\nEnvironment Info:")
    print(f"  PDN Observation Dim: {env.get_pdn_observation_dim()}")
    print(f"  TN Observation Dim: {env.get_tn_observation_dim()}")
    print(f"  PDN Action Dim: {env.get_pdn_action_dim()}")
    print(f"  TN Action Dim: {env.get_tn_action_dim()}")
    
    print("\nInitializing trainer...")
    trainer = SACTrainer(
        env=env,
        config=config,
        device=device,
        log_dir=exp_dir
    )
    
    print("\nStarting training...")
    training_info = trainer.train(
        eval_interval=10,
        save_interval=100,
        verbose=True
    )
    
    # Save final checkpoint
    final_path = os.path.join(exp_dir, "final_checkpoint.pt")
    trainer.save_checkpoint(final_path)
    
    # Save training history
    history_path = os.path.join(exp_dir, "training_history.json")
    
    # Convert training info to JSON-serializable format
    serializable_info = []
    for info in training_info:
        serializable_entry = {}
        for key, value in info.items():
            if isinstance(value, np.ndarray):
                serializable_entry[key] = value.tolist()
            elif isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], np.floating):
                serializable_entry[key] = [float(v) for v in value]
            elif isinstance(value, np.floating):
                serializable_entry[key] = float(value)
            elif key == 'rewards':
                serializable_entry[key] = [float(r) for r in value]
            else:
                serializable_entry[key] = value
        serializable_info.append(serializable_entry)
    
    with open(history_path, 'w') as f:
        json.dump(serializable_info, f, indent=2)
    
    print(f"\nTraining complete!")
    print(f"Final checkpoint saved to: {final_path}")
    print(f"Training history saved to: {history_path}")
    
    # Print final evaluation
    print("\nFinal Evaluation:")
    eval_info = trainer.evaluate(num_episodes=5)
    print(f"  Average Episode Return: {eval_info['episode_return']:.2f}")
    print(f"  Average Reward: {eval_info['avg_reward']:.4f}")
    print(f"  Reward Std: {eval_info['std_reward']:.4f}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="FL-SAC: Federated Learning for Power-Traffic Coupling"
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda"],
        help="Compute device"
    )
    parser.add_argument(
        "--exp-name", type=str, default=None,
        help="Experiment name (auto-generated if not provided)"
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Override number of training episodes"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Check CUDA availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"
    
    # Load configuration
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        print(f"Config file not found: {args.config}")
        print("Using default configuration")
        config = {}
    
    # Override episodes if specified
    if args.episodes is not None:
        if 'training' not in config:
            config['training'] = {}
        config['training']['total_episodes'] = args.episodes
    
    # Print configuration
    print_config(config)
    
    # Setup experiment
    exp_dir = setup_experiment(config, args.exp_name)
    
    # Run training
    train(config, exp_dir, args.device)


if __name__ == "__main__":
    main()
