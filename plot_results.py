"""
Plot training results from FL-SAC experiments.
Saves figures to the results/ directory.
"""

import json
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (12, 8)


def load_training_history(exp_dir: str) -> list:
    """Load training history from experiment directory"""
    history_path = os.path.join(exp_dir, 'training_history.json')
    if not os.path.exists(history_path):
        raise FileNotFoundError(f"Training history not found: {history_path}")
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    return history


def plot_training_curves(history: list, save_dir: str, exp_name: str):
    """Plot and save training curves"""
    
    episodes = range(1, len(history) + 1)
    
    # Extract data
    returns = [ep['episode_return'] for ep in history]
    avg_rewards = [ep['avg_reward'] for ep in history]
    
    # Extract losses (after warmup)
    critic_losses = []
    actor_losses = []
    alphas = []
    
    for ep in history:
        if ep.get('avg_critic_loss', 0) > 0:
            critic_losses.append(ep['avg_critic_loss'])
            actor_losses.append(ep['avg_actor_loss'])
            alphas.append(ep['avg_alpha'])
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Episode Return
    ax1 = axes[0, 0]
    ax1.plot(episodes, returns, 'b-', alpha=0.3, label='Raw')
    # Moving average
    window = min(50, len(returns) // 10 + 1)
    if window > 1:
        returns_smooth = np.convolve(returns, np.ones(window)/window, mode='valid')
        ax1.plot(range(window, len(returns) + 1), returns_smooth, 'b-', linewidth=2, label=f'MA({window})')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Episode Return ($)')
    ax1.set_title('Training Return')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Average Reward per Step
    ax2 = axes[0, 1]
    ax2.plot(episodes, avg_rewards, 'g-', alpha=0.3, label='Raw')
    if window > 1:
        rewards_smooth = np.convolve(avg_rewards, np.ones(window)/window, mode='valid')
        ax2.plot(range(window, len(avg_rewards) + 1), rewards_smooth, 'g-', linewidth=2, label=f'MA({window})')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Average Reward ($/step)')
    ax2.set_title('Average Reward per Step')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Critic Loss
    ax3 = axes[1, 0]
    if critic_losses:
        loss_episodes = range(len(history) - len(critic_losses) + 1, len(history) + 1)
        ax3.plot(loss_episodes, critic_losses, 'r-', alpha=0.5)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Critic Loss')
        ax3.set_title('Critic Loss (after warmup)')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No loss data\n(still in warmup)', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Critic Loss')
    
    # 4. Actor Loss / Alpha
    ax4 = axes[1, 1]
    if actor_losses:
        loss_episodes = range(len(history) - len(actor_losses) + 1, len(history) + 1)
        ax4.plot(loss_episodes, actor_losses, 'purple', alpha=0.5, label='Actor Loss')
        ax4_twin = ax4.twinx()
        ax4_twin.plot(loss_episodes, alphas, 'orange', alpha=0.5, label='Alpha')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Actor Loss', color='purple')
        ax4_twin.set_ylabel('Alpha (temperature)', color='orange')
        ax4.set_title('Actor Loss & Temperature')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No loss data\n(still in warmup)', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Actor Loss & Alpha')
    
    plt.suptitle(f'FL-SAC Training Results: {exp_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(save_dir, f'{exp_name}_training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()
    
    return save_path


def plot_reward_distribution(history: list, save_dir: str, exp_name: str):
    """Plot reward distribution over training"""
    
    # Get rewards from first, middle, and last episodes
    n = len(history)
    indices = [0, n//4, n//2, 3*n//4, n-1]
    indices = [i for i in indices if i < n]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, idx in enumerate(indices):
        rewards = history[idx]['rewards']
        ax.hist(rewards, bins=20, alpha=0.5, label=f'Episode {idx+1}')
    
    ax.set_xlabel('Step Reward ($)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Reward Distribution Over Training: {exp_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = os.path.join(save_dir, f'{exp_name}_reward_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()
    
    return save_path


def plot_reward_components(history: list, save_dir: str, exp_name: str):
    """Plot reward components over training"""
    
    # Check if reward components data exists
    if 'total_charging_revenue' not in history[0]:
        print(f"No reward components data for {exp_name}")
        return None
    
    episodes = range(1, len(history) + 1)
    
    # Extract components
    charging_revenue = [ep.get('total_charging_revenue', 0) for ep in history]
    local_gen_cost = [ep.get('total_local_gen_cost', 0) for ep in history]
    grid_purchase_cost = [ep.get('total_grid_purchase_cost', 0) for ep in history]
    congestion_cost = [ep.get('total_congestion_cost', 0) for ep in history]
    carbon_cost = [ep.get('total_carbon_cost', 0) for ep in history]
    
    # Moving average window
    window = min(50, len(history) // 10 + 1)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # 1. Charging Revenue
    ax = axes[0, 0]
    ax.plot(episodes, charging_revenue, 'g-', alpha=0.3)
    if window > 1:
        smooth = np.convolve(charging_revenue, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(charging_revenue) + 1), smooth, 'g-', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Charging Revenue ($)')
    ax.set_title('Charging Revenue')
    ax.grid(True, alpha=0.3)
    
    # 2. Local Generation Cost
    ax = axes[0, 1]
    ax.plot(episodes, local_gen_cost, 'r-', alpha=0.3)
    if window > 1:
        smooth = np.convolve(local_gen_cost, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(local_gen_cost) + 1), smooth, 'r-', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Local Gen Cost ($)')
    ax.set_title('Local Generation Cost')
    ax.grid(True, alpha=0.3)
    
    # 3. Grid Purchase Cost
    ax = axes[0, 2]
    ax.plot(episodes, grid_purchase_cost, 'orange', alpha=0.3)
    if window > 1:
        smooth = np.convolve(grid_purchase_cost, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(grid_purchase_cost) + 1), smooth, 'orange', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Grid Purchase Cost ($)')
    ax.set_title('Grid Purchase Cost')
    ax.grid(True, alpha=0.3)
    
    # 4. Congestion Cost
    ax = axes[1, 0]
    ax.plot(episodes, congestion_cost, 'purple', alpha=0.3)
    if window > 1:
        smooth = np.convolve(congestion_cost, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(congestion_cost) + 1), smooth, 'purple', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Congestion Cost ($)')
    ax.set_title('Congestion Cost')
    ax.grid(True, alpha=0.3)
    
    # 5. Carbon Cost
    ax = axes[1, 1]
    ax.plot(episodes, carbon_cost, 'brown', alpha=0.3)
    if window > 1:
        smooth = np.convolve(carbon_cost, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(carbon_cost) + 1), smooth, 'brown', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Carbon Cost ($)')
    ax.set_title('Carbon Cost')
    ax.grid(True, alpha=0.3)
    
    # 6. Stacked area chart of all costs
    ax = axes[1, 2]
    ax.stackplot(episodes, 
                 local_gen_cost, grid_purchase_cost, congestion_cost, carbon_cost,
                 labels=['Local Gen', 'Grid Purchase', 'Congestion', 'Carbon'],
                 alpha=0.7)
    ax.plot(episodes, charging_revenue, 'g-', linewidth=2, label='Revenue')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cost/Revenue ($)')
    ax.set_title('Cost Breakdown vs Revenue')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Reward Components Over Training: {exp_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f'{exp_name}_reward_components.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()
    
    return save_path


def plot_voltage_profile(history: list, save_dir: str, exp_name: str):
    """Plot voltage profile over training"""
    
    if 'avg_voltage' not in history[0]:
        print(f"No voltage data for {exp_name}")
        return None
    
    episodes = range(1, len(history) + 1)
    
    avg_voltage = [ep.get('avg_voltage', 1.0) for ep in history]
    min_voltage = [ep.get('min_voltage_episode', 1.0) for ep in history]
    max_voltage = [ep.get('max_voltage_episode', 1.0) for ep in history]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.fill_between(episodes, min_voltage, max_voltage, alpha=0.3, label='Min-Max Range')
    ax.plot(episodes, avg_voltage, 'b-', linewidth=1.5, label='Average')
    ax.axhline(y=0.95, color='r', linestyle='--', label='V_min (0.95)')
    ax.axhline(y=1.05, color='r', linestyle='--', label='V_max (1.05)')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Voltage (p.u.)')
    ax.set_title(f'Voltage Profile Over Training: {exp_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.9, 1.1])
    
    save_path = os.path.join(save_dir, f'{exp_name}_voltage_profile.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()
    
    return save_path


def print_summary(history: list, exp_name: str):
    """Print training summary statistics"""
    
    returns = [ep['episode_return'] for ep in history]
    avg_rewards = [ep['avg_reward'] for ep in history]
    
    print(f"\n{'='*60}")
    print(f"Training Summary: {exp_name}")
    print(f"{'='*60}")
    print(f"Total Episodes: {len(history)}")
    print(f"\nEpisode Return:")
    print(f"  First 10 avg:  {np.mean(returns[:10]):.2f}")
    print(f"  Last 10 avg:   {np.mean(returns[-10:]):.2f}")
    print(f"  Max:           {np.max(returns):.2f}")
    print(f"  Min:           {np.min(returns):.2f}")
    print(f"  Overall avg:   {np.mean(returns):.2f}")
    
    print(f"\nAverage Reward per Step:")
    print(f"  First 10 avg:  {np.mean(avg_rewards[:10]):.4f}")
    print(f"  Last 10 avg:   {np.mean(avg_rewards[-10:]):.4f}")
    print(f"  Max:           {np.max(avg_rewards):.4f}")
    print(f"  Min:           {np.min(avg_rewards):.4f}")
    
    # Check if learning occurred
    improvement = np.mean(returns[-10:]) - np.mean(returns[:10])
    print(f"\nImprovement (last 10 - first 10): {improvement:+.2f}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Plot FL-SAC training results')
    parser.add_argument('--exp', type=str, default='experiment_v2',
                        help='Experiment name (folder name in experiments/)')
    parser.add_argument('--all', action='store_true',
                        help='Plot all experiments')
    args = parser.parse_args()
    
    # Create results directory
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    experiments_dir = 'experiments'
    
    if args.all:
        # Plot all experiments
        exp_names = [d for d in os.listdir(experiments_dir) 
                     if os.path.isdir(os.path.join(experiments_dir, d))]
    else:
        exp_names = [args.exp]
    
    for exp_name in exp_names:
        exp_dir = os.path.join(experiments_dir, exp_name)
        history_path = os.path.join(exp_dir, 'training_history.json')
        
        if not os.path.exists(history_path):
            print(f"Skipping {exp_name}: no training_history.json found")
            continue
        
        print(f"\nProcessing: {exp_name}")
        
        try:
            history = load_training_history(exp_dir)
            
            # Print summary
            print_summary(history, exp_name)
            
            # Plot curves
            plot_training_curves(history, results_dir, exp_name)
            plot_reward_distribution(history, results_dir, exp_name)
            
            # Plot new reward components (if data exists)
            plot_reward_components(history, results_dir, exp_name)
            plot_voltage_profile(history, results_dir, exp_name)
            
        except Exception as e:
            print(f"Error processing {exp_name}: {e}")
    
    print(f"\nAll plots saved to: {results_dir}/")


if __name__ == '__main__':
    main()
