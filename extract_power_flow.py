"""
Extract Power Flow Results from Trained VFL-SAC-New Model

This script:
1. Loads a trained VFL-SAC-New checkpoint
2. Runs one episode (24 hours / 96 time steps)
3. Records voltage and branch current at each time step
4. Generates 3D visualization plots
"""

import argparse
import os
import json
import yaml
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import torch

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def extract_power_flow_data(trainer, env, num_steps=96):
    """
    Run one episode and extract power flow data at each time step.
    
    Returns:
        dict with voltage_history, current_history, etc.
    """
    # Reset environment
    pdn_obs, tn_obs = env.reset()
    
    # Normalize observations
    pdn_obs_norm, tn_obs_norm = trainer._normalize_observations(pdn_obs, tn_obs, update=False)
    
    # Storage for power flow data
    voltage_history = []  # (num_steps, num_nodes)
    current_history = []  # (num_steps, num_branches)
    p_flow_history = []   # (num_steps, num_branches) - active power flow
    q_flow_history = []   # (num_steps, num_branches) - reactive power flow
    p_loss_history = []   # (num_steps, num_branches) - power loss
    
    # Additional info
    time_steps = []
    rewards = []
    ev_loads = []
    total_loads = []
    
    print(f"Extracting power flow data for {num_steps} time steps...")
    
    for step in range(num_steps):
        # Get action from trained policy (deterministic for evaluation)
        pdn_action, tn_action = trainer._get_action(
            pdn_obs_norm, tn_obs_norm, deterministic=True
        )
        
        # Step environment
        next_pdn_obs, next_tn_obs, reward, done, info = env.step(pdn_action, tn_action)
        
        # Extract power flow results from power grid
        power_grid = env.power_grid
        current_state = power_grid.current_state
        
        if current_state is not None:
            # Voltage at all nodes (per-unit)
            voltage_history.append(current_state.voltage.copy())
            
            # Branch flow results
            if current_state.branch_flow is not None:
                branch_flow = current_state.branch_flow
                current_history.append(branch_flow.i_mag.copy())  # Current (kA)
                p_flow_history.append(branch_flow.p_flow.copy())  # Active power (MW)
                q_flow_history.append(branch_flow.q_flow.copy())  # Reactive power (MVar)
                p_loss_history.append(branch_flow.p_loss.copy())  # Power loss (MW)
            else:
                # Fallback if branch flow not available
                num_branches = power_grid.num_branches
                current_history.append(np.zeros(num_branches))
                p_flow_history.append(np.zeros(num_branches))
                q_flow_history.append(np.zeros(num_branches))
                p_loss_history.append(np.zeros(num_branches))
        
        time_steps.append(step)
        rewards.append(reward)
        ev_loads.append(info.get('total_ev_load', 0))
        total_loads.append(info.get('total_household_load', 0) + info.get('total_ev_load', 0))
        
        # Update observations
        next_pdn_obs_norm, next_tn_obs_norm = trainer._normalize_observations(
            next_pdn_obs, next_tn_obs, update=False
        )
        pdn_obs_norm = next_pdn_obs_norm
        tn_obs_norm = next_tn_obs_norm
        
        if done:
            break
    
    # Convert to numpy arrays
    voltage_history = np.array(voltage_history)  # (num_steps, num_nodes)
    current_history = np.array(current_history)  # (num_steps, num_branches)
    p_flow_history = np.array(p_flow_history)
    q_flow_history = np.array(q_flow_history)
    p_loss_history = np.array(p_loss_history)
    
    print(f"Voltage data shape: {voltage_history.shape}")
    print(f"Current data shape: {current_history.shape}")
    
    return {
        'voltage': voltage_history,
        'current': current_history,
        'p_flow': p_flow_history,
        'q_flow': q_flow_history,
        'p_loss': p_loss_history,
        'time_steps': np.array(time_steps),
        'rewards': np.array(rewards),
        'ev_loads': np.array(ev_loads),
        'total_loads': np.array(total_loads)
    }


def _setup_ieee_style():
    """Configure matplotlib for IEEE journal style."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 32,
        'axes.labelsize': 34,
        'axes.titlesize': 36,
        'xtick.labelsize': 34,
        'ytick.labelsize': 34,
    })


def _set_transparent_panes(ax):
    """Make 3D plot background panes transparent."""
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 0.3))
    ax.yaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 0.3))
    ax.zaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 0.3))
    ax.grid(True, alpha=0.2)


def plot_3d_voltage(voltage_data, time_steps, output_path, title="Node Voltage Profile (24h)",
                    zticks=None):
    """
    Create 3D surface plot for node voltages over 24 hours.
    
    Args:
        voltage_data: (num_steps, num_nodes) array
        time_steps: (num_steps,) array
        output_path: Path to save the figure
        zticks: Optional list of z-axis tick values (e.g., [0.97, 0.985, 1.0])
    """
    _setup_ieee_style()
    num_steps, num_nodes = voltage_data.shape
    
    # Convert time steps to hours (15-min resolution)
    hours = time_steps * 0.25
    
    # Create meshgrid
    X, Y = np.meshgrid(hours, np.arange(num_nodes))
    Z = voltage_data.T  # Transpose to (num_nodes, num_steps)
    
    # Create figure
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot surface
    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis, linewidth=0.1, 
                           antialiased=True, alpha=0.8)
    
    # Add colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label('Voltage (p.u.)', fontsize=34)
    cbar.ax.tick_params(labelsize=26)
    
    # Labels (Z-axis: only tick numbers, no label)
    ax.set_xlabel('Time (h)', fontsize=34, labelpad=16)
    ax.set_ylabel('Node', fontsize=34, labelpad=16)
    ax.set_zlabel('')
    ax.zaxis.set_tick_params(pad=12)  # Push Z tick labels away from axis
    
    # Set view angle
    ax.view_init(elev=25, azim=45)
    
    # Transparent panes
    _set_transparent_panes(ax)
    
    # Set Z-axis range and ticks
    if zticks is not None:
        ax.set_zlim(zticks[0], zticks[-1])
        ax.set_zticks(zticks)
    else:
        v_min_data = Z.min()
        v_max_data = Z.max()
        v_range = v_max_data - v_min_data
        margin = max(v_range * 0.15, 0.005)
        z_lo, z_hi = v_min_data - margin, v_max_data + margin
        ax.set_zlim(z_lo, z_hi)
        ax.set_zticks(np.round(np.linspace(z_lo, z_hi, 3), 3))
    
    # Reduce tick counts for cleaner appearance
    ax.set_xticks(np.linspace(0, 24, 3))  # Time: 3 ticks
    ax.set_yticks(np.linspace(0, num_nodes - 1, 3).astype(int))  # Node: 3 ticks
    ax.tick_params(axis='both', which='major', labelsize=28)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_3d_power_flow(power_data, time_steps, output_path, title="Branch Power Flow Profile (24h)",
                       base_mva=10.0):
    """
    Create 3D surface plot for branch active power flow over 24 hours.
    
    Args:
        power_data: (num_steps, num_branches) array - active power in MW
        time_steps: (num_steps,) array
        output_path: Path to save the figure
        base_mva: Base MVA for per-unit conversion
    """
    _setup_ieee_style()
    num_steps, num_branches = power_data.shape
    
    # Convert time steps to hours
    hours = time_steps * 0.25
    
    # Convert MW to per-unit
    power_data_pu = power_data / base_mva
    
    # Create meshgrid
    X, Y = np.meshgrid(hours, np.arange(num_branches))
    Z = power_data_pu.T  # Transpose to (num_branches, num_steps)
    
    # Create figure
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot surface
    surf = ax.plot_surface(X, Y, Z, cmap=cm.plasma, linewidth=0.1,
                           antialiased=True, alpha=0.8)
    
    # Add colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label('Active Power (p.u.)', fontsize=34)
    cbar.ax.tick_params(labelsize=26)
    
    # Labels (Z-axis: only tick numbers, no label)
    ax.set_xlabel('Time (h)', fontsize=34, labelpad=16)
    ax.set_ylabel('Branch', fontsize=34, labelpad=16)
    ax.set_zlabel('')
    ax.zaxis.set_tick_params(pad=12)  # Push Z tick labels away from axis
    
    # Set view angle
    ax.view_init(elev=25, azim=45)
    
    # Transparent panes
    _set_transparent_panes(ax)
    
    # Tighten Z-axis to data range with small margin
    p_min_data = Z.min()
    p_max_data = Z.max()
    p_range = p_max_data - p_min_data
    margin = max(p_range * 0.1, 0.05)  # At least 0.05 p.u. margin
    z_lo, z_hi = p_min_data - margin, p_max_data + margin
    ax.set_zlim(z_lo, z_hi)
    
    # Reduce tick counts for cleaner appearance
    ax.set_xticks(np.linspace(0, 24, 3))  # Time: 3 ticks
    ax.set_yticks(np.linspace(0, num_branches - 1, 3).astype(int))  # Branch: 3 ticks
    ax.set_zticks(np.round(np.linspace(z_lo, z_hi, 4), 2))  # Power: 4 ticks
    ax.tick_params(axis='both', which='major', labelsize=28)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_voltage_heatmap(voltage_data, time_steps, output_path):
    """
    Create heatmap for node voltages.
    """
    num_steps, num_nodes = voltage_data.shape
    hours = time_steps * 0.25
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    im = ax.imshow(voltage_data.T, aspect='auto', cmap='RdYlGn',
                   extent=[0, 24, num_nodes-0.5, -0.5],
                   vmin=0.95, vmax=1.05)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Voltage (p.u.)', fontsize=12)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Node', fontsize=12)
    ax.set_title('Node Voltage Heatmap (24h)', fontsize=14)
    
    # Add voltage limit lines in colorbar
    cbar.ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2)
    cbar.ax.axhline(y=1.05, color='red', linestyle='--', linewidth=2)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_power_heatmap(power_data, time_steps, output_path):
    """
    Create heatmap for branch active power flow.
    """
    num_steps, num_branches = power_data.shape
    hours = time_steps * 0.25
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    im = ax.imshow(power_data.T, aspect='auto', cmap='hot',
                   extent=[0, 24, num_branches-0.5, -0.5])
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Active Power (MW)', fontsize=12)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Branch', fontsize=12)
    ax.set_title('Branch Power Flow Heatmap (24h)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_voltage_statistics(voltage_data, time_steps, output_path):
    """
    Plot voltage statistics over time (min, max, mean).
    """
    hours = time_steps * 0.25
    
    v_min = voltage_data.min(axis=1)
    v_max = voltage_data.max(axis=1)
    v_mean = voltage_data.mean(axis=1)
    v_std = voltage_data.std(axis=1)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # Top: Voltage range
    ax1 = axes[0]
    ax1.fill_between(hours, v_min, v_max, alpha=0.3, label='Voltage Range')
    ax1.plot(hours, v_mean, 'b-', linewidth=2, label='Mean Voltage')
    ax1.axhline(y=0.95, color='r', linestyle='--', linewidth=1.5, label='V_min (0.95)')
    ax1.axhline(y=1.05, color='r', linestyle='--', linewidth=1.5, label='V_max (1.05)')
    ax1.set_ylabel('Voltage (p.u.)', fontsize=12)
    ax1.set_title('Voltage Statistics Over 24 Hours', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    # Tighten y-axis to data range with margin
    v_plot_min = max(0.93, min(v_min) - 0.01)
    v_plot_max = min(1.07, max(v_max) + 0.01)
    ax1.set_ylim(v_plot_min, v_plot_max)
    
    # Bottom: Voltage standard deviation
    ax2 = axes[1]
    ax2.fill_between(hours, v_mean - v_std, v_mean + v_std, alpha=0.3, color='green')
    ax2.plot(hours, v_mean, 'g-', linewidth=2, label='Mean ± Std')
    ax2.set_xlabel('Time (hours)', fontsize=12)
    ax2.set_ylabel('Voltage (p.u.)', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_branch_flow_statistics(p_flow_data, current_data, time_steps, output_path):
    """
    Plot branch power flow and current statistics.
    """
    hours = time_steps * 0.25
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # Top: Power flow
    ax1 = axes[0]
    p_total = p_flow_data.sum(axis=1)
    p_max = p_flow_data.max(axis=1)
    ax1.plot(hours, p_total, 'b-', linewidth=2, label='Total Branch P Flow (MW)')
    ax1.plot(hours, p_max, 'r--', linewidth=1.5, label='Max Branch P Flow (MW)')
    ax1.set_ylabel('Active Power Flow (MW)', fontsize=12)
    ax1.set_title('Branch Power Flow Over 24 Hours', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Bottom: Current
    ax2 = axes[1]
    i_max = current_data.max(axis=1)
    i_mean = current_data.mean(axis=1)
    ax2.plot(hours, i_max, 'r-', linewidth=2, label='Max Branch Current (kA)')
    ax2.plot(hours, i_mean, 'b--', linewidth=1.5, label='Mean Branch Current (kA)')
    ax2.set_xlabel('Time (hours)', fontsize=12)
    ax2.set_ylabel('Current (kA)', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Extract and visualize power flow results')
    parser.add_argument('--exp-dir', type=str, 
                        default='experiments/scalability/scalability_20260204_085729/vfl_new',
                        help='Path to experiment directory containing checkpoint')
    parser.add_argument('--config', type=str, default='config/scalability_config.yaml',
                        help='Path to config file')
    parser.add_argument('--data-dir', type=str, default='data/scalability_data',
                        help='Path to data directory')
    parser.add_argument('--checkpoint', type=str, default='final_checkpoint.pt',
                        help='Checkpoint filename')
    parser.add_argument('--output-dir', type=str, default='results/power_flow',
                        help='Output directory for plots')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device for computation')
    parser.add_argument('--power-flow-model', type=str, default=None,
                        choices=['distflow', 'pandapower', 'simplified', 'pandapower_opf'],
                        help='Override power flow model. '
                             'pandapower: AC power flow (Newton-Raphson). '
                             'pandapower_opf: OPF with branch constraints. '
                             'If not specified, uses the model from config file.')
    parser.add_argument('--branch-limit', type=float, default=None,
                        help='Branch power flow limit in MW (e.g., 5 for 33-node, 8 for 141-node). '
                             'Only used with pandapower_opf model.')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    
    # Override power flow model if specified (does NOT modify config file)
    if args.power_flow_model:
        if 'power_grid' not in config:
            config['power_grid'] = {}
        config['power_grid']['power_flow_model'] = args.power_flow_model
        print(f"Power flow model overridden to: {args.power_flow_model}")
    
    # Set branch power limit for OPF
    if args.branch_limit is not None:
        if 'power_grid' not in config:
            config['power_grid'] = {}
        config['power_grid']['branch_limit_mw'] = args.branch_limit
        print(f"Branch power limit set to: {args.branch_limit} MW")
    
    # Create environment
    print(f"Creating environment with data from: {args.data_dir}")
    env = CoupledEnvironment(args.data_dir, config)
    
    # Create trainer and load checkpoint
    print(f"Creating trainer...")
    trainer = SACTrainerNew(env, config, device=args.device)
    
    checkpoint_path = os.path.join(args.exp_dir, args.checkpoint)
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # Load checkpoint with weights_only=False for compatibility
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    
    trainer.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
    trainer.tn_actor.load_state_dict(checkpoint['tn_actor'])
    trainer.coordinator.q_network.load_state_dict(checkpoint['q_network'])
    trainer.coordinator.target_q_network.load_state_dict(checkpoint['target_q_network'])
    
    if 'obs_normalizer' in checkpoint:
        trainer.obs_normalizer.set_state(checkpoint['obs_normalizer'])
    if 'reward_scaler' in checkpoint:
        trainer.reward_scaler.set_state(checkpoint['reward_scaler'])
    
    print(f"Checkpoint loaded successfully")
    
    # Set to evaluation mode
    trainer.pdn_actor.eval()
    trainer.tn_actor.eval()
    
    # Extract power flow data
    data = extract_power_flow_data(trainer, env, num_steps=96)
    
    # Save raw data
    np.savez(os.path.join(args.output_dir, 'power_flow_data.npz'),
             voltage=data['voltage'],
             current=data['current'],
             p_flow=data['p_flow'],
             q_flow=data['q_flow'],
             p_loss=data['p_loss'],
             time_steps=data['time_steps'],
             rewards=data['rewards'])
    print(f"Saved raw data to: {args.output_dir}/power_flow_data.npz")
    
    # Get actual network dimensions
    num_nodes = data['voltage'].shape[1]
    num_branches = data['current'].shape[1]
    
    # Generate plots
    print("\nGenerating plots...")
    
    # Determine voltage Z-axis ticks based on network size
    if num_nodes <= 50:
        # 33-node network
        voltage_zticks = [0.97, 0.985, 1.0]
    else:
        # 141-node network
        voltage_zticks = [0.95, 0.975, 1.0]
    
    # 3D Surface plots
    plot_3d_voltage(
        data['voltage'], data['time_steps'],
        os.path.join(args.output_dir, 'voltage_3d_surface.png'),
        title=f"Node Voltage Profile (24h) - {num_nodes}-Node PDN",
        zticks=voltage_zticks
    )
    
    # Get base_mva for per-unit conversion
    base_mva = config.get('system', {}).get('base_mva', 10.0)
    
    plot_3d_power_flow(
        data['p_flow'], data['time_steps'],
        os.path.join(args.output_dir, 'power_flow_3d_surface.png'),
        title=f"Branch Power Flow Profile (24h) - {num_branches} Branches",
        base_mva=base_mva
    )
    
    # Heatmaps
    plot_voltage_heatmap(
        data['voltage'], data['time_steps'],
        os.path.join(args.output_dir, 'voltage_heatmap.png')
    )
    
    plot_power_heatmap(
        data['p_flow'], data['time_steps'],
        os.path.join(args.output_dir, 'power_flow_heatmap.png')
    )
    
    # Statistics plots
    plot_voltage_statistics(
        data['voltage'], data['time_steps'],
        os.path.join(args.output_dir, 'voltage_statistics.png')
    )
    
    plot_branch_flow_statistics(
        data['p_flow'], data['current'], data['time_steps'],
        os.path.join(args.output_dir, 'branch_flow_statistics.png')
    )
    
    # Print summary
    print("\n" + "="*60)
    print("Power Flow Analysis Summary")
    print("="*60)
    print(f"Network: {num_nodes} nodes, {num_branches} branches")
    print(f"Time period: 24 hours (96 time steps)")
    print(f"\nVoltage Statistics:")
    print(f"  Min voltage: {data['voltage'].min():.4f} p.u.")
    print(f"  Max voltage: {data['voltage'].max():.4f} p.u.")
    print(f"  Mean voltage: {data['voltage'].mean():.4f} p.u.")
    print(f"\nCurrent Statistics:")
    print(f"  Max current: {data['current'].max():.4f} kA")
    print(f"  Mean current: {data['current'].mean():.4f} kA")
    print(f"\nPower Flow Statistics:")
    print(f"  Max branch P flow: {data['p_flow'].max():.4f} MW")
    print(f"  Total power loss: {data['p_loss'].sum():.4f} MW")
    print(f"\nEpisode Return: {data['rewards'].sum():.2f}")
    print("="*60)
    print(f"\nAll plots saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
