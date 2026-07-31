"""
Extract Traffic Flow Results from Trained VFL-SAC-New Model

This script:
1. Loads a trained VFL-SAC-New checkpoint
2. Runs one episode (24 hours / 96 time steps)
3. Records traffic link flows, charging demand, congestion at each time step
4. Generates traffic flow distribution diagrams (network topology with flow overlay)
"""

import argparse
import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import networkx as nx
import torch

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew


# ======================================================================
# Hard-coded node positions for 12-node TN (matching the paper figure)
# ======================================================================
NODE_POS_12 = {
    1:  (1.0, 3.0),
    2:  (3.0, 3.0),
    3:  (0.0, 2.0),
    4:  (1.0, 2.0),
    5:  (3.0, 2.0),
    6:  (4.0, 2.0),
    7:  (0.0, 1.0),
    8:  (1.0, 1.0),
    9:  (3.0, 1.0),
    10: (4.0, 1.0),
    11: (1.0, 0.0),
    12: (3.0, 0.0),
}

# FCS marker offsets (relative to TN node) for 12-node layout
# Indexed by TN node id -> (dx, dy, annotation_dx, annotation_dy)
# The last two values control MW annotation arrow direction
FCS_OFFSET_12 = {
    4:  (+0.35, +0.00, +0.40, +0.20),   # C1 right of T4
    5:  (-0.35, +0.00, +0.40, +0.20),   # C2 left of T5
    9:  (-0.35, +0.00, +0.40, -0.20),   # C3 left of T9
    8:  (+0.35, +0.00, +0.40, -0.20),   # C4 right of T8
    7:  (-0.45, +0.00, -0.40, +0.25),   # C5 left of T7
    12: (+0.35, +0.25, +0.35, +0.25),   # C6 upper-right of T12
    6:  (+0.45, +0.00, +0.40, +0.25),   # C7 right of T6
    1:  (-0.40, -0.25, -0.40, -0.25),   # C8 left-below of T1
}


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ======================================================================
# Data extraction
# ======================================================================
def extract_traffic_flow_data(trainer, env, num_steps=96):
    """
    Run one episode and extract traffic flow data at each time step.

    Returns:
        dict with link_flows, charging_demand, congestion, etc.
    """
    pdn_obs, tn_obs = env.reset()
    pdn_obs_norm, tn_obs_norm = trainer._normalize_observations(
        pdn_obs, tn_obs, update=False
    )

    link_flow_history = []
    charging_demand_history = []
    congestion_history = []
    toll_history = []
    charging_price_history = []
    rewards = []

    print(f"Extracting traffic flow data for {num_steps} time steps...")

    for step in range(num_steps):
        pdn_action, tn_action = trainer._get_action(
            pdn_obs_norm, tn_obs_norm, deterministic=True
        )
        next_pdn_obs, next_tn_obs, reward, done, info = env.step(
            pdn_action, tn_action
        )

        tn = env.traffic_network
        link_flow_history.append(tn.current_flows.link_flows.copy())
        charging_demand_history.append(tn.get_charging_demand().copy())
        congestion_history.append(tn._compute_congestion_index())
        toll_history.append(info.get('tolls', np.zeros(len(tn.toll_link_ids))))
        charging_price_history.append(
            info.get('charging_prices',
                     np.zeros(env.data_loader.fcs_data.num_stations))
        )
        rewards.append(reward)

        next_pdn_obs_norm, next_tn_obs_norm = trainer._normalize_observations(
            next_pdn_obs, next_tn_obs, update=False
        )
        pdn_obs_norm = next_pdn_obs_norm
        tn_obs_norm = next_tn_obs_norm

        if done:
            break

    data = {
        'link_flows': np.array(link_flow_history),
        'charging_demand': np.array(charging_demand_history),
        'congestion': np.array(congestion_history),
        'tolls': np.array(toll_history),
        'charging_prices': np.array(charging_price_history),
        'rewards': np.array(rewards),
    }
    print(f"  Link flows shape: {data['link_flows'].shape}")
    print(f"  Charging demand shape: {data['charging_demand'].shape}")
    return data


# ======================================================================
# Helper utilities
# ======================================================================
def get_node_positions(data_loader):
    """Get node positions for the traffic network visualisation."""
    num_nodes = data_loader.get_tn_node_count()
    if num_nodes <= 12:
        return NODE_POS_12.copy()

    # For larger networks build a networkx Graph and use Kamada-Kawai
    G = nx.Graph()
    tn = data_loader.tn_link_data
    for i in range(tn.num_links):
        u, v = int(tn.from_node[i]), int(tn.to_node[i])
        G.add_edge(u, v)
    pos = nx.kamada_kawai_layout(G, scale=5)
    # Convert numpy arrays to plain tuples
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


def aggregate_undirected_flows(link_flows_1d, data_loader):
    """
    Aggregate directed regular-link flows into undirected edge flows.

    **Important**: This sums flows from BOTH directions (e.g. 3->4 and 4->3).
    The returned value is the total bidirectional flow on the physical road.
    When comparing against capacity, use `aggregate_undirected_capacities`
    to get the corresponding bidirectional capacity (sum of both directions).

    Returns:
        dict  {(min_node, max_node): total_bidirectional_flow}
    """
    tn = data_loader.tn_link_data
    edge_flows = {}
    for idx in data_loader.regular_link_ids:
        link = data_loader.extended_links[idx]
        orig_id = link.original_link_id
        if orig_id is None:
            continue
        u = int(tn.from_node[orig_id])
        v = int(tn.to_node[orig_id])
        key = (min(u, v), max(u, v))
        edge_flows[key] = edge_flows.get(key, 0.0) + link_flows_1d[idx]
    return edge_flows


def aggregate_undirected_capacities(data_loader):
    """
    Aggregate directed link capacities into undirected edge capacities.

    Since traffic links are bidirectional (e.g. 3->4 has capacity 8.5 and
    4->3 also has capacity 8.5), the total bidirectional capacity is the
    sum of both directions (= 17 for the 3-4 edge).

    This should be used together with `aggregate_undirected_flows` to
    ensure the flow/capacity comparison is consistent.

    Returns:
        dict  {(min_node, max_node): total_bidirectional_capacity}
    """
    tn = data_loader.tn_link_data
    edge_caps = {}
    for i in range(tn.num_links):
        u = int(tn.from_node[i])
        v = int(tn.to_node[i])
        key = (min(u, v), max(u, v))
        edge_caps[key] = edge_caps.get(key, 0.0) + float(tn.capacity[i])
    return edge_caps


def _setup_ieee_style():
    """Configure matplotlib for IEEE-style figures."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


# ======================================================================
# Plot 1: Single time-step network topology with flow overlay
# ======================================================================
def plot_traffic_flow_network(link_flows_1d, charging_demand, data_loader,
                              output_path, time_label=None, e_bar=0.05,
                              ax=None, show_colorbar=True):
    """
    Draw the traffic network topology with edges coloured / sized by flow,
    FCS squares annotated with charging power (MW).

    Args:
        link_flows_1d:  1-D array of flows on all extended links (one time step)
        charging_demand: 1-D array of charging demand at each FCS (veh/h)
        data_loader:     DataLoader with topology info
        output_path:     File path to save (ignored when *ax* is given)
        time_label:      Optional string shown in title
        e_bar:           MWh per vehicle
        ax:              Optional existing Axes (for subplot usage)
        show_colorbar:   Whether to add a colorbar
    """
    own_fig = ax is None
    if own_fig:
        _setup_ieee_style()
        fig, ax = plt.subplots(figsize=(8, 7))

    pos = get_node_positions(data_loader)
    edge_flows = aggregate_undirected_flows(link_flows_1d, data_loader)

    if not edge_flows:
        ax.text(0.5, 0.5, 'No flow data', transform=ax.transAxes,
                ha='center', va='center', fontsize=14)
        if own_fig:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
        return

    # ---- edges ----
    edges = list(edge_flows.keys())
    flows = np.array([edge_flows[e] for e in edges])
    flow_min, flow_max = flows.min(), flows.max()
    flow_range = flow_max - flow_min if flow_max > flow_min else 1.0

    cmap = plt.cm.YlOrRd
    norm = mcolors.Normalize(vmin=flow_min, vmax=flow_max)

    for (u, v), flow in zip(edges, flows):
        x = [pos[u][0], pos[v][0]]
        y = [pos[u][1], pos[v][1]]
        colour = cmap(norm(flow))
        width = 2.0 + 8.0 * (flow - flow_min) / flow_range
        ax.plot(x, y, color=colour, linewidth=width,
                solid_capstyle='round', zorder=1)

    # ---- FCS squares ----
    num_nodes = data_loader.get_tn_node_count()
    fcs_data = data_loader.fcs_data
    fcs_offsets = FCS_OFFSET_12 if num_nodes <= 12 else {}

    for fcs_id in range(fcs_data.num_stations):
        tn_node = int(fcs_data.tn_node[fcs_id])
        if tn_node not in pos:
            continue
        nx_, ny_ = pos[tn_node]
        offset_info = fcs_offsets.get(tn_node, (0.30, -0.30, 0.35, 0.25))
        dx, dy = offset_info[0], offset_info[1]
        ann_dx = offset_info[2] if len(offset_info) > 2 else 0.35
        ann_dy = offset_info[3] if len(offset_info) > 3 else 0.25
        fx, fy = nx_ + dx, ny_ + dy

        # Square marker
        ax.plot(fx, fy, 's', color='#2E86C1', markersize=18,
                markeredgecolor='#1B4F72', markeredgewidth=1.2, zorder=5)
        ax.text(fx, fy, f'C{fcs_id + 1}', ha='center', va='center',
                fontsize=7, color='white', fontweight='bold', zorder=6)

        # Charging power annotation (MW)
        charging_mw = charging_demand[fcs_id] * e_bar
        if charging_mw > 0.1:
            ax.annotate(
                f'{charging_mw:.1f}MW',
                xy=(fx, fy),
                xytext=(fx + ann_dx, fy + ann_dy),
                fontsize=8, fontweight='bold', color='#C0392B',
                arrowprops=dict(arrowstyle='->', color='#C0392B',
                                lw=1.2),
                zorder=7,
            )

    # ---- traffic nodes (circles) ----
    for node, (x, y) in pos.items():
        is_fcs_node = node in set(int(n) for n in fcs_data.tn_node)
        face = '#F7DC6F' if is_fcs_node else 'white'
        ax.plot(x, y, 'o', color=face, markersize=24,
                markeredgecolor='black', markeredgewidth=1.5, zorder=8)
        ax.text(x, y, f'T{node}', ha='center', va='center',
                fontsize=9, fontweight='bold', zorder=9)

    # ---- colourbar ----
    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.55, pad=0.02)
        cbar.set_label('Traffic Flow (veh/h)', fontsize=10)

    # ---- title ----
    title = 'Traffic Flow Distribution'
    if time_label is not None:
        title += f'  ({time_label})'
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_aspect('equal')
    ax.axis('off')

    if own_fig:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


# ======================================================================
# Plot 2: Multi-panel (4 time steps)
# ======================================================================
def plot_traffic_flow_multi(link_flows_all, charging_demand_all, data_loader,
                            output_path, e_bar=0.05,
                            steps=(24, 32, 48, 72)):
    """
    Draw 2x2 subplots showing traffic flow at selected time steps.
    Default steps correspond to 6:00, 8:00, 12:00, 18:00.
    """
    _setup_ieee_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 13))
    axes_flat = axes.flatten()

    num_steps = link_flows_all.shape[0]
    for i, step in enumerate(steps):
        if step >= num_steps:
            step = num_steps - 1
        hour = step * 0.25
        label = f't = {hour:.1f}h'
        plot_traffic_flow_network(
            link_flows_all[step],
            charging_demand_all[step],
            data_loader,
            output_path=None,
            time_label=label,
            e_bar=e_bar,
            ax=axes_flat[i],
            show_colorbar=False,
        )

    # Shared colourbar
    # Use the average-step flow range for a consistent colour scale
    avg_flows = link_flows_all.mean(axis=0)
    edge_flows = aggregate_undirected_flows(avg_flows, data_loader)
    all_vals = np.array(list(edge_flows.values())) if edge_flows else np.array([0, 1])
    norm = mcolors.Normalize(vmin=all_vals.min(), vmax=all_vals.max())
    sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.45, pad=0.03)
    cbar.set_label('Traffic Flow (veh/h)', fontsize=11)

    fig.suptitle('Traffic Flow Distribution at Different Hours',
                 fontsize=14, fontweight='bold', y=1.0)
    fig.subplots_adjust(left=0.02, right=0.88, top=0.93, bottom=0.02,
                        wspace=0.05, hspace=0.12)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ======================================================================
# Plot 3: Charging demand time series at each FCS
# ======================================================================
def plot_charging_demand_timeseries(charging_demand_all, data_loader,
                                    output_path, e_bar=0.05):
    """
    Line chart of EV charging power (MW) at each FCS over 24 h.
    """
    _setup_ieee_style()
    num_steps, num_fcs = charging_demand_all.shape
    hours = np.arange(num_steps) * 0.25
    charging_mw = charging_demand_all * e_bar  # (T, num_fcs)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.cm.tab10
    for i in range(num_fcs):
        tn_node = int(data_loader.fcs_data.tn_node[i])
        ax.plot(hours, charging_mw[:, i], linewidth=1.8,
                color=cmap(i / max(num_fcs - 1, 1)),
                label=f'C{i + 1} (T{tn_node})')

    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Charging Power (MW)')
    ax.set_title('EV Charging Power at Each FCS over 24 h',
                 fontweight='bold')
    ax.legend(fontsize=8, ncol=2, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ======================================================================
# Plot 4: Link flow heatmap (link × time)
# ======================================================================
def plot_link_flow_heatmap(link_flows_all, data_loader, output_path):
    """
    Heatmap of aggregated undirected link flows over 24 h.
    Rows = undirected edges, columns = time steps.
    """
    _setup_ieee_style()
    num_steps = link_flows_all.shape[0]

    # Build matrix: (num_edges, num_steps)
    sample_ef = aggregate_undirected_flows(link_flows_all[0], data_loader)
    edge_keys = sorted(sample_ef.keys())
    mat = np.zeros((len(edge_keys), num_steps))
    for t in range(num_steps):
        ef = aggregate_undirected_flows(link_flows_all[t], data_loader)
        for j, ek in enumerate(edge_keys):
            mat[j, t] = ef.get(ek, 0.0)

    hours = np.arange(num_steps) * 0.25
    labels = [f'{u}-{v}' for u, v in edge_keys]

    fig, ax = plt.subplots(figsize=(12, max(5, len(edge_keys) * 0.35)))
    im = ax.imshow(mat, aspect='auto', cmap='YlOrRd',
                   extent=[0, 24, len(edge_keys) - 0.5, -0.5])
    cbar = plt.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label('Flow (veh/h)')

    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Link')
    ax.set_title('Traffic Link Flow Heatmap (24 h)', fontweight='bold')

    # Y-tick labels
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ======================================================================
# Plot 5: Congestion index time series
# ======================================================================
def plot_congestion_timeseries(congestion, output_path):
    """Plot congestion index over 24 h."""
    _setup_ieee_style()
    hours = np.arange(len(congestion)) * 0.25

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(hours, congestion, linewidth=2, color='#E74C3C')
    ax.fill_between(hours, 1.0, congestion, alpha=0.15, color='#E74C3C')
    ax.axhline(1.0, color='grey', linestyle='--', linewidth=0.8)
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('Congestion Index')
    ax.set_title('Average Network Congestion Index (24 h)', fontweight='bold')
    ax.set_xlim(0, 24)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Extract and visualize traffic flow results')
    parser.add_argument('--exp-dir', type=str,
                        default='experiments/comparison_final/vfl_new',
                        help='Experiment directory with checkpoint')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Config YAML path')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Data directory')
    parser.add_argument('--checkpoint', type=str,
                        default='final_checkpoint.pt',
                        help='Checkpoint filename')
    parser.add_argument('--output-dir', type=str,
                        default='results/traffic_flow',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load config & environment ----
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)

    print(f"Creating environment with data from: {args.data_dir}")
    env = CoupledEnvironment(args.data_dir, config)

    # ---- Load trained model ----
    print("Creating trainer...")
    trainer = SACTrainerNew(env, config, device=args.device)

    checkpoint_path = os.path.join(args.exp_dir, args.checkpoint)
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=args.device,
                            weights_only=False)

    trainer.pdn_actor.load_state_dict(checkpoint['pdn_actor'])
    trainer.tn_actor.load_state_dict(checkpoint['tn_actor'])
    trainer.coordinator.q_network.load_state_dict(checkpoint['q_network'])
    trainer.coordinator.target_q_network.load_state_dict(
        checkpoint['target_q_network'])

    if 'obs_normalizer' in checkpoint:
        trainer.obs_normalizer.set_state(checkpoint['obs_normalizer'])
    if 'reward_scaler' in checkpoint:
        trainer.reward_scaler.set_state(checkpoint['reward_scaler'])

    print("Checkpoint loaded successfully")
    trainer.pdn_actor.eval()
    trainer.tn_actor.eval()

    # ---- Extract data ----
    e_bar = config.get('reward', {}).get('e_bar',
            config.get('environment', {}).get('coupling_constant', 0.05))
    data = extract_traffic_flow_data(trainer, env, num_steps=96)

    # Save raw data
    np.savez(
        os.path.join(args.output_dir, 'traffic_flow_data.npz'),
        link_flows=data['link_flows'],
        charging_demand=data['charging_demand'],
        congestion=data['congestion'],
        tolls=data['tolls'],
        charging_prices=data['charging_prices'],
        rewards=data['rewards'],
    )
    print(f"Saved raw data to: {args.output_dir}/traffic_flow_data.npz")

    # ---- Generate plots ----
    print("\nGenerating traffic flow plots...")
    dl = env.data_loader

    # 1. Average flow distribution (full day)
    avg_link_flows = data['link_flows'].mean(axis=0)
    avg_charging = data['charging_demand'].mean(axis=0)
    plot_traffic_flow_network(
        avg_link_flows, avg_charging, dl,
        os.path.join(args.output_dir, 'traffic_flow_avg.png'),
        time_label='24 h average', e_bar=e_bar,
    )

    # 2. Peak-hour snapshot (e.g. 8:00 = step 32)
    peak_step = 32
    if peak_step < data['link_flows'].shape[0]:
        plot_traffic_flow_network(
            data['link_flows'][peak_step],
            data['charging_demand'][peak_step], dl,
            os.path.join(args.output_dir, 'traffic_flow_peak.png'),
            time_label='8:00 (morning peak)', e_bar=e_bar,
        )

    # 3. Multi-panel (6:00, 8:00, 12:00, 18:00)
    plot_traffic_flow_multi(
        data['link_flows'], data['charging_demand'], dl,
        os.path.join(args.output_dir, 'traffic_flow_multi.png'),
        e_bar=e_bar, steps=(24, 32, 48, 72),
    )

    # 4. Charging demand time-series
    plot_charging_demand_timeseries(
        data['charging_demand'], dl,
        os.path.join(args.output_dir, 'charging_demand_timeseries.png'),
        e_bar=e_bar,
    )

    # 5. Link flow heatmap
    plot_link_flow_heatmap(
        data['link_flows'], dl,
        os.path.join(args.output_dir, 'link_flow_heatmap.png'),
    )

    # 6. Congestion index time-series
    plot_congestion_timeseries(
        data['congestion'],
        os.path.join(args.output_dir, 'congestion_timeseries.png'),
    )

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("Traffic Flow Analysis Summary")
    print("=" * 60)
    num_tn_nodes = dl.get_tn_node_count()
    num_fcs = dl.fcs_data.num_stations
    num_links = dl.tn_link_data.num_links
    print(f"Network: {num_tn_nodes} TN nodes, {num_links} directed links, "
          f"{num_fcs} FCS")

    avg_ef = aggregate_undirected_flows(avg_link_flows, dl)
    flows_arr = np.array(list(avg_ef.values()))
    print(f"\nAverage Link Flow (24 h):")
    print(f"  Min:  {flows_arr.min():.2f} veh/h")
    print(f"  Max:  {flows_arr.max():.2f} veh/h")
    print(f"  Mean: {flows_arr.mean():.2f} veh/h")

    avg_mw = avg_charging * e_bar
    print(f"\nAverage FCS Charging Power (24 h):")
    for i in range(num_fcs):
        tn_node = int(dl.fcs_data.tn_node[i])
        print(f"  C{i + 1} (T{tn_node}): {avg_mw[i]:.2f} MW")
    print(f"  Total: {avg_mw.sum():.2f} MW")

    print(f"\nCongestion Index:")
    print(f"  Min:  {data['congestion'].min():.4f}")
    print(f"  Max:  {data['congestion'].max():.4f}")
    print(f"  Mean: {data['congestion'].mean():.4f}")

    print(f"\nEpisode Return: {data['rewards'].sum():.2f}")
    print("=" * 60)
    print(f"\nAll plots saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
