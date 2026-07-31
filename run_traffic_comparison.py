"""
Traffic Flow Comparison: VFL-SAC vs Fixed Price vs No Toll

Compares traffic flow distribution under three control scenarios:
  (a) VFL-SAC Optimized  – dynamic pricing + congestion tolls
  (b) No Optimization     – fixed charging price + zero tolls (baseline)
  (c) No Congestion Toll  – optimized charging price + zero tolls

Uses Strategy A: the *same* trained checkpoint for all scenarios,
only overriding the actions fed to the environment.

Output directory is separate from normal experiments so nothing is
overwritten.
"""

import argparse
import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew
from extract_traffic_flow import (
    aggregate_undirected_flows,
    get_node_positions,
    NODE_POS_12,
)


# ======================================================================
# Blue colour palette
# ======================================================================
BLUE_CMAP = LinearSegmentedColormap.from_list(
    'traffic_blue',
    ['#D6EAF8', '#85C1E9', '#2E86C1', '#1A5276', '#0B2545'],
)

FCS_NODE_COLOR = '#F39C12'   # warm gold for FCS nodes
REG_NODE_COLOR = 'white'     # plain white for regular nodes
NODE_EDGE_COLOR = '#2C3E50'  # dark charcoal border


# ======================================================================
# Helpers
# ======================================================================
def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


# ======================================================================
# Scenario runner
# ======================================================================
def run_scenario(trainer, env, mode='vfl', num_steps=96):
    """
    Run one episode under a given control strategy.

    mode:
        'vfl'      – trained VFL-SAC agents set both prices and tolls
        'baseline' – fixed charging price (base_price) + zero tolls
        'no_toll'  – trained PDN agent sets prices, tolls forced to 0
    """
    pdn_obs, tn_obs = env.reset()
    pdn_norm, tn_norm = trainer._normalize_observations(
        pdn_obs, tn_obs, update=False)

    pdn_dim = env.get_pdn_action_dim()
    tn_dim = env.get_tn_action_dim()

    link_flow_hist = []
    charging_hist = []

    for _ in range(num_steps):
        if mode == 'vfl':
            pdn_act, tn_act = trainer._get_action(
                pdn_norm, tn_norm, deterministic=True)
        elif mode == 'baseline':
            # price offset = 0 → base_price; toll action = -1 → toll_min = 0
            pdn_act = np.zeros(pdn_dim, dtype=np.float32)
            tn_act = -np.ones(tn_dim, dtype=np.float32)
        elif mode == 'no_toll':
            pdn_act, _ = trainer._get_action(
                pdn_norm, tn_norm, deterministic=True)
            tn_act = -np.ones(tn_dim, dtype=np.float32)
        else:
            raise ValueError(f'Unknown mode: {mode}')

        next_pdn, next_tn, _, done, _ = env.step(pdn_act, tn_act)

        tn = env.traffic_network
        link_flow_hist.append(tn.current_flows.link_flows.copy())
        charging_hist.append(tn.get_charging_demand().copy())

        pdn_norm, tn_norm = trainer._normalize_observations(
            next_pdn, next_tn, update=False)
        if done:
            break

    return {
        'link_flows': np.array(link_flow_hist),
        'charging_demand': np.array(charging_hist),
    }


# ======================================================================
# Blue-theme network plot (single panel)
# ======================================================================
def draw_network(ax, link_flows_1d, data_loader, title,
                 vmin=None, vmax=None):
    """
    Draw traffic network on *ax* using blue colour scheme.

    - FCS nodes shown in gold; regular nodes in white.
    - No C1 / C2 labels.
    - Edge colour & width proportional to flow.
    """
    pos = get_node_positions(data_loader)
    edge_flows = aggregate_undirected_flows(link_flows_1d, data_loader)
    if not edge_flows:
        ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                ha='center', fontsize=12)
        return

    edges = list(edge_flows.keys())
    flows = np.array([edge_flows[e] for e in edges])

    f_min = vmin if vmin is not None else flows.min()
    f_max = vmax if vmax is not None else flows.max()
    f_range = f_max - f_min if f_max > f_min else 1.0

    from matplotlib.colors import Normalize
    norm = Normalize(vmin=f_min, vmax=f_max)

    # --- edges ---
    for (u, v), flow in zip(edges, flows):
        colour = BLUE_CMAP(norm(flow))
        width = 2.5 + 7.0 * (flow - f_min) / f_range
        x = [pos[u][0], pos[v][0]]
        y = [pos[u][1], pos[v][1]]
        ax.plot(x, y, color=colour, linewidth=width,
                solid_capstyle='round', zorder=1)

    # --- nodes ---
    fcs_nodes = set(int(n) for n in data_loader.fcs_data.tn_node)
    for node, (x, y) in pos.items():
        is_fcs = node in fcs_nodes
        face = FCS_NODE_COLOR if is_fcs else REG_NODE_COLOR
        ax.plot(x, y, 'o', color=face, markersize=22,
                markeredgecolor=NODE_EDGE_COLOR, markeredgewidth=1.4,
                zorder=8)
        ax.text(x, y, f'T{node}', ha='center', va='center',
                fontsize=8, fontweight='bold', color='#2C3E50', zorder=9)

    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_aspect('equal')
    ax.axis('off')


# ======================================================================
# Comparison figure (1 × 3)
# ======================================================================
def plot_comparison(data_vfl, data_base, data_notoll, data_loader,
                    output_path, e_bar=0.05):
    _setup_style()

    avg_vfl = data_vfl['link_flows'].mean(axis=0)
    avg_base = data_base['link_flows'].mean(axis=0)
    avg_notoll = data_notoll['link_flows'].mean(axis=0)

    # Shared colour scale across all three panels
    all_edges = []
    for avg in (avg_vfl, avg_base, avg_notoll):
        ef = aggregate_undirected_flows(avg, data_loader)
        all_edges.extend(ef.values())
    vmin, vmax = min(all_edges), max(all_edges)

    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(22, 7))
    # 3 network panels + 1 narrow colorbar panel
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05],
                           wspace=0.08)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])
    cax = fig.add_subplot(gs[3])

    draw_network(ax0, avg_vfl, data_loader,
                 '(a) VFL-SAC Optimized', vmin=vmin, vmax=vmax)
    draw_network(ax1, avg_base, data_loader,
                 '(b) No Optimization (Baseline)', vmin=vmin, vmax=vmax)
    draw_network(ax2, avg_notoll, data_loader,
                 '(c) Optimized Price, No Toll', vmin=vmin, vmax=vmax)

    # Shared colourbar in dedicated axis
    from matplotlib.colors import Normalize
    sm = plt.cm.ScalarMappable(cmap=BLUE_CMAP,
                               norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label('Traffic Flow (veh/h)', fontsize=11)

    fig.subplots_adjust(left=0.01, right=0.97, top=0.93, bottom=0.02)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


# ======================================================================
# Individual scenario figures
# ======================================================================
def plot_single(data, data_loader, output_path, title, e_bar=0.05):
    _setup_style()
    avg = data['link_flows'].mean(axis=0)
    fig, ax = plt.subplots(figsize=(7, 6.5))
    draw_network(ax, avg, data_loader, title)

    ef = aggregate_undirected_flows(avg, data_loader)
    vals = np.array(list(ef.values()))
    from matplotlib.colors import Normalize
    sm = plt.cm.ScalarMappable(cmap=BLUE_CMAP,
                               norm=Normalize(vmin=vals.min(),
                                              vmax=vals.max()))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Traffic Flow (veh/h)', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


# ======================================================================
# Summary statistics
# ======================================================================
def print_summary(label, data, data_loader, e_bar=0.05):
    avg_lf = data['link_flows'].mean(axis=0)
    ef = aggregate_undirected_flows(avg_lf, data_loader)
    vals = np.array(list(ef.values()))
    avg_cd = data['charging_demand'].mean(axis=0) * e_bar
    print(f'\n  [{label}]')
    print(f'    Link flow  — min: {vals.min():.2f}, '
          f'max: {vals.max():.2f}, mean: {vals.mean():.2f} veh/h')
    print(f'    Total charging power: {avg_cd.sum():.3f} MW')


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Traffic flow comparison: VFL-SAC vs baselines')
    parser.add_argument('--exp-dir', type=str,
                        default='experiments/comparison_final/vfl_new')
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--data-dir', type=str, default='data')
    parser.add_argument('--checkpoint', type=str,
                        default='final_checkpoint.pt')
    parser.add_argument('--output-dir', type=str,
                        default='results/traffic_comparison')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load ----
    print(f'Config: {args.config}')
    config = load_config(args.config)

    print(f'Data:   {args.data_dir}')
    env = CoupledEnvironment(args.data_dir, config)

    print('Creating trainer & loading checkpoint …')
    trainer = SACTrainerNew(env, config, device=args.device)
    ckpt_path = os.path.join(args.exp_dir, args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=args.device,
                      weights_only=False)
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
    print('Checkpoint loaded.\n')

    e_bar = config.get('reward', {}).get('e_bar', 0.05)
    dl = env.data_loader

    # ---- Run scenarios ----
    print('Running scenario (a) VFL-SAC Optimized …')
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
    print('Raw data saved.')

    # ---- Plots ----
    print('\nGenerating plots …')

    # 1 × 3 comparison
    plot_comparison(
        data_vfl, data_base, data_notoll, dl,
        os.path.join(args.output_dir, 'traffic_comparison.png'),
        e_bar=e_bar,
    )

    # Individual panels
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
    print('Traffic Flow Comparison Summary')
    print('=' * 60)
    print_summary('VFL-SAC', data_vfl, dl, e_bar)
    print_summary('Baseline', data_base, dl, e_bar)
    print_summary('No Toll', data_notoll, dl, e_bar)
    print('=' * 60)
    print(f'\nAll outputs in: {args.output_dir}')


if __name__ == '__main__':
    main()
