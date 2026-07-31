"""
Detailed Traffic Flow Analysis

Generates:
  1. Peak-hour comparison (3 panels, evening rush 17:00-19:00)
  2. Difference maps  (VFL - Baseline,  VFL - NoToll)
  3. Toll-link flow time-series (3 scenarios on same axes)
  4. Non-toll-link flow time-series (spillover / congestion transfer check)
  5. Toll magnitude analysis (are tolls too high?)

Works with EITHER Strategy-A or Strategy-B saved data.

Usage:
  python analyze_traffic_detail.py                          # Strategy A
  python analyze_traffic_detail.py --strategy B             # Strategy B
  python analyze_traffic_detail.py --rerun --device cuda    # re-run episodes
"""

import argparse, os, yaml, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, LinearSegmentedColormap, TwoSlopeNorm
import torch

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew
from extract_traffic_flow import (
    aggregate_undirected_flows,
    aggregate_undirected_capacities,
    get_node_positions,
    NODE_POS_12,
)

# ── colour palette ──────────────────────────────────────────────────
BLUE_CMAP = LinearSegmentedColormap.from_list(
    'traffic_blue',
    ['#D6EAF8', '#85C1E9', '#2E86C1', '#1A5276', '#0B2545'],
)
DIFF_CMAP = LinearSegmentedColormap.from_list(
    'diff_rb',
    ['#2166AC', '#67A9CF', '#D1E5F0', '#F7F7F7',
     '#FDDBC7', '#EF8A62', '#B2182B'],
)
FCS_NODE_COLOR = '#F39C12'
REG_NODE_COLOR = 'white'
NODE_EDGE = '#2C3E50'


def _style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def load_config(p):
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ── extended scenario runner (captures tolls & link times) ──────────
def run_scenario_ext(trainer, env, mode='vfl', num_steps=96):
    """Run one episode, return per-step link flows, tolls, link times."""
    pdn_obs, tn_obs = env.reset()
    pdn_n, tn_n = trainer._normalize_observations(pdn_obs, tn_obs, update=False)

    pdn_dim = env.get_pdn_action_dim()
    tn_dim = env.get_tn_action_dim()

    hist = dict(link_flows=[], tolls=[], link_times=[], link_costs=[],
                charging_demand=[], tn_actions=[],
                carbon_emission=[], carbon_emission_energy=[], carbon_emission_gv=[],
                congestion_cost=[], carbon_cost=[], reward=[],
                ev_charging_revenue=[], total_gen_cost=[], voltage_violation=[])

    for _ in range(num_steps):
        if mode == 'vfl':
            pdn_act, tn_act = trainer._get_action(pdn_n, tn_n, deterministic=True)
        elif mode == 'baseline':
            pdn_act = np.zeros(pdn_dim, np.float32)
            tn_act = -np.ones(tn_dim, np.float32)
        elif mode == 'no_toll':
            pdn_act, _ = trainer._get_action(pdn_n, tn_n, deterministic=True)
            tn_act = -np.ones(tn_dim, np.float32)
        else:
            raise ValueError(mode)

        next_pdn, next_tn, r, done, info = env.step(pdn_act, tn_act)

        tn = env.traffic_network
        hist['link_flows'].append(tn.current_flows.link_flows.copy())
        hist['link_times'].append(tn.current_flows.link_times.copy())
        hist['link_costs'].append(tn.current_flows.link_costs.copy())
        hist['tolls'].append(tn.current_tolls.copy())
        hist['charging_demand'].append(tn.get_charging_demand().copy())
        hist['tn_actions'].append(tn_act.copy())

        rc = info.get('reward_components', {})
        hist['carbon_emission'].append(rc.get('carbon_emission', 0.0))
        hist['carbon_emission_energy'].append(rc.get('carbon_emission_energy', 0.0))
        hist['carbon_emission_gv'].append(rc.get('carbon_emission_gv', 0.0))
        hist['congestion_cost'].append(rc.get('congestion_cost', 0.0))
        hist['carbon_cost'].append(rc.get('carbon_cost', 0.0))
        hist['reward'].append(r)
        hist['ev_charging_revenue'].append(rc.get('ev_charging_revenue', 0.0))
        hist['total_gen_cost'].append(rc.get('total_gen_cost', 0.0))
        hist['voltage_violation'].append(rc.get('voltage_violation', 0.0))

        pdn_n, tn_n = trainer._normalize_observations(next_pdn, next_tn, update=False)
        if done:
            break

    return {k: np.array(v) for k, v in hist.items()}


# ── draw helpers ────────────────────────────────────────────────────
def draw_flow_network(ax, link_flows_1d, dl, title, vmin=None, vmax=None,
                      cmap=BLUE_CMAP):
    """Blue-theme network plot (single panel)."""
    pos = get_node_positions(dl)
    ef = aggregate_undirected_flows(link_flows_1d, dl)
    if not ef:
        ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center')
        return
    edges = list(ef.keys())
    flows = np.array([ef[e] for e in edges])
    fmin = vmin if vmin is not None else flows.min()
    fmax = vmax if vmax is not None else flows.max()
    fr = fmax - fmin if fmax > fmin else 1.0
    norm = Normalize(vmin=fmin, vmax=fmax)
    for (u, v), flow in zip(edges, flows):
        c = cmap(norm(flow))
        w = 2.5 + 7.0 * (flow - fmin) / fr
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=c, linewidth=w, solid_capstyle='round', zorder=1)
    fcs_nodes = set(int(n) for n in dl.fcs_data.tn_node)
    for node, (x, y) in pos.items():
        fc = FCS_NODE_COLOR if node in fcs_nodes else REG_NODE_COLOR
        ax.plot(x, y, 'o', color=fc, markersize=20,
                markeredgecolor=NODE_EDGE, markeredgewidth=1.3, zorder=8)
        ax.text(x, y, f'T{node}', ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='#2C3E50', zorder=9)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_aspect('equal'); ax.axis('off')


# Tighter positions — compress the wide T4-T5 / T8-T9 middle gap
_DIFF_POS_12 = {
    1:  (0.8, 2.1),
    2:  (2.2, 2.1),
    3:  (0.0, 1.4),
    4:  (0.8, 1.4),
    5:  (2.2, 1.4),
    6:  (3.0, 1.4),
    7:  (0.0, 0.7),
    8:  (0.8, 0.7),
    9:  (2.2, 0.7),
    10: (3.0, 0.7),
    11: (0.8, 0.0),
    12: (2.2, 0.0),
}


def _diff_pos(dl):
    """Return tight node positions for the diff network plot."""
    n = dl.get_tn_node_count()
    if n <= 12:
        return _DIFF_POS_12.copy()
    # fallback: use standard positions with uniform shrink
    pos = get_node_positions(dl)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return {nd: (cx + (x - cx) * 0.6, cy + (y - cy) * 0.6)
            for nd, (x, y) in pos.items()}


def draw_diff_network(ax, diff_1d, dl, title, vlim=None):
    """Draw flow *difference* on the network with red-blue diverging cmap."""
    pos = _diff_pos(dl)
    ef = aggregate_undirected_flows(diff_1d, dl)
    if not ef:
        ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center')
        return
    edges = list(ef.keys())
    diffs = np.array([ef[e] for e in edges])

    absmax = vlim if vlim else max(abs(diffs.min()), abs(diffs.max()), 0.1)
    norm = TwoSlopeNorm(vcenter=0, vmin=-absmax, vmax=absmax)

    for (u, v), d in zip(edges, diffs):
        c = DIFF_CMAP(norm(d))
        w = 3.0 + 8.0 * abs(d) / absmax
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=c, linewidth=w, solid_capstyle='round', zorder=1)

    # annotate diff value on each edge
    for (u, v), d in zip(edges, diffs):
        mx = (pos[u][0] + pos[v][0]) / 2
        my = (pos[u][1] + pos[v][1]) / 2
        dx = pos[v][0] - pos[u][0]
        dy = pos[v][1] - pos[u][1]
        length = max((dx**2 + dy**2) ** 0.5, 0.01)
        ox = -dy / length * 0.10
        oy =  dx / length * 0.10
        if abs(d) > 0.05:
            ax.text(mx + ox, my + oy, f'{d:+.1f}', fontsize=12,
                    ha='center', va='center', fontweight='bold',
                    color='#B2182B' if d > 0 else '#2166AC',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white',
                              alpha=0.92, ec='none', lw=0),
                    zorder=6)

    fcs_nodes = set(int(n) for n in dl.fcs_data.tn_node)
    for node, (x, y) in pos.items():
        fc = FCS_NODE_COLOR if node in fcs_nodes else REG_NODE_COLOR
        ax.plot(x, y, 'o', color=fc, markersize=28,
                markeredgecolor=NODE_EDGE, markeredgewidth=1.6, zorder=8)
        ax.text(x, y, f'T{node}', ha='center', va='center',
                fontsize=11, fontweight='bold', color='#2C3E50', zorder=9)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=6)
    ax.set_aspect('equal'); ax.axis('off')
    return absmax


# ── PLOT 1: Peak-hour comparison ────────────────────────────────────
def plot_peak_comparison(d_vfl, d_base, d_notoll, dl, out, peak_range=(68, 76)):
    """1x3 comparison using only peak-hour average (steps 68-76 = 17:00-19:00)."""
    _style()
    s, e = peak_range
    avg_v = d_vfl['link_flows'][s:e].mean(axis=0)
    avg_b = d_base['link_flows'][s:e].mean(axis=0)
    avg_n = d_notoll['link_flows'][s:e].mean(axis=0)

    all_vals = []
    for a in (avg_v, avg_b, avg_n):
        ef = aggregate_undirected_flows(a, dl)
        all_vals.extend(ef.values())
    vmin, vmax = min(all_vals), max(all_vals)

    fig = plt.figure(figsize=(22, 7))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.08)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    cax = fig.add_subplot(gs[3])

    titles = [
        '(a) VFL-SAC Optimized\n(Peak 17:00-19:00)',
        '(b) No Optimization (Baseline)\n(Peak 17:00-19:00)',
        '(c) Optimized Price, No Toll\n(Peak 17:00-19:00)',
    ]
    for ax, avg, t in zip(axes, [avg_v, avg_b, avg_n], titles):
        draw_flow_network(ax, avg, dl, t, vmin=vmin, vmax=vmax)

    sm = plt.cm.ScalarMappable(cmap=BLUE_CMAP, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label('Traffic Flow (veh/h)', fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.97, top=0.90, bottom=0.02)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── PLOT 2: Difference maps ────────────────────────────────────────
def plot_diff_maps(d_vfl, d_base, d_notoll, dl, out, peak_range=(68, 76)):
    """1x2 difference maps: VFL-Baseline and VFL-NoToll (peak hours)."""
    _style()
    s, e = peak_range
    avg_v = d_vfl['link_flows'][s:e].mean(axis=0)
    avg_b = d_base['link_flows'][s:e].mean(axis=0)
    avg_n = d_notoll['link_flows'][s:e].mean(axis=0)

    diff_vb = avg_v - avg_b
    diff_vn = avg_v - avg_n

    # shared scale
    all_diffs = np.concatenate([
        np.array(list(aggregate_undirected_flows(diff_vb, dl).values())),
        np.array(list(aggregate_undirected_flows(diff_vn, dl).values())),
    ])
    vlim = max(abs(all_diffs.min()), abs(all_diffs.max()), 0.1)

    fig = plt.figure(figsize=(12, 5.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.04], wspace=0.04)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    cax = fig.add_subplot(gs[2])

    draw_diff_network(ax1, diff_vb, dl,
                      '(a) VFL-SAC minus Baseline\n(Peak 17:00-19:00 avg)', vlim)
    draw_diff_network(ax2, diff_vn, dl,
                      '(b) VFL-SAC minus No-Toll\n(Peak 17:00-19:00 avg)', vlim)

    norm = TwoSlopeNorm(vcenter=0, vmin=-vlim, vmax=vlim)
    sm = plt.cm.ScalarMappable(cmap=DIFF_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label('Avg Flow Difference (veh/h)', fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    fig.subplots_adjust(left=0.01, right=0.97, top=0.86, bottom=0.02)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── PLOT 3: Toll-link time-series ───────────────────────────────────
def plot_toll_link_timeseries(d_vfl, d_base, d_notoll, dl, out):
    """
    For each original toll link, plot undirected flow across 96 time steps
    for three scenarios.  Also plot the toll value applied by VFL-SAC.
    """
    _style()
    tn = dl.tn_link_data
    # Identify unique original toll link (undirected)
    toll_edges = set()
    for tid in dl.toll_link_ids:
        link = dl.extended_links[tid]
        oid = link.original_link_id
        if oid is not None:
            u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
            toll_edges.add((min(u, v), max(u, v)))
    toll_edges = sorted(toll_edges)

    n_edges = len(toll_edges)
    fig, axes = plt.subplots(n_edges, 2, figsize=(14, 2.8 * n_edges),
                              sharex='col', squeeze=False)

    hours = np.arange(96) * 0.25  # 15-min resolution

    # Pre-compute bidirectional capacities
    bidir_caps = aggregate_undirected_capacities(dl)

    for row, (u, v) in enumerate(toll_edges):
        # --- left: flows ---
        ax_flow = axes[row, 0]
        for tag, d, clr, ls in [('VFL-SAC', d_vfl, '#2E86C1', '-'),
                                 ('Baseline', d_base, '#E74C3C', '--'),
                                 ('No Toll', d_notoll, '#27AE60', '-.')]:
            flows_t = []
            for t in range(d['link_flows'].shape[0]):
                ef = aggregate_undirected_flows(d['link_flows'][t], dl)
                flows_t.append(ef.get((u, v), 0.0))
            ax_flow.plot(hours[:len(flows_t)], flows_t,
                         label=tag, color=clr, linestyle=ls, linewidth=1.3)
        # Use bidirectional capacity (sum of both directions) since flow is
        # also the bidirectional sum from aggregate_undirected_flows
        cap = bidir_caps.get((u, v), 0.0)
        ax_flow.axhline(cap, color='gray', ls=':', lw=0.8, alpha=0.7)
        ax_flow.text(24, cap + 0.2, f'Bidir. Cap.={cap:.0f}', fontsize=7, color='gray')
        ax_flow.set_ylabel(f'Link {u}-{v}\nFlow (veh/h)', fontsize=9)
        ax_flow.grid(True, alpha=0.3)
        if row == 0:
            ax_flow.legend(fontsize=8, loc='upper left')

        # --- right: toll ---
        ax_toll = axes[row, 1]
        # Find directed extended IDs for this edge
        dir_ids = []
        for tid in dl.toll_link_ids:
            link = dl.extended_links[tid]
            oid = link.original_link_id
            if oid is not None:
                nu2, nv2 = int(tn.from_node[oid]), int(tn.to_node[oid])
                if (min(nu2, nv2), max(nu2, nv2)) == (u, v):
                    dir_ids.append(dl.toll_link_ids.index(tid))

        if dir_ids:
            # average toll across both directions
            toll_t = np.mean([d_vfl['tolls'][:, i] for i in dir_ids], axis=0)
            ax_toll.fill_between(hours[:len(toll_t)], 0, toll_t,
                                  color='#2E86C1', alpha=0.3)
            ax_toll.plot(hours[:len(toll_t)], toll_t,
                         color='#2E86C1', linewidth=1.3, label='VFL-SAC Toll')
        ax_toll.set_ylabel('Toll ($)', fontsize=9)
        ax_toll.grid(True, alpha=0.3)
        if row == 0:
            ax_toll.legend(fontsize=8, loc='upper left')

    axes[-1, 0].set_xlabel('Hour of Day', fontsize=10)
    axes[-1, 1].set_xlabel('Hour of Day', fontsize=10)
    fig.suptitle('Toll Link Flow & Applied Toll (24h)', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── PLOT 4: Non-toll link spillover ─────────────────────────────────
def plot_nontoll_spillover(d_vfl, d_base, dl, out):
    """
    Compare flow on non-toll links between VFL-SAC and Baseline
    to detect congestion transfer (spillover).
    """
    _style()
    tn = dl.tn_link_data
    # toll undirected edges
    toll_edges = set()
    for tid in dl.toll_link_ids:
        link = dl.extended_links[tid]
        oid = link.original_link_id
        if oid is not None:
            u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
            toll_edges.add((min(u, v), max(u, v)))

    # all undirected edges
    all_edges = set()
    for oid in range(tn.num_links):
        u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
        all_edges.add((min(u, v), max(u, v)))
    nontoll_edges = sorted(all_edges - toll_edges)

    n = len(nontoll_edges)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True, squeeze=False)
    hours = np.arange(96) * 0.25

    # Pre-compute bidirectional capacities
    bidir_caps = aggregate_undirected_capacities(dl)

    for row, (u, v) in enumerate(nontoll_edges):
        ax = axes[row, 0]
        for tag, d, clr, ls in [('VFL-SAC', d_vfl, '#2E86C1', '-'),
                                 ('Baseline', d_base, '#E74C3C', '--')]:
            flows_t = []
            for t in range(d['link_flows'].shape[0]):
                ef = aggregate_undirected_flows(d['link_flows'][t], dl)
                flows_t.append(ef.get((u, v), 0.0))
            ax.plot(hours[:len(flows_t)], flows_t,
                    label=tag, color=clr, linestyle=ls, linewidth=1.2)
        # Use bidirectional capacity (sum of both directions) to match
        # the bidirectional flow from aggregate_undirected_flows
        cap = bidir_caps.get((u, v), 0.0)
        if cap > 0:
            ax.axhline(cap, color='gray', ls=':', lw=0.8, alpha=0.7)
        ax.set_ylabel(f'{u}-{v}\n(veh/h)', fontsize=8)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(fontsize=8, loc='upper left')

    axes[-1, 0].set_xlabel('Hour of Day', fontsize=10)
    fig.suptitle('Non-Toll Link Flows: VFL-SAC vs Baseline\n(Congestion Spillover Check)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── PLOT 5: Toll magnitude analysis ────────────────────────────────
def plot_toll_vs_cost(d_vfl, dl, config, out):
    """
    Compare toll magnitude against travel time cost and total path cost
    to assess whether tolls are too high / too low.
    """
    _style()
    tn = dl.tn_link_data

    # Get toll link info
    toll_edges = []
    for tid in dl.toll_link_ids:
        link = dl.extended_links[tid]
        oid = link.original_link_id
        if oid is not None:
            u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
            toll_edges.append((min(u, v), max(u, v), oid, dl.toll_link_ids.index(tid)))

    # De-dup by undirected edge
    seen = set()
    unique_tolls = []
    for u, v, oid, tidx in toll_edges:
        if (u, v) not in seen:
            seen.add((u, v))
            unique_tolls.append((u, v, oid, tidx))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- (a) Toll vs free-flow time ---
    ax = axes[0]
    labels, toll_vals, time_vals = [], [], []
    for u, v, oid, tidx in unique_tolls:
        labels.append(f'{u}-{v}')
        toll_vals.append(d_vfl['tolls'][:, tidx].mean())
        # free_flow_time is stored in hours; convert back to minutes for display
        time_vals.append(float(tn.free_flow_time[oid]) * 60.0)

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, toll_vals, w, label='Avg Toll ($)', color='#2E86C1', alpha=0.8)
    ax.bar(x + w / 2, time_vals, w, label='Free-flow Time (min)', color='#E74C3C', alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8, rotation=30)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    ax.set_title('(a) Toll vs Free-Flow Travel Time', fontsize=11, fontweight='bold')
    ax.set_ylabel('Value')

    # --- (b) Toll as % of link cost ---
    ax = axes[1]
    # avg link_costs on toll links
    pct_vals = []
    for u, v, oid, tidx in unique_tolls:
        avg_toll = d_vfl['tolls'][:, tidx].mean()
        # Estimate total link cost: travel time cost (mu * time) + toll
        mu = config.get('reward', {}).get('mu', 5.0)
        avg_time = 0
        # get extended link IDs for this edge
        for ext_id in dl.toll_link_ids:
            link2 = dl.extended_links[ext_id]
            if link2.original_link_id is not None:
                u2 = int(tn.from_node[link2.original_link_id])
                v2 = int(tn.to_node[link2.original_link_id])
                if (min(u2, v2), max(u2, v2)) == (u, v):
                    avg_time = d_vfl['link_times'][:, ext_id].mean()
                    break
        # avg_time is already in hours; mu is in $/hour
        time_cost = mu * avg_time  # $/hour × hours = $
        total = time_cost + avg_toll if (time_cost + avg_toll) > 0 else 1.0
        pct_vals.append(avg_toll / total * 100)

    colors = ['#E74C3C' if p > 50 else '#F39C12' if p > 30 else '#27AE60' for p in pct_vals]
    ax.bar(x, pct_vals, color=colors, alpha=0.8, edgecolor='white')
    ax.axhline(50, color='red', ls='--', lw=1, alpha=0.7, label='50% threshold')
    ax.axhline(30, color='orange', ls='--', lw=1, alpha=0.7, label='30% threshold')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8, rotation=30)
    ax.set_ylabel('Toll as % of Total Link Cost')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title('(b) Toll Share in Total Link Cost', fontsize=11, fontweight='bold')

    # --- (c) Toll variation over time ---
    ax = axes[2]
    hours = np.arange(96) * 0.25
    for u, v, oid, tidx in unique_tolls:
        ax.plot(hours, d_vfl['tolls'][:, tidx], linewidth=1.2, label=f'{u}-{v}')
    ax.set_xlabel('Hour of Day', fontsize=10)
    ax.set_ylabel('Toll ($)', fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_title('(c) Toll Variation Over 24h', fontsize=11, fontweight='bold')

    fig.suptitle('Toll Magnitude Analysis', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')


# ── main ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Detailed traffic flow analysis')
    parser.add_argument('--strategy', type=str, default='A', choices=['A', 'B'],
                        help='Which strategy data to use')
    parser.add_argument('--rerun', action='store_true',
                        help='Re-run episodes (needed for toll/time data)')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--exp-dir', type=str, default=None,
                        help='Override experiment directory (checkpoint location)')
    args = parser.parse_args()

    if args.strategy == 'A':
        config_path = 'config/config.yaml'
        exp_dir = args.exp_dir or 'experiments/comparison_final/vfl_new'
        flow_dir = 'results/traffic_comparison'
        default_out = 'results/traffic_detail_A'
    else:
        config_path = 'config/traffic_analysis_config.yaml'
        exp_dir = args.exp_dir or 'experiments/traffic_analysis/vfl_new'
        flow_dir = 'results/traffic_analysis'
        default_out = 'results/traffic_detail_B'

    out_dir = args.output_dir or default_out
    os.makedirs(out_dir, exist_ok=True)

    config = load_config(config_path)
    env = CoupledEnvironment('data', config)
    dl = env.data_loader

    # Print toll link info
    tn = dl.tn_link_data
    print(f'Toll link IDs (directed): {dl.toll_link_ids}')
    toll_edges_info = set()
    for tid in dl.toll_link_ids:
        link = dl.extended_links[tid]
        oid = link.original_link_id
        if oid is not None:
            u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
            toll_edges_info.add((min(u, v), max(u, v)))
    print(f'Toll links (undirected): {sorted(toll_edges_info)}')

    # We always rerun to get toll/time data
    print('\nLoading checkpoint ...')
    trainer = SACTrainerNew(env, config, device=args.device)
    ckpt = torch.load(os.path.join(exp_dir, 'final_checkpoint.pt'),
                      map_location=args.device, weights_only=False)
    trainer.pdn_actor.load_state_dict(ckpt['pdn_actor'])
    trainer.tn_actor.load_state_dict(ckpt['tn_actor'])
    trainer.coordinator.q_network.load_state_dict(ckpt['q_network'])
    trainer.coordinator.target_q_network.load_state_dict(ckpt['target_q_network'])
    if 'obs_normalizer' in ckpt:
        trainer.obs_normalizer.set_state(ckpt['obs_normalizer'])
    if 'reward_scaler' in ckpt:
        trainer.reward_scaler.set_state(ckpt['reward_scaler'])
    trainer.pdn_actor.eval()
    trainer.tn_actor.eval()
    print('Checkpoint loaded.')

    print('\nRunning VFL-SAC scenario ...')
    d_vfl = run_scenario_ext(trainer, env, 'vfl')
    print('Running Baseline scenario ...')
    d_base = run_scenario_ext(trainer, env, 'baseline')
    print('Running No-Toll scenario ...')
    d_notoll = run_scenario_ext(trainer, env, 'no_toll')

    # Save extended data
    for tag, d in [('vfl', d_vfl), ('baseline', d_base), ('no_toll', d_notoll)]:
        np.savez(os.path.join(out_dir, f'{tag}_ext.npz'), **d)

    # ---- Generate all plots ----
    print('\n=== Generating plots ===')

    plot_peak_comparison(d_vfl, d_base, d_notoll, dl,
                         os.path.join(out_dir, 'peak_comparison.png'))

    plot_diff_maps(d_vfl, d_base, d_notoll, dl,
                   os.path.join(out_dir, 'diff_maps.png'))

    plot_toll_link_timeseries(d_vfl, d_base, d_notoll, dl,
                              os.path.join(out_dir, 'toll_link_timeseries.png'))

    plot_nontoll_spillover(d_vfl, d_base, dl,
                           os.path.join(out_dir, 'nontoll_spillover.png'))

    plot_toll_vs_cost(d_vfl, dl, config,
                      os.path.join(out_dir, 'toll_magnitude.png'))

    # ---- Summary statistics ----
    print('\n' + '=' * 60)
    print(f'Strategy {args.strategy} Detailed Analysis')
    print('=' * 60)

    # Peak-hour stats
    s, e = 68, 76
    for tag, d in [('VFL-SAC', d_vfl), ('Baseline', d_base), ('No Toll', d_notoll)]:
        avg = d['link_flows'][s:e].mean(axis=0)
        ef = aggregate_undirected_flows(avg, dl)
        vals = np.array(list(ef.values()))
        print(f'\n  [{tag}] Peak 17-19h:')
        print(f'    Flow range: {vals.min():.2f} - {vals.max():.2f}, mean={vals.mean():.2f}')

    # Toll stats
    if d_vfl['tolls'].shape[1] > 0:
        avg_toll = d_vfl['tolls'].mean(axis=0)
        max_toll = d_vfl['tolls'].max(axis=0)
        print(f'\n  VFL-SAC Toll stats:')
        print(f'    Avg toll per link: {avg_toll}')
        print(f'    Max toll per link: {max_toll}')
        print(f'    Overall avg: {avg_toll.mean():.3f}, max: {max_toll.max():.3f}')

    # Spillover check
    print(f'\n  Congestion spillover check (peak hours):')
    avg_v = d_vfl['link_flows'][s:e].mean(axis=0)
    avg_b = d_base['link_flows'][s:e].mean(axis=0)
    ef_v = aggregate_undirected_flows(avg_v, dl)
    ef_b = aggregate_undirected_flows(avg_b, dl)
    all_edges_set = set()
    for oid in range(tn.num_links):
        u, v = int(tn.from_node[oid]), int(tn.to_node[oid])
        all_edges_set.add((min(u, v), max(u, v)))
    nontoll = sorted(all_edges_set - toll_edges_info)
    for edge in nontoll:
        fv = ef_v.get(edge, 0)
        fb = ef_b.get(edge, 0)
        diff = fv - fb
        pct = diff / fb * 100 if fb > 0 else 0
        marker = ' ***' if pct > 5 else ''
        print(f'    Link {edge[0]:>2}-{edge[1]:<2}: '
              f'VFL={fv:6.2f}  Base={fb:6.2f}  '
              f'Diff={diff:+6.2f} ({pct:+5.1f}%){marker}')

    # ---- Carbon Emission & Cost Summary ----
    print(f'\n  === Carbon Emission Summary (24h) ===')
    for tag, d in [('VFL-SAC', d_vfl), ('Baseline', d_base), ('No Toll', d_notoll)]:
        total_carbon = np.sum(d['carbon_emission'])  # tons per day
        total_carbon_energy = np.sum(d['carbon_emission_energy'])
        total_carbon_gv = np.sum(d['carbon_emission_gv'])
        total_carbon_cost = np.sum(d['carbon_cost'])
        total_congestion_cost = np.sum(d['congestion_cost'])
        total_reward = np.sum(d['reward'])
        total_ev_rev = np.sum(d['ev_charging_revenue'])
        total_gen_cost = np.sum(d['total_gen_cost'])
        total_v_viol = np.sum(d['voltage_violation'])
        print(f'\n  [{tag}]:')
        print(f'    Total Carbon Emission:  {total_carbon:.4f} tons CO2/day')
        print(f'      - Energy (grid+local): {total_carbon_energy:.4f} tons')
        print(f'      - GV tailpipe:         {total_carbon_gv:.4f} tons')
        print(f'    Carbon Cost:            ${total_carbon_cost:.2f}/day')
        print(f'    Congestion Cost:        ${total_congestion_cost:.2f}/day')
        print(f'    EV Charging Revenue:    ${total_ev_rev:.2f}/day')
        print(f'    Generation Cost:        ${total_gen_cost:.2f}/day')
        print(f'    Voltage Violation:      ${total_v_viol:.4f}')
        print(f'    Total Reward:           ${total_reward:.2f}/day')

    # Peak-hour carbon comparison
    print(f'\n  === Peak-hour Carbon (17:00-19:00) ===')
    for tag, d in [('VFL-SAC', d_vfl), ('Baseline', d_base), ('No Toll', d_notoll)]:
        peak_carbon = np.sum(d['carbon_emission'][s:e])
        peak_gv = np.sum(d['carbon_emission_gv'][s:e])
        peak_energy = np.sum(d['carbon_emission_energy'][s:e])
        print(f'  [{tag}] Peak carbon: {peak_carbon:.4f} tons '
              f'(energy={peak_energy:.4f}, GV={peak_gv:.4f})')

    print('=' * 60)
    print(f'All outputs in: {out_dir}')


if __name__ == '__main__':
    main()
