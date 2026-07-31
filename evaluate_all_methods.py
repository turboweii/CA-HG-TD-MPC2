"""
Evaluate all 6 methods deterministically and compare carbon emissions, congestion costs, etc.
Loads each method's final checkpoint and runs one deterministic episode.
"""
import os
import sys
import json
import yaml
import numpy as np
import torch
import argparse

sys.path.insert(0, '.')

from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer_new import SACTrainerNew
from src.training.ctde_trainer import CTDESACTrainer
from src.training.ctde_td3_trainer import CTDETD3Trainer
from src.training.ctde_ddpg_trainer import CTDEDDPGTrainer
from src.training.ctde_ppo_trainer import CTDEPPOTrainer
from src.training.independent_trainer import IndependentSACTrainer


def load_config(p):
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


TRAINER_MAP = {
    'vfl_new':     SACTrainerNew,
    'ctde':        CTDESACTrainer,
    'ctde_td3':    CTDETD3Trainer,
    'ctde_ddpg':   CTDEDDPGTrainer,
    'ctde_ppo':    CTDEPPOTrainer,
    'independent': IndependentSACTrainer,
}

METHOD_NAMES = {
    'vfl_new':     'VFL-SAC-New',
    'ctde':        'CTDE-SAC',
    'ctde_td3':    'CTDE-TD3',
    'ctde_ddpg':   'CTDE-DDPG',
    'ctde_ppo':    'CTDE-PPO',
    'independent': 'Independent-SAC',
}


def run_deterministic_episode(trainer, env, method_key, num_steps=96):
    """Run one deterministic episode, collecting all reward components."""
    pdn_obs, tn_obs = env.reset()
    pdn_n, tn_n = trainer._normalize_observations(pdn_obs, tn_obs, update=False)

    total_reward = 0.0
    components = {}

    for t in range(num_steps):
        if method_key == 'independent':
            pdn_act = trainer.pdn_agent.get_action(pdn_n, deterministic=True)
            tn_act = trainer.tn_agent.get_action(tn_n, deterministic=True)
        else:
            pdn_act, tn_act = trainer._get_action(pdn_n, tn_n, deterministic=True)

        next_pdn, next_tn, r, done, info = env.step(pdn_act, tn_act)
        total_reward += r

        rc = info.get('reward_components', {})
        for k, v in rc.items():
            if isinstance(v, (int, float, np.floating)):
                components.setdefault(k, 0.0)
                components[k] += float(v)

        pdn_n, tn_n = trainer._normalize_observations(next_pdn, next_tn, update=False)
        if done:
            break

    return total_reward, components


def run_baseline_episode(env, num_steps=96):
    """Run baseline (no optimization) episode."""
    pdn_obs, tn_obs = env.reset()
    pdn_dim = env.get_pdn_action_dim()
    tn_dim = env.get_tn_action_dim()

    total_reward = 0.0
    components = {}

    for t in range(num_steps):
        pdn_act = np.zeros(pdn_dim, np.float32)
        tn_act = -np.ones(tn_dim, np.float32)

        next_pdn, next_tn, r, done, info = env.step(pdn_act, tn_act)
        total_reward += r

        rc = info.get('reward_components', {})
        for k, v in rc.items():
            if isinstance(v, (int, float, np.floating)):
                components.setdefault(k, 0.0)
                components[k] += float(v)

        if done:
            break

    return total_reward, components


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-dir', type=str, required=True,
                        help='Path to comparison experiment directory')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path')
    args = parser.parse_args()

    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        config_path = 'config/config.yaml'
    config = load_config(config_path)

    env = CoupledEnvironment('data', config)
    carbon_price = config.get('reward', {}).get('carbon_price', 5.0)

    results = {}

    # Baseline
    print("Evaluating Baseline (no optimization)...")
    base_reward, base_comp = run_baseline_episode(env)
    results['Baseline'] = {
        'total_reward': base_reward,
        'carbon_emission_total': base_comp.get('carbon_emission', 0),
        'carbon_emission_energy': base_comp.get('carbon_emission_energy', 0),
        'carbon_emission_gv': base_comp.get('carbon_emission_gv', 0),
        'carbon_cost': base_comp.get('carbon_cost', 0),
        'congestion_cost': base_comp.get('congestion_cost', 0),
        'ev_charging_revenue': base_comp.get('ev_charging_revenue', 0),
        'total_gen_cost': base_comp.get('total_gen_cost', 0),
        'voltage_violation': base_comp.get('voltage_violation', 0),
    }
    print(f"  Baseline: Reward={base_reward:.2f}, "
          f"Carbon={base_comp.get('carbon_emission',0):.4f} tons, "
          f"Congestion=${base_comp.get('congestion_cost',0):.2f}")

    # Each method
    methods = ['vfl_new', 'ctde', 'ctde_td3', 'ctde_ddpg', 'ctde_ppo', 'independent']
    for method_key in methods:
        method_dir = os.path.join(exp_dir, method_key)
        ckpt_path = os.path.join(method_dir, 'final_checkpoint.pt')
        if not os.path.exists(ckpt_path):
            print(f"  Skipping {method_key}: no checkpoint found")
            continue

        name = METHOD_NAMES[method_key]
        print(f"\nEvaluating {name}...")

        TrainerClass = TRAINER_MAP[method_key]
        trainer = TrainerClass(env, config, device=args.device)
        trainer.load_checkpoint(ckpt_path)

        # Set eval mode
        if method_key == 'independent':
            trainer.pdn_agent.actor.eval()
            trainer.tn_agent.actor.eval()
        else:
            trainer.pdn_actor.eval()
            trainer.tn_actor.eval()

        reward, comp = run_deterministic_episode(trainer, env, method_key)

        carbon_total = comp.get('carbon_emission', 0)
        carbon_energy = comp.get('carbon_emission_energy', 0)
        carbon_gv = comp.get('carbon_emission_gv', 0)
        cong_cost = comp.get('congestion_cost', 0)

        results[name] = {
            'total_reward': reward,
            'carbon_emission_total': carbon_total,
            'carbon_emission_energy': carbon_energy,
            'carbon_emission_gv': carbon_gv,
            'carbon_cost': comp.get('carbon_cost', 0),
            'congestion_cost': cong_cost,
            'ev_charging_revenue': comp.get('ev_charging_revenue', 0),
            'total_gen_cost': comp.get('total_gen_cost', 0),
            'voltage_violation': comp.get('voltage_violation', 0),
        }

        # Relative to baseline
        d_carbon = carbon_total - results['Baseline']['carbon_emission_total']
        d_cong = cong_cost - results['Baseline']['congestion_cost']
        d_reward = reward - base_reward

        print(f"  {name}: Reward={reward:.2f} ({d_reward:+.2f}), "
              f"Carbon={carbon_total:.4f} tons ({d_carbon:+.4f}), "
              f"Congestion=${cong_cost:.2f} ({d_cong:+.2f})")

    # Summary table
    print("\n" + "=" * 100)
    print(f"{'Method':<20} {'Reward':>10} {'Carbon(tons)':>14} {'GV CO2':>10} "
          f"{'CongCost($)':>12} {'CarbCost($)':>12} {'EV Rev($)':>10}")
    print("-" * 100)
    for name in ['Baseline'] + [METHOD_NAMES[m] for m in methods if METHOD_NAMES[m] in results]:
        r = results[name]
        print(f"{name:<20} {r['total_reward']:>10.2f} {r['carbon_emission_total']:>14.4f} "
              f"{r['carbon_emission_gv']:>10.4f} {r['congestion_cost']:>12.2f} "
              f"{r['carbon_cost']:>12.2f} {r['ev_charging_revenue']:>10.2f}")
    print("=" * 100)

    # Relative improvement table
    print(f"\n{'Method':<20} {'dReward':>10} {'dCarbon':>10} {'dCarbon%':>10} "
          f"{'dCong':>10} {'dCong%':>10}")
    print("-" * 80)
    base_carbon = results['Baseline']['carbon_emission_total']
    base_cong = results['Baseline']['congestion_cost']
    for name in [METHOD_NAMES[m] for m in methods if METHOD_NAMES[m] in results]:
        r = results[name]
        dc = r['carbon_emission_total'] - base_carbon
        dcong = r['congestion_cost'] - base_cong
        dr = r['total_reward'] - base_reward
        pct_c = dc / base_carbon * 100 if base_carbon > 0 else 0
        pct_cong = dcong / base_cong * 100 if base_cong > 0 else 0
        print(f"{name:<20} {dr:>+10.2f} {dc:>+10.4f} {pct_c:>+9.2f}% "
              f"{dcong:>+10.2f} {pct_cong:>+9.2f}%")
    print("=" * 80)

    # Save JSON
    out_path = args.output or os.path.join(exp_dir, 'evaluation_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
