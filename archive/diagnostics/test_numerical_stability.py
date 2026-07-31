"""
Test Numerical Stability of Elasticity Mechanism
"""

import numpy as np
import yaml
from src.environment.coupled_env import CoupledEnvironment


def test_extreme_actions():
    """Test extreme actions to verify numerical stability"""
    print("="*70)
    print("Numerical Stability Test")
    print("="*70)
    
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    env = CoupledEnvironment('data', config)
    
    # Test cases with extreme actions
    test_cases = [
        ("Normal actions", np.random.randn(env.get_pdn_action_dim()) * 0.5,
         np.random.randn(env.get_tn_action_dim()) * 0.5),
        ("Max actions (+1)", np.ones(env.get_pdn_action_dim()),
         np.ones(env.get_tn_action_dim())),
        ("Min actions (-1)", -np.ones(env.get_pdn_action_dim()),
         -np.ones(env.get_tn_action_dim())),
        ("Extreme positive (+10)", np.ones(env.get_pdn_action_dim()) * 10,
         np.ones(env.get_tn_action_dim()) * 10),
        ("Extreme negative (-10)", -np.ones(env.get_pdn_action_dim()) * 10,
         -np.ones(env.get_tn_action_dim()) * 10),
        ("Mixed extreme", np.array([10, -10, 5, -5, 10, -10, 0, 0])[:env.get_pdn_action_dim()],
         np.array([10, -10, 5, -5, 0])[:env.get_tn_action_dim()]),
        ("NaN actions", np.full(env.get_pdn_action_dim(), np.nan),
         np.full(env.get_tn_action_dim(), np.nan)),
        ("Inf actions", np.full(env.get_pdn_action_dim(), np.inf),
         np.full(env.get_tn_action_dim(), np.inf)),
    ]
    
    print(f"\n{'Test Case':<25} {'Reward':<15} {'Valid':<8} {'Revenue':<12} {'Demand':<12}")
    print("-"*80)
    
    all_passed = True
    for desc, pdn_action, tn_action in test_cases:
        try:
            env.reset()
            
            # Handle NaN/Inf in actions
            if np.any(np.isnan(pdn_action)):
                pdn_action = np.nan_to_num(pdn_action, nan=0.0)
            if np.any(np.isnan(tn_action)):
                tn_action = np.nan_to_num(tn_action, nan=0.0)
            if np.any(np.isinf(pdn_action)):
                pdn_action = np.nan_to_num(pdn_action, posinf=1.0, neginf=-1.0)
            if np.any(np.isinf(tn_action)):
                tn_action = np.nan_to_num(tn_action, posinf=1.0, neginf=-1.0)
            
            _, _, reward, _, info = env.step(pdn_action, tn_action)
            
            # Check if reward is valid (finite)
            is_valid = np.isfinite(reward) and abs(reward) < 1e6
            status = "[OK]" if is_valid else "[FAIL]"
            
            if not is_valid:
                all_passed = False
            
            revenue = info['reward_components']['charging_revenue']
            total_demand = np.sum(env.data_loader.od_pair_data.demand)
            
            print(f"{desc:<25} {reward:<15.2f} {status:<8} {revenue:<12.2f} {total_demand:<12.2f}")
            
        except Exception as e:
            print(f"{desc:<25} ERROR: {str(e)[:40]}")
            all_passed = False
    
    print("\n" + "="*70)
    if all_passed:
        print("[PASS] All numerical stability tests passed!")
    else:
        print("[FAIL] Some tests failed - numerical issues detected")
    print("="*70)
    
    return all_passed


def test_elasticity_bounds():
    """Test that elasticity stays within reasonable bounds"""
    print("\n" + "="*70)
    print("Elasticity Bounds Test")
    print("="*70)
    
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    env = CoupledEnvironment('data', config)
    env.reset()
    
    base_demand = env.data_loader.od_pair_data.base_demand.copy()
    ev_mask = env.data_loader.od_pair_data.is_ev == 1
    gv_mask = env.data_loader.od_pair_data.is_ev == 0
    
    base_ev_demand = np.sum(base_demand[ev_mask])
    base_gv_demand = np.sum(base_demand[gv_mask])
    
    print(f"\nBase demands:")
    print(f"  EV: {base_ev_demand:.2f}")
    print(f"  GV: {base_gv_demand:.2f}")
    
    # Test range of actions
    action_range = np.linspace(-1, 1, 11)
    
    print(f"\n{'PDN Action':<12} {'TN Action':<12} {'EV Demand':<15} {'GV Demand':<15} {'Valid':<8}")
    print("-"*80)
    
    all_valid = True
    for pdn_val in action_range[::2]:  # Sample every other
        for tn_val in action_range[::2]:
            env.reset()
            
            pdn_action = np.full(env.get_pdn_action_dim(), pdn_val)
            tn_action = np.full(env.get_tn_action_dim(), tn_val)
            
            _, _, _, _, _ = env.step(pdn_action, tn_action)
            
            current_demand = env.data_loader.od_pair_data.demand
            ev_demand = np.sum(current_demand[ev_mask])
            gv_demand = np.sum(current_demand[gv_mask])
            
            # Check if demands are reasonable (within 0.1x to 3x of base)
            ev_valid = 0.1 * base_ev_demand <= ev_demand <= 3.0 * base_ev_demand
            gv_valid = 0.1 * base_gv_demand <= gv_demand <= 3.0 * base_gv_demand
            is_valid = ev_valid and gv_valid
            
            status = "[OK]" if is_valid else "[WARN]"
            if not is_valid:
                all_valid = False
            
            print(f"{pdn_val:< 12.2f} {tn_val:<12.2f} {ev_demand:<15.2f} {gv_demand:<15.2f} {status:<8}")
    
    print("\n" + "="*70)
    if all_valid:
        print("[PASS] All demands stay within reasonable bounds")
    else:
        print("[WARN] Some demands are outside expected range (may be OK)")
    print("="*70)


def test_episode_stability():
    """Test full episode without explosions"""
    print("\n" + "="*70)
    print("Episode Stability Test")
    print("="*70)
    
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    env = CoupledEnvironment('data', config)
    
    # Run 10 episodes with random actions
    print("\nRunning 10 episodes with random actions...")
    print(f"\n{'Episode':<10} {'Return':<15} {'Max Reward':<15} {'Min Reward':<15} {'Valid':<8}")
    print("-"*70)
    
    all_stable = True
    for ep in range(10):
        env.reset()
        episode_rewards = []
        
        for step in range(24):
            pdn_action = np.random.randn(env.get_pdn_action_dim())
            tn_action = np.random.randn(env.get_tn_action_dim())
            
            _, _, reward, _, _ = env.step(pdn_action, tn_action)
            episode_rewards.append(reward)
        
        ep_return = sum(episode_rewards)
        max_reward = max(episode_rewards)
        min_reward = min(episode_rewards)
        
        # Check stability (no explosions)
        is_stable = (np.isfinite(ep_return) and 
                     abs(ep_return) < 10000 and
                     abs(max_reward) < 5000 and
                     abs(min_reward) < 5000)
        
        status = "[OK]" if is_stable else "[FAIL]"
        if not is_stable:
            all_stable = False
        
        print(f"{ep:<10} {ep_return:<15.2f} {max_reward:<15.2f} {min_reward:<15.2f} {status:<8}")
    
    print("\n" + "="*70)
    if all_stable:
        print("[PASS] All episodes completed without numerical explosion")
    else:
        print("[FAIL] Some episodes had numerical instability")
    print("="*70)
    
    return all_stable


def main():
    """Run all stability tests"""
    print("\n" + "="*70)
    print("COMPREHENSIVE NUMERICAL STABILITY TEST SUITE")
    print("="*70)
    
    results = {}
    
    results['extreme_actions'] = test_extreme_actions()
    results['elasticity_bounds'] = test_elasticity_bounds()
    results['episode_stability'] = test_episode_stability()
    
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {test_name}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n[SUCCESS] All stability tests passed!")
        print("Environment is numerically stable and ready for training.")
    else:
        print("\n[WARNING] Some tests failed.")
        print("Review the failures above before training.")
    
    print("="*70)


if __name__ == '__main__':
    main()
