"""
Test Environment Sanity Check
Verify that the environment works correctly with elasticity but no uncertainty
"""

import numpy as np
import yaml
from src.environment.coupled_env import CoupledEnvironment


def test_basic_functionality():
    """Test basic environment functionality"""
    print("="*70)
    print("Environment Sanity Check")
    print("="*70)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Print configuration status
    print("\n配置状态:")
    print(f"  需求弹性: {config['demand_elasticity']['enable']}")
    print(f"  需求不确定性: {config['uncertainty']['demand_uncertainty']}")
    print(f"  天气不确定性: {config['uncertainty']['renewable_uncertainty']}")
    print(f"  负荷不确定性: {config['uncertainty']['load_uncertainty']}")
    
    # Create environment
    env = CoupledEnvironment('data', config)
    
    print(f"\n环境信息:")
    print(f"  PDN action dim: {env.get_pdn_action_dim()}")
    print(f"  TN action dim: {env.get_tn_action_dim()}")
    print(f"  Episode length: {env.episode_length}")
    
    # Test random actions
    print("\n" + "="*70)
    print("测试随机动作 (10个step)")
    print("="*70)
    
    pdn_obs, tn_obs = env.reset()
    
    print(f"\n{'Step':<6} {'Reward':<12} {'Charging Rev':<15} {'Congestion':<12} {'Carbon':<12}")
    print("-"*70)
    
    rewards = []
    for step in range(10):
        # Random actions in [-1, 1]
        pdn_action = np.random.randn(env.get_pdn_action_dim())
        tn_action = np.random.randn(env.get_tn_action_dim())
        
        pdn_obs, tn_obs, reward, done, info = env.step(pdn_action, tn_action)
        
        rc = info['reward_components']
        rewards.append(reward)
        
        print(f"{step:<6} {reward:<12.2f} {rc['charging_revenue']:<15.2f} "
              f"{rc['congestion_cost']:<12.2f} {rc['carbon_cost']:<12.2f}")
    
    print("-"*70)
    print(f"平均奖励: {np.mean(rewards):.2f}")
    print(f"奖励范围: [{min(rewards):.2f}, {max(rewards):.2f}]")
    
    # Test extreme actions
    print("\n" + "="*70)
    print("测试极端动作")
    print("="*70)
    
    test_cases = [
        ("零动作 (基准价格)", np.zeros(env.get_pdn_action_dim()), 
         np.zeros(env.get_tn_action_dim())),
        ("最低价格/收费", -np.ones(env.get_pdn_action_dim()), 
         -np.ones(env.get_tn_action_dim())),
        ("最高价格/收费", np.ones(env.get_pdn_action_dim()), 
         np.ones(env.get_tn_action_dim())),
    ]
    
    print(f"\n{'场景':<20} {'Reward':<12} {'Revenue':<12} {'Congestion':<12} {'Carbon':<12}")
    print("-"*70)
    
    for desc, pdn_act, tn_act in test_cases:
        env.reset()
        _, _, reward, _, info = env.step(pdn_act, tn_act)
        rc = info['reward_components']
        
        print(f"{desc:<20} {reward:<12.2f} {rc['charging_revenue']:<12.2f} "
              f"{rc['congestion_cost']:<12.2f} {rc['carbon_cost']:<12.2f}")
    
    # Test demand elasticity effect
    print("\n" + "="*70)
    print("测试需求弹性效果")
    print("="*70)
    
    env.reset()
    base_demand = env.data_loader.od_pair_data.base_demand.copy()
    ev_mask = env.data_loader.od_pair_data.is_ev == 1
    gv_mask = env.data_loader.od_pair_data.is_ev == 0
    
    print(f"\n基础需求:")
    print(f"  EV总需求: {np.sum(base_demand[ev_mask]):.2f} 辆")
    print(f"  GV总需求: {np.sum(base_demand[gv_mask]):.2f} 辆")
    print(f"  总需求: {np.sum(base_demand):.2f} 辆")
    
    # Low price/toll
    env.reset()
    pdn_action = -np.ones(env.get_pdn_action_dim()) * 0.5  # Low price
    tn_action = -np.ones(env.get_tn_action_dim()) * 0.8    # Low toll
    _, _, _, _, _ = env.step(pdn_action, tn_action)
    
    demand_low = env.data_loader.od_pair_data.demand.copy()
    print(f"\n低价格/低收费后:")
    print(f"  EV总需求: {np.sum(demand_low[ev_mask]):.2f} 辆 "
          f"({(np.sum(demand_low[ev_mask])/np.sum(base_demand[ev_mask])-1)*100:+.1f}%)")
    print(f"  GV总需求: {np.sum(demand_low[gv_mask]):.2f} 辆 "
          f"({(np.sum(demand_low[gv_mask])/np.sum(base_demand[gv_mask])-1)*100:+.1f}%)")
    
    # High price/toll
    env.reset()
    pdn_action = np.ones(env.get_pdn_action_dim()) * 0.5   # High price
    tn_action = np.ones(env.get_tn_action_dim()) * 0.8     # High toll
    _, _, _, _, _ = env.step(pdn_action, tn_action)
    
    demand_high = env.data_loader.od_pair_data.demand.copy()
    print(f"\n高价格/高收费后:")
    print(f"  EV总需求: {np.sum(demand_high[ev_mask]):.2f} 辆 "
          f"({(np.sum(demand_high[ev_mask])/np.sum(base_demand[ev_mask])-1)*100:+.1f}%)")
    print(f"  GV总需求: {np.sum(demand_high[gv_mask]):.2f} 辆 "
          f"({(np.sum(demand_high[gv_mask])/np.sum(base_demand[gv_mask])-1)*100:+.1f}%)")
    
    # Check if reward scale is reasonable
    print("\n" + "="*70)
    print("奖励尺度检查")
    print("="*70)
    
    # Run full episode
    env.reset()
    episode_rewards = []
    for step in range(24):
        pdn_action = np.random.randn(env.get_pdn_action_dim())
        tn_action = np.random.randn(env.get_tn_action_dim())
        _, _, reward, _, _ = env.step(pdn_action, tn_action)
        episode_rewards.append(reward)
    
    episode_return = sum(episode_rewards)
    avg_reward = np.mean(episode_rewards)
    
    print(f"\n随机策略完整episode:")
    print(f"  Episode return: {episode_return:.2f}")
    print(f"  Average reward: {avg_reward:.2f}")
    print(f"  Reward std: {np.std(episode_rewards):.2f}")
    print(f"  Reward range: [{min(episode_rewards):.2f}, {max(episode_rewards):.2f}]")
    
    # Check if in reasonable range
    print(f"\n当前reward_scale设置:")
    print(f"  Min: {config['normalization']['reward_scale_min']}")
    print(f"  Max: {config['normalization']['reward_scale_max']}")
    
    if abs(avg_reward) > abs(config['normalization']['reward_scale_max']):
        print(f"\n[WARNING] 平均奖励超出scale范围!")
        suggested_scale = max(abs(min(episode_rewards)), abs(max(episode_rewards))) * 1.5
        print(f"   建议设置: +/-{suggested_scale:.0f}")
    else:
        print(f"\n[OK] 奖励尺度合理")
    
    print("\n" + "="*70)
    print("测试完成!")
    print("="*70)


if __name__ == '__main__':
    test_basic_functionality()
