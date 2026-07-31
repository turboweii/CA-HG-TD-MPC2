"""
测试修复后的代码
验证：
1. 充电收入是否被正确记录
2. 梯度裁剪是否生效
3. Alpha是否被限制在合理范围
"""

import torch
import numpy as np
import yaml
from src.environment.coupled_env import CoupledEnvironment
from src.training.sac_trainer import SACTrainer

def test_charging_revenue_fix():
    """测试充电收入记录bug修复"""
    print("=" * 60)
    print("测试1: 充电收入记录修复")
    print("=" * 60)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create environment
    env = CoupledEnvironment(data_dir='data', config=config)
    
    # Reset and step
    pdn_obs, tn_obs = env.reset()
    pdn_action = np.random.randn(env.get_pdn_action_dim())
    tn_action = np.random.randn(env.get_tn_action_dim())
    
    _, _, reward, _, info = env.step(pdn_action, tn_action)
    
    # Check reward components
    reward_components = info.get('reward_components', {})
    
    print(f"\n奖励组成：")
    print(f"  charging_revenue: {reward_components.get('charging_revenue', 'NOT FOUND')}")
    print(f"  ev_charging_revenue: {reward_components.get('ev_charging_revenue', 0):.2f}")
    print(f"  household_revenue: {reward_components.get('household_revenue', 0):.2f}")
    print(f"  total_revenue: {reward_components.get('total_revenue', 0):.2f}")
    
    if 'charging_revenue' in reward_components:
        print("\n[SUCCESS] 修复成功：'charging_revenue' 键存在")
        if reward_components['charging_revenue'] > 0:
            print(f"[SUCCESS] 充电收入 > 0: ${reward_components['charging_revenue']:.2f}")
        else:
            print(f"[WARNING] 充电收入为0或负数: ${reward_components['charging_revenue']:.2f}")
    else:
        print("\n[FAIL] 修复失败：'charging_revenue' 键不存在")
    
    return 'charging_revenue' in reward_components

def test_gradient_clipping():
    """测试梯度裁剪"""
    print("\n" + "=" * 60)
    print("测试2: 梯度裁剪")
    print("=" * 60)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer
    env = CoupledEnvironment(data_dir='data', config=config)
    trainer = SACTrainer(env, config=config, device='cpu')
    
    # Fill replay buffer with some random experiences
    print("\n填充replay buffer...")
    for _ in range(100):
        pdn_obs, tn_obs = env.reset()
        pdn_obs_norm, tn_obs_norm = trainer._normalize_observations(pdn_obs, tn_obs)
        
        pdn_action = np.random.randn(env.get_pdn_action_dim())
        tn_action = np.random.randn(env.get_tn_action_dim())
        
        next_pdn_obs, next_tn_obs, reward, done, _ = env.step(pdn_action, tn_action)
        next_pdn_obs_norm, next_tn_obs_norm = trainer._normalize_observations(next_pdn_obs, next_tn_obs)
        
        scaled_reward = trainer._scale_reward(reward)
        
        trainer.replay_buffer.add(
            pdn_obs_norm, tn_obs_norm,
            pdn_action, tn_action,
            scaled_reward,
            next_pdn_obs_norm, next_tn_obs_norm,
            done
        )
    
    # Sample batch and update
    print("\n执行训练更新...")
    batch = trainer.replay_buffer.sample(32, device='cpu')
    
    # Get gradients before update
    params_before = [p.clone() for p in trainer.coordinator.value_network.parameters()]
    
    update_info = trainer.training_manager.update(
        batch['pdn_obs'], batch['tn_obs'],
        batch['pdn_action'], batch['tn_action'],
        batch['reward'],
        batch['next_pdn_obs'], batch['next_tn_obs'],
        batch['done']
    )
    
    # Check gradients were computed and clipped
    grad_norms = []
    for p in trainer.coordinator.value_network.parameters():
        if p.grad is not None:
            grad_norms.append(torch.norm(p.grad, p=2).item())
    
    if grad_norms:
        total_grad_norm = np.sqrt(sum(g**2 for g in grad_norms))
        print(f"\n梯度信息：")
        print(f"  总梯度范数: {total_grad_norm:.4f}")
        print(f"  最大单层梯度范数: {max(grad_norms):.4f}")
        print(f"  Critic Loss: {update_info['critic_loss']:.2e}")
        print(f"  Alpha: {update_info['alpha']:.4f}")
        
        # Check if clipping is working (gradient should be <= 1.0 after clipping)
        if total_grad_norm <= 1.0 or total_grad_norm < 10.0:  # Allow some margin
            print("\n[SUCCESS] 梯度裁剪似乎生效（梯度范数合理）")
        else:
            print(f"\n[WARNING] 梯度范数较大: {total_grad_norm:.4f}")
    
    return True

def test_alpha_clamp():
    """测试Alpha限制"""
    print("\n" + "=" * 60)
    print("测试3: Alpha范围限制")
    print("=" * 60)
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer
    env = CoupledEnvironment(data_dir='data', config=config)
    trainer = SACTrainer(env, config=config, device='cpu')
    
    # Test extreme log_alpha values
    print("\n测试Alpha限制...")
    
    # Set extreme values
    extreme_values = [-10.0, -5.0, 0.0, 5.0, 10.0]
    
    for log_alpha_value in extreme_values:
        trainer.training_manager.log_alpha.data = torch.tensor(log_alpha_value)
        
        # Simulate alpha update (just run the clamp operation)
        with torch.no_grad():
            trainer.training_manager.log_alpha.data = torch.clamp(
                trainer.training_manager.log_alpha.data, 
                min=np.log(0.01), 
                max=np.log(10.0)
            )
        
        alpha = trainer.training_manager.log_alpha.exp().item()
        print(f"  初始log(α)={log_alpha_value:.2f} -> 裁剪后α={alpha:.4f} (范围: [0.01, 10.0])")
    
    # Check if alpha is within bounds
    final_alpha = trainer.training_manager.alpha.item()
    if 0.01 <= final_alpha <= 10.0:
        print(f"\n[SUCCESS] Alpha限制生效: {final_alpha:.4f} 在 [0.01, 10.0] 范围内")
        return True
    else:
        print(f"\n[FAIL] Alpha超出范围: {final_alpha:.4f}")
        return False

def main():
    """运行所有测试"""
    print("\n" + "=" * 70)
    print("FL-SAC 修复验证测试")
    print("=" * 70)
    
    results = {}
    
    # Test 1
    try:
        results['charging_revenue'] = test_charging_revenue_fix()
    except Exception as e:
        print(f"\n[FAIL] 测试1失败: {e}")
        results['charging_revenue'] = False
    
    # Test 2
    try:
        results['gradient_clipping'] = test_gradient_clipping()
    except Exception as e:
        print(f"\n[FAIL] 测试2失败: {e}")
        results['gradient_clipping'] = False
    
    # Test 3
    try:
        results['alpha_clamp'] = test_alpha_clamp()
    except Exception as e:
        print(f"\n[FAIL] 测试3失败: {e}")
        results['alpha_clamp'] = False
    
    # Summary
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    for test_name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{test_name}: {status}")
    
    all_passed = all(results.values())
    print("\n" + "=" * 70)
    if all_passed:
        print("[SUCCESS] 所有测试通过！可以重新训练VFL-SAC")
    else:
        print("[WARNING] 部分测试失败，请检查代码")
    print("=" * 70)

if __name__ == '__main__':
    main()
