"""
验证更新效果的测试脚本
快速检查household收益是否正确计算
"""

import sys
sys.path.insert(0, 'src')

import yaml
import numpy as np

print("="*80)
print("验证更新效果")
print("="*80)

# 加载配置
with open('config/config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

print("\n1. 检查配置更新...")
print(f"  ✓ replay_buffer_size: {config['training']['replay_buffer_size']}")
print(f"  ✓ use_lr_scheduler: {config['sac'].get('use_lr_scheduler', False)}")
print(f"  ✓ lr_decay_start: {config['sac'].get('lr_decay_start', 'N/A')}")
print(f"  ✓ lr_decay_rate: {config['sac'].get('lr_decay_rate', 'N/A')}")
print(f"  ✓ target_entropy_late: {config['sac'].get('target_entropy_late', 'N/A')}")
print(f"  ✓ entropy_decay_start: {config['sac'].get('entropy_decay_start', 'N/A')}")

# 创建环境并测试
print("\n2. 测试Household售电收益计算...")
from src.environment.coupled_env import CoupledEnvironment

try:
    env = CoupledEnvironment('data', config)
    env.reset()
    
    # 执行一步（零动作）
    pdn_action = np.zeros(8)
    tn_action = np.zeros(len(env.traffic_network.toll_link_ids))
    
    pdn_obs, tn_obs, reward, done, info = env.step(pdn_action, tn_action)
    
    # 检查reward components
    components = info.get('reward_components', {})
    
    print(f"\n  奖励组成（单步）:")
    if 'ev_charging_revenue' in components:
        print(f"    ✓ EV充电收益: ${components['ev_charging_revenue']:.2f}")
    if 'household_revenue' in components:
        print(f"    ✓ Household售电: ${components['household_revenue']:.2f}")
        if components['household_revenue'] > 0:
            print(f"      [新增功能工作正常！]")
        else:
            print(f"      [警告：household收益为0]")
    if 'total_revenue' in components:
        print(f"    ✓ 总收益: ${components['total_revenue']:.2f}")
    
    print(f"\n  成本组成（单步）:")
    print(f"    - 本地发电: ${components.get('local_gen_cost', 0):.2f}")
    print(f"    - 购电成本: ${components.get('grid_purchase_cost', 0):.2f}")
    print(f"    - 拥堵成本: ${components.get('congestion_cost', 0):.2f}")
    print(f"    - 碳成本: ${components.get('carbon_cost', 0):.2f}")
    
    print(f"\n  = 单步奖励: ${reward:.2f}")
    
    # 估算日收益
    if 'household_revenue' in components and 'ev_charging_revenue' in components:
        daily_household = components['household_revenue'] * 24
        daily_ev = components['ev_charging_revenue'] * 24
        daily_total = daily_household + daily_ev
        
        print(f"\n  估算日收益（24小时）:")
        print(f"    • EV充电: ${daily_ev:.2f}/day")
        print(f"    • Household售电: ${daily_household:.2f}/day")
        print(f"    • 总收益: ${daily_total:.2f}/day")
        
        if daily_household > 1500:
            print(f"\n  ✓ Household收益在合理范围（预期约$1,980/day）")
        else:
            print(f"\n  ! Household收益偏低（预期约$1,980/day）")
    
    print("\n3. 检查power_grid.py中的info字段...")
    power_info = info.get('power', {})
    if 'total_household_load' in power_info:
        print(f"  ✓ total_household_load字段存在")
        print(f"    值: {power_info['total_household_load']:.3f} MW")
    else:
        print(f"  ✗ total_household_load字段缺失！")
    
    if 'market_price' in power_info:
        print(f"  ✓ market_price字段存在")
        print(f"    值: ${power_info['market_price']:.2f}/MWh")
    else:
        print(f"  ✗ market_price字段缺失！")
    
    print("\n" + "="*80)
    print("验证完成！")
    print("="*80)
    print("\n如果上面显示household收益 > $0，说明更新成功！")
    print("可以开始重新训练：")
    print("  python run_comparison.py --episodes 1500 --device cuda")
    
except Exception as e:
    print(f"\n✗ 测试过程中出错: {e}")
    import traceback
    traceback.print_exc()
    print("\n请检查代码修改是否正确")
