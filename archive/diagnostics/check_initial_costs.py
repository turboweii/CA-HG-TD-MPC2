"""查看初始实验中的碳排放费用、交通拥堵费用和充电费用"""
import json
import numpy as np
import os

def load_and_show(exp_dir, method_name, subdir):
    """加载并展示某个方法的费用信息"""
    path = os.path.join(exp_dir, subdir, 'training_history.json')
    if not os.path.exists(path):
        print(f"  [跳过] {method_name}: 文件不存在 ({path})")
        return None
    
    with open(path, 'r') as f:
        data = json.load(f)
    
    print(f"\n{'='*65}")
    print(f"  方法: {method_name}  (共 {len(data)} 个Episodes)")
    print(f"{'='*65}")
    
    # 第1个Episode (初始/未训练状态)
    ep0 = data[0]
    print(f"\n  >>> 第1个Episode (初始状态):")
    print(f"      碳排放费用 (carbon_cost):       ${ep0['total_carbon_cost']:>10.2f}")
    print(f"      交通拥堵费用 (congestion_cost):  ${ep0['total_congestion_cost']:>10.2f}")
    print(f"      充电收入 (charging_revenue):     ${ep0['total_charging_revenue']:>10.2f}")
    print(f"      本地发电成本 (local_gen_cost):   ${ep0['total_local_gen_cost']:>10.2f}")
    print(f"      电网购电成本 (grid_purchase):    ${ep0['total_grid_purchase_cost']:>10.2f}")
    print(f"      电压越限惩罚 (voltage_violation):${ep0['total_voltage_violation']:>10.2f}")
    print(f"      Episode总回报:                   ${ep0['episode_return']:>10.2f}")
    
    # 前10个Episode平均值
    n = min(10, len(data))
    print(f"\n  >>> 前{n}个Episode平均 (初始阶段):")
    print(f"      碳排放费用:       ${np.mean([ep['total_carbon_cost'] for ep in data[:n]]):>10.2f}")
    print(f"      交通拥堵费用:     ${np.mean([ep['total_congestion_cost'] for ep in data[:n]]):>10.2f}")
    print(f"      充电收入:         ${np.mean([ep['total_charging_revenue'] for ep in data[:n]]):>10.2f}")
    print(f"      本地发电成本:     ${np.mean([ep['total_local_gen_cost'] for ep in data[:n]]):>10.2f}")
    print(f"      电网购电成本:     ${np.mean([ep['total_grid_purchase_cost'] for ep in data[:n]]):>10.2f}")
    print(f"      平均Episode回报:  ${np.mean([ep['episode_return'] for ep in data[:n]]):>10.2f}")
    
    # 最后10个Episode平均值
    last_n = min(10, len(data))
    print(f"\n  >>> 最后{last_n}个Episode平均 (训练完成):")
    print(f"      碳排放费用:       ${np.mean([ep['total_carbon_cost'] for ep in data[-last_n:]]):>10.2f}")
    print(f"      交通拥堵费用:     ${np.mean([ep['total_congestion_cost'] for ep in data[-last_n:]]):>10.2f}")
    print(f"      充电收入:         ${np.mean([ep['total_charging_revenue'] for ep in data[-last_n:]]):>10.2f}")
    print(f"      本地发电成本:     ${np.mean([ep['total_local_gen_cost'] for ep in data[-last_n:]]):>10.2f}")
    print(f"      电网购电成本:     ${np.mean([ep['total_grid_purchase_cost'] for ep in data[-last_n:]]):>10.2f}")
    print(f"      平均Episode回报:  ${np.mean([ep['episode_return'] for ep in data[-last_n:]]):>10.2f}")
    
    # 每步(时间步)的平均费用 - 第1个episode
    print(f"\n  >>> 第1个Episode每步平均费用 (共{len(ep0['carbon_costs'])}步):")
    print(f"      每步碳排放费用:       ${np.mean(ep0['carbon_costs']):>8.4f}")
    print(f"      每步交通拥堵费用:     ${np.mean(ep0['congestion_costs']):>8.4f}")
    print(f"      每步充电收入:         ${np.mean(ep0['charging_revenues']):>8.4f}")
    
    return data


if __name__ == '__main__':
    exp_dir = 'experiments/comparison_final'
    
    print("=" * 65)
    print("  FL-SAC 实验 - 碳排放/交通拥堵/充电 费用分析")
    print("  实验目录:", exp_dir)
    print("=" * 65)
    
    methods = {
        'VFL-SAC': 'vfl_new',
        'CTDE-SAC': 'ctde',
        'Independent-SAC': 'independent',
    }
    
    for method_name, subdir in methods.items():
        load_and_show(exp_dir, method_name, subdir)
    
    print("\n" + "=" * 65)
    print("  分析完成！")
    print("=" * 65)
