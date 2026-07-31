"""
自动绘图脚本 - 消融实验
运行消融实验完成后，自动生成所有图表。
"""

import argparse
import os
import sys
from pathlib import Path
import subprocess


def find_latest_ablation_experiment(experiments_dir='experiments'):
    """找到最新的消融实验目录"""
    exp_path = Path(experiments_dir)
    if not exp_path.exists():
        print(f"错误：实验目录 {experiments_dir} 不存在")
        return None
    
    ablation_dirs = list(exp_path.glob('ablation_*'))
    if not ablation_dirs:
        print(f"错误：在 {experiments_dir} 中没有找到消融实验目录")
        return None
    
    # 按修改时间排序，获取最新的
    latest = max(ablation_dirs, key=lambda p: p.stat().st_mtime)
    return str(latest)


def run_plot_script(script_name, exp_dir, output_dir='results'):
    """运行绘图脚本"""
    try:
        print(f"\n{'='*60}")
        print(f"运行: {script_name}")
        print(f"{'='*60}")
        
        result = subprocess.run(
            ['python', script_name, '--exp-dir', exp_dir, '--output-dir', output_dir],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace'
        )
        
        if result.returncode == 0:
            print(f"✓ {script_name} 执行成功")
            if result.stdout:
                print(result.stdout)
        else:
            print(f"✗ {script_name} 执行失败")
            if result.stderr:
                print(f"错误信息: {result.stderr}")
        
        return result.returncode == 0
    
    except Exception as e:
        print(f"✗ 运行 {script_name} 时出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='自动生成消融实验的所有图表'
    )
    parser.add_argument(
        '--exp-dir',
        type=str,
        default=None,
        help='实验目录路径（默认：自动查找最新的）'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='图表输出目录（默认：results）'
    )
    
    args = parser.parse_args()
    
    # 确定实验目录
    if args.exp_dir is None:
        print("正在查找最新的消融实验...")
        exp_dir = find_latest_ablation_experiment()
        if exp_dir is None:
            sys.exit(1)
    else:
        exp_dir = args.exp_dir
    
    print(f"\n实验目录: {exp_dir}")
    print(f"输出目录: {args.output_dir}")
    
    # 检查实验目录结构
    exp_path = Path(exp_dir)
    subdirs = [d.name for d in exp_path.iterdir() if d.is_dir()]
    print(f"发现的配置: {', '.join(subdirs)}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 运行绘图脚本
    script = 'plot_ablation.py'
    
    if os.path.exists(script):
        success = run_plot_script(script, exp_dir, args.output_dir)
    else:
        print(f"错误：脚本 {script} 不存在")
        sys.exit(1)
    
    # 总结
    print(f"\n{'='*60}")
    print(f"绘图完成！")
    print(f"{'='*60}")
    if success:
        print(f"状态: ✓ 成功")
    else:
        print(f"状态: ✗ 失败")
    
    print(f"图表保存在: {args.output_dir}/")
    print(f"\n生成的图表:")
    
    # 列出生成的文件
    exp_name = os.path.basename(exp_dir)
    output_path = Path(args.output_dir)
    for pattern in [f'{exp_name}_*.png']:
        matching_files = list(output_path.glob(pattern))
        for file in matching_files:
            print(f"  - {file.name}")
    
    if not any(output_path.glob(f'{exp_name}_*.png')):
        print("  (暂无生成的图表)")
    
    print(f"\n提示：使用 'explorer {args.output_dir}' 打开输出目录查看图表")


if __name__ == '__main__':
    main()
