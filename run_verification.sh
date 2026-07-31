#!/bin/bash
# 重新运行对比实验验证参数调整效果

echo "=========================================="
echo "运行对比实验验证"
echo "=========================================="

# 运行对比实验（VFL-SAC, CTDE-SAC, Independent-SAC）
python run_comparison.py --episodes 1500 --device cuda

# 获取最新的实验目录
LATEST_EXP=$(ls -td experiments/comparison_* | head -1)
echo "实验目录: $LATEST_EXP"

# 生成对比图表
python plot_comparison.py --exp-dir "$LATEST_EXP"

# 生成雷达图（方案A）
python plot_radar.py --exp-dir "$LATEST_EXP"

# 生成雷达图（方案B）
python plot_radar_v2.py --exp-dir "$LATEST_EXP"

echo "=========================================="
echo "验证完成！结果保存在 results/ 目录"
echo "=========================================="
