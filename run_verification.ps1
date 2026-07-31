# PowerShell脚本：重新运行对比实验验证参数调整效果

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "运行对比实验验证" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 运行对比实验（VFL-SAC, CTDE-SAC, Independent-SAC）
Write-Host "`n[1/4] 运行对比实验..." -ForegroundColor Yellow
python run_comparison.py --episodes 1500 --device cuda

# 获取最新的实验目录
$experiments = Get-ChildItem -Path "experiments" -Directory | Where-Object { $_.Name -like "comparison_*" } | Sort-Object LastWriteTime -Descending
$latestExp = $experiments[0].FullName
Write-Host "实验目录: $latestExp" -ForegroundColor Green

# 生成对比图表
Write-Host "`n[2/4] 生成对比图表..." -ForegroundColor Yellow
python plot_comparison.py --exp-dir "$latestExp"

# 生成雷达图（方案A）
Write-Host "`n[3/4] 生成雷达图（方案A）..." -ForegroundColor Yellow
python plot_radar.py --exp-dir "$latestExp"

# 生成雷达图（方案B）
Write-Host "`n[4/4] 生成雷达图（方案B）..." -ForegroundColor Yellow
python plot_radar_v2.py --exp-dir "$latestExp"

Write-Host "`n==========================================" -ForegroundColor Cyan
Write-Host "验证完成！结果保存在 results/ 目录" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Cyan
