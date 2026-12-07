# E02-GN01 ｜ 原始测量与优化图册归档

[六页矢量 PDF](analysis_0txzj593_viz01/report/E02-GN01_figures.pdf) · [逐次原始误差](measure_0txzj593/draws.csv) · [七组汇总](measure_0txzj593/summary.csv) · [原始数值核验记录](analysis_0txzj593_viz01/report/verification.json) · [文件 SHA-256](SHA256SUMS.txt)

既有运行的日期为 2026-12-03，工程归档与复核日期为 2026-12-07。来源说明见[原图册说明](analysis_0txzj593_viz01/README.md)。本人开展 GN01 自主实验，Codex 负责原始后处理及本次文件、数值核验。原训练 5 轮、B=128、2,110 次更新。冻结该模型后，7 个测量批大小各保存 100 次抽样。数据与 E02-01 至 E03-03 新训练矩阵分别归档。

| 位置 | 内容 |
| --- | --- |
| [train_shje6j8c](train_shje6j8c/) | 当时的配置、环境、逐轮记录、模型及状态哈希。完整 `.keras` 检查点和原划分文件保留在本地原运行目录 |
| [measure_0txzj593](measure_0txzj593/) | 700 条逐次误差和抽样编号，参考梯度、7 个平均梯度、布局、汇总表、模型权重检查、分块交叉核验、原始五图与拟合参数 |
| [优化图册及单图](analysis_0txzj593_viz01/report/) | 六页矢量 PDF、6 张 300 dpi PNG、原核验记录及[五张统计表](analysis_0txzj593_viz01/report/tables/) |
| [原后处理程序](analysis_0txzj593_viz01/plot_measured.py) | 从保存的测量复画图册和统计表，只读输入 |

**原件完整性。** 49 份归档文件按原字节复制。[清单](SHA256SUMS.txt)列出了每份副本的散列值。原测量目录共 31 份文件，逐份与 12 月 3 日的记录相符。归档包含其中 30 份；含本机绝对路径的运行日志留在本地，原核验记录保存其摘要。模型文件的 SHA-256 与原检查点记录一致。原图册说明保留了当时的本地运行命令和当时的归档状态。

**数值复核。** 可从归档本身重放 700 行抽样索引，核对逐次相对误差、两种单位的组均值、样本标准差、中位数、P95、RMSE、平均梯度误差和阈值计数。已核对 11 个阶段的权重指纹。原始两种分块的参考梯度 L2 差为 `6.737594963600908e-09`，原设容限为 `1.773320053657967e-06`。[参考梯度核验](measure_0txzj593/reference_check.json)

在仓库根目录的 PowerShell 中执行以下命令。复画目标应使用新的目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$a = '.\practice\mnist-mlp-keras\assets\2026-12-03-e02-gn01'
& $py "$a\verify_archive.py"
$out = Join-Path '.\practice\mnist-mlp-keras\runs\e02_gn01' ('archive_replot_' + [guid]::NewGuid())
& $py "$a\analysis_0txzj593_viz01\plot_measured.py" "$a\measure_0txzj593" $out
```

本机从归档复画后，6 张 PNG、六页 PDF 和 5 张统计表分别与原件逐字节一致。另已逐页渲染检查图册。复画产生的 `verification.json` 如实列出此次输入的 30 份文件；随原图册归档的版本对应原目录的 31 份文件。本次未重新测量梯度。
