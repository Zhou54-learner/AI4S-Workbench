# E02/E03 Track A ｜ 从原始记录到 13 页实测图册

[**矢量图册（PDF）**](results/track_a_atlas.pdf) · [逐页说明与 300 dpi PNG](results/FIGURES.md) · [**关键计算复核报告**](results/AUDIT.md) · [**完整分层诊断 CSV**](results/tables/diagnostics_layers.csv)

2026-12-07。本人完成正式运行；本目录是 Codex 对已有结果的只读二次处理。49 个标签映射到 37 次独立训练，12 个复用标签沿用同一结果，不是额外的种子或重复测量。本次没有训练、加载模型推理、使用测试集或开展 Track B。

## 怎么读

| 关注的问题 | 图册 | 精确数值与来源 |
|---|---:|---|
| GN01 的测量批大小与梯度误差 | 1 | [700 条原始测量与原图册](../assets/2026-12-03-e02-gn01/README.md)；[七组 RMSE](results/tables/gn01_rmse.csv) 和[拟合参数](results/tables/gn01_fit.json) |
| 固定轮数、固定步数、吞吐、线性缩放和三种调度 | 2–5 | [同 B 配对差](results/tables/linear_pairs.csv)、[极差](results/tables/linear_ranges.csv)、[S02→S03 与 W256→W512 的指定对照](results/tables/contrasts.csv) |
| 宽度、深度、固定 192 个隐藏单元的性能与成本 | 6–8 | [370 个去重实测节点](results/tables/history_unique.csv)、[固定 192 的六种等宽结构及额外基线](results/tables/fixed192.csv) |
| 梯度如何沿层和轮次变化？ReLU 零输出占比如何变化？ | 9–13 | [580 条逐层原值](results/tables/diagnostics_layers.csv)、[58 个结构–层汇总](results/tables/diagnostics_layer_summary.csv)、[170 个首末比值与分母状态](results/tables/diagnostics_ratios.csv) |
| 哪个节点是最低验证损失？与最后一轮或最后一步差多少？ | 跨页 | [49 个标签的最低与最终节点](results/tables/validation_nodes_49.csv)、[标签 → 真实运行目录和原 CSV](results/tables/label_sources.csv) |

读诊断长表时，先按 `e03_labels` 找矩阵标签，再按 `epoch, layer` 取值；`layer=1` 靠近输入。`raw_csv` 和 `raw_csv_line` 回指原表物理行（表头第 1 行）。联合梯度 RMS、kernel RMS、bias RMS 各自单列，不把两种参数的 RMS 直接平均。首层/末隐藏层只对分母大于 `1e-12` 的点做除法；零或近零单独标注，不加 epsilon。`W128` 与 `D2` 同源。

## 数据来源与核验

- 训练源码 `354b6db8b67a66e6d9c135102eb851073d29171c`。沿用 E01 的 54,000 / 6,000 训练/验证划分，seed=42，Adam。原运行环境记录为 Python 3.12.16、TensorFlow 2.20.0、Keras 3.15.1、CPU。数据、划分与源码指纹见[机器核验记录](results/verification.json)。计时只比较训练秒，验证与探针诊断另列。
- 原文件保留在本地 `practice/mnist-mlp-keras/runs/e02_e03_track_a/`：`sessions/selection_x4xrv82t/selection.json`、`cases/<case_directory>/`、`reports/figures_acdetfor/{atlas.pdf,comparison.csv,sources.json}`。[519 个输入文件 SHA-256](results/input_sha256.csv) 使用仓库相对路径；包含原 49 页图册及同目录全部相关文件。大模型和原运行目录不随 Git 分发。
- 所有统计从未舍入的原值计算；极值只从实测验证节点选取，并列取首次。独立读表检查以原 CSV 十进制数复算配对差、极差、调度及宽度差值、参数量、各组最低与最终节点，逐行回查 580 条探针记录及 170 个首末比；GN01 用原 700 次抽样另算 RMSE 和对数回归。均在原数值精度内相符。
- 逐页渲染审阅最终 PDF；13 页均可提取中文文字，无栅格图像对象。13 张 PNG 均为 3,660 × 2,145 像素，标称 300 dpi；本机仅用归档表复画，PDF 和全部 PNG 均逐字节一致。未新增种子、硬件复测或逐样本预测；不能据此作显著性或因果判断。

## 复画与重新核验（不会启动训练）

在仓库根目录的 PowerShell 执行。仅复用已有 NumPy、Matplotlib 及可用的中文字体，本次未变更依赖。两个命令都要求**全新的输出目录**。

```powershell
$py = '.\.venv\Scripts\python.exe'
$review = '.\practice\mnist-mlp-keras\e02-e03-review'

# 仅用 Git 中归档的表复画，不需要原运行目录或模型。
$out = Join-Path '.\practice\scratch' ('e02-e03-redraw-' + [guid]::NewGuid())
& $py -B "$review\build.py" --from-tables "$review\results" $out

# 本机原运行仍在时：核对配置、封签、复用、GN01、原始历史和诊断，重新生成完整包。
$out = Join-Path '.\practice\scratch' ('e02-e03-audit-' + [guid]::NewGuid())
& $py -B "$review\build.py" $out
```

[后处理入口](build.py)：48 行起从表绘图，75 行设置 PNG 分辨率。[来源与阈值](evidence.py)：12–22 行指定本次封存的输入及近零阈值；这些不是训练参数。[统计与报告](tables.py)、[性能图](performance.py)、[分层诊断图](diagnostic_plots.py)、[配色与字体](style.py)独立于原实验脚本。
