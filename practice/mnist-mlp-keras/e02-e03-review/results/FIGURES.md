# 图表说明与来源

[打开 13 页矢量图册](track_a_atlas.pdf) · [数值复核与边界](AUDIT.md) · [完整分层数据](tables/diagnostics_layers.csv)

| 页 | 科学问题与读图方式 | 核对数据 |
|---:|---|---|
| 1 | [**GN01 梯度噪声**](figures/01_gradient_noise.png)：由冻结模型 7×100 次既有测量汇成 RMSE。左图显示实测与未强制过锚点的拟合；右图与正式 GN01 的第 6 页同口径，对锚定 B⁻¹ᐟ² 参考求相对偏离。 | [gn01_rmse.csv](tables/gn01_rmse.csv) |
| 2 | [**固定轮数 / 固定步数**](figures/02_budgets.png)：每个 B 最后一个验证节点，同一指标共用坐标。两条曲线使用相同划分，但固定步数并不固定样本数。 | [validation_nodes_49.csv](tables/validation_nodes_49.csv) |
| 3 | [**样本吞吐与成本**](figures/03_throughput.png)：七个 B 同时比较张次/训练秒、实际更新、训练秒及其对应的最终验证表现。带编号散点不作耗时曲线插值。 | [validation_nodes_49.csv](tables/validation_nodes_49.csv) |
| 4 | [**学习率配对**](figures/04_linear_scaling.png)：固定 LR=0.001 对比 0.001×B/128；10 轮，无预热。所有差值为 scaled − fixed。下排的零线是方向界限。 | [linear_pairs.csv](tables/linear_pairs.csv) |
| 5 | [**三种调度**](figures/05_schedules.png)：验证轨迹的圈标为实测最低损失。下表区分最终准确率、最终损失、最低损失及成本。 | [validation_nodes_49.csv](tables/validation_nodes_49.csv) |
| 6 | [**网络宽度**](figures/06_network_width.png)：相同宽度的两层 MLP；五组均为 10 轮与 4,220 步。参数、时间、最终准确率以及最佳/最终损失分轴显示。 | [validation_nodes_49.csv](tables/validation_nodes_49.csv) |
| 7 | [**网络深度**](figures/07_network_depth.png)：完整呈现 D1、2、3、4、6、8 的训练与验证轨迹，末段放大 D4、D6、D8；不把局部回升解释为持续发散。 | [history_unique.csv](tables/history_unique.csv) |
| 8 | [**固定 192 单元**](figures/08_fixed_192.png)：每种结构一行，将实际参数与训练/验证准确率和损失、耗时对齐；额外基线以底色区分。 | [fixed192.csv](tables/fixed192.csv) |
| 9 | [**联合 RMS 热图**](figures/09_gradient_heatmaps.png)：正值共用 LogNorm。每格只表示实测层和轮；精确零值为白底 ×，不使用正数下限替代零。 | [diagnostics_layers.csv](tables/diagnostics_layers.csv) |
| 10 | [**三个轮次的层剖面**](figures/10_layer_profiles.png)：按 E1/E5/E10 和三种结构矩阵排成九格；从输入侧开始编号，九格的 RMS 纵轴相同。 | [diagnostics_layer_summary.csv](tables/diagnostics_layer_summary.csv) |
| 11 | [**首层 / 末隐藏层**](figures/11_first_last_ratio.png)：分母为零或 ≤1e−12 时不计算比值。单层为自身对照；来源重叠不是重复实验。 | [diagnostics_ratios.csv](tables/diagnostics_ratios.csv) |
| 12 | [**ReLU 零激活**](figures/12_relu_evolution.png)：17 个独立结构、58 条层轨迹；W128 与 D2 共一面板。每个数据点是固定 256 张探针图像上的零输出比例。 | [diagnostics_layers.csv](tables/diagnostics_layers.csv) |
| 13 | [**kernel 与 bias**](figures/13_kernel_bias.png)：按结构、轮次、层分别绘制两种 RMS；共享正值对数范围。原始分量、联合值、坐标数均在逐层长表。 | [diagnostics_layers.csv](tables/diagnostics_layers.csv) |

## 数据口径

- 时间仅为实测训练秒，不含验证或诊断。训练 loss/accuracy 是上一个观察窗口内、按样本数加权的更新前预测；验证使用每个节点更新后的全部 6,000 个验证样本。
- E02-02 每 422 次实际更新观察一次；其余按轮末观察，各组均有 10 个验证点。连续线只连接已有观测。热图的行表示离散隐藏层，不进行平滑或插值；结构块之间的留白是分隔线，不是零观测。
- CSV 中的 accuracy 与零激活比例是 0–1；图与审阅表显示为百分数。`*_pp` 与 `accuracy_change_pp` 是百分点。`gradient_rms` 为 kernel+bias 的按坐标加权 RMS；层号从输入侧的 1 起。
- 可用 [49 个标签的来源](tables/label_sources.csv) 回查原 `history.csv`、`diagnostics.csv`。关键表不依赖原模型即可复核。详见[输入清单](input_sha256.csv)及[运行核验记录](verification.json)。
