# 图册与数据入口

[13 页中文矢量 PDF](atlas.pdf) · [12 月 7 日图册](../../../../practice/mnist-mlp-keras/e02-e03-review/results/track_a_atlas.pdf) · [配置与实际运行命令](../README.md) · [机器核验记录](verification.json)

| 本册 | 内容 | 复查入口 |
| ---: | --- | --- |
| [1](figures/atlas-01.png) | 双册联读索引、读图问题与数据入口 | [旧图册页码说明](../../../../practice/mnist-mlp-keras/e02-e03-review/results/FIGURES.md) |
| [2](figures/atlas-02.png) | E03-04 参数预算偏差、实际更新、训练 / 验证 / 探针耗时 | [配置汇总](tables/summary.csv) |
| [3](figures/atlas-03.png)–[4](figures/atlas-04.png) | E03-04 训练与验证轨迹，固定宽度、固定 192 单元、近似固定参数量并排对照 | [逐轮指标](tables/history.csv) · [三种约束及来源](tables/constraints.csv) |
| [5](figures/atlas-05.png)–[6](figures/atlas-06.png) | E04-01 六种激活的验证与训练曲线，按深度分面 | [逐轮指标](tables/history.csv) · [同深度相对 ReLU 的差值](tables/activation_vs_relu.csv) |
| [7](figures/atlas-07.png)–[8](figures/atlas-08.png) | 激活前 z 和激活后 h 的 RMS | [分层长表](tables/diagnostics_layers.csv) |
| [9](figures/atlas-09.png)–[10](figures/atlas-10.png) | 均值损失对 z 和 h 的梯度 RMS | [分层长表](tables/diagnostics_layers.csv) |
| [11](figures/atlas-11.png)–[13](figures/atlas-13.png) | 联合、kernel、bias 参数梯度 RMS 分页显示 | [分层长表](tables/diagnostics_layers.csv) · [跨批诊断差](tables/rerun_diagnostics.csv) |

PDF 首页可跳转本册及旧册相应页面，跨册链接使用仓库相对路径。13 页均嵌入等线字体、保留矢量曲线和可提取的中文文字。首页 4 个册内页码、4 个旧册页码和 6 个表格目标均已核对。13 张 PNG 均为 3,660 × 2,145 像素、300 dpi。仅用归档表复画的 PDF 与原件 SHA-256 一致，均为 `2698137c12cb18962d718c0cc2c933537b9f71363e4e95a2d41545034a3d4f4a`。离线复画脚本为 [plot_atlas.py](plot_atlas.py)。

## 查一个配置、一个轮次或一个具体样本

- [summary.csv](tables/summary.csv) 每项一行，保留末轮、验证损失最低和验证准确率最高的首次轮次。两个最佳轮次分别按各自未舍入的实测指标选择。[configuration.json](configuration.json) 保存矩阵、运行环境、训练源码指纹、划分与顺序哈希。
- [history.csv](tables/history.csv) 以 `case, epoch` 为键。`loss, accuracy` 为该轮样本加权的更新前指标，`val_loss, val_accuracy` 为全部 6,000 张验证图像的轮末指标。准确率和零输出占比在 CSV 中使用 0–1，图中准确率使用 %，差值列 `*_pp` 使用百分点。`*_seconds` 为累计秒数，训练、验证、诊断各自计时，磁盘写入在这些计时之外。
- [diagnostics_layers.csv](tables/diagnostics_layers.csv) 以 `case, epoch, layer` 为键，层号从输入侧 1 开始。E0 在首次更新前，只测探针。对固定的 256 张图像及本层所有单元，分别计算 `z, h` 的均值、总体标准差及 RMS。`dz_rms, dh_rms` 对应探针**均值交叉熵**对各坐标的梯度。`kernel_rms, bias_rms` 各以自身坐标数为分母。`gradient_rms` 的平方为两部分平方和除以两部分总坐标数。ReLU 的 `relu_zero_fraction` 为探针中精确零输出的比例，其他激活该列留空。分层的原始数值按浮点精度保留。
- [probe_states.csv](tables/probe_states.csv) 含 275 个观测点的前后模型与 Adam 哈希、步数和同路径输出一致性检查。[run_sources.csv](tables/run_sources.csv) 将每个配置映射到相对于新实验模块的本地目录，并记录关键文件封签。
- 每个本地配置目录含 `batches.csv`、`initial.npz`、`final.keras`、`best_loss.weights.h5`、`best_accuracy.weights.h5`。`validation_E01.npz` 至 `validation_E10.npz` 保存 `mnist_ids, labels, predicted, probabilities, logits, cross_entropy`。每轮 6,000 行，两个类别矩阵为 6,000 × 10。交叉熵由 Softmax 前的 logits 稳定计算，可据原始 ID 跨模型、跨轮配对。
- `probe_mnist_ids.npy` 定义探针的有序原始行号。`probe_E00.npz` 至 `probe_E10.npz` 中，`L1_z, L1_h, L1_dz, L1_dh` 为 256 × 层宽数组，`L1_kernel_grad, L1_bias_grad` 保留本层参数形状。其他隐藏层按层号类推。每个文件另含 `probabilities, loss`。

## 跨批复查

[标签与真实来源](tables/rerun_sources.csv) · [逐轮训练和验证差](tables/rerun_history.csv) · [可比逐层诊断差](tables/rerun_diagnostics.csv) · [数据、环境与实测协议](tables/rerun_protocol.csv)。差值均按本次减去历史计算，E0 只在本次有实测值。历史训练源码为 `354b6db`，12 月 7 日归档为 `60645cf`。四项均为本次实际重跑，保留一个独立种子。
