# E05 · 从梯度到参数更新

[四页图册（PDF）](results/atlas.pdf) · [回到 E02–E04 双册联读](../../README.md#两本图册怎么一起读) · [实测配置](results/configuration.json) · [数值核验](results/verification.json) · [图件核验](results/figure_check.json)

2026-12-20，本地 Codex 执行并核验三组实验。**个人读图和解释待开展。** 以下只记录问题、测量口径与复查证据。

| 图册单页 | 读图问题 | 复查数据 |
| --- | --- | --- |
| [1 · 指定梯度](results/figures/atlas-1.png) | 从第 5 步起输入相同，第二坐标的单步增量和累计位移各是多少？ | [六条轨迹的 48 步](results/tables/trajectories.csv) |
| [2 · 真实训练](results/figures/atlas-2.png) | 在同一训练批次里，首层与末隐藏层的梯度、实际增量和相对更新量如何对应？ | [采样批次](results/tables/sampled_steps.csv) · [所有层的实测值](results/tables/updates.csv) |
| [3 · 第 5 步](results/figures/atlas-3.png) | 分开看权重、偏置和输出层，读数各是多少？ | [训练批次](results/tables/updates.csv) · [另列的固定探针](results/tables/probe_gradients.csv) |
| [4 · 配对复验](results/figures/atlas-4.png) | 换一个训练种子，前后两项之差会变号吗？ | [逐轮值](results/tables/history.csv) · [更新量差](results/tables/paired_updates.csv) · [验证差](results/tables/paired_validation.csv) |

## 一、指定梯度与独立复算

用 [Keras 实测与 NumPy 复算程序](trajectories.py) 对二维 `float32` 参数逐步施加指定梯度，不训练模型。历史 A 的 8 步均为 `(1, 0.1)`；历史 B 的前 4 步是 `(1, −0.1)`，后 4 步与 A 相同。每条轨迹从原点、零计数和全新状态出发。名义学习率 `η = 0.001`。每个优化器的实际数值、状态名和数据类型在 `configuration.json → trajectory_initial`。

`trajectories.csv` 中字段后缀 `1`、`2` 表示坐标。`g` 为输入，`before`、`after` 为步前和步后坐标，`delta = after − before`，`displacement = after − 初值`。状态列取本步更新后的值，不适用的列留空。第 1 页横轴和数字放大 1,000 倍；不能用指定梯度轨迹比较模型训练效果。

- 普通 SGD：`Δw = −ηg`。带动量 SGD：`velocity = 0.9 × velocity − ηg`，把这个量加到参数上，关闭 Nesterov。这里的 `velocity` 已包含学习率，单位与参数一致。
- Adam 沿用 [E04-01 的实际配置](../structure-activation/results/configuration.json)。`m`、`v` 分别为未做偏差修正的一阶矩和二阶原点矩。复算按本机 Keras 3.15.1 的 `update_step` 约定：先算 `m += (g − m) × (1 − β₁)` 和 `v += (g² − v) × (1 − β₂)`，再从参数中减去 `η × sqrt(1 − β₂ᵗ) / (1 − β₁ᵗ) × m / (sqrt(v) + ε)`。`t` 从 1 开始，`β₁ = 0.9`、`β₂ = 0.999`、`ε = 1e−7`。实际增量仍取写回后的参数差。
- NumPy 从零独立递推，未用上一行的实测状态作为下一步输入。6 条完整轨迹的坐标、增量、位移与适用状态最大绝对差均为 0；`atol = 2e−9`、`rtol = 2e−6`，无超差项。

## 第二、三组：真实训练与种子复验

| 组别 | MNIST 训练 | Adam 更新 | 处理张次 | 轮末验证 | 采样步 | 逐层行数（含输出） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 二 · 42 | 4 | 16,880 | 2,160,000 | 40 | 68 | 408 |
| 三 · 43、44 | 8 | 33,760 | 4,320,000 | 80 | 136 | 816 |
| 合计 | 12 | 50,640 | 6,480,000 | 120 | 204 | 1,224 |

### 固定条件与采样

- 训练开始时仓库版本为 `c97e7aa`，原 [E04-01](../structure-activation/README.md) 归档版本为 `c8cb677`。读取原 MNIST 缓存中的 `x_train`、`y_train`，沿用 E01 的索引与拆分种子 42：54,000 张训练、6,000 张验证。转 `float32`、除以 255，模型内展平。未载入测试数组或做测试集评价。
- 每个种子各跑 `D2-relu`、`D2-sigmoid`、`D8-relu`、`D8-sigmoid`，每隐藏层 128 个单元，GlorotUniform、零偏置，输出 Softmax。深度改变时含偏置的参数量也从 118,282 变为 217,354。每次新建 Adam，使用与第一组相同的 Adam 配置；损失为批内平均稀疏分类交叉熵。
- 每轮重新排列一次，421 个 128 张的整批加 112 张末批。每次训练 10 轮、4,220 步、540,000 张次；按实际样本数汇总更新前的训练预测，轮末验证批大小 512。[运行汇总](results/tables/summary.csv)含初始化有序哈希、末轮值、最佳节点和本机目录名。记录的训练计时含采样开销，不作跨批速度比较。
- **每次只采 17 步**：1–8，另加第 2–10 轮的首批，步号为 `422 × (轮号 − 1) + 1`。以 `(seed, case, step)` 定位批次，另加 `layer` 定位层。`L1` 起依次编号，`out` 是输出层，`last` 仅指末隐藏层。204 步与 1,224 行不是同一个计数。
- [测量循环](measure.py)先在图外将参数和 Adam 状态读成独立数组，再调用一次训练步。采样图直接返回交给 `apply_gradients` 的同一组梯度，不另算反传。等该调用返回并读取计数后再在图外取快照；每批检查计数恰好加一。首批步前状态对齐 E0 或上一轮末，连续采样步之间对齐上一步的步后状态。固定探针在 E0 和每轮末单独测量，256 张取自训练集，选择种子 `20261207`；660 行探针数据只含隐藏层，不代替训练梯度。

### 读表与配对

对一个张量的全部坐标，`RMS(x) = sqrt(mean(x²))`。`updates.csv` 的 `kernel_` 与 `bias_` 分别统计权重矩阵和偏置向量。`gradient_rms` 取本批梯度，`before_rms` 取更新前参数，`delta_rms` 先将两次 `float32` 快照转成 `float64` 逐坐标相减，再求 RMS。`kernel_relative = kernel_delta_rms / kernel_before_rms`，原表为比值，图中乘 100 显示为百分数。分母为零时该比值留空，`missing_reason` 标明原因并保留绝对量；本次没有零分母。不计算偏置相对量。

每个种子内，同深度两种激活的初值哈希相同，四配置每轮的有序样本哈希相同。改变种子时，初始化和样本顺序同时改变。两张配对表按同一种子的 `left − right` 计算：固定激活比较 D8 与 D2，或固定深度比较 Sigmoid 与 ReLU。更新量按相同步号与层角色配对，`kernel_relative_diff` 是比值差；验证按相同轮号配对，`val_accuracy_delta_pp` 的单位为百分点。第 4 页只用本次种子 42、43、44 的值。历史 42 不重复计入，三种子不足以作普遍推断。

## 核验记录

1. **小数据先行。** 两种激活各用 17 张人工训练样本、9 张验证样本，按 7、7、3 分批运行两轮，采样 1、2、4 步。与不记录更新量的 E04 `engine.train_case` 对照，逐批统计、非计时逐轮值、探针前后状态及末次模型与 Adam 哈希一致。正式会话的失败记录为空。
2. **历史对照。** [40 对逐轮差值](results/tables/e04_comparison.csv)对应原 [summary.csv](../structure-activation/results/tables/summary.csv) 与 [history.csv](../structure-activation/results/tables/history.csv)。种子 42 的环境、数据、优化器、四项初值与样本顺序一致，验证损失和准确率最大绝对差均为 0。E0 至 E10 的 44 对模型及 Adam 状态一致；另核对原封签下的模型配置、逐批统计和各轮验证数组。此项是同种子补测，不增加新种子。
3. **更新复算。** 从采样步前的 `W, m, v` 和实测梯度复算 2,448 个张量。步后参数与二阶矩最大绝对差均为 0。一阶矩的 34,234,872 个坐标观测里有 395,249 项与 NumPy 不逐位相同，最大绝对差约 `1.18e−38`，均在 [check_adam 的预设容差](measure.py) 内。这些位置的梯度均为零，NumPy 算出的一阶矩增量均是非零 `float32` 次正规数；单独将这些微小增量置零再比较，差异为 0。原始数据未改动。
4. **抽样复核。** 种子 42、D2-sigmoid、第 5 步：用这 128 张图片与步前权重独立做 `float64` 前向、反向计算，六个梯度张量最大绝对差为 `9.79e−9` 以内。L1 权重增量 RMS `0.0005663182`，更新前 RMS `0.0468611178`，对应图册第 3 页 `1.2085%`。全部层另用向量内积复查 8,568 个表格数值。逐样本核验 720,000 条验证记录，回读 36 个末轮或最佳节点，验证概率均与落盘值一致。
5. **图件。** 4 页均已打开、渲染并检查。回读 PDF 中的 552 个数据标记，与表格对应的坐标差均小于 `0.002 pt`。从归档表重画的 PDF 与原件 SHA-256 一致。

## 原始证据与复查命令

本机正式会话 `runs/e05_bwc8l054/`，日志 `runs/execution_7c811d09.log`。每个运行位于 `cases/<summary.csv 的 directory>/`，例如 `cases/s42_D2-sigmoid/update_0005.npz`。同目录的 `integrity.json` 和 `COMPLETE` 用于检查文件；仅原始会话、日志与大文件留本机。公开表、配置和图件在 `results/`。

- `update_*.npz`：`ids` 是训练批次的原始行号，`t_0, t_1` 为前后计数。以 `L1_kernel_`、`out_bias_` 等为前缀，`g` 为实测梯度，`w0/w1`、`m0/m1`、`v0/v1` 分别为前后参数、一阶矩与二阶矩。
- `initial.npz`、`order_E*.npy`、`batches.csv` 保存初值、每轮遍历顺序与逐批记录。`validation_E*.npz`、`probe_E*.npz` 和 `probe_states.csv` 分别保存逐样本验证输出、固定探针张量及状态。`final.keras` 和两个 `best_*.weights.h5` 留作回读。

从仓库根目录运行。训练沿用原 [Windows 环境](../requirements-win-py312.txt) 和已核验的 MNIST 缓存。本次为 Python 3.12.16、NumPy 2.3.5、Keras 3.15.1、TensorFlow 2.20.0，CPU。训练和复核会检查 E04 的配置与哈希；若种子 42 的验证值或状态哈希不一致，先停下核查，不能按精确复现归档。

```powershell
$py = '.\.venv\Scripts\python.exe'
$m = '.\experiments\mnist-mlp-keras\optimizer-updates'
# 只复核本机原始会话，不训练；输出为新目录。
$review = Join-Path "$m/runs" ('verify_' + [guid]::NewGuid())
& $py -B -u "$m/verify.py" "$m/runs/e05_bwc8l054" $review
```

只重绘时不需要数据集或 TensorFlow。使用另一个装有 ReportLab 4.4.10 的 Python，不改训练环境。默认字体为 Windows 微软雅黑，可用 `--font`、`--bold` 指定支持中文的字体文件；从新复核目录绘图时加 `--tables "$review/tables"`。

```powershell
# 此处 python 指已安装 ReportLab 的解释器；PNG 预览另需 Poppler。
$m = '.\experiments\mnist-mlp-keras\optimizer-updates'
$redraw = Join-Path "$m/runs" ('redraw_' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $redraw | Out-Null
python -B "$m/plot_atlas.py" "$redraw/atlas.pdf"
pdftoppm -scale-to 1568 -png "$redraw/atlas.pdf" "$redraw/atlas"
```

另起实验时，使用下列入口。每次写到新的本机目录，完整运行自带小数据自检。复核新会话时将上方路径换成程序输出的 `Session` 目录。

```powershell
& $py -B -u "$m/run_e05.py" --check-only  # 仅人工数据对照
& $py -B -u "$m/run_e05.py"               # 自检 + 三组正式实验
```
