# MNIST MLP · E03-04 与 E04-01

**2026-12-12，本地 Codex 已执行，个人自主分析待开展。** 两组均按 12 月 7 日 Track A 的训练口径从头运行，种子为 42。25 次中有 21 个新增配置和 4 个同种子重跑。

[13 页中文矢量图册](results/atlas.pdf) · [数据入口与测量定义](results/README.md) · [逐配置汇总](results/tables/summary.csv) · [数值核验记录](results/verification.json) · [12 月 7 日图册](../../../practice/mnist-mlp-keras/e02-e03-review/results/track_a_atlas.pdf)

| 实验 | 实际训练 | 轮末验证 | Adam 更新 | 隐藏层诊断行（含 E0） |
| --- | ---: | ---: | ---: | ---: |
| E03-04，参数预算 109,386 | 7 | 70 | 29,540 | 286 |
| E04-01，三种深度 × 六种激活 | 18 | 180 | 75,960 | 924 |
| 合计 | 25 | 250 | 105,500 | 1,210 |

## 训练与观测

- **A 组**按 D1、D2、D3、D4、D6、D8 的顺序，每层宽度依次取 138、119、108、100、88、80。各层用 ReLU，另从头训练 [128, 64] 基线。含偏置的参数公式与 7 个模型的实际可训练坐标数逐项一致，前六项与预算的偏差绝对值均小于 0.5%。
- **B 组**每层 128 个单元，深度为 2、4、8。各深度依次训练 Linear、Sigmoid、Tanh、ReLU、Leaky ReLU（负半轴斜率 0.01）、GELU（精确形式）。同一深度的 6 份初始化权重已逐数组、逐元素及有序哈希对齐。每项使用新 Adam，输出层采用 Softmax。
- 复用[原 Track A](../../../practice/mnist-mlp-keras/e02-e03-track-a/) 的缓存读取、建模、训练损失和封签逻辑。训练只读取 MNIST 原训练部分，按 E01 顺序划分 54,000 / 6,000。输入转为 float32、除以 255 并展平。数据文件、两个索引和探针哈希均与历史记录一致。
- Adam 固定学习率 0.001，每轮洗牌一次，每批 128 张，末批 112 张，每轮实际更新 422 次。每项 10 轮、4,220 次更新、540,000 张次。训练指标按更新前预测和实际样本数汇总，轮末验证批大小 512。每项都核对了十轮样本顺序。
- 256 张固定训练探针在 E0 和各轮末测量。探针输出与模型推理输出逐元素一致，275 次测量前后均核对了模型权重、Adam 状态和迭代计数。计算定义与单位见[数据说明](results/README.md)。
- 当前实测环境为 Windows CPU、Python 3.12.16、TensorFlow 2.20.0、Keras 3.15.1、NumPy 2.3.5。数据及有序索引哈希、训练文件 SHA-256、Adam 实际参数、软件环境和设备记录见[完整配置](results/configuration.json)。

## 数值核验

六种激活分别通过人工小数据的 float64 NumPy 反向传播、逐层梯度、RMS 和模型保存回读自检。正式验收从本地封签文件读取每批计数、逐样本输出和原始探针张量，复算 250 个验证节点与 1,210 行分层统计。1,500,000 条验证记录的正确数全部一致，逐样本交叉熵均值与原记录的最大绝对差为 3.36 × 10⁻⁸ 以内。25 个末轮模型及 50 个最佳节点权重均已回读，75 份模型与 Adam 状态匹配对应轮次，全部验证概率与落盘数组逐元素一致。正式训练失败次数为 0。

历史对照按[真实来源](results/tables/rerun_sources.csv)关联。基线来自 E02-01/B128，D2 与 E03-01/W128 同源，D4、D8 来自 E03-02 对应运行。四次重跑与历史的 40 对验证损失、准确率差值均为 0。160 对分层观测中联合参数梯度 RMS 的最大绝对差约为 4.34 × 10⁻¹⁹，其余三个共有字段差值均为 0。两批联合 RMS 分别采用分量平方和与拼接坐标求均值，差值保留在原表。数据、环境、轮次顺序、优化器与观测口径逐项列于[协议对照](results/tables/rerun_protocol.csv)。本组共有一个训练种子，计时来自一台机器的一次串行矩阵运行。

## 本机文件

本次正式会话为 `runs/matrix_z5ftkc2v/`，25 个独立目录位于其 `cases/` 下。按[配置与运行目录映射](results/tables/run_sources.csv)查找模型、每轮验证预测、原始探针张量以及完整性清单。完整标准输出在 `runs/matrix_execution.log`，通过自检的会话为 `runs/selfcheck_93wbxq6g/`。这些文件在本机保留。

## 运行与复查命令

以下 PowerShell 命令从仓库根目录执行，使用原 `.venv` 和已核验的本地 MNIST 缓存。自检只用人工数据。此处为本次实际调用的入口与会话名。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$m = '.\experiments\mnist-mlp-keras\structure-activation'
& $py -B -u "$m/selfcheck.py"
& $py -B -u "$m/run_matrix.py" --self-check "$m/runs/selfcheck_93wbxq6g/selfcheck.json"
~~~

再次独立运行时，使用自检最后一行给出的 `selfcheck.json` 路径。默认每次建立新会话。原会话中断时可在同一命令后加 `--resume <会话目录>`，程序按源码、数据、环境、配置和文件封签校验已完成项。

以下两条只复核和复画，输出到新的本地目录。复画仅读取 Git 已归档的表及旧图册的样式代码。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$m = '.\experiments\mnist-mlp-keras\structure-activation'
$review = Join-Path "$m/runs" ('verify_' + [guid]::NewGuid())
& $py -B "$m/audit.py" "$m/runs/matrix_z5ftkc2v" $review
& $py -B "$m/results/plot_atlas.py" "$review/atlas.pdf" --tables "$m/results/tables"
~~~
