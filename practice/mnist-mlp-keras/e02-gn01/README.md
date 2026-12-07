# E02-GN01｜固定模型上的梯度噪声（Track A 自主入口）

2026-12-07 已从本地原运行核对并归档 [GN01 正式测量、六页图册及数值核验](../assets/2026-12-03-e02-gn01/README.md)。下文的准备阶段和人工数据记录保留原日期。

**截至 2026-12-03：只有工具和人工数据自检，没有 E02 的 MNIST 第 5 轮模型、正式测量结果或拟合斜率。** 科学问题与设计来自本人和 ChatGPT；本目录是 Codex 的工程实现与数值核验，不是学习者的实验记录。没有 Track B 程序或结果。

## 从哪里开始

以下命令在**仓库根目录的 PowerShell** 中执行（若终端当前在 `practice/`，先执行 `Set-Location ..`）。复用已有 `.venv`，不需安装依赖。无参数运行只显示帮助，不会训练。

```powershell
$py = '.\.venv\Scripts\python.exe'
$e02 = '.\practice\mnist-mlp-keras\e02-gn01'
& $py "$e02\gradient_noise.py"           # 只看入口
& $py "$e02\check_synthetic.py"         # 可选：只用人工数据核验
```

**第一步：** 打开[脚本顶部控制区](gradient_noise.py#L5-L17)，核对参数；本人准备好后才运行：

```powershell
& $py "$e02\gradient_noise.py" train
```

它从初始化开始训练，保存**最后一轮**的 `checkpoint.keras` 就停止。记下控制台打印的 `train_...` 完整目录；不要选 E01 模型或 `synthetic-check_...`。**第二步可以另择时间**：决定开始抽样时，显式选择同一训练目录，不会重新训练。

```powershell
$train = Read-Host '粘贴本次 train_... 目录的完整路径（不加引号）'
& $py "$e02\gradient_noise.py" measure $train
```

训练、测量、重绘和自检各自新建唯一运行目录 `../runs/e02_gn01/{train_,measure_,plot_,synthetic-check_}.../`，不会写入输入目录。测量自动出图；如只想从已有数据重新绘图：

```powershell
$measured = Read-Host '粘贴本次 measure_... 目录的完整路径（不加引号）'
& $py "$e02\gradient_noise.py" plot $measured
```

## 改哪个参数

| 在 `gradient_noise.py` 顶部修改 | 默认值 | 何时生效 |
| --- | --- | --- |
| `TRAINING_EPOCHS` / `TRAINING_BATCH_SIZE` | `5` / `128` | 下次 `train`；分别控制保存轮次和每次更新使用的样本量 |
| `LEARNING_RATE` / `TRAINING_SEED` | `0.001` / `42` | 下次 `train`；固定 Adam 学习率、训练随机种子。**划分种子另行固定为 42** |
| `SAMPLING_SEED` / `SAMPLING_REPEATS` | `20261203` / `100` | 下次 `measure`；只改变抽样，不改变权重 |
| `MEASUREMENT_BATCH_SIZES` | `(16, 32, 64, 128, 256, 512, 1024)` | 每个 B 一个抽样组；这里的 B 不是训练批大小。单组写作 `(128,)` |
| `REFERENCE_GRADIENT_CHUNK_SIZE` / `CROSSCHECK_CHUNK_SIZE` | `1024` / `997` | 完整训练集的两种**计算分块**，不是抽样组；两个分块大小须有效且不同 |
| `RELATIVE_NORM_FLOOR` / `SAVE_DRAW_GRADIENTS` | `1e-12` / `False` | 相对误差分母阈值；是否额外保存逐次向量（默认配置开启后约 584 MiB） |

改训练参数要重新 `train` 并选择新模型；只改测量参数，可对原 `train_...` 再运行一次 `measure`。每次运行保存其实际配置，不用当前脚本的训练设置反推旧模型。

## 代码与检查口径

- **数据与训练**：[划分与读取](gradient_noise.py#L96-L118)、[建模、训练与保存](gradient_noise.py#L121-L147)。对应 [E01 自主固定学习率脚本](../E01-learning-rate.py)（原件提交 `067ffb7`）的 ReLU 路径；F3 的 `0.001` 以[原件索引](../assets/2026-12-01-e01/README.md)为准，不取旧脚本最后一次编辑值。不导入会在顶层训练的旧脚本。只读本地缓存 `KERAS_HOME/datasets/mnist.npz`（默认仓库 `.venv/.keras`），核对[既有数据及划分 SHA-256](../../../experiments/mnist-mlp-keras/e01/results/environment.json)。只读原训练成员、按固定顺序取 54,000 / 6,000，像素转 float32 再除以 255。验证集仅在 `fit` 中使用，不读取测试成员。网络为 Flatten → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)。不额外启用 Track B 的确定性开关。
- **冻结与梯度**：[重载检查点](gradient_noise.py#L150-L159)、[平均损失和梯度矢量](gradients.py#L13-L53)。`compile=False` 重载并核对文件及权重哈希，不设 `trainable=False`。测量仅作 `model(x_batch, training=False)` 和 `tape.gradient(loss, model.trainable_variables)`，没有优化器。逐层按 kernel、bias 顺序展平，用 `gradient_layout.json` 的 `[start, stop)` 映射 109,386 个坐标。模型前向和自动微分用 float32；求和、范数和统计用 float64。
- **参考梯度**：[分块加权](gradients.py#L56-L64)、[交叉核验与阈值](gradients.py#L107-L125)。默认 52 批 × 1,024 张 + 尾批 752 张；每块**平均**梯度乘以实际块长，累加后除以 54,000。另外用 997 分块独立重算同一训练集。仅当两向量的 L2 差不超过 `1e-7 + 1e-5 * max(两向量模长)` 才开始抽样；失败时保留诊断并停止。加载时、两遍参考梯度后、每组抽样后及最后，对同一模型的全部权重做 SHA-256 校验。
- **抽样与统计**：[独立随机流](gradients.py#L67-L82)、[逐次误差与汇总](gradients.py#L126-L169)。每个 B 用 `PCG64(SeedSequence([sampling_seed, B]))`，每次独立调用一次均匀无放回抽样；不同次允许重叠，更改组顺序不改变各组索引。`abs_error = ‖g_B − g_ref‖₂`；`rel_error = abs_error / ‖g_ref‖₂`。两类误差各算 mean、样本标准差（`ddof=1`）、median、P95（线性插值）、RMSE（误差模长平方的平均再开方）。`mean_gradient_abs_error` **先平均矢量再求距离**，不是 `abs_mean`。分母不高于阈值时只保留绝对量，相对列留空；单次抽样的样本标准差也留空。
- **图表**：[从原始表和汇总表绘图](plots.py#L36)、[斜率拟合](plots.py#L18-L33)。直方图共用全体绝对误差的 25 个等宽分箱、相同横纵坐标，纵轴为次数；箱线图显示离群点。05 图的参考形状为 `1/√B` 和 `√((N−B)/(N−1))/√B`，均在最小的 RMSE 为正且 `B<N` 的同一实测点归一化。拟合则对各组实测 `ln(B), ln(绝对 RMSE)` 作等权最小二乘，不强制经过归一化点。零 RMSE 无法取对数，会标明组别并保留原表；不足两个正值组不报斜率。

## 输出速查

| 位置 | 文件 | 用途 |
| --- | --- | --- |
| 各运行目录 | `config.json`、`environment.json`、`run.log` | 本次设置、库版本与设备、环境开关、源码版本/哈希、进度或报错；`COMPLETE` 仅在命令成功结束时出现 |
| `train_.../` | `training_history.csv`、`checkpoint.keras`、`checkpoint.json`、`split.npz` | 逐轮训练和验证值，末轮模型，初始/最终权重与文件哈希、更新数；划分索引对应原始 60,000 张的行号 |
| `measure_.../` | `reference_gradient.npy`、`reference_check.json`、`gradient_layout.json`、`weights.csv` | 完整参考向量、模长/尾批/交叉核验、坐标顺序、各阶段权重指纹 |
| `measure_.../` | `draws.csv`、`indices_B*.npy`、`summary.csv`、`mean_gradient_B*.npy` | 逐次误差、实际抽样索引、各组统计与平均梯度矢量。第 `draw` 次对应索引数组第 `draw-1` 行；用 `split['train'][positions]` 还原 MNIST 原始行号 |
| `measure_.../` | 可选 `gradients_B*.npy`；`MEASURED` | 可选矩阵形状为 `(repeats, 109386)`；`MEASURED` 表示原始表已写完且权重核验通过，即使出图中断也可单独 `plot` |
| `figures/` | `01_histograms.png`、`02_boxplots.png`、`03_error_statistics.png`、`04_rmse_measured.png`、`05_rmse_references.png`、`rmse_fit.json` | 分布、箱线、绝对/相对统计、纯实测双对数图、参考/拟合叠图；JSON 记录实测拟合斜率、截距、参与组及归一化点 |

运行目录由现有 `.gitignore` 排除。默认保留复查所需的索引、参考矢量及各组平均矢量；不提交数据集、模型或逐次梯度。

## 实际验证（人工数据，2026-12-03）

在已有 Python 3.12.16 / TensorFlow 2.20.0 / Keras 3.15.1 / NumPy 2.3.5 / Matplotlib 3.10.8 CPU 环境运行了 [check_synthetic.py](check_synthetic.py)。13 个合成训练样本、3 个合成验证样本、1 轮训练，重载后不带优化器。下列数值仅验算工具，不是 MNIST 梯度噪声结果。

| 核验 | 实际结果 |
| --- | --- |
| 6 段、109,386 维，逐段与独立 NumPy float64 反向传播比较 | 13 个样本一次性求导与 NumPy 的矢量 L2 差 `5.112e-7`；按 5 分块加权后与 NumPy 的差 `4.970e-7` |
| 分块大小 5 与 4，尾批分别为 3 与 1 | 矢量 L2 差 `5.539e-7`，低于本用例阈值 `2.318e-5` |
| 3 组 × 4 次合成抽样 | 已重放索引、检查组内单次无重复、逐次矢量与 NumPy 对照、由保存的矢量复算两类统计和平均矢量距离；权重指纹 7/7 一致 |
| 独立零梯度用例（另 2 次合成抽样） | 完整梯度模长及绝对 RMSE 为 0；相对量、单次样本标准差和不可拟合的斜率留空，不删除原始观测 |

本地每次自检另存 `synthetic_checks.json` 和带 **Synthetic check (not MNIST)** 标识的图。已用单独的 `plot` 命令重绘合成数据，5 张图和拟合 JSON 与原输出逐字节一致。默认 54,000 张上的数值精度、正式采样分布与斜率均须本人运行后再看；本次未验证跨设备逐位复现。
