# MNIST MLP with Keras

本页保留第 1–5 步基线、E01 学习率和 E03-04/E04-01 补充实验入口。要比较 E02–E04，请从[两本图册与原始表](../README.md#两本图册怎么一起读)进入。个人学习接续见 [STATUS.md](../../STATUS.md)。

[E05 从梯度到参数更新](optimizer-updates/README.md) · [四页图册](optimizer-updates/results/atlas.pdf)（指定梯度、真实训练批次与三个种子的配对复验）

这是 AI4S Workbench 的第一个小型动手实践。初步目标是借助 Keras 和 MNIST 手写数字识别任务，亲自走通神经网络的基础机器学习流程。

## 任务边界

- 以小型多层感知机（MLP）作为入门对象，理解输入、隐藏层、输出、参数、损失函数与优化。
- 覆盖数据准备、模型定义、训练、验证、独立测试与结果分析。
- 主要采用 **Markdown + Python**；如有实际需要再使用 Jupyter Notebook。
- Codex 可以辅助编码和调试，但模型选择、实验理解与结果判断由学习者参与完成。

## E01：学习率敏感性与调度策略（2026-12-01）

[Track B 标准实验报告、五类图表与复跑入口](e01/README.md) · [种子 42 双轨差异和复现条件](e01/REPRODUCTION.md) · [七组自主原件](../../practice/mnist-mlp-keras/assets/2026-12-01-e01/README.md)。9 种策略在固定验证划分上完成 5 个配对随机种子（45 次、450 轮）；原步骤 5 的独立测试结果仅作历史记录，不参与 E01 的调参、模型选择或评价。

## E03-04 与 E04-01 结构及激活补充实验（2026-12-12）

本地 Codex 已执行，个人自主分析待开展。[25 次单种子训练、13 页图册与客观数据](structure-activation/README.md)。

## 运行安全与自主学习（2026-11-27）

正式实验历史结果保留在本目录 `results/` 和本机 `checkpoints/`；下文记录的是原始正式实验，不是新运行的输出。

- 自主练习请从 [practice/mnist-mlp-keras](../../practice/mnist-mlp-keras/README.md) 开始，不在正式项目目录试错。
- 重复运行 train.py 时，每次创建唯一的 `runs/train_relu_*/` 或 `runs/train_linear_*/`，其中分别有 results 和 checkpoints，终端打印本次路径。既有正式 CSV、图和模型不会被默认覆盖。
- linear 训练默认只读原始 ReLU CSV（results/training_history.csv），若希望比较新的 ReLU 运行，需显式传入 `--baseline-history <新运行的 training_history.csv>`。本次对照的基线 CSV 随运行目录保留。
- evaluate.py 默认加载原来两个第 10 轮模型，新的评价结果写入唯一的 `runs/evaluate_*/results/`。若要指定其他模型，可显式使用 `--model-a <A模型路径> --model-b <B模型路径>`；新 JSON 记录模型来源。这个脚本仍是原始独立测试集评价，不应用于反复选择模型或调参；新扩展实验优先使用验证集。
- runs 默认不进入 Git。若新结果需要作为正式资产保存，先核实设置、结果、来源及局限，再显式归档；不得自动替换旧结果。

上述输出隔离代码已提交，尚待本地独立副本运行及 SHA-256 核验。下文原始训练和测试结果未重算。

## Windows 本地 Python 环境（2026-12-01）

自主练习和正式项目共用仓库根目录的 `.venv`。基础解释器现为 uv 管理的独立 Windows x64 CPython **3.12.16**，不再依赖 Codex。下文原实验的 Python 3.12.14 和所有结果保留为历史记录；此次只验证环境，未重新运行实验。

[requirements.txt](requirements.txt) 是四个核心库的版本清单；[Windows / CPython 3.12 完整版本快照](requirements-win-py312.txt) 记录从旧环境元数据恢复、在新环境核对过的全部 70 个包，包括原有的 Jupyter 内核与客户端。

在**尚无 `.venv` 的新副本**中，可从仓库根目录的 PowerShell 重建。若没有 uv，先执行 `winget install --id astral-sh.uv -e` 并新开终端。不要对现有 `.venv` 覆盖安装。

```powershell
if (Test-Path -LiteralPath '.\.venv') { throw '已有 .venv，请先备份。' }
$request = 'cpython-3.12.16-windows-x86_64-none'
uv python install $request
$base = uv python find --system --managed-python $request
& $base -m venv --without-pip .venv
uv pip install --python .\.venv\Scripts\python.exe --only-binary :all: -r .\experiments\mnist-mlp-keras\requirements-win-py312.txt
.\.venv\Scripts\python.exe -m pip check
```

在 VS Code 和 Notebook 内核选择器中选择仓库的 `.venv/Scripts/python.exe`；本机另有项目内核 `AI4S Workbench (.venv)`。已有终端需重开才会读取新的环境设置。命令行的数据与绘图缓存变量见下一节；迁移已下载的数据时只复制 `.keras/datasets/mnist.npz`，不复制旧解释器或 `site-packages`。独立 Python 自带 Tcl/Tk，不需要设置 `TCL_LIBRARY` 或 `TK_LIBRARY`。

## 第 1 步：MNIST 数据探索

[inspect_data.py](inspect_data.py) 通过 [Keras 的 MNIST API](https://keras.io/api/datasets/mnist/) 读取原始训练集与测试集。已在 Windows 的仓库虚拟环境中运行：Python 3.12.14、Keras 3.15.1、TensorFlow 2.20.0、NumPy 2.3.5、Matplotlib 3.10.8。

在仓库根目录用 PowerShell 运行：

```powershell
$venv = (Resolve-Path -LiteralPath '.\.venv').Path.Replace('\', '/')
$env:KERAS_HOME = "$venv/.keras"
$env:MPLCONFIGDIR = "$venv/.matplotlib"
& "$venv/Scripts/python.exe" -X utf8 '.\experiments\mnist-mlp-keras\inspect_data.py'
```

完整的本地缓存可直接离线加载；需要下载时，数据保存在 `.venv/.keras/datasets/`，不纳入 Git。

本次实测：训练图片为 `(60000, 28, 28)`，标签为 `(60000,)`；测试图片为 `(10000, 28, 28)`，标签为 `(10000,)`。原始数组都是 `uint8`，两组图片的像素范围均由 `[0, 255]` 变为 `float32` 的 `[0.0, 1.0]`。训练集首图由 `(28, 28)` 展平为 `(784,)`，并成功显示前 9 张训练图片及真实标签。

## 第 2 步：模型结构与单图前向传播

[inspect_model.py](inspect_model.py) 定义 `28×28 → Flatten(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)`。在仓库根目录用同一虚拟环境运行，无需配置绘图：

```powershell
$venv = (Resolve-Path -LiteralPath '.\.venv').Path.Replace('\', '/')
$env:KERAS_HOME = "$venv/.keras"
$env:KERAS_BACKEND = 'tensorflow'
& "$venv/Scripts/python.exe" -X utf8 '.\experiments\mnist-mlp-keras\inspect_model.py'
```

本次 CPU 运行中，三个 Dense 层的参数量分别为 100,480、8,256 和 650，总计 109,386（全部可训练）。训练集首图的真实标签是 5；归一化并添加批次维度后，输入形状为 `(1, 28, 28)`，类型为 `float32`，像素范围为 `[0.0, 1.0]`。未训练模型的输出形状为 `(1, 10)`，本次 Softmax 概率和为 `0.99999994`。权重是随机初始化的，重跑的概率可能不同；概率和接近 1 不代表模型能可靠分类。

## 第 3 步：模型训练

[train.py](train.py) 不加参数时训练模型 A，复用第 2 步的 ReLU 网络。从原始训练集按种子 `42` 打乱索引，分出 54,000 张训练图片和 6,000 张验证图片；两组索引无重叠，图片均为 `float32`，像素范围为 `[0.0, 1.0]`。原始 10,000 张测试图片在本训练阶段保持原样，不参与训练、验证或评价。

2026-11-24 在 Windows CPU 上用仓库 `.venv` 实际运行（Python 3.12.14、TensorFlow 后端；版本见 [requirements.txt](requirements.txt)）。配置为 Adam（学习率 `0.001`）、Sparse Categorical Crossentropy、Accuracy、10 个 Epoch、Batch Size 128。每轮 422 个批次，最后一批 112 张。固定种子用于划分和初始化，跨环境不保证数值完全相同。

在仓库根目录用 PowerShell 运行：

```powershell
$venv = (Resolve-Path -LiteralPath '.\.venv').Path.Replace('\', '/')
$env:KERAS_HOME = "$venv/.keras"
$env:MPLCONFIGDIR = "$venv/.matplotlib"
$env:KERAS_BACKEND = 'tensorflow'
$env:CUDA_VISIBLE_DEVICES = '-1'
& "$venv/Scripts/python.exe" -X utf8 '.\experiments\mnist-mlp-keras\train.py'
```

第 10 轮实测：训练 Loss **0.0224**、Accuracy **99.41%**；验证 Loss **0.1115**、Accuracy **97.05%**。逐轮原始数值见 [training_history.csv](results/training_history.csv)。

![10 轮训练与验证的 Loss、Accuracy 曲线](results/training_curves.png)

本地 `checkpoints/mnist_mlp.keras` 保存的是第 10 轮结束时的完整模型，不是按验证指标挑选的检查点。已验证可以重新加载；模型文件不纳入 Git。此路径为已归档的历史模型位置；新运行不再写入此路径。

## 第 4 步：ReLU 对照实验

- **模型 A（ReLU）**：读取提交 `1ebc3db` 的[逐轮历史](results/training_history.csv)作为基线，不重训。
- **模型 B（linear）**：学习者亲手将两个隐藏层的激活设为 `linear`。隐藏层仍为 128 和 64 个单元，输出层仍为 10 类 Softmax。两个模型各有 109,386 个可训练参数。

2026-11-24 在相同的 Windows CPU `.venv` 和 TensorFlow 后端运行 B，依赖版本与第 3 步一致。复用种子 `42`、54,000 / 6,000 的训练／验证划分、`float32` 归一化，以及 Adam（学习率 `0.001`）、稀疏分类交叉熵、Accuracy、10 轮与 Batch Size 128 的训练设置。未使用独立测试集，未增加早停、正则化或调参。

沿用第 3 步的 PowerShell 环境变量设置，在仓库根目录把运行命令改为：

```powershell
& "$venv/Scripts/python.exe" -X utf8 '.\experiments\mnist-mlp-keras\train.py' --linear
```

第 10 轮实测：

| 模型 | 训练 Loss | 训练 Accuracy | 验证 Loss | 验证 Accuracy |
| --- | ---: | ---: | ---: | ---: |
| A（ReLU） | 0.0224 | 99.41% | 0.1115 | 97.05% |
| B（linear） | 0.2620 | 92.60% | 0.3004 | 92.20% |

模型 B 的逐轮原始指标见 [training_history_linear.csv](results/training_history_linear.csv)。下图蓝色为 A、橙色为 B，实线为训练、虚线为验证。

![有无隐藏层 ReLU 的训练与验证 Loss、Accuracy 对比](results/relu_comparison.png)

本地 `checkpoints/mnist_mlp_linear.keras` 保存第 10 轮结束时的模型 B，已验证可以重新加载，模型文件不纳入 Git。运行前后核对了 SHA-256，模型 A 的 CSV、曲线和模型均未改变。本次仅记录固定划分下各一次运行的结果，不代表独立测试表现。

## 第 5 步：独立测试集评价

[evaluate.py](evaluate.py) 使用 [Keras MNIST](https://keras.io/api/datasets/mnist/) 的原始 10,000 张测试图片，转换为 `float32` 并除以 `255.0`，与训练阶段的预处理一致。只加载本地 `checkpoints/mnist_mlp.keras`（A，ReLU）和 `checkpoints/mnist_mlp_linear.keras`（B，linear）；两者均为第 10 轮结束时的模型。没有重训、修改权重或依据测试结果选择模型或调参，运行前后核对了两个模型文件的 SHA-256。

`main()` 准备数据、依次加载 A 与 B，并为每个模型调用一次 `evaluate_model()`。学习者亲手填写该函数的三个核心调用：`evaluate()` 返回整体 Loss 和 Accuracy；`predict()` 返回 `(10000, 10)` 的逐图类别概率；`argmax` 沿类别轴得到 `(10000,)` 的预测标签。`main()` 用预测标签与真实标签统计混淆矩阵和错分组合，并保存图表。

2026-11-24 在第 3 步同一 Windows CPU `.venv` 中运行（Python 3.12.14、TensorFlow 2.20.0、Keras 3.15.1、NumPy 2.3.5、Matplotlib 3.10.8）。沿用第 3 步的 PowerShell 环境变量设置，在仓库根目录运行：

```powershell
& "$venv/Scripts/python.exe" -X utf8 '.\experiments\mnist-mlp-keras\evaluate.py'
```

| 模型 | 测试 Loss | 测试 Accuracy | 正确 | 错误 |
| --- | ---: | ---: | ---: | ---: |
| A（ReLU） | 0.0976 | 97.45% | 9,745 | 255 |
| B（linear） | 0.2926 | 92.18% | 9,218 | 782 |

两模型均错 **198** 张，仅 A 错 **57** 张，仅 B 错 **584** 张；均对 **9,161** 张。[test_results.json](results/test_results.json) 保存未舍入指标、混淆矩阵计数、错分数量及示例索引。已核对两张矩阵的计数均为 10,000，且对角线计数与 `evaluate()` 的 Accuracy 一致。

下图的行是真实数字，列是预测数字，格内数字为图片数。

![模型 A 与 B 的独立测试集混淆矩阵](results/test_confusion_matrices.png)

错分示例按三种组合分组，以种子 `42` 每组不放回抽取两张。`Test #` 是从 0 起算的测试集索引；括号内为模型给**自己预测类别**的概率，显示到 0.1%。六张图只用来展示三种错分组合，不代表整体错分分布。

![错分示例：原图、真实标签、A 与 B 的预测标签及其概率](results/test_error_examples.png)

错分示例图使用 [MNIST 测试图片](https://keras.io/api/datasets/mnist/)（© Yann LeCun、Corinna Cortes），图像放大展示并添加标签与概率标注。该图按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 分享。

## 后续

对照结果和错分现象的进一步分析由学习者安排，不使用这次测试结果回头调参。

## 实验记录约定

完成后在本目录补充实际可运行的代码、必要依赖说明、运行方式和真实结果；轻量图表可以就地保存在 `results/`。不得用示例预测或未执行代码代替实际验证。

关联：[仓库主页](../../README.md) · [学习路线](../../ROADMAP.md) · [当前进度](../../STATUS.md) · [神经网络基础笔记](../../learning/foundations/neural-network-basics.md)。
