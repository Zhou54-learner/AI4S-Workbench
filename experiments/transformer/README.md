# Mini Transformer Lab — Contextual Learning and Sequential Reasoning

在每个 episode（一次独立的题目）中，状态和操作的名字不变，操作的含义由本题的**完整置换表**决定。给定初始状态，依次执行查询中的操作，预测经过的每个状态。这是服务于 [Transformer 学习规划](../../learning/transformer/study-plan.md) 的教学实验，不是机器翻译复现、原创研究或个人掌握程度记录。

**先看什么：** 手算核对看 [T0 报告](T0.md)；要选汇报材料或查看诚实的失败结果，看 [训练与机制实验记录](RESULTS.md)。汇报用图有 [SVG、PDF 与 300 dpi PNG](results/figures/)。已有人工笔记和练习没有搬移或改写。

第二阶段：[多步失败诊断与改进报告](phase2/REPORT.md) · [训练复验及学习资源索引](phase2/README.md)。

第三阶段：[操作对齐机制受控验证](phase3/REPORT.md) · [可复现代码与原始预测](phase3/README.md) · [三阶段实验逻辑与原论文模块索引](OVERVIEW.md)。

## 快速启动（从仓库根目录，PowerShell）

本机实际环境：uv 0.13.10 管理的 CPython 3.12.16，复用原 `.venv`；TensorFlow 2.20.0、Keras 3.15.1、NumPy 2.3.5、Matplotlib 3.10.8，Windows x86-64，CPU。未升级训练环境。独立环境可按这四个包版本安装，不要覆盖原环境。无需下载数据或安装绘图字体。

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location experiments/transformer
& $py -m unittest -v test_lab             # 数学、数据、遮罩和推理检查
& $py t0.py                               # 每次打印新的 runs/...-t0 目录
& $py worlds.py seq                       # 新的可重建、带审计的数据划分
& $py train.py b single --seed 17         # 独立训练、验证、未知规则与成对评价
& $py verify_results.py                   # 不训练，逐条重算已经归档的标签与评价
& $py plot.py --archive results           # 从已归档数据重绘到新的 runs 目录
```

**从小样本到 T2 正式训练：** 先跑 `diagnostic`，它会输出本次诊断目录。下面用 PowerShell 接住第一行路径；只有通过诊断才继续，门槛与配置都被检查。

```powershell
$log = @(& $py train.py seq diagnostic --seed 17)
if ($LASTEXITCODE -ne 0) { throw '诊断未通过，检查本次 runs 日志' }
$gate = $log[0]; $log
& $py train.py seq transformer --seed 17 --gate $gate
```

`a single` 对应 T1-a；`b single` / `b multi` 对应 T1-b；`seq transformer` / `mlp` / `lstm` 使用相同的序列目标。`seq final-pe` / `final-set` 则只预测最终状态，专用于位置对照。复制 [config.json](config.json) 再修改，运行时加 `--config 路径`；T2 改配置后需重新跑同配置诊断。训练种子控制初始化、dropout 与批次顺序，不改变数据划分。命令默认只跑一个种子。

**完整复验：** `& $py suite.py` 先测单元、T0 和过拟合，再依次训练 8 个任务/模型条件 × 3 个种子。`runs/*-suite/runs.txt` 记录该轮的确切输入目录。`archive_results.py <本轮 runs.txt>` 只在新的 `runs/*-evidence` 整理轻量表；`verify_results.py <新证据目录>` 独立核验，人工审查后才可归档。`replay.py <某个训练目录>` 读取本机权重，逐文件比较新旧评价，不动旧结果。不上传权重、缓存、控制台绝对路径或重复运行目录。

## 从输入到监督信号

1. [worlds.py](worlds.py)：一个规则是 M 个长度 N 的置换元组；每次打乱全部 N×M 条 `(源状态, 操作, 结果)`。`oracle` 顺序查表给出标签；`from_context` 从打乱后的记录独立重建查表。规则指纹、样本索引和标签不作为编码器输入。
2. 按**整套规则**先分 train / val / test，再各自抽查询。T1 对每套规则遍历全部起点×操作；T2 长度 2–6 均衡，每条查询的起点及各操作均匀抽样（同组内允许重复）。训练、验证和测试共用固定划分种子，不以测试集选模型、选轮或调参。输入顺序也没有直接编码答案。详见 [划分与逐条追溯](results/splits/) 和 `audit.json`。
3. [models.py](models.py)：T1 单头随机学习无偏置 Q/K/V 投影；输入是源状态、操作和目的地的独热块。仅算最后的查询行，在上下文候选上归一化；无输出层或硬查表。扩展版训练状态/操作 embedding、记录投影、4 头查询与输出层，无上下文位置编码。
4. T2 将每条记录嵌入为一个向量；编码器看到「整组记录 + 一个起点 + 有序操作」。仅操作附加正弦位置编码，不同角色用类型向量区分。两层 **Post-Norm** 编码器、两层 Post-Norm 解码器：每个子层计算后先与输入残差相加，再做 LayerNorm。每层 4 头、宽度 64、FFN 128/ReLU；解码器含 causal self-attention 与 cross-attention。结构参考 Vaswani 等 (2017) 第 3 节；这里的分块输入、固定长度已知、优化预算与数据都不同，不复现论文训练或翻译分数。
5. [train.py](train.py)：训练时右移为 `BOS, s1, …, s(L-1)`；监督为 `s1, …, sL`。有效 token 的交叉熵求和再除以有效 token 数，PAD 不作目标。填充键不被读取，未来解码位置被屏蔽。Adam，无学习率搜索，固定末轮评价。`history.csv` 训练指标是该轮批次更新时的累计值，验证是轮末推理模式的值。
6. [evaluation.py](evaluation.py)：teacher forcing（TF）每步给真实前缀；自由自回归（AR）只用 BOS 和模型自己的预测，连构建输入都不读目标。操作长度已知，按 L 步结束，无 EOS。完整序列 TF/AR 精确匹配应一致（第一次错误之前前缀相同）；逐 token 与最终状态准确率不必一致。

## 可以亲手追的四个问题（不是学习验收）

| 问题 | 从哪里开始 | 看哪个量 |
|---|---|---|
| 检索权重和分类概率有什么区别？ | `t0.py: forward` | 同一个查询，5 个 token 权重 → 3 个 logits → 3 个类别概率 |
| 屏蔽一个位置和冻结一个参数有什么区别？ | `t0.py: backward`，图 03–06 | 分别对照 `dV[4]`、`dWV`、更新后的 `V[4]` |
| 模型是真的读规则，还是只猜中了一个状态？ | `evaluation.py: pairs` | E01 两端都正确 vs. 仅预测发生改变 |
| 位置编码和真实中间状态各起什么作用？ | `models.py: Transformer`、`evaluation.py: autoregress` | 比较 E02 最终状态对照；E03 分开看 TF/AR、逐步/整序列 |

工程实现、运行与复验由 AI 完成。报告限于本次运行事实；实验解释与汇报取舍留给学习者审定。
