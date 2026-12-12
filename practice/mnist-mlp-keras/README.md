# MNIST MLP：自主代码实践

[当前接续点](../../STATUS.md) · [E02–E04 两批实验的联读索引](../../experiments/README.md#两本图册怎么一起读) · [个人推演与纠错](learning-log.md)

12 月 12 日的[结构与激活补充实验](../../experiments/mnist-mlp-keras/structure-activation/README.md)由本地 Codex 运行。可以同下方 Track A 原件一起分析。个人推演和判断在实际发生后记入学习日志。

**E01 自主学习率实验已归档七组；练习 05（布尔数组与错分统计）已完成。** 正式 MNIST 实验已完成训练、ReLU 对照和独立测试；学习进度不要求与实验开发同步。

**E02、E03 Track A（2026-12-07）**　正式矩阵已由本人运行，49 个标签对应 37 次训练。[13 页实测图册、完整分层诊断与数值复核](e02-e03-review/README.md) · [原参数、命令及工程核验](e02-e03-track-a/README.md)。

**12 月 7 日的学习记录**　本人已阅读 E02/E03 辅助分析报告，当时决定先恢复自主分析。GN01 已有个人推演与初步自主分析。详见[当时的接续安排](learning-log.md#大组会后自主学习接续本人明确要求)和[周报素材](learning-log.md#周报素材截至2026-12-07仅已开展的工作)。

**E02-GN01（2026-12-03 实测，12-07 归档）**　[原程序与操作说明](e02-gn01/README.md) · [原始记录、优化图册与核验](assets/2026-12-03-e02-gn01/README.md)。

参考基准：正式项目 [experiments/mnist-mlp-keras](../../experiments/mnist-mlp-keras/README.md)，代码版本 [0211302](https://github.com/Zhou54-learner/AI4S-Workbench/tree/0211302c4c8534be44454a3a770c28ca5dd36a45/experiments/mnist-mlp-keras)。此版本对应正式独立测试阶段；此后的输出保护改动不改变这里的学习基准。理论记录见[神经网络基础](../../learning/foundations/neural-network-basics.md)。

| 学习内容 | 对应参考文件 | 当前状态 |
| --- | --- | --- |
| 随机索引、数据划分、归一化 | train.py | 对话中独立模拟正确；索引和数据的区别已补充 |
| 条件表达式、布尔变量、f-string | train.py | 对话中修正赋值/比较混淆，完成文件名练习 |
| History、字典、range、列表索引 | train.py | 对话中修正循环冒号、键与索引偏移 |
| 概率数组、axis、max/argmax | evaluate.py | 对话中结果正确；已纠正行列方向表述 |
| 布尔数组、错误样本交集 | evaluate.py | [05-error-analysis.py](05-error-analysis.py) 已独立完成并通过本地复跑核验 |
| 混淆矩阵 | evaluate.py | 待学习 |
| 线性层等效折叠 | train.py 的线性模型 | 待独立推导及数值验证 |

前四项是既有聊天练习的真实进度，不代表本地已运行，也不补造历史代码提交。后续可按需要亲手复现并提交。

## 练习 05：布尔数组与错分统计

AI 提供了骨架和 6 个人工样本的标签及预测值。学习者独立编写、纠错并运行了分组、计数、取索引和总数检验的代码，ChatGPT 已做逻辑检查。这些数据不是正式 MNIST 测试结果。

2026-11-27，Codex 用仓库现有环境（Python 3.12.14、NumPy 2.3.5）原样复跑了脚本。从仓库根目录的 PowerShell 运行：

```powershell
.\.venv\Scripts\python.exe .\practice\mnist-mlp-keras\05-error-analysis.py
```

完整过程与来源分工见 [learning-log.md](learning-log.md)。[六张原始截图](learning-log.md#原始证据索引)已于 2026-11-27 归档，均与[随包 SHA-256 清单](assets/2026-11-27/SHA256SUMS.txt)一致。最终个人实现提交为 [0155bcd](https://github.com/Zhou54-learner/AI4S-Workbench/commit/0155bcdc4b7abb09303b0c230e53bd3769bc800d)。

### 纠错记录

1. **区分 PowerShell 和 Python 交互环境（REPL）。** 上面的启动命令在 PowerShell 中执行；看到 `>>>` 时，Python 正在等一条 Python 语句。要执行启动命令，先用 `exit()` 返回 PowerShell。
2. **逐个样本做逻辑判断。** `pred_a != y_true` 和 `pred_b != y_true` 各得到一个布尔数组，每个 `True` 表示对应样本被该模型错分。用 `&` 对同一位置取“且”，用 `~` 逐项取反。例如 `wrong_a & ~wrong_b` 表示“仅 A 错”，不能用 Python 的 `and` 代替逐项运算。
3. **区分布尔数组、数量和索引。** 以“仅 B 错”为例，`wrong_only_b` 是 `[False, True, False, False, True, False]`，求和得到数量 `2`，不再保留位置。把 `np.flatnonzero()` 的输入从求和后的数量改为原始布尔数组，即 `np.flatnonzero(wrong_only_b)`，才得到样本索引 `[1, 4]`。
4. **用样本个数检查总数。** `np.sum(y_true)` 加的是标签值，本例为 `15`，不是样本数。改为 `count_all == len(y_true)` 后，比的是四组数量之和与实际样本数 `6`。

### 复跑结果

| 分组 | 样本数 | 样本索引（从 0 开始） |
| --- | ---: | --- |
| A、B 均错 | 1 | `[5]` |
| 仅 A 错 | 1 | `[2]` |
| 仅 B 错 | 2 | `[1, 4]` |
| A、B 均对 | 2 | `[0, 3]` |

四组数量之和为 `6`，脚本的总数检验输出 `True`。对照四组索引，0 到 5 每个位置都恰好出现一次。

学习版本与项目版本的对应关系由本 README 维护；升级参考时记录新 commit、影响及是否需要重做练习。不覆盖已有的个人实现。

## E01：学习率敏感性与调度（2026-12-01）

学习者在正式项目 `train.py` 的基础上自行操作、改参和运行了五个固定 LR、S01 分段和 S02 平台降率；三个脚本分别是[固定](E01-learning-rate.py)、[分段](E01-learning-rate-schedule.py)、[平台](E01-learning-rate-adaptive.py)。参考代码在仓库基准 `f06dfdb`，个人脚本保留本机归档时的版本，不补造逐次修改历史。见[七组目录、原图、CSV 与校验清单](assets/2026-12-01-e01/README.md)及[学习日志](learning-log.md#e01学习率实验2026-12-01)。[正式复现结果与适用边界](../../experiments/mnist-mlp-keras/e01/REPRODUCTION.md)独立保存；个人脚本及原目录不是正式报告的输出位置。
