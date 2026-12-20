# 按问题查实验与证据

[当前接续点](../STATUS.md) · [个人学习日志](../practice/mnist-mlp-keras/learning-log.md) · [研究方法](../learning/methods/README.md)

想自己先判断时，先读问题和图，再查表，最后打开解释与复核报告。这里同时索引个人实践和 AI 执行的实验，原件各留在产生它的目录。

## 两本图册怎么一起读

**[12 月 7 日图册](../practice/mnist-mlp-keras/e02-e03-review/results/track_a_atlas.pdf)** 记录 E02、E03 的对照，**[12 月 12 日图册](mnist-mlp-keras/structure-activation/results/atlas.pdf)** 增补近似等参数和激活函数对照。每本 13 页。可按一个问题横向读，不必从两本的第一页读到最后一页。

| 想判断什么 | 12 月 7 日 | 12 月 12 日 | 用什么复算 |
| --- | --- | --- | --- |
| 冻结模型测到的梯度噪声，怎样联系到实际训练？改变批大小时，比较的是相同样本张次、更新次数，还是时间？ | [第 1–5 页](../practice/mnist-mlp-keras/e02-e03-review/results/FIGURES.md) | 对照新实验采用的[训练口径](mnist-mlp-keras/structure-activation/README.md) | [预算与验证节点](../practice/mnist-mlp-keras/e02-e03-review/results/tables/validation_nodes_49.csv) · [学习率配对](../practice/mnist-mlp-keras/e02-e03-review/results/tables/linear_pairs.csv) |
| 加深网络时，固定层宽、隐藏单元总数或参数总数，分别排除了哪些解释？ | 第 6–8 页，宽度、深度与 192 个隐藏单元 | 第 2–4 页，核对参数偏差，再看三种约束 | [固定 192 单元](../practice/mnist-mlp-keras/e02-e03-review/results/tables/fixed192.csv) · [三种约束与来源](mnist-mlp-keras/structure-activation/results/tables/constraints.csv) |
| 同一深度换激活函数，差异从哪里出现？能否推广到另一种深度？ | 第 9–13 页，回查 ReLU 的逐层表现 | 第 5–6 页，先在同一深度比较六种激活 | [逐轮记录](mnist-mlp-keras/structure-activation/results/tables/history.csv) · [相对 ReLU 的差值](mnist-mlp-keras/structure-activation/results/tables/activation_vs_relu.csv) |
| 激活前后、反向传播和参数梯度，哪一种读数能帮我区分两种解释？ | 第 9–13 页，回到同一层、同一时刻 | 第 7–8 页看前向量，第 9–10 页看对应梯度，第 11–13 页看参数梯度 | [原逐层表](../practice/mnist-mlp-keras/e02-e03-review/results/tables/diagnostics_layers.csv) · [补充逐层表](mnist-mlp-keras/structure-activation/results/tables/diagnostics_layers.csv) · [测量定义](mnist-mlp-keras/structure-activation/results/README.md) |

**合并分析时先核对来源。** 12 月 7 日 Track A 的 49 个标签对应 37 次训练，另有 12 个标签复用已有结果。12 月 12 日由本地 Codex 执行的 25 次训练包括 21 个新增配置和 4 个同种子重跑。复用标签和同种子重跑都不能增加独立随机种子数。跨批比较先查配置、初始化、训练预算、探针和测量时点。

- 12 月 7 日　[运行参数与改组位置](../practice/mnist-mlp-keras/e02-e03-track-a/README.md) · [实测来源](../practice/mnist-mlp-keras/e02-e03-review/README.md) · [标签对应关系](../practice/mnist-mlp-keras/e02-e03-review/results/tables/label_sources.csv) · [数值复核](../practice/mnist-mlp-keras/e02-e03-review/results/AUDIT.md)
- 12 月 12 日　[配置与命令](mnist-mlp-keras/structure-activation/README.md) · [页码与数据](mnist-mlp-keras/structure-activation/results/README.md) · [重跑来源](mnist-mlp-keras/structure-activation/results/tables/rerun_sources.csv) · [核验记录](mnist-mlp-keras/structure-activation/results/verification.json)

## E05：从梯度到参数更新

同一训练批次中，梯度与更新前后的参数怎样一一对应？[四页图册](mnist-mlp-keras/optimizer-updates/results/atlas.pdf)第 1 页比较两段指定梯度历史，第 2–3 页对应 12 月 12 日第 11–13 页，区分[真实更新](mnist-mlp-keras/optimizer-updates/results/tables/updates.csv)与[固定探针](mnist-mlp-keras/optimizer-updates/results/tables/probe_gradients.csv)。第 4 页列三个训练种子的配对差值。种子 42 是同种子补测，不重复计数。[配置、原始证据与复核命令](mnist-mlp-keras/optimizer-updates/README.md)

## 回到 MLP 的基础实验

| 问题 | 实验与证据 |
| --- | --- |
| 从数据到独立测试，模型在哪一步更新？错分样本如何检查？ | [MNIST 基线与 ReLU 对照](mnist-mlp-keras/README.md) · [个人错分练习](../practice/mnist-mlp-keras/README.md) |
| 固定、分段和反馈调节学习率各改变了什么？ | [E01 七组自主原件](../practice/mnist-mlp-keras/assets/2026-12-01-e01/README.md) · [标准实验](mnist-mlp-keras/e01/README.md) · [双轨复现与边界](mnist-mlp-keras/e01/REPRODUCTION.md) |
| 固定权重时，批梯度与全集梯度的差怎样测？ | [E02-GN01 测量程序](../practice/mnist-mlp-keras/e02-gn01/README.md) · [700 条观测、图册与校验](../practice/mnist-mlp-keras/assets/2026-12-03-e02-gn01/README.md) |

## Mini Transformer Lab

[快速启动](transformer/README.md) · [教学任务与论文模块](transformer/OVERVIEW.md) · [原论文学习记录](../learning/transformer/README.md)

| 问题 | 可检查的对照 |
| --- | --- |
| T0　一次更新里，匹配与取值分别改变了什么？ | [手算、有限差分、自动微分和分组更新](transformer/T0.md) |
| T1　模型会随本题规则变化而改答案吗？ | [单步检索和成对反事实测试](transformer/RESULTS.md) |
| T2　多步失败时，预算不足、前缀错误和操作选择怎样分开查？ | [诊断报告](transformer/phase2/REPORT.md) · [复验入口](transformer/phase2/README.md) |
| T3　训练好的模型依赖哪条信息？换一种对应关系重新学习又如何？ | [冻结干预与匹配重训](transformer/phase3/REPORT.md) |

这些教学实验有明确的任务、长度和训练条件。讨论原论文、任意长度泛化或真实物理问题时，需要各自的证据。
