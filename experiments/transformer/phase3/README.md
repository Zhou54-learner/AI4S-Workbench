# 第三阶段｜操作对齐机制对照

[实测报告](REPORT.md) · [三阶段实验逻辑与原论文模块索引](../OVERVIEW.md) · [汇报用图](results/figures/)。本目录只增加开发规则上的机制验证；不包含 PPT、模型权重或个人学习记录。

## 不训练，先读证据

使用仓库原环境，从根目录运行：

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location experiments/transformer/phase3
& $py -m unittest -v test_phase3
& $py analyze.py --check      # 由逐例预测、真实规则和信号重算，并与归档指标逐项对比
& $py plots.py                # 从归档 CSV 重绘 SVG、PDF、300 dpi PNG，写入新的 runs 目录
```

## 复验：先选问题，再选入口

| 问题 | 命令（上面的 `$py`） | 什么保持不变？ |
|---|---|---|
| 已学成的模型收到错信号时怎样？ | `& $py evaluate.py --seed 17` | A：自动核验第二阶段 C1 末端权重 SHA-256，逐条件检查评价前后权重张量哈希不变 |
| 从开始就给固定错位，能否纠正？ | `& $py train_phase3.py C2 17` | B：只跑一条新轨迹，固定数据、初始化种子、batch 顺序和 3,000 次预算，打印新运行目录 |
| 逐步评价一条新轨迹？ | `& $py evaluate.py --seed 17 --train-dir <训练目录>` | 读取 180/900/3000 各自的权重，分开测真实前缀与预测前缀、短程与长程；C2 末轮额外测关闭/改正侧路 |
| 完整重做五组对照？ | `& $py suite.py --jobs 1`，再 `& $py evaluate_suite.py <suite目录> --jobs 1` | 每条轨迹独立进程。不选最佳种子或轮次，默认顺序运行；可显式设 `--jobs 2` 等 |

`<…>` 表示替换为本次实际路径，不是字面命令参数。全新克隆没有一期/二期训练权重：B 和归档核验不受影响。A 可用第二阶段 `trajectory.py mixed --model aligned --seed 17` 复建后，通过 `--frozen-weights <u3000.weights.h5>` 提供权重；不符合原始哈希的文件会被拒绝，不当作原实验。种子 29 同理。不需要调用一期或二期测试评价脚本。新跑环境不保证逐位一致。

**归档路径。** `package_phase3.py <suite目录> <全部A和B评价目录…>` 校验完整矩阵、相同种子的初始化与批次哈希，整理到新的 `runs/*-p3-evidence`。`analyze.py <该目录>` 写另一个新分析目录；将其中 CSV 与 `audit.json` 合入新证据目录后即可 `analyze.py <该目录> --check`。历史 `results/` 不自动覆盖。归档证据的逐文件校验见 [SHA256SUMS](results/SHA256SUMS)。实际模型配置、环境和设计分别在 [training-configs.json](results/training-configs.json)、[design.json](design.json)。

## 原始数据怎样复核？

1. [episodes.csv](results/episodes.csv) 每个 `(cohort,i)` 对应一条验证题；`order` 是 15 条完整映射记录的排列，规则指纹在[一期规则表](../results/splits/seq/rules.json)的 `val` 组解析。`C0` 至 `P` 列保存每个条件的**实际输入 ID**，不是事后推断。
2. [raw-index.json](results/raw-index.json) 记录臂、训练条件、评价条件、种子、更新次数、源权重和每个压缩文件的哈希。按 `(cohort,i)` 把[预测文件](results/raw/)与题目表连接，可比较同一道题在同一个模型下换信号后的答案。`nll` 为每一步正确标签的负对数似然（nats）。
3. [scores.csv](results/scores.csv) 提供 token、最终状态和整序列指标；[steps.csv](results/steps.csv) 给出逐步样本数、准确率、损失；[alignment-strata.csv](results/alignment-strata.csv) 按查询长度与实际 ID 匹配分组；[conflict-choice.csv](results/conflict-choice.csv) 只看两种操作将产生不同状态的步骤。
4. [signal-scale.csv](results/signal-scale.csv) 是从实际检查点的 embedding 向量算出的范数、比值与实际匹配比例；[checkpoints.csv](results/checkpoints.csv) 记录权重、训练顺序与各轮信号流累计哈希。`C0` 的 `-1` 只表示没有侧路，不是额外送入网络的向量。

读代码顺序：[输入构造](fixtures.py) → [唯一发生改动的模型入口](controlled.py) → [训练轨迹](train_phase3.py) → [冻结干预与无标签自回归](evaluate.py) → [独立指标重算](analyze.py)。正文报告与索引用于帮助后续自主理解，不是掌握情况证明。
