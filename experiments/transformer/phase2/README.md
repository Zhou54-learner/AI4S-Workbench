# Mini Transformer Lab｜第二阶段

[读实测报告](REPORT.md) · [浏览 4 组 SVG / PDF / 300 dpi PNG](results/figures/) · [回到第一阶段](../README.md)。本目录只新增教学工程资产，不替换基线代码、结果或个人学习笔记。

## 快速启动

从仓库根目录，使用一期原有 Windows CPU 环境：CPython 3.12.16、TensorFlow 2.20.0、Keras 3.15.1、NumPy 2.3.5、Matplotlib 3.10.8。无外部数据，无需升级依赖。

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location experiments/transformer/phase2
& $py -m unittest -v test_phase2
& $py verify_phase2.py         # 无需权重，独立从逐例记录重算
& $py error_onset.py           # 从原始预测提取固定 L=6 的首次错误
& $py plot_phase2.py           # 从已归档数据重绘；输出到新的 runs 目录
```

**仅复验冻结 T1 循环：** 本机有一期原始权重时，直接 `& $py evaluate_phase2.py --seed 17`。全新克隆不含权重，可先执行下列命令。重建只训练于原训练规则，不会调用一期测试评价；只有 SHA-256 与一期相符的文件才被接受。种子 29 类似，用 `MTL_T1_WEIGHTS_29`。

```powershell
$r = @(& $py rebuild_t1.py --seed 17)[-1]
$env:MTL_T1_WEIGHTS_17 = Join-Path $r 'model.weights.h5'
& $py evaluate_phase2.py --seed 17
```

**训练与机制对照：** `trajectory.py` 每次打印唯一运行目录，生成同一条轨迹的 180/900/3000 步权重、逐轮日志和实际配置。下面复验一个对齐模型；复验原架构改为 `--model transformer`，单步/两步控制将 `mixed` 换为 `l1` / `l2`。实际矩阵是原架构 seed 17 的三种长度、seed 29 的 mixed，加上对齐架构 seed 17/29 的 mixed。不要用一期 `train.py` 来替代这里的开发入口，因为一期流程会评价历史测试集。

```powershell
$log = @(& $py trajectory.py mixed --model aligned --seed 17)
if ($LASTEXITCODE -ne 0) { throw '训练未完成，请检查本次运行' }
$run = $log[0]
& $py evaluate_phase2.py --trajectory $run
& $py ablate.py $run            # 仅验证规则；不重训，不更改权重
```

**冻结与重绘的边界：** `holdout.py freeze <四个 mixed 训练目录>` 先保存四个 3,000 步端点与两个一期 T1 的哈希，再用 `holdout.py confirm <冻结目录/protocol.json>` 抽取新规则。只为重放本轮时，用 `results/protocol.json` 和 `--seed 3600121497607342701`；`--weights paths.json` 可按 `transformer-17`、`aligned-29`、`single-17` 等六个键指定本机权重。若非同一冻结权重，工具会拒绝冒充同一次确认。新训练的端点应有自己的协议；本轮确认题不作未来验证集。

`curate.py --evals <完整开发评价目录列表> --freeze <冻结目录> --confirm <确认评价目录>` 核验运行矩阵后输出到新的 `runs/*-p2-evidence`；`verify_phase2.py <证据目录>` 在归档前审计。绘图和衍生分析也写新目录。配置入口：[第二阶段设计](settings.json) 和 [继承的一期优化器/网络配置](../config.json)。本机权重始终留在忽略的 runs 目录。

## 学习资源索引（可按需要选读）

| 想看懂什么 | 从哪一段开始 | 可以亲自检验的量 |
|---|---|---|
| 单头检索如何变成多步计算 | [一期 Single](../models.py) → [Runner.logits](evaluate_phase2.py) | 固定表不变，每次输入的状态来自上一次 argmax；验证循环不读真实中间状态 |
| 学不会，还是训练太短？ | [连续轨迹](trajectory.py) → [预算图](results/figures/01-budget.svg) | 同一条曲线上的 180、900、3,000 次更新，不比较不同重启的最佳轮 |
| Teacher forcing 和自由生成的分歧何时出现？ | [前缀图](results/figures/02-prefix.svg) → [首次错误计数](results/error-onset.csv) | 固定 L=6 后，有多少题在此前全对的前提下第一次出错 |
| 编码器知道操作，与解码器知道「当前操作」有什么区别？ | [解码侧输入改动](aligned.py) → [消融](ablate.py) | 相同权重下，多给或关掉一个操作 embedding，不给下一状态 |
| 如何防止用测试集筛方案？ | [冻结协议](results/protocol.json) → [抽取与排重](holdout.py) → [逐例证据](results/raw/) | 先核对端点哈希，再用规则指纹查交集，最后重算指标 |

以上是实验使用索引，不是个人学习进度；当前只准备单头 Attention 的读者完全可以从第一行开始。
