# MNIST MLP 自主实践：学习过程日志

本日志记录实际发生的尝试、纠错、理解变化与验证过程；模块 README 管理学习目标、参考版本与进度，最终代码以各练习文件及 Git 历史为准。可复用的理论与推导仍归 learning/。

## 2026-11-27｜练习 05：布尔数组与错分统计

- 任务：[05-error-analysis.py](05-error-analysis.py)；项目参考版本 `0211302` 的 evaluate.py。
- 最终个人实现：[0155bcd](https://github.com/Zhou54-learner/AI4S-Workbench/commit/0155bcdc4b7abb09303b0c230e53bd3769bc800d)；对应的原始截图与校验清单：[a4c6321](https://github.com/Zhou54-learner/AI4S-Workbench/commit/a4c6321c7c05fd8bf7aac50a24f39fb2d8f643b4)。
- 来源：AI 提供人工样本、任务骨架、原理讲解及纠错提示；学习者亲手实现核心逻辑、修改和本地运行；ChatGPT 据截图检查逻辑，Codex 报告原样复跑并提交。日志由 ChatGPT 根据已有对话、截图及仓库记录事后整理，不冒充当时的个人日记。
- 数据为 6 个人工样本，不是正式 MNIST 实验结果。

### 过程与关键错误

1. **首次尝试**：正确使用 `pred_a != y_true` 和 `pred_b != y_true` 生成布尔数组，并用 `&`、`~` 划分四种情况，使用 `np.sum()` 统计数量。最初没有输出全部统计结果。
2. **运行环境错误**：终端出现 `>>>` 后，仍向 Python REPL 发送 PowerShell 的 `cd` 与 `& ...python.exe ...` 启动命令，出现 SyntaxError。根据提示输入 `exit()` 回到 PowerShell，脚本成功启动，第一次仅显示三组输入数组。这不是脚本语法错误。
3. **数据流错误**：首次写成 `np.flatnonzero(count_wrong_ab)` 等，将求和后的标量传给索引提取函数。此时计数已失去原始位置关系，不能恢复样本索引。根据解释，自行改为 `np.flatnonzero(wrong_ab)` 等，将原始布尔数组作为输入。
4. **样本计数错误**：修正索引后写成 `count_y_true = np.sum(y_true)` 与 `count_num = count_all == count_y_true`，实际输出 `1 1 2 2 6 False` 及正确的四组索引。学习者已在代码注释中提出 `count_all == len(y_true)` 的可能方案。标签值之和是 15 而非样本数 6。随后采用自己提出的长度比较，实际输出 True。
5. **表达改进**：使用 f-string 标注统计意义，删除不再使用的 `count_y_true`，并根据建议添加 `sep="\\n"` 将输出逐项换行。最终提交保留学习者代码，没有由 Codex 重构。

### 结果与理解

| 分组 | 数量 | 样本索引 |
| --- | ---: | --- |
| A、B 均错 | 1 | [5] |
| 仅 A 错 | 1 | [2] |
| 仅 B 错 | 2 | [1, 4] |
| A、B 均对 | 2 | [0, 3] |

总数为 6，`count_all == len(y_true)` 为 True；逐项核对四组索引，所有样本恰好出现一次。Codex 的复跑命令、环境及结果见模块 README。

可复用认识：终端和解释器的运行上下文不同；布尔数组保存位置与真假信息，求和得到标量，flatnonzero 提取位置；len 与 sum 的数学意义不同；正常运行不代表计算正确。完整性检验可暴露逻辑错误，但仅核对总数不能一般性证明各组互斥且穷尽。后续在新的数据和任务中继续复现这些知识，不因一次通过就认定长期掌握。

### 原始证据索引

以下六张截图来自本次学习对话，按发送顺序列出。2026-11-27，Codex 从学习者提供的 `AI4S-practice05-2026-11-27-evidence.zip` 原样归档，没有使用聊天预览图替代，也没有重演错误、裁剪或重新编码。

| 原始截图 | 对应记录 |
| --- | --- |
| [01-first-attempt.png](assets/2026-11-27/01-first-attempt.png) | 初次核心实现，flatnonzero 输入为计数 |
| [02-repl-error.png](assets/2026-11-27/02-repl-error.png) | Python REPL 中误执行 PowerShell 命令 |
| [03-first-successful-launch.png](assets/2026-11-27/03-first-successful-launch.png) | 退出 REPL 后成功启动脚本，仅显示输入 |
| [04-count-check-false.png](assets/2026-11-27/04-count-check-false.png) | 正确索引与错误的总数检查，输出 False；注释提出 len 方案 |
| [05-count-check-true.png](assets/2026-11-27/05-count-check-true.png) | 总数检查修正为 True，输出增加文字说明 |
| [06-final-output.png](assets/2026-11-27/06-final-output.png) | 删除无用变量，sep 换行，最终运行输出 |

按[原包 SHA-256 清单](assets/2026-11-27/SHA256SUMS.txt)逐张核验，**6/6 一致**。证据提交中的六张 PNG 和清单与 ZIP 内对应文件逐字节一致。截图中可见仓库账号和本机项目路径，未发现凭据、个人联系方式或敏感科研资料；六张 PNG 均无文本或 EXIF 元数据。

Git 只保留了骨架和最终实现的阶段版本，中间截图是过程证据而非可执行的历史版本。证据支持学习过程的追溯，但不是代码作者身份的绝对证明。

### 周报素材

在 AI 指导下亲手完成 NumPy 布尔数组与错误样本统计的小型程序，在 VS Code 中经历运行环境与数据流逻辑纠错，最后完成 6 个人工样本的分组、计数、索引及完整性检验；ChatGPT 检查逻辑，Codex 原样复跑确认。下一学习点是混淆矩阵、二维索引与重复索引累加（尚未完成）。
