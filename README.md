# AI4S Workbench

**A personal workbench for learning AI, exploring AI for Science, and building reproducible experiments.**

这是一个持续演进的个人 AI / AI4Science 学习与科研工作台：记录可反复使用的知识、完成可运行的小实验、探索具体科研问题，并为较大独立项目提供导航。

> **定位**：学习过程记录 + 实验性工作区 + 研究与项目的信息中枢。它不替代专门的文献数据库，也不要求所有研究项目都放在同一个仓库里。

## 在个人科研工作体系中的位置

本仓库是长期 AI / AI4Science 主题工作台，承担基础学习、自主实践、小型实验、方法积累与研究构想孵化。与其他主题工作台并列推进，不预设学术依赖；具体研究联系由问题与证据决定。

- 文献探索以原文献库为主，按需精确引用；本人决定独立立项后，课题专项文献、代码、数据与成果留在独立课题空间，工作台只在授权范围内保留关联入口和可复用经验。
- 跨工作空间的发现、通用原则及阶段复盘分别利用已有科研体系入口，按权限读取；不在本仓库镜像其他空间的正文、详细状态或私有入口。
- 学习与实验的真实记录仍在本仓库原处；周报按实际日期从这些记录取材。工作台不会因独立课题成立而停止自身学习，也不以架构维护替代学习成果。

## 从这里开始

| 想做什么 | 入口 |
| --- | --- |
| 了解长期学习与研究方向 | [ROADMAP.md](ROADMAP.md) |
| 查看当前真实进展与下一步 | [STATUS.md](STATUS.md) |
| 亲手编写、运行和调试代码 | [自主实践工作区](practice/README.md) |
| 查看首个实验及训练、测试结果 | [Keras + MNIST MLP](experiments/mnist-mlp-keras/README.md) |
| 查看 E01 学习率实验与双轨复现 | [标准报告](experiments/mnist-mlp-keras/e01/README.md) · [双轨对照](experiments/mnist-mlp-keras/e01/REPRODUCTION.md) · [自主证据](practice/mnist-mlp-keras/assets/2026-12-01-e01/README.md) |
| 查看 E02、E03 Track A 实测结果 | [13 页图册、分层诊断与数值复核](practice/mnist-mlp-keras/e02-e03-review/README.md) · [原实验操作入口](practice/mnist-mlp-keras/e02-e03-track-a/README.md)（49 个标签，37 次独立训练） |
| 查看 E03-04、E04-01 的结构与激活补充实验 | [13 页联读图册、25 次训练与分层数据](experiments/mnist-mlp-keras/structure-activation/README.md)（本地 Codex 已执行，个人自主分析待开展） |
| 查阅 E02-GN01 梯度噪声自主实验 | [实验程序](practice/mnist-mlp-keras/e02-gn01/README.md) · [700 条原始记录、优化图册与数值核验](practice/mnist-mlp-keras/assets/2026-12-03-e02-gn01/README.md) |
| 开展 Transformer 专题学习与论文解读 | [Attention Is All You Need 专题](learning/transformer/README.md)（一轮学习完成，[当前汇报设计初稿](learning/transformer/report-2026-12-10/README.md)；接续逐节设计） |
| 运行 Mini Transformer Lab | [快速启动](experiments/transformer/README.md) · [T0 梯度核验](experiments/transformer/T0.md) · [训练与成对测试](experiments/transformer/RESULTS.md) |
| 查看 Transformer 多步推理诊断 | [预算、前缀与操作对齐的对照报告](experiments/transformer/phase2/REPORT.md) · [复验与学习索引](experiments/transformer/phase2/README.md) |
| 查看操作对齐的受控验证与汇报用图 | [冻结干预与匹配重训](experiments/transformer/phase3/REPORT.md) · [三阶段实验逻辑与原论文模块](experiments/transformer/OVERVIEW.md) |
| 阅读理论笔记与手写推导 | [神经网络基础](learning/foundations/neural-network-basics.md) |
| 使用 Codex / Agent 共同维护 | [AGENTS.md](AGENTS.md) |

## 内容组织

以**工作性质**组织顶层目录；目录只在有实际内容时创建，不为未来计划预建空文件夹。

| 路径 | 职责 | 存放什么 |
| --- | --- | --- |
| `practice/` | 自主实践（过程资产） | 亲手编写的代码、独立练习、纠错日志、原始证据、按版本提取的项目代码 |
| `learning/` | 知识与能力积累 | 概念解释、数学推导、方法笔记、学习理解 |
| `experiments/` | 小型实验与原型验证 | 可运行代码、实验设置、评价方式、真实结果与分析 |
| `research/` | 科研问题与探索性分析 | 问题定义、研究假设、方法构思、待验证问题 |
| `projects/` | 独立项目导航 | 外部项目仓库链接、目标、状态与简要信息 |
| `resources/` | 精选资源 | 官方文档、课程、教材、工具与资源链接 |

**目前已有首个实验与配套学习笔记。** 其余目录出现实际内容时再添加。

### 双轨协作与版本对齐

`practice/` 与 `experiments/` 并行发展，同在一个 Git 主分支。日常自主学习打开 practice，正式实验另开工作窗口，共用 Python 环境但隔离运行输出。`learning/` 继续承担长期理论与理解记录。

项目代码按学习需要提取，模块 README 记录参考路径、Git commit、学习状态和来源；不自动覆盖个人实现。经审查验证的个人代码可以转入正式项目。临时练习放 practice/scratch，临时运行产物放各自的 outputs/runs；有价值的内容再独立提交。正式实验历史结果不因重复运行而覆盖。

### 学习过程留痕

正式项目资产、长期知识资产和学习过程资产互补；不增加独立工作空间。在自主实践模块按需保存 learning-log.md、真实阶段提交及 assets/ 原始证据，明确人工尝试、AI 指导、实现与验证的分工。每周工作报告可由这些记录提取实际成果、错误修正和下一步，不以日志数量或代码作者标签代替真实学习。具体规范见 [AGENTS.md](AGENTS.md)，首个过程记录见 [MNIST 学习日志](practice/mnist-mlp-keras/learning-log.md)。

### 内容归属原则

- **通用知识**归 `learning/`，例如反向传播原理；某次实验的环境、参数、代码和结果归其 `experiments/<实验名>/`。
- **科学问题与研究假设**归 `research/`；相关论文、题录、专题文献证据优先引用[独立文献调研数据库](https://github.com/Zhou54-learner/Personal-Literature-Research-Database)，不复制维护。
- **需要独立开发与长期迭代的大项目**另建仓库；`projects/` 只记录链接、目标和状态，不同步维护第二份完整文档。
- 三类内容通过相互链接关联，不强求同一主题的所有材料挤在同一个目录。

## 工作原则

1. **基础学习与科研问题双线推进。** 有需要时先做实验，再补对应理论；也保留系统梳理基础的空间。
2. **保留可检查的证据。** 代码生成≠运行通过；训练完成≠理解机制；推测≠实际实验结果。
3. **小实验尽量自包含。** 记录运行方式、数据来源、依赖、设置、评价指标、结果和局限；可使用 Markdown + Python，Notebook 按需引入。
4. **轻量、渐进。** 不提前搭建大型目录体系、重复模板、复杂 CI 或实验管理平台。
5. **面向未来公开。** 不提交账号密钥、受限第三方内容、未公开研究资料和内部数据；大型数据/模型单独受控保存。特别注意：`.gitignore` 不是保密机制。

## 当前切入点

从 **Keras + MNIST 多层感知机（MLP）** 开始，已完成数据探索、模型结构检查、CPU 基线训练、ReLU 对照和独立测试。原阶段的训练、验证和测试结果均记录在实验目录。当前以 E01 的固定学习率扫描、分段降率与平台降率对照学习超参数优化；本轮只评价验证集。

后续再根据实际需求扩展 AI4S 学习、科研方法验证和小型研究原型。

---

本仓库是全新起点。旧 AI 学习仓库仅用于**选择性参考**：保留有效的科学性原则，重新判断知识、资料和路径的时效性，不直接迁移旧学习进度或过期安排。