# Current Status

更新于 2026-12-23　·　[长期路线](ROADMAP.md)　·　[实验索引](experiments/README.md)　·　[研究方法](learning/methods/README.md)

## AI 算法发展史专题

从[第一篇试读](learning/ai-history/first-pass.md)或[全局时间线](learning/ai-history/timeline.md)进入。Codex 核对了五个节点和自动证明对照的[原文与图表](learning/ai-history/references.md)，按 1986 年论文图 1 复算了全部 64 个六位输入，未重训。个人阅读与判断待开展。

接续时先看[多层感知机（MLP）的三种用途](learning/ai-history/lenses.md#试着比较同一种结构)。手写数字分类、早期翻译对齐和 Transformer 的逐位置加工，分别需要它输出什么？[专题入口](learning/ai-history/README.md)

## 回到 AI 工作台时，从哪里继续

**把 E02–E04 的两批实验放在一起，自主判断哪些差异可以归因于模型，哪些还需要别的对照。** 这是回到 MLP 时的建议起点，具体时间由本人安排。

**先看一个问题。** 批大小从 128 增至 512，分别按固定 10 轮和固定 4,220 步训练，模型各更新了多少次、累计看了多少张次的样本？如果验证表现不同，能把差异都归因于批大小吗？

1. 先用每遍 54,000 张、保留末批这两个条件估算。固定步数的实验可能停在一遍中途。暂时把性能曲线盖住。
2. 打开[验证节点表](practice/mnist-mlp-keras/e02-e03-review/results/tables/validation_nodes_49.csv)，按 `label` 找出 E02-01、E02-02 中 B128 与 B512 的四行。用 `step` 和 `processed_samples` 核对推算，再用 `source_case` 和 `action` 检查是否复用同一次训练。最后看[第 2 页预算对照图](practice/mnist-mlp-keras/e02-e03-review/results/figures/02_budgets.png)。
3. 写下自己的判断，再想想看到什么结果会推翻它。如果仍有疑问，下一次就从这里开始。[原来的推演与待复习问题](practice/mnist-mlp-keras/learning-log.md#大组会后自主学习接续本人明确要求)保留在学习日志里。

想继续时，沿[双册联读索引](experiments/README.md#两本图册怎么一起读)从训练预算走到结构约束，再看同深度的激活与逐层信号。先找出具体分歧，再决定是否复验或研究优化器。

## 目前有哪些证据

| 工作 | 已发生的事 | 留给本人判断的部分 |
| --- | --- | --- |
| [E01 与 E02-GN01](experiments/README.md#回到-mlp-的基础实验) | E01 已做自主与标准对照。GN01 已有本人推演、测量和初步分析 | 回看累计噪声的均方根与学习率、批大小的关系，辨别哪些近似能用于训练过程 |
| [12 月 7 日 E02/E03](practice/mnist-mlp-keras/e02-e03-review/README.md) | 本人运行 Track A，49 个标签对应 37 次训练。已读 AI 辅助整理的报告 | 自主复算、读图、解释。选择性 Track B 复验尚未开展 |
| [12 月 12 日 E03-04/E04-01](experiments/mnist-mlp-keras/structure-activation/README.md) | 本地 Codex 完成 25 次单种子训练与核验，含 4 次同种子重跑 | 与上一批合读。近似等参数对照能回答什么？逐层信号能排除哪些解释？ |
| [12 月 20 日 E05](experiments/mnist-mlp-keras/optimizer-updates/README.md) | 本地 Codex 核验 6 条指定梯度轨迹与 12 次 MNIST 训练（种子 42 补测，43、44 复验），共 204 个采样更新步 | [四页图册](experiments/mnist-mlp-keras/optimizer-updates/results/atlas.pdf)供与 E02–E04 联读。个人读图和解释待开展 |
| [Transformer 专题](learning/transformer/README.md) | 12 月 10 日完成大组会讲解，12 月 12 日审定[书面报告（PDF、Word 及周报取材页码）](learning/transformer/report-2026-12-10/written-report/README.md)。[Mini Lab](experiments/transformer/OVERVIEW.md) 保留为工程证据 | 留下从翻译任务本身引出机制的讲法。若重访，可挑一句话从头解释，个人推导与论文证据仍按[原日志](learning/transformer/learning-log.md)核对 |

混淆矩阵、线性层等效折叠等练习仍在[个人实践页](practice/mnist-mlp-keras/README.md)。需要时再取用。光神经网络的广域调研与资料整理沿用文献工作空间，本仓库保留相应的方法问题，尚未据此启动新实验。

## 以往记录

下方沿用原文及原链接。每条中的“当前”“下一步”和“待运行”只表示记录当时的状态。后续接续以上方为准。

<details>
<summary>展开 2026 年 11 月至 12 月 12 日的阶段记录</summary>

## MNIST MLP 工程执行（2026-12-12）

E03-04、E04-01 本地 Codex 已执行，个人自主分析待开展。25 次单种子训练实测 250 个轮末验证节点、105,500 次更新、1,210 行隐藏层诊断。四项同种子重跑与 12 月 7 日来源已逐轮核对。[13 页联读图册、核验记录与本地原始数据索引](experiments/mnist-mlp-keras/structure-activation/README.md)。

## 当前汇报准备（2026-12-09｜Transformer）

本人已确认 [完整设计初稿 v1.0](learning/transformer/report-2026-12-10/README.md)：学术线先讲完整，重点多头消融与真实关联模式；独立图文《一个 Token 的旅程》含训练序曲、Encoder 与完整 Decoder 推理、全景终幕，最后回到两版展平母图。物理模型、显微镜变倍、SVG 母图重建、故事工作稿及后续视觉规划均归档。原文数据/图件待正式核验，故事语言与正式插画、PPT、试讲未定稿。本次不计新实验或个人独立验收。01 研究动机的三页问题驱动与连续视觉设计已由本人确认，[主讲设计](learning/transformer/report-2026-12-10/01-motivation-design.md)及[基础解释](learning/transformer/report-2026-12-10/01-motivation-notes.md)已整理；02 状态依赖耦合模型修订稿已确认并[归档](learning/transformer/report-2026-12-10/02-coupling-design.md)，03 单头 Attention 多轮修订已由本人确认，[讲解设计及基础解释](learning/transformer/report-2026-12-10/03-attention-design.md)已整理；04.1 Multi-Head Attention 已确认并[归档](learning/transformer/report-2026-12-10/04a-multi-head-design.md)，04.2 Positional Encoding 已确认并[归档](learning/transformer/report-2026-12-10/04b-positional-encoding-design.md)，04.3 状态更新与完整 Encoder 已确认并[归档](learning/transformer/report-2026-12-10/04c-state-update-design.md)，05–06a 推理与并行训练已确认并[归档](learning/transformer/report-2026-12-10/05-06a-inference-parallel-training.md)，全图语义验收规范已补充，06b 信息操作规则学习已确认并[归档](learning/transformer/report-2026-12-10/06b-learning-rules-design.md)，Embedding联合学习补充已确认并[归档](learning/transformer/report-2026-12-10/06c-embedding-joint-learning.md)，07原论文证据已确认并[补档](learning/transformer/report-2026-12-10/07-paper-evidence-design.md)。40分钟是节奏参考非硬上限。MLP 接续不变。

## MLP 学习接续（2026-12-07 本人确认）

**实验完成与个人学习分开记录。** E01 已完成阶段性学习及双轨实验；E02-GN01 已完成本人参与的理论推演、实验运行及初步自主分析；E02 后续训练预算/调度矩阵与 E03 网络结构矩阵已完成 Track A 正式运行、AI 数据整理和分析讲解，本人已阅读报告，尚需自主读图、定量推演、机制解释与判断。Track B 尚未开展，不将报告阅读或工程完成视为个人专题学习收尾。

**下一次 MLP 接续：2026-12-10 大组会之后，先恢复 E02/E03 自主分析。** 以现有 13 页科研图册和逐层 CSV 为材料，优先复习累计噪声 RMS 与 LR/B 耦合、两种训练预算、宽度与深度对照、固定神经元数与参数量、梯度传播和 ReLU 稀疏性；按个人理解决定是否进一步实验、选择性 Track B 或进入 E04。此前混淆矩阵与线性折叠等学习项保留。

- [学习过程、纠错与接续任务](practice/mnist-mlp-keras/learning-log.md)
- [周报素材（截至 12-07，仅已开展工作）](practice/mnist-mlp-keras/learning-log.md#周报素材截至2026-12-07仅已开展的工作)：正式周报由本人在周报项目审定，正向陈述实际工作与结果，不复制内部待学清单或防御性进度说明。

## 实测与二次核验（2026-12-07｜MNIST E02、E03 Track A）

本人已完成正式矩阵：49 个标签、37 次独立训练、12 个复用标签。Codex 从已保存的历史和诊断记录生成[13 页矢量图册、完整分层数据与关键计算复核](practice/mnist-mlp-keras/e02-e03-review/README.md)。已核对 370 个去重验证节点、580 条分层记录及原输入哈希。原 49 页图册保留；此次没有重训、使用测试集或开展 Track B。单种子差异不作显著性判断，机制解释留待本人分析。

[原工程准备与操作入口](practice/mnist-mlp-keras/e02-e03-track-a/README.md)保留 E01 固定划分、含末批的精确步数、切换时 Adam 状态、固定探针及复用验证。

另已从本地既有 GN01 运行归档 [700 条原始抽样、优化图册、统计表及核验记录](practice/mnist-mlp-keras/assets/2026-12-03-e02-gn01/README.md)。测量发生于 12 月 3 日。本次核对原目录 31 份文件和 49 份归档副本，并从归档复画六页图册。

## 当前学习接续（2026-12-08｜Transformer）

[真实学习日志](learning/transformer/learning-log.md) · [单头数学机制与矩阵追踪](learning/transformer/attention-mechanism.md) · [汇报历史构思](learning/transformer/report-design.md)。已完成原论文研究动机、单头/多头、位置编码、Encoder/Decoder、推理与训练对齐、端到端训练、理论与实验证据的一轮 AI 辅助学习及本人多轮定性问答。保留部分独立手推与工程证据的区别、未验收事项。本人已调整为原文问题驱动，数学任务仅在必要原理使用，推理和训练分开解释。归档后暂停具体汇报设计，等待本人进一步指令；正式 PPT、演示和试讲未开展。本次不改实验资产或 MLP 状态。

## 工程实测（2026-12-05｜Mini Transformer Lab 第三阶段）

[操作对齐对照](experiments/transformer/phase3/REPORT.md) · [三阶段总览](experiments/transformer/OVERVIEW.md)。仅在开发规则上冻结干预并完成五条件、两种子匹配重训。短程错位冲突步骤中，冻结的对齐模型两种子均按额外输入作答（各 652/652）；从头在错位条件训练后，则均按真实操作作答（各 652/652，真实前缀）。同一架构在长程自由生成时，正确对齐训练为各 384/384，固定错位训练为 151/384、145/384。没有重新评价历史测试集与二期确认集；不是个人学习进度更新。

## 工程实测（2026-12-05｜Mini Transformer Lab 第二阶段）

[多步诊断与改进记录](experiments/transformer/phase2/REPORT.md)：同一原架构在 3,000 次更新后可答对验证集 L=1 与 L=2；在冻结方案后抽取的 64 套新规则上，原模型两个种子的 L=7–12 自由生成整序列准确率分别为 6.12% 和 30.60%。显式对齐当前操作的解码器及冻结 T1 外部循环均为 768/768（各种子）。这是 AI 执行的有限任务工程证据，不作个人掌握记录。

## 工程实测（2026-12-05｜Mini Transformer Lab）

[实验入口与快速启动](experiments/transformer/README.md) · [T0 数学核验](experiments/transformer/T0.md) · [T1–T3 运行记录](experiments/transformer/RESULTS.md)。AI 工程实施与复验：49 个参数的中心差分最大绝对误差 1.82×10⁻¹⁰；单步模型在固定划分的未见规则上准确率 100%。完整小模型通过 16 条样本过拟合，但未知规则 L=2–6 的自由生成整序列准确率三种子均值仅 1.98%。已归档成对反事实、顺序对照、长度外推及 MLP/LSTM 对照，未将工程运行计为个人掌握或新的科研结论。原有学习笔记和 MNIST 练习未改写。

## 并行阶段专题（2026-12-04｜Transformer）

已建立 [Attention Is All You Need 专题学习入口](learning/transformer/README.md)，以一篇核心论文的深度理解为优先，第二篇按掌握情况和汇报时间决定。阶段目标为 2026-12-10 汇报准备；[学习计划](learning/transformer/study-plan.md)及[来源入口](learning/transformer/references.md)已整理，正文精读、独立推导、专题实验、PPT 尚未开展。本次为工作组织与计划，不计为学习成果。与 MNIST 基础学习并行，以下原有 E02 状态不变；本次未检查本地执行进展。

## 历史记录（2026-12-03｜E02-GN01 工程准备）

[梯度噪声自主实验入口](practice/mnist-mlp-keras/e02-gn01/README.md)已就绪。Codex 仅用人工数据验证了梯度、含尾批的加权聚合、抽样与统计、权重不变性和出图。**未训练 E02 的正式 MNIST 模型，未执行 700 次正式测量，未开展 Track B。** 下一步由本人核对参数并择时运行 `train`；`measure` 需要另行显式启动。此处记录工程状态，不计作本人学习成果或科研结论。

## 历史记录（2026-12-02｜E01 阶段收尾）

**E01 Learning Rate（学习率）专题已完成阶段性学习与双轨实验。E02 Batch Size & Epochs 尚未开始。**

- 2026-12-01：复习完整神经网络训练过程，明确模型参数、超参数、中间变量及优化器状态；自主完成五组固定学习率、Step Decay 和 ReduceLROnPlateau 共七组实验。学习过程、原始假设和纠错见 [自主学习日志](practice/mnist-mlp-keras/learning-log.md)，原始证据见 [E01 Track A 索引](practice/mnist-mlp-keras/assets/2026-12-01-e01/README.md)。
- 2026-12-02：根据 Codex 执行报告，标准轨已完成九种策略、五个随机种子、45 次训练、450 轮及双轨复现诊断。S02 平均最终验证准确率为 97.853%，S04 平均最终验证损失为 0.0885；结论限定于当前实验配置，不使用测试集选模。见 [E01 标准报告](experiments/mnist-mlp-keras/e01/README.md) 与 [复现诊断](experiments/mnist-mlp-keras/e01/REPRODUCTION.md)。
- Python 环境已按 Codex 验收报告完成独立化：uv CPython 3.12.16，核心依赖版本与原环境一致；随后已实际完成七组自主 MNIST 训练。环境维护与学习成果分别记录。
- 已确认当前优先级为算法原理、工具性、实验设计与手动调参能力；编程持续积累。保持双轨实验及渐进式中英文术语教学，参见 [AGENTS.md](AGENTS.md)、[ROADMAP.md](ROADMAP.md) 与 [理论笔记](learning/foundations/neural-network-basics.md)。
- **下一次学习入口：E02 — Batch Size & Epochs。** 重点为梯度估计、更新次数、训练预算、计算效率及与学习率的耦合。先理解系统位置再提出实验假设，保留手动操作和标准复验。混淆矩阵、线性层折叠等原待办保留，按实际需要继续，不作为进入 E02 的前置条件。

## 历史记录（2026-12-01）

### 当前重点：E01 学习率敏感性与调度策略（2026-12-01）

本周以算法原理、工具性、实验设计和超参数优化为主；编程随具体问题积累。以下区分本人操作与 AI 执行，暂以本地提交供审查，不视为已推送或已掌握。版本入口：环境 `9d98a95`、自主原件 `067ffb7`、标准协议 `39fa419`、标准结果与报告 `39fb2bd`。

- **本人自主轨：** 完成五个固定学习率及 S01、S02 共七组。Codex 核对了运行目录、原 CSV、模型内 Adam 参数和时间；三份脚本、七份 CSV、七张原图原样入库。含七个原模型的本机完整 ZIP 已核对 24/24 个成员，不随 Git 分发。[证据与哈希](practice/mnist-mlp-keras/assets/2026-12-01-e01/README.md) · [学习日志](practice/mnist-mlp-keras/learning-log.md#e01学习率实验2026-12-01)。
- **Codex 正式轨：** [标准实验报告](experiments/mnist-mlp-keras/e01/README.md)使用固定种子 42 的训练/验证划分，9 种策略 × 5 个训练种子，450 轮全部完成。固定 0.001 在五个固定值中最终验证表现最好；S02 平均最终验证准确率 97.853%，S04 平均最终验证损失 0.08848。全部种子保留，未用测试集调参、选模或评价。
- **复现边界：** 原方式隔离复跑七组 CSV 与原件逐字节一致；标准轨独立复跑种子 42 的 360 项逐轮指标值一致，但两轨并不等同。固定 0.1 的原脚本仅切换确定性设置，即复现了标准轨该组的差异。[逐项核对与诊断](experiments/mnist-mlp-keras/e01/REPRODUCTION.md)。
- **环境与下一步：** 已核验独立 uv CPython 3.12.16 和原 70 包快照，环境维护与 E01 分开提交。请本人及 ChatGPT 审查同种子差值、最佳轮与终值、尚未验证的机制解释；这不是新的独立测试或跨硬件验证。历史混淆矩阵等学习项保留，不作为本周前置条件。

## 此前已验证：MNIST MLP 入门五步

**Keras + MNIST MLP 入门实践：已完成数据探索、模型结构检查、基线训练、ReLU 对照与独立测试。**

目标是通过一个小型神经网络实践，理解数据处理、网络结构、训练、验证、测试与结果解释的完整流程。

- 已运行第 1 步 [MNIST 数据探索](experiments/mnist-mlp-keras/README.md)：核对训练集和测试集的形状、像素范围，显示 9 张带真实标签的图片，并验证单图可展平为 784 个元素。
- 已运行第 2 步 [模型结构与单图前向传播](experiments/mnist-mlp-keras/README.md#第-2-步模型结构与单图前向传播)：核对了各层形状与 109,386 个参数，单图的前向输出为 `(1, 10)`。
- 已运行第 3 步 [模型训练](experiments/mnist-mlp-keras/README.md#第-3-步模型训练)：在 54,000 张训练图片和 6,000 张验证图片上完成 10 轮训练记录，第 10 轮验证 Accuracy 为 97.05%。已保存曲线、逐轮 CSV 和本地模型。
- 已运行第 4 步 [ReLU 对照实验](experiments/mnist-mlp-keras/README.md#第-4-步relu-对照实验)：复用已有 ReLU 基线，训练两个隐藏层均为线性激活的模型 B。第 10 轮验证 Loss / Accuracy 为 A **0.1115 / 97.05%**、B **0.3004 / 92.20%**。已保存 B 的逐轮 CSV、对比曲线和独立的本地模型。
- 已运行第 5 步 [独立测试集评价](experiments/mnist-mlp-keras/README.md#第-5-步独立测试集评价)：在原始 10,000 张测试图片上评价两个已保存的第 10 轮模型，未重训或调参。测试 Loss / Accuracy 为 A **0.0976 / 97.45%**、B **0.2926 / 92.18%**。已保存实测指标、混淆矩阵及错分示例和统计。
- 对照结果及错分现象的深入分析由学习者安排。

## 双轨工作区（2026-11-27 阶段记录）

- 已在远程 main 建立 [practice/](practice/README.md)，自主练习与正式实验目录独立；learning/ 保留理论与理解记录。
- [MNIST 自主实践](practice/mnist-mlp-keras/README.md) 以 `0211302` 为参考。前四项为对话练习；练习 05「布尔数组与错分统计」已由学习者独立编写、纠错并运行，Codex 已原样复跑。6 个人工样本按「均错 / 仅 A 错 / 仅 B 错 / 均对」分组，数量依次为 **1 / 1 / 2 / 2**，总数检验为 `True`。各组索引与纠错过程见模块 README。
- train.py / evaluate.py 已改为新运行使用唯一 runs 目录，正式历史结果和模型路径保留。改动尚待 Codex 在独立本地副本实际验证。
- 当时待本地同步并配置两个 VS Code 工作区。2026-12-01 已见本机两个工作区配置，命令行环境与 E01 双轨隔离已核验；未验证编辑器内交互或据此补记原步骤 1–5 的复跑。本机绝对配置路径不入库。

- 学习过程留痕与来源追踪规范已纳入 AGENTS.md；[练习 05 过程日志](practice/mnist-mlp-keras/learning-log.md) 已根据实际对话、截图及最终代码整理。六张原始截图已于 2026-11-27 归档，逐张通过原包 SHA-256 清单核验（6/6），见[原始证据索引](practice/mnist-mlp-keras/learning-log.md#原始证据索引)。此次归档不计为新增学习成果；混淆矩阵是当时待学内容。

## 已完成的仓库建设

- 初始化 AI4S Workbench 的总体定位、内容路由与协作原则。
- 制定新的、可调整的长期能力路线，不沿用旧 AI 学习仓库的固定阶段进度。
- 建立首个实验入口，并验证仓库的 Windows CPU Python 环境。

## 其他事项

- 原 AI 学习仓库：作为历史资料来源，后续只选取核验后仍有价值的内容；旧学习进度与旧规划不直接迁移。**尚未对原仓库进行归档或其他修改。**
- 已同步 [神经网络基础笔记](learning/foundations/neural-network-basics.md)，并归档学习者独立完成的反向传播手写推导原图。
- `research/`、`projects/`、`resources/`：先保留为架构约定，等有真实内容时再建立目录。
- 仓库按未来可能公开的标准管理，未经公开许可的材料不进入版本历史。

2026-12-10：已补档07并完成[全场图件库v1](learning/transformer/report-2026-12-10/assets/figures/README.md)：61主讲、2备查、25故事、58尾声SVG（含56碎片），复用已有两版母图；原文真实图提取未实际执行（下载受限）。待本人审查，暂不制作PPT。


2026-12-10：正式故事漫画采用12页组织，C01/C03定稿、C02选定原图待PPT局部修正。[验收说明及原图校验清单](learning/transformer/report-2026-12-10/assets/figures/comics/README.md)已归档；现已补齐 C01–C12 全部 12 张原始 WebP，6 张定稿，6 张选定原图待 PPT 局部修订。


</details>
