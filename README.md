# AI4S Workbench

我想学会用 AI 研究科学问题。换一个物理系统，或换一代模型，仍然能说清楚**问题出在哪里，AI 可以改变哪一步，凭什么相信得到的答案**。

这里保存学习过程、可复算的小实验和跨问题仍然有用的方法。可以沿着一个问题连续研究几天或几周，同时让其他任务按各自的条件推进。

## 当前切入点

**[回到上次停下来的问题 → STATUS.md](STATUS.md)**

当前接续点只在这一处更新。先看要判断什么，再决定打开哪份材料。暂停一段时间后，也可以从这里直接回到一张图或一次推导。

## 从这里开始

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 选一个值得深入的问题，判断需要补哪些基础 | [AI 与 AI4Science 能力地图](ROADMAP.md) |
| 把一次实验里的判断方法用到新问题上 | [研究方法与迁移实例](learning/methods/README.md) |
| 亲手改代码、复算、追溯当时怎么想的 | [自主实践](practice/README.md) · [MNIST 学习日志](practice/mnist-mlp-keras/learning-log.md) |
| 找到支持或反驳一个解释的对照 | [按问题查实验与原始证据](experiments/README.md) |
| 调研 AI 算法发展史 | [AI 算法发展史专题入口](learning/ai-history/README.md) |
| 回到模型原理和论文 | [神经网络基础](learning/foundations/neural-network-basics.md) · [Transformer 专题](learning/transformer/README.md) |
| 查阅 12 月 10 日 Transformer 大组会书面报告 | [《Transformer 的编码与解码》及周报取材页码](learning/transformer/report-2026-12-10/written-report/README.md) · [PDF](learning/transformer/report-2026-12-10/written-report/从一句话的翻译谈起_Transformer学术报告_周子靖.pdf) |
| 与 AI 分工、恢复任务或提交结果 | [协作约定](AGENTS.md) |

### 常用实验材料

- **MNIST MLP**　[基线与运行方法](experiments/mnist-mlp-keras/README.md) · [E02/E03 图册](practice/mnist-mlp-keras/e02-e03-review/results/track_a_atlas.pdf) · [E03-04/E04-01 图册](experiments/mnist-mlp-keras/structure-activation/results/atlas.pdf) · [两册对照读法](experiments/README.md#两本图册怎么一起读) · [E05 梯度与参数更新](experiments/mnist-mlp-keras/optimizer-updates/README.md)
- **Mini Transformer Lab**　[运行入口](experiments/transformer/README.md) · [实验问题与原论文的关系](experiments/transformer/OVERVIEW.md) · [2026-12-10 汇报设计档案](learning/transformer/report-2026-12-10/README.md)

## 内容组织

按工作性质存放原件，按问题把它们联系起来。同一张图可以帮助回答几个问题，索引始终指回原始数据与运行记录。

| 位置 | 保存的内容 |
| --- | --- |
| [practice/](practice/README.md) | 个人实现、调参尝试、纠错过程、学习日志和自主实践原件 |
| [learning/](learning/) | 理论、推导、论文理解与可复用的研究方法 |
| [experiments/](experiments/README.md) | 可运行的实验、参数、真实结果、核验和局限。索引也指向自主实践中已有的证据 |
| `research/`、`projects/`、`resources/` | 未来按需存放研究假设、独立项目导航、精选资源。有实质内容时再建目录 |

### 双轨协作与版本对齐

个人实践和正式实验使用同一 Git 主分支，分开工作窗口和输出目录。个人实践按需引用正式版本，注明来源和提交，保留自己的实现。经复核的改进可进入正式实验。新运行单独保存，历史结果可回查。

### 学习过程留痕

个人做过的推演、改参、错误与修正写入对应学习日志。AI 的运行和核验记录留在实验原处。报告已读、程序已跑、本人能够独立解释，这三件事分别记录。周报从已有证据提取实际进展。

## 在个人科研工作体系中的位置

本工作台与其他主题工作台独立并列。跨领域联系从具体问题和证据中产生。

### 内容归属原则

探索性文献优先引用[独立文献调研数据库](https://github.com/Zhou54-learner/Personal-Literature-Research-Database)。本人决定立项后，专项文献、代码与成果由独立课题维护，这里只保留获准公开的入口和可复用经验。

## 工作原则

从真实问题出发，用简单基线和可检查的对照验证判断。旧仓库资料经核验后选择性参考。能用原有记录接续，就少维护一份文件。公开提交前检查内容、链接和历史，密钥、未公开研究资料、受限数据和私有入口留在仓库外。
