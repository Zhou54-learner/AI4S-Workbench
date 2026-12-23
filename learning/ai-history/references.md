# 试读所用原文与图表

[回到试读](first-pass.md) · [按年代找问题](timeline.md)

2026-12-23，Codex 对照了下列原文的相关段落和图表。标题年份按所引版本标注。这里记录每个判断能查到哪里，未对全部论文作系统综述，也未判定发明优先权。

## 达特茅斯提案

McCarthy、Minsky、Rochester、Shannon，1955 年 8 月 31 日。[A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence](https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html)。开篇交代拟于 1956 年夏季开展研究。第 3 项谈神经网络与概念，第 4 项谈穷举与计算效率。

## 感知机

Rosenblatt，1958 年。[The Perceptron](https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf)。第 389–392 页，比较图 1 与图 2A 的接线和表 1 的三类强化规则。试读只取其中的简化构造，不把教材中的单个线性分类器当成全文模型。

## 反向传播

Rumelhart、Hinton、Williams，1986 年。[Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) · [原版扫描件](https://gkfweb.math.illinois.edu/MathMLseminar/seminarPapers/RumelhartBackProp.pdf#page=2)。第 534 页图 1 给出镜像判断的权重、偏置与训练范围。式（1）至（2）用于前向复算，式（3）至（9）区分目标、梯度和更新。

从上往下读图，两个隐藏单元各自的六个输入权重为 `14.2, −3.6, 7.2, −7.2, 3.6, −14.2` 和 `−14.2, 3.6, −7.1, 7.1, −3.6, 14.2`。第三、四位两边的绝对值略有不同。用[试读中的公式](first-pass.md#1986-年的镜像判断)依次代入从 000000 到 111111 的六位二进制串即可核对。算例输入和 0.5 阈值由本页选取。

## 邮编识别

LeCun 等，1989 年。[Backpropagation Applied to Handwritten Zip Code Recognition](https://henriquetmaia.github.io/pdf/papers/lecun1989.pdf#page=4)。第 544 页第 3.3 节及其上方两段解释局部连接、共享权重和同一特征在不同位置的检测。文中的邮编图像与工作台的 MNIST 数据来源有别。

## 手写数字的多条路线

LeCun、Bottou、Bengio、Haffner，1998 年。[Gradient-Based Learning Applied to Document Recognition](https://bottou.org/papers/lecun-98h) · [正文](https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%204/LeCunn1998.pdf#page=16)。第 III 节图 9、11 分别比较错误率和运算量。第 2293–2294 页回顾竞争方法对网络改进的影响。固定排列像素的原文讨论对象是支持向量机，试读末尾把问题迁移到两种神经网络。

## 图像分类

Krizhevsky、Sutskever、Hinton，2012 年。[ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)。第 2–5 节介绍数据、并行计算和训练。第 6 节表 2 分列 2012 年验证集和测试集，星号表示包含额外预训练的网络。表 1 属于 2010 年比赛数据。

## 翻译与对齐

Bahdanau、Cho、Bengio，2014 年预印本，ICLR 2015。[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/pdf/1409.0473)。按 arXiv v7 图 1、第 3.1 节式（5）至（6）追踪每个目标词怎样读取源句。附录 A.1.2 给出打分用的多层感知机。

## 翻译与并行计算

Vaswani 等，2017 年。[Attention Is All You Need，会议版](https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。第 1–2 节讨论循环计算的限制。第 3.2.1 节明确比较文献 [2] 的加性注意力和点积注意力，第 3.3 节式（2）给出逐位置前馈网络，第 4 节表 1 比较串行步骤。另见[工作台的原论文版本说明](../transformer/references.md)。

## 逻辑理论机

Newell、Shaw、Simon，1958 年。[Elements of a Theory of Human Problem Solving](https://cse.buffalo.edu/~rapaport/Papers/Papers.by.Others/newell-etal58-EltsThHProbSlvg-PsyRev.pdf#page=8)。第 157–158 页的 *Proof Methods* 区分允许的推理和实际搜索顺序，给出从目标倒推子问题的方法及一个失败分支。这里按作者这次说明的年份定位。

## 几何证明

Trinh 等，2024 年。[Solving olympiad geometry without human demonstrations](https://www.nature.com/articles/s41586-023-06747-5.pdf)。图 1 与第 478 页说明辅助构造与符号推理的配合。表 1 比较同一套 30 题，找 DD + AR、加人工启发规则和完整系统三行。模型与搜索细节见 Methods。

## 形式化证明

Tsoukalas 等，2026 年 6 月，[Advancing Mathematics Research with AI-Driven Formal Proof Search，预印本 v2](https://arxiv.org/pdf/2605.22763v2)。第 1–2 节区分基础版本和扩展版本。第 3 节 Erdős Problems 段说明专家怎样核对形式化后的命题。这里只引用工作流程，未独立复现其研究成果。
